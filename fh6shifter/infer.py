"""Inference process: drives the game.

Run as:
    python -m fh6shifter.infer

Reads telemetry from UDP 127.0.0.1:5555, maintains a 64-tick ring buffer,
runs the model when conditions are met, and emits SendInput keypresses.

Mode state machine:
  When rl.enabled=false (supervised path):
    OBSERVING --(>=60s on current car AND mean entropy < 0.5*log(3))--> ACTIVE
    ACTIVE    --(F8 toggle hotkey, optional)--> OBSERVING

  When rl.enabled=true (online RL path):
    OBSERVING   --(>=60s on current car)--> PROPOSING
    PROPOSING   --(dashboard /api/rl/engage)-->  DRIVING
    DRIVING     --(dashboard /api/rl/disengage or e-stop)--> PROPOSING

    PROPOSING records the model's proposed action to decisions.jsonl but
    suppresses keypresses (training still runs in the train process).
    DRIVING emits keypresses with the safety floor consulting the heuristic for
    over-rev / under-rev catastrophes.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Iterator

import msgpack
import numpy as np
import torch

from .checkpoints import CheckpointPaths, HotReloader, load_state, load_embedding_index
from .features import (
    CarState, FeatureBuilder, FEATURE_DIM, GEAR_SHIFTING_TRANSIENT,
    _optimal_gear_at_speed,
    car_conditioning_scalars, effective_rev_limit_rpm,
    populate_car_state_from_tick,
)
from .heuristic import (
    HeuristicConfig,
    heuristic_decide_detail,
    lock_ms_for_action,
)
from .keyboard import VirtualKeyboard
from .model import ModelConfig, OrdinalTable, ShifterTransformer
from .per_car_state import PerCarStateStore
from .status import read_train_status, write_infer_status
from .telemetry import TickRecord


# ---------------------------------------------------------------------------
# Action enum (matches log.py)
# ---------------------------------------------------------------------------

ACTION_HOLD = 0
ACTION_UP = 1
ACTION_DOWN = 2

# Mode integers. Legacy (rl.enabled=false) only uses 0 and 1.
MODE_OBSERVING = 0
MODE_PROPOSING = 1     # rl.enabled only -- model proposes, no keypress
MODE_DRIVING = 2       # rl.enabled only -- model presses keys, the heuristic safety floor
MODE_ACTIVE = 1        # alias used when rl.enabled=false

# Live mode state file (dashboard mutates; infer reads at status cadence).
RL_MODE_PATH = Path("data/rl_mode.json")


def _read_rl_mode(default: str) -> str:
    """Read the user-selected mode; falls back to `default` on any error."""
    if not RL_MODE_PATH.exists():
        return default
    try:
        data = json.loads(RL_MODE_PATH.read_text(encoding="utf-8"))
        m = str(data.get("mode", default)).lower()
        if m in ("observing", "proposing", "driving"):
            return m
    except Exception:
        pass
    return default


def _eps_schedule(exploration_cfg: dict, events: int, mode: str) -> float:
    """Mirror of online_trainer._current_epsilon. Reads the same RL config
    block so inference and training agree on the live ε."""
    if mode == "driving":
        start = float(exploration_cfg.get("epsilon_driving_start", 0.05))
        floor = float(exploration_cfg.get("epsilon_driving_floor", 0.02))
        decay = max(1, int(exploration_cfg.get(
            "epsilon_driving_decay_events", 2000)))
    else:
        start = float(exploration_cfg.get("epsilon_proposing_start", 0.30))
        floor = float(exploration_cfg.get("epsilon_proposing_floor", 0.05))
        decay = max(1, int(exploration_cfg.get(
            "epsilon_proposing_decay_events", 1000)))
    frac = min(1.0, events / decay)
    return max(floor, start - frac * (start - floor))


# ---------------------------------------------------------------------------
# Telemetry-relay subscriber (replaces direct UDP binding)
# ---------------------------------------------------------------------------

_FRAME_HEADER = struct.Struct(">I")


class RelaySubscriber:
    """Connects to fh6shifter.telemetry_proc's TCP relay and yields ticks.

    Auto-reconnects with exponential backoff so the inference process can
    start before telemetry (the dashboard supervisor may launch them in
    arbitrary order) and survive a telemetry restart.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5556):
        self.host = host
        self.port = port
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._connected = False
        self._reconnects = 0
        self._frames_total = 0

    def stop(self) -> None:
        self._stop.set()
        s = self._sock
        if s is not None:
            try:
                s.close()
            except OSError:
                pass

    def stats(self) -> dict[str, int]:
        return {
            "frames_total": self._frames_total,
            "reconnects": self._reconnects,
            "connected": 1 if self._connected else 0,
        }

    def _read_exact(self, sock: socket.socket, n: int) -> bytes | None:
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            if self._stop.is_set():
                return None
            try:
                chunk = sock.recv(remaining)
            except socket.timeout:
                continue
            except OSError:
                return None
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def iter_ticks(self) -> Iterator[TickRecord]:
        backoff = 0.2
        while not self._stop.is_set():
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(0.5)
                s.connect((self.host, self.port))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                # telemetry process not up yet -- back off and retry
                if not self._stop.wait(backoff):
                    backoff = min(2.0, backoff * 1.5)
                    continue
                return
            self._sock = s
            self._connected = True
            backoff = 0.2
            try:
                while not self._stop.is_set():
                    header = self._read_exact(s, FRAME_HEADER_SIZE)
                    if header is None:
                        break
                    (length,) = _FRAME_HEADER.unpack(header)
                    body = self._read_exact(s, length)
                    if body is None:
                        break
                    try:
                        obj = msgpack.unpackb(body, raw=False)
                    except Exception:
                        continue
                    self._frames_total += 1
                    yield TickRecord(recv_ns=int(obj["recv_ns"]),
                                     fields=obj["fields"])
            finally:
                self._connected = False
                try:
                    s.close()
                except OSError:
                    pass
                self._sock = None
                if not self._stop.is_set():
                    self._reconnects += 1
                    # brief pause before reconnect attempt
                    if self._stop.wait(0.3):
                        return


FRAME_HEADER_SIZE = _FRAME_HEADER.size


def _load_runtime_config(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_cars_config(path: str | Path) -> dict[int, dict]:
    """configs/cars.json -> {car_ordinal: {name, gear_count, clutch_mode, ...}}.

    Missing file is fine; just returns empty mapping.
    """
    p = Path(path)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[int, dict] = {}
    for k, v in raw.items():
        if k.startswith("_"):
            continue
        try:
            out[int(k)] = v
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------
# Per-car-in-memory tracker
# ---------------------------------------------------------------------------

class CarTracker:
    """Maintains a CarState + FeatureBuilder + ring buffer per active car_ordinal."""

    def __init__(self, context: int, per_car_state_store=None):
        self.context = context
        self._states: dict[int, CarState] = {}
        self._builders: dict[int, FeatureBuilder] = {}
        self._rings: dict[int, deque[TickRecord]] = {}
        self._first_seen_ms: dict[int, int] = {}
        self._first_seen_recv_ns: dict[int, int] = {}
        # Optional persistence hook: newly-created CarStates are seeded
        # with rev_limit_verified, observed_rev_limit_rpm, and
        # rpm_per_speed from on-disk per_car_state.json. Without this
        # the gear-vs-optimal features read 0 at inference even when
        # the live state has them.
        self._per_car_state_store = per_car_state_store

    def get_or_create(self, ordinal: int) -> tuple[CarState, FeatureBuilder, deque[TickRecord]]:
        if ordinal not in self._states:
            state = CarState(car_ordinal=ordinal)
            if self._per_car_state_store is not None:
                rec = self._per_car_state_store.get(ordinal)
                if rec is not None:
                    if rec.observed_rev_limit_rpm > 0:
                        state.observed_rev_limit_rpm = rec.observed_rev_limit_rpm
                    if getattr(rec, "rev_limit_verified", False):
                        state.rev_limit_verified = True
                    persisted_ratios = getattr(rec, "rpm_per_speed", None)
                    if persisted_ratios:
                        for g, r in persisted_ratios.items():
                            if r > 0:
                                state.rpm_per_speed[int(g)] = float(r)
                    # Seed peak_power_rpm_estimate from persisted record
                    # so reward bands + optimal-gear-at-speed feature
                    # target the right band immediately on a re-visited
                    # car. Cold start (no persisted value) keeps the
                    # 0.85 * engine_max_rpm fallback until torque curve
                    # samples accumulate live.
                    if getattr(rec, "peak_power_rpm_estimate", 0.0) > 0:
                        state.peak_power_rpm_estimate = float(
                            rec.peak_power_rpm_estimate)
            self._states[ordinal] = state
            self._builders[ordinal] = FeatureBuilder(state)
            self._rings[ordinal] = deque(maxlen=self.context)
        return self._states[ordinal], self._builders[ordinal], self._rings[ordinal]

    def session_seconds_on(self, ordinal: int, now_recv_ns: int) -> float:
        first = self._first_seen_recv_ns.get(ordinal)
        if first is None:
            return 0.0
        return max(0.0, (now_recv_ns - first) / 1e9)

    def note_seen(self, ordinal: int, recv_ns: int, ts_ms: int) -> None:
        self._first_seen_recv_ns.setdefault(ordinal, recv_ns)
        self._first_seen_ms.setdefault(ordinal, ts_ms)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _model_from_state_dict(cfg: ModelConfig, state_dict: dict | None, device: torch.device) -> ShifterTransformer:
    m = ShifterTransformer(cfg)
    if state_dict is not None:
        try:
            m.load_state_dict(state_dict)
        except Exception as e:
            print(f"[infer] state_dict mismatch ({e}); using random init.")
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-config", default="configs/runtime.json")
    p.add_argument("--keybinds", default="configs/keybinds.json")
    p.add_argument("--device", default="cuda:0", help="torch device for inference")
    p.add_argument("--no-keys", action="store_true",
                   help="never emit keypresses (pure status mode)")
    p.add_argument("--relay-host", default="127.0.0.1")
    p.add_argument("--relay-port", type=int, default=5556)
    args = p.parse_args(argv)

    cfg = _load_runtime_config(args.runtime_config)
    cars_cfg = _load_cars_config(Path("configs/cars.json"))
    context = int(cfg["telemetry"]["context_ticks"])

    mcfg = ModelConfig(
        feature_dim=FEATURE_DIM,
        context=context,
        dim=cfg["model"]["dim"],
        num_layers=cfg["model"]["num_layers"],
        num_heads=cfg["model"]["num_heads"],
        ffn_dim=cfg["model"]["ffn_dim"],
        ordinal_vocab=cfg["model"]["ordinal_vocab_initial"],
        ordinal_embed_dim=cfg["model"]["ordinal_embed_dim"],
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[infer] device: {device}")

    cp = CheckpointPaths.for_global()
    ordinal_table = OrdinalTable(mcfg.ordinal_vocab)
    idx_d = load_embedding_index(cp.embedding_index)
    if idx_d:
        ordinal_table = OrdinalTable.from_dict(idx_d, mcfg.ordinal_vocab)
        print(f"[infer] loaded ordinal_index: {len(ordinal_table)} cars known")

    sd = load_state(cp.latest, map_location=device)
    model = _model_from_state_dict(mcfg, sd.get("model") if sd else None, device)
    print(f"[infer] model params: {model.num_parameters():,}, init from {'checkpoint' if sd else 'random'}")

    subscriber = RelaySubscriber(host=args.relay_host, port=args.relay_port)
    print(f"[infer] subscribing to relay {args.relay_host}:{args.relay_port}", flush=True)

    # Read-only consumer of per_car_state.json (the telemetry process is the
    # sole writer). Re-loaded periodically so a freshly-detected auto_gear
    # count takes effect without an inference restart.
    per_car_state = PerCarStateStore()

    # Per-decision jsonl for the dashboard. Telemetry process owns the
    # parquet log; inference now records only what it decided.
    decisions_dir = Path("data/metrics")
    decisions_dir.mkdir(parents=True, exist_ok=True)
    decisions_fh = (decisions_dir / "decisions.jsonl").open("a", encoding="utf-8", buffering=1)

    vk: VirtualKeyboard | None = None
    if not args.no_keys:
        vk = VirtualKeyboard.from_config(args.keybinds)

    tracker = CarTracker(context, per_car_state_store=per_car_state)
    reloader = HotReloader(cp.latest)

    observe_seconds = float(cfg["inference"]["observe_seconds_on_new_car"])
    max_entropy_frac = float(cfg["inference"]["max_entropy_fraction_for_active"])
    max_entropy = math.log(3) * max_entropy_frac
    shift_cooldown_ms = int(cfg["inference"]["shift_cooldown_ms"])
    min_shift_confidence = float(cfg["inference"].get("min_shift_confidence", 0.0))
    exclude_reverse = bool(cfg["inference"]["exclude_reverse"])
    clutch_mode = cfg.get("clutch_mode", "manual_no_clutch")

    # RL config (dormant when rl.enabled=false)
    rl_cfg = cfg.get("rl") or {}
    rl_enabled = bool(rl_cfg.get("enabled", False))
    default_mode = str(rl_cfg.get("default_mode_after_observe", "proposing")).lower()
    rl_mode = _read_rl_mode(default_mode)
    heuristic_cfg = HeuristicConfig.from_runtime(cfg) if rl_enabled else None
    # Safety overrides are reward-shaped except for clutch-disengaged:
    # over_rev / under_rev are handled by ``reward.py`` (two-signal
    # ``_component_over_rev`` + ``upshift_rpm_proximity``).
    # Exploration schedule: ε reads from train.json's rl_events_total so the
    # decay tracks training progress, not inference wall time.
    exploration_cfg = rl_cfg.get("exploration", {})
    bias_hold_when_hold = float(exploration_cfg.get(
        "bias_toward_hold_when_greedy_hold", 0.70))
    rng = np.random.default_rng()
    if rl_enabled:
        print(f"[infer] rl.enabled=true; mode={rl_mode} (default after observe: {default_mode})",
              flush=True)

    # Recent entropy buffer for the "entropy < threshold" gate
    recent_entropy: deque[float] = deque(maxlen=63)  # ~1 s at 62.5 Hz

    last_shift_ms: dict[int, int] = {}    # per car_ordinal -> last shift TimestampMS
    # Per-car post-shift lock window. Set after each emitted shift to
    # `ts_ms + lock_ms_for_action(...)`. The cooldown gate below uses
    # this when rl_enabled+heuristic_cfg is present; falls back to
    # inference.shift_cooldown_ms otherwise.
    lock_until_ms_by_car: dict[int, int] = {}
    # Last emitted shift direction per car (ACTION_UP / ACTION_DOWN
    # or 0 if none yet). Anti-flip-flop gate below refuses opposite-
    # direction shifts within heuristic_cfg.anti_flipflop_ms of the
    # last emitted shift. Same-direction shifts pass through.
    last_shift_direction_by_car: dict[int, int] = {}
    # expected_gear tracks the gear we will be in once pending in-flight shifts
    # land. With cooldown=0 the model can fire a second DOWN before telemetry
    # reflects the first one (gear==11 not yet observed). Without this, two
    # rapid DOWN presses from gear 2 land us in reverse (gear 0). The gate
    # below uses expected_gear -- which decrements at emit time -- to prevent
    # ever crossing into reverse.
    expected_gear_by_car: dict[int, int] = {}
    last_emit_ms_by_car: dict[int, int] = {}
    SHIFT_IN_FLIGHT_MS = 200  # how long after an emit to trust expected over telemetry
    last_status_t: float = 0.0
    stop = threading.Event()

    def _on_shutdown(*_: object) -> None:
        print("\n[infer] shutting down ...", flush=True)
        stop.set()
        subscriber.stop()
        # Release keys FIRST -- never leave the clutch pressed if a shift
        # sequence was in flight when the signal arrived.
        if vk is not None:
            vk.close()
        try:
            decisions_fh.close()
        except Exception:
            pass

    signal.signal(signal.SIGINT, _on_shutdown)
    # Windows: CTRL_BREAK_EVENT from a CREATE_NEW_PROCESS_GROUP parent
    # (the dashboard supervisor) maps to SIGBREAK. This is how we get
    # graceful shutdown rather than a hard TerminateProcess.
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_shutdown)

    try:
        for tick in subscriber.iter_ticks():
            if stop.is_set():
                break
            f = tick.fields
            ordinal = int(f.get("car_ordinal", 0))
            ts_ms = int(f.get("timestamp_ms", 0))
            in_race = int(f.get("is_race_on", 0)) == 1

            state, builder, ring = tracker.get_or_create(ordinal)
            tracker.note_seen(ordinal, tick.recv_ns, ts_ms)
            populate_car_state_from_tick(state, tick)

            # Per-car config overrides (gear_count, clutch_mode, name)
            car_cfg = cars_cfg.get(ordinal)
            if car_cfg:
                cfg_gear_count = int(car_cfg.get("gear_count", 0))
                if cfg_gear_count > 0:
                    state.observed_max_gear = max(state.observed_max_gear, cfg_gear_count)
                car_name_override = car_cfg.get("name")
                clutch_mode_for_car = car_cfg.get("clutch_mode", clutch_mode)
            else:
                car_name_override = None
                clutch_mode_for_car = clutch_mode

            # Resolve effective top gear EVERY tick (not only in the ready
            # branch) so the status writer below doesn't trip an
            # UnboundLocalError when ready is False. Priority chain:
            # override > auto > observed_in_session > ABS_MAX_GEAR.
            ABS_MAX_GEAR = 10
            override_gear = int(car_cfg.get("gear_count", 0)) if car_cfg else 0
            auto_rec = per_car_state.get(ordinal)
            auto_gear = auto_rec.auto_gear_count if auto_rec else 0
            if override_gear > 0:
                top_gear = override_gear
            elif auto_gear > 0:
                top_gear = auto_gear
            elif state.observed_max_gear > 1:
                top_gear = state.observed_max_gear
            else:
                top_gear = ABS_MAX_GEAR

            # Ensure ordinal has a row
            row, is_new = ordinal_table.get_or_assign(ordinal)
            if is_new and sd is not None:
                ordinal_table.initialize_new_row(model, row)
            state.embedding_row_id = row

            features = builder.update(tick)  # also pushes torque-curve samples
            ring.append(tick)

            # Update peak_power_rpm occasionally
            if len(state.torque_curve_rpm) >= 64 and (len(state.torque_curve_rpm) % 64 == 0):
                state.update_peak_power_rpm()

            # ---- decide whether to act ----
            action = ACTION_HOLD
            confidence = float("nan")
            entropy = float("nan")
            mode = 0  # 0=observing, 1=active

            gear = int(f.get("gear", 0))
            is_shifting_now = gear == GEAR_SHIFTING_TRANSIENT
            gear_ok = (gear >= 1 and gear != GEAR_SHIFTING_TRANSIENT)
            if exclude_reverse and gear <= 0:
                gear_ok = False

            ready = (
                in_race
                and gear_ok
                and not is_shifting_now
                and len(ring) == context
                and state.engine_max_rpm > 0
            )

            if ready:
                # Build car conditioning
                scalars = torch.from_numpy(car_conditioning_scalars(state)).unsqueeze(0).to(device)
                ord_row = torch.tensor([row], device=device, dtype=torch.long)
                dt_id = torch.tensor([state.drivetrain_type], device=device, dtype=torch.long)
                cls_id = torch.tensor([min(state.car_class, mcfg.class_vocab - 1)], device=device, dtype=torch.long)
                feats_seq = _features_from_ring(ring, state)
                x = torch.from_numpy(feats_seq).unsqueeze(0).to(device)

                with torch.no_grad():
                    out = model(x, ord_row, dt_id, cls_id, scalars)
                logits = out["shift_logits"][0]
                probs = torch.softmax(logits, dim=-1)
                p_arr = probs.detach().cpu().numpy()
                entropy = float(-(p_arr * np.log(p_arr + 1e-9)).sum())
                action_idx = int(np.argmax(p_arr))
                confidence = float(p_arr[action_idx])
                recent_entropy.append(entropy)

                # observe/active gate
                sess_s = tracker.session_seconds_on(ordinal, tick.recv_ns)
                mean_e = sum(recent_entropy) / len(recent_entropy) if recent_entropy else float("inf")
                # If the car is already known to the trained embedding table
                # (we've seen it before and is_new=False on row lookup), skip
                # the OBSERVING window -- the model already has weights for
                # this car. is_new was set above when we called get_or_assign.
                car_already_trained = not is_new and sd is not None

                if rl_enabled:
                    # RL path: OBSERVING -> PROPOSING or DRIVING based on
                    # dashboard-set rl_mode. Entropy gate is bypassed -- the
                    # RL policy doesn't need to be confident the same way a
                    # BC classifier does.
                    leaving_observing = (sess_s >= observe_seconds or car_already_trained)
                    if not leaving_observing or rl_mode == "observing":
                        mode = MODE_OBSERVING
                    elif rl_mode == "driving":
                        mode = MODE_DRIVING
                    else:
                        mode = MODE_PROPOSING

                    # Epsilon-greedy override of the greedy choice. ε reads
                    # from the live RL events_total in train.json so the
                    # decay schedule tracks training progress.
                    if mode in (MODE_PROPOSING, MODE_DRIVING):
                        ts = read_train_status() or {}
                        events_total = int(ts.get("rl_events_total", 0))
                        if mode == MODE_DRIVING:
                            eps = _eps_schedule(
                                exploration_cfg, events_total, "driving")
                        else:
                            eps = _eps_schedule(
                                exploration_cfg, events_total, "proposing")
                        if rng.random() < eps:
                            greedy = action_idx
                            if greedy == ACTION_HOLD:
                                # Bias toward HOLD when greedy is HOLD --
                                # don't randomly shift during a straight.
                                u = rng.random()
                                if u < bias_hold_when_hold:
                                    action_idx = ACTION_HOLD
                                elif u < bias_hold_when_hold + (1 - bias_hold_when_hold) / 2:
                                    action_idx = ACTION_UP
                                else:
                                    action_idx = ACTION_DOWN
                            else:
                                action_idx = int(rng.integers(0, 3))
                elif (sess_s >= observe_seconds or car_already_trained) and mean_e < max_entropy:
                    mode = MODE_ACTIVE

                # cooldown gate. With heuristic_cfg present (RL path) the
                # post-shift lock window comes from lock_ms_for_action --
                # per-action cooldowns (post_shift_grace_ms=350,
                # kickdown=450, brake=500, gear<=2 yoyo floor 800).
                # Falls back to a single shift_cooldown_ms otherwise.
                cool_ok = True
                if heuristic_cfg is not None:
                    cool_ok = ts_ms >= lock_until_ms_by_car.get(ordinal, 0)
                else:
                    last_ms = last_shift_ms.get(ordinal)
                    if last_ms is not None and (ts_ms - last_ms) < shift_cooldown_ms:
                        cool_ok = False

                # Compute the effective gear we'll be in once pending shifts
                # land. If we recently emitted, trust expected; otherwise
                # snap to live telemetry (re-syncs if user shifted manually).
                last_emit = last_emit_ms_by_car.get(ordinal)
                shift_in_flight = (last_emit is not None) and ((ts_ms - last_emit) < SHIFT_IN_FLIGHT_MS)
                if shift_in_flight and gear != GEAR_SHIFTING_TRANSIENT:
                    eff_gear = expected_gear_by_car.get(ordinal, gear)
                else:
                    eff_gear = gear
                    expected_gear_by_car[ordinal] = gear

                # sanity gates (use eff_gear). top_gear was resolved above
                # so it's defined whether or not we entered this branch.
                # The game is the final authority -- if we try to upshift past
                # the real top, the keypress is a no-op and expected_gear
                # re-syncs after SHIFT_IN_FLIGHT_MS.
                up_ok = (action_idx == ACTION_UP) and (eff_gear < top_gear)
                down_ok = (action_idx == ACTION_DOWN) and (eff_gear >= 2)

                # confidence gate. Two symmetric bypasses for cases where
                # the model's argmax wavers between {UP, HOLD} or {DOWN,
                # HOLD} and confidence never sustains >= 0.85 -- without
                # the bypasses, every wavering proposal gets silently
                # dropped and the car gets stuck.
                #   * UP bypass: rpm >= upshift_bypass_at_rev_limit_pct
                #     * rev_lim (at the limiter, UP intent is obvious).
                #   * DOWN bypass: rpm <= downshift_bypass_at_low_rpm_pct
                #     * rev_lim (engine bogging in too-tall gear, DOWN
                #     intent is obvious).
                conf_ok = confidence >= min_shift_confidence
                if heuristic_cfg is not None and action_idx in (ACTION_UP, ACTION_DOWN):
                    _rev_lim_for_conf = effective_rev_limit_rpm(state)
                    _rpm_now_for_conf = float(f.get("current_engine_rpm", 0.0))
                    if _rev_lim_for_conf > 0:
                        up_bypass = (
                            action_idx == ACTION_UP
                            and _rpm_now_for_conf >= heuristic_cfg.upshift_bypass_at_rev_limit_pct * _rev_lim_for_conf
                        )
                        down_bypass = (
                            action_idx == ACTION_DOWN
                            and _rpm_now_for_conf <= heuristic_cfg.downshift_bypass_at_low_rpm_pct * _rev_lim_for_conf
                        )
                        if up_bypass or down_bypass:
                            conf_ok = True

                # Keyboard busy gate: if a shift sequence is already pressing
                # keys, drop this emission. Honors real keypress latency
                # without imposing an artificial time cooldown.
                kbd_busy = (vk is not None) and vk.is_busy()

                # RL mode redefines what "ready to act" means. Confidence
                # gate is dropped in RL (Q-values, not classifier probs);
                # keypress emission is gated by mode == DRIVING.
                if rl_enabled:
                    can_emit_keys = (mode == MODE_DRIVING)
                    proposing = (mode == MODE_PROPOSING)
                else:
                    can_emit_keys = (mode == MODE_ACTIVE)
                    proposing = False

                # Clutch gate: clutch-in (drivetrain disengaged) decouples
                # engine RPM from wheel speed, making any model-proposed
                # UP/DOWN meaningless. Suppress keypresses regardless of
                # mode/safety.
                clutch_norm = float(f.get("clutch", 0)) / 255.0
                clutch_disengaged = clutch_norm > 0.5

                # Safety overrides: clutch_disengaged (clutch-in) is the
                # only inference-side hard block. Over-rev / under-rev are
                # reward-shaped instead -- the model learns the boundary
                # from gradients rather than being prevented from
                # exploring near it.
                safety_override = None
                if clutch_disengaged and action_idx in (ACTION_UP, ACTION_DOWN):
                    safety_override = "clutch_disengaged"
                    action_idx = ACTION_HOLD
                    up_ok = False
                    down_ok = False

                # Anti-flip-flop: reject opposite-direction shifts within
                # heuristic_cfg.anti_flipflop_ms of the last emitted
                # shift. Same-direction shifts (UP after UP) pass.
                if (heuristic_cfg is not None
                        and action_idx in (ACTION_UP, ACTION_DOWN)):
                    last_dir = last_shift_direction_by_car.get(ordinal, 0)
                    last_ms_dir = last_shift_ms.get(ordinal, 0)
                    if (last_dir != 0 and last_dir != action_idx
                            and (ts_ms - last_ms_dir) < heuristic_cfg.anti_flipflop_ms):
                        safety_override = "anti_flipflop"
                        action_idx = ACTION_HOLD
                        up_ok = False
                        down_ok = False

                if can_emit_keys and cool_ok and conf_ok and not kbd_busy \
                        and (up_ok or down_ok):
                    action = action_idx
                    last_shift_ms[ordinal] = ts_ms
                    last_emit_ms_by_car[ordinal] = ts_ms
                    last_shift_direction_by_car[ordinal] = action_idx
                    # Update v8.2 per-action lock window when running RL.
                    # `reason` is the inference-side approximation -- we
                    # didn't actually invoke the heuristic to label this
                    # decision; "kickdown" for DOWN gives the safer
                    # (longer) lock, "up" for UP gives post_shift_grace_ms.
                    if heuristic_cfg is not None:
                        reason_for_lock = "up" if action == ACTION_UP else "kickdown"
                        lock_ms = lock_ms_for_action(
                            action=action, reason=reason_for_lock,
                            gear=eff_gear, cfg=heuristic_cfg)
                        lock_until_ms_by_car[ordinal] = ts_ms + lock_ms
                    if action == ACTION_UP:
                        expected_gear_by_car[ordinal] = min(top_gear, eff_gear + 1)
                    else:
                        expected_gear_by_car[ordinal] = max(1, eff_gear - 1)
                    if vk is not None:
                        if action == ACTION_UP:
                            if clutch_mode_for_car == "manual_with_clutch":
                                press = int(out["clutch_press_ms"].item())
                                rel = int(out["clutch_release_ms"].item())
                                vk.clutched_upshift(clutch_press_ms=press, clutch_release_ms=rel)
                            else:
                                vk.upshift()
                        else:
                            if clutch_mode_for_car == "manual_with_clutch":
                                press = int(out["clutch_press_ms"].item())
                                rel = int(out["clutch_release_ms"].item())
                                vk.clutched_downshift(clutch_press_ms=press, clutch_release_ms=rel)
                            else:
                                vk.downshift()
                elif proposing and (up_ok or down_ok) and not kbd_busy:
                    # PROPOSING: record the model's proposed action; no
                    # keypress fires. action stays HOLD for keypress
                    # purposes but the dashboard receives the proposal.
                    action = ACTION_HOLD
                else:
                    action = ACTION_HOLD

            # ---- decision record (sparse: only ticks where we considered
            # acting). Telemetry process owns the dense parquet log.
            if ready:
                record = {
                    "t": time.time(),
                    "recv_ns": int(tick.recv_ns),
                    "car_ordinal": ordinal,
                    "ts_ms": ts_ms,
                    "gear": gear,
                    "rpm": float(f.get("current_engine_rpm", 0.0)),
                    "speed": float(f.get("speed", 0.0)),
                    "action": int(action),
                    "confidence": float(confidence) if confidence == confidence else None,
                    "entropy": float(entropy) if entropy == entropy else None,
                    "mode": int(mode),
                }
                if rl_enabled:
                    # Surface the model's *proposed* action even when it
                    # was suppressed (PROPOSING mode) or vetoed (safety
                    # floor). The dashboard's disagreement panel reads this.
                    record["proposed_action"] = int(action_idx)
                    if safety_override:
                        record["safety_override"] = safety_override
                try:
                    decisions_fh.write(json.dumps(record) + "\n")
                except Exception:
                    pass

            # ---- hot reload ----
            if reloader.check():
                new_sd = load_state(cp.latest, map_location=device)
                if new_sd is not None:
                    new_model = _model_from_state_dict(mcfg, new_sd.get("model"), device)
                    # smoke test
                    try:
                        with torch.no_grad():
                            _ = new_model(
                                torch.zeros(1, context, FEATURE_DIM, device=device),
                                torch.zeros(1, dtype=torch.long, device=device),
                                torch.zeros(1, dtype=torch.long, device=device),
                                torch.zeros(1, dtype=torch.long, device=device),
                                torch.zeros(1, mcfg.car_scalar_dim, device=device),
                            )
                        model = new_model
                        print(f"[infer] hot-reloaded weights from {cp.latest}")
                    except Exception as e:
                        print(f"[infer] rejected hot-reload: {e}")
                    new_idx_d = load_embedding_index(cp.embedding_index)
                    if new_idx_d:
                        ordinal_table = OrdinalTable.from_dict(new_idx_d, mcfg.ordinal_vocab)

            # ---- status snapshot every 0.2 s ----
            now = time.monotonic()
            if now - last_status_t > 0.2:
                last_status_t = now
                stats = subscriber.stats()
                # Refresh per-car state from disk. Telemetry process
                # writes every ~5 s; we re-read at status cadence so a
                # newly-detected gear is picked up within 200 ms.
                per_car_state.load()
                # Pick up dashboard-initiated mode changes (engage/disengage)
                # at status cadence -- 200 ms latency from click to live.
                if rl_enabled:
                    rl_mode = _read_rl_mode(default_mode)
                write_infer_status({
                    "device": str(device),
                    "car_ordinal": ordinal,
                    "car_name": car_name_override or f"car_ordinal {ordinal}",
                    "car_gear_count": top_gear if (car_cfg and car_cfg.get("gear_count")) else None,
                    "in_race": in_race,
                    "rpm": float(f.get("current_engine_rpm", 0.0)),
                    "max_rpm": float(f.get("engine_max_rpm", 0.0)),
                    "gear": gear,
                    "speed": float(f.get("speed", 0.0)),
                    "accel": int(f.get("accel", 0)),
                    "brake": int(f.get("brake", 0)),
                    "clutch": int(f.get("clutch", 0)),
                    "observed_max_gear": state.observed_max_gear,
                    "peak_power_rpm_est": state.peak_power_rpm_estimate,
                    # Live optimal-gear-at-current-speed indicator. Same
                    # math the model sees via `gear_delta_from_optimal`
                    # feature. Falls back to 0 when ratios are sparse
                    # (cold start) -- the UI then shows "—".
                    "optimal_gear": _optimal_gear_at_speed(
                        speed_ms=float(f.get("speed", 0.0)),
                        target_rpm=(state.peak_power_rpm_estimate
                                    or (0.85 * state.engine_max_rpm if state.engine_max_rpm > 0 else 0.0)),
                        rpm_per_speed=state.rpm_per_speed,
                        rev_limit_rpm=effective_rev_limit_rpm(state) or state.engine_max_rpm,
                        top_gear=max(state.observed_max_gear, 1),
                    ),
                    "ring_size": len(ring),
                    "session_seconds_on_car": tracker.session_seconds_on(ordinal, tick.recv_ns),
                    "mode": mode,
                    "last_action": action if ready else -1,
                    "confidence": confidence,
                    "entropy": entropy,
                    "relay_stats": stats,
                    "clutch_mode": clutch_mode,
                    "no_keys": bool(args.no_keys),
                    "rl_enabled": rl_enabled,
                    "rl_mode": rl_mode if rl_enabled else None,
                })
    finally:
        subscriber.stop()
        if vk is not None:
            vk.close()
        try:
            decisions_fh.close()
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------------------
# helper
# ---------------------------------------------------------------------------

def _features_from_ring(ring: "deque[TickRecord]", state: CarState) -> np.ndarray:
    """Rebuild a [T, F] feature matrix by replaying the ring through a
    fresh FeatureBuilder. A fresh builder is used so the live builder
    isn't mutated by this read.

    All CarState fields read by the feature emission path
    (``rpm_per_speed``, ``observed_rev_limit_rpm``, ``rev_limit_verified``)
    must be copied -- without them the ``gear_delta_from_optimal`` and
    ``rpm_consistency`` features read 0 at inference even when the live
    state has populated values.
    """
    fresh = CarState(
        car_ordinal=state.car_ordinal,
        engine_max_rpm=state.engine_max_rpm,
        engine_idle_rpm=state.engine_idle_rpm,
        drivetrain_type=state.drivetrain_type,
        num_cylinders=state.num_cylinders,
        car_class=state.car_class,
        car_performance_index=state.car_performance_index,
        observed_max_gear=state.observed_max_gear,
        peak_power_rpm_estimate=state.peak_power_rpm_estimate,
        observed_rev_limit_rpm=state.observed_rev_limit_rpm,
        rev_limit_verified=state.rev_limit_verified,
    )
    fresh.rpm_per_speed = dict(state.rpm_per_speed)
    sb = FeatureBuilder(fresh)
    feats = [sb.update(t) for t in ring]
    return np.stack(feats).astype(np.float32)


if __name__ == "__main__":
    sys.exit(main())
