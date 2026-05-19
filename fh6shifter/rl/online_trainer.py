"""Online RL training loop.

Lives separately from train.py so the supervised path stays untouched when
rl.enabled=false. Entry point: `run_online_training(args, cfg)`.

Loop:
  1. Value calibration (once): rescale the Q-head against the warm-start
     BC policy so argmax matches under non-unit kl_temperature.
  2. EWC anchor build (once): snapshot the backbone anchor + compute the
     diagonal Fisher.
  3. Online step (loop): poll parquet, detect shifts + pseudo events,
     score with reward.py, push to replay, train via dqn.dqn_step.
"""

from __future__ import annotations

import json
import signal
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..checkpoints import (
    CheckpointPaths, atomic_save, load_embedding_index, load_state,
    save_embedding_index,
)
from ..features import (
    CarState, FeatureBuilder, FEATURE_DIM, GEAR_SHIFTING_TRANSIENT,
    car_conditioning_scalars, detect_shift_events,
    effective_rev_limit_rpm, populate_car_state_from_tick,
)
from ..heuristic import HeuristicConfig
from ..model import ModelConfig, OrdinalTable, ShifterTransformer
from ..per_car_state import PerCarStateStore
from ..reward import RewardConfig, ShiftWindow, compute_reward
from ..status import write_train_status
from ..telemetry import TickRecord
from .dqn import DQNStepConfig, dqn_step, freeze_clone, make_target_model, polyak_update
from .ewc import (
    FisherBatch, compute_diagonal_fisher, load_anchor, load_fisher,
    save_anchor, save_fisher, snapshot_anchor,
)
from .replay import PrioritizedReplayBuffer, Transition
from .value_calibration import CalibrationBatch, calibrate_q_head


# ---------------------------------------------------------------------------
# Per-car streaming state
# ---------------------------------------------------------------------------

@dataclass
class CarStream:
    """Tracks ticks, the FeatureBuilder, and last-shift timing for one car.

    The reward computation needs the tick AHEAD of the shift to measure the
    post-window, so we buffer enough history for that look-ahead. Default
    buffer = 4 * context = 256 ticks (~4 seconds at 62.5 Hz).
    """
    ordinal: int
    state: CarState
    builder: FeatureBuilder
    ticks: list[TickRecord]                 # bounded ring (rolling buffer)
    feats: list[np.ndarray]                 # parallel to ticks; FeatureBuilder outputs
    last_shift_ts_ms: int | None = None
    last_pseudo_ts_ms: int | None = None    # to enforce pseudo_event_min_dt_ticks
    events_processed: int = 0


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_online_training(args, cfg: dict) -> int:
    """Run the full calibration -> anchor-build -> online-loop pipeline.
    Blocks until SIGINT / SIGBREAK. Returns process exit code."""
    rl_cfg = cfg["rl"]
    train_cfg = rl_cfg["training"]
    reward_cfg = RewardConfig.from_runtime(cfg)
    heuristic_cfg = HeuristicConfig.from_runtime(cfg)
    context = int(cfg["telemetry"]["context_ticks"])

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[rl] device: {device}")

    # ---- model + warm-start checkpoint ----
    mcfg = ModelConfig(
        feature_dim=FEATURE_DIM, context=context,
        dim=cfg["model"]["dim"], num_layers=cfg["model"]["num_layers"],
        num_heads=cfg["model"]["num_heads"], ffn_dim=cfg["model"]["ffn_dim"],
        ordinal_vocab=cfg["model"]["ordinal_vocab_initial"],
        ordinal_embed_dim=cfg["model"]["ordinal_embed_dim"],
        dropout=float(train_cfg.get("dropout_rl", 0.05)),
    )

    cp = CheckpointPaths.for_global()
    model = ShifterTransformer(mcfg).to(device)
    sd = load_state(cp.latest, map_location=device)
    if sd is None or sd.get("model") is None:
        print("[rl] FATAL: no warm-start checkpoint found at "
              f"{cp.latest}. Train supervised BC first.", flush=True)
        return 2
    try:
        model.load_state_dict(sd["model"])
    except Exception as e:
        # Older checkpoints may not have the dropout-aware state_dict keys;
        # try strict=False.
        print(f"[rl] state_dict strict load failed: {e}; trying strict=False")
        model.load_state_dict(sd["model"], strict=False)
    print(f"[rl] loaded warm-start checkpoint ({cp.latest})")

    # ---- ordinal table ----
    ordinal_table = OrdinalTable(mcfg.ordinal_vocab)
    idx = load_embedding_index(cp.embedding_index)
    if idx:
        ordinal_table = OrdinalTable.from_dict(idx, mcfg.ordinal_vocab)
        print(f"[rl] loaded ordinal_index ({len(ordinal_table)} cars known)")

    # ---- value calibration ----
    if bool(rl_cfg.get("value_calibration", {}).get("enabled", True)):
        _run_value_calibration(model, cfg, mcfg, device)

    # ---- EWC anchor + Fisher ----
    ewc_cfg = rl_cfg.get("ewc", {})
    ewc_anchor = None
    ewc_fisher = None
    if bool(ewc_cfg.get("enabled", True)):
        ewc_anchor, ewc_fisher = _build_or_load_ewc(model, cfg, mcfg, device)

    # ---- BC reference + target model ----
    bc_ref = freeze_clone(model)
    target_model = make_target_model(model) if rl_cfg["discount"] > 0 else None

    # ---- optimizer (per-param-group lr for backbone vs FiLM rows) ----
    optimizer = _build_optimizer(model, train_cfg)

    # ---- replay buffer ----
    replay_cfg = rl_cfg["replay"]
    persistence_path = Path(replay_cfg["persistence_path"])
    if persistence_path.exists():
        buf = PrioritizedReplayBuffer.load(
            persistence_path, context=context, feature_dim=FEATURE_DIM,
            scalar_dim=mcfg.car_scalar_dim,
            capacity=int(replay_cfg["capacity"]),
            alpha=float(replay_cfg["alpha"]),
            beta_start=float(replay_cfg["beta_start"]),
            beta_end=float(replay_cfg["beta_end"]),
            beta_anneal_events=int(replay_cfg["beta_anneal_events"]),
        )
        print(f"[rl] replay buffer loaded: {len(buf)} events from {persistence_path}")
    else:
        buf = PrioritizedReplayBuffer(
            capacity=int(replay_cfg["capacity"]), context=context,
            feature_dim=FEATURE_DIM, scalar_dim=mcfg.car_scalar_dim,
            alpha=float(replay_cfg["alpha"]),
            beta_start=float(replay_cfg["beta_start"]),
            beta_end=float(replay_cfg["beta_end"]),
            beta_anneal_events=int(replay_cfg["beta_anneal_events"]),
        )

    # ---- scanner + per-car streams ----
    from ..train import LogScanner, _row_to_tick, _load_cars_config
    scanner = LogScanner()
    cars_cfg = _load_cars_config(Path("configs/cars.json"))
    per_car_state = PerCarStateStore()
    streams: dict[int, CarStream] = {}
    last_replay_save = time.monotonic()
    last_ckpt = time.monotonic()
    events_total = 0
    steps_total = 0
    last_metrics: dict = {}

    # ---- metrics + status ----
    metrics_path = Path("data/metrics/rl.jsonl")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    rl_metrics_fh = metrics_path.open("a", encoding="utf-8", buffering=1)
    train_metrics_path = Path("data/metrics/rl_steps.jsonl")
    rl_steps_fh = train_metrics_path.open("a", encoding="utf-8", buffering=1)

    stop = threading.Event()

    def _shutdown(*_):
        print("\n[rl] shutting down ...", flush=True)
        stop.set()

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _shutdown)

    print("[rl] polling for log rows ...", flush=True)

    while not stop.is_set():
        new_rows = scanner.poll()
        admitted_this_cycle = 0
        pseudo_this_cycle = 0

        if new_rows:
            per_car_state.load()
            # Bucket by car ordinal
            by_car: dict[int, list[dict]] = defaultdict(list)
            for r in new_rows:
                by_car[int(r["car_ordinal"])].append(r)

            for ordinal, rows in by_car.items():
                stream = streams.get(ordinal)
                if stream is None:
                    stream = _init_stream(ordinal, rows, context, cars_cfg, per_car_state)
                    streams[ordinal] = stream
                rows.sort(key=lambda r: r["recv_ns"])
                for r in rows:
                    tick = _row_to_tick(r)
                    populate_car_state_from_tick(stream.state, tick)
                    feat = stream.builder.update(tick)
                    stream.ticks.append(tick)
                    stream.feats.append(feat)
                    # Cap stream length to keep memory bounded
                    cap = max(context * 8, reward_cfg.window_pre_ticks
                              + reward_cfg.window_post_ticks + context + 32)
                    if len(stream.ticks) > cap:
                        drop = len(stream.ticks) - cap
                        del stream.ticks[:drop]
                        del stream.feats[:drop]
                # Update peak power estimate periodically
                if len(stream.state.torque_curve_rpm) >= 64 and \
                   (len(stream.state.torque_curve_rpm) % 64 == 0):
                    stream.state.update_peak_power_rpm()

                # Detect events in this stream
                events = _detect_events_in_stream(
                    stream, reward_cfg, context,
                )
                for ev_kind, ev_idx, ev_direction in events:
                    transition = _try_build_transition(
                        stream=stream, shift_idx_in_stream=ev_idx,
                        direction=ev_direction, pseudo=(ev_kind == "pseudo"),
                        context=context, reward_cfg=reward_cfg, mcfg=mcfg,
                        cars_cfg=cars_cfg, model=model, ordinal_table=ordinal_table,
                        mode=_current_mode(cfg),
                    )
                    if transition is None:
                        continue
                    buf.add(transition)
                    events_total += 1
                    if transition.pseudo:
                        pseudo_this_cycle += 1
                    else:
                        admitted_this_cycle += 1
                    # Update last-shift timing
                    if ev_kind == "pseudo":
                        stream.last_pseudo_ts_ms = int(
                            stream.ticks[ev_idx].fields["timestamp_ms"])
                    else:
                        stream.last_shift_ts_ms = int(
                            stream.ticks[ev_idx].fields["timestamp_ms"])
                    # Event-level metrics line for dashboard
                    try:
                        rl_metrics_fh.write(json.dumps({
                            "t": time.time(),
                            "car_ordinal": transition.car_ordinal,
                            "action": int(transition.action),
                            "reward": float(transition.reward),
                            "components": transition.components,
                            "pseudo": bool(transition.pseudo),
                            "mode": transition.mode,
                            "buffer_size": len(buf),
                        }) + "\n")
                    except Exception:
                        pass

        # ---- training steps ----
        if len(buf) >= int(train_cfg["batch_size"]):
            for _ in range(int(train_cfg.get("updates_per_event", 4))):
                step_metrics = _train_one_step(
                    buf=buf, model=model, target_model=target_model,
                    bc_ref=bc_ref, optimizer=optimizer,
                    ewc_anchor=ewc_anchor, ewc_fisher=ewc_fisher,
                    rl_cfg=rl_cfg, events_seen=events_total,
                    train_cfg=train_cfg,
                )
                steps_total += 1
                last_metrics = step_metrics
                try:
                    rl_steps_fh.write(json.dumps({
                        "t": time.time(), "step": steps_total, **{
                            k: v for k, v in step_metrics.items()
                            if k != "td_error_per_sample"
                        },
                        "events_total": events_total,
                        "buffer_size": len(buf),
                        "epsilon_proposing": _current_epsilon(rl_cfg, events_total, "proposing"),
                        "epsilon_driving": _current_epsilon(rl_cfg, events_total, "driving"),
                        "lambda_bc": _current_lambda_bc(rl_cfg, events_total),
                    }) + "\n")
                except Exception:
                    pass
                # Polyak target update -- only relevant when discount > 0
                if target_model is not None:
                    polyak_update(model, target_model,
                                   float(rl_cfg["target_update"].get("tau", 0.005)))

        # ---- replay persistence ----
        now = time.monotonic()
        if now - last_replay_save > float(replay_cfg["persistence_interval_s"]):
            try:
                buf.save(persistence_path)
            except Exception as e:
                print(f"[rl] replay save failed: {e}")
            last_replay_save = now

        # ---- checkpoint ----
        if now - last_ckpt >= float(cfg["training"]["checkpoint_interval_s"]) \
                and steps_total > 0:
            try:
                wt = time.time()
                atomic_save(cp.latest, {
                    "model": model.state_dict(),
                    "model_cfg": mcfg.__dict__,
                    "training": {
                        "total_steps": steps_total,
                        "events_total": events_total,
                        "rl_enabled": True,
                    },
                    "wall_time": wt,
                })
                save_embedding_index(cp.embedding_index, ordinal_table.to_dict())
                # Per-car LoRA + meta backups. Re-uses the supervised
                # path's helper so the file format stays in lockstep.
                from ..train import (
                    _write_per_car_backups, _write_lora_norms_sidecar)
                lora_norms = _write_per_car_backups(
                    model, ordinal_table, per_car_state, wall_time=wt,
                )
                try:
                    _write_lora_norms_sidecar(lora_norms, wt)
                except Exception as e:
                    print(f"[rl] lora_norms sidecar write failed: {e}",
                          flush=True)
                last_ckpt = now
                print(f"[rl] checkpoint @ {steps_total} steps  "
                      f"events={events_total}  "
                      f"loss={last_metrics.get('loss_total', float('nan')):.3f}",
                      flush=True)
            except Exception as e:
                print(f"[rl] checkpoint save failed: {e}")

        # ---- status ----
        write_train_status(_status_payload(
            device=str(device),
            buffer=buf, events_total=events_total,
            steps_total=steps_total, last_metrics=last_metrics,
            rl_cfg=rl_cfg,
        ))

        time.sleep(float(args.poll_interval))

    # Final replay save
    try:
        buf.save(persistence_path)
    except Exception:
        pass
    try:
        rl_metrics_fh.close()
        rl_steps_fh.close()
    except Exception:
        pass
    return 0


# ---------------------------------------------------------------------------
# Value calibration step
# ---------------------------------------------------------------------------

def _run_value_calibration(model: ShifterTransformer, cfg: dict,
                            mcfg: ModelConfig, device: torch.device) -> None:
    """Run the calibration step; logs initial -> final loss and argmax agreement."""
    vc_cfg = cfg["rl"]["value_calibration"]
    steps = int(vc_cfg["steps"])
    if steps <= 0:
        return
    print(f"[rl] calibration: ({steps} steps, "
          f"tau={vc_cfg['kl_temperature']})", flush=True)

    # Synthetic batches drawn from existing parquet logs OR from a random
    # init if no logs exist yet. The calibration is mostly cosmetic at
    # tau=1.0; it still runs to validate the model forward path.
    batches = list(_calibration_batches_from_log(cfg, mcfg, device,
                                                    n_batches=max(steps, 1)))
    if not batches:
        print("[rl] WARN: no parquet log rows for calibration; skipping.",
              flush=True)
        return
    result = calibrate_q_head(
        model, batches,
        kl_temperature=float(vc_cfg["kl_temperature"]),
        lr=float(vc_cfg["lr"]),
        steps=steps, device=device,
    )
    print(f"[rl] calibration: loss {result.initial_loss:.4f} -> "
          f"{result.final_loss:.4f}, argmax_agreement={result.argmax_agreement:.3f}",
          flush=True)


def _calibration_batches_from_log(cfg: dict, mcfg: ModelConfig,
                                    device: torch.device, n_batches: int):
    """Lazy generator of CalibrationBatch tuples drawn from the existing
    parquet logs. Each batch holds B=16 random (car-balanced) windows of
    length context. Falls back to random data if no logs are available."""
    from ..train import LogScanner, _row_to_tick, _load_cars_config
    cars_cfg = _load_cars_config(Path("configs/cars.json"))
    context = mcfg.context
    scanner = LogScanner()
    # Single non-blocking sweep
    rows = scanner.poll()
    if not rows:
        print("[rl] no parquet rows available; calibration uses random data.",
              flush=True)
        for _ in range(n_batches):
            B = 16
            yield CalibrationBatch(
                x_seq=torch.randn(B, context, mcfg.feature_dim),
                ord_row=torch.zeros(B, dtype=torch.long),
                drivetrain_id=torch.zeros(B, dtype=torch.long),
                class_id=torch.zeros(B, dtype=torch.long),
                scalars=torch.zeros(B, mcfg.car_scalar_dim),
            )
        return
    # Bucket by car and build contiguous tick streams
    by_car: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_car[int(r["car_ordinal"])].append(r)
    per_car_state = PerCarStateStore()
    for _ in range(n_batches):
        B = 16
        x_list, ord_list, dt_list, cls_list, sc_list = [], [], [], [], []
        cars = [o for o, rs in by_car.items() if len(rs) >= context + 1]
        if not cars:
            yield CalibrationBatch(
                x_seq=torch.randn(B, context, mcfg.feature_dim),
                ord_row=torch.zeros(B, dtype=torch.long),
                drivetrain_id=torch.zeros(B, dtype=torch.long),
                class_id=torch.zeros(B, dtype=torch.long),
                scalars=torch.zeros(B, mcfg.car_scalar_dim),
            )
            continue
        rng = np.random.default_rng()
        for _ in range(B):
            ordinal = int(rng.choice(cars))
            rows_o = by_car[ordinal]
            rows_o.sort(key=lambda r: r["recv_ns"])
            # Build feature stream
            cs = CarState(car_ordinal=ordinal)
            populate_car_state_from_tick(cs, _row_to_tick(rows_o[0]))
            fb = FeatureBuilder(cs)
            feats: list[np.ndarray] = []
            for r in rows_o[: min(len(rows_o), context + 32)]:
                feats.append(fb.update(_row_to_tick(r)))
            if len(feats) < context:
                continue
            idx = int(rng.integers(context - 1, len(feats)))
            x = np.stack(feats[idx - context + 1: idx + 1]).astype(np.float32)
            scalars = car_conditioning_scalars(cs)
            x_list.append(torch.from_numpy(x))
            ord_list.append(0)  # null row at calibration time (no per-car learning)
            dt_list.append(int(cs.drivetrain_type))
            cls_list.append(min(int(cs.car_class), mcfg.class_vocab - 1))
            sc_list.append(torch.from_numpy(scalars))
        if not x_list:
            continue
        yield CalibrationBatch(
            x_seq=torch.stack(x_list),
            ord_row=torch.tensor(ord_list, dtype=torch.long),
            drivetrain_id=torch.tensor(dt_list, dtype=torch.long),
            class_id=torch.tensor(cls_list, dtype=torch.long),
            scalars=torch.stack(sc_list),
        )


# ---------------------------------------------------------------------------
# EWC anchor build
# ---------------------------------------------------------------------------

def _build_or_load_ewc(model: ShifterTransformer, cfg: dict, mcfg: ModelConfig,
                        device: torch.device):
    ewc_cfg = cfg["rl"]["ewc"]
    anchor_path = Path(ewc_cfg["anchor_path"])
    fisher_path = Path(ewc_cfg["fisher_path"])
    exempt_film = bool(ewc_cfg.get("exempt_film_rows", True))
    exempt_ord = bool(ewc_cfg.get("exempt_ordinal_embeddings", True))

    if anchor_path.exists() and fisher_path.exists():
        anchor = load_anchor(anchor_path)
        fisher = load_fisher(fisher_path)
        if anchor is not None and fisher is not None:
            print(f"[rl] EWC loaded from disk ({len(anchor)} anchored params)",
                  flush=True)
            return anchor, fisher

    print("[rl] EWC: computing anchor + Fisher ...", flush=True)
    anchor = snapshot_anchor(
        model, exempt_film_rows=exempt_film,
        exempt_ordinal_embeddings=exempt_ord,
    )
    batches = list(_calibration_batches_from_log(
        cfg, mcfg, device,
        n_batches=max(1, int(ewc_cfg["fisher_samples"]) // 16),
    ))
    fisher_batches = [
        FisherBatch(
            x_seq=b.x_seq, ord_row=b.ord_row,
            drivetrain_id=b.drivetrain_id, class_id=b.class_id,
            scalars=b.scalars,
        ) for b in batches
    ]
    fisher = compute_diagonal_fisher(
        model, fisher_batches,
        exempt_film_rows=exempt_film,
        exempt_ordinal_embeddings=exempt_ord,
        max_samples=int(ewc_cfg["fisher_samples"]),
    )
    save_anchor(anchor, anchor_path)
    save_fisher(fisher, fisher_path)
    print(f"[rl] EWC: saved anchor + Fisher to {anchor_path.parent}", flush=True)
    return anchor, fisher


# ---------------------------------------------------------------------------
# Online-loop helpers
# ---------------------------------------------------------------------------

def _init_stream(ordinal: int, rows: list[dict], context: int,
                  cars_cfg: dict, per_car_state: PerCarStateStore) -> CarStream:
    """Bootstrap a per-car stream from the first batch of rows."""
    from ..train import _row_to_tick
    state = CarState(car_ordinal=ordinal)
    if rows:
        populate_car_state_from_tick(state, _row_to_tick(rows[0]))
    # Apply per-car top-gear override + auto-detect
    top_gear = 0
    if cars_cfg.get(ordinal):
        top_gear = int(cars_cfg[ordinal].get("gear_count", 0))
    if top_gear == 0:
        rec = per_car_state.get(ordinal)
        if rec is not None:
            top_gear = int(rec.auto_gear_count)
    if top_gear > 0:
        state.observed_max_gear = max(state.observed_max_gear, top_gear)
    # Seed the empirical rev limit from per_car_state so reward.py's
    # over_rev component fires at the correct RPM right from the first
    # event of the session. Must seed BOTH observed_rev_limit_rpm AND
    # rev_limit_verified (strict semantics require verified=True for
    # effective_rev_limit_rpm() to return a non-zero value).
    rec = per_car_state.get(ordinal)
    if rec is not None and rec.observed_rev_limit_rpm > 0:
        state.observed_rev_limit_rpm = rec.observed_rev_limit_rpm
        if getattr(rec, "rev_limit_verified", False):
            state.rev_limit_verified = True
    # Seed empirical per-gear ratios (see train.py:build_samples_from_ticks
    # for rationale). Without this the L3 landing gate falls back to
    # naive gear/(gear+1) projection on every fresh online session.
    if rec is not None and getattr(rec, "rpm_per_speed", None):
        for g, r in rec.rpm_per_speed.items():
            if r > 0:
                state.rpm_per_speed[int(g)] = float(r)
    # Seed peak_power_rpm_estimate so the reward bands + optimal-gear
    # feature don't run for the first few minutes on the cold-start
    # 0.85 * engine_max_rpm fallback. Re-acquired live from the
    # torque curve as samples accumulate.
    if rec is not None and getattr(rec, "peak_power_rpm_estimate", 0.0) > 0:
        state.peak_power_rpm_estimate = float(rec.peak_power_rpm_estimate)
    return CarStream(
        ordinal=ordinal, state=state,
        builder=FeatureBuilder(state),
        ticks=[], feats=[], last_shift_ts_ms=None, last_pseudo_ts_ms=None,
    )


def _detect_events_in_stream(stream: CarStream, reward_cfg: RewardConfig,
                               context: int) -> list[tuple[str, int, str | None]]:
    """Find shift events + HOLD-at-redline pseudo events that have enough
    post-window inside the stream's tick buffer.

    Returns a list of (kind, idx_in_ticks, direction) tuples where:
        kind = "shift" or "pseudo"
        idx_in_ticks = index of the event tick within stream.ticks
        direction = "up" / "down" for shifts; None for pseudo
    Events whose post-window isn't fully buffered yet are deferred to a
    future call.
    """
    if len(stream.ticks) < context + reward_cfg.window_post_ticks + 2:
        return []
    events_out: list[tuple[str, int, str | None]] = []
    # Only emit events whose start_idx + window_post < len(ticks)
    cutoff = len(stream.ticks) - reward_cfg.window_post_ticks - 1

    # --- real shifts (use existing detector) ---
    detected = detect_shift_events(stream.ticks)
    last_emitted_idx = stream.events_processed
    # Track timestamps of real shifts we emit in THIS pass so the
    # pseudo-event rate-limit below sees them (without this, a pseudo
    # event at tick X+1 fires alongside a real shift at tick X because
    # stream.last_shift_ts_ms is still the previous-pass value).
    just_emitted_shift_ms: list[int] = []
    for ev in detected:
        if ev.t_start_idx <= last_emitted_idx:
            continue
        if ev.t_start_idx >= cutoff:
            break
        events_out.append(("shift", ev.t_start_idx, ev.direction))
        last_emitted_idx = ev.t_start_idx
        if 0 <= ev.t_start_idx < len(stream.ticks):
            just_emitted_shift_ms.append(int(
                stream.ticks[ev.t_start_idx].fields.get("timestamp_ms", 0)))
    stream.events_processed = last_emitted_idx

    # --- HOLD-at-redline pseudo events ---
    pseudo_min_dt = reward_cfg.pseudo_event_min_dt_ticks
    redline_pct = reward_cfg.pseudo_event_redline_pct
    last_real_or_pseudo_ms = max(
        stream.last_shift_ts_ms or 0,
        stream.last_pseudo_ts_ms or 0,
        max(just_emitted_shift_ms) if just_emitted_shift_ms else 0,
    )
    rev_lim = effective_rev_limit_rpm(stream.state)
    # Strict: pseudo events require a verified rev limit. Without one
    # we don't know where the "redline" is, and false pseudo events
    # would teach the model the wrong thing.
    if rev_lim <= 0:
        return events_out
    redline_rpm = redline_pct * rev_lim
    # Imminent-shift lookahead: pseudo events should NOT fire when a
    # real shift fires within the next `lookahead_ticks`. Otherwise
    # every legitimate redline pull generates a pseudo event for the
    # 250-500 ms gap between "RPM crossed 88%" and "shift fired" --
    # the model gets penalized for the natural pre-shift transient.
    lookahead_ticks = 32  # ~512 ms at 62.5 Hz
    upcoming_shift_indices = sorted(ev.t_start_idx for ev in detected)
    # Walk forward only over the un-emitted region
    start = max(context, last_emitted_idx + 1)
    for i in range(start, cutoff):
        f = stream.ticks[i].fields
        if int(f.get("gear", 0)) == GEAR_SHIFTING_TRANSIENT:
            continue
        if float(f.get("current_engine_rpm", 0)) < redline_rpm:
            continue
        # Skip if a real shift is imminent -- this tick is part of the
        # pre-shift transient, not a "stuck at redline" case.
        if any(i < si <= i + lookahead_ticks for si in upcoming_shift_indices):
            continue
        # Throttle gate is enforced in reward.compute_reward; skip cheap check.
        ts_ms = int(f.get("timestamp_ms", 0))
        if last_real_or_pseudo_ms and \
           (ts_ms - last_real_or_pseudo_ms) < pseudo_min_dt * 16:
            continue
        events_out.append(("pseudo", i, None))
        last_real_or_pseudo_ms = ts_ms

    # --- wrong-gear-hold pseudo events --------------------------------
    # Fires when the model has been sitting in a gear that doesn't
    # match `_optimal_gear_at_speed` for >= wrong_gear_hold_min_ticks
    # consecutive ticks at meaningful throttle. Same lookahead/rate-
    # limit/throttle filters as the redline pseudo so we don't fire
    # during pre-shift transients or coasting.
    from ..features import _optimal_gear_at_speed
    wgh_min_ticks = reward_cfg.wrong_gear_hold_min_ticks
    wgh_throttle_gate = reward_cfg.wrong_gear_hold_throttle_gate
    target_rpm = (
        stream.state.peak_power_rpm_estimate
        or (0.85 * stream.state.engine_max_rpm
            if stream.state.engine_max_rpm > 0 else 0.0)
    )
    top_gear_now = max(stream.state.observed_max_gear, 1)
    mismatch_streak = 0
    if wgh_min_ticks > 0 and target_rpm > 0 and stream.state.rpm_per_speed:
        for i in range(start, cutoff):
            f = stream.ticks[i].fields
            if int(f.get("gear", 0)) == GEAR_SHIFTING_TRANSIENT:
                mismatch_streak = 0
                continue
            accel_norm = float(f.get("accel", 0)) / 255.0
            if accel_norm < wgh_throttle_gate:
                mismatch_streak = 0
                continue
            current_gear = int(f.get("gear", 0))
            if current_gear < 1:
                mismatch_streak = 0
                continue
            speed_ms = float(f.get("speed", 0.0))
            optimal = _optimal_gear_at_speed(
                speed_ms=speed_ms, target_rpm=target_rpm,
                rpm_per_speed=stream.state.rpm_per_speed,
                rev_limit_rpm=rev_lim, top_gear=top_gear_now,
            )
            if optimal == 0 or current_gear == optimal:
                mismatch_streak = 0
                continue
            mismatch_streak += 1
            if mismatch_streak < wgh_min_ticks:
                continue
            # Skip if a real shift is imminent -- this mismatch is
            # about to be corrected by the model itself.
            if any(i < si <= i + lookahead_ticks for si in upcoming_shift_indices):
                continue
            ts_ms = int(f.get("timestamp_ms", 0))
            if last_real_or_pseudo_ms and \
               (ts_ms - last_real_or_pseudo_ms) < pseudo_min_dt * 16:
                continue
            events_out.append(("pseudo", i, None))
            last_real_or_pseudo_ms = ts_ms
            mismatch_streak = 0  # reset; require a new sustained period
    return events_out


def _try_build_transition(*, stream: CarStream, shift_idx_in_stream: int,
                            direction: str | None, pseudo: bool,
                            context: int, reward_cfg: RewardConfig,
                            mcfg: ModelConfig,
                            cars_cfg: dict, model: ShifterTransformer,
                            ordinal_table: OrdinalTable, mode: str
                            ) -> Transition | None:
    """Build a ShiftWindow, score it, and emit a Transition if admitted."""
    n = len(stream.ticks)
    pre = reward_cfg.window_pre_ticks
    post = reward_cfg.window_post_ticks
    lo = shift_idx_in_stream - pre
    hi = shift_idx_in_stream + post
    if lo < 0 or hi >= n:
        return None
    # Build window arrays
    rows = []
    for k in range(lo, hi + 1):
        f = stream.ticks[k].fields
        rows.append({
            "rpm": float(f.get("current_engine_rpm", 0.0)),
            "speed": float(f.get("speed", 0.0)),
            "accel": int(f.get("accel", 0)),
            "gear": int(f.get("gear", 0)),
            "timestamp_ms": int(f.get("timestamp_ms", 0)),
            "torque": float(f.get("torque", 0.0)),
            "is_race_on": int(f.get("is_race_on", 0)),
        })
    shift_idx_in_window = shift_idx_in_stream - lo
    # last_shift_dt_s
    last_ts = stream.last_shift_ts_ms
    cur_ts = int(stream.ticks[shift_idx_in_stream].fields["timestamp_ms"])
    last_shift_dt_s = float("inf")
    if last_ts is not None and last_ts > 0:
        last_shift_dt_s = max(0.0, (cur_ts - last_ts) / 1000.0)

    from .replay import Transition  # local import keeps circular-import risk low
    from ..reward import build_window_from_parquet_rows
    window = build_window_from_parquet_rows(
        rows, shift_idx_in_window, direction,
        engine_max_rpm=stream.state.engine_max_rpm,
        peak_power_rpm=stream.state.peak_power_rpm_estimate,
        last_shift_dt_s=last_shift_dt_s, pseudo=pseudo,
        engine_rev_limit_rpm=effective_rev_limit_rpm(stream.state),
        rpm_per_speed=stream.state.rpm_per_speed,
        top_gear=max(stream.state.observed_max_gear, 1),
    )
    result = compute_reward(window, reward_cfg)
    if not result.admitted:
        return None
    # Decision-time state_seq = last `context` ticks ending AT shift_idx - 1
    state_lo = shift_idx_in_stream - context
    if state_lo < 0:
        return None
    state_seq = np.stack(stream.feats[state_lo: shift_idx_in_stream]).astype(np.float32)
    if state_seq.shape[0] != context:
        return None
    # Resolve ordinal row
    row, is_new = ordinal_table.get_or_assign(stream.ordinal)
    if is_new:
        ordinal_table.initialize_new_row(model, row)
    scalars = car_conditioning_scalars(stream.state)
    # Action
    if pseudo:
        action = 0   # HOLD
    elif direction == "up":
        action = 1
    elif direction == "down":
        action = 2
    else:
        action = 0
    return Transition(
        state_seq=state_seq,
        car_ordinal=stream.ordinal,
        ordinal_row=row,
        drivetrain_id=int(stream.state.drivetrain_type),
        class_id=min(int(stream.state.car_class), mcfg.class_vocab - 1),
        scalars=scalars,
        action=action, reward=float(result.total),
        components=result.components,
        mode=mode, timestamp=time.time(),
        pseudo=pseudo,
        is_heuristic_row=False,
    )


# ---------------------------------------------------------------------------
# Training step wrapper
# ---------------------------------------------------------------------------

def _train_one_step(*, buf: PrioritizedReplayBuffer, model: ShifterTransformer,
                     target_model: ShifterTransformer | None,
                     bc_ref: ShifterTransformer | None,
                     optimizer: torch.optim.Optimizer,
                     ewc_anchor: dict | None, ewc_fisher: dict | None,
                     rl_cfg: dict, events_seen: int, train_cfg: dict
                     ) -> dict:
    batch = buf.sample(int(train_cfg["batch_size"]))
    step_cfg = DQNStepConfig(
        discount=float(rl_cfg["discount"]),
        double_dqn=bool(train_cfg.get("double_dqn", True)),
        bc_anchor_lambda=_current_lambda_bc(rl_cfg, events_seen),
        bc_anchor_kl_temperature=float(rl_cfg["bc_anchor"]["kl_temperature"]),
        ewc_lambda=float(rl_cfg["ewc"]["lambda"]),
        ewc_exempt_film_rows=bool(rl_cfg["ewc"].get("exempt_film_rows", True)),
        ewc_exempt_ordinal_embeddings=bool(
            rl_cfg["ewc"].get("exempt_ordinal_embeddings", True)),
        grad_clip_norm=float(train_cfg.get("grad_clip_norm", 1.0)),
    )
    metrics = dqn_step(
        online=model, target=target_model, bc_ref=bc_ref,
        optimizer=optimizer, batch=batch,
        ewc_anchor=ewc_anchor, ewc_fisher=ewc_fisher,
        config=step_cfg,
    )
    # Push TD priorities back
    buf.update_priorities(batch["indices"], metrics["td_error_per_sample"])
    return metrics


# ---------------------------------------------------------------------------
# Schedules + helpers
# ---------------------------------------------------------------------------

def _current_lambda_bc(rl_cfg: dict, events_seen: int) -> float:
    bc = rl_cfg["bc_anchor"]
    if not bool(bc.get("enabled", True)):
        return 0.0
    initial = float(bc["lambda_initial"])
    floor = float(bc["lambda_floor"])
    decay = max(1, int(bc["decay_events"]))
    frac = min(1.0, events_seen / decay)
    return max(floor, initial - frac * (initial - floor))


def _current_epsilon(rl_cfg: dict, events_seen: int, mode: str) -> float:
    exp = rl_cfg["exploration"]
    if mode == "driving":
        start = float(exp["epsilon_driving_start"])
        floor = float(exp["epsilon_driving_floor"])
        decay = max(1, int(exp["epsilon_driving_decay_events"]))
    else:
        start = float(exp["epsilon_proposing_start"])
        floor = float(exp["epsilon_proposing_floor"])
        decay = max(1, int(exp["epsilon_proposing_decay_events"]))
    frac = min(1.0, events_seen / decay)
    return max(floor, start - frac * (start - floor))


def _current_mode(cfg: dict) -> str:
    """Snapshot the user-controlled mode. Re-reads runtime.json on the
    next status push -- callers should read this per event."""
    return str(cfg.get("rl", {}).get("default_mode_after_observe", "proposing"))


def _build_optimizer(model: ShifterTransformer, train_cfg: dict) -> torch.optim.Optimizer:
    """Per-param-group LR: FiLM/ordinal rows train faster than the backbone."""
    backbone_lr = float(train_cfg["backbone_lr"])
    film_mul = float(train_cfg.get("film_lr_multiplier", 5.0))
    q_head_lr = float(train_cfg.get("q_head_lr", backbone_lr))
    weight_decay = float(train_cfg.get("weight_decay", 1e-5))

    film_names: list[str] = []
    q_head_names: list[str] = []
    backbone_names: list[str] = []
    for n, _ in model.named_parameters():
        if n.startswith("embed_ordinal") or "film" in n:
            film_names.append(n)
        elif n.startswith("head_shift"):
            q_head_names.append(n)
        else:
            backbone_names.append(n)
    name_to_param = dict(model.named_parameters())
    groups = [
        {"params": [name_to_param[n] for n in backbone_names], "lr": backbone_lr},
        {"params": [name_to_param[n] for n in film_names],
         "lr": backbone_lr * film_mul},
        {"params": [name_to_param[n] for n in q_head_names], "lr": q_head_lr},
    ]
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def _status_payload(*, device: str, buffer: PrioritizedReplayBuffer,
                     events_total: int, steps_total: int, last_metrics: dict,
                     rl_cfg: dict) -> dict:
    out: dict = {
        "device": device,
        "rl_enabled": True,
        "rl_events_total": events_total,
        "rl_steps_total": steps_total,
        "rl_buffer_size": len(buffer),
        "rl_buffer_capacity": buffer.capacity,
        "rl_mean_priority": buffer.mean_priority(),
        "rl_per_car_counts": buffer.per_car_counts(),
        "rl_lambda_bc": _current_lambda_bc(rl_cfg, events_total),
        "rl_epsilon_proposing": _current_epsilon(rl_cfg, events_total, "proposing"),
        "rl_epsilon_driving": _current_epsilon(rl_cfg, events_total, "driving"),
        # supervised-path keys retained for dashboard compatibility
        "use_user_labels": False,
        "alpha_heuristic": 0.0,
        "total_user_shifts": 0,
        "global_buffer_size": len(buffer),
        "total_steps": steps_total,
        "total_rows": 0,
        "total_samples": 0,
        "heuristic_upshifts_proposed": 0,
        "heuristic_upshifts_gated_by_landing": 0,
        "heuristic_upshifts_gated_fraction": 0.0,
        "known_cars": 0,
        "checkpoint_age_s": 0.0,
        "per_car_buffer_sizes": {},
        "last_loss": last_metrics.get("loss_total", float("nan")),
        "last_acc": float("nan"),
        "last_acc_hold": float("nan"),
        "last_acc_up": float("nan"),
        "last_acc_down": float("nan"),
        "last_batch_n_hold": 0, "last_batch_n_up": 0, "last_batch_n_down": 0,
        "last_batch_n_heuristic": 0, "last_batch_n_user": 0,
    }
    if last_metrics:
        out["rl_last_loss_total"] = last_metrics.get("loss_total", float("nan"))
        out["rl_last_loss_td"] = last_metrics.get("loss_td", float("nan"))
        out["rl_last_loss_bc_kl"] = last_metrics.get("loss_bc_kl", float("nan"))
        out["rl_last_loss_ewc"] = last_metrics.get("loss_ewc", float("nan"))
        out["rl_last_q_mean"] = last_metrics.get("q_mean", float("nan"))
        out["rl_last_reward_mean"] = last_metrics.get("reward_mean", float("nan"))
    return out
