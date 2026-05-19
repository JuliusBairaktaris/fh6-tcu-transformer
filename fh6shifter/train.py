"""Training process: imitation learning with shift-quality weighting.

Run as:
    python -m fh6shifter.train

Reads data/log/*.parquet, builds (state_seq, action, quality) samples from
detected shift events, trains the global backbone + FiLM + ordinal
embedding + per-car LoRA on head_shift. Saves checkpoints/global/latest.pt
atomically every --checkpoint-interval s, plus per-car backups under
checkpoints/per_car/{ord}/.

EWC anti-forgetting on the backbone is on by default (training.ewc in
runtime.json); anchor is shared with the RL path so a re-entered
supervised pass picks up whatever anchor RL already wrote.

See docs/ARCHITECTURE.md for the full design rationale.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .checkpoints import (
    CheckpointPaths, atomic_save, load_embedding_index, load_state,
    save_embedding_index, save_per_car_lora, save_per_car_meta,
)
from .features import (
    CarState, FeatureBuilder, FEATURE_DIM, GEAR_SHIFTING_TRANSIENT,
    QualityWeights, car_conditioning_scalars, detect_shift_events,
    effective_rev_limit_rpm,
    populate_car_state_from_tick, score_event,
)
from .heuristic import (
    HeuristicConfig, Heuristic, heuristic_decide,
    ACTION_HOLD, ACTION_UP, ACTION_DOWN,
)
from .log import iter_log_files
from .model import ModelConfig, OrdinalTable, ShifterTransformer
from .per_car_state import PerCarStateStore
from .rl.ewc import (
    FisherBatch, compute_diagonal_fisher, ewc_penalty, load_anchor,
    load_fisher, save_anchor, save_fisher, snapshot_anchor,
)
from .status import write_train_status
from .telemetry import TickRecord


# ---------------------------------------------------------------------------
# Sample construction
# ---------------------------------------------------------------------------

@dataclass
class TrainingSample:
    car_ordinal: int
    drivetrain_id: int
    class_id: int
    scalars: np.ndarray             # [5]
    x_seq: np.ndarray               # [T, F]
    action: int                     # 0/1/2
    quality: float                  # quality weight
    is_shift: bool                  # True if this sample sits at a shift trigger
    use_null_car: bool = False      # True for heuristic bootstrap samples (route via row 0)


def _row_to_tick(row_dict: dict) -> TickRecord:
    """Reconstruct a TickRecord-like dict from a logged row (subset of fields)."""
    fields = {
        "is_race_on": row_dict["is_race_on"],
        "timestamp_ms": row_dict["timestamp_ms"],
        "engine_max_rpm": row_dict["max_rpm"],
        "engine_idle_rpm": row_dict["idle_rpm"],
        "current_engine_rpm": row_dict["rpm"],
        "speed": row_dict["speed"],
        "torque": row_dict["torque"],
        "power": row_dict["power"],
        "boost": row_dict["boost"],
        "accel": row_dict["accel"],
        "brake": row_dict["brake"],
        "clutch": row_dict["clutch"],
        "gear": row_dict["gear"],
        "drivetrain_type": row_dict["drivetrain_type"],
        "num_cylinders": row_dict["num_cylinders"],
        "car_class": row_dict["car_class"],
        "car_performance_index": row_dict["car_performance_index"],
        "car_ordinal": row_dict["car_ordinal"],
    }
    return TickRecord(recv_ns=row_dict["recv_ns"], fields=fields)


def build_samples_from_ticks(
    ticks: list[TickRecord],
    context: int,
    weights: QualityWeights,
    quality_floor: float,
    quality_ceiling: float,
    hold_to_shift_ratio: int = 4,
    cars_cfg: dict[int, dict] | None = None,
    per_car_state: PerCarStateStore | None = None,
    heuristic_cfg: HeuristicConfig | None = None,
    use_user_labels: bool = True,
    heuristic_counters: dict[str, int] | None = None,
) -> list[TrainingSample]:
    """Build training samples from a contiguous tick history.

    Detects shift events, then emits:
      - One positive sample per event at t_start_idx with action=UP/DOWN.
      - `hold_to_shift_ratio` HOLD samples drawn uniformly from non-shift,
        non-reverse ticks across the same history.
    """
    if len(ticks) <= context:
        return []

    # Build car state by replaying through a FeatureBuilder
    ordinal = int(ticks[0].fields.get("car_ordinal", 0))
    car_state = CarState(car_ordinal=ordinal)
    populate_car_state_from_tick(car_state, ticks[0])
    # Apply per-car top-gear from override (cars.json gear_count) OR
    # auto-detected (per_car_state.json auto_gear_count). Override wins
    # so an explicit user value never gets bumped down by a stale auto.
    top_gear = 0
    if cars_cfg and ordinal in cars_cfg:
        top_gear = int(cars_cfg[ordinal].get("gear_count", 0))
    if top_gear == 0 and per_car_state is not None:
        rec = per_car_state.get(ordinal)
        if rec is not None:
            top_gear = int(rec.auto_gear_count)
    if top_gear > 0:
        car_state.observed_max_gear = max(car_state.observed_max_gear, top_gear)
    # Seed the empirical rev limit from per_car_state if calibrated.
    # We must seed BOTH observed_rev_limit_rpm AND rev_limit_verified --
    # effective_rev_limit_rpm() requires verified=True with the strict
    # no-fallback semantics. Without seeding the verified flag, every
    # training chunk started with verified=False -> the heuristic
    # produced 'hold_uncalibrated' for every tick -> the model trained on
    # all-HOLD labels and learned a degenerate policy.
    if per_car_state is not None:
        rec = per_car_state.get(ordinal)
        if rec is not None and rec.observed_rev_limit_rpm > 0:
            car_state.observed_rev_limit_rpm = rec.observed_rev_limit_rpm
            if getattr(rec, "rev_limit_verified", False):
                car_state.rev_limit_verified = True
        # Seed empirical per-gear ratios so the heuristic's L3 landing
        # gate uses real ratios from tick 0 (cold start uses naive
        # gear/(gear+1), which over-estimates on tall overdrive top
        # gears -- the exact case that lets the gear-hunt slip through).
        if rec is not None and getattr(rec, "rpm_per_speed", None):
            for g, r in rec.rpm_per_speed.items():
                if r > 0:
                    car_state.rpm_per_speed[int(g)] = float(r)
        # Seed peak_power_rpm_estimate so reward bands + optimal-gear
        # feature target the correct band from tick 0 on a re-visited
        # car. update_peak_power_rpm() below will refine from the live
        # torque curve once enough samples accumulate; until then the
        # persisted value is far better than 0.85 * engine_max_rpm.
        if rec is not None and getattr(rec, "peak_power_rpm_estimate", 0.0) > 0:
            car_state.peak_power_rpm_estimate = float(rec.peak_power_rpm_estimate)
    builder = FeatureBuilder(car_state)
    features_per_tick: list[np.ndarray] = []
    for t in ticks:
        features_per_tick.append(builder.update(t))
    car_state.update_peak_power_rpm()

    # Detect events
    events = detect_shift_events(ticks)
    for ev in events:
        score_event(ev, ticks, car_state, weights)

    scalars = car_conditioning_scalars(car_state)
    drivetrain_id = int(car_state.drivetrain_type)
    class_id = int(car_state.car_class)

    samples: list[TrainingSample] = []
    used_indices: set[int] = set()
    feats_arr = np.stack(features_per_tick).astype(np.float32)

    # ---- USER LABELS ----
    # Skipped entirely when use_user_labels=False -- only the heuristic supervises
    # the model. Total_user_shifts stays at 0, so the caller can freeze
    # alpha_heuristic at 1.0 (the heuristic stays fully in control of the loss).
    if not use_user_labels:
        events = []

    for ev in events:
        # Label the tick BEFORE the gear==11 transient (is_shifting=0 there,
        # matching inference conditions).
        # Also require gear stability in a short pre-window: the labeled tick
        # and the few ticks before it must all be in gear_pre. This filters
        # out ticks that are "just-finished-a-previous-shift" state, which
        # otherwise teach the model "gear just changed -> shift" (the wrong
        # lesson; the right lesson is "user was settled in gear_pre then
        # chose to shift").
        action = 1 if ev.direction == "up" else 2
        q = max(quality_floor, min(quality_ceiling, ev.quality))
        stable_window = 5  # ~80 ms at 62.5 Hz
        for back in range(1, 4):
            i = ev.t_start_idx - back
            if i < context:
                continue
            # Pre-window must be entirely in gear_pre (no transient, no other gear)
            pre_start = max(0, i - stable_window + 1)
            stable = True
            for j in range(pre_start, i + 1):
                if int(ticks[j].fields.get("gear", 0)) != ev.gear_pre:
                    stable = False
                    break
            if not stable:
                continue
            x_seq = feats_arr[i - context + 1 : i + 1]
            if x_seq.shape[0] != context:
                continue
            samples.append(TrainingSample(
                car_ordinal=ordinal,
                drivetrain_id=drivetrain_id,
                class_id=class_id,
                scalars=scalars,
                x_seq=x_seq,
                action=action,
                quality=q,
                is_shift=True,
            ))
            used_indices.add(i)

    # Demonstration HOLD samples (only when use_user_labels=True).
    # Without demonstration shift labels there's no per-car FiLM
    # specialization to reinforce, so the demonstration-hold pool is
    # also skipped -- heuristic dense labels below already cover HOLD
    # coverage on the null car row.
    if use_user_labels:
        eligible = []
        for i in range(context, len(ticks)):
            g = int(ticks[i].fields.get("gear", 0))
            if g <= 0 or g == GEAR_SHIFTING_TRANSIENT:
                continue
            if i in used_indices:
                continue
            eligible.append(i)
        n_hold = min(len(eligible), len(samples) * hold_to_shift_ratio) if samples else min(len(eligible), 4)
        if n_hold > 0:
            for i in random.sample(eligible, n_hold):
                x_seq = feats_arr[i - context + 1 : i + 1]
                samples.append(TrainingSample(
                    car_ordinal=ordinal,
                    drivetrain_id=drivetrain_id,
                    class_id=class_id,
                    scalars=scalars,
                    x_seq=x_seq,
                    action=0,
                    quality=1.0,
                    is_shift=False,
                ))

    # heuristic bootstrap labels: dense per-tick labels routed through the null
    # car row (use_null_car=True  # heuristic-labeled sample routes via NULL_ROW). These shape the global backbone with a
    # generic sensible policy regardless of car. Their global weight
    # (alpha_heuristic) decays as user shift data accumulates -- see heuristic.py.
    #
    # Stateful Heuristic instance scoped to this car -- gives us v8.2's
    # pedal smoothing (PEDAL_SMOOTH_SAMPLES=6) and per-shift lock windows
    # so the labels reflect what an actual TCU would emit. One instance
    # per car prevents cross-car cooldown contamination when this
    # function is called in a loop over cars.
    heur = Heuristic(heuristic_cfg)
    peak_rpm = float(car_state.peak_power_rpm_estimate or 0.0)
    for i in range(context, len(ticks)):
        tick_i = ticks[i]
        f_i = tick_i.fields
        gear = int(f_i.get("gear", 0))
        if gear <= 0 or gear == GEAR_SHIFTING_TRANSIENT:
            continue
        h_action, reason = heur.decide(
            car_ordinal=ordinal,
            now_ms=int(f_i.get("timestamp_ms", 0)),
            rpm=float(f_i.get("current_engine_rpm", 0.0)),
            max_rpm=car_state.engine_max_rpm,
            gear=gear,
            observed_max_gear=car_state.observed_max_gear,
            accel=float(f_i.get("accel", 0)) / 255.0,
            brake=float(f_i.get("brake", 0)) / 255.0,
            speed_ms=float(f_i.get("speed", 0.0)),
            peak_power_rpm=peak_rpm,
            rev_limit_rpm=effective_rev_limit_rpm(car_state),
            clutch=float(f_i.get("clutch", 0)) / 255.0,
            rpm_per_speed=car_state.rpm_per_speed,
        )
        if heuristic_counters is not None:
            # Count UP proposals (including ones that got gated to HOLD)
            # so the dashboard can show what fraction of L3-eligible
            # upshifts the landing gate is suppressing.
            if reason in ("up", "up_gated_by_landing"):
                heuristic_counters["heuristic_upshifts_proposed"] = heuristic_counters.get("heuristic_upshifts_proposed", 0) + 1
                if reason == "up_gated_by_landing":
                    heuristic_counters["heuristic_upshifts_gated_by_landing"] = heuristic_counters.get("heuristic_upshifts_gated_by_landing", 0) + 1
        x_seq = feats_arr[i - context + 1 : i + 1]
        if x_seq.shape[0] != context:
            continue
        samples.append(TrainingSample(
            car_ordinal=ordinal,
            drivetrain_id=drivetrain_id,
            class_id=class_id,
            scalars=scalars,
            x_seq=x_seq,
            action=h_action,
            quality=1.0,
            is_shift=(h_action != ACTION_HOLD),
            use_null_car=True  # heuristic-labeled sample routes via NULL_ROW,
        ))

    return samples


# ---------------------------------------------------------------------------
# Replay buffer (simple reservoir)
# ---------------------------------------------------------------------------

class ReservoirBuffer:
    """Per-class reservoirs with balanced-batch sampling.

    Three sub-pools (HOLD / UP / DOWN). Each batch draws an equal share from
    each non-empty pool. This guarantees the model sees shift events on
    every gradient step even when the raw stream is hold-dominated.
    """

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        per_class = max(1, capacity // 3)
        self._bufs: dict[int, list[TrainingSample]] = {0: [], 1: [], 2: []}
        self._per_class_cap = per_class
        self._n_seen: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self._rng = random.Random(seed)

    def add(self, sample: TrainingSample) -> None:
        c = int(sample.action)
        self._n_seen[c] += 1
        buf = self._bufs[c]
        if len(buf) < self._per_class_cap:
            buf.append(sample)
            return
        j = self._rng.randint(0, self._n_seen[c] - 1)
        if j < self._per_class_cap:
            buf[j] = sample

    def __len__(self) -> int:
        return sum(len(b) for b in self._bufs.values())

    def counts(self) -> dict[int, int]:
        return {c: len(b) for c, b in self._bufs.items()}

    def has_each_class(self) -> bool:
        return all(len(b) > 0 for b in self._bufs.values())

    def sample_batch(self, n: int) -> list[TrainingSample]:
        # Equal share per non-empty class.
        nonempty = [c for c, b in self._bufs.items() if b]
        if not nonempty:
            return []
        per = max(1, n // len(nonempty))
        out: list[TrainingSample] = []
        for c in nonempty:
            buf = self._bufs[c]
            if len(buf) <= per:
                out.extend(buf)
            else:
                out.extend(self._rng.sample(buf, per))
        return out


# ---------------------------------------------------------------------------
# Log scanner
# ---------------------------------------------------------------------------

@dataclass
class LogCursor:
    path: Path
    row_groups_read: int = 0


class LogScanner:
    """Stream new rows from data/log/*.parquet across multiple days."""

    def __init__(self, root: str | Path = "data/log"):
        self.root = Path(root)
        self._cursors: dict[Path, LogCursor] = {}

    def poll(self) -> list[dict]:
        out: list[dict] = []
        for path in iter_log_files(self.root):
            cur = self._cursors.setdefault(path, LogCursor(path=path))
            try:
                pf = pq.ParquetFile(path)
            except Exception:
                continue
            n = pf.num_row_groups
            for rg in range(cur.row_groups_read, n):
                try:
                    tbl = pf.read_row_group(rg)
                except Exception:
                    break
                # Convert to list of dicts
                py = tbl.to_pylist()
                out.extend(py)
                cur.row_groups_read = rg + 1
        return out


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _load_cars_config(path: str | Path) -> dict[int, dict]:
    """Same loader as infer.py: configs/cars.json -> {ordinal: cfg}."""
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


def _make_quality_weights(d: dict) -> QualityWeights:
    return QualityWeights(
        w_landing=d.get("w_landing", 0.40),
        w_overrev=d.get("w_overrev", 0.30),
        w_smooth=d.get("w_smooth", 0.15),
        w_recover=d.get("w_recover", 0.15),
        peak_dT_dt_harsh=d.get("peak_dT_dt_harsh", 200.0),
        landing_sigma_frac=d.get("landing_sigma_frac", 0.12),
        recover_seconds_max=d.get("recover_seconds_max", 2.0),
    )


def _batch_to_tensors(
    batch: list[TrainingSample], device: torch.device, table: OrdinalTable, scalar_dim: int
) -> dict:
    x = torch.from_numpy(np.stack([s.x_seq for s in batch])).to(device)
    sc = torch.from_numpy(np.stack([s.scalars for s in batch])).to(device).float()

    # Row routing:
    #   heuristic (use_null_car=True) -> NULL_ROW = 0
    #   user samples           -> the car's assigned row (must already exist;
    #                             callers must have called get_or_assign first).
    rows: list[int] = []
    for s in batch:
        if s.use_null_car:
            rows.append(OrdinalTable.NULL_ROW)
        else:
            r = table.get(s.car_ordinal)
            if r is None:
                raise RuntimeError(
                    f"user-sample car_ordinal={s.car_ordinal} not in OrdinalTable; "
                    "caller must call get_or_assign before adding samples"
                )
            rows.append(r)
    ord_row = torch.tensor(rows, device=device, dtype=torch.long)

    dt_id = torch.tensor([s.drivetrain_id for s in batch], device=device, dtype=torch.long)
    cls_id = torch.tensor(
        [min(s.class_id, 7) for s in batch], device=device, dtype=torch.long
    )
    action = torch.tensor([s.action for s in batch], device=device, dtype=torch.long)
    quality = torch.tensor([s.quality for s in batch], device=device, dtype=torch.float32)
    is_heuristic = torch.tensor([s.use_null_car for s in batch], device=device, dtype=torch.bool)
    if sc.shape[1] != scalar_dim:
        if sc.shape[1] < scalar_dim:
            pad = torch.zeros(sc.shape[0], scalar_dim - sc.shape[1], device=device)
            sc = torch.cat([sc, pad], dim=1)
        else:
            sc = sc[:, :scalar_dim]
    return {
        "x": x, "scalars": sc, "ord_row": ord_row, "dt_id": dt_id,
        "cls_id": cls_id, "action": action, "quality": quality, "is_heuristic": is_heuristic,
    }


def _write_lora_norms_sidecar(lora_norms: dict[int, float],
                                wall_time: float) -> None:
    """Atomic write of ``data/lora_norms.json`` for the dashboard.

    Keeps the dashboard's car summary independent of the model -- it
    just reads this small JSON instead of importing torch and a
    checkpoint. Same atomic-rename pattern as ``status.py``.
    """
    import uuid as _uuid
    path = Path("data") / "lora_norms.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "wall_time": wall_time,
        "by_ordinal": {str(int(k)): round(float(v), 6)
                       for k, v in lora_norms.items()},
    }
    tmp = path.with_suffix(path.suffix + f".tmp-{_uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    import os as _os
    for delay in (0.0, 0.01, 0.05, 0.1):
        if delay:
            time.sleep(delay)
        try:
            _os.replace(tmp, path)
            return
        except OSError:
            continue
    try:
        tmp.unlink()
    except OSError:
        pass


def _write_per_car_backups(
    model: ShifterTransformer,
    ordinal_table: OrdinalTable,
    per_car_state: PerCarStateStore,
    *,
    wall_time: float,
) -> dict[int, float]:
    """For every user car in the ordinal table, write the optional
    ``checkpoints/per_car/{ord}/head_lora.pt`` backup + ``meta.json``.

    Returns the per-car LoRA specialization norms (``{ordinal: float}``)
    so the caller can also emit the dashboard sidecar file. The global
    checkpoint is still the authoritative source for these weights;
    these per-car files exist for offline analysis and portability per
    docs/ARCHITECTURE.md §4.

    Failures on individual cars are logged and swallowed -- a single
    car's I/O error must not block the others or the global save.
    """
    lora_norms: dict[int, float] = {}
    if model.head_shift_lora is None:
        return lora_norms
    mapping = dict(ordinal_table._mapping)  # car_ordinal -> row
    for ordinal, row in mapping.items():
        if row == OrdinalTable.NULL_ROW:
            continue
        try:
            payload = model.head_shift_lora.export_row(row)
            payload["car_ordinal"] = int(ordinal)
            payload["embedding_row_id"] = int(row)
            payload["wall_time"] = wall_time
            save_per_car_lora(ordinal, payload)
            norm = model.head_shift_lora.specialization_norm(row)
            lora_norms[ordinal] = norm
            rec = per_car_state.get(ordinal)
            meta = {
                "car_ordinal": int(ordinal),
                "embedding_row_id": int(row),
                "last_seen_unix": float(rec.last_active_at) if rec else None,
                "in_race_seconds": float(rec.minutes_driven * 60.0) if rec else 0.0,
                "observed_max_gear": int(rec.auto_gear_count) if rec else 0,
                "peak_power_rpm_estimate": (
                    float(rec.peak_power_rpm_estimate) if rec else 0.0),
                "observed_rev_limit_rpm": (
                    float(rec.observed_rev_limit_rpm) if rec else 0.0),
                "rev_limit_verified": (
                    bool(rec.rev_limit_verified) if rec else False),
                "has_lora_head": norm > 1e-4,
                "lora_row_norm": round(norm, 6),
                "wall_time": wall_time,
            }
            save_per_car_meta(ordinal, meta)
        except Exception as e:
            print(f"[train] per-car backup failed for ordinal={ordinal}: {e}",
                  flush=True)
    return lora_norms


def _build_fisher_batches_from_buffer(
    buf: "ReservoirBuffer",
    table: OrdinalTable,
    mcfg: ModelConfig,
    device: torch.device,
    *,
    samples_target: int,
    batch_size: int = 32,
) -> list[FisherBatch]:
    """Draw ``samples_target`` samples from the global buffer and shape them
    as FisherBatch tuples on ``device``. Heuristic-labeled samples route
    through NULL_ROW (no per-car table lookup needed); user samples that
    haven't been assigned a row yet are skipped (Fisher computation
    must not allocate new embedding rows behind the trainer's back)."""
    out: list[FisherBatch] = []
    drawn = 0
    while drawn < samples_target:
        chunk = buf.sample_batch(batch_size)
        if not chunk:
            break
        filtered: list[TrainingSample] = []
        for s in chunk:
            if not s.use_null_car and table.get(s.car_ordinal) is None:
                continue
            filtered.append(s)
        if not filtered:
            break
        x = torch.from_numpy(np.stack([s.x_seq for s in filtered])).to(device)
        sc = torch.from_numpy(np.stack([s.scalars for s in filtered])).to(device).float()
        if sc.shape[1] != mcfg.car_scalar_dim:
            if sc.shape[1] < mcfg.car_scalar_dim:
                pad = torch.zeros(sc.shape[0],
                                   mcfg.car_scalar_dim - sc.shape[1],
                                   device=device)
                sc = torch.cat([sc, pad], dim=1)
            else:
                sc = sc[:, :mcfg.car_scalar_dim]
        rows = [
            OrdinalTable.NULL_ROW if s.use_null_car else table.get(s.car_ordinal)
            for s in filtered
        ]
        ord_row = torch.tensor(rows, device=device, dtype=torch.long)
        dt_id = torch.tensor([s.drivetrain_id for s in filtered],
                              device=device, dtype=torch.long)
        cls_id = torch.tensor([min(s.class_id, 7) for s in filtered],
                               device=device, dtype=torch.long)
        out.append(FisherBatch(
            x_seq=x, ord_row=ord_row, drivetrain_id=dt_id,
            class_id=cls_id, scalars=sc,
        ))
        drawn += len(filtered)
    return out


def _train_step(model: ShifterTransformer, opt: torch.optim.Optimizer,
                batch: dict, alpha_heuristic: float,
                *,
                ewc_anchor: dict | None = None,
                ewc_fisher: dict | None = None,
                ewc_lambda: float = 0.0,
                ewc_exempt_film: bool = True,
                ewc_exempt_ord: bool = True) -> dict[str, float]:
    out = model(batch["x"], batch["ord_row"], batch["dt_id"], batch["cls_id"], batch["scalars"])
    logits = out["shift_logits"]
    action = batch["action"]
    counts = torch.bincount(action, minlength=3).float().clamp(min=1.0)
    inv = counts.sum() / (3.0 * counts)
    cls_w = inv[action]
    per_sample = F.cross_entropy(logits, action, reduction="none")
    # Two independent weight axes (per docs/ARCHITECTURE.md and heuristic.py):
    #   alpha_heuristic scales the heuristic bootstrap samples globally; decays with user data.
    #   quality is the per-sample CE weight; already clamped to [0.2, 1.0] upstream.
    is_heuristic = batch["is_heuristic"].float()
    alpha = (1.0 - is_heuristic) * 1.0 + is_heuristic * alpha_heuristic
    loss_ce = (per_sample * batch["quality"] * cls_w * alpha).mean()
    # EWC anti-forgetting on backbone params. Returns zero tensor when
    # anchor/fisher unset, so this is safe to call unconditionally.
    loss_ewc_t = ewc_penalty(
        model, ewc_anchor, ewc_fisher, lambda_=ewc_lambda,
        exempt_film_rows=ewc_exempt_film,
        exempt_ordinal_embeddings=ewc_exempt_ord,
    )
    loss = loss_ce + loss_ewc_t
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        pred = logits.argmax(dim=-1)
        acc = (pred == action).float().mean().item()
        # Per-class accuracy
        per_cls_acc = []
        for c in range(3):
            mask = action == c
            if mask.sum() > 0:
                per_cls_acc.append(float((pred[mask] == c).float().mean().item()))
            else:
                per_cls_acc.append(float("nan"))
    n_heuristic = int(is_heuristic.sum().item())
    return {
        "loss": float(loss.item()),
        "loss_ce": float(loss_ce.item()),
        "loss_ewc": float(loss_ewc_t.item()),
        "acc": acc,
        "acc_hold": per_cls_acc[0],
        "acc_up": per_cls_acc[1],
        "acc_down": per_cls_acc[2],
        "n_hold": int(counts[0].item()),
        "n_up": int(counts[1].item()),
        "n_down": int(counts[2].item()),
        "n_heuristic": n_heuristic,
        "n_user": len(batch["action"]) - n_heuristic,
        "alpha_heuristic": alpha_heuristic,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-config", default="configs/runtime.json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--checkpoint-interval", type=float, default=None,
                   help="seconds between checkpoints; default from runtime.json")
    p.add_argument("--steps-per-poll", type=int, default=32,
                   help="training steps per log-polling cycle")
    p.add_argument("--poll-interval", type=float, default=1.0)
    args = p.parse_args(argv)

    cfg = json.loads(Path(args.runtime_config).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # RL branch. When rl.enabled=true and a warm-start checkpoint
    # exists, hand off to fh6shifter.rl.online_trainer (calibration ->
    # anchor build -> online loop).
    # If rl.enabled=true but NO checkpoint exists yet, run supervised BC
    # below to PRODUCE that warm-start -- with a clear log message so a
    # restart is needed once the first checkpoint lands.
    # This avoids the "training crashed" failure mode on a clean repo.
    # ------------------------------------------------------------------
    if bool(cfg.get("rl", {}).get("enabled", False)):
        # NOTE: CheckpointPaths is already imported at module level.
        # Do NOT add a local `from .checkpoints import CheckpointPaths`
        # here -- that shadows the module-level name across the entire
        # function (Python's local-scope analysis), and if this branch
        # is skipped (rl.enabled=False) line 568's reference would
        # UnboundLocalError. Only the runtime trainer needs a local import.
        cp = CheckpointPaths.for_global()
        if cp.latest.exists():
            from .rl.online_trainer import run_online_training
            return run_online_training(args, cfg)
        print("[train] rl.enabled=true but no warm-start checkpoint at "
              f"{cp.latest}.\n"
              "[train] Running supervised BC to BOOTSTRAP the warm-start. "
              "Once the first checkpoint lands (~60 s of driving), "
              "restart training from the dashboard to enter RL mode.",
              flush=True)

    cars_cfg = _load_cars_config(Path("configs/cars.json"))
    context = int(cfg["telemetry"]["context_ticks"])
    train_cfg = cfg["training"]
    use_user_labels = bool(train_cfg.get("use_user_labels", True))
    heuristic_cfg = HeuristicConfig.from_runtime(cfg)
    print(f"[train] heuristic mode={heuristic_cfg.mode} "
          f"(profile up_target_rpm_pct={heuristic_cfg.profile().up_target_rpm_pct}) "
          f"use_user_labels={use_user_labels}", flush=True)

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
    quality_weights = _make_quality_weights(cfg["shift_quality"])
    q_floor = float(train_cfg["quality_weight_floor"])
    q_ceil = float(train_cfg["quality_weight_ceiling"])
    checkpoint_interval = args.checkpoint_interval or float(train_cfg["checkpoint_interval_s"])

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device}")

    cp = CheckpointPaths.for_global()
    ordinal_table = OrdinalTable(mcfg.ordinal_vocab)
    idx = load_embedding_index(cp.embedding_index)
    if idx:
        ordinal_table = OrdinalTable.from_dict(idx, mcfg.ordinal_vocab)
    model = ShifterTransformer(mcfg).to(device)
    sd = load_state(cp.latest, map_location=device)
    if sd is not None:
        try:
            model.load_state_dict(sd.get("model"))
            print(f"[train] loaded checkpoint {cp.latest}")
        except Exception as e:
            # strict=False handles forward-compatible additions (e.g.
            # LoRA params on a pre-LoRA checkpoint, or new buffers).
            # The model keeps its fresh-init values for missing keys
            # rather than wiping the whole backbone, which is the
            # correct behavior when the schema is a superset.
            print(f"[train] state_dict strict load failed: {e}; "
                  "retrying with strict=False")
            try:
                missing, unexpected = model.load_state_dict(
                    sd["model"], strict=False)
                if missing:
                    print(f"[train]   missing keys ({len(missing)}): "
                          f"{missing[:4]}{'...' if len(missing) > 4 else ''}")
                if unexpected:
                    print(f"[train]   unexpected keys ({len(unexpected)}): "
                          f"{unexpected[:4]}{'...' if len(unexpected) > 4 else ''}")
                print(f"[train] loaded checkpoint {cp.latest} (non-strict)")
            except Exception as e2:
                print(f"[train] non-strict load also failed: {e2}; starting fresh")

    opt = torch.optim.AdamW(model.parameters(),
                            lr=float(train_cfg["lr"]),
                            weight_decay=float(train_cfg["weight_decay"]))

    # ------------------------------------------------------------------
    # EWC anti-forgetting on the backbone.
    # Anchor: snapshotted from the current loaded checkpoint (or skipped
    # entirely on cold start, where there's nothing meaningful to
    # anchor to). Fisher: built lazily once the global buffer has
    # accumulated >= fisher_samples and we have a meaningful Fisher to
    # compute. Both files are shared with the RL path so re-entering RL
    # picks up the same anchor without recomputing.
    # ------------------------------------------------------------------
    ewc_section = train_cfg.get("ewc", {})
    ewc_enabled = bool(ewc_section.get("enabled", False))
    ewc_lambda = float(ewc_section.get("lambda", 0.0))
    ewc_exempt_film = bool(ewc_section.get("exempt_film_rows", True))
    ewc_exempt_ord = bool(ewc_section.get("exempt_ordinal_embeddings", True))
    ewc_anchor_path = Path(ewc_section.get(
        "anchor_path", "checkpoints/global/ewc_anchor.pt"))
    ewc_fisher_path = Path(ewc_section.get(
        "fisher_path", "checkpoints/global/ewc_fisher.pt"))
    ewc_fisher_samples = int(ewc_section.get("fisher_samples", 2048))

    ewc_anchor: dict | None = None
    ewc_fisher: dict | None = None
    if ewc_enabled:
        # Load if already on disk.
        ewc_anchor = load_anchor(ewc_anchor_path)
        ewc_fisher = load_fisher(ewc_fisher_path)
        if ewc_anchor is None and sd is not None:
            # Anchor the freshly-loaded warm-start. Cold-start (no
            # checkpoint) skips: a random-init backbone is not a useful
            # anti-forgetting target.
            ewc_anchor = snapshot_anchor(
                model, exempt_film_rows=ewc_exempt_film,
                exempt_ordinal_embeddings=ewc_exempt_ord,
            )
            try:
                save_anchor(ewc_anchor, ewc_anchor_path)
                print(f"[train] EWC anchor snapshotted ({len(ewc_anchor)} "
                      f"params) -> {ewc_anchor_path}", flush=True)
            except Exception as e:
                print(f"[train] EWC anchor save failed: {e}", flush=True)
        if ewc_anchor is not None and ewc_fisher is not None:
            print(f"[train] EWC active: lambda={ewc_lambda} "
                  f"(anchor + fisher loaded)", flush=True)
        elif ewc_anchor is not None:
            print(f"[train] EWC anchor ready; Fisher will be built once "
                  f"buffer reaches {ewc_fisher_samples} samples", flush=True)
        else:
            print("[train] EWC enabled but no warm-start checkpoint; "
                  "skipping (cold start has nothing to anchor)", flush=True)

    global_buf = ReservoirBuffer(int(train_cfg["global_buffer_size"]))
    per_car_bufs: dict[int, list[TrainingSample]] = {}

    scanner = LogScanner()
    # Read-only consumer of per_car_state.json (telemetry process owns
    # writes). Re-loaded once per poll cycle so newly-detected gear
    # counts apply to the next sample chunk.
    per_car_state = PerCarStateStore()
    stop = threading.Event()

    def _on_shutdown(*_: object) -> None:
        print("\n[train] shutting down ...", flush=True)
        stop.set()

    signal.signal(signal.SIGINT, _on_shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_shutdown)

    # Per-step training metrics: one JSON per line, with timestamp + alpha +
    # loss components. Dashboard tails this for the live loss curves.
    metrics_dir = Path("data/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "train.jsonl"
    metrics_fh = metrics_path.open("a", encoding="utf-8", buffering=1)  # line-buffered

    last_ckpt_t = time.monotonic()
    total_rows = 0
    total_samples = 0
    total_user_shifts = 0  # counts user UP/DOWN samples added to buffer; drives alpha_heuristic decay
    total_steps = 0
    last_metrics = {"loss": float("nan"), "acc": float("nan")}
    # Cumulative heuristic instrumentation: how many UPs the heuristic proposed and how
    # many of them the post-upshift land-in-power-band gate suppressed.
    # Dashboard reads these via train.json.
    heuristic_counters: dict[str, int] = {
        "heuristic_upshifts_proposed": 0,
        "heuristic_upshifts_gated_by_landing": 0,
    }

    def _alpha_heuristic() -> float:
        if not use_user_labels:
            # No user labels feeding the loss -> the heuristic must stay fully in
            # control; no decay.
            return 1.0
        # 1.0 at start, decays linearly to 0.05 once we've accumulated 5000 user shift samples
        return max(0.05, 1.0 - total_user_shifts / 5000.0)

    # Buffer rows by car_ordinal so we replay contiguously through a builder
    pending_by_car: dict[int, list[dict]] = {}

    print("[train] polling for log rows ...")
    while not stop.is_set():
        new_rows = scanner.poll()
        if new_rows:
            # Pick up the latest auto-detected gear counts before
            # building this batch of samples.
            per_car_state.load()
            total_rows += len(new_rows)
            for r in new_rows:
                pending_by_car.setdefault(int(r["car_ordinal"]), []).append(r)
            # Process each car's pending rows in contiguous chunks of up to context*4
            for ordinal, rows in list(pending_by_car.items()):
                if len(rows) < context * 4:
                    continue
                rows.sort(key=lambda r: r["recv_ns"])
                ticks = [_row_to_tick(r) for r in rows]
                samples = build_samples_from_ticks(
                    ticks, context, quality_weights, q_floor, q_ceil,
                    cars_cfg=cars_cfg,
                    per_car_state=per_car_state,
                    heuristic_cfg=heuristic_cfg,
                    use_user_labels=use_user_labels,
                    heuristic_counters=heuristic_counters,
                )
                for s in samples:
                    global_buf.add(s)
                    per_car_bufs.setdefault(s.car_ordinal, []).append(s)
                    if len(per_car_bufs[s.car_ordinal]) > int(train_cfg["per_car_buffer_size"]):
                        per_car_bufs[s.car_ordinal] = per_car_bufs[s.car_ordinal][-int(train_cfg["per_car_buffer_size"]):]
                    # Only allocate embedding rows for samples that need them
                    # (heuristic samples route to NULL_ROW and don't need a row of
                    # their own).
                    if not s.use_null_car:
                        row_id, is_new = ordinal_table.get_or_assign(s.car_ordinal)
                        if is_new:
                            ordinal_table.initialize_new_row(model, row_id)
                        # Count user UP/DOWN samples to drive alpha_heuristic decay
                        if s.is_shift:
                            total_user_shifts += 1
                # keep only the last `context` rows so the next batch overlaps
                pending_by_car[ordinal] = rows[-context:]
                total_samples += len(samples)

        # Lazy Fisher build. Requires anchor already snapshotted AND enough
        # samples in global_buf to compute a meaningful diagonal Fisher.
        # Runs once; sets ewc_fisher and persists.
        if (ewc_enabled and ewc_anchor is not None and ewc_fisher is None
                and len(global_buf) >= ewc_fisher_samples):
            try:
                fisher_batches = _build_fisher_batches_from_buffer(
                    global_buf, ordinal_table, mcfg, device,
                    samples_target=ewc_fisher_samples,
                )
                ewc_fisher = compute_diagonal_fisher(
                    model, fisher_batches,
                    exempt_film_rows=ewc_exempt_film,
                    exempt_ordinal_embeddings=ewc_exempt_ord,
                    max_samples=ewc_fisher_samples,
                )
                save_fisher(ewc_fisher, ewc_fisher_path)
                print(f"[train] EWC Fisher computed from {ewc_fisher_samples} "
                      f"samples -> {ewc_fisher_path}", flush=True)
            except Exception as e:
                print(f"[train] EWC Fisher build failed: {e}", flush=True)
                # Disable EWC for this run to avoid hammering on the failure.
                ewc_fisher = None
                ewc_lambda = 0.0

        # Training steps -- wait until each class has at least one sample so
        # the first batches aren't hold-only.
        if len(global_buf) >= int(train_cfg["batch_size"]) and global_buf.has_each_class():
            for _ in range(args.steps_per_poll):
                batch_list = global_buf.sample_batch(int(train_cfg["batch_size"]))
                if not batch_list:
                    break
                batch = _batch_to_tensors(batch_list, device, ordinal_table, mcfg.car_scalar_dim)
                last_metrics = _train_step(
                    model, opt, batch, _alpha_heuristic(),
                    ewc_anchor=ewc_anchor, ewc_fisher=ewc_fisher,
                    ewc_lambda=ewc_lambda if ewc_fisher is not None else 0.0,
                    ewc_exempt_film=ewc_exempt_film,
                    ewc_exempt_ord=ewc_exempt_ord,
                )
                total_steps += 1
                # Per-step jsonl record. Cheap (~150 bytes) and gives the
                # dashboard a real time series for loss + alpha decay.
                metrics_fh.write(json.dumps({
                    "t": time.time(),
                    "step": total_steps,
                    "loss": last_metrics["loss"],
                    "loss_ce": last_metrics.get("loss_ce", float("nan")),
                    "loss_ewc": last_metrics.get("loss_ewc", 0.0),
                    "acc": last_metrics["acc"],
                    "acc_hold": last_metrics["acc_hold"],
                    "acc_up": last_metrics["acc_up"],
                    "acc_down": last_metrics["acc_down"],
                    "alpha_heuristic": last_metrics["alpha_heuristic"],
                    "n_heuristic": last_metrics["n_heuristic"],
                    "n_user": last_metrics["n_user"],
                    "total_user_shifts": total_user_shifts,
                }) + "\n")

        # Status snapshot
        gated = heuristic_counters["heuristic_upshifts_gated_by_landing"]
        proposed = heuristic_counters["heuristic_upshifts_proposed"]
        gated_frac = (gated / proposed) if proposed else 0.0
        write_train_status({
            "device": str(device),
            "global_buffer_size": len(global_buf),
            "per_car_buffer_sizes": {str(k): len(v) for k, v in per_car_bufs.items()},
            "total_rows": total_rows,
            "total_samples": total_samples,
            "total_user_shifts": total_user_shifts,
            "alpha_heuristic": _alpha_heuristic(),
            "use_user_labels": use_user_labels,
            "total_steps": total_steps,
            "last_loss": last_metrics.get("loss", float("nan")),
            "last_acc": last_metrics.get("acc", float("nan")),
            "last_acc_hold": last_metrics.get("acc_hold", float("nan")),
            "last_acc_up": last_metrics.get("acc_up", float("nan")),
            "last_acc_down": last_metrics.get("acc_down", float("nan")),
            "last_batch_n_hold": last_metrics.get("n_hold", 0),
            "last_batch_n_up": last_metrics.get("n_up", 0),
            "last_batch_n_down": last_metrics.get("n_down", 0),
            "last_batch_n_heuristic": last_metrics.get("n_heuristic", 0),
            "last_batch_n_user": last_metrics.get("n_user", 0),
            # L3 instrumentation: count + fraction. Dashboard interpretation:
            # >50% gated -> threshold too strict; <5% -> not earning its keep.
            "heuristic_upshifts_proposed": proposed,
            "heuristic_upshifts_gated_by_landing": gated,
            "heuristic_upshifts_gated_fraction": round(gated_frac, 4),
            "known_cars": len(ordinal_table),
            "checkpoint_age_s": time.monotonic() - last_ckpt_t,
            # EWC state (supervised path). None Fisher means the penalty
            # is currently inactive; the dashboard can render this as a
            # "warming up" pill until both pieces are ready.
            "ewc_enabled": ewc_enabled,
            "ewc_lambda": ewc_lambda if (ewc_anchor is not None
                                          and ewc_fisher is not None) else 0.0,
            "ewc_anchor_loaded": ewc_anchor is not None,
            "ewc_fisher_loaded": ewc_fisher is not None,
            "last_loss_ewc": last_metrics.get("loss_ewc", 0.0),
            "last_loss_ce": last_metrics.get("loss_ce", float("nan")),
        })

        # Checkpoint
        if time.monotonic() - last_ckpt_t >= checkpoint_interval and total_steps > 0:
            wt = time.time()
            payload = {
                "model": model.state_dict(),
                "model_cfg": mcfg.__dict__,
                "training": {"total_steps": total_steps, "total_samples": total_samples},
                "wall_time": wt,
            }
            atomic_save(cp.latest, payload)
            save_embedding_index(cp.embedding_index, ordinal_table.to_dict())
            # Per-car LoRA backup + meta.json. Best-effort; logs and
            # continues on any per-car write failure. Also returns the
            # specialization-norm dict which we write to a sidecar JSON
            # for the dashboard.
            lora_norms = _write_per_car_backups(
                model, ordinal_table, per_car_state, wall_time=wt,
            )
            try:
                _write_lora_norms_sidecar(lora_norms, wt)
            except Exception as e:
                print(f"[train] lora_norms sidecar write failed: {e}", flush=True)
            last_ckpt_t = time.monotonic()
            print(f"[train] checkpoint @ {total_steps} steps  loss={last_metrics['loss']:.3f}  acc={last_metrics['acc']:.3f}")

        time.sleep(args.poll_interval)

    try:
        metrics_fh.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
