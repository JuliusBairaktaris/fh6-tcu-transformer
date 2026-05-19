"""Backend aggregations for dashboard panels.

All compute is done on demand here (read parquet/jsonl/checkpoint, compute,
return JSON-friendly dict). Keep functions small and pure so the server
endpoints stay thin.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from ..log import iter_log_files


METRICS_DIR = Path("data/metrics")
TRAIN_JSONL = METRICS_DIR / "train.jsonl"
DECISIONS_JSONL = METRICS_DIR / "decisions.jsonl"
RL_EVENTS_JSONL = METRICS_DIR / "rl.jsonl"
RL_STEPS_JSONL = METRICS_DIR / "rl_steps.jsonl"
LORA_NORMS_PATH = Path("data/lora_norms.json")


# ---------------------------------------------------------------------------
# JSONL tail helpers (read last N lines without holding the file open)
# ---------------------------------------------------------------------------

def _tail_jsonl(path: Path, limit: int) -> list[dict]:
    if not path.exists() or limit <= 0:
        return []
    # Cheap tail: read whole file then slice. files are bounded by training
    # session length (~hundreds of KB to a few MB), so this is fine.
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    lines = text.splitlines()
    out: list[dict] = []
    for raw in lines[-limit:]:
        if not raw.strip():
            continue
        try:
            out.append(json.loads(raw))
        except Exception:
            continue
    return out


def recent_training_metrics(limit: int = 1000) -> list[dict]:
    return _tail_jsonl(TRAIN_JSONL, limit)


def recent_decisions(limit: int = 200) -> list[dict]:
    return _tail_jsonl(DECISIONS_JSONL, limit)


def recent_rl_events(limit: int = 200) -> list[dict]:
    return _tail_jsonl(RL_EVENTS_JSONL, limit)


def recent_rl_steps(limit: int = 500) -> list[dict]:
    return _tail_jsonl(RL_STEPS_JSONL, limit)


def rl_reward_decomposition_summary(limit: int = 200) -> dict:
    """Aggregate component-level reward stats for the dashboard panel.

    Returns:
        {
          "events": [...]                  # tail of admitted events
          "component_means": {name: mean}  # over the last `limit` events
          "n_pseudo": int                  # how many of those are HOLD-at-redline
        }
    """
    events = recent_rl_events(limit)
    if not events:
        return {"events": [], "component_means": {}, "n_pseudo": 0}
    component_sums: dict[str, float] = {}
    component_counts: dict[str, int] = {}
    n_pseudo = 0
    for ev in events:
        if ev.get("pseudo"):
            n_pseudo += 1
        for k, v in (ev.get("components") or {}).items():
            try:
                component_sums[k] = component_sums.get(k, 0.0) + float(v)
                component_counts[k] = component_counts.get(k, 0) + 1
            except (TypeError, ValueError):
                continue
    means = {
        k: round(component_sums[k] / component_counts[k], 4)
        for k in component_sums if component_counts[k] > 0
    }
    return {
        "events": events,
        "component_means": means,
        "n_pseudo": n_pseudo,
    }


def rl_reward_trend(window: int = 200, smooth: int = 20) -> dict:
    """Reward trend for the dashboard line chart.

    Returns:
        {
          "t":           [unix-ms ints]
          "reward":      [raw per-event reward]
          "rolling":     [smoothed mean over the last `smooth` events at each
                          index, with leading nulls until window fills]
          "n_pseudo":    int
        }
    """
    events = recent_rl_events(window)
    if not events:
        return {"t": [], "reward": [], "rolling": [], "n_pseudo": 0}
    t: list[int] = []
    r: list[float] = []
    n_pseudo = 0
    for ev in events:
        ts = ev.get("t")
        if ts is None:
            continue
        try:
            t.append(int(float(ts) * 1000))
            r.append(float(ev.get("reward", 0.0)))
        except (TypeError, ValueError):
            continue
        if ev.get("pseudo"):
            n_pseudo += 1
    # Rolling mean
    rolling: list[float | None] = []
    for i in range(len(r)):
        lo = max(0, i - smooth + 1)
        sub = r[lo: i + 1]
        rolling.append(sum(sub) / len(sub) if sub else None)
    return {"t": t, "reward": r, "rolling": rolling, "n_pseudo": n_pseudo}


def rl_loss_trend(limit: int = 500) -> dict:
    """Per-step training-loss series for the dashboard chart.

    Each entry of rl_steps.jsonl has loss_total/td/bc_kl/ewc + step #.
    """
    steps = recent_rl_steps(limit)
    if not steps:
        return {"step": [], "loss_total": [], "loss_td": [],
                "loss_bc_kl": [], "loss_ewc": [], "reward_mean": []}
    out: dict[str, list] = {
        "step": [], "loss_total": [], "loss_td": [],
        "loss_bc_kl": [], "loss_ewc": [], "reward_mean": [],
    }
    for s in steps:
        try:
            out["step"].append(int(s.get("step", 0)))
            out["loss_total"].append(float(s.get("loss_total", float("nan"))))
            out["loss_td"].append(float(s.get("loss_td", float("nan"))))
            out["loss_bc_kl"].append(float(s.get("loss_bc_kl", float("nan"))))
            out["loss_ewc"].append(float(s.get("loss_ewc", float("nan"))))
            out["reward_mean"].append(float(s.get("reward_mean", float("nan"))))
        except (TypeError, ValueError):
            continue
    return out


def rl_per_car_summary(window: int = 500) -> list[dict]:
    """Per-car aggregates from the last `window` admitted events."""
    events = recent_rl_events(window)
    if not events:
        return []
    by_car: dict[int, list[dict]] = defaultdict(list)
    for ev in events:
        try:
            ord_ = int(ev.get("car_ordinal", 0))
        except (TypeError, ValueError):
            continue
        by_car[ord_].append(ev)
    out: list[dict] = []
    for ord_, evs in by_car.items():
        rewards = [float(e["reward"]) for e in evs if "reward" in e]
        if not rewards:
            continue
        pseudo_n = sum(1 for e in evs if e.get("pseudo"))
        arr = np.array(rewards, dtype=np.float32)
        out.append({
            "car_ordinal": ord_,
            "n_events": len(evs),
            "n_pseudo": pseudo_n,
            "reward_mean": round(float(arr.mean()), 4),
            "reward_p25": round(float(np.percentile(arr, 25)), 4),
            "reward_p50": round(float(np.percentile(arr, 50)), 4),
            "reward_p75": round(float(np.percentile(arr, 75)), 4),
            "last_t": max((float(e.get("t", 0)) for e in evs), default=0.0),
        })
    out.sort(key=lambda d: -d["n_events"])
    return out


def rl_disagreement_recent(limit: int = 50) -> list[dict]:
    """Decisions where the model's proposed_action differs from the action
    actually emitted (mode!=DRIVING) OR was vetoed by the safety floor.
    Reads decisions.jsonl (which includes proposed_action when RL is on)."""
    decisions = recent_decisions(limit * 5)   # over-sample to find disagreements
    out: list[dict] = []
    for d in decisions[::-1]:                 # newest first
        proposed = d.get("proposed_action")
        if proposed is None:
            continue
        actual = int(d.get("action", 0))
        if proposed != actual or d.get("safety_override"):
            out.append(d)
            if len(out) >= limit:
                break
    return out


# ---------------------------------------------------------------------------
# Parquet aggregations
# ---------------------------------------------------------------------------

# Columns we typically want -- restrict reads for speed.
_TELEMETRY_COLS = (
    "car_ordinal", "rpm", "max_rpm", "gear", "torque", "power",
    "accel", "brake", "speed", "recv_ns",
)


def _iter_recent_rowgroups(max_files: int = 8) -> list[Any]:
    """Read the last few parquet files entirely. Cheap because each file is
    one flush worth (~512 rows)."""
    files = sorted(iter_log_files())[-max_files:]
    out: list[Any] = []
    for f in files:
        try:
            tbl = pq.read_table(f, columns=list(_TELEMETRY_COLS))
        except Exception:
            continue
        out.append(tbl)
    return out


def cars_summary() -> list[dict]:
    """Per-car summary, read from per_car_state.json.

    No Parquet aggregation -- the telemetry process maintains
    per_car_state.json incrementally, so this endpoint is O(N_cars)
    instead of O(N_ticks). Falls back to an empty list if telemetry
    has not run yet.

    Merges in the cars.json override (gear_count) and the per-car
    `name`, so the dashboard can render the three "auto / override /
    cleared" states in a single grid row.
    """
    from ..per_car_state import PerCarStateStore
    store = PerCarStateStore()
    records = store.snapshot()

    # cars.json overrides + names
    cars_cfg: dict[int, dict] = {}
    try:
        raw = json.loads(Path("configs/cars.json").read_text(encoding="utf-8"))
        for k, v in raw.items():
            if k.startswith("_"):
                continue
            try:
                cars_cfg[int(k)] = v
            except ValueError:
                continue
    except Exception:
        pass

    # LoRA specialization norms (written by train/online_trainer at
    # checkpoint cadence). Missing file or missing entry -> norm 0.
    lora_norms: dict[int, float] = {}
    try:
        if LORA_NORMS_PATH.exists():
            payload = json.loads(LORA_NORMS_PATH.read_text(encoding="utf-8"))
            for k, v in (payload.get("by_ordinal") or {}).items():
                try:
                    lora_norms[int(k)] = float(v)
                except (ValueError, TypeError):
                    continue
    except Exception:
        pass

    now = time.time()
    out: list[dict] = []
    for o, r in records.items():
        cfg = cars_cfg.get(o, {})
        override_gear = int(cfg.get("gear_count", 0))
        auto_gear = int(r.auto_gear_count)
        lora_norm = lora_norms.get(o, 0.0)
        out.append({
            "car_ordinal": o,
            "name": cfg.get("name"),
            "samples": int(r.minutes_driven * 60.0 * 62.5),  # back-calc for UI parity
            "minutes_estimate": round(r.minutes_driven, 2),
            "last_active_at": r.last_active_at,
            "seconds_since_seen": round(now - r.last_active_at, 1) if r.last_active_at else None,
            "max_rpm": round(r.engine_max_rpm, 0),
            "auto_gear_count": auto_gear,
            "override_gear_count": override_gear,
            "gear_count_effective": override_gear if override_gear > 0 else auto_gear,
            "gear_count_source": (
                "override" if override_gear > 0 else
                ("auto" if auto_gear > 0 else "unknown")
            ),
            # The dashboard surfaces a promote-prompt when this is True:
            # auto-detection exceeded the user override.
            "auto_exceeds_override": (auto_gear > 0 and override_gear > 0 and auto_gear > override_gear),
            "clutch_mode": cfg.get("clutch_mode"),
            # Per-car peak-power RPM. >0 once the binned-median
            # estimator has accumulated enough WOT torque samples.
            "peak_power_rpm": round(r.peak_power_rpm_estimate, 0),
            # Per-car LoRA-head specialization norm. Excludes lora_B's
            # random init, so 0 == "global prior", non-zero == this car
            # has accumulated its own gradient on head_shift.
            "lora_row_norm": round(lora_norm, 4),
            "has_lora_head": lora_norm > 1e-4,
        })
    out.sort(key=lambda d: -d["minutes_estimate"])
    return out


def torque_curve_for(car_ordinal: int, max_points: int = 800) -> dict:
    """(rpm, torque) scatter for a given car.

    Returns down-sampled points + simple bin-averaged curve.
    """
    rpms: list[float] = []
    torques: list[float] = []
    for tbl in _iter_recent_rowgroups(max_files=64):
        ords = tbl.column("car_ordinal").to_numpy(zero_copy_only=False)
        rpm = tbl.column("rpm").to_numpy(zero_copy_only=False)
        tq = tbl.column("torque").to_numpy(zero_copy_only=False)
        mask = ords == car_ordinal
        if not mask.any():
            continue
        rpms.extend(rpm[mask].tolist())
        torques.extend(tq[mask].tolist())
    rpm_arr = np.array(rpms, dtype=np.float32)
    tq_arr = np.array(torques, dtype=np.float32)
    if rpm_arr.size == 0:
        return {"scatter": [], "curve": [], "peak_rpm": None, "sample_count": 0}
    # Random downsample for the scatter so the wire payload stays small.
    if rpm_arr.size > max_points:
        idx = np.random.choice(rpm_arr.size, size=max_points, replace=False)
        scatter = list(zip(rpm_arr[idx].tolist(), tq_arr[idx].tolist()))
    else:
        scatter = list(zip(rpm_arr.tolist(), tq_arr.tolist()))
    # Bin-averaged curve in 200 rpm buckets.
    if rpm_arr.size > 0:
        bins = np.arange(0, max(8000.0, float(rpm_arr.max()) + 200.0), 200.0)
        idx = np.digitize(rpm_arr, bins)
        curve: list[tuple[float, float]] = []
        for b in range(1, len(bins)):
            sel = idx == b
            if sel.sum() < 5:
                continue
            curve.append((float(bins[b - 1] + 100.0), float(tq_arr[sel].mean())))
        if curve:
            powers = [rpm * tq for rpm, tq in curve]
            peak_rpm = curve[int(np.argmax(powers))][0]
        else:
            peak_rpm = None
    else:
        curve = []
        peak_rpm = None
    return {
        "scatter": scatter,
        "curve": curve,
        "peak_rpm": peak_rpm,
        "sample_count": int(rpm_arr.size),
    }


def model_vs_heuristic_upshift_rpms(limit_decisions: int = 5000,
                              heuristic_upshift_threshold: float = 0.90) -> dict:
    """Compare model's upshift trigger rpm_norm distribution vs the heuristic's threshold.

    Reads decisions.jsonl, filters to UP actions, computes rpm/max_rpm
    distribution per car.
    """
    decisions = _tail_jsonl(DECISIONS_JSONL, limit_decisions)
    by_car: dict[int, list[float]] = defaultdict(list)
    for d in decisions:
        if int(d.get("action", -1)) != 1:
            continue
        rpm = float(d.get("rpm", 0.0))
        # decisions.jsonl doesn't carry max_rpm; we approximate by using a
        # per-car max gathered from the log. The frontend can request
        # cars_summary() to align.
        by_car[int(d.get("car_ordinal", 0))].append(rpm)
    # Look up per-car max_rpm from cars_summary
    summary = {row["car_ordinal"]: row["max_rpm"] for row in cars_summary()}
    out: list[dict] = []
    for ordinal, rpms_list in by_car.items():
        if not rpms_list:
            continue
        max_rpm = float(summary.get(ordinal, 0.0))
        if max_rpm <= 0:
            continue
        norm = [r / max_rpm for r in rpms_list]
        norm_arr = np.array(norm)
        out.append({
            "car_ordinal": ordinal,
            "mean_rpm_norm": round(float(norm_arr.mean()), 3),
            "p25": round(float(np.percentile(norm_arr, 25)), 3),
            "p50": round(float(np.percentile(norm_arr, 50)), 3),
            "p75": round(float(np.percentile(norm_arr, 75)), 3),
            "count": int(norm_arr.size),
        })
    return {
        "heuristic_threshold": heuristic_upshift_threshold,
        "cars": out,
    }


# ---------------------------------------------------------------------------
# Checkpoint introspection
# ---------------------------------------------------------------------------

def checkpoint_info() -> dict:
    """Light metadata about the global checkpoint without loading torch state."""
    p = Path("checkpoints/global/latest.pt")
    embedding_index = Path("checkpoints/global/embedding_index.json")
    info: dict[str, Any] = {
        "exists": p.exists(),
        "path": str(p),
        "size_bytes": p.stat().st_size if p.exists() else 0,
        "mtime": p.stat().st_mtime if p.exists() else None,
        "age_seconds": (time.time() - p.stat().st_mtime) if p.exists() else None,
    }
    if embedding_index.exists():
        try:
            info["embedding_index"] = json.loads(
                embedding_index.read_text(encoding="utf-8"))
        except Exception:
            pass
    return info


# These two need torch loaded; import lazily to keep dashboard startup fast.
def film_deltas_and_neighbors(top_k: int = 3) -> dict:
    """Per-car FiLM deltas from mean + nearest-neighbor cars by embedding.

    Returns {} when the checkpoint isn't ready yet -- the UI hides the
    panel in that case.
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        return {"ready": False, "reason": "torch not installed"}

    info = checkpoint_info()
    if not info.get("exists"):
        return {"ready": False, "reason": "no checkpoint yet"}

    # Lazy torch load.
    import torch as _torch
    try:
        sd = _torch.load(info["path"], map_location="cpu", weights_only=False)
    except Exception as e:
        return {"ready": False, "reason": f"load failed: {e!r}"}

    state = sd.get("model", {}) if isinstance(sd, dict) else {}
    embed_weight = state.get("embed_ordinal.weight")
    if embed_weight is None:
        return {"ready": False, "reason": "no embed_ordinal in checkpoint"}

    idx_path = Path("checkpoints/global/embedding_index.json")
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        mapping = idx.get("mapping", {})
    except Exception:
        mapping = {}
    # mapping: car_ordinal_str -> row_id. Row 0 is the heuristic prior; skip it.
    rows = {int(k): int(v) for k, v in mapping.items() if int(v) != 0}
    if not rows:
        return {"ready": True, "rows": [], "neighbors": []}

    W = embed_weight.numpy()           # [vocab, dim]
    user_indices = list(rows.values())
    user_vectors = W[user_indices]      # [N, dim]
    mean = user_vectors.mean(axis=0)
    deltas = np.linalg.norm(user_vectors - mean, axis=1)

    rows_out = []
    inv = {v: k for k, v in rows.items()}
    for i, idx_row in enumerate(user_indices):
        rows_out.append({
            "car_ordinal": inv[idx_row],
            "row": idx_row,
            "delta_from_mean": float(deltas[i]),
        })
    rows_out.sort(key=lambda d: -d["delta_from_mean"])

    # Nearest-neighbor matrix in cosine similarity.
    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    neighbors = []
    for i, idx_row_i in enumerate(user_indices):
        sims = []
        for j, idx_row_j in enumerate(user_indices):
            if i == j:
                continue
            sims.append((inv[idx_row_j], _cos(user_vectors[i], user_vectors[j])))
        sims.sort(key=lambda t: -t[1])
        neighbors.append({
            "car_ordinal": inv[idx_row_i],
            "neighbors": [{"car_ordinal": ord_, "cos": round(s, 4)}
                          for ord_, s in sims[:top_k]],
        })

    return {"ready": True, "rows": rows_out, "neighbors": neighbors}


# ---------------------------------------------------------------------------
# Alpha-decay curve (pure config math)
# ---------------------------------------------------------------------------

def alpha_decay_curve(current_user_shifts: int,
                       horizon: int = 5000,
                       floor: float = 0.05) -> dict:
    xs = list(range(0, horizon + 100, 100))
    ys = [max(floor, 1.0 - x / horizon) for x in xs]
    cur = max(floor, 1.0 - current_user_shifts / horizon)
    return {
        "xs": xs,
        "ys": ys,
        "current_x": current_user_shifts,
        "current_y": cur,
        "floor": floor,
        "horizon": horizon,
    }
