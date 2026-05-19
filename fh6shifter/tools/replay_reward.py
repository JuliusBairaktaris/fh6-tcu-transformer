"""Offline replay of the per-shift reward function over existing logs.

Use this to validate that reward weights produce sensible scores on YOUR
actual driving before any in-game RL session. Catches the "accel_z noise
floor too high" and "peak_power_rpm wobbly" failure modes flagged in the
plan's Risks section.

Usage:
    python -m fh6shifter.tools.replay_reward
    python -m fh6shifter.tools.replay_reward --log data/log --limit 50
    python -m fh6shifter.tools.replay_reward --json > rewards.json

Output (default): one line per admitted event, with reward components and
a final per-car summary.

Output (--json): a single JSON object suitable for the dashboard or any
notebook analysis. Stable schema -- DO NOT change keys without bumping a
visible version field.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..features import (
    CarState, FeatureBuilder, GEAR_SHIFTING_TRANSIENT,
    detect_shift_events, effective_rev_limit_rpm,
    populate_car_state_from_tick,
)
from ..log import iter_log_files
from ..reward import RewardConfig, compute_reward, build_window_from_parquet_rows
from ..telemetry import TickRecord


def _row_to_tick(row: dict) -> TickRecord:
    return TickRecord(recv_ns=int(row["recv_ns"]), fields={
        "is_race_on": row["is_race_on"],
        "timestamp_ms": row["timestamp_ms"],
        "engine_max_rpm": row["max_rpm"],
        "engine_idle_rpm": row["idle_rpm"],
        "current_engine_rpm": row["rpm"],
        "speed": row["speed"],
        "torque": row["torque"],
        "power": row["power"],
        "boost": row["boost"],
        "accel": row["accel"],
        "brake": row["brake"],
        "clutch": row["clutch"],
        "gear": row["gear"],
        "drivetrain_type": row["drivetrain_type"],
        "num_cylinders": row["num_cylinders"],
        "car_class": row["car_class"],
        "car_performance_index": row["car_performance_index"],
        "car_ordinal": row["car_ordinal"],
    })


def _load_all_rows(log_root: Path, max_files: int | None) -> dict[int, list[dict]]:
    """Bucket parquet rows by car_ordinal. max_files=None reads everything."""
    by_car: dict[int, list[dict]] = defaultdict(list)
    files = sorted(iter_log_files(log_root))
    if max_files is not None:
        files = files[-max_files:]
    # Use read_log_table so v1 files transparently gain NaN accel_x/y/z
    # columns -- driveline_shock then falls back to the torque path.
    from ..log import read_log_table
    for f in files:
        try:
            tbl = read_log_table(f)
        except Exception:
            continue
        for r in tbl.to_pylist():
            by_car[int(r["car_ordinal"])].append(r)
    for ord_id in by_car:
        by_car[ord_id].sort(key=lambda r: r["recv_ns"])
    return by_car


def replay_all(log_root: Path = Path("data/log"),
                *,
                cfg: RewardConfig | None = None,
                max_files: int | None = None,
                ) -> dict:
    cfg = cfg or RewardConfig()
    by_car = _load_all_rows(log_root, max_files)
    out_events: list[dict] = []
    per_car_summary: dict[int, dict] = {}
    rejection_counts: dict[str, int] = defaultdict(int)
    n_admitted = 0
    n_pseudo = 0
    n_real = 0

    for ordinal, rows in by_car.items():
        if len(rows) < cfg.window_pre_ticks + cfg.window_post_ticks + 16:
            continue
        # Build feature state for this car so peak_power_rpm becomes meaningful
        state = CarState(car_ordinal=ordinal)
        populate_car_state_from_tick(state, _row_to_tick(rows[0]))
        builder = FeatureBuilder(state)
        ticks = [_row_to_tick(r) for r in rows]
        for t in ticks:
            builder.update(t)
        state.update_peak_power_rpm()

        # Real shift events
        events = detect_shift_events(ticks)
        last_shift_ts: int | None = None
        per_car_rewards: list[float] = []
        per_car_components: dict[str, float] = defaultdict(float)
        per_car_component_n: dict[str, int] = defaultdict(int)
        rejections_for_car: dict[str, int] = defaultdict(int)

        for ev in events:
            lo = ev.t_start_idx - cfg.window_pre_ticks
            hi = ev.t_start_idx + cfg.window_post_ticks
            if lo < 0 or hi >= len(rows):
                continue
            window_rows = rows[lo: hi + 1]
            cur_ts = int(rows[ev.t_start_idx]["timestamp_ms"])
            last_dt_s = float("inf") if last_shift_ts is None \
                else max(0.0, (cur_ts - last_shift_ts) / 1000.0)
            window = build_window_from_parquet_rows(
                window_rows, ev.t_start_idx - lo, ev.direction,
                engine_max_rpm=state.engine_max_rpm,
                peak_power_rpm=state.peak_power_rpm_estimate,
                rpm_per_speed=state.rpm_per_speed,
                top_gear=max(state.observed_max_gear, 1),
                last_shift_dt_s=last_dt_s, pseudo=False,
                engine_rev_limit_rpm=effective_rev_limit_rpm(state),
            )
            result = compute_reward(window, cfg)
            last_shift_ts = cur_ts
            if not result.admitted:
                rejection_counts[result.reason] += 1
                rejections_for_car[result.reason] += 1
                continue
            n_admitted += 1
            n_real += 1
            per_car_rewards.append(result.total)
            for k, v in result.components.items():
                per_car_components[k] += v
                per_car_component_n[k] += 1
            out_events.append({
                "car_ordinal": ordinal,
                "direction": ev.direction,
                "gear_pre": ev.gear_pre,
                "gear_post": ev.gear_post,
                "ts_ms": cur_ts,
                "reward": round(result.total, 4),
                "components": {k: round(v, 4) for k, v in result.components.items()},
                "diagnostics": {k: round(v, 2) for k, v in result.diagnostics.items()
                                 if isinstance(v, (int, float))},
                "pseudo": False,
            })

        # Pseudo (HOLD-at-redline) events
        rev_lim_replay = effective_rev_limit_rpm(state)
        redline = cfg.pseudo_event_redline_pct * rev_lim_replay
        if rev_lim_replay > 0 and len(ticks) > cfg.window_pre_ticks + cfg.window_post_ticks:
            last_pseudo_ts: int | None = None
            for i in range(cfg.window_pre_ticks, len(ticks) - cfg.window_post_ticks - 1):
                f = ticks[i].fields
                if int(f.get("gear", 0)) == GEAR_SHIFTING_TRANSIENT:
                    continue
                if float(f.get("current_engine_rpm", 0)) < redline:
                    continue
                ts_ms = int(f.get("timestamp_ms", 0))
                if last_pseudo_ts is not None and \
                   (ts_ms - last_pseudo_ts) < cfg.pseudo_event_min_dt_ticks * 16:
                    continue
                lo = i - cfg.window_pre_ticks
                hi = i + cfg.window_post_ticks
                if lo < 0 or hi >= len(rows):
                    continue
                window = build_window_from_parquet_rows(
                    rows[lo: hi + 1], i - lo, None,
                    engine_max_rpm=state.engine_max_rpm,
                    peak_power_rpm=state.peak_power_rpm_estimate,
                    last_shift_dt_s=float("inf"), pseudo=True,
                    engine_rev_limit_rpm=rev_lim_replay,
                )
                result = compute_reward(window, cfg)
                if not result.admitted:
                    rejection_counts[result.reason] += 1
                    continue
                last_pseudo_ts = ts_ms
                n_admitted += 1
                n_pseudo += 1
                per_car_rewards.append(result.total)
                out_events.append({
                    "car_ordinal": ordinal,
                    "direction": None,
                    "ts_ms": ts_ms,
                    "reward": round(result.total, 4),
                    "components": {k: round(v, 4) for k, v in result.components.items()},
                    "pseudo": True,
                })

        if per_car_rewards:
            arr = np.array(per_car_rewards)
            per_car_summary[ordinal] = {
                "n_events": len(per_car_rewards),
                "reward_mean": round(float(arr.mean()), 4),
                "reward_p25": round(float(np.percentile(arr, 25)), 4),
                "reward_p50": round(float(np.percentile(arr, 50)), 4),
                "reward_p75": round(float(np.percentile(arr, 75)), 4),
                "reward_min": round(float(arr.min()), 4),
                "reward_max": round(float(arr.max()), 4),
                "engine_max_rpm": state.engine_max_rpm,
                "peak_power_rpm": round(state.peak_power_rpm_estimate, 0),
                "rejection_counts": dict(rejections_for_car),
                "component_means": {
                    k: round(per_car_components[k] / per_car_component_n[k], 4)
                    for k in per_car_components if per_car_component_n[k] > 0
                },
            }

    return {
        "schema_version": 1,
        "config": cfg.__dict__,
        "n_admitted": n_admitted,
        "n_real_shifts": n_real,
        "n_pseudo_events": n_pseudo,
        "rejection_counts": dict(rejection_counts),
        "per_car": {str(k): v for k, v in per_car_summary.items()},
        "events": out_events,
    }


def _print_summary(result: dict, *, max_events: int = 50) -> None:
    print(f"== Reward replay (schema v{result['schema_version']}) ==")
    print(f"  admitted events: {result['n_admitted']} "
          f"(real shifts: {result['n_real_shifts']}, "
          f"HOLD-at-redline pseudo: {result['n_pseudo_events']})")
    if result["rejection_counts"]:
        print("  rejections:")
        for reason, n in sorted(result["rejection_counts"].items(),
                                  key=lambda kv: -kv[1]):
            print(f"    {reason:30s}  {n}")
    print()
    print("== Per-car summary ==")
    print(f"  {'car':>10} {'N':>5} {'mean':>8} {'p25':>8} {'p50':>8} "
          f"{'p75':>8} {'min':>8} {'max':>8}   peak_rpm")
    for ord_str, s in sorted(result["per_car"].items(),
                              key=lambda kv: -kv[1]["n_events"]):
        print(f"  {ord_str:>10} {s['n_events']:>5d} "
              f"{s['reward_mean']:>8.3f} {s['reward_p25']:>8.3f} "
              f"{s['reward_p50']:>8.3f} {s['reward_p75']:>8.3f} "
              f"{s['reward_min']:>8.3f} {s['reward_max']:>8.3f}   "
              f"{int(s['peak_power_rpm']):>6d}")
    print()
    print(f"== Last {max_events} events ==")
    print(f"  {'car':>8}  {'dir':>5}  {'reward':>7}  {'speed_dip':>9} "
          f"{'under_rev':>10}  {'over_rev':>9}  {'rec':>6}  {'lag':>6}  "
          f"{'shock':>6}")
    for ev in result["events"][-max_events:]:
        comps = ev["components"]
        direction = ev["direction"] or ("hold*" if ev["pseudo"] else "?")
        print(f"  {ev['car_ordinal']:>8}  {direction:>5}  "
              f"{ev['reward']:>7.3f}  "
              f"{comps.get('speed_dip', 0):>9.3f} "
              f"{comps.get('under_rev_up', 0):>10.3f}  "
              f"{comps.get('over_rev', 0):>9.3f}  "
              f"{comps.get('recovery', 0):>6.3f}  "
              f"{comps.get('shift_lag', 0):>6.3f}  "
              f"{comps.get('driveline_shock', 0):>6.3f}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", default="data/log", help="path to parquet log root")
    p.add_argument("--max-files", type=int, default=None,
                   help="limit to the last N parquet files (default: all)")
    p.add_argument("--runtime-config", default="configs/runtime.json",
                   help="runtime config (for rl.reward weights)")
    p.add_argument("--limit", type=int, default=50,
                   help="how many recent events to print in the table")
    p.add_argument("--json", action="store_true",
                   help="emit JSON to stdout (no human summary)")
    args = p.parse_args(argv)

    runtime_path = Path(args.runtime_config)
    if runtime_path.exists():
        runtime_cfg = json.loads(runtime_path.read_text(encoding="utf-8"))
        cfg = RewardConfig.from_runtime(runtime_cfg)
    else:
        cfg = RewardConfig()

    result = replay_all(Path(args.log), cfg=cfg, max_files=args.max_files)
    if args.json:
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        _print_summary(result, max_events=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
