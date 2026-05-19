"""Tests for fh6shifter.per_car_state."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from fh6shifter.features import compute_peak_power_rpm
from fh6shifter.per_car_state import (
    PerCarRecord, PerCarStateStore, SCHEMA_VERSION,
)


def test_record_v2_file_loads_with_peak_power_default_zero() -> None:
    """v2 files on disk (no peak_power_rpm_estimate field) must load
    cleanly with the new field defaulting to 0.0. The estimate
    re-acquires live as torque-curve samples arrive."""
    v2_payload = {
        "car_ordinal": 1234,
        "auto_gear_count": 6,
        "minutes_driven": 12.5,
        "last_active_at": 1.7e9,
        "engine_max_rpm": 9000.0,
        "observed_rev_limit_rpm": 8400.0,
        "rev_limit_verified": True,
        "gear_dwell": {"1": 50, "2": 200, "3": 800},
        "rpm_per_speed": {"3": 100.0, "4": 75.0},
        # NOTE: no peak_power_rpm_estimate field (v2 schema)
    }
    rec = PerCarRecord.from_json(v2_payload)
    assert rec.peak_power_rpm_estimate == 0.0
    assert rec.observed_rev_limit_rpm == 8400.0
    assert rec.rpm_per_speed == {3: 100.0, 4: 75.0}


def test_record_v3_round_trip() -> None:
    """v3 record round-trips through to_json/from_json with the new
    peak_power_rpm_estimate field intact."""
    rec_in = PerCarRecord(
        car_ordinal=42, auto_gear_count=7, engine_max_rpm=10000.0,
        peak_power_rpm_estimate=7345.0,
    )
    d = rec_in.to_json()
    assert d["peak_power_rpm_estimate"] == 7345.0
    rec_out = PerCarRecord.from_json(d)
    assert rec_out.peak_power_rpm_estimate == 7345.0


def test_store_persists_peak_power_estimate() -> None:
    """End-to-end: store accumulates WOT torque samples, the recompute
    runs at the 64-sample cadence, and the value lands on disk."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "per_car_state.json"
        store = PerCarStateStore(path=path, flush_interval_s=0.0)
        # Push 100 WOT ticks with a synthetic torque curve peaking at 6000 RPM.
        # Use a triangular torque(rpm) so rpm * torque peaks above 6000.
        rng = np.random.default_rng(0)
        for i in range(200):
            rpm = float(3000 + i * 30)  # 3000 -> 8970
            torque = float(max(0.0, 500.0 - abs(rpm - 6000.0) / 10.0))
            torque += float(rng.normal(0.0, 5.0))
            store.update_tick(
                ordinal=1, gear=3, is_shifting=False, in_race=True,
                engine_max_rpm=10000.0, rpm=rpm,
                accel_norm=1.0, clutch_norm=0.0, speed_ms=30.0,
                torque_nm=torque,
            )
        store.flush()
        rec = store.get(1)
        assert rec is not None
        # Peak power = max(rpm * torque). With this curve, peak should
        # be above 6000 (where rpm * torque maxes out). Allow generous
        # tolerance for the binning.
        assert 5500.0 <= rec.peak_power_rpm_estimate <= 8000.0, \
            f"unexpected estimate {rec.peak_power_rpm_estimate}"

        # Round-trip through disk.
        store2 = PerCarStateStore(path=path)
        rec2 = store2.get(1)
        assert rec2 is not None
        assert abs(rec2.peak_power_rpm_estimate - rec.peak_power_rpm_estimate) < 1.0


def test_store_skips_torque_accumulation_when_throttle_low() -> None:
    """Light-throttle ticks must not pollute the torque curve. Engine
    is making sub-peak torque under partial throttle, so including
    those samples would drag the binned median down at low RPMs."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "per_car_state.json"
        store = PerCarStateStore(path=path, flush_interval_s=0.0)
        # 200 ticks at light throttle.
        for i in range(200):
            store.update_tick(
                ordinal=1, gear=3, is_shifting=False, in_race=True,
                engine_max_rpm=10000.0, rpm=4000.0,
                accel_norm=0.3, clutch_norm=0.0, speed_ms=30.0,
                torque_nm=200.0,
            )
        # No WOT samples -> estimate stays at 0 (the default cold-start).
        rec = store.get(1)
        assert rec is not None
        assert rec.peak_power_rpm_estimate == 0.0


def test_compute_peak_power_rpm_falls_back_on_insufficient_samples() -> None:
    """Pure-function fallback: <64 samples returns 0.85 * fallback."""
    rpms = np.linspace(2000, 6000, 30)
    tqs = np.full(30, 400.0)
    est = compute_peak_power_rpm(rpms, tqs, fallback_max_rpm=8000.0)
    assert est == 0.85 * 8000.0


def test_compute_peak_power_rpm_finds_clear_peak() -> None:
    """Synthetic clear peak at 7000 RPM should be recovered."""
    rpms = np.linspace(3000, 9000, 200)
    # torque peaks at 7000; rpm*torque also peaks near 7000
    tqs = np.maximum(0.0, 500.0 - np.abs(rpms - 7000.0) / 8.0)
    est = compute_peak_power_rpm(rpms, tqs, fallback_max_rpm=10000.0)
    assert 6500.0 <= est <= 7500.0


def test_schema_version_is_3() -> None:
    """Sanity: bumped to 3 after adding peak_power_rpm_estimate."""
    assert SCHEMA_VERSION == 3


def main() -> int:
    tests = [
        test_record_v2_file_loads_with_peak_power_default_zero,
        test_record_v3_round_trip,
        test_store_persists_peak_power_estimate,
        test_store_skips_torque_accumulation_when_throttle_low,
        test_compute_peak_power_rpm_falls_back_on_insufficient_samples,
        test_compute_peak_power_rpm_finds_clear_peak,
        test_schema_version_is_3,
    ]
    fails = 0
    for fn in tests:
        try:
            fn()
            print(f"  OK   {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL {fn.__name__}: {e}")
        except Exception as e:
            fails += 1
            print(f"  ERR  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - fails}/{len(tests)} passed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
