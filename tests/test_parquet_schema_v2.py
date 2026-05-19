"""Parquet schema v2 migration tests.

Run via:
    uv run python -m tests.test_parquet_schema_v2     # standalone
    pytest tests/test_parquet_schema_v2.py            # with pytest
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def test_v1_file_reads_with_nan_accel_columns():
    """Synthesize a v1 parquet (no accel_x/y/z columns) and confirm
    read_log_table appends NaN-filled columns transparently."""
    from fh6shifter.log import read_log_table

    v1_fields = [
        ("recv_ns", pa.int64()),
        ("car_ordinal", pa.int32()),
        ("timestamp_ms", pa.uint32()),
        ("is_race_on", pa.int8()),
        ("gear", pa.int8()),
        ("accel", pa.uint8()),
        ("brake", pa.uint8()),
        ("clutch", pa.uint8()),
        ("rpm", pa.float32()),
        ("max_rpm", pa.float32()),
        ("idle_rpm", pa.float32()),
        ("speed", pa.float32()),
        ("torque", pa.float32()),
        ("power", pa.float32()),
        ("boost", pa.float32()),
        ("drivetrain_type", pa.int8()),
        ("num_cylinders", pa.int8()),
        ("car_class", pa.int8()),
        ("car_performance_index", pa.int16()),
        ("action", pa.int8()),
        ("confidence", pa.float32()),
        ("mode", pa.int8()),
    ]
    schema_v1 = pa.schema(v1_fields)
    n = 4
    cols = {name: [0] * n for name, _ in v1_fields}
    table = pa.Table.from_pydict(cols, schema=schema_v1)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v1.parquet")
        pq.write_table(table, path)
        out = read_log_table(path)

    assert "accel_x" in out.column_names
    assert "accel_y" in out.column_names
    assert "accel_z" in out.column_names
    for col in ("accel_x", "accel_y", "accel_z"):
        vals = out.column(col).to_pylist()
        assert len(vals) == n
        # NaN survives the round-trip but compares as != self.
        assert all(v != v for v in vals), f"{col} should be NaN, got {vals}"


def test_v2_appender_writes_schema_version_metadata():
    """ParquetAppender must stamp v2 metadata on the file."""
    from fh6shifter.log import (
        LogRow, ParquetAppender, _SCHEMA_VERSION_KEY,
        _detect_schema_version,
    )

    with tempfile.TemporaryDirectory() as d:
        app = ParquetAppender(root=d, flush_rows=1)
        fields = {
            "car_ordinal": 3852, "timestamp_ms": 100, "is_race_on": 1,
            "gear": 4, "accel": 200, "brake": 0, "clutch": 0,
            "current_engine_rpm": 6000.0, "engine_max_rpm": 9000.0,
            "engine_idle_rpm": 700.0, "speed": 30.0, "torque": 400.0,
            "power": 200.0, "boost": 0.0, "drivetrain_type": 1,
            "num_cylinders": 8, "car_class": 5, "car_performance_index": 800,
            "accel_x": 1.5, "accel_y": -0.2, "accel_z": 9.7,
        }
        app.append(LogRow(recv_ns=1, fields=fields, action=0, confidence=1.0, mode=0))
        app.flush()

        # Locate the single emitted file
        from pathlib import Path
        files = list(Path(d).glob("*/*.parquet"))
        assert len(files) == 1
        t = pq.read_table(files[0])
        assert _detect_schema_version(t) == 2
        assert "accel_z" in t.column_names
        az = t.column("accel_z").to_pylist()
        # float32 round-trip: tolerate ~1e-5 precision loss
        assert abs(az[0] - 9.7) < 1e-4, f"accel_z roundtrip drifted: {az[0]}"


def test_driveline_shock_prefers_accel_z_when_present():
    """When accel_z has >=8 finite samples in the post-shift window the
    driveline_shock signal must come from accel_z, not torque."""
    from fh6shifter.reward import (
        RewardConfig, ShiftWindow, _component_driveline_shock,
    )

    n = 32
    rpm = np.full(n, 5000.0, dtype=np.float32)
    speed = np.full(n, 30.0, dtype=np.float32)
    throttle = np.full(n, 1.0, dtype=np.float32)
    brake = np.zeros(n, dtype=np.float32)
    gear = np.full(n, 5, dtype=np.int8)
    ts = np.arange(n, dtype=np.int64) * 16
    in_race = np.ones(n, dtype=np.int8)

    # Torque: noisy but bounded, range = 200 Nm
    torque = np.full(n, 400.0, dtype=np.float32)
    torque[8] = 500.0
    torque[12] = 300.0

    # accel_z: big spike right after the shift idx
    accel_z = np.full(n, 9.8, dtype=np.float32)
    accel_z[5:8] = 60.0  # post-shift spike (40 m/s^2 above baseline)
    accel_z[8:14] = 9.8

    win = ShiftWindow(
        rpm=rpm, speed_ms=speed, throttle=throttle, brake=brake,
        gear=gear, timestamp_ms=ts, torque=torque, is_race_on=in_race,
        shift_idx=4, engine_max_rpm=10000.0, peak_power_rpm=8500.0,
        direction="up", pseudo=False, last_shift_dt_s=2.0,
        accel_z=accel_z,
    )
    cfg = RewardConfig()
    val, dbg = _component_driveline_shock(win, cfg)
    assert dbg["shock_signal"] == "accel_z", dbg
    assert dbg["accel_z_range"] > 40.0
    assert val < 0


def test_driveline_shock_falls_back_to_torque_for_v1():
    """When accel_z is all NaN (v1 schema migration), fall back to torque."""
    from fh6shifter.reward import (
        RewardConfig, ShiftWindow, _component_driveline_shock,
    )

    n = 32
    rpm = np.full(n, 5000.0, dtype=np.float32)
    speed = np.full(n, 30.0, dtype=np.float32)
    throttle = np.full(n, 1.0, dtype=np.float32)
    brake = np.zeros(n, dtype=np.float32)
    gear = np.full(n, 5, dtype=np.int8)
    ts = np.arange(n, dtype=np.int64) * 16
    in_race = np.ones(n, dtype=np.int8)
    torque = np.full(n, 400.0, dtype=np.float32)
    torque[5:10] = 1500.0  # big swing -> shock

    win = ShiftWindow(
        rpm=rpm, speed_ms=speed, throttle=throttle, brake=brake,
        gear=gear, timestamp_ms=ts, torque=torque, is_race_on=in_race,
        shift_idx=4, engine_max_rpm=10000.0, peak_power_rpm=8500.0,
        direction="up", pseudo=False, last_shift_dt_s=2.0,
        accel_z=None,  # v1 fallback: __post_init__ fills with NaN
    )
    cfg = RewardConfig()
    val, dbg = _component_driveline_shock(win, cfg)
    assert dbg["shock_signal"] == "torque", dbg
    assert dbg["torque_range"] > 1000.0
    assert val < 0


def main() -> int:
    tests = [
        test_v1_file_reads_with_nan_accel_columns,
        test_v2_appender_writes_schema_version_metadata,
        test_driveline_shock_prefers_accel_z_when_present,
        test_driveline_shock_falls_back_to_torque_for_v1,
    ]
    failed = 0
    for t in tests:
        name = t.__name__
        try:
            t()
        except AssertionError as e:
            print(f"FAIL: {name}: {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: {name}: {type(e).__name__}: {e}")
            failed += 1
        else:
            print(f"PASS: {name}")
    if failed:
        print(f"\n{failed} test(s) failed.")
        return 1
    print("\nALL GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
