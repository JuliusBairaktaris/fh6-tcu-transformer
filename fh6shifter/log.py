"""Parquet append-only telemetry/event log.

Inference writes here. Training reads from here.

Schema (one row per de-duped sim tick):
    recv_ns           : int64   monotonic_ns at receive time
    car_ordinal       : int32
    timestamp_ms      : uint32
    is_race_on        : int8
    gear              : int8
    accel             : uint8
    brake             : uint8
    clutch            : uint8
    rpm               : float32
    max_rpm           : float32
    idle_rpm          : float32
    speed             : float32
    torque            : float32
    power             : float32
    boost             : float32
    drivetrain_type   : int8
    num_cylinders     : int8
    car_class         : int8
    car_performance_index: int16
    action            : int8   (0=hold, 1=up, 2=down, -1=not_decided)
    confidence        : float32  (0..1, NaN if not_decided)
    mode              : int8   (0=observing, 1=active)
    accel_x           : float32  body-frame longitudinal accel (m/s^2, v2+)
    accel_y           : float32  body-frame lateral accel       (m/s^2, v2+)
    accel_z           : float32  body-frame vertical accel      (m/s^2, v2+)

File layout: ./data/log/YYYYMMDD/HHMMSS_micros.parquet
Each flush writes its OWN small, self-contained Parquet file. This makes
the log crash-safe: a hard kill loses at most the unflushed buffer, never
the previously-flushed data. The reader globs all files in date dirs.

Schema versioning
-----------------

Each parquet file carries a ``LOG_SCHEMA_VERSION`` custom-metadata key
(``fh6_log_schema_version``). v2 added ``accel_x`` / ``accel_y`` /
``accel_z`` body-frame acceleration columns.

Readers should use ``read_log_table()`` instead of raw ``pq.read_table``;
it auto-migrates v1 files by appending NaN columns so downstream code
can treat the new columns as always-present. ``range(accel_z)``-based
driveline_shock falls back to torque range when accel_z is all-NaN.

Note: data/ is gitignored, so the wall-clock filenames and recv_ns timestamps
never leave this machine. If you later want to publish sample training data
publicly, sanitize these fields first.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# Parquet log schema version. v2 added accel_x/y/z. Stored as
# file-level metadata so readers can detect v1 files (which lack those
# columns) and synthesize the new columns as NaN.
LOG_SCHEMA_VERSION = 2
_SCHEMA_VERSION_KEY = b"fh6_log_schema_version"

_V2_FIELDS = [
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
    ("accel_x", pa.float32()),
    ("accel_y", pa.float32()),
    ("accel_z", pa.float32()),
]
SCHEMA = pa.schema(
    _V2_FIELDS,
    metadata={_SCHEMA_VERSION_KEY: str(LOG_SCHEMA_VERSION).encode("ascii")},
)
# Columns added in v2. Readers use this list when migrating v1 files.
_V2_NEW_COLUMNS = ("accel_x", "accel_y", "accel_z")


def _dir_for_day(root: Path, t: float | None = None) -> Path:
    t = t if t is not None else time.time()
    day = time.strftime("%Y%m%d", time.localtime(t))
    out = root / day
    out.mkdir(parents=True, exist_ok=True)
    return out


def _unique_flush_name(t: float | None = None) -> str:
    t = t if t is not None else time.time()
    hms = time.strftime("%H%M%S", time.localtime(t))
    micros = int((t - int(t)) * 1_000_000)
    return f"{hms}_{micros:06d}.parquet"


@dataclass
class LogRow:
    recv_ns: int
    fields: dict
    action: int = -1
    confidence: float = float("nan")
    mode: int = 0

    def to_arrow_dict(self) -> dict:
        f = self.fields
        return {
            "recv_ns": int(self.recv_ns),
            "car_ordinal": int(f.get("car_ordinal", 0)),
            "timestamp_ms": int(f.get("timestamp_ms", 0)) & 0xFFFFFFFF,
            "is_race_on": int(f.get("is_race_on", 0)),
            "gear": int(f.get("gear", 0)),
            "accel": int(f.get("accel", 0)) & 0xFF,
            "brake": int(f.get("brake", 0)) & 0xFF,
            "clutch": int(f.get("clutch", 0)) & 0xFF,
            "rpm": float(f.get("current_engine_rpm", 0.0)),
            "max_rpm": float(f.get("engine_max_rpm", 0.0)),
            "idle_rpm": float(f.get("engine_idle_rpm", 0.0)),
            "speed": float(f.get("speed", 0.0)),
            "torque": float(f.get("torque", 0.0)),
            "power": float(f.get("power", 0.0)),
            "boost": float(f.get("boost", 0.0)),
            "drivetrain_type": int(f.get("drivetrain_type", 0)),
            "num_cylinders": int(f.get("num_cylinders", 0)),
            "car_class": int(f.get("car_class", 0)),
            "car_performance_index": int(f.get("car_performance_index", 0)),
            "action": int(self.action),
            "confidence": float(self.confidence) if self.confidence == self.confidence else float("nan"),
            "mode": int(self.mode),
            "accel_x": float(f.get("accel_x", 0.0)),
            "accel_y": float(f.get("accel_y", 0.0)),
            "accel_z": float(f.get("accel_z", 0.0)),
        }


class ParquetAppender:
    """Crash-safe append log: each flush writes a fresh, fully-finalized Parquet file.

    Loss on hard kill is bounded to the un-flushed in-memory buffer.
    """

    def __init__(self, root: str | Path = "data/log",
                 flush_rows: int = 512, flush_seconds: float = 2.0):
        self.root = Path(root)
        self.flush_rows = flush_rows
        self.flush_seconds = flush_seconds
        self._buf: list[dict] = []
        self._last_flush: float = time.monotonic()
        self._lock = threading.Lock()

    def append(self, row: LogRow) -> None:
        with self._lock:
            self._buf.append(row.to_arrow_dict())
            now = time.monotonic()
            need_flush = len(self._buf) >= self.flush_rows or (now - self._last_flush) >= self.flush_seconds
            if need_flush:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buf:
            self._last_flush = time.monotonic()
            return
        t_now = time.time()
        day_dir = _dir_for_day(self.root, t_now)
        out_path = day_dir / _unique_flush_name(t_now)

        cols = {name: [] for name in SCHEMA.names}
        for r in self._buf:
            for k, v in r.items():
                cols[k].append(v)
        table = pa.Table.from_pydict(cols, schema=SCHEMA)
        # Atomic via temp-then-rename so partial writes never appear as readable files.
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        pq.write_table(table, tmp_path, compression="snappy", use_dictionary=True)
        # Retry rename for transient Windows WinError 5 (AV races).
        last_err = None
        for delay in (0.0, 0.01, 0.05, 0.1):
            if delay:
                time.sleep(delay)
            try:
                tmp_path.replace(out_path)
                break
            except OSError as e:
                last_err = e
        else:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise last_err if last_err else OSError("rename failed")
        self._buf.clear()
        self._last_flush = time.monotonic()


def read_log_day(path: Path) -> pa.Table:
    """Backward-compatible alias. Prefer ``read_log_table`` for new code."""
    return read_log_table(path)


def read_log_table(path: Path | str) -> pa.Table:
    """Read a parquet log file, auto-migrating older schema versions.

    v1 files predate ``accel_x``, ``accel_y``, ``accel_z``. Returned
    table always has the full v2 column set; missing columns are filled
    with NaN. The schema metadata of the returned table reflects the
    on-disk version (so callers can detect "v1 file" if they care).
    """
    t = pq.read_table(path)
    on_disk_version = _detect_schema_version(t)
    if on_disk_version >= LOG_SCHEMA_VERSION:
        return t

    n = t.num_rows
    added = {}
    existing = set(t.column_names)
    for name in _V2_NEW_COLUMNS:
        if name in existing:
            continue
        arr = pa.array(np.full(n, np.nan, dtype=np.float32), type=pa.float32())
        added[name] = arr
    if not added:
        return t

    # Append the new columns. Order doesn't matter for downstream
    # column-by-name access; we don't enforce the v2 ordering on read.
    out = t
    for name, arr in added.items():
        out = out.append_column(name, arr)
    return out


def _detect_schema_version(t: pa.Table) -> int:
    """Best-effort schema version from file metadata. v1 files won't
    have the key set; we treat their absence as 1."""
    md = t.schema.metadata or {}
    val = md.get(_SCHEMA_VERSION_KEY)
    if val is None:
        return 1
    try:
        return int(val.decode("ascii"))
    except Exception:
        return 1


def iter_log_files(root: str | Path = "data/log") -> Iterable[Path]:
    """Yield all flushed Parquet files across all day directories, sorted by path
    (which gives YYYYMMDD/HHMMSS ordering)."""
    root = Path(root)
    if not root.exists():
        return []
    return sorted(root.glob("*/*.parquet"))
