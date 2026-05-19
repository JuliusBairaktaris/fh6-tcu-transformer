"""Atomic checkpoint save / load with mtime-based hot reload.

Protocol (docs/ARCHITECTURE.md sec. 7):
  - Write to `target.pt.tmp-<uuid>`
  - fsync, close
  - Rotate prev2.pt <- prev.pt <- latest.pt
  - os.replace(tmp, latest.pt)  (atomic on NTFS for same-volume rename)

Hot reload (inference side):
  - poll latest.pt mtime; on change, load into staging model
  - smoke-test staging model with a fixed input
  - on accept: atomic Python reference swap
  - on reject: keep current model, log warning
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import torch


def _replace_with_retry(tmp: Path, dst: Path, retries: tuple[float, ...] = (0.0, 0.01, 0.05, 0.1, 0.25)) -> None:
    """os.replace with backoff for transient Windows WinError 5 / AV races."""
    last_err: OSError | None = None
    for delay in retries:
        if delay:
            time.sleep(delay)
        try:
            os.replace(tmp, dst)
            return
        except OSError as e:
            last_err = e
    raise last_err if last_err is not None else OSError("replace failed")


@dataclass
class CheckpointPaths:
    root: Path
    latest: Path
    prev: Path
    prev2: Path
    embedding_index: Path

    @classmethod
    def for_global(cls, base: str | Path = "checkpoints") -> "CheckpointPaths":
        root = Path(base) / "global"
        root.mkdir(parents=True, exist_ok=True)
        return cls(
            root=root,
            latest=root / "latest.pt",
            prev=root / "prev.pt",
            prev2=root / "prev2.pt",
            embedding_index=root / "embedding_index.json",
        )


@dataclass
class PerCarCheckpointPaths:
    """Filesystem layout for the optional per-car LoRA backup files
    (``docs/ARCHITECTURE.md`` §4). The authoritative LoRA weights live
    inside the global checkpoint; these files are emitted alongside as
    a portable, per-car artifact for offline analysis and external
    inspection. They are NOT required for inference or training -- the
    global checkpoint carries the same weights in its state_dict.
    """
    root: Path
    head_lora: Path
    meta: Path
    torque_curve: Path

    @classmethod
    def for_car(cls, ordinal: int, base: str | Path = "checkpoints"
                ) -> "PerCarCheckpointPaths":
        root = Path(base) / "per_car" / str(int(ordinal))
        root.mkdir(parents=True, exist_ok=True)
        return cls(
            root=root,
            head_lora=root / "head_lora.pt",
            meta=root / "meta.json",
            torque_curve=root / "torque_curve.parquet",
        )


def atomic_save(path: Path, payload: dict) -> None:
    """Write a checkpoint atomically.

    Rotates previous versions first (best-effort) so a crash mid-write
    cannot wipe the last good checkpoint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Rotate prev2 <- prev <- latest before writing new latest
    prev = path.with_name(path.stem.replace("latest", "prev") + path.suffix) if "latest" in path.stem else None
    prev2 = path.with_name(path.stem.replace("latest", "prev2") + path.suffix) if "latest" in path.stem else None
    try:
        if prev and prev.exists():
            if prev2:
                try:
                    if prev2.exists():
                        prev2.unlink()
                except OSError:
                    pass
                prev.replace(prev2)
        if path.exists() and prev:
            path.replace(prev)
    except OSError:
        # Rotation failed; proceed anyway -- worst case we lose one old version.
        pass

    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    try:
        torch.save(payload, tmp)
        # fsync is best-effort: on Windows, opening a closed temp file just for
        # fsync sometimes fails. Atomicity comes from os.replace, not fsync
        # (which is only about power-loss durability).
        try:
            fd = os.open(str(tmp), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass
        _replace_with_retry(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_state(path: Path, map_location: str | torch.device = "cpu") -> dict | None:
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except Exception:
        return None


def save_embedding_index(path: Path, table_dict: dict) -> None:
    """Write the ordinal -> row mapping atomically (small, separate file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(table_dict, indent=2), encoding="utf-8")
    _replace_with_retry(tmp, path)


def load_embedding_index(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_per_car_lora(ordinal: int, payload: dict,
                       base: str | Path = "checkpoints") -> Path:
    """Atomic write of one car's ``head_lora.pt`` backup.

    Wraps ``payload`` (typically the output of
    ``LoRAHead.export_row`` plus per-car metadata) and writes
    ``checkpoints/per_car/{ordinal}/head_lora.pt`` via the same
    tmp+os.replace pattern as the global checkpoint.

    Returns the final path. Raises on filesystem errors so the caller
    can decide whether to log + continue or escalate. The global
    checkpoint is the authoritative source, so callers should treat
    a per-car write failure as best-effort and not block the global
    save on it.
    """
    paths = PerCarCheckpointPaths.for_car(ordinal, base=base)
    path = paths.head_lora
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    try:
        torch.save(payload, tmp)
        try:
            fd = os.open(str(tmp), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass
        _replace_with_retry(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def load_per_car_lora(ordinal: int, base: str | Path = "checkpoints",
                       map_location: str | torch.device = "cpu") -> dict | None:
    """Load a per-car LoRA backup. Returns None when the file is missing
    or unreadable -- callers fall back to the LoRA weights from the
    global checkpoint."""
    paths = PerCarCheckpointPaths.for_car(ordinal, base=base)
    if not paths.head_lora.exists():
        return None
    try:
        return torch.load(paths.head_lora, map_location=map_location,
                           weights_only=False)
    except Exception:
        return None


def save_per_car_meta(ordinal: int, meta: dict,
                       base: str | Path = "checkpoints") -> Path:
    """Atomic write of one car's ``meta.json`` (docs/ARCHITECTURE.md §4
    schema). Same retry pattern as save_embedding_index."""
    paths = PerCarCheckpointPaths.for_car(ordinal, base=base)
    path = paths.meta
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _replace_with_retry(tmp, path)
    return path


class HotReloader:
    """Poll a checkpoint file mtime and call back when it changes.

    Caller is responsible for the smoke-test + atomic swap on its end -- we
    just notify it that there is a new file to consider.
    """

    def __init__(self, path: Path, poll_interval_s: float = 0.25):
        self.path = Path(path)
        self.poll_interval_s = poll_interval_s
        self._last_mtime: float = 0.0
        if self.path.exists():
            self._last_mtime = self.path.stat().st_mtime

    def check(self) -> bool:
        """Return True if the file has changed since last check."""
        if not self.path.exists():
            return False
        m = self.path.stat().st_mtime
        if m > self._last_mtime:
            self._last_mtime = m
            return True
        return False

    def wait_seconds(self) -> float:
        return self.poll_interval_s
