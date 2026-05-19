"""Lightweight cross-process status board.

Both infer_proc and train_proc write small JSON snapshots to data/status/
so the TUI (which is read-only) can render without a socket or IPC.

Snapshots are flushed via atomic write (write to .tmp, os.replace).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

ROOT = Path("data/status")


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    # On Windows, os.replace can transiently fail with WinError 5 if antivirus
    # or another reader briefly opens the file. Retry a handful of times before
    # giving up. Status writes are non-critical; drop on terminal failure.
    last_err = None
    for delay in (0.0, 0.01, 0.05, 0.1, 0.2):
        if delay:
            time.sleep(delay)
        try:
            os.replace(tmp, path)
            return
        except OSError as e:
            last_err = e
    # Could not replace -- discard the temp file silently.
    try:
        tmp.unlink()
    except OSError:
        pass


def write_infer_status(payload: dict) -> None:
    payload = {**payload, "_wall": time.time()}
    _atomic_write(ROOT / "infer.json", payload)


def write_train_status(payload: dict) -> None:
    payload = {**payload, "_wall": time.time()}
    _atomic_write(ROOT / "train.json", payload)


def read_infer_status() -> dict | None:
    p = ROOT / "infer.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_train_status() -> dict | None:
    p = ROOT / "train.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_telemetry_status(payload: dict) -> None:
    payload = {**payload, "_wall": time.time()}
    _atomic_write(ROOT / "telemetry.json", payload)


def read_telemetry_status() -> dict | None:
    p = ROOT / "telemetry.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
