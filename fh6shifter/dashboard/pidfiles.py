"""PID files for orphan reattachment across dashboard restarts.

Layout: data/run/<name>.json with { pid, started_at, cmdline }.
cmdline is recorded so we can defend against PID reuse: if the PID is
alive but its cmdline no longer matches what we launched, we treat the
slot as stale.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import psutil
except ImportError:  # pragma: no cover -- psutil is in requirements
    psutil = None  # type: ignore[assignment]


PID_DIR = Path("data/run")


@dataclass(frozen=True)
class PidRecord:
    name: str
    pid: int
    started_at: float
    cmdline: tuple[str, ...]

    @property
    def path(self) -> Path:
        return PID_DIR / f"{self.name}.json"


def _path_for(name: str) -> Path:
    return PID_DIR / f"{name}.json"


def write(name: str, pid: int, cmdline: list[str]) -> None:
    PID_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"pid": int(pid), "started_at": time.time(), "cmdline": list(cmdline)}
    p = _path_for(name)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, p)


def clear(name: str) -> None:
    p = _path_for(name)
    try:
        p.unlink()
    except FileNotFoundError:
        pass


def read(name: str) -> PidRecord | None:
    p = _path_for(name)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return PidRecord(name=name, pid=int(d["pid"]),
                         started_at=float(d.get("started_at", 0.0)),
                         cmdline=tuple(d.get("cmdline", [])))
    except Exception:
        return None


def is_alive(record: PidRecord) -> bool:
    """True iff the PID is running AND its cmdline matches the recorded one.

    The cmdline check defends against PID reuse: if a different process
    has taken the slot, we don't want to claim it as ours.
    """
    if psutil is None:
        return False
    try:
        proc = psutil.Process(record.pid)
    except psutil.NoSuchProcess:
        return False
    if not proc.is_running():
        return False
    try:
        actual = tuple(proc.cmdline())
    except (psutil.AccessDenied, psutil.NoSuchProcess):
        return False
    # Loose match: any element of our recorded cmdline must appear somewhere.
    # Subprocess.Popen normalizes the command line on Windows, so exact
    # equality is unreliable. We require the module name to appear.
    target_marker: str | None = None
    for arg in record.cmdline:
        if arg.startswith("fh6shifter."):
            target_marker = arg
            break
    if target_marker is None:
        return False
    return any(target_marker in a for a in actual)


def list_alive() -> dict[str, PidRecord]:
    out: dict[str, PidRecord] = {}
    if not PID_DIR.exists():
        return out
    for f in PID_DIR.glob("*.json"):
        name = f.stem
        rec = read(name)
        if rec is None:
            continue
        if is_alive(rec):
            out[name] = rec
        else:
            # stale -- clean up so we don't try to attach again
            clear(name)
    return out
