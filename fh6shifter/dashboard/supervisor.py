"""Process supervisor for the dashboard.

Owns three child processes (telemetry / training / inference). Captures
stdout+stderr line-by-line, exposes state machine + restart policy, and
performs Windows-graceful shutdown via CTRL_BREAK_EVENT -> terminate ->
kill escalation.

The supervisor does NOT auto-start anything. The dashboard UI decides
what runs.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]

from . import pidfiles


# ---------------------------------------------------------------------------
# Process definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcessSpec:
    name: str                       # short id (telemetry / training / inference)
    label: str                      # display name
    args: tuple[str, ...]           # command line
    depends_on: tuple[str, ...] = ()  # informational only; used by UI ordering


def _runtime_dashboard_section() -> dict:
    """Read the optional dashboard config block from configs/runtime.json.

    Used for per-process --device overrides so the user can switch between
    CPU and GPU from the UI without editing CLI args by hand.
    """
    try:
        import json
        from pathlib import Path
        data = json.loads(Path("configs/runtime.json").read_text(encoding="utf-8"))
        section = data.get("dashboard") or {}
        if isinstance(section, dict):
            return section
    except Exception:
        pass
    return {}


def default_specs() -> dict[str, ProcessSpec]:
    py = sys.executable
    dash = _runtime_dashboard_section()
    # Note: "cuda:0" is the right value on AMD ROCm too -- the AMD ROCm
    # SDK exposes the GPU through PyTorch's CUDA API, so `torch.device("cuda:0")`
    # selects the Radeon. "cpu" disables GPU. Users can switch live from
    # the dashboard Settings panel; each restart re-reads runtime.json.
    dev_train = str(dash.get("device_train", "cuda:0"))
    dev_infer = str(dash.get("device_infer", "cuda:0"))
    return {
        "telemetry": ProcessSpec(
            name="telemetry",
            label="Telemetry",
            args=(py, "-u", "-m", "fh6shifter.telemetry_proc"),
        ),
        "training": ProcessSpec(
            name="training",
            label="Training",
            args=(py, "-u", "-m", "fh6shifter.train", "--device", dev_train),
            depends_on=("telemetry",),
        ),
        "inference": ProcessSpec(
            name="inference",
            label="Inference",
            args=(py, "-u", "-m", "fh6shifter.infer", "--device", dev_infer),
            depends_on=("telemetry",),
        ),
    }


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

# stopped -> starting -> running -> stopping -> stopped
#                                 \-> crashed (exit != 0 unexpectedly)
STATE_STOPPED = "stopped"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_STOPPING = "stopping"
STATE_CRASHED = "crashed"
STATE_ATTACHED = "attached"  # we reconnected to an existing PID; logs unavailable


RESTART_MANUAL = "manual"
RESTART_ON_CRASH = "on_crash"
RESTART_OFF = "off"
VALID_RESTART_POLICIES = (RESTART_MANUAL, RESTART_ON_CRASH, RESTART_OFF)


LOG_RING_LINES = 5000


@dataclass
class LogLine:
    t: float
    stream: str   # "stdout" or "stderr" or "system"
    text: str


class ChildProcess:
    """Single managed process with log capture + state + WS subscribers."""

    def __init__(self, spec: ProcessSpec,
                 on_state_change: Callable[["ChildProcess"], None] | None = None,
                 on_log_line: Callable[["ChildProcess", LogLine], None] | None = None):
        self.spec = spec
        self.state: str = STATE_STOPPED
        self.restart_policy: str = RESTART_MANUAL
        self.pid: int | None = None
        self.started_at: float | None = None
        self.exit_code: int | None = None
        self.exit_reason: str | None = None
        self._proc: subprocess.Popen | None = None
        self._logs: deque[LogLine] = deque(maxlen=LOG_RING_LINES)
        self._logs_lock = threading.Lock()
        self._readers: list[threading.Thread] = []
        self._waiter: threading.Thread | None = None
        self._on_state_change = on_state_change
        self._on_log_line = on_log_line
        self._attached = False     # True if we reconnected to a pre-existing PID
        self._lock = threading.Lock()

    # ---------- state ------------------------------------------------------

    def _set_state(self, new_state: str, reason: str | None = None) -> None:
        with self._lock:
            self.state = new_state
            if reason:
                self.exit_reason = reason
        if self._on_state_change is not None:
            try:
                self._on_state_change(self)
            except Exception:
                pass

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "name": self.spec.name,
                "label": self.spec.label,
                "state": self.state,
                "pid": self.pid,
                "started_at": self.started_at,
                "exit_code": self.exit_code,
                "exit_reason": self.exit_reason,
                "restart_policy": self.restart_policy,
                "attached": self._attached,
                "depends_on": list(self.spec.depends_on),
            }

    # ---------- logs -------------------------------------------------------

    def add_system_line(self, text: str) -> None:
        line = LogLine(t=time.time(), stream="system", text=text)
        with self._logs_lock:
            self._logs.append(line)
        if self._on_log_line is not None:
            try:
                self._on_log_line(self, line)
            except Exception:
                pass

    def logs_snapshot(self, limit: int | None = None) -> list[dict]:
        with self._logs_lock:
            items = list(self._logs)
        if limit is not None and len(items) > limit:
            items = items[-limit:]
        return [{"t": ln.t, "stream": ln.stream, "text": ln.text} for ln in items]

    def _reader(self, stream_name: str, fh) -> None:
        try:
            for raw in iter(fh.readline, ""):
                if not raw:
                    break
                text = raw.rstrip("\r\n")
                line = LogLine(t=time.time(), stream=stream_name, text=text)
                with self._logs_lock:
                    self._logs.append(line)
                if self._on_log_line is not None:
                    try:
                        self._on_log_line(self, line)
                    except Exception:
                        pass
        finally:
            try:
                fh.close()
            except Exception:
                pass

    # ---------- lifecycle --------------------------------------------------

    def start(self) -> tuple[bool, str]:
        with self._lock:
            if self.state in (STATE_STARTING, STATE_RUNNING, STATE_STOPPING):
                return False, f"already {self.state}"

        # Refresh the spec from the live runtime.json so a UI device toggle
        # (CPU/GPU) takes effect on next start. Falls back to current spec
        # if the runtime config can't be read.
        latest = default_specs().get(self.spec.name)
        if latest is not None:
            self.spec = latest

        # CREATE_NEW_PROCESS_GROUP on Windows so we can deliver
        # CTRL_BREAK_EVENT for graceful shutdown.
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        self._set_state(STATE_STARTING)
        self.exit_code = None
        self.exit_reason = None
        self._attached = False
        try:
            proc = subprocess.Popen(
                list(self.spec.args),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                bufsize=1,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creationflags,
            )
        except Exception as e:
            self.add_system_line(f"[supervisor] start failed: {e!r}")
            self._set_state(STATE_CRASHED, reason=f"start error: {e!r}")
            return False, str(e)

        self._proc = proc
        self.pid = proc.pid
        self.started_at = time.time()
        pidfiles.write(self.spec.name, proc.pid, list(self.spec.args))

        self._readers = [
            threading.Thread(target=self._reader, args=("stdout", proc.stdout),
                             daemon=True, name=f"reader-{self.spec.name}-out"),
            threading.Thread(target=self._reader, args=("stderr", proc.stderr),
                             daemon=True, name=f"reader-{self.spec.name}-err"),
        ]
        for t in self._readers:
            t.start()

        self._waiter = threading.Thread(target=self._wait_proc, daemon=True,
                                        name=f"waiter-{self.spec.name}")
        self._waiter.start()

        self._set_state(STATE_RUNNING)
        self.add_system_line(f"[supervisor] started pid={proc.pid}")
        return True, "started"

    def _wait_proc(self) -> None:
        assert self._proc is not None
        code = self._proc.wait()
        self.exit_code = code
        pidfiles.clear(self.spec.name)
        with self._lock:
            was_stopping = self.state == STATE_STOPPING
        if was_stopping:
            self._set_state(STATE_STOPPED, reason=f"exit {code}")
            self.add_system_line(f"[supervisor] stopped (exit {code})")
        else:
            # unexpected exit
            self._set_state(STATE_CRASHED, reason=f"unexpected exit {code}")
            self.add_system_line(f"[supervisor] crashed (exit {code})")
            if self.restart_policy == RESTART_ON_CRASH:
                self.add_system_line("[supervisor] auto-restart policy: on_crash; restarting")
                # small delay to avoid hot loop on fast-crash
                time.sleep(1.0)
                self.start()

    def stop(self, graceful_timeout: float = 5.0) -> tuple[bool, str]:
        """Graceful Ctrl+Break -> terminate -> kill escalation."""
        with self._lock:
            if self.state in (STATE_STOPPED, STATE_CRASHED):
                return True, f"already {self.state}"
            if self.state == STATE_STOPPING:
                return True, "already stopping"

        if self._attached:
            return self._stop_attached(graceful_timeout)

        proc = self._proc
        if proc is None or proc.poll() is not None:
            return True, "no process"

        self._set_state(STATE_STOPPING)
        # 1. Graceful: Ctrl+Break on Windows, SIGTERM elsewhere.
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGTERM)
        except Exception as e:
            self.add_system_line(f"[supervisor] graceful signal failed: {e!r}")

        # 2. Wait up to graceful_timeout
        deadline = time.monotonic() + graceful_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return True, "graceful"
            time.sleep(0.1)

        # 3. Hard terminate
        self.add_system_line("[supervisor] graceful shutdown timed out; terminating")
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=3.0)
            return True, "terminated"
        except Exception:
            pass

        # 4. Kill
        self.add_system_line("[supervisor] terminate timed out; killing")
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass
        return True, "killed"

    def _stop_attached(self, graceful_timeout: float) -> tuple[bool, str]:
        """Stop a process we attached to (no Popen handle).

        We can't deliver CTRL_BREAK_EVENT to a process we didn't create
        with CREATE_NEW_PROCESS_GROUP, so attached processes get sent
        SIGTERM (on Unix) or psutil's terminate() (TerminateProcess on
        Windows). Less graceful but better than orphaning.
        """
        if psutil is None or self.pid is None:
            return False, "no psutil"
        self._set_state(STATE_STOPPING)
        try:
            p = psutil.Process(self.pid)
        except psutil.NoSuchProcess:
            self._set_state(STATE_STOPPED, reason="not running")
            pidfiles.clear(self.spec.name)
            return True, "not running"
        try:
            p.terminate()
            p.wait(timeout=graceful_timeout)
            self._set_state(STATE_STOPPED, reason="terminated (attached)")
            pidfiles.clear(self.spec.name)
            return True, "terminated"
        except psutil.TimeoutExpired:
            try:
                p.kill()
            except Exception:
                pass
            self._set_state(STATE_STOPPED, reason="killed (attached)")
            pidfiles.clear(self.spec.name)
            return True, "killed"
        except Exception as e:
            self._set_state(STATE_CRASHED, reason=str(e))
            return False, str(e)

    def restart(self) -> tuple[bool, str]:
        ok, _ = self.stop()
        if not ok:
            return False, "stop failed"
        time.sleep(0.3)
        return self.start()

    # ---------- attach -----------------------------------------------------

    def try_attach(self) -> bool:
        """If a pid file exists and the process is still running, claim it."""
        rec = pidfiles.read(self.spec.name)
        if rec is None or not pidfiles.is_alive(rec):
            return False
        self.pid = rec.pid
        self.started_at = rec.started_at
        self._attached = True
        self._set_state(STATE_ATTACHED, reason="reattached to existing process")
        self.add_system_line(
            f"[supervisor] reattached to pid={rec.pid}; stdout/stderr not captured "
            "(re-stream only available after a fresh start)"
        )
        return True


# ---------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------

class Supervisor:
    """Top-level: holds the three ChildProcess instances + cross-process ops."""

    def __init__(self,
                 on_state_change: Callable[[ChildProcess], None] | None = None,
                 on_log_line: Callable[[ChildProcess, LogLine], None] | None = None):
        self._on_state_change = on_state_change
        self._on_log_line = on_log_line
        self.children: dict[str, ChildProcess] = {}
        for spec in default_specs().values():
            self.children[spec.name] = ChildProcess(
                spec,
                on_state_change=on_state_change,
                on_log_line=on_log_line,
            )

    def attach_existing(self) -> None:
        for c in self.children.values():
            c.try_attach()

    def get(self, name: str) -> ChildProcess | None:
        return self.children.get(name)

    def snapshot(self) -> list[dict]:
        # ordered: telemetry, training, inference (insertion order preserved
        # in py3.7+; we built it in the right order in default_specs).
        return [c.snapshot() for c in self.children.values()]

    def start_all(self) -> dict:
        results: dict[str, str] = {}
        # Telemetry first so the others have something to subscribe to.
        order = ["telemetry", "training", "inference"]
        for name in order:
            c = self.children.get(name)
            if c is None:
                continue
            _, msg = c.start()
            results[name] = msg
            # small stagger so the relay binds before subscribers connect
            time.sleep(0.4)
        return results

    def stop_all(self) -> dict:
        # Stop in reverse dependency order: inference + training first
        # (they're consumers), telemetry last.
        results: dict[str, str] = {}
        order = ["inference", "training", "telemetry"]
        for name in order:
            c = self.children.get(name)
            if c is None:
                continue
            _, msg = c.stop()
            results[name] = msg
        return results

    def emergency_stop_inference(self, keybind_release: Callable[[], None] | None = None) -> dict:
        """Kill inference NOW, and call the one-shot key-release as a backup."""
        c = self.children.get("inference")
        out: dict[str, str] = {}
        if c is not None:
            _, msg = c.stop(graceful_timeout=1.0)
            out["inference"] = msg
        if keybind_release is not None:
            try:
                keybind_release()
                out["keys"] = "released"
            except Exception as e:
                out["keys"] = f"release failed: {e!r}"
        return out
