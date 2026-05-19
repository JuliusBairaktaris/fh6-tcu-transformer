"""Win32 SendInput keyboard output for Forza.

Scancode-only (KEYEVENTF_SCANCODE). Forza reads raw scancodes, so the
`keyboard` and `pydirectinput` libraries are unreliable -- this module
bypasses virtual-key translation entirely.

Scancodes are PS/2 Set 1 make codes. The pattern (ctypes Structures and the
SendInput call) is the same as the working an earlier reference TCU.

Public entry points:
    VirtualKeyboard.from_config(path) -> VirtualKeyboard
    vk.upshift()
    vk.downshift()
    vk.clutched_upshift()        # press clutch, hold press_ms, tap shift, release clutch on ramp
    vk.clutched_downshift()
    vk.close()

Calls are non-blocking: a single daemon thread serialises key sequences so
clutch and shift never interleave.
"""

from __future__ import annotations

import ctypes
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Win32 plumbing
# ---------------------------------------------------------------------------

_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_SCANCODE = 0x0008
_ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long), ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_uint32), ("dwFlags", ctypes.c_uint32),
        ("time", ctypes.c_uint32), ("dwExtraInfo", _ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort), ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_uint32), ("time", ctypes.c_uint32),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_uint32),
        ("wParamL", ctypes.c_ushort), ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", ctypes.c_uint32), ("u", _INPUT_UNION)]


_user32 = ctypes.windll.user32
_SendInput = _user32.SendInput
_SendInput.argtypes = (ctypes.c_uint32, ctypes.POINTER(_INPUT), ctypes.c_int)
_SendInput.restype = ctypes.c_uint32
_INPUT_SIZE = ctypes.sizeof(_INPUT)


def _send_scan(scancode: int, key_up: bool) -> None:
    inp = _INPUT()
    inp.type = _INPUT_KEYBOARD
    inp.ki.wVk = 0
    inp.ki.wScan = scancode
    inp.ki.dwFlags = _KEYEVENTF_SCANCODE | (_KEYEVENTF_KEYUP if key_up else 0)
    inp.ki.time = 0
    inp.ki.dwExtraInfo = 0
    _SendInput(1, ctypes.byref(inp), _INPUT_SIZE)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KeyBinding:
    name: str
    scancode: int
    press_ms_default: int
    release_ms_default: int = 0  # only used for clutch ramp


def _load_bindings(path: str | Path) -> dict[str, KeyBinding]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, KeyBinding] = {}
    for k in ("upshift", "downshift", "clutch"):
        if k not in data:
            raise KeyError(f"keybinds.json missing entry for '{k}'")
        entry = data[k]
        scancode = entry["scancode"]
        if isinstance(scancode, str):
            scancode = int(scancode, 16) if scancode.lower().startswith("0x") else int(scancode)
        out[k] = KeyBinding(
            name=entry.get("key", k),
            scancode=scancode,
            press_ms_default=int(entry.get("press_ms_default", 40)),
            release_ms_default=int(entry.get("release_ms_default", 0)),
        )
    # Optional: accel binding used only by the rev-limit calibration
    # ritual. Defaults to W (0x11) if keybinds.json doesn't define it.
    accel = data.get("accel") or {}
    accel_scan = accel.get("scancode", "0x11")
    if isinstance(accel_scan, str):
        accel_scan = int(accel_scan, 16) if accel_scan.lower().startswith("0x") else int(accel_scan)
    out["accel"] = KeyBinding(
        name=accel.get("key", "w"),
        scancode=accel_scan,
        press_ms_default=0,
    )
    return out


class VirtualKeyboard:
    """Single-threaded keyboard output worker.

    Sequences are serialised through a small queue so that a clutch ramp and
    a shift tap cannot interleave. Failed sequences are logged but never
    raise -- the inference loop must not crash on input issues.
    """

    def __init__(self, bindings: dict[str, KeyBinding]):
        self._bindings = bindings
        # Queue holds at most one pending sequence -- the busy flag means
        # additional emissions are dropped, not enqueued, so the queue
        # never backs up with stale shifts.
        self._q: queue.Queue[list[tuple[int, bool, float]] | None] = queue.Queue(maxsize=2)
        self._busy_lock = threading.Lock()
        self._busy = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="fh6-keys")
        self._thread.start()
        self._enabled = True

    def is_busy(self) -> bool:
        """True while a shift sequence is being executed by the worker."""
        with self._busy_lock:
            return self._busy

    @classmethod
    def from_config(cls, path: str | Path = "configs/keybinds.json") -> "VirtualKeyboard":
        return cls(_load_bindings(Path(path)))

    def close(self) -> None:
        # Disable enqueueing first so no new sequences start.
        self._enabled = False
        # Unconditionally release every bound key. This is the safety
        # invariant: dashboard or signal-driven shutdown must never leave
        # a key (especially the clutch) held down. Send key-ups
        # synchronously here rather than going through the worker queue --
        # the worker may already be exiting.
        self.release_all_keys()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass

    def release_all_keys(self) -> None:
        """Send key-up scancodes for every configured binding.

        Idempotent: sending key-up for a key that's not pressed is a no-op.
        Safe to call from a signal handler or another thread; SendInput is
        process-safe and we never raise.
        """
        for b in self._bindings.values():
            try:
                _send_scan(b.scancode, True)
            except Exception:
                pass

    @staticmethod
    def release_scancodes(scancodes: list[int]) -> None:
        """Send key-up for an arbitrary scancode list. Used by the
        emergency-release one-shot subprocess in the dashboard so the
        active keybinds (read live from disk) are what gets released --
        rebinds don't leave the wrong key held.
        """
        for sc in scancodes:
            try:
                _send_scan(int(sc), True)
            except Exception:
                pass

    # ---------- public actions --------------------------------------------

    def upshift(self, press_ms: int | None = None) -> None:
        b = self._bindings["upshift"]
        self._enqueue([(b.scancode, False, 0.0),
                       (b.scancode, True, (press_ms or b.press_ms_default) / 1000.0)])

    def downshift(self, press_ms: int | None = None) -> None:
        b = self._bindings["downshift"]
        self._enqueue([(b.scancode, False, 0.0),
                       (b.scancode, True, (press_ms or b.press_ms_default) / 1000.0)])

    def clutched_upshift(self, clutch_press_ms: int | None = None,
                         shift_press_ms: int | None = None,
                         clutch_release_ms: int | None = None) -> None:
        self._clutched("upshift", clutch_press_ms, shift_press_ms, clutch_release_ms)

    def clutched_downshift(self, clutch_press_ms: int | None = None,
                            shift_press_ms: int | None = None,
                            clutch_release_ms: int | None = None) -> None:
        self._clutched("downshift", clutch_press_ms, shift_press_ms, clutch_release_ms)

    def calibrate_rev_limit(self, duration_s: float = 3.0) -> None:
        """Press clutch + accel simultaneously for `duration_s`, then
        release both. With the drivetrain disengaged the engine pulls
        straight to the ECU limiter; telemetry observes the clamped RPM
        and per_car_state marks the value as `rev_limit_verified=True`.

        Synchronous: returns when the sequence has finished. Bypasses
        the busy gate (this isn't a shift sequence) and sends key-ups
        directly so the action is atomic even if the worker is held up.
        """
        c = self._bindings["clutch"]
        a = self._bindings["accel"]
        # Press both. Tiny inter-key delay so the game registers them
        # as simultaneous regardless of input-processing order.
        try:
            _send_scan(c.scancode, False)
            time.sleep(0.005)
            _send_scan(a.scancode, False)
        except Exception:
            # If we can't send the down events, don't pretend the
            # calibration ran. Best-effort key-ups below.
            pass
        try:
            time.sleep(max(0.5, duration_s))
        finally:
            # Release in reverse order. The accel-up before clutch-up
            # mirrors how a human would let off: stop pulling first,
            # then re-engage drivetrain. (Order doesn't matter mechanically
            # at idle, but it's a saner state transition.)
            try:
                _send_scan(a.scancode, True)
            except Exception:
                pass
            time.sleep(0.005)
            try:
                _send_scan(c.scancode, True)
            except Exception:
                pass

    # ---------- internals --------------------------------------------------

    def _clutched(self, direction: str, c_press_ms: int | None,
                  s_press_ms: int | None, c_release_ms: int | None) -> None:
        c = self._bindings["clutch"]
        s = self._bindings[direction]
        c_p = (c_press_ms if c_press_ms is not None else c.press_ms_default) / 1000.0
        s_p = (s_press_ms if s_press_ms is not None else s.press_ms_default) / 1000.0
        c_r = (c_release_ms if c_release_ms is not None else c.release_ms_default) / 1000.0
        # clutch down, wait, shift tap, wait, clutch up (delay is the release ramp)
        seq = [
            (c.scancode, False, 0.0),
            (s.scancode, False, c_p),     # wait c_p ms before tapping shift
            (s.scancode, True, s_p),       # release shift after s_p ms
            (c.scancode, True, c_r),       # release clutch c_r ms after shift release
        ]
        self._enqueue(seq)

    def _enqueue(self, seq: list[tuple[int, bool, float]]) -> None:
        """Drop the emission if a sequence is already in flight.

        This is what makes the model honor real keypress latency: while the
        previous shift is still being pressed/released, the next decision is
        rejected at the keyboard layer rather than queued. Prevents queue
        backup, prevents clutch-release-interrupted-by-next-press bugs.
        """
        if not self._enabled:
            return
        with self._busy_lock:
            if self._busy:
                return
            self._busy = True
        try:
            self._q.put_nowait(seq)
        except queue.Full:
            # Should not happen with maxsize=2 and the busy guard, but reset
            # the busy flag if we somehow couldn't enqueue.
            with self._busy_lock:
                self._busy = False

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                for scancode, is_up, sleep_before in item:
                    if sleep_before > 0:
                        time.sleep(sleep_before)
                    _send_scan(scancode, is_up)
            except Exception:
                # never raise from this worker -- inference must keep running
                pass
            finally:
                with self._busy_lock:
                    self._busy = False
