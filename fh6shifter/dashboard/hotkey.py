"""Windows global hotkey for the dashboard's emergency stop.

Default: Ctrl+Shift+F12. Configurable via configs/runtime.json under
``dashboard.emergency_hotkey``. The string format is a "+"-separated list
of modifiers + one virtual-key name, e.g. ``ctrl+shift+f12``.

Implementation: a dedicated thread calls RegisterHotKey + runs a
PeekMessage loop. On WM_HOTKEY we invoke the supplied callback. The
thread terminates cleanly on stop().

Non-Windows platforms get a no-op stub so the dashboard still runs.
"""

from __future__ import annotations

import os
import threading
from typing import Callable


# Modifier flags from winuser.h
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001


_MOD_NAMES = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "alt": MOD_ALT,
    "win": MOD_WIN,
    "meta": MOD_WIN,
}


# Virtual-key codes for common keys. Keep this small; we only support the
# ones a user is plausibly going to bind here.
_VK = {
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
    "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
    "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
    "pause": 0x13, "scroll_lock": 0x91, "scroll": 0x91,
    "backslash": 0xDC, "\\": 0xDC,
    "space": 0x20, "esc": 0x1B, "escape": 0x1B,
    "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23,
    "page_up": 0x21, "page_down": 0x22,
}


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """Parse 'ctrl+shift+f12' into (mods, vk). Returns None on failure."""
    if not spec:
        return None
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        return None
    mods = 0
    vk: int | None = None
    for p in parts:
        if p in _MOD_NAMES:
            mods |= _MOD_NAMES[p]
        elif p in _VK:
            vk = _VK[p]
        elif len(p) == 1 and "a" <= p <= "z":
            vk = ord(p.upper())  # A=0x41 ... Z=0x5A
        elif len(p) == 1 and "0" <= p <= "9":
            vk = ord(p)  # 0x30..0x39
        else:
            return None
    if vk is None:
        return None
    return mods, vk


class HotkeyService:
    """Optional: registers one global hotkey, fires the callback on press."""

    def __init__(self, callback: Callable[[], None], spec: str = "ctrl+shift+f12"):
        self.callback = callback
        self.spec = spec
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._registered_id: int | None = None
        self._tid: int | None = None
        self.last_error: str | None = None

    def start(self) -> bool:
        if os.name != "nt":
            self.last_error = "non-Windows platform"
            return False
        parsed = parse_hotkey(self.spec)
        if parsed is None:
            self.last_error = f"invalid hotkey spec: {self.spec!r}"
            return False
        self._thread = threading.Thread(target=self._run, args=parsed,
                                         daemon=True, name="fh6-hotkey")
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        # PostThreadMessage WM_QUIT(0x0012) to wake GetMessage
        if os.name == "nt" and self._tid is not None:
            try:
                import ctypes
                user32 = ctypes.windll.user32
                user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)
            except Exception:
                pass

    def _run(self, mods: int, vk: int) -> None:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._tid = kernel32.GetCurrentThreadId()
        hotkey_id = 0xBEEF
        if not user32.RegisterHotKey(None, hotkey_id, mods | MOD_NOREPEAT, vk):
            err = ctypes.get_last_error()
            self.last_error = f"RegisterHotKey failed: code={err}"
            return
        self._registered_id = hotkey_id
        try:
            msg = wintypes.MSG()
            while not self._stop.is_set():
                # PeekMessage returns immediately; sleep briefly to avoid
                # busy loop. GetMessage with PostThreadMessage WM_QUIT is
                # equally fine -- we use PeekMessage so we can poll _stop.
                got = user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE)
                if got:
                    if msg.message == 0x0012:  # WM_QUIT
                        break
                    if msg.message == WM_HOTKEY and msg.wParam == hotkey_id:
                        try:
                            self.callback()
                        except Exception:
                            pass
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
                else:
                    self._stop.wait(0.05)
        finally:
            try:
                user32.UnregisterHotKey(None, hotkey_id)
            except Exception:
                pass
            self._registered_id = None
