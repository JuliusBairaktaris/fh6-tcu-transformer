"""Dashboard entrypoint.

Usage::

    python -m fh6shifter.dashboard

Starts FastAPI on the configured host:port, opens the user's default
browser, registers the global emergency-stop hotkey, and runs until
Ctrl+C. On shutdown, prompts whether to stop all child processes (leaving
them running by default is safer -- you can re-attach later).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from .server import _release_keys_from_config, create_app
from .hotkey import HotkeyService


def _load_dashboard_cfg() -> dict:
    try:
        d = json.loads(Path("configs/runtime.json").read_text(encoding="utf-8"))
        return d.get("dashboard") or {}
    except Exception:
        return {}


def _pick_free_port(host: str, preferred: int) -> int:
    """Try the preferred port; if busy, pick an ephemeral free one."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, preferred))
        return preferred
    except OSError:
        pass
    finally:
        try:
            s.close()
        except OSError:
            pass
    s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s2.bind((host, 0))
    port = s2.getsockname()[1]
    s2.close()
    return port


def _open_browser_when_ready(host: str, port: int) -> None:
    """Wait until uvicorn is accepting connections, then open the browser."""
    deadline = time.monotonic() + 10.0
    url = f"http://{host}:{port}/"
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.3):
                break
        except OSError:
            time.sleep(0.15)
    else:
        print(f"[dashboard] server didn't open {host}:{port} in time; visit {url}")
        return
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default=None, help="override dashboard.host from config")
    p.add_argument("--port", type=int, default=None, help="override dashboard.port from config")
    p.add_argument("--no-browser", action="store_true",
                   help="don't auto-open the browser")
    args = p.parse_args(argv)

    dash = _load_dashboard_cfg()
    host = args.host or str(dash.get("host", "127.0.0.1"))
    desired_port = args.port if args.port else int(dash.get("port", 8765))
    port = _pick_free_port(host, desired_port)
    if port != desired_port:
        print(f"[dashboard] port {desired_port} busy; using {port}")
    open_browser = (not args.no_browser) and bool(dash.get("open_browser", True))

    app = create_app()

    # Hotkey: triggers a thread-safe call into the supervisor's emergency
    # stop. The supervisor lives on app.state once startup runs, so we
    # poll for it briefly before arming.
    hotkey_spec = str(dash.get("emergency_hotkey", "ctrl+shift+f12"))
    hotkey_service: HotkeyService | None = None

    def _hotkey_callback() -> None:
        # Use HTTP self-call so we go through the same code path as the
        # UI button: supervisor.emergency_stop_inference + key release.
        # An in-process import is fine but the app's state dict isn't
        # accessible until startup completes; in practice the callback
        # only fires after the dashboard is up.
        try:
            import urllib.request
            req = urllib.request.Request(
                f"http://{host}:{port}/api/emergency_stop", method="POST")
            urllib.request.urlopen(req, timeout=2.0)
        except Exception:
            # Direct fallback: at least drop the keys.
            _release_keys_from_config()

    if os.name == "nt":
        hotkey_service = HotkeyService(_hotkey_callback, spec=hotkey_spec)
        if hotkey_service.start():
            print(f"[dashboard] emergency hotkey registered: {hotkey_spec}")
        else:
            print(f"[dashboard] hotkey not registered: {hotkey_service.last_error}")
            hotkey_service = None
    else:
        print("[dashboard] hotkey support is Windows-only; skipping")

    if open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(host, port),
            daemon=True,
            name="dashboard-browser",
        ).start()

    print(f"[dashboard] http://{host}:{port}/  (Ctrl+C to stop)")

    server_config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(server_config)
    try:
        server.run()
    finally:
        if hotkey_service is not None:
            hotkey_service.stop()
        # Prompt: stop children or leave running? Best-effort -- on a
        # double-Ctrl+C this won't get a chance to ask.
        try:
            sup = getattr(app.state, "supervisor", None)
            if sup is not None and any(c.state in ("running", "starting", "attached")
                                       for c in sup.children.values()):
                ans = input("\n[dashboard] child processes still running. Stop them? [y/N] ")
                if ans.strip().lower().startswith("y"):
                    sup.stop_all()
                    print("[dashboard] children stopped.")
                else:
                    print("[dashboard] leaving children running. Re-launch the dashboard to re-attach.")
        except (EOFError, KeyboardInterrupt):
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
