"""FastAPI server for the dashboard.

Exposes:
  REST /api/...  for control + static data
  WebSocket /ws/logs/{name}  for stdout/stderr line stream
  WebSocket /ws/status        for live aggregated status

Static frontend served from fh6shifter/dashboard/web/.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import metrics
from .supervisor import (
    ChildProcess, LogLine, Supervisor,
    VALID_RESTART_POLICIES,
)
from ..status import (
    read_infer_status, read_train_status, read_telemetry_status,
)


WEB_DIR = Path(__file__).parent / "web"
CONFIG_FILES = {
    "runtime": Path("configs/runtime.json"),
    "keybinds": Path("configs/keybinds.json"),
    "cars": Path("configs/cars.json"),
}


# ---------------------------------------------------------------------------
# WebSocket fan-out
# ---------------------------------------------------------------------------

class _WSBroadcaster:
    """Holds a set of asyncio.Queue per subscriber for one channel.

    The supervisor's log/state callbacks run in worker threads, so we use
    thread-safe put_nowait on the queues (asyncio.Queue is thread-safe for
    put_nowait when called via loop.call_soon_threadsafe).
    """

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self._lock = threading.Lock()
        self._subscribers: list[asyncio.Queue[dict]] = []

    def add(self) -> asyncio.Queue[dict]:
        q: asyncio.Queue[dict] = asyncio.Queue(maxsize=512)
        with self._lock:
            self._subscribers.append(q)
        return q

    def remove(self, q: asyncio.Queue[dict]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, msg: dict) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                # Hop into the loop thread.
                self._loop.call_soon_threadsafe(_safe_put_nowait, q, msg)
            except RuntimeError:
                # loop closed
                pass


def _safe_put_nowait(q: asyncio.Queue[dict], msg: dict) -> None:
    try:
        q.put_nowait(msg)
    except asyncio.QueueFull:
        # Drop oldest, then push new.
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            return
        try:
            q.put_nowait(msg)
        except asyncio.QueueFull:
            return


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(title="FH6 Shifter Dashboard")

    # Lazy attributes set in startup; the loop and broadcasters need to be
    # bound to the event loop running the server.
    state: dict[str, Any] = {}

    @app.on_event("startup")
    async def _on_startup() -> None:
        loop = asyncio.get_running_loop()
        state["loop"] = loop
        # one broadcaster per process for logs, one global for status
        log_broadcasters: dict[str, _WSBroadcaster] = {
            "telemetry": _WSBroadcaster(loop),
            "training": _WSBroadcaster(loop),
            "inference": _WSBroadcaster(loop),
        }
        state_broadcaster = _WSBroadcaster(loop)
        state["log_broadcasters"] = log_broadcasters
        state["state_broadcaster"] = state_broadcaster

        def on_log(child: ChildProcess, line: LogLine) -> None:
            bc = log_broadcasters.get(child.spec.name)
            if bc is None:
                return
            bc.publish({"t": line.t, "stream": line.stream, "text": line.text})

        def on_state(child: ChildProcess) -> None:
            state_broadcaster.publish({"kind": "process", "snapshot": child.snapshot()})

        supervisor = Supervisor(on_state_change=on_state, on_log_line=on_log)
        supervisor.attach_existing()
        state["supervisor"] = supervisor
        # Expose on app.state for the __main__ shutdown prompt.
        app.state.supervisor = supervisor

        # Background status pusher: every 250ms, gather snapshots and push
        # to all /ws/status subscribers.
        async def _status_pusher() -> None:
            while True:
                try:
                    payload = _build_status_payload(supervisor)
                    state_broadcaster.publish({"kind": "status", "snapshot": payload})
                except Exception:
                    pass
                await asyncio.sleep(0.25)
        state["status_task"] = asyncio.create_task(_status_pusher())

    @app.on_event("shutdown")
    async def _on_shutdown() -> None:
        task = state.get("status_task")
        if task is not None:
            task.cancel()

    # --- helpers -----------------------------------------------------------

    def sup() -> Supervisor:
        s = state.get("supervisor")
        if s is None:
            raise HTTPException(status_code=503, detail="supervisor not ready")
        return s

    # --- REST: processes ---------------------------------------------------

    @app.get("/api/processes")
    def list_processes() -> list[dict]:
        return sup().snapshot()

    @app.post("/api/processes/{name}/start")
    def start_process(name: str) -> dict:
        c = sup().get(name)
        if c is None:
            raise HTTPException(404, "unknown process")
        ok, msg = c.start()
        return {"ok": ok, "message": msg, "snapshot": c.snapshot()}

    @app.post("/api/processes/{name}/stop")
    def stop_process(name: str) -> dict:
        c = sup().get(name)
        if c is None:
            raise HTTPException(404, "unknown process")
        ok, msg = c.stop()
        return {"ok": ok, "message": msg, "snapshot": c.snapshot()}

    @app.post("/api/processes/{name}/restart")
    def restart_process(name: str) -> dict:
        c = sup().get(name)
        if c is None:
            raise HTTPException(404, "unknown process")
        ok, msg = c.restart()
        return {"ok": ok, "message": msg, "snapshot": c.snapshot()}

    @app.post("/api/processes/{name}/restart_policy")
    def set_restart_policy(name: str, body: dict) -> dict:
        c = sup().get(name)
        if c is None:
            raise HTTPException(404, "unknown process")
        policy = body.get("policy")
        if policy not in VALID_RESTART_POLICIES:
            raise HTTPException(400, f"invalid policy; valid: {VALID_RESTART_POLICIES}")
        c.restart_policy = policy
        return {"ok": True, "snapshot": c.snapshot()}

    @app.post("/api/processes/start_all")
    def start_all() -> dict:
        return {"results": sup().start_all()}

    @app.post("/api/processes/stop_all")
    def stop_all() -> dict:
        return {"results": sup().stop_all()}

    @app.post("/api/emergency_stop")
    def emergency_stop() -> dict:
        # Disengage RL driving so a future inference restart doesn't
        # immediately re-press keys. Safe no-op when RL isn't running.
        try:
            mode_path = Path("data/rl_mode.json")
            mode_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(mode_path,
                                {"mode": "proposing", "set_at": time.time(),
                                 "reason": "emergency_stop"})
        except Exception:
            pass
        return {"results": sup().emergency_stop_inference(
            keybind_release=_release_keys_from_config,
        )}

    @app.get("/api/processes/{name}/logs")
    def get_logs(name: str, limit: int = 500) -> list[dict]:
        c = sup().get(name)
        if c is None:
            raise HTTPException(404, "unknown process")
        return c.logs_snapshot(limit=limit)

    # --- REST: status ------------------------------------------------------

    @app.get("/api/status")
    def get_status() -> dict:
        return _build_status_payload(sup())

    # --- REST: config ------------------------------------------------------

    @app.get("/api/config/{name}")
    def get_config(name: str) -> dict:
        if name not in CONFIG_FILES:
            raise HTTPException(404, "unknown config")
        p = CONFIG_FILES[name]
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            raise HTTPException(500, f"parse error: {e!r}")

    @app.put("/api/config/{name}")
    def put_config(name: str, body: dict) -> dict:
        if name not in CONFIG_FILES:
            raise HTTPException(404, "unknown config")
        p = CONFIG_FILES[name]
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        try:
            tmp.write_text(json.dumps(body, indent=2), encoding="utf-8")
            import os
            os.replace(tmp, p)
        except Exception as e:
            raise HTTPException(500, f"write error: {e!r}")
        return {"ok": True}

    # --- REST: data panels -------------------------------------------------

    @app.get("/api/metrics/training")
    def get_training_metrics(limit: int = 500) -> list[dict]:
        return metrics.recent_training_metrics(limit=limit)

    @app.get("/api/metrics/decisions")
    def get_decisions(limit: int = 200) -> list[dict]:
        return metrics.recent_decisions(limit=limit)

    @app.get("/api/metrics/rl")
    def get_rl_metrics(limit: int = 200) -> dict:
        """Reward decomposition + recent events for the RL section."""
        return metrics.rl_reward_decomposition_summary(limit=limit)

    @app.get("/api/metrics/rl_steps")
    def get_rl_steps(limit: int = 500) -> list[dict]:
        """Loss / Q / TD-error series; one entry per training step."""
        return metrics.recent_rl_steps(limit=limit)

    @app.get("/api/metrics/rl_reward_trend")
    def get_rl_reward_trend(window: int = 200, smooth: int = 20) -> dict:
        """Reward time series + rolling mean for the dashboard chart."""
        return metrics.rl_reward_trend(window=window, smooth=smooth)

    @app.get("/api/metrics/rl_loss_trend")
    def get_rl_loss_trend(limit: int = 500) -> dict:
        """TD / BC-KL / EWC loss components, per training step."""
        return metrics.rl_loss_trend(limit=limit)

    @app.get("/api/metrics/rl_per_car")
    def get_rl_per_car(window: int = 500) -> list[dict]:
        """Per-car reward aggregates from the last `window` admitted events."""
        return metrics.rl_per_car_summary(window=window)

    @app.get("/api/rl/disagreement")
    def get_rl_disagreement(limit: int = 50) -> list[dict]:
        """Decisions where the model proposed differently than what fired."""
        return metrics.rl_disagreement_recent(limit=limit)

    @app.get("/api/rl/mode")
    def get_rl_mode() -> dict:
        """Current rl_mode persisted to disk + default from runtime.json."""
        runtime_path = CONFIG_FILES["runtime"]
        default = "proposing"
        try:
            rt = json.loads(runtime_path.read_text(encoding="utf-8"))
            default = str(rt.get("rl", {}).get(
                "default_mode_after_observe", "proposing"))
        except Exception:
            pass
        mode_path = Path("data/rl_mode.json")
        cur = default
        set_at = None
        if mode_path.exists():
            try:
                d = json.loads(mode_path.read_text(encoding="utf-8"))
                cur = str(d.get("mode", default))
                set_at = d.get("set_at")
            except Exception:
                pass
        return {"mode": cur, "default": default, "set_at": set_at}

    @app.post("/api/rl/mode")
    def set_rl_mode(body: dict) -> dict:
        """Set the live rl_mode. Body: {"mode": "observing|proposing|driving"}.

        Inference reads this file at its status cadence (~200ms latency).
        """
        m = str(body.get("mode", "")).lower()
        if m not in ("observing", "proposing", "driving"):
            raise HTTPException(400, "mode must be observing|proposing|driving")
        path = Path("data/rl_mode.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(path, {"mode": m, "set_at": time.time()})
        return {"ok": True, "mode": m}

    @app.post("/api/rl/engage")
    def rl_engage() -> dict:
        return set_rl_mode({"mode": "driving"})

    @app.post("/api/rl/disengage")
    def rl_disengage() -> dict:
        return set_rl_mode({"mode": "proposing"})

    @app.post("/api/calibrate/rev_limit")
    def calibrate_rev_limit(body: dict | None = None) -> dict:
        """Run the free-rev calibration ritual: clutch + accel pinned for
        `duration_s` seconds. Engine pulls to the ECU limiter; telemetry
        observes the clamped RPM and per_car_state.update_tick sets
        rev_limit_verified=True for the current car.

        The user should be in a safe position (stationary or on a
        straight) before clicking. Inference's keyboard busy-guard will
        prevent shift sequences during the calibration.

        Body: {"duration_s": float, default 3.0}
        """
        duration = 3.0
        if isinstance(body, dict):
            try:
                duration = float(body.get("duration_s", 3.0))
            except (TypeError, ValueError):
                duration = 3.0
        duration = max(1.0, min(duration, 8.0))
        try:
            from ..keyboard import VirtualKeyboard
            vk = VirtualKeyboard.from_config("configs/keybinds.json")
            try:
                vk.calibrate_rev_limit(duration_s=duration)
            finally:
                vk.close()
        except Exception as e:
            raise HTTPException(500, f"calibration failed: {e!r}")
        # Read back the resulting verified state so the UI can confirm.
        from ..per_car_state import PerCarStateStore
        store = PerCarStateStore()
        store.load()
        records = store.snapshot()
        verified = [{"car_ordinal": o, "rev_limit_rpm": r.observed_rev_limit_rpm}
                    for o, r in records.items() if r.rev_limit_verified]
        return {"ok": True, "duration_s": duration, "verified": verified}

    @app.get("/api/rl/status")
    def get_rl_status() -> dict:
        """Single endpoint for the frontend: combines rl.enabled (from
        runtime.json), live rl_mode (from data/rl_mode.json), and the
        default-mode-after-observe."""
        runtime_path = CONFIG_FILES["runtime"]
        enabled = False
        default_mode = "proposing"
        try:
            rt = json.loads(runtime_path.read_text(encoding="utf-8"))
            rl_section = rt.get("rl") or {}
            enabled = bool(rl_section.get("enabled", False))
            default_mode = str(rl_section.get(
                "default_mode_after_observe", "proposing"))
        except Exception:
            pass
        mode_path = Path("data/rl_mode.json")
        cur_mode = default_mode
        set_at = None
        reason = None
        if mode_path.exists():
            try:
                d = json.loads(mode_path.read_text(encoding="utf-8"))
                cur_mode = str(d.get("mode", default_mode))
                set_at = d.get("set_at")
                reason = d.get("reason")
            except Exception:
                pass
        return {
            "enabled": enabled, "mode": cur_mode,
            "default_mode": default_mode, "set_at": set_at, "reason": reason,
        }

    @app.post("/api/rl/enabled")
    def set_rl_enabled(body: dict) -> dict:
        """Flip runtime.json's rl.enabled and optionally bounce training.

        Body: {"enabled": bool, "restart_training": bool=true}

        When restart_training is true, the training process is restarted
        so the new flag actually takes effect (training reads runtime.json
        at startup only). The supervisor restart is best-effort: if the
        training process isn't running, we just write the config.
        """
        if not isinstance(body, dict) or "enabled" not in body:
            raise HTTPException(400, "body must be {\"enabled\": bool}")
        new_enabled = bool(body["enabled"])
        restart = bool(body.get("restart_training", True))
        runtime_path = CONFIG_FILES["runtime"]
        try:
            rt = json.loads(runtime_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise HTTPException(500, f"runtime.json parse error: {e!r}")
        rt.setdefault("rl", {})
        rt["rl"]["enabled"] = new_enabled
        _atomic_write_json(runtime_path, rt)
        restarted = False
        if restart:
            try:
                c = sup().get("training")
                if c is not None:
                    c.restart()
                    restarted = True
            except Exception:
                pass
        return {"ok": True, "enabled": new_enabled, "restarted_training": restarted}

    @app.get("/api/cars")
    def get_cars() -> list[dict]:
        return metrics.cars_summary()

    @app.get("/api/cars/{ordinal}/torque_curve")
    def get_torque_curve(ordinal: int) -> dict:
        return metrics.torque_curve_for(ordinal)

    @app.get("/api/per_car_state")
    def get_per_car_state() -> dict:
        """Raw per-car state file contents. Useful for debugging."""
        p = Path("data/per_car_state.json")
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    @app.post("/api/cars/{ordinal}/promote_auto")
    def promote_auto_gear(ordinal: int) -> dict:
        """Write the current auto_gear_count into cars.json as an override.

        Idempotent: if no auto value exists yet, returns ok=False.
        """
        from ..per_car_state import PerCarStateStore
        rec = PerCarStateStore().get(ordinal)
        if rec is None or rec.auto_gear_count <= 0:
            raise HTTPException(409, "no auto_gear_count yet for this car")
        cars_path = CONFIG_FILES["cars"]
        try:
            raw = json.loads(cars_path.read_text(encoding="utf-8")) if cars_path.exists() else {}
        except Exception as e:
            raise HTTPException(500, f"cars.json parse error: {e!r}")
        key = str(ordinal)
        entry = raw.get(key) or {}
        entry["gear_count"] = int(rec.auto_gear_count)
        raw[key] = entry
        _atomic_write_json(cars_path, raw)
        return {"ok": True, "car_ordinal": ordinal, "gear_count": entry["gear_count"]}

    @app.post("/api/cars/{ordinal}/clear_override")
    def clear_override(ordinal: int) -> dict:
        """Drop the gear_count override from cars.json so auto-detection
        takes over for this car. Removes the whole entry if no other
        fields remain.
        """
        cars_path = CONFIG_FILES["cars"]
        if not cars_path.exists():
            return {"ok": True, "noop": True}
        try:
            raw = json.loads(cars_path.read_text(encoding="utf-8"))
        except Exception as e:
            raise HTTPException(500, f"cars.json parse error: {e!r}")
        key = str(ordinal)
        if key not in raw:
            return {"ok": True, "noop": True}
        entry = raw[key]
        entry.pop("gear_count", None)
        # If only the auto-managed gear_count was here, drop the whole entry.
        if not any(k for k in entry if not k.startswith("_")):
            raw.pop(key)
        else:
            raw[key] = entry
        _atomic_write_json(cars_path, raw)
        return {"ok": True, "car_ordinal": ordinal}

    @app.get("/api/checkpoint")
    def get_checkpoint() -> dict:
        return metrics.checkpoint_info()

    @app.get("/api/checkpoint/embeddings")
    def get_embeddings() -> dict:
        return metrics.film_deltas_and_neighbors()

    @app.get("/api/alpha_curve")
    def get_alpha_curve() -> dict:
        st = read_train_status() or {}
        cur = int(st.get("total_user_shifts", 0))
        return metrics.alpha_decay_curve(cur)

    @app.get("/api/model_vs_heuristic")
    def get_model_vs_heuristic() -> dict:
        return metrics.model_vs_heuristic_upshift_rpms()  # heuristic == the v7-style sane-driving prior

    # --- WebSockets --------------------------------------------------------

    @app.websocket("/ws/logs/{name}")
    async def ws_logs(ws: WebSocket, name: str) -> None:
        await ws.accept()
        c = sup().get(name)
        if c is None:
            await ws.send_json({"error": "unknown process"})
            await ws.close()
            return
        broadcasters = state["log_broadcasters"]
        bc = broadcasters[name]
        # Backfill last 200 lines.
        for line in c.logs_snapshot(limit=200):
            try:
                await ws.send_json(line)
            except Exception:
                return
        q = bc.add()
        try:
            while True:
                msg = await q.get()
                await ws.send_json(msg)
        except WebSocketDisconnect:
            return
        finally:
            bc.remove(q)

    @app.websocket("/ws/status")
    async def ws_status(ws: WebSocket) -> None:
        await ws.accept()
        bc: _WSBroadcaster = state["state_broadcaster"]
        # Push current snapshot immediately so the UI doesn't wait 250 ms.
        try:
            await ws.send_json({
                "kind": "status",
                "snapshot": _build_status_payload(sup()),
            })
        except Exception:
            return
        q = bc.add()
        try:
            while True:
                msg = await q.get()
                await ws.send_json(msg)
        except WebSocketDisconnect:
            return
        finally:
            bc.remove(q)

    # --- Static frontend ---------------------------------------------------
    #
    # Localhost-only dashboard: caching the static bundle silently hides
    # frontend updates from users until they hard-reload (Ctrl+Shift+R).
    # We just opt out of caching entirely -- the bundle is ~100KB total and
    # the round-trip on loopback is single-digit ms.

    _no_cache = {"Cache-Control": "no-store, must-revalidate"}

    if WEB_DIR.exists() and (WEB_DIR / "index.html").exists():
        static_dir = (WEB_DIR / "static") if (WEB_DIR / "static").exists() else WEB_DIR
        app.mount("/static", _NoCacheStatic(directory=str(static_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(WEB_DIR / "index.html"), headers=_no_cache)
    else:
        @app.get("/")
        def index_fallback() -> JSONResponse:
            return JSONResponse(
                {"error": "frontend not built",
                 "expected": str(WEB_DIR / "index.html")},
                status_code=404,
            )

    return app


class _NoCacheStatic(StaticFiles):
    """StaticFiles that disables HTTP caching. Localhost-only -- the cost
    is negligible and the upside is that pushing a JS/CSS change is
    immediately visible on the next page load without needing the user
    to hard-refresh.
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    import os
    os.replace(tmp, path)


def _build_status_payload(supervisor: Supervisor) -> dict:
    return {
        "t": time.time(),
        "processes": supervisor.snapshot(),
        "telemetry": read_telemetry_status(),
        "infer": read_infer_status(),
        "train": read_train_status(),
    }


def _release_keys_from_config() -> None:
    """One-shot key-release using the *live* configured scancodes.

    Per user instruction: rebind-safe. We re-read keybinds.json each call
    so a rebound key doesn't leave the wrong key held.
    """
    try:
        cfg = json.loads(Path("configs/keybinds.json").read_text(encoding="utf-8"))
    except Exception:
        return
    scancodes: list[int] = []
    for entry in ("upshift", "downshift", "clutch"):
        v = cfg.get(entry, {}).get("scancode")
        if isinstance(v, str):
            scancodes.append(int(v, 16) if v.lower().startswith("0x") else int(v))
        elif isinstance(v, int):
            scancodes.append(v)
    if not scancodes:
        return
    # Import lazily so a Linux dev environment doesn't fail on ctypes/user32.
    try:
        from ..keyboard import VirtualKeyboard
        VirtualKeyboard.release_scancodes(scancodes)
    except Exception:
        pass
