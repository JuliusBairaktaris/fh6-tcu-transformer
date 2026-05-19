"""Standalone telemetry process.

Run as:
    python -m fh6shifter.telemetry_proc

Responsibilities:
  * Bind UDP 127.0.0.1:5555 and parse FH6 packets.
  * De-dup at the sim-tick rate (same key as fh6shifter.telemetry).
  * Append every unique tick to data/log/*.parquet via ParquetAppender,
    with placeholder action=-1 / mode=0 / confidence=NaN. The inference
    process records its own decisions to data/metrics/decisions.jsonl,
    keeping this process pure-capture so it can run without inference.
  * Relay parsed ticks over a localhost TCP socket (default 127.0.0.1:5556)
    to subscribers (the inference process and, indirectly, the dashboard).
    Frames are 4-byte big-endian length prefix + msgpack body.

The split lets either training-only or capture-only sessions run without
inference (no key emission), and lets the dashboard kill inference while
telemetry capture continues.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import msgpack

from .log import LogRow, ParquetAppender
from .per_car_state import PerCarStateStore
from .status import write_telemetry_status
from .telemetry import GEAR_SHIFTING_TRANSIENT, TelemetryListener, TickRecord


FRAME_HEADER = struct.Struct(">I")  # uint32 length prefix


def _pack_frame(tick: TickRecord) -> bytes:
    body = msgpack.packb({"recv_ns": int(tick.recv_ns), "fields": tick.fields},
                         use_bin_type=True)
    return FRAME_HEADER.pack(len(body)) + body


class RelayServer:
    """TCP fan-out: parsed ticks go to every connected client.

    A slow or dead client gets dropped silently rather than blocking the
    UDP pipeline. Each client has its own send thread + bounded queue;
    if the queue fills the client is disconnected.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5556,
                 client_queue_max: int = 256):
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._clients_lock = threading.Lock()
        self._clients: list[_Client] = []
        self._accept_thread: threading.Thread | None = None
        self._client_queue_max = client_queue_max

    def start(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.listen(8)
        s.settimeout(0.5)
        self._sock = s
        self._accept_thread = threading.Thread(target=self._accept_loop,
                                               daemon=True, name="fh6-relay-accept")
        self._accept_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for c in clients:
            c.close()

    def client_count(self) -> int:
        with self._clients_lock:
            return len(self._clients)

    def broadcast(self, frame: bytes) -> None:
        dead: list[_Client] = []
        with self._clients_lock:
            clients = list(self._clients)
        for c in clients:
            if not c.send(frame):
                dead.append(c)
        if dead:
            with self._clients_lock:
                for d in dead:
                    if d in self._clients:
                        self._clients.remove(d)
            for d in dead:
                d.close()

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client = _Client(conn, self._client_queue_max)
            client.start()
            with self._clients_lock:
                self._clients.append(client)


class _Client:
    def __init__(self, conn: socket.socket, queue_max: int):
        self.conn = conn
        self._lock = threading.Lock()
        self._buf: list[bytes] = []
        self._cv = threading.Condition(self._lock)
        self._queue_max = queue_max
        self._dead = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="fh6-relay-client")
        self._thread.start()

    def send(self, frame: bytes) -> bool:
        with self._cv:
            if self._dead:
                return False
            if len(self._buf) >= self._queue_max:
                # Slow consumer: drop this client rather than back-pressure UDP.
                self._dead = True
                self._cv.notify_all()
                return False
            self._buf.append(frame)
            self._cv.notify()
            return True

    def close(self) -> None:
        with self._cv:
            self._dead = True
            self._cv.notify_all()
        try:
            self.conn.close()
        except OSError:
            pass

    def _run(self) -> None:
        try:
            while True:
                with self._cv:
                    while not self._buf and not self._dead:
                        self._cv.wait(timeout=0.5)
                    if self._dead and not self._buf:
                        return
                    pending, self._buf = self._buf, []
                try:
                    self.conn.sendall(b"".join(pending))
                except OSError:
                    with self._cv:
                        self._dead = True
                    return
        finally:
            try:
                self.conn.close()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-config", default="configs/runtime.json")
    p.add_argument("--relay-host", default="127.0.0.1")
    p.add_argument("--relay-port", type=int, default=5556)
    args = p.parse_args(argv)

    cfg = json.loads(Path(args.runtime_config).read_text(encoding="utf-8"))

    listener = TelemetryListener(
        host=cfg["telemetry"]["host"],
        port=cfg["telemetry"]["port"],
        buffer_size=int(cfg["telemetry"]["context_ticks"]),
    )
    listener.start()
    print(f"[telemetry] listening on {cfg['telemetry']['host']}:{cfg['telemetry']['port']}",
          flush=True)

    relay = RelayServer(host=args.relay_host, port=args.relay_port)
    relay.start()
    print(f"[telemetry] relay on {args.relay_host}:{args.relay_port}", flush=True)

    appender = ParquetAppender()
    per_car = PerCarStateStore()

    stop = threading.Event()

    def _on_shutdown(*_: object) -> None:
        print("\n[telemetry] shutting down ...", flush=True)
        stop.set()
        listener.stop()
        relay.stop()
        appender.close()
        # Final flush so we don't lose the last few minutes of state.
        try:
            per_car.flush()
        except Exception:
            pass

    signal.signal(signal.SIGINT, _on_shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_shutdown)

    last_status = 0.0
    last_auto_bump: dict | None = None  # surface most recent auto_gear bump in status
    try:
        for tick in listener.iter_ticks():
            if stop.is_set():
                break

            # Update persisted per-car state (dwell counts, minutes,
            # last_active). This is the SOLE writer of per_car_state.json.
            f = tick.fields
            ordinal = int(f.get("car_ordinal", 0))
            gear = int(f.get("gear", 0))
            in_race = int(f.get("is_race_on", 0)) == 1
            is_shifting = gear == GEAR_SHIFTING_TRANSIENT
            if in_race:
                change = per_car.update_tick(
                    ordinal=ordinal,
                    gear=gear,
                    is_shifting=is_shifting,
                    in_race=in_race,
                    engine_max_rpm=float(f.get("engine_max_rpm", 0.0)),
                    rpm=float(f.get("current_engine_rpm", 0.0)),
                    accel_norm=float(f.get("accel", 0)) / 255.0,
                    clutch_norm=float(f.get("clutch", 0)) / 255.0,
                    speed_ms=float(f.get("speed", 0.0)),
                    torque_nm=float(f.get("torque", 0.0)),
                )
                if change:
                    last_auto_bump = change

            # Append every tick to the parquet log. action=-1 means
            # "no decision recorded" -- the inference process records its
            # own decisions to data/metrics/decisions.jsonl.
            appender.append(LogRow(
                recv_ns=tick.recv_ns,
                fields=tick.fields,
                action=-1,
                confidence=float("nan"),
                mode=0,
            ))

            # Fan out to subscribers.
            try:
                relay.broadcast(_pack_frame(tick))
            except Exception:
                # never raise from the hot path
                pass

            # Periodic atomic flush of per-car state.
            per_car.maybe_flush()

            now = time.monotonic()
            if now - last_status > 0.25:
                last_status = now
                stats = listener.stats()
                rec = per_car.get(ordinal) if ordinal > 0 else None
                write_telemetry_status({
                    "udp_host": cfg["telemetry"]["host"],
                    "udp_port": cfg["telemetry"]["port"],
                    "relay_host": args.relay_host,
                    "relay_port": args.relay_port,
                    "subscriber_count": relay.client_count(),
                    "packets_total": stats["packets_total"],
                    "packets_unique": stats["packets_unique"],
                    "packets_dropped": stats["packets_dropped"],
                    "in_race": int(f.get("is_race_on", 0)),
                    "car_ordinal": ordinal,
                    "auto_gear_count": rec.auto_gear_count if rec else 0,
                    "minutes_driven": round(rec.minutes_driven, 2) if rec else 0.0,
                    "last_auto_bump": last_auto_bump,
                    "observed_rev_limit_rpm": (
                        round(rec.observed_rev_limit_rpm, 0) if rec else 0.0),
                    "rev_limit_verified": (
                        bool(rec.rev_limit_verified) if rec else False),
                })
    finally:
        listener.stop()
        relay.stop()
        appender.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
