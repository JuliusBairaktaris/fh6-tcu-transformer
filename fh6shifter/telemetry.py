"""FH6 telemetry: UDP listener, packet parser, ring buffer.

Operates at the sim tick rate (62.5 Hz observed) by de-duplicating UDP
packets that share a `TimestampMS` value -- FH6 emits ~2.2 UDP packets per
sim tick. The first packet of each sim tick wins; later duplicates are
dropped.

Public API:
    parse_packet(buf) -> dict
    TelemetryListener(host, port, buffer_size=64) -> .start()/.stop(), .iter_ticks()
"""

from __future__ import annotations

import socket
import struct
import threading
from collections import deque
from dataclasses import dataclass
from typing import Iterator

# ---------------------------------------------------------------------------
# Packet layout
# ---------------------------------------------------------------------------
#   0..231  Sled (V1)
#   232..243  FH6 12-byte gap (no shifting-relevant signal; dropped)
#   244..322  Dash extension (79 bytes, FH4/FM7 layout)
#   323       trailing byte (unparsed)
# Total: 324 bytes.

SLED_FMT = "<iI" + "3f" * 5 + "4f" * 2 + "4f" + "4i" + "4f" * 5 + "iiiii"
SLED_FIELDS = [
    "is_race_on", "timestamp_ms",
    "engine_max_rpm", "engine_idle_rpm", "current_engine_rpm",
    "accel_x", "accel_y", "accel_z",
    "vel_x", "vel_y", "vel_z",
    "ang_vel_x", "ang_vel_y", "ang_vel_z",
    "yaw", "pitch", "roll",
    "norm_susp_fl", "norm_susp_fr", "norm_susp_rl", "norm_susp_rr",
    "tire_slip_ratio_fl", "tire_slip_ratio_fr", "tire_slip_ratio_rl", "tire_slip_ratio_rr",
    "wheel_rot_speed_fl", "wheel_rot_speed_fr", "wheel_rot_speed_rl", "wheel_rot_speed_rr",
    "wheel_on_rumble_fl", "wheel_on_rumble_fr", "wheel_on_rumble_rl", "wheel_on_rumble_rr",
    "wheel_puddle_fl", "wheel_puddle_fr", "wheel_puddle_rl", "wheel_puddle_rr",
    "surface_rumble_fl", "surface_rumble_fr", "surface_rumble_rl", "surface_rumble_rr",
    "tire_slip_angle_fl", "tire_slip_angle_fr", "tire_slip_angle_rl", "tire_slip_angle_rr",
    "tire_combined_slip_fl", "tire_combined_slip_fr", "tire_combined_slip_rl", "tire_combined_slip_rr",
    "susp_travel_m_fl", "susp_travel_m_fr", "susp_travel_m_rl", "susp_travel_m_rr",
    "car_ordinal", "car_class", "car_performance_index", "drivetrain_type", "num_cylinders",
]

FH6_GAP_BYTES = 12
DASH_EXT_FMT = "<3fffffffffffffffHBBBBBBbbb"
DASH_EXT_FIELDS = [
    "position_x", "position_y", "position_z",
    "speed", "power", "torque",
    "tire_temp_fl", "tire_temp_fr", "tire_temp_rl", "tire_temp_rr",
    "boost", "fuel", "distance_traveled",
    "best_lap", "last_lap", "current_lap", "current_race_time",
    "lap_number", "race_position",
    "accel", "brake", "clutch", "handbrake", "gear",
    "steer", "norm_driving_line", "norm_ai_brake_diff",
]

SLED_STRUCT = struct.Struct(SLED_FMT)
DASH_EXT_STRUCT = struct.Struct(DASH_EXT_FMT)
assert SLED_STRUCT.size == 232
assert DASH_EXT_STRUCT.size == 79

GEAR_SHIFTING_TRANSIENT = 11


def parse_packet(buf: bytes) -> dict | None:
    n = len(buf)
    if n < 232:
        return None
    sled = SLED_STRUCT.unpack_from(buf, 0)
    fields = dict(zip(SLED_FIELDS, sled))
    dash_offset = 232 + FH6_GAP_BYTES  # = 244
    if n >= dash_offset + DASH_EXT_STRUCT.size:
        dash = DASH_EXT_STRUCT.unpack_from(buf, dash_offset)
        fields.update(zip(DASH_EXT_FIELDS, dash))
        fields["_format"] = "fh6-dash"
    elif n >= 311:
        dash = DASH_EXT_STRUCT.unpack_from(buf, 232)
        fields.update(zip(DASH_EXT_FIELDS, dash))
        fields["_format"] = "dash"
    else:
        fields["_format"] = "sled"
    fields["_packet_len"] = n
    return fields


# ---------------------------------------------------------------------------
# Listener
# ---------------------------------------------------------------------------

@dataclass
class TickRecord:
    """One sim tick worth of parsed telemetry, with recv timestamp."""
    recv_ns: int
    fields: dict


class TelemetryListener:
    """Background UDP receiver -> de-duped tick stream.

    De-dup key is `(car_ordinal, timestamp_ms)` -- FH6 emits the same sim
    state in ~2 consecutive UDP packets, so we keep only the first arrival
    for each unique (car, tick) pair.

    Usage::

        listener = TelemetryListener()
        listener.start()
        for tick in listener.iter_ticks():
            ...
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5555,
                 buffer_size: int = 64, queue_max: int = 1024,
                 socket_recv_buf: int = 1 << 20):
        self.host = host
        self.port = port
        self.buffer_size = buffer_size
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ring: deque[TickRecord] = deque(maxlen=buffer_size)
        self._queue: deque[TickRecord] = deque(maxlen=queue_max)
        self._queue_cv = threading.Condition()
        self._last_seen: tuple[int, int] | None = None  # (car_ordinal, ts_ms)
        self._socket_recv_buf = socket_recv_buf
        self._stats_lock = threading.Lock()
        self._packets_total = 0
        self._packets_unique = 0
        self._packets_dropped = 0

    # ---------- lifecycle ---------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self._socket_recv_buf)
        s.bind((self.host, self.port))
        s.settimeout(0.5)
        self._sock = s
        self._thread = threading.Thread(target=self._run, daemon=True, name="fh6-telemetry")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._queue_cv:
            self._queue_cv.notify_all()

    # ---------- public reads -----------------------------------------------

    def snapshot_ring(self) -> list[TickRecord]:
        """Copy of the last N ticks (oldest first). Safe for ring of 64 to call per tick."""
        return list(self._ring)

    def latest(self) -> TickRecord | None:
        return self._ring[-1] if self._ring else None

    def iter_ticks(self, block: bool = True) -> Iterator[TickRecord]:
        """Yield each newly-de-duped tick as it arrives.

        block=False yields whatever is already queued, then returns.
        """
        while not self._stop.is_set():
            with self._queue_cv:
                if not self._queue:
                    if not block:
                        return
                    self._queue_cv.wait(timeout=0.5)
                    if not self._queue:
                        continue
                tick = self._queue.popleft()
            yield tick

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return {
                "packets_total": self._packets_total,
                "packets_unique": self._packets_unique,
                "packets_dropped": self._packets_dropped,
            }

    # ---------- worker -----------------------------------------------------

    def _run(self) -> None:
        import time as _time
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                buf, _ = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            recv_ns = _time.monotonic_ns()
            with self._stats_lock:
                self._packets_total += 1

            fields = parse_packet(buf)
            if fields is None:
                continue
            key = (int(fields.get("car_ordinal", -1)), int(fields.get("timestamp_ms", 0)))
            if key == self._last_seen:
                # duplicate UDP packet for the same sim tick
                with self._stats_lock:
                    self._packets_dropped += 1
                continue
            self._last_seen = key

            tick = TickRecord(recv_ns=recv_ns, fields=fields)
            self._ring.append(tick)
            with self._stats_lock:
                self._packets_unique += 1
            with self._queue_cv:
                self._queue.append(tick)
                self._queue_cv.notify()
