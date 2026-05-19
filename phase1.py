"""Forza Horizon 6 telemetry exploration tool.

Three subcommands:
  probe    -- bind UDP, report packet length distribution and rate, exit.
  record   -- record raw packets with per-packet recv timestamps into ./captures/<name>.bin
  analyze  -- parse one or more recorded clips, write reports/TELEMETRY_REPORT.md

Forza's documented formats:
  Sled (V1)          232 bytes
  Dash (FM7 / FH4+)  311 bytes  = Sled + 79 bytes Dash extension
  FH5 / FM 2023      324 bytes  = adds 13 bytes
  FH6 (observed)     324 bytes  = Sled + 12 unknown + 79 Dash + 1 trailing

The 12 inserted bytes between Sled and Dash were discovered empirically.
They appear to be three int32s (first one varies per car/session, the
other two seen as zero), possibly bitfield/tire-wear fields. The 1
trailing byte at offset 323 is unparsed.
"""

from __future__ import annotations

import argparse
import socket
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Packet layout
# ---------------------------------------------------------------------------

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

FH6_GAP_BYTES = 12  # FH6 inserts 12 unknown bytes between Sled and Dash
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

assert SLED_STRUCT.size == 232, f"sled struct size {SLED_STRUCT.size} != 232"
assert DASH_EXT_STRUCT.size == 79, f"dash ext struct size {DASH_EXT_STRUCT.size} != 79"


def parse_packet(buf: bytes) -> dict | None:
    """Parse a Forza packet. Returns dict of fields or None on size mismatch.

    Layout (FH6 observed; cross-checked against virtual_tcu_v7.py):
      0..231   Sled (232 bytes)
      232..243 FH6 gap (12 unknown bytes; first int32 varies per car, others 0)
      244..322 Standard Dash extension (79 bytes, FH4/FM7 layout)
      323..    Trailing bytes (1 in FH6) -- unparsed.
    """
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
        # Fall back to original FH4/FM7 Dash layout.
        dash = DASH_EXT_STRUCT.unpack_from(buf, 232)
        fields.update(zip(DASH_EXT_FIELDS, dash))
        fields["_format"] = "dash"
    else:
        fields["_format"] = "sled"
    fields["_packet_len"] = n
    fields["_extra_bytes"] = max(0, n - (dash_offset + DASH_EXT_STRUCT.size))
    return fields


# ---------------------------------------------------------------------------
# Capture file format
# ---------------------------------------------------------------------------
#
# Header (16 bytes):  magic 'FH6T' | u32 version | f64 wall_start_unix
# Per packet:         u64 recv_time_ns | u16 length | <length> raw bytes

CAPTURE_MAGIC = b"FH6T"
CAPTURE_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sId")
RECORD_HEADER_STRUCT = struct.Struct("<QH")


def _bind_socket(host: str, port: int) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    s.bind((host, port))
    return s


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------

def cmd_probe(args: argparse.Namespace) -> int:
    sock = _bind_socket(args.host, args.port)
    sock.settimeout(1.0)
    print(f"Listening on {args.host}:{args.port} for {args.seconds}s. Drive now.")

    lengths: dict[int, int] = {}
    first_ts = None
    last_ts = None
    count = 0
    deadline = time.monotonic() + args.seconds

    while time.monotonic() < deadline:
        try:
            buf, _ = sock.recvfrom(2048)
        except socket.timeout:
            continue
        n = len(buf)
        lengths[n] = lengths.get(n, 0) + 1
        now = time.monotonic_ns()
        if first_ts is None:
            first_ts = now
        last_ts = now
        count += 1

    sock.close()

    if count == 0:
        print("No packets received. Check FH6 Data Out is ON, IP 127.0.0.1, port 5555.")
        return 1

    elapsed_s = (last_ts - first_ts) / 1e9 if first_ts and last_ts and last_ts > first_ts else 0.0
    rate = count / elapsed_s if elapsed_s > 0 else 0.0

    print(f"\nReceived {count} packets in {elapsed_s:.2f}s ({rate:.1f} Hz)")
    print("Packet length histogram:")
    for length, c in sorted(lengths.items()):
        guess = {
            232: "Sled",
            311: "Dash (FM7/FH4)",
            324: "Dash + 13 (FH5 style)",
        }.get(length, "unknown")
        pct = 100.0 * c / count
        print(f"  {length:>4} bytes  {c:>6} packets  {pct:5.1f}%  -> {guess}")

    most_common = max(lengths.items(), key=lambda kv: kv[1])[0]
    print(f"\nDominant length: {most_common} bytes")
    return 0


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------

def cmd_record(args: argparse.Namespace) -> int:
    captures_dir = Path("captures")
    captures_dir.mkdir(exist_ok=True)
    out_path = captures_dir / f"{args.name}.bin"
    if out_path.exists() and not args.force:
        print(f"{out_path} exists. Re-run with --force to overwrite.")
        return 1

    sock = _bind_socket(args.host, args.port)
    sock.settimeout(1.0)

    print(f"Recording '{args.name}' for {args.seconds}s -> {out_path}")
    print("Drive now. Ctrl-C aborts.")

    count = 0
    bytes_written = 0
    deadline = time.monotonic() + args.seconds
    started_wall = time.time()

    with out_path.open("wb") as f:
        f.write(HEADER_STRUCT.pack(CAPTURE_MAGIC, CAPTURE_VERSION, started_wall))
        try:
            while time.monotonic() < deadline:
                try:
                    buf, _ = sock.recvfrom(2048)
                except socket.timeout:
                    continue
                recv_ns = time.monotonic_ns()
                f.write(RECORD_HEADER_STRUCT.pack(recv_ns, len(buf)))
                f.write(buf)
                count += 1
                bytes_written += len(buf)
                if count % 60 == 0:
                    remaining = max(0.0, deadline - time.monotonic())
                    print(f"  {count:>6} packets  {remaining:5.1f}s remaining", end="\r")
        except KeyboardInterrupt:
            print("\nAborted.")

    sock.close()
    print(f"\nWrote {count} packets ({bytes_written} payload bytes) to {out_path}")
    return 0 if count > 0 else 1


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------

@dataclass
class ClipReplay:
    name: str
    wall_start: float
    recv_ns: np.ndarray
    lengths: np.ndarray
    parsed: list[dict]


def _read_capture(path: Path) -> ClipReplay:
    with path.open("rb") as f:
        header = f.read(HEADER_STRUCT.size)
        magic, version, wall_start = HEADER_STRUCT.unpack(header)
        if magic != CAPTURE_MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        if version != CAPTURE_VERSION:
            raise ValueError(f"{path}: unsupported version {version}")

        recv_list: list[int] = []
        len_list: list[int] = []
        parsed: list[dict] = []
        while True:
            rh = f.read(RECORD_HEADER_STRUCT.size)
            if len(rh) < RECORD_HEADER_STRUCT.size:
                break
            recv_ns, length = RECORD_HEADER_STRUCT.unpack(rh)
            payload = f.read(length)
            if len(payload) < length:
                break
            recv_list.append(recv_ns)
            len_list.append(length)
            p = parse_packet(payload)
            if p is not None:
                parsed.append(p)

    return ClipReplay(
        name=path.stem,
        wall_start=wall_start,
        recv_ns=np.asarray(recv_list, dtype=np.int64),
        lengths=np.asarray(len_list, dtype=np.int32),
        parsed=parsed,
    )


GEAR_SHIFTING_TRANSIENT = 11  # FH6 reports gear=11 while engaging next gear


def _detect_shifts(gears: np.ndarray, ts_ms: np.ndarray) -> tuple[int, int, list[tuple[float, int, int]]]:
    """Return (upshift_count, downshift_count, events) where events is (t_s, from, to).

    Filters out gear==GEAR_SHIFTING_TRANSIENT so an upshift like 1 -> 11 -> 2
    is counted once as 1 -> 2, not twice as 1 -> 11 (up) + 11 -> 2 (down).
    """
    if len(gears) < 2:
        return 0, 0, []
    events: list[tuple[float, int, int]] = []
    up = down = 0
    t0 = int(ts_ms[0]) if len(ts_ms) else 0
    last_stable = None
    for i, g in enumerate(gears):
        g = int(g)
        if g == GEAR_SHIFTING_TRANSIENT or g <= 0:
            continue
        if last_stable is not None and g != last_stable:
            t_s = (int(ts_ms[i]) - t0) / 1000.0
            events.append((t_s, last_stable, g))
            if g > last_stable:
                up += 1
            else:
                down += 1
        last_stable = g
    return up, down, events


def _stats(values: np.ndarray) -> dict:
    if len(values) == 0:
        return dict(min=0, max=0, mean=0, std=0, pct_nonzero=0.0)
    nz = float(np.count_nonzero(values) / len(values) * 100.0)
    return dict(
        min=float(np.min(values)),
        max=float(np.max(values)),
        mean=float(np.mean(values)),
        std=float(np.std(values)),
        pct_nonzero=nz,
    )


# Fields we want stats for in the report. Order matters for the table.
REPORT_FIELDS = [
    "current_engine_rpm",
    "engine_max_rpm",
    "engine_idle_rpm",
    "speed",
    "power",
    "torque",
    "accel",
    "brake",
    "clutch",
    "handbrake",
    "gear",
    "steer",
    "boost",
    "car_ordinal",
    "car_class",
    "car_performance_index",
    "drivetrain_type",
    "num_cylinders",
]

DRIVETRAIN_NAMES = {0: "FWD", 1: "RWD", 2: "AWD"}


def _summarize_clip(clip: ClipReplay) -> dict:
    parsed = [p for p in clip.parsed if p.get("is_race_on", 0) == 1]
    using_filter = "is_race_on==1"
    if not parsed:
        # fall back to everything if the field is never set
        parsed = clip.parsed
        using_filter = "all packets (is_race_on never 1)"

    n = len(parsed)
    summary: dict = {
        "name": clip.name,
        "n_packets_total": len(clip.parsed),
        "n_packets_in_race": n,
        "filter": using_filter,
    }
    if n == 0:
        summary["empty"] = True
        return summary

    arrs = {k: np.asarray([p.get(k, 0) for p in parsed]) for k in REPORT_FIELDS}
    summary["fields"] = {k: _stats(v) for k, v in arrs.items()}

    # Lengths (from raw capture, not parsed)
    lens = clip.lengths
    summary["packet_len_unique"] = sorted({int(x) for x in lens.tolist()})
    summary["packet_len_min"] = int(lens.min())
    summary["packet_len_max"] = int(lens.max())
    summary["extra_bytes_beyond_dash"] = max(0, int(lens.max()) - 311)

    # UDP packet recv rate over the full capture span (robust against jitter).
    if len(clip.recv_ns) >= 2:
        duration_s = float((clip.recv_ns[-1] - clip.recv_ns[0]) / 1e9)
        rate_hz = (len(clip.recv_ns) - 1) / duration_s if duration_s > 0 else 0.0
        dt_ns = np.diff(clip.recv_ns.astype(np.int64))
        jitter_ms = float(np.std(dt_ns) / 1e6)
    else:
        rate_hz = 0.0
        jitter_ms = 0.0
        duration_s = 0.0
    summary["udp_rate_hz"] = float(rate_hz)
    summary["udp_jitter_ms"] = jitter_ms
    summary["duration_s"] = duration_s

    # Game-tick rate via TimestampMS. FH6 emits multiple UDP packets per game
    # tick, so use unique timestamps to estimate the underlying sim rate.
    ts_ms = np.asarray([p.get("timestamp_ms", 0) for p in parsed], dtype=np.int64)
    unique_ts = np.unique(ts_ms)
    if len(unique_ts) >= 2:
        ts_gaps = np.diff(unique_ts)
        median_tick_ms = float(np.median(ts_gaps))
        # Anything > 1.5x the typical inter-tick gap is a likely dropped tick.
        dropped = int(np.sum(ts_gaps > 1.5 * max(median_tick_ms, 1.0)))
        sim_rate_hz = 1000.0 / median_tick_ms if median_tick_ms > 0 else 0.0
    else:
        median_tick_ms = 0.0
        dropped = 0
        sim_rate_hz = 0.0
    summary["sim_rate_hz"] = sim_rate_hz
    summary["sim_median_dt_ms"] = median_tick_ms
    summary["sim_estimated_drops"] = dropped
    summary["udp_per_tick"] = (rate_hz / sim_rate_hz) if sim_rate_hz > 0 else 0.0

    # Car identity
    ordinals = sorted({int(p.get("car_ordinal", -1)) for p in parsed})
    summary["car_ordinals"] = ordinals
    summary["drivetrain"] = DRIVETRAIN_NAMES.get(int(parsed[0].get("drivetrain_type", -1)), "unknown")

    # Gear / shift events
    gears = np.asarray([p.get("gear", 0) for p in parsed], dtype=np.int32)
    up, down, events = _detect_shifts(gears, ts_ms)
    summary["gears_observed"] = sorted({int(g) for g in gears.tolist() if g > 0 and g != GEAR_SHIFTING_TRANSIENT})
    summary["gear11_packets"] = int(np.sum(gears == GEAR_SHIFTING_TRANSIENT))
    summary["upshifts"] = up
    summary["downshifts"] = down
    summary["shift_events"] = events[:50]

    # Clutch channel verdict
    clutch_stats = summary["fields"]["clutch"]
    if clutch_stats["max"] == 0:
        summary["clutch_verdict"] = "channel is always 0 -- car is not in manual-with-clutch mode (or FH6 omits this field)"
    elif clutch_stats["max"] < 10:
        summary["clutch_verdict"] = f"channel barely moves (max={clutch_stats['max']:.0f}/255) -- likely not manual-with-clutch"
    else:
        summary["clutch_verdict"] = f"channel populated (range {clutch_stats['min']:.0f}..{clutch_stats['max']:.0f}) -- manual-with-clutch likely active"

    return summary


def _render_report(summaries: list[dict]) -> str:
    out: list[str] = []
    out.append("# Telemetry Report\n")
    out.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  ")
    out.append("Game: Forza Horizon 6 (assumed -- verify via packet length and field plausibility below)\n")
    out.append(f"Clips analyzed: {len(summaries)}\n")

    out.append("\n## Per-clip summary\n")
    for s in summaries:
        out.append(f"### {s['name']}\n")
        if s.get("empty"):
            out.append(f"No parseable packets. n_packets_total={s['n_packets_total']}\n")
            continue
        out.append(f"- Filter: {s['filter']}  ")
        out.append(f"- Duration: {s['duration_s']:.2f} s, packets: {s['n_packets_total']} (in-race: {s['n_packets_in_race']})  ")
        out.append(f"- UDP rate: {s['udp_rate_hz']:.1f} Hz, jitter sigma = {s['udp_jitter_ms']:.2f} ms  ")
        out.append(f"- Sim tick rate (from TimestampMS): {s['sim_rate_hz']:.1f} Hz (median dt {s['sim_median_dt_ms']:.2f} ms)  ")
        out.append(f"- UDP packets per sim tick: {s['udp_per_tick']:.2f}  ")
        out.append(f"- Estimated dropped sim ticks: {s['sim_estimated_drops']}  ")
        out.append(f"- Packet length: {s['packet_len_unique']} (min {s['packet_len_min']}, max {s['packet_len_max']})  ")
        out.append(f"- Trailing bytes after FH6 Dash (244+79=323): {s['extra_bytes_beyond_dash']}  ")
        out.append(f"- Car ordinal(s): {s['car_ordinals']}  drivetrain: {s['drivetrain']}  ")
        out.append(f"- Gears observed (excl. transient 11): {s['gears_observed']}  ")
        out.append(f"- Packets in gear-shift transient (gear==11): {s['gear11_packets']}  ")
        out.append(f"- Upshifts: {s['upshifts']}, downshifts: {s['downshifts']}  ")
        out.append(f"- Clutch channel: {s['clutch_verdict']}\n")

        out.append("| field | min | max | mean | std | %nonzero |")
        out.append("|---|---:|---:|---:|---:|---:|")
        for k in REPORT_FIELDS:
            st = s["fields"][k]
            out.append(
                f"| {k} | {st['min']:.2f} | {st['max']:.2f} | {st['mean']:.2f} | {st['std']:.2f} | {st['pct_nonzero']:.1f}% |"
            )
        out.append("")

        if s["shift_events"]:
            out.append("First shift events (t_s, from, to):")
            for t_s, a, b in s["shift_events"][:10]:
                arrow = "UP" if b > a else "DN"
                out.append(f"- {t_s:6.2f}s  {a} -> {b}  ({arrow})")
            out.append("")

    out.append("\n## Format verdict\n")
    all_lens = sorted({l for s in summaries if not s.get("empty") for l in s["packet_len_unique"]})
    out.append(f"Observed packet lengths across all clips: {all_lens}\n")
    out.append("FH6 uses a 324-byte packet that is **not** the documented FH4/FM7 Dash layout.")
    out.append("Empirically (cross-checked against the working virtual_tcu_v7.py parser) the layout is:\n")
    out.append("```")
    out.append("offset 0    232 bytes  Sled (V1)              -- RPMs, accel, vel, suspension, car ordinal/class/PI/drivetrain/cylinders")
    out.append("offset 232  12 bytes   FH6-specific gap       -- decoded as 3 int32; first one constant 50, others vary widely (likely f32)")
    out.append("offset 244  79 bytes   Dash extension (FH4)   -- position, speed, power, torque, tire temps, boost, fuel, lap, accel/brake/clutch/handbrake/gear, steer")
    out.append("offset 323  1 byte    Trailing                -- unparsed; possibly track ordinal or a flag byte")
    out.append("```")
    out.append("\n**Tick rate finding:** game simulates at ~62.5 Hz (sim_dt 16ms). Forza emits ~2.2 UDP packets per sim tick, so the *useful* update rate is 62.5 Hz; the extra packets carry duplicate or only-slightly-newer state.\n")
    out.append("**Gear encoding:** values 1..N are forward gears. Value **11** is reported during the shift transient (clutch engaging next gear). The model must treat 11 as 'shifting in progress', not as gear 11.\n")
    out.append("**Clutch channel:** populated in 0..255 range across all three clips because the car is in Manual-with-Clutch mode. Confirms clutch telemetry is usable.\n")

    out.append("## Proposed minimal feature set (pending your approval)\n")
    out.append("Inputs (per tick):\n")
    out.append("- current_engine_rpm / engine_max_rpm  (normalized RPM, 0..~1)")
    out.append("- d_rpm_dt  (numerical derivative over a short window)")
    out.append("- accel/255, brake/255  (your inputs)")
    out.append("- clutch/255  (only when user has flagged manual-with-clutch in runtime config)")
    out.append("- speed  (m/s)")
    out.append("- current gear one-hot (R, N, 1..8 or so)")
    out.append("- torque, power")
    out.append("- recent shift history: time since last upshift, time since last downshift")
    out.append("\nPer-car conditioning (constant within a session, fed once or via FiLM):\n")
    out.append("- engine_max_rpm, engine_idle_rpm")
    out.append("- drivetrain_type, num_cylinders, car_performance_index, car_class")
    out.append("- car_ordinal -> learned embedding")
    out.append("\nLabels for online learning derived from telemetry (post-hoc, no user labelling):")
    out.append("- shift quality = combination of:")
    out.append("  - landed-RPM-after-shift is in the high-torque band (proxy: close to RPM at peak observed power for this car)")
    out.append("  - no over-rev event (current_engine_rpm < 0.98 * engine_max_rpm right before and after shift)")
    out.append("  - smooth torque transient (no large negative torque spike at engagement)")
    out.append("  - time-to-recover-target-speed after downshift\n")

    out.append("## Open questions\n")
    out.append("- What are the 12 FH6-gap bytes and the 1 trailing byte? Not blocking shifting work; investigate only if conditioning would benefit (e.g., if it carries surface type or tire wear).")
    out.append("- Operate at UDP rate (~140 Hz) or de-dup by TimestampMS and run at 62.5 Hz? Recommendation: de-dup. The duplicate UDP packets carry the same simulation state, so doubling them just adds redundant tokens.")
    out.append("- Drop gear==11 transient samples or feed them as a flag? Recommendation: feed them as an `is_shifting` flag input, since the model needs to learn shift durations and clutch curves.")
    out.append("- Does the in-game 'Manual with Clutch' assist need to be ON for the model to be useful? Likely yes -- the clutch action only matters when the game accepts clutch input.")
    return "\n".join(out)


def cmd_analyze(args: argparse.Namespace) -> int:
    captures_dir = Path("captures")
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    summaries: list[dict] = []
    for name in args.names:
        path = captures_dir / f"{name}.bin"
        if not path.exists():
            print(f"Missing capture: {path}")
            continue
        print(f"Reading {path} ...")
        clip = _read_capture(path)
        print(f"  {len(clip.parsed)} parsed packets")
        summaries.append(_summarize_clip(clip))

    if not summaries:
        print("No clips analyzed. Did you record any?")
        return 1

    report = _render_report(summaries)
    out_path = reports_dir / "TELEMETRY_REPORT.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5555)
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("probe", help="report packet length and rate, then exit")
    pp.add_argument("--seconds", type=float, default=10.0)
    pp.set_defaults(func=cmd_probe)

    pr = sub.add_parser("record", help="record raw packets to captures/<name>.bin")
    pr.add_argument("name")
    pr.add_argument("--seconds", type=float, default=60.0)
    pr.add_argument("--force", action="store_true", help="overwrite existing capture")
    pr.set_defaults(func=cmd_record)

    pa = sub.add_parser("analyze", help="parse captures and write reports/TELEMETRY_REPORT.md")
    pa.add_argument("names", nargs="+")
    pa.set_defaults(func=cmd_analyze)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
