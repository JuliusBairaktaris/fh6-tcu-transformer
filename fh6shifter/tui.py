"""Read-only TUI that renders status snapshots from infer and train.

Run as:
    python -m fh6shifter.tui

Read-only by design: the TUI does not bind UDP, does not load the model,
and cannot affect inference. It just polls the JSON snapshots that the two
processes drop into data/status/.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .status import read_infer_status, read_train_status


ACTION_NAMES = {-1: "n/a", 0: "HOLD", 1: "UP", 2: "DOWN"}


def _fmt_age(payload: dict | None) -> str:
    if not payload or "_wall" not in payload:
        return "no data"
    age = max(0.0, time.time() - payload["_wall"])
    if age < 1.0:
        return f"{age*1000:.0f} ms"
    if age < 60.0:
        return f"{age:.1f} s"
    return f"{age/60:.1f} min"


def _render_infer(payload: dict | None) -> Panel:
    if payload is None:
        return Panel("infer not running (no data/status/infer.json yet)", title="Game state",
                     border_style="dim")

    rpm = payload.get("rpm", 0.0)
    max_rpm = payload.get("max_rpm", 0.0) or 1.0
    rpm_pct = min(rpm / max_rpm, 1.0)
    gear = payload.get("gear", 0)
    obs_max = payload.get("observed_max_gear", 1)
    speed_ms = payload.get("speed", 0.0)
    speed_kmh = speed_ms * 3.6
    mode = payload.get("mode", 0)
    sess_s = payload.get("session_seconds_on_car", 0.0)
    entropy = payload.get("entropy", float("nan"))
    last_action = payload.get("last_action", -1)
    conf = payload.get("confidence", float("nan"))
    in_race = payload.get("in_race", False)

    mode_text = Text()
    if mode == 1:
        mode_text.append("ACTIVE", style="bold green")
    else:
        # session progress + entropy contribution
        max_entropy = math.log(3)
        ent_str = "n/a" if entropy != entropy else f"{entropy:.2f}"
        mode_text.append(f"OBSERVING ", style="bold yellow")
        mode_text.append(f"({sess_s:.0f}s/60s, entropy {ent_str}/{max_entropy*0.5:.2f})",
                          style="dim")

    rpm_bar_width = 30
    rpm_filled = int(rpm_bar_width * rpm_pct)
    rpm_bar = "█" * rpm_filled + "░" * (rpm_bar_width - rpm_filled)
    rpm_style = "red" if rpm_pct > 0.95 else ("yellow" if rpm_pct > 0.85 else "green")

    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(justify="left", ratio=1)
    t.add_column(justify="right", ratio=1)

    t.add_row("Mode", mode_text)
    car_name = payload.get("car_name", f"car_ordinal {payload.get('car_ordinal', '?')}")
    gear_cnt = payload.get("car_gear_count")
    car_line = car_name + (f"  ({gear_cnt}-speed)" if gear_cnt else "")
    t.add_row("Car", car_line)
    t.add_row("In race", "yes" if in_race else "no")
    t.add_row("RPM", Text(f"{rpm:.0f} / {max_rpm:.0f}  [{rpm_bar}]", style=rpm_style))
    t.add_row("Gear", f"{gear} / observed_max {obs_max}")
    t.add_row("Speed", f"{speed_ms:.1f} m/s ({speed_kmh:.0f} km/h)")
    t.add_row("Inputs", f"accel {payload.get('accel',0):>3}  brake {payload.get('brake',0):>3}  clutch {payload.get('clutch',0):>3}")
    t.add_row("Peak-power RPM est.", f"{payload.get('peak_power_rpm_est', 0):.0f}")
    t.add_row("Ring fill", f"{payload.get('ring_size', 0)}/64")

    conf_str = "n/a" if conf != conf else f"{conf:.2f}"
    t.add_row("Last action", f"{ACTION_NAMES.get(last_action, '?')}  (confidence {conf_str})")

    stats = payload.get("telemetry_stats", {})
    t.add_row("UDP", f"total {stats.get('packets_total',0)}  unique {stats.get('packets_unique',0)}  dropped {stats.get('packets_dropped',0)}")
    t.add_row("Clutch mode", payload.get("clutch_mode", "?"))
    if payload.get("no_keys"):
        t.add_row("", Text("NO-KEYS (log only)", style="bold magenta"))
    t.add_row("Status age", _fmt_age(payload))

    return Panel(t, title="Game state (infer_proc)", border_style="cyan")


def _render_train(payload: dict | None) -> Panel:
    if payload is None:
        return Panel("train not running (no data/status/train.json yet)", title="Training",
                     border_style="dim")
    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(justify="left", ratio=1)
    t.add_column(justify="right", ratio=1)

    t.add_row("Device", str(payload.get("device", "?")))
    t.add_row("Total steps", str(payload.get("total_steps", 0)))
    loss = payload.get("last_loss", float("nan"))
    acc = payload.get("last_acc", float("nan"))
    t.add_row("Last loss", "n/a" if loss != loss else f"{loss:.3f}")
    t.add_row("Last accuracy", "n/a" if acc != acc else f"{acc*100:.1f}%")
    t.add_row("Global buffer", str(payload.get("global_buffer_size", 0)))
    pcbufs = payload.get("per_car_buffer_sizes", {}) or {}
    if pcbufs:
        t.add_row("Per-car buffers", ", ".join(f"{k}:{v}" for k, v in list(pcbufs.items())[:6]))
    t.add_row("Known cars", str(payload.get("known_cars", 0)))
    t.add_row("Rows ingested", str(payload.get("total_rows", 0)))
    t.add_row("Samples built", str(payload.get("total_samples", 0)))
    ckpt_age = payload.get("checkpoint_age_s", 0.0)
    t.add_row("Last checkpoint", f"{ckpt_age:.0f}s ago" if ckpt_age else "never")
    t.add_row("Status age", _fmt_age(payload))
    return Panel(t, title="Training (train_proc)", border_style="magenta")


def _render(infer_p: dict | None, train_p: dict | None) -> Group:
    return Group(_render_infer(infer_p), _render_train(train_p))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", type=float, default=0.1)
    args = p.parse_args(argv)
    console = Console()
    with Live(_render(None, None), refresh_per_second=1.0 / max(args.refresh, 0.05), console=console, screen=False) as live:
        try:
            while True:
                ip = read_infer_status()
                tp = read_train_status()
                live.update(_render(ip, tp))
                time.sleep(args.refresh)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
