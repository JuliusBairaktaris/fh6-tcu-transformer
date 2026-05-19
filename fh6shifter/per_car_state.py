"""Persistent per-car state derived from live telemetry.

Owns three things that used to be recomputed on every dashboard load
(`minutes_driven`, `last_active_at`) or that didn't survive process
restarts (`auto_gear_count`):

* `auto_gear_count` — the maximum gear at which a car has *dwelled* for
  at least DWELL_THRESHOLD_TICKS non-shifting sim ticks within its
  history. Dwell is cumulative (not consecutive) and counts only ticks
  where `is_shifting == False`, which filters out the gear==11 transient
  and any single-tick glitches. Persists so a new inference process
  knows the top gear instantly.
* `minutes_driven` — accumulated active-in-race time at ~62.5 Hz tick
  rate (one tick = 16 ms). Persisted so the dashboard's car grid loads
  instantly instead of re-aggregating Parquet on every refresh.
* `last_active_at` — unix wall time of the most recent tick seen for
  this car. Same rationale.

Single writer: only the telemetry process should call `update_tick` /
`flush`. Inference and the dashboard backend treat the file as read-only.

File: data/per_car_state.json. Atomic-write same pattern as status.py
(temp file + os.replace with Windows AV retry).
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path


STATE_PATH = Path("data/per_car_state.json")

# Per-tick threshold for "the car really has this many gears". 30 ticks
# at 62.5 Hz ≈ 480 ms cumulative dwell. Counted only when is_shifting is
# False, so the gear==11 transient never inflates a value.
DWELL_THRESHOLD_TICKS = 30

# Sim tick interval. Used only for the minutes_driven approximation; we
# don't measure dt between ticks because the relay rate is exact enough.
SIM_TICK_S = 16.0 / 1000.0

# Schema version. Bump on incompatible field changes; loader will reject
# files with newer versions to avoid silent data loss.
#   v2 added `rpm_per_speed` (v1 files load with an empty dict).
#   v3 added `peak_power_rpm_estimate` (v2 files load with 0.0; the
#   estimate re-acquires from telemetry as torque-curve samples arrive).
SCHEMA_VERSION = 3


@dataclass
class PerCarRecord:
    car_ordinal: int
    auto_gear_count: int = 0
    minutes_driven: float = 0.0
    last_active_at: float = 0.0
    # Latest observed engine_max_rpm. Constant per car in practice, but
    # we track the latest non-zero value rather than a fixed first-seen
    # so a corrected tick wins. Kept here so the dashboard grid doesn't
    # need to re-aggregate Parquet for it.
    engine_max_rpm: float = 0.0
    # Empirical rev limiter: highest RPM observed under WOT (accel > 0.9,
    # not shifting). FH6's engine_max_rpm reports the headline redline
    # but ECUs typically clamp lower (0.88-0.92 of max_rpm). the heuristic and the
    # RL over_rev components consult this so thresholds are fractions of
    # the actual rev limit, not the unreachable headline value.
    observed_rev_limit_rpm: float = 0.0
    # True when observed_rev_limit_rpm was captured under free-rev
    # (clutch + accel pinned, drivetrain disengaged). Free-rev pulls the
    # engine straight to the ECU limit, so the value is definitive and
    # bypasses the trust floor in effective_rev_limit_rpm. A one-shot
    # 5-second calibration ritual produces this value without requiring
    # a redline pass under load.
    rev_limit_verified: bool = False
    # gear -> cumulative non-shifting ticks observed. JSON-friendly keys
    # become strings on disk; coerced back to int on load.
    gear_dwell: dict[int, int] = field(default_factory=dict)
    # gear -> steady-state empirical RPM per (m/s). Same EMA as
    # CarState.rpm_per_speed (features.py). Persisted so the heuristic's
    # L3 landing-band gate has empirical projections on a fresh process
    # start without re-acquiring them from scratch. Keys become strings
    # on disk; coerced back to int on load.
    rpm_per_speed: dict[int, float] = field(default_factory=dict)
    # RPM at peak power, derived from the per-car torque curve via the
    # binned-median estimator (features.compute_peak_power_rpm). Persisted
    # so a fresh process picks up the refined value instantly instead of
    # the 0.85 * engine_max_rpm cold-start fallback. The reward bands
    # (under_rev_up, downshift_landing) and the optimal-gear-at-speed
    # feature all key off this value, so a bad cold-start estimate
    # mis-targets training for the first few minutes on a new car.
    peak_power_rpm_estimate: float = 0.0

    def to_json(self) -> dict:
        return {
            "car_ordinal": self.car_ordinal,
            "auto_gear_count": self.auto_gear_count,
            "minutes_driven": round(self.minutes_driven, 3),
            "last_active_at": self.last_active_at,
            "engine_max_rpm": round(self.engine_max_rpm, 0),
            "observed_rev_limit_rpm": round(self.observed_rev_limit_rpm, 0),
            "rev_limit_verified": self.rev_limit_verified,
            "gear_dwell": {str(k): v for k, v in self.gear_dwell.items()},
            "rpm_per_speed": {str(k): round(v, 2) for k, v in self.rpm_per_speed.items()},
            "peak_power_rpm_estimate": round(self.peak_power_rpm_estimate, 0),
        }

    @classmethod
    def from_json(cls, d: dict) -> "PerCarRecord":
        return cls(
            car_ordinal=int(d["car_ordinal"]),
            auto_gear_count=int(d.get("auto_gear_count", 0)),
            minutes_driven=float(d.get("minutes_driven", 0.0)),
            last_active_at=float(d.get("last_active_at", 0.0)),
            engine_max_rpm=float(d.get("engine_max_rpm", 0.0)),
            observed_rev_limit_rpm=float(d.get("observed_rev_limit_rpm", 0.0)),
            rev_limit_verified=bool(d.get("rev_limit_verified", False)),
            gear_dwell={int(k): int(v) for k, v in (d.get("gear_dwell") or {}).items()},
            rpm_per_speed={int(k): float(v) for k, v in (d.get("rpm_per_speed") or {}).items()},
            peak_power_rpm_estimate=float(d.get("peak_power_rpm_estimate", 0.0)),
        )


# Maximum sensible gear value to consider. Anything higher than this is
# treated as telemetry noise -- FH6 caps real cars well below this.
_ABS_MAX_GEAR_CONSIDERED = 10


class PerCarStateStore:
    """Single-writer store for live-derived per-car facts.

    Thread-safe (one lock covers all mutations); designed to be called
    from the telemetry process's hot loop. `update_tick` is O(1) and
    `maybe_flush` runs an atomic JSON write only on the configured
    interval.
    """

    def __init__(self, path: Path = STATE_PATH, flush_interval_s: float = 5.0,
                  torque_curve_capacity: int = 1024):
        self.path = path
        self.flush_interval_s = flush_interval_s
        self._lock = threading.Lock()
        self._records: dict[int, PerCarRecord] = {}
        self._last_flush_mono = time.monotonic()
        self._dirty = False
        # Transient per-car gear-stable streak counter (consecutive
        # non-shifting ticks in the current gear). Reset on any gear
        # change or shift transient. Used to gate rpm_per_speed EMA
        # so post-shift drivetrain-settling ticks don't pollute the
        # empirical ratios.
        self._current_gear: dict[int, int] = {}
        self._current_gear_streak: dict[int, int] = {}
        # Transient per-car (rpm, torque) ring used to derive
        # peak_power_rpm_estimate. Bounded; not persisted (the binned-
        # median fits on a few hundred samples and re-acquires quickly).
        # Only appended to at WOT + not-shifting + in-gear.
        self._torque_curve_rpm: dict[int, list[float]] = {}
        self._torque_curve_nm: dict[int, list[float]] = {}
        self._torque_curve_capacity = int(torque_curve_capacity)
        # Per-car tick counter for cheap "every N ticks recompute"
        # cadence on the peak-power estimate.
        self._ticks_since_peak_recompute: dict[int, int] = {}
        self.load()

    # ---------- load / save -----------------------------------------------

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if int(data.get("schema_version", 0)) > SCHEMA_VERSION:
            # Future-version file; refuse rather than overwrite.
            return
        cars = data.get("cars") or {}
        with self._lock:
            self._records.clear()
            for k, v in cars.items():
                try:
                    rec = PerCarRecord.from_json(v)
                    self._records[rec.car_ordinal] = rec
                except Exception:
                    continue

    def flush(self) -> None:
        """Atomic write. Safe to call from any thread."""
        with self._lock:
            payload = {
                "schema_version": SCHEMA_VERSION,
                "saved_at": time.time(),
                "cars": {str(o): r.to_json() for o, r in self._records.items()},
            }
            self._dirty = False
            self._last_flush_mono = time.monotonic()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".tmp-{uuid.uuid4().hex[:8]}")
        tmp.write_text(json.dumps(payload, indent=0, separators=(",", ":")), encoding="utf-8")
        # Same retry pattern as status.py for Windows AV races.
        for delay in (0.0, 0.01, 0.05, 0.1, 0.2):
            if delay:
                time.sleep(delay)
            try:
                os.replace(tmp, self.path)
                return
            except OSError:
                continue
        try:
            tmp.unlink()
        except OSError:
            pass

    def maybe_flush(self) -> bool:
        """Flush if interval elapsed AND there's pending work. Returns True
        when a write occurred so callers can log it if they like.
        """
        with self._lock:
            due = self._dirty and (time.monotonic() - self._last_flush_mono) >= self.flush_interval_s
        if not due:
            return False
        self.flush()
        return True

    # ---------- mutations -------------------------------------------------

    def update_tick(self, ordinal: int, gear: int, is_shifting: bool,
                    in_race: bool = True, engine_max_rpm: float = 0.0,
                    rpm: float = 0.0, accel_norm: float = 0.0,
                    clutch_norm: float = 0.0,
                    speed_ms: float = 0.0,
                    torque_nm: float = 0.0,
                    now: float | None = None) -> dict:
        """Apply one tick.

        Returns a small dict describing what changed -- the dashboard's
        status payload uses this to surface "auto gear count just bumped
        to N" without polling the whole file.

        ``is_shifting`` MUST be the live FH6 gear==11 flag. Auto-gear
        only counts ticks where it's False; this is what makes a 7-speed
        car *not* register as 8-speed during the shift transient.

        ``rpm`` and ``accel_norm`` (0..1) are used to track the empirical
        rev limiter: highest RPM seen at WOT, not-shifting, in gear >= 1.
        Pass 0 for both to skip rev-limit tracking on a tick.
        """
        if ordinal <= 0:
            return {}
        if now is None:
            now = time.time()
        with self._lock:
            rec = self._records.get(ordinal)
            if rec is None:
                rec = PerCarRecord(car_ordinal=ordinal)
                self._records[ordinal] = rec
            rec.last_active_at = now
            if engine_max_rpm > 0:
                rec.engine_max_rpm = engine_max_rpm
            if in_race:
                rec.minutes_driven += SIM_TICK_S / 60.0

            # Rev-limit tracking: UNDER-LOAD ONLY. The engine free-revs
            # HIGHER than it fuel-cuts under load (no-load ceiling
            # vs. ECU clamp under torque), and heuristic thresholds +
            # the over_rev reward both need the under-load fuel-cut
            # value. The rev limit is whatever the engine reaches at
            # WOT in a real gear without shifting. ``verified`` flips
            # once the under-load max exceeds 0.80 * engine_max_rpm
            # (proof the car has been pulled to the limiter in game).
            if (accel_norm > 0.9 and (not is_shifting)
                    and clutch_norm < 0.2
                    and 1 <= gear <= _ABS_MAX_GEAR_CONSIDERED
                    and engine_max_rpm > 0
                    and 0.4 * engine_max_rpm < rpm <= 1.05 * engine_max_rpm):
                if rpm > rec.observed_rev_limit_rpm:
                    prev = rec.observed_rev_limit_rpm
                    rec.observed_rev_limit_rpm = rpm
                    if int(rpm / 100) != int(prev / 100):
                        self._dirty = True
                if (not rec.rev_limit_verified
                        and rec.observed_rev_limit_rpm >= 0.80 * engine_max_rpm):
                    rec.rev_limit_verified = True
                    self._dirty = True

            # Consecutive gear-stable streak (transient, off-record).
            # Reset on shift transients and on any gear change.
            if is_shifting or gear < 1 or gear > _ABS_MAX_GEAR_CONSIDERED:
                self._current_gear_streak[ordinal] = 0
            elif self._current_gear.get(ordinal) != gear:
                self._current_gear[ordinal] = gear
                self._current_gear_streak[ordinal] = 1
            else:
                self._current_gear_streak[ordinal] = (
                    self._current_gear_streak.get(ordinal, 0) + 1)

            change: dict = {}
            if (not is_shifting) and 1 <= gear <= _ABS_MAX_GEAR_CONSIDERED:
                rec.gear_dwell[gear] = rec.gear_dwell.get(gear, 0) + 1
                if rec.gear_dwell[gear] == DWELL_THRESHOLD_TICKS:
                    # crossed the threshold for the first time
                    if gear > rec.auto_gear_count:
                        prev_g = rec.auto_gear_count
                        rec.auto_gear_count = gear
                        change = {
                            "kind": "auto_gear_count",
                            "car_ordinal": ordinal,
                            "previous": prev_g,
                            "current": gear,
                        }

                # Empirical per-gear RPM/(m/s). Require a 30-tick
                # gear-stable streak (DWELL_THRESHOLD_TICKS) before
                # EMA'ing so the ratio isn't polluted by post-shift
                # clutch slip or drivetrain settling. Loose gating
                # (single-tick) was observed to drift adjacent-gear
                # ratios into physically impossible inversions
                # (gear N ratio > gear N-1 ratio) within minutes of
                # mis-shifted driving.
                if (speed_ms > 5.0 and rpm > 0
                        and clutch_norm < 0.05
                        and self._current_gear_streak.get(ordinal, 0)
                        >= DWELL_THRESHOLD_TICKS):
                    ratio = rpm / speed_ms
                    prev = rec.rpm_per_speed.get(gear, 0.0)
                    if prev <= 0:
                        rec.rpm_per_speed[gear] = ratio
                    else:
                        rec.rpm_per_speed[gear] = 0.95 * prev + 0.05 * ratio

                # Torque curve accumulation for peak_power_rpm_estimate.
                # Same WOT + in-gear + not-shifting + clutch-engaged gates
                # as the rev-limit tracking. The estimate keys the
                # under_rev_up + downshift_landing reward bands AND the
                # optimal-gear-at-speed feature, so a stale cold-start
                # value mis-targets training for the first few minutes
                # on a new car. Recompute every 64 admitted samples
                # (matches CarState.update_peak_power_rpm cadence in
                # online_trainer.py).
                if (accel_norm > 0.9 and rpm > 0 and torque_nm != 0):
                    rpms = self._torque_curve_rpm.setdefault(ordinal, [])
                    tqs = self._torque_curve_nm.setdefault(ordinal, [])
                    rpms.append(float(rpm))
                    tqs.append(float(torque_nm))
                    if len(rpms) > self._torque_curve_capacity:
                        # Drop oldest in-place to keep the list bounded.
                        excess = len(rpms) - self._torque_curve_capacity
                        del rpms[:excess]
                        del tqs[:excess]
                    n_since = self._ticks_since_peak_recompute.get(ordinal, 0) + 1
                    if n_since >= 64 and len(rpms) >= 64:
                        # Local import keeps PerCarStateStore importable
                        # without numpy in tests/scripts that don't need
                        # the peak-power path.
                        from .features import compute_peak_power_rpm
                        import numpy as _np
                        new_est = compute_peak_power_rpm(
                            _np.asarray(rpms), _np.asarray(tqs),
                            fallback_max_rpm=rec.engine_max_rpm,
                        )
                        # Only mark dirty when the estimate moves by
                        # >= 50 RPM -- avoids burning a flush on every
                        # 64-sample micro-update.
                        if abs(new_est - rec.peak_power_rpm_estimate) >= 50.0:
                            rec.peak_power_rpm_estimate = new_est
                            self._dirty = True
                        n_since = 0
                    self._ticks_since_peak_recompute[ordinal] = n_since
            self._dirty = True
            return change

    def set_rpm_per_speed(self, ordinal: int, ratios: dict[int, float]) -> None:
        """Replace the persisted per-gear ratio dict for a car.

        Telemetry-process side: ``CarState.rpm_per_speed`` is updated
        every tick via an EMA. We don't want a tick-rate mutation on
        this store, so the caller is expected to call this from the
        same cadence as ``maybe_flush`` (every few seconds) with the
        current state-side snapshot. Empty ``ratios`` is a no-op.
        """
        if ordinal <= 0 or not ratios:
            return
        with self._lock:
            rec = self._records.get(ordinal)
            if rec is None:
                rec = PerCarRecord(car_ordinal=ordinal)
                self._records[ordinal] = rec
            for g, r in ratios.items():
                if r <= 0 or g < 1 or g > _ABS_MAX_GEAR_CONSIDERED:
                    continue
                rec.rpm_per_speed[int(g)] = float(r)
            self._dirty = True

    # ---------- reads -----------------------------------------------------

    def snapshot(self) -> dict[int, PerCarRecord]:
        """Shallow copy of all records. Cheap; called by the dashboard."""
        with self._lock:
            return dict(self._records)

    def get(self, ordinal: int) -> PerCarRecord | None:
        with self._lock:
            rec = self._records.get(ordinal)
            return rec  # callers must treat as read-only
