"""Feature vectors, label derivation, and shift event detection.

Per the architecture doc (docs/ARCHITECTURE.md, sections 1-2 and 5):

- 13 per-tick scalar features (incl. gear_index_norm + gears_remaining_up,
  saturating time-since-shift, is_shifting flag).
- A constant-per-session car conditioning vector with embedded category ids
  and a learned ordinal embedding row id.
- Shift event detection with 4-component quality scoring.

Designed to be stateful per car so that incremental inference (one tick at
a time) is cheap, and to also support batched training over recorded
sequences via FeatureBuilder.reset_then_replay().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .telemetry import GEAR_SHIFTING_TRANSIENT, TickRecord

# ---------------------------------------------------------------------------
# Constants for normalization
# ---------------------------------------------------------------------------

SPEED_DIVISOR = 100.0          # m/s -> ~[0, 1+]; clipped at 1.2
TORQUE_DIVISOR = 500.0         # Nm
POWER_DIVISOR = 1.0e5          # W
TSL_CAP_MS = 5000.0            # time-since-shift saturation cap
RPM_WINDOW_TICKS = 3           # d_rpm_dt window
GEAR_INDEX_DIVISOR = 10.0
GEARS_REMAINING_DIVISOR = 10.0

FEATURE_DIM = 15
FEATURE_NAMES = [
    "rpm_norm",
    "d_rpm_dt_norm",
    "accel",
    "brake",
    "clutch",
    "speed_norm",
    "gear_index_norm",
    "gears_remaining_up",
    "is_shifting",
    "torque_scaled",
    "power_scaled",
    "tsl_up",
    "tsl_down",
    # Gear-vs-optimal-at-speed correlation features:
    #   gear_delta = (current_gear - optimal_gear) / 4, clamped to [-1, 1].
    #     positive -> over-geared, negative -> under-geared, zero -> optimal/unknown.
    #   rpm_consistency = rpm / expected_steady_rpm[current_gear] - 1, clamped
    #     to [-1, 1]. ~0 = steady state, >0 = clutch slip / over-rev transient,
    #     <0 = post-shift settling.
    "gear_delta_from_optimal",
    "rpm_consistency",
]
assert len(FEATURE_NAMES) == FEATURE_DIM


def _optimal_gear_at_speed(
    speed_ms: float,
    target_rpm: float,
    rpm_per_speed: dict[int, float],
    rev_limit_rpm: float,
    top_gear: int,
) -> int:
    """Return the gear whose expected RPM at this speed is closest to
    ``target_rpm`` without exceeding 0.95 * rev_limit. Returns 0 when
    the input data is insufficient (cold start, missing rpm_per_speed
    entries, speed too low).

    Used by:
      * the feature builder to compute ``gear_delta_from_optimal``,
      * the reward's ``gear_match_bonus`` to score whether a shift
        step moved toward the optimal gear.
    """
    if speed_ms < 5.0 or target_rpm <= 0 or top_gear < 1 or not rpm_per_speed:
        return 0
    best_gear = 0
    best_dist = float("inf")
    for g in range(1, top_gear + 1):
        ratio = rpm_per_speed.get(g, 0.0)
        if ratio <= 0:
            continue
        expected_rpm = ratio * speed_ms
        if rev_limit_rpm > 0 and expected_rpm > 0.95 * rev_limit_rpm:
            continue
        dist = abs(expected_rpm - target_rpm)
        if dist < best_dist:
            best_dist = dist
            best_gear = g
    return best_gear


# ---------------------------------------------------------------------------
# Per-car runtime state (lives in memory, mirrors persisted state in checkpoints/per_car)
# ---------------------------------------------------------------------------

@dataclass
class CarState:
    """Mutable per-car state used by FeatureBuilder.

    Persisted fields (mirror docs/ARCHITECTURE.md sec. 4):
        observed_max_gear
        peak_power_rpm_estimate
        observed_rev_limit_rpm
        torque_curve_samples (rpm, torque)
        embedding_row_id   (assigned by EmbeddingTable on first sight)
    """
    car_ordinal: int
    engine_max_rpm: float = 0.0
    engine_idle_rpm: float = 0.0
    drivetrain_type: int = 0
    num_cylinders: int = 0
    car_class: int = 0
    car_performance_index: int = 0

    observed_max_gear: int = 1
    peak_power_rpm_estimate: float = 0.0
    # Highest RPM observed under WOT (accel > 0.9). Captures the ECU's
    # actual rev limiter, which is typically below FH6's reported
    # engine_max_rpm. Used by effective_rev_limit_rpm(); falls back to
    # engine_max_rpm when zero (uncalibrated).
    observed_rev_limit_rpm: float = 0.0
    # Empirical per-gear RPM/speed ratio. rpm_per_speed[gear] is the
    # engine RPM per m/s of vehicle speed in that gear. Updated by EMA
    # from steady-state telemetry (not shifting, in-gear, speed > 5 m/s).
    # Used to project post-shift RPM accurately -- the naive
    # rpm * gear/(gear+1) formula is wrong for cars with non-uniform
    # gear spacing (e.g. tall overdrive 7th gears).
    rpm_per_speed: dict[int, float] = field(default_factory=dict)
    # True when observed_rev_limit_rpm was captured under free-rev
    # conditions (clutch + accel, drivetrain disengaged). Free-rev pulls
    # the engine straight to the ECU limiter -- so the value is
    # definitive and bypasses the trust floor in effective_rev_limit_rpm.
    # Set by FeatureBuilder.update and per_car_state.update_tick.
    rev_limit_verified: bool = False
    torque_curve_rpm: list[float] = field(default_factory=list)
    torque_curve_nm: list[float] = field(default_factory=list)

    embedding_row_id: int = 0  # assigned externally

    def torque_curve_push(self, rpm: float, torque_nm: float, max_samples: int = 1024) -> None:
        self.torque_curve_rpm.append(rpm)
        self.torque_curve_nm.append(torque_nm)
        if len(self.torque_curve_rpm) > max_samples:
            self.torque_curve_rpm = self.torque_curve_rpm[-max_samples:]
            self.torque_curve_nm = self.torque_curve_nm[-max_samples:]

    def update_peak_power_rpm(self) -> None:
        """Estimate RPM at peak power = arg max (rpm * torque) over the curve.

        Uses a binned median to smooth out noise. Falls back to 0.85 * max_rpm
        if not enough samples yet.
        """
        self.peak_power_rpm_estimate = compute_peak_power_rpm(
            np.asarray(self.torque_curve_rpm),
            np.asarray(self.torque_curve_nm),
            fallback_max_rpm=self.engine_max_rpm,
        )


def compute_peak_power_rpm(
    rpms: np.ndarray,
    torques: np.ndarray,
    *,
    fallback_max_rpm: float,
    min_samples: int = 64,
    n_bins: int = 50,
    min_per_bin: int = 3,
) -> float:
    """Pure binned-median peak-power-RPM estimator.

    Factored out of ``CarState.update_peak_power_rpm`` so the telemetry
    process can compute the same estimate from its own (rpm, torque)
    ring without duplicating the binning logic. Returns
    ``0.85 * fallback_max_rpm`` when there isn't enough signal yet
    (matches the historical cold-start value).
    """
    fallback = 0.85 * float(fallback_max_rpm)
    if rpms.size < min_samples or torques.size != rpms.size:
        return fallback
    lo, hi = float(rpms.min()), float(rpms.max())
    if hi - lo < 1.0:
        return fallback
    bin_idx = np.clip(((rpms - lo) / (hi - lo) * n_bins).astype(int), 0, n_bins - 1)
    bin_centers: list[float] = []
    bin_powers: list[float] = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() < min_per_bin:
            continue
        r_mid = lo + (b + 0.5) * (hi - lo) / n_bins
        t_med = float(np.median(torques[mask]))
        bin_centers.append(r_mid)
        bin_powers.append(r_mid * t_med)
    if not bin_centers:
        return fallback
    best = int(np.argmax(bin_powers))
    return float(bin_centers[best])


# ---------------------------------------------------------------------------
# FeatureBuilder
# ---------------------------------------------------------------------------

class FeatureBuilder:
    """Incremental per-tick feature builder. Stateful per car.

    For training over recorded sequences, call .reset() then replay ticks
    through .update() in order.
    """

    def __init__(self, state: CarState):
        self.state = state
        self._rpm_history: list[float] = []
        self._last_gear_stable: int | None = None
        self._last_upshift_ms: int | None = None
        self._last_downshift_ms: int | None = None
        self._last_ts_ms: int | None = None

    def reset(self) -> None:
        self._rpm_history.clear()
        self._last_gear_stable = None
        self._last_upshift_ms = None
        self._last_downshift_ms = None
        self._last_ts_ms = None

    def update(self, tick: TickRecord) -> np.ndarray:
        f = tick.fields
        ts_ms = int(f.get("timestamp_ms", 0))
        self._last_ts_ms = ts_ms

        rpm = float(f.get("current_engine_rpm", 0.0))
        max_rpm = float(f.get("engine_max_rpm", self.state.engine_max_rpm or 1.0)) or 1.0
        self._rpm_history.append(rpm)
        if len(self._rpm_history) > RPM_WINDOW_TICKS + 1:
            self._rpm_history.pop(0)

        # 1: rpm_norm
        rpm_norm = rpm / max_rpm

        # 2: d_rpm_dt_norm  (3-tick window ~ 48 ms; normalised so realistic engines fit in [-1, 1])
        if len(self._rpm_history) >= 2:
            n_back = min(RPM_WINDOW_TICKS, len(self._rpm_history) - 1)
            drpm = (rpm - self._rpm_history[-(n_back + 1)]) / (n_back * max_rpm)
        else:
            drpm = 0.0

        # 3-5: accel / brake / clutch
        accel = float(f.get("accel", 0)) / 255.0
        brake = float(f.get("brake", 0)) / 255.0
        clutch = float(f.get("clutch", 0)) / 255.0

        # 6: speed_norm (clipped at 1.2 so values >120 m/s = 432 km/h stay bounded)
        speed_ms = float(f.get("speed", 0.0))
        speed_norm = min(max(speed_ms / SPEED_DIVISOR, 0.0), 1.2)

        # 7-9: gear features
        raw_gear = int(f.get("gear", 0))
        is_shifting = 1.0 if raw_gear == GEAR_SHIFTING_TRANSIENT else 0.0
        if raw_gear == GEAR_SHIFTING_TRANSIENT:
            effective_gear = self._last_gear_stable if self._last_gear_stable is not None else 0
        else:
            effective_gear = raw_gear
            if raw_gear > 0:
                # Detect shift completion against last stable gear (excluding transient)
                if self._last_gear_stable is not None and raw_gear != self._last_gear_stable:
                    if raw_gear > self._last_gear_stable:
                        self._last_upshift_ms = ts_ms
                    else:
                        self._last_downshift_ms = ts_ms
                self._last_gear_stable = raw_gear
                if raw_gear > self.state.observed_max_gear:
                    self.state.observed_max_gear = raw_gear

        gear_index_norm = max(effective_gear, 0) / GEAR_INDEX_DIVISOR
        gears_remaining = max(0, self.state.observed_max_gear - max(effective_gear, 0))
        gears_remaining_up = gears_remaining / GEARS_REMAINING_DIVISOR

        # 10-11: torque / power scaled
        torque_scaled = float(f.get("torque", 0.0)) / TORQUE_DIVISOR
        power_scaled = float(f.get("power", 0.0)) / POWER_DIVISOR

        # 12-13: saturating time-since-last-shift
        tsl_up = self._saturating_tsl(ts_ms, self._last_upshift_ms)
        tsl_down = self._saturating_tsl(ts_ms, self._last_downshift_ms)

        # Torque curve sampling: only at high throttle, only when not shifting
        if accel > 0.9 and is_shifting == 0.0 and effective_gear >= 1:
            self.state.torque_curve_push(rpm, float(f.get("torque", 0.0)))
            # Track the highest RPM the engine actually reaches at WOT --
            # this is the de-facto rev limiter. FH6's engine_max_rpm field
            # reports the headline redline but the ECU clamps lower
            # (typically 0.88-0.92 of engine_max_rpm). Without this the
            # rpm/max_rpm fraction never reaches the heuristic up_target threshold.
            if rpm > self.state.observed_rev_limit_rpm:
                self.state.observed_rev_limit_rpm = rpm

        # Free-rev calibration: accel + clutch -> drivetrain disengaged,
        # engine pulls straight to the ECU limit. A 5-second free-rev
        # ritual once per car nails down the rev limit definitively;
        # this reading is accepted regardless of the trust floor in
        # effective_rev_limit_rpm.
        if accel > 0.9 and clutch > 0.5 and rpm > 0:
            if rpm > self.state.observed_rev_limit_rpm:
                self.state.observed_rev_limit_rpm = rpm
            self.state.rev_limit_verified = True

        # Per-gear RPM/speed ratio: track steady-state RPM-per-m/s in
        # each real gear. Only sample when the drivetrain is firmly
        # engaged (no shift transient, real gear, meaningful forward
        # speed) and the clutch is released (no slip), so the ratio
        # reflects the actual transmission gearing.
        if (is_shifting == 0.0 and effective_gear >= 1
                and effective_gear <= 10
                and speed_ms > 5.0
                and clutch < 0.1
                and rpm > 0):
            ratio = rpm / speed_ms
            prev = self.state.rpm_per_speed.get(effective_gear, 0.0)
            if prev <= 0:
                self.state.rpm_per_speed[effective_gear] = ratio
            else:
                # EMA with alpha=0.05 -- ~20-tick effective window.
                # Slow enough to ignore single-tick noise, fast enough
                # to converge in a second of straight driving.
                self.state.rpm_per_speed[effective_gear] = (
                    0.95 * prev + 0.05 * ratio
                )

        # ---- gear_delta_from_optimal + rpm_consistency -----------------
        # Target = peak power RPM (built from torque-curve binning;
        # falls back to 0.85 * engine_max_rpm cold). Reads from the
        # car's verified rev limit; returns 0 (=optimal/unknown) when
        # cold-start / sparse data.
        target_peak = (
            self.state.peak_power_rpm_estimate
            or (0.85 * self.state.engine_max_rpm if self.state.engine_max_rpm > 0 else 0.0)
        )
        rev_lim_now = effective_rev_limit_rpm(self.state) or self.state.engine_max_rpm
        top_gear_now = max(self.state.observed_max_gear, 1)
        optimal = _optimal_gear_at_speed(
            speed_ms=float(speed_ms),
            target_rpm=float(target_peak),
            rpm_per_speed=self.state.rpm_per_speed,
            rev_limit_rpm=float(rev_lim_now),
            top_gear=int(top_gear_now),
        )
        if optimal > 0 and effective_gear >= 1:
            # Divide by 4 to keep most of the signal in [-1, +1]; cars
            # rarely have more than 4 gears between current and optimal.
            gear_delta_from_optimal = max(-1.0, min(1.0, (effective_gear - optimal) / 4.0))
        else:
            gear_delta_from_optimal = 0.0

        # rpm_consistency: rpm / expected_steady_rpm[current_gear] - 1
        # Clamped to [-1, +1]. ~0 -> steady state; > 0 -> clutch slip /
        # over-rev transient (post-DOWN bounce, clutch-blip free-rev);
        # < 0 -> post-UP RPM settling. Zero when no ratio data yet.
        expected_steady_rpm = 0.0
        if effective_gear >= 1 and speed_ms > 5.0:
            r = self.state.rpm_per_speed.get(effective_gear, 0.0)
            if r > 0:
                expected_steady_rpm = r * speed_ms
        if expected_steady_rpm > 0 and rpm > 0:
            rpm_consistency = max(-1.0, min(1.0, (rpm / expected_steady_rpm) - 1.0))
        else:
            rpm_consistency = 0.0

        return np.asarray([
            rpm_norm,
            drpm,
            accel,
            brake,
            clutch,
            speed_norm,
            gear_index_norm,
            gears_remaining_up,
            is_shifting,
            torque_scaled,
            power_scaled,
            tsl_up,
            tsl_down,
            gear_delta_from_optimal,
            rpm_consistency,
        ], dtype=np.float32)

    @staticmethod
    def _saturating_tsl(now_ms: int, last_ms: int | None) -> float:
        if last_ms is None:
            return 1.0  # never happened == fully saturated
        delta = max(0, now_ms - last_ms)
        return min(delta, TSL_CAP_MS) / TSL_CAP_MS


# ---------------------------------------------------------------------------
# Car conditioning vector
# ---------------------------------------------------------------------------

def car_conditioning_scalars(state: CarState) -> np.ndarray:
    """Continuous part of the car conditioning vector (5 floats).

    Categorical ids (drivetrain, class, ordinal->embedding row) are handled
    by the model's embedding tables -- not returned here.
    """
    max_rpm_norm = state.engine_max_rpm / 12000.0
    idle_rpm_norm = state.engine_idle_rpm / 2000.0
    pi_norm = state.car_performance_index / 1000.0
    num_cyl_norm = state.num_cylinders / 16.0
    peak_power_rpm_norm = state.peak_power_rpm_estimate / 12000.0
    return np.asarray([
        max_rpm_norm, idle_rpm_norm, pi_norm, num_cyl_norm, peak_power_rpm_norm,
    ], dtype=np.float32)


def effective_rev_limit_rpm(state: CarState) -> float:
    """Return the verified ECU rev limit for this car, or 0 if uncalibrated.

    A 0 return means the rev limit for this car has not yet been
    established. Callers MUST handle this case explicitly:
      - the heuristic returns ACTION_HOLD (no shift proposals until calibrated)
      - reward's over_rev / pseudo-event logic skips
      - inference safety floor skips its over-rev check

    No fallback to FH6's engine_max_rpm: the headline redline is
    unreliable (many ECUs clamp 8-12% lower), and producing heuristic
    labels against an unreachable threshold teaches the model to never
    upshift. The only acceptable rev-limit source is a free-rev
    calibration (clutch + accel), captured via FeatureBuilder.update +
    per_car_state.update_tick when `rev_limit_verified` becomes True.
    """
    if state.rev_limit_verified and state.observed_rev_limit_rpm > 0:
        return state.observed_rev_limit_rpm
    return 0.0


def populate_car_state_from_tick(state: CarState, tick: TickRecord) -> None:
    """Refresh per-car constants from telemetry (called on every tick)."""
    f = tick.fields
    if state.engine_max_rpm == 0.0:
        state.engine_max_rpm = float(f.get("engine_max_rpm", 0.0))
    if state.engine_idle_rpm == 0.0:
        state.engine_idle_rpm = float(f.get("engine_idle_rpm", 0.0))
    state.drivetrain_type = int(f.get("drivetrain_type", state.drivetrain_type))
    state.num_cylinders = int(f.get("num_cylinders", state.num_cylinders))
    state.car_class = int(f.get("car_class", state.car_class))
    state.car_performance_index = int(f.get("car_performance_index", state.car_performance_index))


# ---------------------------------------------------------------------------
# Shift event detection + quality
# ---------------------------------------------------------------------------

NULL_CAR_ROW = 0  # mirrors model.OrdinalTable.NULL_ROW

@dataclass
class ShiftEvent:
    direction: str            # "up" or "down"
    t_start_idx: int          # index in tick list where gear==11 begins
    t_end_idx: int            # first index where gear == gear_post
    gear_pre: int
    gear_post: int
    shift_duration_ms: int
    quality: float = 0.0
    components: dict = field(default_factory=dict)


def detect_shift_events(ticks: list[TickRecord]) -> list[ShiftEvent]:
    """Find shift events in a tick history.

    A shift is a transition `gear_pre -> 11 (transient) -> gear_post` with
    gear_pre != gear_post. Also detects direct gear_pre -> gear_post when no
    transient was observed (low-rate stream may miss it).
    """
    events: list[ShiftEvent] = []
    n = len(ticks)
    i = 0
    last_stable = None
    last_stable_idx = 0
    while i < n:
        g = int(ticks[i].fields.get("gear", 0))
        if g <= 0 or g == GEAR_SHIFTING_TRANSIENT:
            i += 1
            continue
        if last_stable is None:
            last_stable = g
            last_stable_idx = i
            i += 1
            continue
        if g != last_stable:
            # Find the start of the transient (first gear==11 between last_stable_idx and i)
            t_start = last_stable_idx + 1
            while t_start < i and int(ticks[t_start].fields.get("gear", 0)) != GEAR_SHIFTING_TRANSIENT:
                t_start += 1
            if t_start == i:
                t_start = i  # no transient observed; instantaneous transition
            t_start_ms = int(ticks[t_start].fields.get("timestamp_ms", 0))
            t_end_ms = int(ticks[i].fields.get("timestamp_ms", 0))
            events.append(ShiftEvent(
                direction="up" if g > last_stable else "down",
                t_start_idx=t_start,
                t_end_idx=i,
                gear_pre=last_stable,
                gear_post=g,
                shift_duration_ms=max(0, t_end_ms - t_start_ms),
            ))
            last_stable = g
            last_stable_idx = i
        i += 1
    return events


@dataclass
class QualityWeights:
    w_landing: float = 0.40
    w_overrev: float = 0.30
    w_smooth: float = 0.15
    w_recover: float = 0.15
    peak_dT_dt_harsh: float = 200.0
    landing_sigma_frac: float = 0.12
    recover_seconds_max: float = 2.0


def score_event(event: ShiftEvent, ticks: list[TickRecord], state: CarState,
                weights: QualityWeights) -> None:
    """Fill event.quality and event.components from telemetry windows."""
    n = len(ticks)
    if state.peak_power_rpm_estimate <= 0 or state.engine_max_rpm <= 0:
        # not enough information to score; leave quality at 0
        return

    pre_idx = max(0, event.t_start_idx - 5)
    post_end = min(n, event.t_end_idx + 30)

    def _rpm(j: int) -> float:
        return float(ticks[j].fields.get("current_engine_rpm", 0.0))

    # 1. landing_score
    landing_idx = min(n - 1, event.t_end_idx + 5)
    rpm_post = _rpm(landing_idx)
    sigma = weights.landing_sigma_frac * state.engine_max_rpm
    z = (rpm_post - state.peak_power_rpm_estimate) / max(sigma, 1.0)
    landing_score = math.exp(-0.5 * z * z)

    # 2. no_over_rev
    rpms_window = [_rpm(j) for j in range(pre_idx, min(n, event.t_end_idx + 5))]
    if rpms_window and max(rpms_window) >= 0.98 * state.engine_max_rpm:
        no_over_rev = 0.0
    else:
        no_over_rev = 1.0

    # 3. smooth_engagement: peak |d_torque/dt| in the shift window
    peak_dt = 0.0
    for j in range(event.t_start_idx, min(n - 1, event.t_end_idx + 5)):
        t1 = float(ticks[j].fields.get("torque", 0.0))
        t2 = float(ticks[j + 1].fields.get("torque", 0.0))
        peak_dt = max(peak_dt, abs(t2 - t1))
    smooth_engagement = 1.0 - min(peak_dt / max(weights.peak_dT_dt_harsh, 1.0), 1.0)

    # 4. time_to_recover (downshifts only; upshifts always 1.0)
    if event.direction == "down":
        speed_pre = float(ticks[pre_idx].fields.get("speed", 0.0))
        if speed_pre < 1e-3:
            time_to_recover = 1.0
        else:
            target = 0.98 * speed_pre
            t_start_ms = int(ticks[event.t_end_idx].fields.get("timestamp_ms", 0))
            t_recover_s = weights.recover_seconds_max
            for j in range(event.t_end_idx + 1, post_end):
                if float(ticks[j].fields.get("speed", 0.0)) >= target:
                    t_now_ms = int(ticks[j].fields.get("timestamp_ms", 0))
                    t_recover_s = (t_now_ms - t_start_ms) / 1000.0
                    break
            time_to_recover = 1.0 - min(t_recover_s / weights.recover_seconds_max, 1.0)
    else:
        time_to_recover = 1.0

    components = {
        "landing_score": landing_score,
        "no_over_rev": no_over_rev,
        "smooth_engagement": smooth_engagement,
        "time_to_recover": time_to_recover,
    }
    event.components = components
    event.quality = (
        weights.w_landing * landing_score
        + weights.w_overrev * no_over_rev
        + weights.w_smooth * smooth_engagement
        + weights.w_recover * time_to_recover
    )


# ---------------------------------------------------------------------------
# Policy-loss mask
# ---------------------------------------------------------------------------

def policy_loss_mask(ticks: Iterable[TickRecord]) -> np.ndarray:
    """1.0 where the tick is a valid policy decision point, 0.0 otherwise.

    Excludes:
      - gear == GEAR_SHIFTING_TRANSIENT (mid-shift; user did not decide)
      - gear <= 0 (reverse / neutral / menu)
    """
    out = []
    for t in ticks:
        g = int(t.fields.get("gear", 0))
        ok = (g >= 1) and (g != GEAR_SHIFTING_TRANSIENT)
        out.append(1.0 if ok else 0.0)
    return np.asarray(out, dtype=np.float32)
