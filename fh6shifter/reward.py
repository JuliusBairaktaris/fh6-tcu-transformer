"""Per-shift telemetry-transient reward for online RL.

Pure function: given a window of ticks around a shift (or a HOLD-at-redline
synthetic event), compute admissibility and the 7-component reward.

Design rationale (see docs/RL.md when written):

  * Shift events arrive at ~60-120/hr. The reward must be derivable from the
    transient alone -- no lap times, no human labels, no curation.
  * HOLD-at-redline pseudo-events make HOLD have downside risk; without them,
    the degenerate policy "never shift" trivially scores zero and is optimal.
  * All weights/thresholds live in `runtime.json.rl.reward`, so retuning
    is a JSON edit + restart away -- no retraining.
  * The throttle gate kills events where the driver lifted off; shift
    quality through a coast is not measurable.

Inputs: a `ShiftWindow` dataclass with parallel arrays (one entry per tick
in the window). The window is built either offline from a parquet log or
online from the live inference ring buffer. The reward module does not do
the building -- callers feed it pre-assembled windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RewardConfig:
    """Mirrors runtime.json.rl.reward. Build via .from_runtime(cfg)."""
    throttle_gate_min: float = 0.70
    throttle_gate_max_below_min_fraction: float = 0.30
    tick_hitch_ms: int = 25
    window_pre_ticks: int = 5
    window_post_ticks: int = 60
    post_shift_settle_ticks: int = 32
    pseudo_event_redline_pct: float = 0.97
    pseudo_event_min_dt_ticks: int = 16

    # Component weights and thresholds
    base: float = 0.5
    speed_dip_coef: float = -10.0
    speed_dip_cap: float = 0.10
    recovery_coef: float = -1.0
    recovery_target_pct: float = 0.95
    recovery_cap_ticks: int = 32
    # Two-signal over_rev penalty:
    #   A) overshoot: rpm_max in the window > over_rev_overshoot_pct *
    #      rev_limit (engine past the fuel-cut zone). Penalty scales
    #      with how far past. Catches catastrophic downshifts.
    #   B) bouncing / sustained: count of ticks with rpm >=
    #      over_rev_bounce_pct * rev_limit. Up to bounce_grace ticks
    #      allowed (one clean late-shift brushing the limiter). Above
    #      grace, scales linearly. Catches needle-bouncing AND
    #      stuck-at-redline holds.
    # Zero for clean shifts; only fires when the engine actually
    # misbehaves.
    over_rev_coef: float = -50.0
    over_rev_overshoot_pct: float = 1.02
    over_rev_bounce_coef: float = -10.0
    over_rev_bounce_pct: float = 0.97
    over_rev_bounce_grace_ticks: int = 8
    # Read by the offline replay tooling for display; the live formula
    # above does not consult it.
    over_rev_threshold_pct: float = 0.97
    under_rev_up_coef: float = -5.0
    under_rev_target_peakpower_pct: float = 0.65
    under_rev_target_maxrpm_fallback_pct: float = 0.55
    # driveline_shock: range(torque) = max(torque) - min(torque) over the
    # 16-tick post-shift window. Threshold is Nm of TOTAL SWING. Less
    # noise-sensitive than peak-of-diffs because random one-tick blips
    # don't pump the range; only sustained big swings do.
    driveline_shock_coef: float = -2.0
    driveline_shock_threshold: float = 800.0
    # v2 parquet schema: when accel_z is present in the post-shift
    # window, driveline_shock prefers range(accel_z) over range(torque)
    # -- direct body-frame jerk instead of indirect torque telemetry.
    # Threshold is m/s^2 of total swing. Default 30 is a starting
    # estimate; recalibrate from logged data once we have v2 logs.
    driveline_shock_accel_threshold: float = 30.0
    shift_lag_coef: float = -2.0
    shift_lag_min_dt_s: float = 1.0
    # downshift_landing: band-shaped positive signal for downshifts that
    # set up corner exit. Reward is maximized at band_low * peak_power_rpm,
    # decays linearly to 0 at band_high * peak_power_rpm, becomes a linear
    # penalty outside the band. Brake-gated: when no pre-window brake
    # input the weight is dampened so the model doesn't get rewarded for
    # pointless mid-straight downshifts.
    downshift_landing_coef: float = 3.0
    downshift_landing_band_low_pct: float = 0.65
    downshift_landing_band_high_pct: float = 1.10
    downshift_landing_brake_gate_threshold: float = 0.20
    downshift_landing_brake_gate_dampened_weight: float = 0.30
    # Either brake-mode (pre-shift max brake > brake_gate_threshold) OR
    # kickdown-mode (pre-shift max throttle > kickdown_throttle_gate)
    # satisfies the intent gate and gives full weight; neither -> the
    # dampened weight above.
    downshift_landing_kickdown_throttle_gate: float = 0.70
    # Penalty for sustained gear-vs-optimal mismatch. Fires as a pseudo
    # event when the model held a non-optimal gear for >=
    # ``wrong_gear_hold_min_ticks`` consecutive ticks at meaningful
    # throttle. Magnitude = ``coef * |current_gear - optimal_gear|``.
    wrong_gear_hold_coef: float = -1.0
    wrong_gear_hold_min_ticks: int = 30      # ~480 ms sustained mismatch
    wrong_gear_hold_throttle_gate: float = 0.30

    # Per-shift bonus when the shift step moves the gear CLOSER to
    # ``_optimal_gear_at_speed``. Clipped at 0. Silent when
    # ``rpm_per_speed`` is empty (cold start).
    gear_match_bonus_coef: float = 1.0

    # Causal proximity reward for downshifts: did the downshift actually
    # accelerate the car? Average d(speed)/dt over a window BEFORE the
    # shift vs AFTER, rewards positive deltas only. Clipped at 0 so
    # brake-into-corner downshifts (which naturally lose speed) aren't
    # penalized here -- downshift_landing's brake-mode covers them.
    downshift_acceleration_gain_coef: float = 4.0
    downshift_acceleration_gain_pre_ticks: int = 16
    downshift_acceleration_gain_post_ticks: int = 16
    # Cap on accel delta in m/s^2; anything above is clipped to 1.0
    # normalized. Prevents one freak event from dominating the batch.
    downshift_acceleration_gain_cap_ms2: float = 5.0

    # Positive reward for UP shifts scaling with pre-shift RPM proximity
    # to the verified rev limit. Below ``floor_pct`` -> 0; above ->
    # linear to ``coef`` at the limit. Peak reward at the limiter; the
    # over_rev penalty naturally caps the net contribution if the shift
    # overshoots.
    upshift_rpm_proximity_coef: float = 2.0
    upshift_rpm_proximity_floor_pct: float = 0.65

    # Pseudo-event-only penalty: WOT + RPM near redline + speed NOT
    # increasing over a 32-tick window = the model should have shifted
    # up and didn't. Sharpens over_rev for the "missed upshift" case.
    missed_upshift_coef: float = -3.0
    missed_upshift_throttle_min: float = 0.85
    missed_upshift_rpm_pct: float = 0.92
    missed_upshift_speed_delta_min: float = 0.5   # m/s over the window
    missed_upshift_window_ticks: int = 32         # ~512 ms at 62.5 Hz

    @classmethod
    def from_runtime(cls, runtime_cfg: dict) -> "RewardConfig":
        rl = (runtime_cfg or {}).get("rl") or {}
        reward = rl.get("reward") or {}
        weights = reward.get("weights") or {}
        kwargs: dict = {}
        # Top-level reward keys
        for k in (
            "throttle_gate_min", "throttle_gate_max_below_min_fraction",
            "tick_hitch_ms", "window_pre_ticks", "window_post_ticks",
            "post_shift_settle_ticks", "pseudo_event_redline_pct",
            "pseudo_event_min_dt_ticks",
        ):
            if k in reward:
                kwargs[k] = type(getattr(cls, k))(reward[k])
        # Nested weight keys (flattened onto the dataclass)
        for k in (
            "base", "speed_dip_coef", "speed_dip_cap", "recovery_coef",
            "recovery_target_pct", "recovery_cap_ticks", "over_rev_coef",
            "over_rev_threshold_pct",
            "over_rev_overshoot_pct",
            "over_rev_bounce_coef",
            "over_rev_bounce_pct",
            "over_rev_bounce_grace_ticks",
            "under_rev_up_coef",
            "under_rev_target_peakpower_pct",
            "under_rev_target_maxrpm_fallback_pct",
            "driveline_shock_coef", "driveline_shock_threshold",
            "driveline_shock_accel_threshold",
            "shift_lag_coef", "shift_lag_min_dt_s",
            "downshift_landing_coef",
            "downshift_landing_band_low_pct", "downshift_landing_band_high_pct",
            "downshift_landing_brake_gate_threshold",
            "downshift_landing_brake_gate_dampened_weight",
            "downshift_landing_kickdown_throttle_gate",
            "gear_match_bonus_coef",
            "wrong_gear_hold_coef",
            "wrong_gear_hold_min_ticks",
            "wrong_gear_hold_throttle_gate",
            "downshift_acceleration_gain_coef",
            "downshift_acceleration_gain_pre_ticks",
            "downshift_acceleration_gain_post_ticks",
            "downshift_acceleration_gain_cap_ms2",
            "upshift_rpm_proximity_coef",
            "upshift_rpm_proximity_floor_pct",
            "missed_upshift_coef",
            "missed_upshift_throttle_min",
            "missed_upshift_rpm_pct",
            "missed_upshift_speed_delta_min",
            "missed_upshift_window_ticks",
        ):
            if k in weights:
                kwargs[k] = type(getattr(cls, k))(weights[k])
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Window dataclass
# ---------------------------------------------------------------------------

@dataclass
class ShiftWindow:
    """One window of ticks around a candidate event.

    All arrays must have the same length T (the window length). `shift_idx`
    is the index within the window where the event was detected (for real
    shifts: first tick with gear==11; for pseudo events: the tick that
    crossed the redline threshold).

    For pseudo (HOLD-at-redline) events:
      - direction is None
      - pseudo is True
      - only the over_rev component fires; all others are zero (the policy
        was HOLD, so no speed dip / recovery / shock to measure)
    """
    # Parallel arrays, one entry per tick
    rpm: np.ndarray           # engine RPM
    speed_ms: np.ndarray      # m/s
    throttle: np.ndarray      # 0..1 (already normalized from raw 0..255)
    brake: np.ndarray         # 0..1 (already normalized from raw 0..255)
    gear: np.ndarray          # int 0..11 (11 = transient)
    timestamp_ms: np.ndarray  # uint32 wraps at ~49 days; treat as int
    torque: np.ndarray        # Nm
    is_race_on: np.ndarray    # 0/1

    # Event metadata
    shift_idx: int
    engine_max_rpm: float
    peak_power_rpm: float     # 0 means unknown -> use max_rpm fallback
    direction: Literal["up", "down"] | None
    pseudo: bool = False
    last_shift_dt_s: float = float("inf")  # seconds since previous shift
    # Empirical rev limiter (max RPM observed under WOT). 0 means
    # uncalibrated -> fall back to engine_max_rpm. Without this, the
    # over_rev component never fires on cars whose ECU clamps below
    # FH6's reported engine_max_rpm.
    engine_rev_limit_rpm: float = 0.0
    # Body-frame vertical acceleration (m/s^2). v2 parquet schema only;
    # v1 readers should pass an all-NaN array of the same length as
    # `rpm`. When finite values are present in the post-shift window,
    # driveline_shock prefers range(accel_z) over range(torque) as a
    # more direct measure of car-frame jerk. Default factory keeps
    # existing ShiftWindow constructions backward-compatible.
    accel_z: np.ndarray | None = None
    # Per-gear empirical RPM/(m/s) ratios (mirror of
    # CarState.rpm_per_speed). Used by the gear_match_bonus reward to
    # compute the optimal gear at current speed. Empty dict / None ->
    # gear_match_bonus is silent (cold start, no ratios learned yet).
    rpm_per_speed: dict[int, float] | None = None
    # Top gear observed for this car. Required alongside rpm_per_speed
    # to compute optimal_gear. Defaults to 0 -> gear_match_bonus silent.
    top_gear: int = 0

    def __post_init__(self) -> None:
        n = len(self.rpm)
        for name in ("speed_ms", "throttle", "brake", "gear", "timestamp_ms",
                     "torque", "is_race_on"):
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"ShiftWindow.{name} length {len(getattr(self, name))} != rpm length {n}"
                )
        if not (0 <= self.shift_idx < n):
            raise ValueError(f"shift_idx {self.shift_idx} out of range [0, {n})")
        if self.accel_z is None:
            # v1 fallback -- treat as missing throughout the window.
            self.accel_z = np.full(n, np.nan, dtype=np.float32)
        elif len(self.accel_z) != n:
            raise ValueError(
                f"ShiftWindow.accel_z length {len(self.accel_z)} != rpm length {n}"
            )


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RewardResult:
    """Per-event reward output.

    `admitted=False` means the event failed the admissibility gate (driver
    lifted off / tick hitch / window clipped too short / race ended). The
    caller must discard these from the replay buffer.

    `components` is keyed by component name (base, speed_dip, recovery,
    over_rev, under_rev_up, driveline_shock, shift_lag) with the *signed*
    contribution to the total. The dashboard renders these as a stacked
    bar chart so you can see which component is driving each shift's score.
    """
    admitted: bool
    reason: str                       # "ok" or rejection reason
    total: float                      # sum of components
    components: dict                  # name -> float (signed contribution)
    pseudo: bool                      # True for HOLD-at-redline pseudo events
    diagnostics: dict = field(default_factory=dict)
    """Free-form internal numbers useful for dashboard panels and tests:
    rpm_max_window, speed_v0, speed_v_min, recovery_ticks, peak_dT_dt,
    rpm_post_settled, etc. Not used by training."""


# ---------------------------------------------------------------------------
# Admissibility
# ---------------------------------------------------------------------------

def _admissibility(w: ShiftWindow, cfg: RewardConfig) -> tuple[bool, str]:
    """Apply the throttle gate and window-integrity checks."""
    n = len(w.rpm)
    post_lo = w.shift_idx
    post_hi = min(n, post_lo + cfg.window_post_ticks)
    post_len = post_hi - post_lo

    if post_len < cfg.post_shift_settle_ticks // 2:
        # Window clipped too short (next shift came too fast, or end of log)
        return False, "window_too_short"

    # Race must stay live throughout the window
    if int(w.is_race_on[post_lo:post_hi].min()) == 0:
        return False, "race_ended_in_window"

    # Tick hitch: any gap > tick_hitch_ms between consecutive ticks
    ts = np.asarray(w.timestamp_ms, dtype=np.int64)
    if len(ts) >= 2:
        dts = np.diff(ts[post_lo:post_hi])
        # Some FH6 logs wrap timestamp_ms or have small gaps; guard with abs
        if dts.size > 0 and int(np.abs(dts).max()) > cfg.tick_hitch_ms:
            return False, "tick_hitch"

    # Throttle gate -- driver must stay on throttle through the transient.
    # Pseudo events (HOLD-at-redline) ALSO require throttle commitment;
    # a redline crest under closed throttle is meaningless.
    thr = np.asarray(w.throttle[post_lo:post_hi], dtype=np.float32)
    if thr.size == 0:
        return False, "empty_window"
    below = (thr < cfg.throttle_gate_min).mean()
    if below > cfg.throttle_gate_max_below_min_fraction:
        return False, "throttle_gate"

    return True, "ok"


# ---------------------------------------------------------------------------
# Component computations
# ---------------------------------------------------------------------------

def _component_over_rev(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Two-signal over_rev penalty.

    Requires a verified rev limit -- with no calibration the rpm
    thresholds are meaningless. Zero output when uncalibrated.

    Signal A (overshoot): `rpm_max > over_rev_overshoot_pct * rev_lim`
    means the engine spun past the fuel-cut zone. Scales linearly with
    the excess. Catches catastrophic downshifts.

    Signal B (bouncing / sustained): count of ticks where `rpm >=
    over_rev_bounce_pct * rev_lim`. First `bounce_grace_ticks` are free
    (one clean late-shift brushes the limiter without penalty); above
    that, scales linearly to a cap of 1.0 when the entire window is
    at the limiter. Captures both needle-bouncing on the limiter AND
    stuck-at-redline holds.

    A clean late-shift produces zero penalty: rpm_max stays below
    `1.02 * rev_lim`, and only a handful of ticks sit above 0.97.
    """
    if w.engine_rev_limit_rpm <= 0:
        return 0.0, {
            "rpm_max_window": 0.0,
            "over_rev_overshoot_excess": 0.0,
            "over_rev_bounce_ticks": 0,
            "over_rev_bounce_severity": 0.0,
            "rev_limit_used": 0.0,
        }
    rev_lim = w.engine_rev_limit_rpm
    lo = max(0, w.shift_idx - cfg.window_pre_ticks)
    hi = min(len(w.rpm), w.shift_idx + cfg.window_post_ticks)
    if hi - lo < 2:
        return 0.0, {
            "rpm_max_window": 0.0,
            "over_rev_overshoot_excess": 0.0,
            "over_rev_bounce_ticks": 0,
            "over_rev_bounce_severity": 0.0,
            "rev_limit_used": rev_lim,
        }
    rpm_window = np.asarray(w.rpm[lo:hi], dtype=np.float32)

    # Signal A: overshoot
    rpm_max = float(np.max(rpm_window))
    overshoot_thresh = cfg.over_rev_overshoot_pct * rev_lim
    overshoot_excess = max(0.0, (rpm_max - overshoot_thresh) / rev_lim)
    overshoot_penalty = cfg.over_rev_coef * overshoot_excess

    # Signal B: bouncing / sustained
    bounce_thresh = cfg.over_rev_bounce_pct * rev_lim
    bounce_ticks = int(np.sum(rpm_window >= bounce_thresh))
    grace = int(cfg.over_rev_bounce_grace_ticks)
    denom = max(1, len(rpm_window) - grace)
    bounce_severity = min(1.0, max(0, bounce_ticks - grace) / denom)
    bounce_penalty = cfg.over_rev_bounce_coef * bounce_severity

    contribution = overshoot_penalty + bounce_penalty
    return contribution, {
        "rpm_max_window": rpm_max,
        "over_rev_overshoot_excess": overshoot_excess,
        "over_rev_bounce_ticks": bounce_ticks,
        "over_rev_bounce_severity": bounce_severity,
        "rev_limit_used": rev_lim,
    }


def _component_speed_dip(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Penalty proportional to fractional speed loss during the transient.

    Skipped for pseudo events (no shift happened, no transient to measure).
    """
    if w.pseudo:
        return 0.0, {"speed_v0": 0.0, "speed_v_min": 0.0, "speed_dip_frac": 0.0}
    v0 = float(w.speed_ms[w.shift_idx])
    if v0 < 1e-3:
        return 0.0, {"speed_v0": v0, "speed_v_min": v0, "speed_dip_frac": 0.0}
    hi = min(len(w.speed_ms), w.shift_idx + cfg.post_shift_settle_ticks)
    v_min = float(np.min(w.speed_ms[w.shift_idx:hi]))
    dip = max(0.0, (v0 - v_min) / v0)
    dip_clipped = min(dip, cfg.speed_dip_cap)
    return (cfg.speed_dip_coef * dip_clipped,
            {"speed_v0": v0, "speed_v_min": v_min, "speed_dip_frac": dip})


def _component_recovery(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Penalty proportional to time-to-recover speed after the dip.

    Upshifts only; downshifts intentionally cost speed and recovery isn't
    meaningful for HOLD pseudo-events.
    """
    if w.pseudo or w.direction != "up":
        return 0.0, {"recovery_ticks": 0}
    v0 = float(w.speed_ms[w.shift_idx])
    if v0 < 1e-3:
        return 0.0, {"recovery_ticks": 0}
    target = cfg.recovery_target_pct * v0
    # Find the dip first (no point counting recovery if we never dipped)
    hi = min(len(w.speed_ms), w.shift_idx + cfg.window_post_ticks)
    seg = w.speed_ms[w.shift_idx:hi]
    if len(seg) == 0:
        return 0.0, {"recovery_ticks": 0}
    v_min_idx_rel = int(np.argmin(seg))
    if seg[v_min_idx_rel] >= target:
        return 0.0, {"recovery_ticks": 0}  # never dipped below target
    # Count ticks from min back to >= target
    recovery_ticks = cfg.recovery_cap_ticks  # default: never recovered within window
    for k in range(v_min_idx_rel + 1, len(seg)):
        if seg[k] >= target:
            recovery_ticks = k - v_min_idx_rel
            break
    recovery_ticks = min(recovery_ticks, cfg.recovery_cap_ticks)
    return (cfg.recovery_coef * (recovery_ticks / cfg.recovery_cap_ticks),
            {"recovery_ticks": recovery_ticks})


def _component_under_rev_up(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """For upshifts only: penalty if post-shift settled RPM is below the
    power band target.

    Targets the "shift into 7th at 4744 rpm" failure mode: an upshift
    that lands well below the power band, killing acceleration.
    """
    if w.pseudo or w.direction != "up":
        return 0.0, {"rpm_post_settled": 0.0, "under_rev_target": 0.0}
    if w.peak_power_rpm > 0:
        target_rpm = cfg.under_rev_target_peakpower_pct * w.peak_power_rpm
    elif w.engine_max_rpm > 0:
        target_rpm = cfg.under_rev_target_maxrpm_fallback_pct * w.engine_max_rpm
    else:
        return 0.0, {"rpm_post_settled": 0.0, "under_rev_target": 0.0}
    # "Settled" RPM = mean of the last 16 ticks of the settle window
    settle_start = w.shift_idx + max(0, cfg.post_shift_settle_ticks - 16)
    settle_end = min(len(w.rpm), w.shift_idx + cfg.post_shift_settle_ticks)
    if settle_end <= settle_start:
        return 0.0, {"rpm_post_settled": 0.0, "under_rev_target": target_rpm}
    rpm_post = float(np.mean(w.rpm[settle_start:settle_end]))
    deficit = max(0.0, (target_rpm - rpm_post) / target_rpm) if target_rpm > 0 else 0.0
    # Cap at -2.0 contribution so a single catastrophic shift can't dominate
    contribution = cfg.under_rev_up_coef * deficit
    contribution = max(contribution, -2.0)
    return contribution, {"rpm_post_settled": rpm_post,
                          "under_rev_target": target_rpm,
                          "under_rev_deficit": deficit}


def _component_driveline_shock(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Penalty proportional to the body-frame jerk over the 16-tick
    post-shift window.

    Signal preference (v2 parquet schema onward):
      * accel_z range (max - min) when finite values are present.
        Direct measure of car-frame vertical jerk -- engagement spikes
        show up here independent of torque telemetry noise.
      * torque range as fallback when accel_z is missing (v1 logs) or
        entirely NaN.

    Both paths use total swing (range) rather than instantaneous
    derivative -- a single one-tick blip doesn't pump the score.

    Thresholds:
      * cfg.driveline_shock_accel_threshold (m/s^2) when accel_z path
      * cfg.driveline_shock_threshold (Nm) when torque fallback path

    Real shifts only -- HOLD pseudo events have no engagement transient.
    """
    if w.pseudo:
        return 0.0, {"shock_signal": "none", "torque_range": 0.0,
                     "accel_z_range": 0.0}
    lo = w.shift_idx
    hi_t = min(len(w.torque), lo + 16)
    if hi_t - lo < 2:
        return 0.0, {"shock_signal": "none", "torque_range": 0.0,
                     "accel_z_range": 0.0}

    # Try accel_z first.
    if w.accel_z is not None:
        hi_a = min(len(w.accel_z), lo + 16)
        if hi_a - lo >= 2:
            seg_a = np.asarray(w.accel_z[lo:hi_a], dtype=np.float32)
            finite = np.isfinite(seg_a)
            # Require >= 8 finite samples; otherwise we don't trust the
            # accel_z path and fall back to torque.
            if int(finite.sum()) >= 8:
                vals = seg_a[finite]
                az_range = float(vals.max() - vals.min())
                thr = cfg.driveline_shock_accel_threshold
                if thr <= 0:
                    return 0.0, {"shock_signal": "accel_z",
                                 "accel_z_range": az_range,
                                 "torque_range": 0.0}
                severity = min(az_range / thr, 2.0)
                return cfg.driveline_shock_coef * severity, {
                    "shock_signal": "accel_z",
                    "accel_z_range": az_range,
                    "torque_range": 0.0,
                }

    # Torque fallback (v1 logs / accel_z all-NaN).
    seg_t = np.asarray(w.torque[lo:hi_t], dtype=np.float32)
    tq_range = float(seg_t.max() - seg_t.min())
    if cfg.driveline_shock_threshold <= 0:
        return 0.0, {"shock_signal": "torque", "torque_range": tq_range,
                     "accel_z_range": 0.0}
    severity = min(tq_range / cfg.driveline_shock_threshold, 2.0)
    return cfg.driveline_shock_coef * severity, {
        "shock_signal": "torque",
        "torque_range": tq_range,
        "accel_z_range": 0.0,
    }


def _component_downshift_landing(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Positive signal for downshifts that land in / near the power band.

    Shape: a tilted band over RPM at the settle point.
      - rpm < band_low:   linear penalty (under-rev'd the downshift)
      - band_low <= rpm <= band_high:  linear reward, peak at band_low,
                                       zero at band_high
      - rpm > band_high:  linear penalty (over-rev'd the downshift)

    Intent gate: full weight when EITHER brake-mode OR kickdown-mode
    intent is present. Otherwise dampened weight so the model doesn't
    farm reward by spam-downshifting between corners.
      - Brake-mode: pre-shift max brake > brake_gate_threshold
        (corner-entry downshift)
      - Kickdown-mode: pre-shift max smoothed throttle >
        kickdown_throttle_gate (overtake / mid-pull downshift)

    Downshifts only. Skipped on pseudo events.
    """
    if w.pseudo or w.direction != "down":
        return 0.0, {"downshift_rpm_post": 0.0, "downshift_band_weight": 0.0}
    if w.peak_power_rpm <= 0:
        # No power-band reference -> no signal
        return 0.0, {"downshift_rpm_post": 0.0, "downshift_band_weight": 0.0}
    band_low = cfg.downshift_landing_band_low_pct * w.peak_power_rpm
    band_high = cfg.downshift_landing_band_high_pct * w.peak_power_rpm
    band_width = max(band_high - band_low, 1.0)

    # Settled RPM = mean of the last 16 ticks of the settle window
    settle_start = w.shift_idx + max(0, cfg.post_shift_settle_ticks - 16)
    settle_end = min(len(w.rpm), w.shift_idx + cfg.post_shift_settle_ticks)
    if settle_end <= settle_start:
        return 0.0, {"downshift_rpm_post": 0.0, "downshift_band_weight": 0.0}
    rpm_post = float(np.mean(w.rpm[settle_start:settle_end]))

    # Shape
    if rpm_post < band_low:
        # Linear penalty: -1 at rpm=0, 0 at band_low.
        shape = -((band_low - rpm_post) / band_low)
        shape = max(shape, -1.0)
    elif rpm_post <= band_high:
        # Tilted positive: +1 at band_low, 0 at band_high.
        shape = 1.0 - (rpm_post - band_low) / band_width
    else:
        # Linear penalty: 0 at band_high, -1 at band_high + band_width
        # (i.e. mirrors the band width's worth of over-rev).
        shape = -((rpm_post - band_high) / band_width)
        shape = max(shape, -1.0)

    # Intent gate: brake-mode OR kickdown-mode -> full weight; neither
    # -> dampened. Look at the pre-shift window's max brake / max throttle.
    pre_lo = max(0, w.shift_idx - cfg.window_pre_ticks)
    pre_hi = max(pre_lo + 1, w.shift_idx)
    pre_brake_max = float(np.max(w.brake[pre_lo:pre_hi])) if pre_hi > pre_lo else 0.0
    pre_throttle_max = float(np.max(w.throttle[pre_lo:pre_hi])) if pre_hi > pre_lo else 0.0
    brake_intent = pre_brake_max > cfg.downshift_landing_brake_gate_threshold
    kickdown_intent = pre_throttle_max > cfg.downshift_landing_kickdown_throttle_gate
    if brake_intent or kickdown_intent:
        weight = 1.0
    else:
        weight = cfg.downshift_landing_brake_gate_dampened_weight

    return (cfg.downshift_landing_coef * shape * weight,
            {"downshift_rpm_post": rpm_post,
             "downshift_pre_throttle_max": pre_throttle_max,
             "downshift_intent_kickdown": kickdown_intent,
             "downshift_band_low": band_low,
             "downshift_band_high": band_high,
             "downshift_pre_brake_max": pre_brake_max,
             "downshift_band_weight": weight})


def _component_wrong_gear_hold(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Penalty for sustained wrong-gear-at-speed. Fires on pseudo
    events that the detector flagged via a sustained mismatch.

    Magnitude = ``coef × |current_gear - optimal_gear|`` measured at
    the event tick. Silent on real shifts (the upshift/downshift
    proximity + gear_match_bonus rewards already cover those), silent
    on cold start, silent when the current gear actually matches
    optimal (defensive).
    """
    from .features import _optimal_gear_at_speed
    if not w.pseudo or not w.rpm_per_speed or w.top_gear < 1:
        return 0.0, {"wrong_gear_hold_fired": False}
    idx = max(0, min(len(w.gear) - 1, w.shift_idx))
    current_gear = int(w.gear[idx])
    if current_gear < 1:
        return 0.0, {"wrong_gear_hold_fired": False}
    speed_ms = float(w.speed_ms[idx])
    if speed_ms < 5.0:
        return 0.0, {"wrong_gear_hold_fired": False}
    target_rpm = (
        w.peak_power_rpm
        or (0.85 * w.engine_max_rpm if w.engine_max_rpm > 0 else 0.0)
    )
    if target_rpm <= 0:
        return 0.0, {"wrong_gear_hold_fired": False}
    optimal = _optimal_gear_at_speed(
        speed_ms=speed_ms,
        target_rpm=target_rpm,
        rpm_per_speed=w.rpm_per_speed,
        rev_limit_rpm=w.engine_rev_limit_rpm or w.engine_max_rpm,
        top_gear=int(w.top_gear),
    )
    if optimal == 0 or current_gear == optimal:
        return 0.0, {
            "wrong_gear_hold_fired": False,
            "wrong_gear_optimal": optimal,
            "wrong_gear_current": current_gear,
        }
    delta = abs(current_gear - optimal)
    return cfg.wrong_gear_hold_coef * delta, {
        "wrong_gear_hold_fired": True,
        "wrong_gear_optimal": optimal,
        "wrong_gear_current": current_gear,
        "wrong_gear_delta": delta,
    }


def _component_gear_match_bonus(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Positive bonus when a shift step moves the gear CLOSER to the
    optimal gear at current speed. Clipped at 0 (shifts that move
    AWAY from optimal are not penalized here -- other components
    cover bad-outcome cases).

    Skipped for pseudo events. Skipped when the car's rpm_per_speed
    is empty (cold start) or top_gear is unset.
    """
    from .features import _optimal_gear_at_speed
    if w.pseudo or w.direction not in ("up", "down"):
        return 0.0, {"gear_match_fired": False}
    if not w.rpm_per_speed or w.top_gear < 1:
        return 0.0, {"gear_match_fired": False}
    # Use the tick immediately before the shift for the speed snapshot
    # (the shift transient itself isn't a meaningful speed sample).
    pre_idx = max(0, w.shift_idx - 1)
    speed_at_shift = float(w.speed_ms[pre_idx])
    if speed_at_shift < 5.0:
        return 0.0, {"gear_match_fired": False}
    pre_gear = int(w.gear[pre_idx])
    if pre_gear < 1:
        return 0.0, {"gear_match_fired": False}
    target_rpm = (
        w.peak_power_rpm
        or (0.85 * w.engine_max_rpm if w.engine_max_rpm > 0 else 0.0)
    )
    if target_rpm <= 0:
        return 0.0, {"gear_match_fired": False}
    optimal = _optimal_gear_at_speed(
        speed_ms=speed_at_shift,
        target_rpm=target_rpm,
        rpm_per_speed=w.rpm_per_speed,
        rev_limit_rpm=w.engine_rev_limit_rpm or w.engine_max_rpm,
        top_gear=int(w.top_gear),
    )
    if optimal == 0:
        return 0.0, {"gear_match_fired": False}
    post_gear = pre_gear + 1 if w.direction == "up" else pre_gear - 1
    gap_pre = abs(pre_gear - optimal)
    gap_post = abs(post_gear - optimal)
    gap_closed = max(0, gap_pre - gap_post)
    return cfg.gear_match_bonus_coef * gap_closed, {
        "gear_match_fired": gap_closed > 0,
        "gear_match_optimal_gear": optimal,
        "gear_match_pre_gear": pre_gear,
        "gear_match_post_gear": post_gear,
        "gear_match_gap_closed": gap_closed,
    }


def _component_downshift_acceleration_gain(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Positive proximity-style reward for downshifts that actually
    accelerate the car. d(speed)/dt computed over a window BEFORE
    the shift vs AFTER, normalized by ``cap_ms2``.

    Skipped for pseudo events (no shift fired) and UP shifts.
    Clipped at 0 below -- brake-into-corner downshifts naturally
    lose speed and shouldn't be penalized here (downshift_landing's
    brake-mode handles their reward separately).
    """
    if w.pseudo or w.direction != "down":
        return 0.0, {"downshift_accel_gain_fired": False}
    pre_n = int(cfg.downshift_acceleration_gain_pre_ticks)
    post_n = int(cfg.downshift_acceleration_gain_post_ticks)
    pre_lo = max(0, w.shift_idx - pre_n)
    pre_hi = w.shift_idx
    post_lo = w.shift_idx
    post_hi = min(len(w.speed_ms), w.shift_idx + post_n)
    if pre_hi - pre_lo < 4 or post_hi - post_lo < 4:
        return 0.0, {"downshift_accel_gain_fired": False}

    speed_pre = np.asarray(w.speed_ms[pre_lo:pre_hi], dtype=np.float32)
    speed_post = np.asarray(w.speed_ms[post_lo:post_hi], dtype=np.float32)
    ts_pre = np.asarray(w.timestamp_ms[pre_lo:pre_hi], dtype=np.float64)
    ts_post = np.asarray(w.timestamp_ms[post_lo:post_hi], dtype=np.float64)

    # Average acceleration = (last_speed - first_speed) / (last_t - first_t).
    # Use the window endpoints rather than a least-squares fit -- noise
    # in single-tick speed deltas is high; the endpoint diff is robust.
    dt_pre_s = max(1e-3, (ts_pre[-1] - ts_pre[0]) / 1000.0)
    dt_post_s = max(1e-3, (ts_post[-1] - ts_post[0]) / 1000.0)
    accel_pre = float((speed_pre[-1] - speed_pre[0]) / dt_pre_s)
    accel_post = float((speed_post[-1] - speed_post[0]) / dt_post_s)
    delta = accel_post - accel_pre

    cap = max(cfg.downshift_acceleration_gain_cap_ms2, 1e-3)
    normalized = max(0.0, min(1.0, delta / cap))
    contribution = cfg.downshift_acceleration_gain_coef * normalized
    return contribution, {
        "downshift_accel_gain_fired": True,
        "downshift_accel_pre_ms2": accel_pre,
        "downshift_accel_post_ms2": accel_post,
        "downshift_accel_delta_ms2": delta,
        "downshift_accel_gain_normalized": normalized,
    }


def _component_upshift_rpm_proximity(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Positive reward for real UP shifts based on pre-shift RPM
    proximity to the verified rev limit. Higher = better, peak at
    the limiter.

    Skipped for pseudo events (no shift fired) and DOWN shifts.
    Skipped when rev limit is uncalibrated (rev_limit_rpm <= 0) --
    we can't compute "fraction of rev limit" without it.
    """
    if w.pseudo or w.direction != "up":
        return 0.0, {"upshift_rpm_proximity_fired": False}
    if w.engine_rev_limit_rpm <= 0:
        return 0.0, {"upshift_rpm_proximity_fired": False}
    pre_lo = max(0, w.shift_idx - cfg.window_pre_ticks)
    pre_hi = max(pre_lo + 1, w.shift_idx)
    rpm_at_shift = float(np.max(w.rpm[pre_lo:pre_hi]))
    rpm_pct = rpm_at_shift / w.engine_rev_limit_rpm
    floor = cfg.upshift_rpm_proximity_floor_pct
    diag = {
        "upshift_rpm_at_shift": rpm_at_shift,
        "upshift_rpm_pct": rpm_pct,
        "upshift_rpm_proximity_fired": False,
    }
    if rpm_pct < floor:
        return 0.0, diag
    span = max(1.0 - floor, 1e-3)
    normalized = min((rpm_pct - floor) / span, 1.0)
    diag["upshift_rpm_proximity_fired"] = True
    diag["upshift_rpm_proximity_normalized"] = normalized
    return cfg.upshift_rpm_proximity_coef * normalized, diag


def _component_missed_upshift(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Sharpens the over_rev signal: WOT + RPM near redline + speed
    NOT increasing = the model should have shifted up and didn't.

    Pseudo events only. Real shifts have speed_dip / recovery / etc to
    measure shift quality; this penalty is for the model that chose
    HOLD when reality says UP.

    Conditions (all must hold over the post-shift window):
      * mean throttle >= cfg.missed_upshift_throttle_min
      * mean RPM >= cfg.missed_upshift_rpm_pct * rev_limit
      * speed delta over the window <= cfg.missed_upshift_speed_delta_min

    Severity scales 1.0 when speed went down or flat, 0..1 toward
    cfg.missed_upshift_speed_delta_min. Coef is negative.
    """
    if not w.pseudo or w.engine_rev_limit_rpm <= 0:
        return 0.0, {"missed_upshift_fired": False}
    lo = w.shift_idx
    hi = min(len(w.rpm), lo + int(cfg.missed_upshift_window_ticks))
    if hi - lo < 8:
        return 0.0, {"missed_upshift_fired": False}

    thr_seg = np.asarray(w.throttle[lo:hi], dtype=np.float32)
    rpm_seg = np.asarray(w.rpm[lo:hi], dtype=np.float32)
    spd_seg = np.asarray(w.speed_ms[lo:hi], dtype=np.float32)

    avg_thr = float(np.mean(thr_seg))
    rpm_pct = float(np.mean(rpm_seg) / w.engine_rev_limit_rpm)
    spd_delta = float(spd_seg[-1] - spd_seg[0])

    diag = {
        "missed_upshift_thr_avg": avg_thr,
        "missed_upshift_rpm_pct": rpm_pct,
        "missed_upshift_spd_delta": spd_delta,
        "missed_upshift_fired": False,
    }
    if avg_thr < cfg.missed_upshift_throttle_min:
        return 0.0, diag
    if rpm_pct < cfg.missed_upshift_rpm_pct:
        return 0.0, diag
    if spd_delta > cfg.missed_upshift_speed_delta_min:
        return 0.0, diag

    # Severity: 1.0 when speed stagnant or going backward; linearly
    # falls to 0 at the speed_delta threshold.
    if spd_delta <= 0:
        severity = 1.0
    else:
        severity = max(0.0, 1.0 - spd_delta / max(cfg.missed_upshift_speed_delta_min, 1e-3))
    diag["missed_upshift_fired"] = True
    diag["missed_upshift_severity"] = severity
    return cfg.missed_upshift_coef * severity, diag


def _component_shift_lag(w: ShiftWindow, cfg: RewardConfig) -> tuple[float, dict]:
    """Penalty for shifts that follow another shift in < shift_lag_min_dt_s.

    Hunting behavior produces multiple rapid shifts; penalize the second one.
    Skipped for pseudo events (no shift fired).
    """
    if w.pseudo:
        return 0.0, {"last_shift_dt_s": w.last_shift_dt_s}
    if not np.isfinite(w.last_shift_dt_s):
        return 0.0, {"last_shift_dt_s": w.last_shift_dt_s}
    deficit = max(0.0, cfg.shift_lag_min_dt_s - w.last_shift_dt_s)
    # Coef is negative; deficit is in seconds and capped at min_dt_s
    return (cfg.shift_lag_coef * (deficit / max(cfg.shift_lag_min_dt_s, 1e-3)),
            {"last_shift_dt_s": w.last_shift_dt_s})


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def compute_reward(window: ShiftWindow, cfg: RewardConfig | None = None) -> RewardResult:
    """Compute admissibility + 7-component reward for one event.

    Pure function. Safe to call from training, dashboard, or unit tests.
    """
    if cfg is None:
        cfg = RewardConfig()
    admitted, reason = _admissibility(window, cfg)
    if not admitted:
        return RewardResult(
            admitted=False, reason=reason, total=0.0,
            components={}, pseudo=window.pseudo,
            diagnostics={},
        )

    components: dict[str, float] = {}
    diag: dict = {}

    # base reward (real shifts only -- pseudo events get no positive base)
    base = 0.0 if window.pseudo else cfg.base
    components["base"] = base

    over_rev, d = _component_over_rev(window, cfg)
    components["over_rev"] = over_rev
    diag.update(d)

    speed_dip, d = _component_speed_dip(window, cfg)
    components["speed_dip"] = speed_dip
    diag.update(d)

    recovery, d = _component_recovery(window, cfg)
    components["recovery"] = recovery
    diag.update(d)

    under_rev_up, d = _component_under_rev_up(window, cfg)
    components["under_rev_up"] = under_rev_up
    diag.update(d)

    driveline_shock, d = _component_driveline_shock(window, cfg)
    components["driveline_shock"] = driveline_shock
    diag.update(d)

    shift_lag, d = _component_shift_lag(window, cfg)
    components["shift_lag"] = shift_lag
    diag.update(d)

    downshift_landing, d = _component_downshift_landing(window, cfg)
    components["downshift_landing"] = downshift_landing
    diag.update(d)

    downshift_acceleration_gain, d = _component_downshift_acceleration_gain(window, cfg)
    components["downshift_acceleration_gain"] = downshift_acceleration_gain
    diag.update(d)

    gear_match_bonus, d = _component_gear_match_bonus(window, cfg)
    components["gear_match_bonus"] = gear_match_bonus
    diag.update(d)

    wrong_gear_hold, d = _component_wrong_gear_hold(window, cfg)
    components["wrong_gear_hold"] = wrong_gear_hold
    diag.update(d)

    missed_upshift, d = _component_missed_upshift(window, cfg)
    components["missed_upshift"] = missed_upshift
    diag.update(d)

    upshift_rpm_proximity, d = _component_upshift_rpm_proximity(window, cfg)
    components["upshift_rpm_proximity"] = upshift_rpm_proximity
    diag.update(d)

    total = float(sum(components.values()))
    return RewardResult(
        admitted=True, reason="ok", total=total,
        components=components, pseudo=window.pseudo, diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Window builders -- used by replay logger / dashboard / tests
# ---------------------------------------------------------------------------

def build_window_from_parquet_rows(
    rows: list[dict],
    shift_idx: int,
    direction: Literal["up", "down"] | None,
    *,
    engine_max_rpm: float,
    peak_power_rpm: float,
    last_shift_dt_s: float,
    pseudo: bool = False,
    engine_rev_limit_rpm: float = 0.0,
    rpm_per_speed: dict[int, float] | None = None,
    top_gear: int = 0,
) -> ShiftWindow:
    """Convenience: build a ShiftWindow from a list of parquet log rows.

    `rows` must be the SLICE of the contiguous tick history covering the
    window [shift_idx - window_pre, shift_idx + window_post]; the caller is
    responsible for that slicing. `shift_idx` is the position OF THE SHIFT
    within `rows` (not in the original log).

    Parquet rows must have the keys: rpm, speed, accel, gear, timestamp_ms,
    torque, is_race_on. `accel` is the raw 0..255 byte; this function
    normalizes it to 0..1.
    """
    n = len(rows)
    if n == 0:
        raise ValueError("empty rows")
    rpm = np.fromiter((float(r["rpm"]) for r in rows), dtype=np.float32, count=n)
    speed = np.fromiter((float(r["speed"]) for r in rows), dtype=np.float32, count=n)
    throttle = np.fromiter((float(r["accel"]) / 255.0 for r in rows),
                           dtype=np.float32, count=n)
    brake = np.fromiter((float(r.get("brake", 0)) / 255.0 for r in rows),
                        dtype=np.float32, count=n)
    gear = np.fromiter((int(r["gear"]) for r in rows), dtype=np.int8, count=n)
    ts = np.fromiter((int(r["timestamp_ms"]) for r in rows),
                     dtype=np.int64, count=n)
    torque = np.fromiter((float(r["torque"]) for r in rows),
                         dtype=np.float32, count=n)
    in_race = np.fromiter((int(r.get("is_race_on", 1)) for r in rows),
                          dtype=np.int8, count=n)
    # accel_z: v2 schema column. v1 rows lack it -- ShiftWindow.__post_init__
    # synthesizes an all-NaN array of the right length when None is
    # passed, which makes the driveline_shock signal selector fall back
    # to the torque path. ``r.get("accel_z")`` returns None for missing
    # keys (parquet rows are dicts) AND for NaN (which we want to treat
    # the same way) -- we still pass the raw value through and let
    # np.isfinite filter inside _component_driveline_shock.
    if any("accel_z" in r for r in rows):
        accel_z = np.fromiter(
            (float(r.get("accel_z", float("nan"))) for r in rows),
            dtype=np.float32, count=n,
        )
    else:
        accel_z = None  # ShiftWindow will fill with NaN
    return ShiftWindow(
        rpm=rpm, speed_ms=speed, throttle=throttle, brake=brake, gear=gear,
        timestamp_ms=ts, torque=torque, is_race_on=in_race,
        shift_idx=shift_idx, engine_max_rpm=engine_max_rpm,
        peak_power_rpm=peak_power_rpm, direction=direction,
        pseudo=pseudo, last_shift_dt_s=last_shift_dt_s,
        engine_rev_limit_rpm=engine_rev_limit_rpm,
        accel_z=accel_z,
        rpm_per_speed=rpm_per_speed,
        top_gear=int(top_gear),
    )
