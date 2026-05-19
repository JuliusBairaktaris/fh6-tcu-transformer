"""Tests for fh6shifter.reward.

Run via:
    python -m tests.test_reward          # standalone (no pytest required)
    pytest tests/test_reward.py          # with pytest

Each test is a top-level function; the main() at the bottom runs them all
with simple pass/fail prints so the test surface works either way.
"""

from __future__ import annotations

import math
import numpy as np

from fh6shifter.reward import (
    RewardConfig, ShiftWindow, compute_reward,
)


# ---------------------------------------------------------------------------
# Synthetic window builders
# ---------------------------------------------------------------------------

def _ts_array(n: int, dt_ms: int = 16) -> np.ndarray:
    """Monotonic timestamp_ms array, 16 ms apart (62.5 Hz)."""
    return np.arange(n, dtype=np.int64) * dt_ms


def _const(n: int, v: float, dtype=np.float32) -> np.ndarray:
    return np.full(n, v, dtype=dtype)


def make_clean_upshift_window(
    *,
    pre_ticks: int = 5,
    post_ticks: int = 60,
    engine_max_rpm: float = 8000.0,
    engine_rev_limit_rpm: float = 8000.0,   # treat as verified for tests
    peak_power_rpm: float = 6500.0,
    throttle: float = 0.95,
    brake: float = 0.0,
    rpm_pre: float = 7600.0,
    rpm_post: float = 5500.0,   # lands above 0.65 * 6500 = 4225 -> no under-rev
    v_pre_ms: float = 50.0,
    v_dip_ms: float = 48.5,     # 3% dip -> moderate speed_dip penalty
    v_recover_ms: float = 49.5,
    last_shift_dt_s: float = 5.0,
) -> ShiftWindow:
    """Healthy upshift: high RPM up, lands in power band, modest dip,
    recovers in ~16 ticks."""
    n = pre_ticks + post_ticks
    shift_idx = pre_ticks
    rpm = np.empty(n, dtype=np.float32)
    rpm[:shift_idx] = rpm_pre
    # RPM drops at shift, stabilizes after a few ticks
    rpm[shift_idx:shift_idx + 4] = np.linspace(rpm_pre, rpm_post, 4)
    rpm[shift_idx + 4:] = rpm_post

    speed = np.empty(n, dtype=np.float32)
    speed[:shift_idx] = v_pre_ms
    # Brief dip then recover
    dip_len = 8
    speed[shift_idx:shift_idx + dip_len] = np.linspace(v_pre_ms, v_dip_ms, dip_len)
    recover_end = shift_idx + dip_len + 16
    speed[shift_idx + dip_len:recover_end] = np.linspace(v_dip_ms, v_recover_ms, 16)
    speed[recover_end:] = v_recover_ms

    return ShiftWindow(
        rpm=rpm,
        speed_ms=speed,
        throttle=_const(n, throttle),
        brake=_const(n, brake),
        gear=_const(n, 5, dtype=np.int8),
        timestamp_ms=_ts_array(n),
        torque=_const(n, 300.0),  # nearly constant -> low driveline_shock
        is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=engine_max_rpm,
        peak_power_rpm=peak_power_rpm,
        direction="up",
        pseudo=False,
        last_shift_dt_s=last_shift_dt_s,
        engine_rev_limit_rpm=engine_rev_limit_rpm,
    )


def make_under_rev_upshift(**kwargs) -> ShiftWindow:
    """Upshift that lands well below the power band -- the gear-7-at-4744 case."""
    return make_clean_upshift_window(
        rpm_post=3200.0,    # 3200 / (0.65 * 6500) ~= 0.76; deficit ~ 0.24
        **kwargs,
    )


def make_redline_hold_pseudo(
    *,
    pre_ticks: int = 5,
    post_ticks: int = 60,
    engine_max_rpm: float = 8000.0,
    over_rpm: float = 7900.0,   # > 0.97 * 8000 = 7760
) -> ShiftWindow:
    n = pre_ticks + post_ticks
    return ShiftWindow(
        rpm=_const(n, over_rpm),
        speed_ms=_const(n, 50.0),
        throttle=_const(n, 0.95),
        brake=_const(n, 0.0),
        gear=_const(n, 5, dtype=np.int8),
        timestamp_ms=_ts_array(n),
        torque=_const(n, 300.0),
        is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=pre_ticks,
        engine_max_rpm=engine_max_rpm,
        peak_power_rpm=6500.0,
        direction=None,
        pseudo=True,
        last_shift_dt_s=10.0,
        engine_rev_limit_rpm=engine_max_rpm,  # treat as verified
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_clean_upshift_scores_positive() -> None:
    w = make_clean_upshift_window()
    r = compute_reward(w)
    assert r.admitted, f"expected admitted, got reason={r.reason}"
    assert r.total > 0.0, f"clean upshift should score positive, got {r.total}"
    assert r.components["base"] == 0.5
    assert r.components["over_rev"] == 0.0, "RPM peak below threshold should yield no over-rev"
    assert r.components["under_rev_up"] == 0.0, "lands above 0.65*peak_power -> no under-rev"


def test_under_rev_upshift_fires_under_rev_component() -> None:
    """The under_rev_up component still fires when post-shift RPM
    lands below the power band, even when the upshift_rpm_proximity
    reward offsets the total. The pair captures the tradeoff:
    'good late-shift' AND 'bad landing' coexist; the model learns
    which dominates from the magnitudes.
    """
    w = make_under_rev_upshift()
    r = compute_reward(w)
    assert r.admitted
    assert r.components["under_rev_up"] < -0.5, \
        f"under-rev component should fire, got {r.components['under_rev_up']}"
    # Proximity reward must also fire (we shifted at 95% of rev limit)
    assert r.components["upshift_rpm_proximity"] > 0, \
        f"high pre-shift RPM should yield positive proximity reward"


def test_pseudo_redline_hold_fires_over_rev() -> None:
    w = make_redline_hold_pseudo()
    r = compute_reward(w)
    assert r.admitted
    assert r.pseudo is True
    # No base for pseudo events
    assert r.components["base"] == 0.0
    # Over-rev fires
    assert r.components["over_rev"] < -0.5, \
        f"redline-cross HOLD should incur over-rev penalty, got {r.components['over_rev']}"
    # missed_upshift ALSO fires on this fixture (WOT + redline + flat speed)
    # -- the canonical signature of a missed upshift.
    assert r.components["missed_upshift"] < 0, \
        f"WOT + redline + stagnant speed should fire missed_upshift, " \
        f"got {r.components['missed_upshift']}"
    # Other components stay zero for pseudo events.
    for k in ("speed_dip", "recovery", "under_rev_up", "driveline_shock", "shift_lag"):
        assert r.components[k] == 0.0, f"pseudo event should not fire {k}, got {r.components[k]}"


def test_missed_upshift_fires_on_stagnant_redline_pseudo() -> None:
    """WOT + RPM near redline + speed flat -> missed_upshift fires."""
    w = make_redline_hold_pseudo()  # constant speed=50, throttle=0.95, rpm=7900
    r = compute_reward(w)
    assert r.admitted
    mu = r.components["missed_upshift"]
    assert mu <= -2.0, f"stagnant-speed pseudo should hit max severity, got {mu}"


def test_missed_upshift_silent_when_speed_increasing() -> None:
    """WOT + RPM at redline but speed climbing -> a legit pull-to-redline,
    not a missed shift. Component must not fire."""
    n = 65
    rpm = _const(n, 7900.0)
    # Speed rises 5 m/s over the post-shift window
    speed = np.linspace(50.0, 55.0, n).astype(np.float32)
    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=_const(n, 5, dtype=np.int8),
        timestamp_ms=_ts_array(n), torque=_const(n, 300.0),
        is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=5,
        engine_max_rpm=8000.0, peak_power_rpm=6500.0,
        direction=None, pseudo=True,
        last_shift_dt_s=10.0,
        engine_rev_limit_rpm=8000.0,
    )
    r = compute_reward(w)
    assert r.admitted
    assert r.components["missed_upshift"] == 0.0, \
        f"speed climbing 5 m/s -> missed_upshift must stay 0, " \
        f"got {r.components['missed_upshift']}"


def test_over_rev_silent_on_clean_late_shift_brushing_limiter() -> None:
    """A clean late-shift where rpm momentarily touches the limiter
    but for fewer than `over_rev_bounce_grace_ticks` ticks (and never
    crosses 1.02 * rev_limit) must produce ZERO over_rev penalty.

    This is the regression that the old single-threshold formula
    failed: rpm_max at the limiter triggered -6 on every shift, even
    though the engine was perfectly behaved. The two-signal version
    must allow this case.
    """
    n = 65
    pre, post = 5, 60
    shift_idx = pre

    # RPM: cruising at 7400 (well below bounce threshold), 3-tick spike
    # to 8000 (the rev_limit exactly), shift fires, drops to 5500 and
    # holds there. The 3 ticks at the limiter are inside grace=8.
    rpm = np.full(n, 5500.0, dtype=np.float32)
    rpm[:shift_idx - 3] = 7400.0
    rpm[shift_idx - 3:shift_idx] = 8000.0  # 3 ticks at limiter
    rpm[shift_idx:shift_idx + 4] = np.linspace(8000.0, 5500.0, 4)

    speed = np.full(n, 50.0, dtype=np.float32)
    speed[shift_idx:shift_idx + 8] = np.linspace(50.0, 48.5, 8)
    speed[shift_idx + 8:] = 49.5

    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=_const(n, 5, dtype=np.int8), timestamp_ms=_ts_array(n),
        torque=_const(n, 300.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=8000.0, peak_power_rpm=6500.0,
        direction="up", pseudo=False,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=8000.0,
    )
    r = compute_reward(w)
    assert r.admitted
    assert r.components["over_rev"] == 0.0, (
        f"clean late-shift brushing the limiter (3 ticks at limiter, "
        f"no overshoot) must yield over_rev=0, got {r.components['over_rev']}")


def test_over_rev_fires_on_overshoot() -> None:
    """A catastrophic downshift that spins RPM past 1.02 * rev_limit
    must fire the overshoot signal (signal A)."""
    n = 65
    pre, post = 5, 60
    shift_idx = pre

    # Pre-shift cruise at 5000; DOWN fires; post-shift RPM spikes to
    # 8400 (5% past rev_lim=8000) and rings down.
    rpm = np.full(n, 5000.0, dtype=np.float32)
    rpm[shift_idx:shift_idx + 4] = np.linspace(5000.0, 8400.0, 4)
    rpm[shift_idx + 4:shift_idx + 16] = np.linspace(8400.0, 7000.0, 12)
    rpm[shift_idx + 16:] = 7000.0

    w = ShiftWindow(
        rpm=rpm, speed_ms=_const(n, 30.0),
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=_const(n, 5, dtype=np.int8), timestamp_ms=_ts_array(n),
        torque=_const(n, 300.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=8000.0, peak_power_rpm=6500.0,
        direction="down", pseudo=False,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=8000.0,
    )
    r = compute_reward(w)
    assert r.admitted
    # overshoot_excess = (8400 - 1.02*8000) / 8000 = (8400 - 8160)/8000 = 0.030
    # overshoot_penalty = -50 * 0.030 = -1.5
    assert r.components["over_rev"] <= -1.0, (
        f"5% overshoot must produce significant penalty, "
        f"got {r.components['over_rev']}")


def test_over_rev_fires_on_sustained_at_limiter() -> None:
    """RPM held above 0.97 * rev_limit across the entire window must
    fire the bounce signal (signal B). This is the "stuck at redline"
    case for pseudo events."""
    n = 65
    # All ticks at 99% of rev_limit -> all above 0.97 bounce threshold,
    # all below 1.02 overshoot threshold.
    w = make_redline_hold_pseudo(over_rpm=7920.0, engine_max_rpm=8000.0)
    r = compute_reward(w)
    assert r.admitted
    # bounce_ticks = 65; grace = 8; denom = 65-8 = 57
    # severity = min(1, (65-8)/57) = 1.0; penalty = -10
    assert r.components["over_rev"] <= -5.0, (
        f"sustained-at-limiter must fire bounce signal, "
        f"got {r.components['over_rev']}")


def test_upshift_rpm_proximity_peaks_at_rev_limit() -> None:
    """Real UP shift at rev_limit -> max positive reward."""
    cfg = RewardConfig()
    # Pre-shift RPM exactly at rev_limit (= 8000.0 from clean_upshift fixture)
    w = make_clean_upshift_window(rpm_pre=8000.0, engine_rev_limit_rpm=8000.0)
    r = compute_reward(w)
    assert r.admitted
    val = r.components["upshift_rpm_proximity"]
    assert val == cfg.upshift_rpm_proximity_coef, (
        f"shift at rev limit should yield max coef ({cfg.upshift_rpm_proximity_coef}), "
        f"got {val}")


def test_upshift_rpm_proximity_zero_below_floor() -> None:
    """Real UP shift well below the floor -> 0 reward."""
    cfg = RewardConfig()
    # 50% of rev_limit, below the 65% floor
    w = make_clean_upshift_window(rpm_pre=4000.0, engine_rev_limit_rpm=8000.0)
    r = compute_reward(w)
    assert r.admitted
    assert r.components["upshift_rpm_proximity"] == 0.0


def test_upshift_rpm_proximity_zero_on_pseudo_events() -> None:
    """Pseudo events (no shift) get no proximity reward."""
    w = make_redline_hold_pseudo()
    r = compute_reward(w)
    assert r.admitted
    assert r.components["upshift_rpm_proximity"] == 0.0


def test_upshift_rpm_proximity_zero_on_downshifts() -> None:
    """Downshifts skip the upshift-only reward."""
    # Build a downshift window: same shape as clean upshift but direction=down
    w = make_clean_upshift_window(rpm_pre=7500.0, engine_rev_limit_rpm=8000.0)
    # Manually flip direction; the proximity component reads w.direction
    w = ShiftWindow(
        rpm=w.rpm, speed_ms=w.speed_ms, throttle=w.throttle, brake=w.brake,
        gear=w.gear, timestamp_ms=w.timestamp_ms, torque=w.torque,
        is_race_on=w.is_race_on, shift_idx=w.shift_idx,
        engine_max_rpm=w.engine_max_rpm, peak_power_rpm=w.peak_power_rpm,
        direction="down", pseudo=False,
        last_shift_dt_s=w.last_shift_dt_s,
        engine_rev_limit_rpm=w.engine_rev_limit_rpm,
    )
    r = compute_reward(w)
    assert r.admitted
    assert r.components["upshift_rpm_proximity"] == 0.0


def test_missed_upshift_silent_on_real_shifts() -> None:
    """Real upshifts have their own speed_dip / recovery components.
    missed_upshift is pseudo-event only."""
    w = make_clean_upshift_window()
    r = compute_reward(w)
    assert r.admitted
    assert r.components["missed_upshift"] == 0.0


def test_throttle_lift_rejects_event() -> None:
    w = make_clean_upshift_window(throttle=0.20)  # well below 0.70 gate
    r = compute_reward(w)
    assert not r.admitted
    assert r.reason == "throttle_gate"


def test_tick_hitch_rejects_event() -> None:
    w = make_clean_upshift_window()
    # Inject a 30 ms gap in the middle of the post-window
    w.timestamp_ms[w.shift_idx + 10] = int(w.timestamp_ms[w.shift_idx + 9]) + 30
    # Subsequent ticks need to maintain monotonicity to avoid abs(diff) confusing
    for i in range(w.shift_idx + 11, len(w.timestamp_ms)):
        w.timestamp_ms[i] = int(w.timestamp_ms[i - 1]) + 16
    r = compute_reward(w)
    assert not r.admitted
    assert r.reason == "tick_hitch"


def test_race_end_rejects_event() -> None:
    w = make_clean_upshift_window()
    # Race ends mid-window
    w.is_race_on[w.shift_idx + 20:] = 0
    r = compute_reward(w)
    assert not r.admitted
    assert r.reason == "race_ended_in_window"


def test_shift_lag_penalizes_hunting() -> None:
    w = make_clean_upshift_window(last_shift_dt_s=0.4)  # 400 ms since prior shift
    r = compute_reward(w)
    assert r.admitted
    assert r.components["shift_lag"] < 0.0, \
        f"hunting shift should be penalized, got {r.components['shift_lag']}"


def test_driveline_shock_penalizes_torque_jolt() -> None:
    w = make_clean_upshift_window()
    # Inject a 500 Nm jolt in the immediate post-shift window. The new
    # range-based formula needs a sustained swing -- so also drop the
    # baseline at another tick to widen the range.
    w.torque[w.shift_idx + 1] = 1100.0
    w.torque[w.shift_idx + 2] = -100.0
    r = compute_reward(w)
    assert r.admitted
    assert r.components["driveline_shock"] < 0.0


def test_config_from_runtime_overrides_defaults() -> None:
    cfg = RewardConfig.from_runtime({
        "rl": {"reward": {
            "throttle_gate_min": 0.50,
            "weights": {
                "base": 1.5,
                "over_rev_coef": -100.0,
            },
        }},
    })
    assert cfg.throttle_gate_min == 0.50
    assert cfg.base == 1.5
    assert cfg.over_rev_coef == -100.0
    # Untouched fields stay at default
    assert cfg.under_rev_up_coef == -5.0


def test_components_sum_to_total() -> None:
    """Invariant: sum of components == total. Dashboard relies on this."""
    w = make_under_rev_upshift()
    r = compute_reward(w)
    assert r.admitted
    s = sum(r.components.values())
    assert math.isclose(s, r.total, abs_tol=1e-6), \
        f"components sum {s} != total {r.total}"


def test_recovery_zero_when_no_dip() -> None:
    """If speed never dipped below 0.95 * v0, recovery contribution is 0."""
    w = make_clean_upshift_window(v_dip_ms=49.9, v_recover_ms=49.9)  # tiny dip
    r = compute_reward(w)
    assert r.admitted
    assert r.components["recovery"] == 0.0


def test_clipped_window_rejected() -> None:
    """If post-window is shorter than half the settle window, reject.

    Construct directly (the synthesizer needs a long enough window for its
    dip/recover ramp; we deliberately violate that here)."""
    n = 13   # 5 pre + 8 post -> post=8 < 16 (settle/2)
    w = ShiftWindow(
        rpm=_const(n, 7000.0),
        speed_ms=_const(n, 50.0),
        throttle=_const(n, 0.95),
        brake=_const(n, 0.0),
        gear=_const(n, 5, dtype=np.int8),
        timestamp_ms=_ts_array(n),
        torque=_const(n, 300.0),
        is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=5,
        engine_max_rpm=8000.0,
        peak_power_rpm=6500.0,
        direction="up",
        pseudo=False,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=8000.0,
    )
    r = compute_reward(w)
    assert not r.admitted
    assert r.reason == "window_too_short"


def make_downshift_window(
    *,
    pre_ticks: int = 5,
    post_ticks: int = 60,
    engine_max_rpm: float = 8000.0,
    peak_power_rpm: float = 6500.0,
    throttle: float = 0.30,
    pre_brake: float = 0.50,    # default: braking into corner
    rpm_pre: float = 3500.0,
    rpm_post: float = 5000.0,   # 5000 / 6500 = 0.77 -> in the band
    last_shift_dt_s: float = 5.0,
) -> ShiftWindow:
    n = pre_ticks + post_ticks
    shift_idx = pre_ticks
    rpm = np.empty(n, dtype=np.float32)
    rpm[:shift_idx] = rpm_pre
    rpm[shift_idx:shift_idx + 4] = np.linspace(rpm_pre, rpm_post, 4)
    rpm[shift_idx + 4:] = rpm_post

    brake_arr = np.zeros(n, dtype=np.float32)
    brake_arr[:shift_idx] = pre_brake     # brake input in pre-window
    return ShiftWindow(
        rpm=rpm,
        speed_ms=_const(n, 30.0),
        throttle=_const(n, throttle),
        brake=brake_arr,
        gear=_const(n, 4, dtype=np.int8),
        timestamp_ms=_ts_array(n),
        torque=_const(n, 200.0),
        is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=engine_max_rpm,
        peak_power_rpm=peak_power_rpm,
        direction="down",
        pseudo=False,
        last_shift_dt_s=last_shift_dt_s,
        engine_rev_limit_rpm=engine_max_rpm,  # treat as verified
    )


def test_downshift_landing_in_band_with_brake_rewards() -> None:
    """A downshift into the band with pre-shift brake should reward positively."""
    w = make_downshift_window(rpm_post=5000.0, pre_brake=0.5,
                                throttle=0.3)  # below throttle gate? we have a separate check
    # The throttle gate requires accel > 0.7 in post-window; this window's
    # throttle is 0.3 globally, so admitted = False. Adjust to make the
    # throttle gate pass: use 0.8 throttle in post-window.
    w.throttle[w.shift_idx:] = 0.8
    r = compute_reward(w)
    assert r.admitted
    assert r.components["downshift_landing"] > 0, \
        f"in-band downshift with brake should reward, got {r.components['downshift_landing']}"


def test_downshift_landing_no_brake_dampened() -> None:
    """Same shift but without pre-shift brake input -> dampened weight."""
    w_brake = make_downshift_window(rpm_post=5000.0, pre_brake=0.5)
    w_brake.throttle[w_brake.shift_idx:] = 0.8
    w_nobrake = make_downshift_window(rpm_post=5000.0, pre_brake=0.0)
    w_nobrake.throttle[w_nobrake.shift_idx:] = 0.8
    r_b = compute_reward(w_brake)
    r_n = compute_reward(w_nobrake)
    assert r_b.admitted and r_n.admitted
    # Brake-gated should be larger reward than dampened
    assert r_b.components["downshift_landing"] > r_n.components["downshift_landing"]


def test_downshift_landing_kickdown_intent_full_weight() -> None:
    """No brake input but high pre-shift throttle -> kickdown intent
    -> full weight (not dampened). Mirrors the brake-mode test."""
    w_kickdown = make_downshift_window(rpm_post=5000.0, pre_brake=0.0,
                                       throttle=0.85)  # high throttle pre+post
    r_k = compute_reward(w_kickdown)
    # And the dampened control: no brake, low throttle.
    w_neutral = make_downshift_window(rpm_post=5000.0, pre_brake=0.0,
                                      throttle=0.30)
    # The admission gate needs post-window throttle. The default
    # fixture's throttle is global, so this works.
    # But we need post-window throttle to clear admission for both.
    w_neutral.throttle[w_neutral.shift_idx:] = 0.8
    r_n = compute_reward(w_neutral)
    assert r_k.admitted and r_n.admitted
    assert r_k.components["downshift_landing"] > r_n.components["downshift_landing"], (
        f"kickdown intent should produce stronger reward than neutral: "
        f"kickdown={r_k.components['downshift_landing']}, neutral={r_n.components['downshift_landing']}"
    )


def test_downshift_acceleration_gain_positive_delta_rewards() -> None:
    """A downshift that produces positive acceleration delta yields
    positive reward."""
    # Build a downshift where speed accel BEFORE is small and AFTER is
    # large (the kickdown effect): post-shift the engine is in the
    # power band so accel jumps.
    n = 65
    pre, post = 5, 60
    shift_idx = pre
    # Pre-shift: gentle accel (~1 m/s^2): 30 -> 30.05 over 5 ticks
    speed = np.empty(n, dtype=np.float32)
    speed[:shift_idx] = np.linspace(30.0, 30.08, shift_idx)
    # Post-shift: hard accel (~3 m/s^2): 30.08 -> 33 over 60 ticks
    speed[shift_idx:] = np.linspace(30.08, 33.0, post)
    rpm = np.full(n, 5000.0, dtype=np.float32)
    rpm[:shift_idx] = 3500.0

    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=_const(n, 4, dtype=np.int8), timestamp_ms=_ts_array(n),
        torque=_const(n, 200.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=8000.0, peak_power_rpm=6500.0,
        direction="down", pseudo=False,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=8000.0,
    )
    r = compute_reward(w)
    assert r.admitted
    assert r.components["downshift_acceleration_gain"] > 0, (
        f"positive acceleration delta should reward, "
        f"got {r.components['downshift_acceleration_gain']}")


def test_downshift_acceleration_gain_negative_delta_clipped() -> None:
    """Brake-into-corner downshift: speed drops post-shift -> negative
    delta -> reward clipped to 0 (NOT penalized). The downshift_landing
    brake-mode handles the corner-entry case separately."""
    n = 65
    pre, post = 5, 60
    shift_idx = pre
    # Pre-shift: cruising (~30 m/s). Post-shift: decelerating to 25 m/s.
    speed = np.empty(n, dtype=np.float32)
    speed[:shift_idx] = 30.0
    speed[shift_idx:] = np.linspace(30.0, 25.0, post)
    rpm = np.full(n, 5000.0, dtype=np.float32)
    rpm[:shift_idx] = 3500.0

    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.30), brake=_const(n, 0.6),
        gear=_const(n, 4, dtype=np.int8), timestamp_ms=_ts_array(n),
        torque=_const(n, 200.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=8000.0, peak_power_rpm=6500.0,
        direction="down", pseudo=False,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=8000.0,
    )
    # Throttle gate would reject; set post-window throttle high enough
    # to admit the event but keep pre-window low (=brake input phase).
    w.throttle[w.shift_idx:] = 0.8
    r = compute_reward(w)
    assert r.admitted
    assert r.components["downshift_acceleration_gain"] == 0.0, (
        f"negative accel delta must be clipped to 0, not penalized; "
        f"got {r.components['downshift_acceleration_gain']}")


def test_gear_match_bonus_rewards_shift_toward_optimal() -> None:
    """A DOWN from gear 7 to gear 6 at low RPM in a top-speed-tuned
    car (Honda-Beat-style ratios) -- the optimal gear at this speed
    is 3, so 7 -> 6 is a step toward optimal. Bonus must fire."""
    # Build a DOWN window where pre-shift gear = 7, speed = 39 m/s.
    n = 65
    pre, post = 5, 60
    shift_idx = pre
    speed = np.full(n, 39.0, dtype=np.float32)
    rpm = np.full(n, 4100.0, dtype=np.float32)
    rpm[shift_idx:] = 4800.0  # post-shift in gear 6 lands a bit higher
    gear = np.full(n, 7, dtype=np.int8)
    gear[shift_idx:] = 6

    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=gear, timestamp_ms=_ts_array(n),
        torque=_const(n, 200.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=10000.0, peak_power_rpm=8500.0,
        direction="down", pseudo=False,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=9100.0,
        rpm_per_speed={1: 445.1, 2: 296.9, 3: 221.7, 4: 177.7,
                       5: 146.4, 6: 122.9, 7: 106.2},
        top_gear=7,
    )
    r = compute_reward(w)
    assert r.admitted
    assert r.components["gear_match_bonus"] > 0, (
        f"7 -> 6 at 39 m/s (optimal = 3) is a step toward optimal, "
        f"must give positive bonus; got {r.components['gear_match_bonus']}")


def test_gear_match_bonus_silent_on_shift_away_from_optimal() -> None:
    """UP from gear 5 -> 6 at low speed (optimal is gear 3) moves
    AWAY from optimal. Clipped at 0 (not penalized)."""
    n = 65
    pre, post = 5, 60
    shift_idx = pre
    speed = np.full(n, 39.0, dtype=np.float32)
    rpm = np.full(n, 5700.0, dtype=np.float32)
    rpm[shift_idx:] = 4800.0
    gear = np.full(n, 5, dtype=np.int8)
    gear[shift_idx:] = 6

    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=gear, timestamp_ms=_ts_array(n),
        torque=_const(n, 200.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=10000.0, peak_power_rpm=8500.0,
        direction="up", pseudo=False,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=9100.0,
        rpm_per_speed={1: 445.1, 2: 296.9, 3: 221.7, 4: 177.7,
                       5: 146.4, 6: 122.9, 7: 106.2},
        top_gear=7,
    )
    r = compute_reward(w)
    assert r.admitted
    assert r.components["gear_match_bonus"] == 0.0, (
        f"5 -> 6 at 39 m/s moves AWAY from optimal (3); bonus must clip to 0, "
        f"got {r.components['gear_match_bonus']}")


def test_wrong_gear_hold_fires_on_pseudo_with_mismatch() -> None:
    """Pseudo event tagged with current_gear != optimal_gear at
    meaningful speed -> wrong_gear_hold penalty fires."""
    # Stuck in gear 7 at 39 m/s (Honda Beat ratios, optimal ~= gear 4).
    n = 65
    pre, post = 5, 60
    shift_idx = pre
    speed = np.full(n, 39.0, dtype=np.float32)
    rpm = np.full(n, 4140.0, dtype=np.float32)  # gear 7 * 39 m/s = 4142
    gear = np.full(n, 7, dtype=np.int8)

    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=gear, timestamp_ms=_ts_array(n),
        torque=_const(n, 200.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=10000.0, peak_power_rpm=8500.0,
        direction=None, pseudo=True,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=9100.0,
        rpm_per_speed={1: 445.1, 2: 296.9, 3: 221.7, 4: 177.7,
                       5: 146.4, 6: 122.9, 7: 106.2},
        top_gear=7,
    )
    r = compute_reward(w)
    assert r.admitted
    # |current 7 - optimal 4| = 3; penalty = -1.0 * 3 = -3
    assert r.components["wrong_gear_hold"] <= -2.0, (
        f"sustained wrong gear must penalize, got "
        f"{r.components['wrong_gear_hold']}")


def test_wrong_gear_hold_silent_when_current_matches_optimal() -> None:
    """Pseudo event tagged at current_gear == optimal_gear -> silent."""
    n = 65
    pre, post = 5, 60
    shift_idx = pre
    # In gear 4 at 39 m/s, optimal IS gear 4 (per Honda Beat ratios).
    speed = np.full(n, 39.0, dtype=np.float32)
    rpm = np.full(n, 6930.0, dtype=np.float32)  # 177.7 * 39
    gear = np.full(n, 4, dtype=np.int8)

    w = ShiftWindow(
        rpm=rpm, speed_ms=speed,
        throttle=_const(n, 0.95), brake=_const(n, 0.0),
        gear=gear, timestamp_ms=_ts_array(n),
        torque=_const(n, 200.0), is_race_on=_const(n, 1, dtype=np.int8),
        shift_idx=shift_idx,
        engine_max_rpm=10000.0, peak_power_rpm=8500.0,
        direction=None, pseudo=True,
        last_shift_dt_s=5.0,
        engine_rev_limit_rpm=9100.0,
        rpm_per_speed={1: 445.1, 2: 296.9, 3: 221.7, 4: 177.7,
                       5: 146.4, 6: 122.9, 7: 106.2},
        top_gear=7,
    )
    r = compute_reward(w)
    assert r.admitted
    assert r.components["wrong_gear_hold"] == 0.0


def test_wrong_gear_hold_silent_on_real_shifts() -> None:
    """Real shifts use gear_match_bonus / proximity rewards instead."""
    w_up = make_clean_upshift_window()
    r = compute_reward(w_up)
    assert r.components["wrong_gear_hold"] == 0.0


def test_wrong_gear_hold_silent_on_cold_start() -> None:
    """Pseudo with no rpm_per_speed -> silent."""
    w = make_redline_hold_pseudo()  # no rpm_per_speed in this fixture
    r = compute_reward(w)
    assert r.admitted
    assert r.components["wrong_gear_hold"] == 0.0


def test_gear_match_bonus_silent_on_cold_start() -> None:
    """No rpm_per_speed data -> bonus stays 0 even on a sensible shift."""
    w_up = make_clean_upshift_window()  # default has no rpm_per_speed
    r = compute_reward(w_up)
    assert r.admitted
    assert r.components["gear_match_bonus"] == 0.0


def test_downshift_acceleration_gain_silent_on_upshifts_and_pseudo() -> None:
    """The new component must NOT fire on UPs or pseudo events."""
    w_up = make_clean_upshift_window()
    r_up = compute_reward(w_up)
    assert r_up.admitted
    assert r_up.components["downshift_acceleration_gain"] == 0.0

    w_pseudo = make_redline_hold_pseudo()
    r_pseudo = compute_reward(w_pseudo)
    assert r_pseudo.admitted
    assert r_pseudo.components["downshift_acceleration_gain"] == 0.0


def test_downshift_under_band_penalized() -> None:
    """Downshift that lands BELOW band_low -> negative."""
    w = make_downshift_window(rpm_post=3500.0, pre_brake=0.5)
    w.throttle[w.shift_idx:] = 0.8
    r = compute_reward(w)
    assert r.admitted
    # band_low = 0.65 * 6500 = 4225; rpm_post=3500 is below
    assert r.components["downshift_landing"] < 0


def test_downshift_above_band_penalized() -> None:
    """Downshift that lands ABOVE band_high -> negative."""
    w = make_downshift_window(rpm_post=8000.0, pre_brake=0.5)
    w.throttle[w.shift_idx:] = 0.8
    r = compute_reward(w)
    assert r.admitted
    # band_high = 1.10 * 6500 = 7150; rpm_post=8000 is above
    assert r.components["downshift_landing"] < 0


def test_upshift_does_not_trigger_downshift_landing() -> None:
    """downshift_landing must be 0 for upshifts."""
    w = make_clean_upshift_window()
    r = compute_reward(w)
    assert r.admitted
    assert r.components["downshift_landing"] == 0.0


def test_driveline_shock_uses_range() -> None:
    """The new driveline_shock should respond to range(torque), not just
    peak diff. A constant-torque window scores ~0 even if the absolute
    value is high."""
    w = make_clean_upshift_window()
    # Constant 300 Nm torque across the window -> range = 0
    w.torque[:] = 300.0
    r = compute_reward(w)
    assert r.admitted
    assert r.components["driveline_shock"] == 0.0


def test_driveline_shock_torque_range() -> None:
    """A torque window with a 1000 Nm range should incur a noticeable
    shock penalty."""
    w = make_clean_upshift_window()
    w.torque[w.shift_idx:w.shift_idx + 8] = -200.0   # large swing
    w.torque[w.shift_idx + 8:w.shift_idx + 16] = 800.0
    r = compute_reward(w)
    assert r.admitted
    assert r.components["driveline_shock"] < -0.5, \
        f"large torque swing should be penalized; got {r.components['driveline_shock']}"


# ---------------------------------------------------------------------------
# Rev-limit strict semantics (features.effective_rev_limit_rpm)
# ---------------------------------------------------------------------------

def test_rev_limit_unverified_returns_zero() -> None:
    """Without a verified free-rev calibration, the function returns 0.
    Callers (heuristic, reward.over_rev, infer safety floor) must treat
    0 as 'unknown' and short-circuit. No fallback to engine_max_rpm
    because FH6's headline redline is unreliable."""
    from fh6shifter.features import CarState, effective_rev_limit_rpm
    # Observation under partial WOT load (not verified) -> 0
    s = CarState(car_ordinal=1, engine_max_rpm=10000.0,
                  observed_rev_limit_rpm=7300.0, rev_limit_verified=False)
    assert effective_rev_limit_rpm(s) == 0.0


def test_rev_limit_verified_returned_directly() -> None:
    """A free-rev calibration sets rev_limit_verified=True; the observed
    value IS the ECU limit -- return it unconditionally."""
    from fh6shifter.features import CarState, effective_rev_limit_rpm
    s = CarState(car_ordinal=1, engine_max_rpm=10000.0,
                  observed_rev_limit_rpm=9000.0, rev_limit_verified=True)
    assert effective_rev_limit_rpm(s) == 9000.0


def test_rev_limit_uncalibrated_returns_zero() -> None:
    """No observation at all -> 0."""
    from fh6shifter.features import CarState, effective_rev_limit_rpm
    s = CarState(car_ordinal=1, engine_max_rpm=10000.0,
                  observed_rev_limit_rpm=0.0, rev_limit_verified=False)
    assert effective_rev_limit_rpm(s) == 0.0


def test_heuristic_holds_when_uncalibrated() -> None:
    """The heuristic must refuse to propose UP/DOWN until rev limit is
    verified. Returns HOLD with reason 'hold_uncalibrated'."""
    from fh6shifter.heuristic import heuristic_decide_detail
    action, reason = heuristic_decide_detail(
        rpm=8000.0, max_rpm=10000.0, gear=3,
        observed_max_gear=6, accel=1.0, brake=0.0, speed_ms=30.0,
        peak_power_rpm=7000.0, rev_limit_rpm=0.0,  # uncalibrated
    )
    assert action == 0  # ACTION_HOLD
    assert reason == "hold_uncalibrated"


def test_upshift_safety_uses_empirical_projection_for_tall_overdrive() -> None:
    """Tall-overdrive top gears drop RPM far more than ``rpm * gear/(gear+1)``
    predicts. With only the naive formula a borderline UP at moderate RPM
    passes the anti-stall check; with empirical ``rpm_per_speed`` it
    correctly fails.

    Construct: 5th gear, 3000 RPM at 30 m/s. Naive projection =
    3000 * 5/6 = 2500 (safe). Empirical ratio for 6th = 30 rpm/(m/s) ->
    900 RPM in 6th (way below anti_stall_rpm * margin = 1430). Heuristic
    must refuse with reason ``up_blocked_unsafe``.
    """
    from fh6shifter.heuristic import (
        HeuristicConfig, heuristic_decide_detail, ACTION_HOLD,
    )
    cfg = HeuristicConfig(mode="race")
    rev_lim = 8000.0
    # Without empirical ratios, the naive projection lets the UP pass
    # the safety check (although the up_pct threshold may not be hit at
    # 3000/8000 = 0.375 < 0.88, so we need a case where rpm_pct >= up_pct).
    # Use rpm = 0.90 * rev_lim = 7200 in 5th. Naive: 7200 * 5/6 = 6000
    # -> safely above 1.3 * 1100 = 1430. Empirical: 30 rpm/(m/s) * 30 =
    # 900 -> below 1430, so UP must be refused.
    rpm = 0.90 * rev_lim
    naive_ok = (rpm * 5 / 6) > 1.3 * 1100.0
    assert naive_ok, "test setup: naive projection should pass"
    # With empirical (tall-overdrive 6th) the UP must be blocked.
    action, reason = heuristic_decide_detail(
        rpm=rpm, max_rpm=10000.0, gear=5,
        observed_max_gear=6, accel=1.0, brake=0.0, speed_ms=30.0,
        peak_power_rpm=6800.0, rev_limit_rpm=rev_lim,
        rpm_per_speed={6: 30.0},
    )
    assert action == ACTION_HOLD
    assert reason == "up_blocked_unsafe"


def test_upshift_safety_falls_back_to_naive_without_empirical() -> None:
    """No ``rpm_per_speed`` entry for the post-shift gear -> naive
    projection. The same borderline case from the previous test passes
    when empirical data is absent (cold-start behavior)."""
    from fh6shifter.heuristic import (
        HeuristicConfig, heuristic_decide_detail, ACTION_UP,
    )
    rev_lim = 8000.0
    rpm = 0.90 * rev_lim
    action, reason = heuristic_decide_detail(
        rpm=rpm, max_rpm=10000.0, gear=5,
        observed_max_gear=6, accel=1.0, brake=0.0, speed_ms=30.0,
        peak_power_rpm=6800.0, rev_limit_rpm=rev_lim,
        # Empirical dict given but missing entry for gear 6 -> falls back.
        rpm_per_speed={1: 200.0, 2: 150.0},
        cfg=HeuristicConfig(mode="race"),
    )
    assert action == ACTION_UP
    assert reason == "up"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> int:
    tests = [
        test_clean_upshift_scores_positive,
        test_under_rev_upshift_fires_under_rev_component,
        test_over_rev_silent_on_clean_late_shift_brushing_limiter,
        test_over_rev_fires_on_overshoot,
        test_over_rev_fires_on_sustained_at_limiter,
        test_pseudo_redline_hold_fires_over_rev,
        test_missed_upshift_fires_on_stagnant_redline_pseudo,
        test_missed_upshift_silent_when_speed_increasing,
        test_missed_upshift_silent_on_real_shifts,
        test_upshift_rpm_proximity_peaks_at_rev_limit,
        test_upshift_rpm_proximity_zero_below_floor,
        test_upshift_rpm_proximity_zero_on_pseudo_events,
        test_upshift_rpm_proximity_zero_on_downshifts,
        test_throttle_lift_rejects_event,
        test_tick_hitch_rejects_event,
        test_race_end_rejects_event,
        test_shift_lag_penalizes_hunting,
        test_driveline_shock_penalizes_torque_jolt,
        test_config_from_runtime_overrides_defaults,
        test_components_sum_to_total,
        test_recovery_zero_when_no_dip,
        test_clipped_window_rejected,
        test_downshift_landing_in_band_with_brake_rewards,
        test_downshift_landing_no_brake_dampened,
        test_downshift_landing_kickdown_intent_full_weight,
        test_downshift_acceleration_gain_positive_delta_rewards,
        test_downshift_acceleration_gain_negative_delta_clipped,
        test_downshift_acceleration_gain_silent_on_upshifts_and_pseudo,
        test_gear_match_bonus_rewards_shift_toward_optimal,
        test_gear_match_bonus_silent_on_shift_away_from_optimal,
        test_gear_match_bonus_silent_on_cold_start,
        test_wrong_gear_hold_fires_on_pseudo_with_mismatch,
        test_wrong_gear_hold_silent_when_current_matches_optimal,
        test_wrong_gear_hold_silent_on_real_shifts,
        test_wrong_gear_hold_silent_on_cold_start,
        test_downshift_under_band_penalized,
        test_downshift_above_band_penalized,
        test_upshift_does_not_trigger_downshift_landing,
        test_driveline_shock_uses_range,
        test_driveline_shock_torque_range,
        test_rev_limit_unverified_returns_zero,
        test_rev_limit_verified_returned_directly,
        test_rev_limit_uncalibrated_returns_zero,
        test_heuristic_holds_when_uncalibrated,
        test_upshift_safety_uses_empirical_projection_for_tall_overdrive,
        test_upshift_safety_falls_back_to_naive_without_empirical,
    ]
    fails = 0
    for fn in tests:
        try:
            fn()
            print(f"  OK   {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL {fn.__name__}: {e}")
        except Exception as e:
            fails += 1
            print(f"  ERR  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - fails}/{len(tests)} passed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
