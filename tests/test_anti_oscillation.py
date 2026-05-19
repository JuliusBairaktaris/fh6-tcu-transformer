"""Anti-flip-flop + top-speed-aware kickdown gates.

Run via:
    uv run python -m tests.test_anti_oscillation     # standalone
    pytest tests/test_anti_oscillation.py            # with pytest

Both gates target the gear 6<->7 oscillation case where each
individual shift is locally correct by the heuristic thresholds but
the cycle is degenerate. The anti-flip-flop lock blocks
opposite-direction shifts within a window after any emitted shift;
the imminent-upshift gate refuses kickdowns whose post-DOWN gear
would steady at >= 0.78 of the rev limit (where the heuristic would
immediately UP again).
"""

from __future__ import annotations

import numpy as np

from fh6shifter.heuristic import (
    ACTION_DOWN,
    ACTION_HOLD,
    ACTION_UP,
    Heuristic,
    HeuristicConfig,
    _is_downshift_safe,
)


# Empirical ratios for car 3852 (Honda Beat, top-speed-tuned 7-speed).
_RATIOS_3852 = {1: 445.1, 2: 296.9, 3: 221.7, 4: 177.7, 5: 146.4, 6: 122.9, 7: 106.2}
_REV_LIM_3852 = 9100.0
_MAX_RPM_3852 = 10000.0
_PEAK_3852 = 8500.0  # cold fallback ~= 0.85 * engine_max_rpm


# ---------------------------------------------------------------------------
# Anti-flip-flop
# ---------------------------------------------------------------------------

def _redline_up_at(gear: int) -> dict:
    """Build a decide() kwarg dict for a redline UP scenario."""
    rpm = 0.92 * _REV_LIM_3852  # 8372, well past 0.88 race up_target
    speed_ms = rpm / _RATIOS_3852[gear]
    return dict(
        car_ordinal=3852, rpm=rpm, max_rpm=_MAX_RPM_3852, gear=gear,
        observed_max_gear=7, accel=1.0, brake=0.0, speed_ms=speed_ms,
        peak_power_rpm=_PEAK_3852, rev_limit_rpm=_REV_LIM_3852,
        clutch=0.0, rpm_per_speed=_RATIOS_3852,
    )


def _kickdown_down_at(gear: int) -> dict:
    """Build a decide() kwarg dict for a low-RPM-WOT kickdown scenario."""
    # 0.55 of rev_limit is below race kickdown_rpm_pct=0.65 and the
    # standard race race kickdown fires here (accel >= 0.70).
    rpm = 0.55 * _REV_LIM_3852  # 5005
    speed_ms = rpm / _RATIOS_3852[gear]
    return dict(
        car_ordinal=3852, rpm=rpm, max_rpm=_MAX_RPM_3852, gear=gear,
        observed_max_gear=7, accel=1.0, brake=0.0, speed_ms=speed_ms,
        peak_power_rpm=_PEAK_3852, rev_limit_rpm=_REV_LIM_3852,
        clutch=0.0, rpm_per_speed=_RATIOS_3852,
    )


def test_opposite_direction_within_window_blocked() -> None:
    """UP fires, DOWN proposal after the 350 ms post-shift grace but
    still within the 1500 ms anti-flipflop window -> blocked."""
    cfg = HeuristicConfig()
    heur = Heuristic(cfg)

    # Fire UP at gear 5 (no low-gear yoyo lock). post_shift_grace_ms=350
    # so subsequent shifts are locked until t=10350.
    action_up, reason_up = heur.decide(now_ms=10000, **_redline_up_at(5))
    assert action_up == ACTION_UP, f"setup: UP must fire, got {action_up} ({reason_up})"

    # 600 ms later: past the 350 ms post-shift lock, but inside the
    # 1500 ms anti-flipflop window. Opposite direction -> blocked.
    action_dn, reason_dn = heur.decide(now_ms=10600, **_kickdown_down_at(6))
    assert action_dn == ACTION_HOLD, action_dn
    assert reason_dn == "anti_flipflop", reason_dn


def test_opposite_direction_after_window_fires() -> None:
    """UP fires, DOWN proposal after 1500ms -> allowed."""
    cfg = HeuristicConfig()
    heur = Heuristic(cfg)

    action_up, _ = heur.decide(now_ms=10000, **_redline_up_at(5))
    assert action_up == ACTION_UP

    # 1600 ms later (past 1500 ms window) -> DOWN allowed.
    # Use gear 4 so post_shift_grace_ms lock doesn't apply (it's
    # car-level state but the lock_until_ms is 350 ms after the UP).
    action_dn, reason_dn = heur.decide(now_ms=11600, **_kickdown_down_at(4))
    # Note: gear 4 kickdown projection = ratios[3]*speed_ms. With
    # rpm=5005 in gear 4, speed=28.17, proj=222*28.17=6253 = 0.687
    # of rev_lim 9100 = 68.7%. Below the 0.78 imminent-upshift gate
    # so this fires.
    assert action_dn == ACTION_DOWN, (action_dn, reason_dn)


def test_same_direction_chain_unaffected() -> None:
    """UP -> UP within window must still fire (chained acceleration).

    Use gear 3 -> 4 to skip the 800 ms low-gear-yoyo lock (gear<=2 UP
    bumps the lock to at least 800 ms).
    """
    cfg = HeuristicConfig()
    heur = Heuristic(cfg)

    action1, reason1 = heur.decide(now_ms=10000, **_redline_up_at(3))
    assert action1 == ACTION_UP, (action1, reason1)

    # 500 ms later, gear 4 also at redline -> another UP.
    # post_shift_grace_ms=350 lock has expired; same-direction chain
    # must pass anti-flipflop.
    action2, reason2 = heur.decide(now_ms=10500, **_redline_up_at(4))
    assert action2 == ACTION_UP, (action2, reason2)


# ---------------------------------------------------------------------------
# Top-speed-aware kickdown gate (_is_downshift_safe imminent_upshift check)
# ---------------------------------------------------------------------------

def test_downshift_blocked_when_post_gear_would_imminently_upshift() -> None:
    """Gear 7 -> 6 at high speed where empirical post-DOWN RPM in gear
    6 lands above 0.78 * rev_limit. Must be blocked by the
    imminent-upshift gate."""
    cfg = HeuristicConfig()
    # gear 7 at 58 m/s -> RPM 106*58 = 6190.
    # Project DOWN to gear 6: 123*58 = 7134 = 78.4% of 9100. > 78% gate.
    safe = _is_downshift_safe(
        rpm=6190.0, gear=7, rev_limit_rpm=_REV_LIM_3852,
        speed_kmh=58.0 * 3.6, cfg=cfg,
        speed_ms=58.0, rpm_per_speed=_RATIOS_3852,
    )
    assert not safe, "post-DOWN gear 6 at 58 m/s would imminently UP -> must block"


def test_downshift_allowed_at_normal_speed() -> None:
    """Gear 7 -> 6 at 40 m/s lands well below 0.78 -> allowed."""
    cfg = HeuristicConfig()
    # Project DOWN to gear 6: 123*40 = 4920 = 54% of 9100. Below 0.78.
    safe = _is_downshift_safe(
        rpm=4248.0, gear=7, rev_limit_rpm=_REV_LIM_3852,
        speed_kmh=40.0 * 3.6, cfg=cfg,
        speed_ms=40.0, rpm_per_speed=_RATIOS_3852,
    )
    assert safe, "post-DOWN gear 6 at 40 m/s lands at 54% rev_limit -> must allow"


def test_downshift_naive_path_when_no_empirical_ratios() -> None:
    """Without rpm_per_speed the imminent-upshift gate is a no-op;
    only the original naive max_allowed / min_useful check applies."""
    cfg = HeuristicConfig()
    safe = _is_downshift_safe(
        rpm=6190.0, gear=7, rev_limit_rpm=_REV_LIM_3852,
        speed_kmh=58.0 * 3.6, cfg=cfg,
        speed_ms=58.0, rpm_per_speed=None,
    )
    # naive proj = 6190 * 7/6 = 7222. max_allowed = 0.86*9100 = 7826.
    # min_useful = 0.40*9100 = 3640. Both satisfied -> safe.
    assert safe, "naive projection should clear without imminent-upshift gate"


def test_downshift_still_blocked_by_max_allowed_overrev() -> None:
    """The classic over-rev block must still fire (catastrophic
    downshift cap takes precedence over imminent-upshift fine-tuning)."""
    cfg = HeuristicConfig()
    # gear 3 -> 2 at very high RPM: 8500 * 3/2 = 12750 > max_allowed.
    safe = _is_downshift_safe(
        rpm=8500.0, gear=3, rev_limit_rpm=_REV_LIM_3852,
        speed_kmh=8500.0 / 221.7 * 3.6, cfg=cfg,
        speed_ms=8500.0 / 221.7, rpm_per_speed=_RATIOS_3852,
    )
    assert not safe, "12750 RPM projected post-DOWN must block (over-rev)"


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

def main() -> int:
    tests = [
        test_opposite_direction_within_window_blocked,
        test_opposite_direction_after_window_fires,
        test_same_direction_chain_unaffected,
        test_downshift_blocked_when_post_gear_would_imminently_upshift,
        test_downshift_allowed_at_normal_speed,
        test_downshift_naive_path_when_no_empirical_ratios,
        test_downshift_still_blocked_by_max_allowed_overrev,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            print(f"FAIL: {t.__name__}: {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: {t.__name__}: {type(e).__name__}: {e}")
            failed += 1
        else:
            print(f"PASS: {t.__name__}")
    if failed:
        print(f"\n{failed} test(s) failed.")
        return 1
    print("\nALL GREEN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
