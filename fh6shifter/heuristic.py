"""Heuristic shift-decision logic — port of a hand-tuned v8.2 TCU with
RACE / Dynamic / Comfort / Drift profiles.

Used in two places:
  * Training: produces per-tick UP/DOWN/HOLD labels for the supervised
    behavior-cloning loop (via the NULL_ROW heuristic prior).
  * Inference: consulted as the safety floor in DRIVING mode for
    catastrophic over-rev / under-rev cases.

Two-layer API:

  * ``heuristic_decide_detail`` is the **pure decision function** -- no
    state, deterministic from its arguments. Use it from places that
    do not need cooldowns or pedal smoothing (label callers, unit
    tests, replay tools).

  * ``Heuristic`` is the **stateful wrapper** that owns per-car state
    (pedal-smoothing deques, ``last_shift_ms``, ``lock_until_ms``,
    anti-flip-flop direction) and calls the pure function with smoothed
    inputs. One instance per process.

Key invariants:
  - Throttle-dependent upshift threshold (low/mid/wot interpolation)
    so light cruising shifts up earlier than full-throttle pulls.
  - Per-mode upshift target (Race 88%, Dynamic 84%, Comfort variable).
  - Safe downshift math (projected post-shift RPM must stay under
    per-mode max_result_pct of rev limit AND above the 40% min floor).
  - Anti-stall and kickdown branches.
  - Thresholds are fractions of the EMPIRICALLY-VERIFIED ECU rev limit
    (``effective_rev_limit_rpm()``), not FH6's reported engine_max_rpm.
    When uncalibrated, the heuristic returns HOLD with reason
    ``hold_uncalibrated``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque

ACTION_HOLD = 0
ACTION_UP = 1
ACTION_DOWN = 2


# ---------------------------------------------------------------------------
# Mode-specific configuration (ported from virtual_tcu.py v8.2 Cfg)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeProfile:
    """Per-mode thresholds. Mirrors virtual_tcu.py's COMFORT/DYNAMIC/RACE/DRIFT
    constants. RACE is the default."""
    # Variable upshift threshold (interpolated between idle/mid/wot pedal)
    up_pct_idle: float
    up_pct_mid: float
    up_pct_wot: float
    # OR a single high-throttle target (Dynamic/Race style)
    up_target_rpm_pct: float
    up_uses_variable_threshold: bool

    # Downshift triggers
    kickdown_pedal: float
    kickdown_rpm_pct: float
    brake_threshold: float
    coast_down_rpm_pct: float

    # Safe downshift cap (projected post-shift RPM <= this * rev_limit)
    downshift_max_result_pct: float


COMFORT = ModeProfile(
    up_pct_idle=0.38, up_pct_mid=0.55, up_pct_wot=0.78,
    up_target_rpm_pct=0.78, up_uses_variable_threshold=True,
    kickdown_pedal=0.88, kickdown_rpm_pct=0.55,
    brake_threshold=0.45, coast_down_rpm_pct=0.22,
    downshift_max_result_pct=0.75,
)
DYNAMIC = ModeProfile(
    up_pct_idle=0.55, up_pct_mid=0.70, up_pct_wot=0.84,
    up_target_rpm_pct=0.84, up_uses_variable_threshold=False,
    kickdown_pedal=0.65, kickdown_rpm_pct=0.60,
    brake_threshold=0.38, coast_down_rpm_pct=0.28,
    downshift_max_result_pct=0.82,
)
RACE = ModeProfile(
    up_pct_idle=0.60, up_pct_mid=0.75, up_pct_wot=0.88,
    up_target_rpm_pct=0.88, up_uses_variable_threshold=False,
    kickdown_pedal=0.70, kickdown_rpm_pct=0.65,
    brake_threshold=0.35, coast_down_rpm_pct=0.32,
    downshift_max_result_pct=0.86,
)
DRIFT = ModeProfile(
    up_pct_idle=0.90, up_pct_mid=0.90, up_pct_wot=0.90,
    up_target_rpm_pct=0.90, up_uses_variable_threshold=False,
    kickdown_pedal=0.50, kickdown_rpm_pct=0.60,
    brake_threshold=1.00, coast_down_rpm_pct=0.45,   # never brake-downshifts
    downshift_max_result_pct=0.95,
)

_MODE_PROFILES: dict[str, ModeProfile] = {
    "comfort": COMFORT, "dynamic": DYNAMIC, "race": RACE, "drift": DRIFT,
}


@dataclass(frozen=True)
class HeuristicConfig:
    """Top-level heuristic config. Mode-specific thresholds live in
    ModeProfile; this dataclass holds the cross-mode invariants."""
    mode: str = "race"
    # Anti-stall: low RPM + low throttle + low speed -> downshift to recover.
    # Threshold is absolute RPM (independent of rev limit -- engines stall
    # around 1000-1500 RPM regardless of redline).
    anti_stall_rpm: float = 1100.0
    anti_stall_max_throttle: float = 0.10
    anti_stall_max_speed_kmh: float = 20.0
    # Minimum speed for the heuristic to operate (below this, output HOLD).
    min_speed_kmh: float = 12.0
    # Minimum projected post-downshift RPM as fraction of rev_limit.
    # Prevents downshifts that would land in idle range.
    downshift_target_rpm_min_pct: float = 0.40
    # Safe upshift: projected post-shift RPM must exceed this * anti_stall_rpm
    # (i.e. don't upshift into a near-stall RPM).
    safe_upshift_margin: float = 1.30
    # Brake-downshift requires real speed (not crawling).
    brake_min_speed_kmh: float = 50.0
    # Comfort-mode cruise-efficiency upshift threshold (at gear >= 4, light
    # throttle, low RPM -- shift up to save fuel).
    comfort_cruise_up_pct: float = 0.30
    comfort_cruise_pedal_max: float = 0.55
    comfort_cruise_min_gear: int = 3
    # Comfort high-gear kickdown (gear >= 4 + low RPM + meaningful throttle)
    comfort_high_gear_kickdown_rpm_pct: float = 0.45
    comfort_high_gear_kickdown_pedal: float = 0.35

    # Rev-limit bypass for the inference confidence gate. At the limiter
    # the model's argmax wavers between UP and HOLD; confidence never
    # sustains above ``min_shift_confidence`` and every UP gets silently
    # dropped. When current RPM >= this fraction of the verified rev
    # limit AND the model proposes UP, the confidence gate is bypassed.
    upshift_bypass_at_rev_limit_pct: float = 0.88
    # Symmetric DOWN bypass: when RPM <= this fraction of rev limit AND
    # the model proposes DOWN, the engine is unambiguously bogging in a
    # too-tall gear and confidence-wavering must not drop the shift.
    downshift_bypass_at_low_rpm_pct: float = 0.55
    # Anti-flip-flop window (stateful wrapper only). After a shift in
    # one direction, the opposite direction is blocked for this many ms.
    # Same-direction shifts (chained acceleration 1->2->3->4) are
    # unaffected. Breaks near-top-speed oscillation where each individual
    # shift is locally correct but the cycle is degenerate.
    anti_flipflop_ms: int = 1500
    # Top-speed-aware kickdown gate. Refuses DOWNs whose empirical
    # post-shift RPM projection (via per-gear rpm_per_speed) lands
    # above this fraction of rev limit -- the post-DOWN gear would
    # imminently need to UP again. Cold start (no empirical ratios) is
    # a no-op.
    down_imminent_upshift_pct: float = 0.78

    # Cooldowns / grace periods. Caller composes
    # ``lock_until_ms = max(lock_until_ms, now_ms + lock_ms_for_action(...))``
    # The stateful ``Heuristic`` wrapper handles this internally.
    shift_cooldown_ms: int = 150
    kickdown_cooldown_ms: int = 250
    post_shift_grace_ms: int = 350
    post_brake_grace_ms: int = 500
    low_gear_yoyo_lock_ms: int = 800   # extra lock when gear <= 2 (1<->2 yoyo)
    pedal_smooth_samples: int = 6      # caller-side accel/brake smoothing window
    over_rev_limit_pct: float = 1.02   # absolute downshift ceiling

    @classmethod
    def from_runtime(cls, runtime_cfg: dict) -> "HeuristicConfig":
        """Build from runtime.json's `heuristic` section. Unknown keys are
        ignored so adding new fields doesn't break old configs."""
        section = (runtime_cfg or {}).get("heuristic") or {}
        kwargs: dict = {}
        for f in cls.__dataclass_fields__:
            if f in section:
                kwargs[f] = section[f]
        return cls(**kwargs)

    def profile(self) -> ModeProfile:
        return _MODE_PROFILES.get(self.mode.lower(), RACE)


# ---------------------------------------------------------------------------
# Internal helpers (mirror virtual_tcu.py's math)
# ---------------------------------------------------------------------------

def _upshift_threshold(throttle: float, p: ModeProfile) -> float:
    """Throttle-dependent upshift threshold (comfort mode).

    Linear interpolation between idle/mid/wot anchor points. Mirrors
    `TCULogic._upshift_threshold` in virtual_tcu.py.
    """
    if not p.up_uses_variable_threshold:
        return p.up_target_rpm_pct
    if throttle <= 0.50:
        t = throttle / 0.50
        return p.up_pct_idle + (p.up_pct_mid - p.up_pct_idle) * t
    t = (throttle - 0.50) / 0.50
    return p.up_pct_mid + (p.up_pct_wot - p.up_pct_mid) * t


def _project_rpm_after_upshift(current_rpm: float, current_gear: int) -> float:
    """Naive gear-ratio approximation: RPM after upshift = rpm * gear/(gear+1).

    This is correct for cars with uniform gear spacing; for cars with a tall
    overdrive top gear it overestimates. The model learns to compensate via
    its 64-tick context (gear_index_norm + rpm_norm history).
    """
    if current_gear < 1:
        return current_rpm
    return current_rpm * (current_gear / (current_gear + 1))


def _project_rpm_after_downshift(current_rpm: float, current_gear: int) -> float:
    if current_gear <= 1:
        return current_rpm
    return current_rpm * (current_gear / (current_gear - 1))


def _is_downshift_safe(rpm: float, gear: int, rev_limit_rpm: float,
                       speed_kmh: float, cfg: HeuristicConfig,
                       speed_ms: float = 0.0,
                       rpm_per_speed: dict[int, float] | None = None) -> bool:
    """Projected post-shift RPM must be within
    ``[min_useful_rpm, max_allowed_rpm]``.

    When empirical ``rpm_per_speed`` for the post-DOWN gear is available
    and ``speed_ms > 0``, also refuse if the empirical projection lands
    above ``cfg.down_imminent_upshift_pct * rev_limit`` -- the post-DOWN
    gear would imminently need to UP again, producing oscillation. The
    naive projection alone only catches catastrophic over-rev.
    """
    if gear <= 1:
        return False
    # Absolute block: prevents 2nd <-> 1st yo-yo at moderate speed.
    if gear == 2 and speed_kmh > 25.0:
        return False
    projected = _project_rpm_after_downshift(rpm, gear)
    p = cfg.profile()
    max_allowed = rev_limit_rpm * p.downshift_max_result_pct
    min_useful = rev_limit_rpm * cfg.downshift_target_rpm_min_pct
    if not (min_useful < projected < max_allowed):
        return False
    # Top-speed-aware: empirical projection in the post-DOWN gear must
    # not land in the "imminent upshift" zone. Without empirical
    # ratios this gate is a no-op (cold start trusts the naive math).
    if rpm_per_speed and speed_ms > 5.0:
        next_ratio = rpm_per_speed.get(gear - 1, 0.0)
        if next_ratio > 0:
            emp_projected = next_ratio * speed_ms
            if emp_projected > cfg.down_imminent_upshift_pct * rev_limit_rpm:
                return False
    return True


def _project_post_upshift_rpm(
    rpm: float,
    gear: int,
    speed_ms: float,
    rpm_per_speed: dict[int, float] | None,
) -> float:
    """Project the engine RPM after an UP from ``gear`` -> ``gear+1``.

    Empirical-first: when the caller has tracked rpm/speed in gear+1
    long enough to produce a steady-state ratio (and speed is
    meaningful), use that. Falls back to naive ``rpm * gear/(gear+1)``.
    Tall-overdrive top gears (e.g. 6th in a 6-speed cruising car)
    drop RPM far more than the naive formula predicts; without the
    empirical projection an UP that would stall the engine sails
    through the anti-stall safety check.
    """
    next_gear = gear + 1
    if rpm_per_speed and speed_ms > 5.0:
        ratio = rpm_per_speed.get(next_gear, 0.0)
        if ratio > 0:
            return ratio * speed_ms
    return _project_rpm_after_upshift(rpm, gear)


def _is_upshift_safe(
    rpm: float,
    gear: int,
    cfg: HeuristicConfig,
    *,
    speed_ms: float = 0.0,
    rpm_per_speed: dict[int, float] | None = None,
) -> bool:
    """Anti-stall guard for upshifts.

    Mirrors ``_is_downshift_safe``: prefers the empirical per-gear ratio
    in ``rpm_per_speed`` over the naive ``rpm * gear/(gear+1)`` formula
    when meaningful speed + a ratio for the post-shift gear are both
    available. Cold start (no empirical data) falls back to naive.
    """
    projected = _project_post_upshift_rpm(rpm, gear, speed_ms, rpm_per_speed)
    return projected > cfg.anti_stall_rpm * cfg.safe_upshift_margin


def lock_ms_for_action(
    *,
    action: int,
    reason: str,
    gear: int,
    cfg: HeuristicConfig | None = None,
) -> int:
    """Suggested lock duration in ms after emitting `action` with `reason`.

    Caller composes:
        lock_until_ms = max(lock_until_ms, now_ms + lock_ms_for_action(...))

    The 1<->2 yoyo extension (gear <= 2) is applied to UP only -- a low
    downshift already cleared its own anti-stall guards.
    """
    if cfg is None:
        cfg = HeuristicConfig()
    if action == ACTION_HOLD:
        return 0
    if reason == "kickdown":
        base = cfg.kickdown_cooldown_ms + 200
    elif reason == "brake_down":
        base = cfg.post_brake_grace_ms
    elif reason in ("anti_stall", "coast_down", "up", "up_cruise_efficiency"):
        base = cfg.post_shift_grace_ms
    else:
        base = cfg.shift_cooldown_ms
    if action == ACTION_UP and gear <= 2:
        base = max(base, cfg.low_gear_yoyo_lock_ms)
    return int(base)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def heuristic_decide(
    *,
    rpm: float,
    max_rpm: float,
    gear: int,
    observed_max_gear: int,
    accel: float,
    brake: float,
    speed_ms: float,
    peak_power_rpm: float = 0.0,
    rev_limit_rpm: float = 0.0,
    clutch: float = 0.0,
    cfg: HeuristicConfig | None = None,
) -> int:
    """Return only the action (ignoring the reason). Wrapper around
    `heuristic_decide_detail`. Stateless per call.
    """
    return heuristic_decide_detail(
        rpm=rpm, max_rpm=max_rpm, gear=gear,
        observed_max_gear=observed_max_gear,
        accel=accel, brake=brake, speed_ms=speed_ms,
        peak_power_rpm=peak_power_rpm,
        rev_limit_rpm=rev_limit_rpm,
        clutch=clutch, cfg=cfg,
    )[0]


def heuristic_decide_detail(
    *,
    rpm: float,
    max_rpm: float,
    gear: int,
    observed_max_gear: int,
    accel: float,                  # 0..1 (already normalized)
    brake: float,                  # 0..1
    speed_ms: float,
    peak_power_rpm: float = 0.0,
    rev_limit_rpm: float = 0.0,
    clutch: float = 0.0,           # 0..1 (already normalized)
    cfg: HeuristicConfig | None = None,
    # ``rpm_per_speed`` is the per-gear empirical ratio dict (mirrors
    # ``CarState.rpm_per_speed``). When supplied along with meaningful
    # speed the downshift safety check uses real ratios instead of the
    # naive ``rpm * gear/(gear-1)`` formula.
    rpm_per_speed: dict[int, float] | None = None,
) -> tuple[int, str]:
    """Return (action, reason).

    `rev_limit_rpm` is the verified ECU rev limit (from
    features.effective_rev_limit_rpm). Pass 0 to indicate the limit is
    not yet calibrated; the heuristic refuses to act (returns HOLD with
    reason 'hold_uncalibrated') in that state.

    `clutch` is the normalized clutch input (0=engaged drivetrain,
    1=fully disengaged free-rev). When clutch > 0.5 the heuristic
    refuses to act ('hold_clutched') because engine RPM is decoupled
    from wheel speed and RPM-fraction thresholds are meaningless.

    Reasons:
        hold, hold_uncalibrated, hold_clutched, anti_stall, kickdown,
        brake_down, coast_down, up, up_cruise_efficiency,
        up_blocked_unsafe, down_blocked_unsafe
    """
    if cfg is None:
        cfg = HeuristicConfig()

    if max_rpm <= 0 or gear <= 0:
        return ACTION_HOLD, "hold"

    # Strict: no fallback to engine_max_rpm. A verified rev-limit
    # calibration (free-rev ritual) is required before the heuristic
    # produces shift labels.
    if not rev_limit_rpm or rev_limit_rpm <= 0:
        return ACTION_HOLD, "hold_uncalibrated"

    # Clutch-in: drivetrain disengaged. Engine RPM is decoupled from
    # vehicle speed, so any UP/DOWN decision based on RPM-fraction would
    # be meaningless. Refuse to act -- the model then learns to ignore
    # high RPM under clutch.
    if clutch > 0.5:
        return ACTION_HOLD, "hold_clutched"

    p = cfg.profile()
    rpm_pct = rpm / rev_limit_rpm
    speed_kmh = speed_ms * 3.6

    # --- below min speed: heuristic stays out of the way ---------------
    if speed_kmh < cfg.min_speed_kmh and rpm > cfg.anti_stall_rpm:
        return ACTION_HOLD, "hold"

    # --- 1. anti-stall: low RPM + light throttle + crawling speed ------
    if (rpm < cfg.anti_stall_rpm and gear > 1
            and accel < cfg.anti_stall_max_throttle
            and speed_kmh < cfg.anti_stall_max_speed_kmh):
        if _is_downshift_safe(rpm, gear, rev_limit_rpm, speed_kmh, cfg,
                              speed_ms=speed_ms, rpm_per_speed=rpm_per_speed):
            return ACTION_DOWN, "anti_stall"

    # --- 2. brake-into-corner downshift --------------------------------
    if (brake >= p.brake_threshold and gear > 1
            and speed_kmh > cfg.brake_min_speed_kmh):
        if _is_downshift_safe(rpm, gear, rev_limit_rpm, speed_kmh, cfg,
                              speed_ms=speed_ms, rpm_per_speed=rpm_per_speed):
            return ACTION_DOWN, "brake_down"

    # --- 3. Comfort high-gear kickdown ---------------------------------
    # In Comfort, if you're cruising in 4th+ at low RPM and start
    # pressing the gas, downshift to recover responsiveness.
    if (cfg.mode.lower() == "comfort" and gear >= 4
            and rpm_pct < cfg.comfort_high_gear_kickdown_rpm_pct
            and accel >= cfg.comfort_high_gear_kickdown_pedal):
        if _is_downshift_safe(rpm, gear, rev_limit_rpm, speed_kmh, cfg,
                              speed_ms=speed_ms, rpm_per_speed=rpm_per_speed):
            return ACTION_DOWN, "kickdown"

    # --- 4. Standard kickdown (race/dynamic/comfort) -------------------
    if accel >= p.kickdown_pedal and rpm_pct < p.kickdown_rpm_pct and gear > 1:
        if _is_downshift_safe(rpm, gear, rev_limit_rpm, speed_kmh, cfg,
                              speed_ms=speed_ms, rpm_per_speed=rpm_per_speed):
            return ACTION_DOWN, "kickdown"

    # --- 5. Upshift: race/dynamic/drift use a fixed target, comfort  ---
    #       uses a throttle-dependent variable target.                  -
    up_pct = _upshift_threshold(accel, p)

    # Race/Dynamic: skip upshift entirely under light throttle (coast /
    # decelerate; no point shifting up).
    if (not p.up_uses_variable_threshold) and accel < 0.20:
        pass  # fall through to coast logic below
    elif (rpm_pct >= up_pct
            and gear < max(observed_max_gear, 1)):
        # Anti-stall safety check: refuse UPs whose post-shift RPM
        # would drop near the stall point. The "land in the power
        # band" requirement is delegated to the reward signal
        # (``upshift_rpm_proximity`` + ``under_rev_up`` in reward.py).
        if not _is_upshift_safe(rpm, gear, cfg,
                                speed_ms=speed_ms,
                                rpm_per_speed=rpm_per_speed):
            return ACTION_HOLD, "up_blocked_unsafe"
        return ACTION_UP, "up"

    # --- 6. Comfort cruise-efficiency upshift --------------------------
    # In Comfort, at moderate gears with light throttle + low-ish RPM,
    # shift up to lower revs for fuel economy.
    if (cfg.mode.lower() == "comfort"
            and gear >= cfg.comfort_cruise_min_gear
            and gear < max(observed_max_gear, 1)
            and accel <= cfg.comfort_cruise_pedal_max
            and rpm_pct >= cfg.comfort_cruise_up_pct
            and rpm_pct < 0.50):
        if _is_upshift_safe(rpm, gear, cfg,
                            speed_ms=speed_ms,
                            rpm_per_speed=rpm_per_speed):
            return ACTION_UP, "up_cruise_efficiency"

    # --- 7. Coast-down: light pedal, falling RPM -> downshift ----------
    if (accel < 0.05 and brake < 0.05
            and rpm_pct < p.coast_down_rpm_pct
            and gear > 1 and speed_kmh > cfg.brake_min_speed_kmh):
        if _is_downshift_safe(rpm, gear, rev_limit_rpm, speed_kmh, cfg,
                              speed_ms=speed_ms, rpm_per_speed=rpm_per_speed):
            return ACTION_DOWN, "coast_down"

    return ACTION_HOLD, "hold"


# ---------------------------------------------------------------------------
# Stateful wrapper (v8.2-faithful: per-car pedal smoothing + shift lock)
# ---------------------------------------------------------------------------

@dataclass
class _PerCarHeuristicState:
    """Per-car state owned by ``Heuristic``. Internal."""
    accel_history: Deque[float] = field(default_factory=lambda: deque(maxlen=6))
    brake_history: Deque[float] = field(default_factory=lambda: deque(maxlen=6))
    last_shift_ms: int = 0
    lock_until_ms: int = 0
    # Last emitted shift direction (ACTION_UP / ACTION_DOWN / HOLD).
    # Used by the anti-flip-flop check in ``Heuristic.decide``: an
    # opposite-direction shift within ``cfg.anti_flipflop_ms`` returns
    # HOLD with reason "anti_flipflop". Same-direction shifts are not
    # gated (chained acceleration 1->2->3->4 is legitimate).
    last_shift_direction: int = 0  # 0=HOLD/none, 1=UP, 2=DOWN


class Heuristic:
    """Stateful wrapper around ``heuristic_decide_detail``.

    One instance per process, per-car state in ``_state_by_car``.
    Callers pass ``car_ordinal`` and ``now_ms`` on every ``decide``
    call; the class handles pedal smoothing, the post-shift lock
    window, and the anti-flip-flop direction lock.
    """

    def __init__(self, cfg: HeuristicConfig | None = None):
        self.cfg: HeuristicConfig = cfg or HeuristicConfig()
        self._state_by_car: dict[int, _PerCarHeuristicState] = {}

    def reset(self, car_ordinal: int | None = None) -> None:
        """Drop per-car state. Pass ``None`` to wipe every car."""
        if car_ordinal is None:
            self._state_by_car.clear()
        else:
            self._state_by_car.pop(car_ordinal, None)

    def _get_state(self, car_ordinal: int) -> _PerCarHeuristicState:
        st = self._state_by_car.get(car_ordinal)
        if st is None:
            n = max(1, int(self.cfg.pedal_smooth_samples))
            st = _PerCarHeuristicState(
                accel_history=deque(maxlen=n),
                brake_history=deque(maxlen=n),
            )
            self._state_by_car[car_ordinal] = st
        return st

    def lock_state(self, car_ordinal: int, now_ms: int) -> tuple[bool, int]:
        """Returns ``(locked, lock_until_ms)`` for the car at ``now_ms``."""
        st = self._state_by_car.get(car_ordinal)
        if st is None:
            return False, 0
        return now_ms < st.lock_until_ms, st.lock_until_ms

    def decide(
        self,
        *,
        car_ordinal: int,
        now_ms: int,
        rpm: float,
        max_rpm: float,
        gear: int,
        observed_max_gear: int,
        accel: float,
        brake: float,
        speed_ms: float,
        peak_power_rpm: float = 0.0,
        rev_limit_rpm: float = 0.0,
        clutch: float = 0.0,
        rpm_per_speed: dict[int, float] | None = None,
    ) -> tuple[int, str]:
        """Decide an action for this tick, with cooldown + pedal-smoothing."""
        st = self._get_state(car_ordinal)

        # Push to pedal-smoothing deques first so history is continuous
        # across lock windows.
        st.accel_history.append(float(accel))
        st.brake_history.append(float(brake))

        if now_ms < st.lock_until_ms:
            return ACTION_HOLD, "post_shift_lock"

        accel_smoothed = sum(st.accel_history) / len(st.accel_history)
        brake_smoothed = sum(st.brake_history) / len(st.brake_history)

        action, reason = heuristic_decide_detail(
            rpm=rpm, max_rpm=max_rpm, gear=gear,
            observed_max_gear=observed_max_gear,
            accel=accel_smoothed, brake=brake_smoothed,
            speed_ms=speed_ms,
            peak_power_rpm=peak_power_rpm,
            rev_limit_rpm=rev_limit_rpm,
            clutch=clutch,
            cfg=self.cfg,
            rpm_per_speed=rpm_per_speed,
        )

        # Anti-flip-flop: refuse opposite-direction shifts within the
        # configured window. UP-after-UP and DOWN-after-DOWN are not
        # gated -- chained acceleration (1->2->3->4) is legitimate.
        if (action != ACTION_HOLD
                and st.last_shift_direction != 0
                and st.last_shift_direction != action
                and (int(now_ms) - st.last_shift_ms) < self.cfg.anti_flipflop_ms):
            return ACTION_HOLD, "anti_flipflop"

        if action != ACTION_HOLD:
            lock_ms = lock_ms_for_action(
                action=action, reason=reason, gear=gear, cfg=self.cfg)
            st.last_shift_ms = int(now_ms)
            st.lock_until_ms = int(now_ms) + lock_ms
            st.last_shift_direction = action

        return action, reason
