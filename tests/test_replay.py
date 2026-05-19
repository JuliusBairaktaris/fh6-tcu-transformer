"""Tests for fh6shifter.rl.replay."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from fh6shifter.rl.replay import PrioritizedReplayBuffer, Transition


def _mk_transition(*, action: int, reward: float, car: int = 100, seed: int = 0,
                    context: int = 8, feature_dim: int = 4) -> Transition:
    rng = np.random.default_rng(seed)
    return Transition(
        state_seq=rng.standard_normal((context, feature_dim), dtype=np.float32),
        car_ordinal=car,
        ordinal_row=1,
        drivetrain_id=1,
        class_id=3,
        scalars=np.zeros(5, dtype=np.float32),
        action=action,
        reward=reward,
        components={"base": 0.5, "over_rev": reward - 0.5},
        mode="proposing",
        timestamp=1234567890.0 + seed,
        pseudo=False,
    )


def test_add_and_size() -> None:
    buf = PrioritizedReplayBuffer(capacity=4, context=8, feature_dim=4)
    assert len(buf) == 0
    for i in range(3):
        buf.add(_mk_transition(action=i % 3, reward=0.1 * i, seed=i))
    assert len(buf) == 3
    assert not buf.is_full


def test_capacity_wraps() -> None:
    buf = PrioritizedReplayBuffer(capacity=3, context=8, feature_dim=4)
    for i in range(7):
        buf.add(_mk_transition(action=i % 3, reward=float(i), seed=i))
    assert len(buf) == 3
    assert buf.is_full
    # The 3 surviving rewards should be the latest 3 (4, 5, 6)
    sample = buf.sample(100)
    rewards = set(float(r) for r in sample["reward"])
    assert rewards.issubset({4.0, 5.0, 6.0})


def test_priorities_drive_sampling() -> None:
    """Insert N transitions, set one priority MUCH higher, confirm it's sampled
    far more often than the rest."""
    buf = PrioritizedReplayBuffer(capacity=20, context=8, feature_dim=4, seed=42)
    for i in range(20):
        buf.add(_mk_transition(action=i % 3, reward=0.0, seed=i))
    # Boost priority of index 5
    buf.update_priorities(np.array([5]), np.array([100.0]))
    sample = buf.sample(2000)
    counts = np.bincount(sample["indices"], minlength=20)
    # Index 5 should dominate (it has |TD|^alpha = 100^0.6 ~ 16x baseline)
    assert counts[5] > 5 * counts.mean(), \
        f"index 5 should be sampled disproportionately; got counts={counts.tolist()}"


def test_is_weight_in_range() -> None:
    buf = PrioritizedReplayBuffer(capacity=10, context=8, feature_dim=4, seed=1)
    for i in range(10):
        buf.add(_mk_transition(action=i % 3, reward=float(i), seed=i))
    sample = buf.sample(50)
    w = sample["is_weight"]
    assert w.min() > 0.0
    assert w.max() <= 1.0 + 1e-6


def test_beta_anneal() -> None:
    buf = PrioritizedReplayBuffer(capacity=100, context=8, feature_dim=4,
                                   beta_start=0.4, beta_end=1.0, beta_anneal_events=100)
    assert math.isclose(buf.beta(0), 0.4, abs_tol=1e-6)
    assert math.isclose(buf.beta(50), 0.7, abs_tol=1e-6)
    assert math.isclose(buf.beta(100), 1.0, abs_tol=1e-6)
    assert math.isclose(buf.beta(500), 1.0, abs_tol=1e-6)


def test_per_car_counts() -> None:
    buf = PrioritizedReplayBuffer(capacity=20, context=8, feature_dim=4)
    cars = [100, 100, 100, 200, 200, 300]
    for i, c in enumerate(cars):
        buf.add(_mk_transition(action=1, reward=0.0, car=c, seed=i))
    counts = buf.per_car_counts()
    assert counts == {100: 3, 200: 2, 300: 1}


def test_persistence_round_trip() -> None:
    buf = PrioritizedReplayBuffer(capacity=8, context=4, feature_dim=3)
    rewards_in = []
    for i in range(5):
        t = _mk_transition(action=i % 3, reward=0.1 * i, seed=i,
                            context=4, feature_dim=3)
        buf.add(t)
        rewards_in.append(t.reward)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "shifts.parquet"
        buf.save(path)
        assert path.exists()
        buf2 = PrioritizedReplayBuffer.load(path, context=4, feature_dim=3,
                                              capacity=8)
        assert len(buf2) == 5
        # Reload preserves the reward column (priorities reset to floor)
        sample = buf2.sample(50)
        rewards_out = set(float(r) for r in sample["reward"])
        for r in rewards_in:
            # Float round-trip; allow tiny tolerance via rounded check
            assert any(abs(r - ro) < 1e-5 for ro in rewards_out), \
                f"reward {r} missing in {rewards_out}"


def test_persistence_empty_buffer() -> None:
    buf = PrioritizedReplayBuffer(capacity=8, context=4, feature_dim=3)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "shifts.parquet"
        buf.save(path)
        buf2 = PrioritizedReplayBuffer.load(path, context=4, feature_dim=3,
                                              capacity=8)
        assert len(buf2) == 0


def test_snapshot_recent_rewards_ordering() -> None:
    """snapshot_recent_rewards should return events newest-first."""
    buf = PrioritizedReplayBuffer(capacity=10, context=4, feature_dim=3)
    for i in range(5):
        buf.add(_mk_transition(action=i % 3, reward=float(i), seed=i,
                                context=4, feature_dim=3))
    snap = buf.snapshot_recent_rewards(n=5)
    rewards = [s["reward"] for s in snap]
    assert rewards == [4.0, 3.0, 2.0, 1.0, 0.0], \
        f"expected newest-first ordering, got {rewards}"


def test_new_transition_gets_max_priority() -> None:
    """Newly-added events inherit the max current priority so they're sampled
    at least once. Use floor=1e-4 here so a deliberate priority spread shows up
    (the default floor=0.1 would clamp the spread away)."""
    buf = PrioritizedReplayBuffer(capacity=20, context=4, feature_dim=3,
                                    seed=7, priority_floor=1e-4)
    for i in range(10):
        buf.add(_mk_transition(action=1, reward=0.0, seed=i, context=4, feature_dim=3))
    # Crush most priorities to the floor; leave index 3 high so it becomes max.
    buf.update_priorities(np.arange(10), np.full(10, 1e-3))
    buf.update_priorities(np.array([3]), np.array([10.0]))
    buf.add(_mk_transition(action=2, reward=99.0, seed=99, context=4, feature_dim=3))
    # The newly-added transition (index 10) inherits index 3's max priority.
    # Both should be sampled far more often than the 9 floor-priority ones.
    sample = buf.sample(2000)
    counts = np.bincount(sample["indices"], minlength=11)
    floor_mean = counts[[0, 1, 2, 4, 5, 6, 7, 8, 9]].mean()
    assert counts[10] > floor_mean * 5, \
        f"new entry should dominate floor entries; got counts={counts.tolist()}"


def main() -> int:
    tests = [
        test_add_and_size,
        test_capacity_wraps,
        test_priorities_drive_sampling,
        test_is_weight_in_range,
        test_beta_anneal,
        test_per_car_counts,
        test_persistence_round_trip,
        test_persistence_empty_buffer,
        test_snapshot_recent_rewards_ordering,
        test_new_transition_gets_max_priority,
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
