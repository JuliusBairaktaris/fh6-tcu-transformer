"""Prioritized replay buffer for per-shift events.

Capacity is small (default 4096 events; at 60-120 admitted events/hr that's
35-70 hours of driving). Designed for the access pattern of online RL with
sparse signals, NOT for high-volume per-step replay.

Data layout: parallel arrays per field. State sequences are stored as a
single [N, T, F] float32 ndarray, which is the dominant memory cost
(4096 * 64 * 13 * 4 = ~13.5 MB at the default capacity).

Persistence: parquet round-trip. The `state_seq` field is serialized as a
list-of-floats column (pyarrow's list<float32>). On reload, priorities are
reset to a uniform floor so a long pause doesn't make the buffer over-bias
toward whichever transitions were stale when we shut down.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Transition dataclass (one event)
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    """One admitted shift event ready for replay.

    state_seq is the [T, F] context window fed to the model at decision
    time (the same shape the supervised loop uses). Reward is the scalar
    output of fh6shifter.reward.compute_reward. components is the
    per-component breakdown for dashboard surface.

    `is_heuristic_row` controls whether the model should route this transition
    through NULL_ROW (=0) or through the car's assigned row. heuristic routing is
    reserved for the BC-distillation phase, not for real events.
    """
    state_seq: np.ndarray      # [T, F] float32
    car_ordinal: int
    ordinal_row: int           # row id in the ordinal embedding table
    drivetrain_id: int
    class_id: int
    scalars: np.ndarray        # [5] float32
    action: int                # 0/1/2
    reward: float
    components: dict           # str -> float; dashboard surface only
    mode: str                  # "observing" | "proposing" | "driving"
    timestamp: float           # wall time at admission
    pseudo: bool = False
    is_heuristic_row: bool = False


# ---------------------------------------------------------------------------
# Prioritized replay buffer
# ---------------------------------------------------------------------------

class PrioritizedReplayBuffer:
    """PER with priority = (|TD-error| + eps) ** alpha.

    Sampling is uniform-by-priority weight, with importance-sampling weight
    (N * P(i))^(-beta) returned alongside so the trainer can correct bias.

    Beta anneals linearly from beta_start to beta_end over
    beta_anneal_events admitted events. After that, beta stays at beta_end.
    """

    def __init__(
        self,
        *,
        capacity: int,
        context: int,
        feature_dim: int,
        scalar_dim: int = 5,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_anneal_events: int = 2000,
        priority_eps: float = 1e-3,
        priority_floor: float = 0.1,
        seed: int = 0,
    ):
        self.capacity = capacity
        self.context = context
        self.feature_dim = feature_dim
        self.scalar_dim = scalar_dim
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_anneal_events = beta_anneal_events
        self.priority_eps = priority_eps
        self.priority_floor = priority_floor
        self._rng = np.random.default_rng(seed)

        # Storage
        self._states = np.zeros((capacity, context, feature_dim), dtype=np.float32)
        self._scalars = np.zeros((capacity, scalar_dim), dtype=np.float32)
        self._ord_row = np.zeros(capacity, dtype=np.int32)
        self._drivetrain = np.zeros(capacity, dtype=np.int8)
        self._cls = np.zeros(capacity, dtype=np.int8)
        self._action = np.zeros(capacity, dtype=np.int8)
        self._reward = np.zeros(capacity, dtype=np.float32)
        self._car_ordinal = np.zeros(capacity, dtype=np.int32)
        self._priority = np.zeros(capacity, dtype=np.float32)
        self._pseudo = np.zeros(capacity, dtype=np.bool_)
        self._is_heuristic = np.zeros(capacity, dtype=np.bool_)
        # Sidecar (not used in sampling, but kept for parquet round-trip)
        self._mode: list[str] = ["observing"] * capacity
        self._components: list[dict] = [{} for _ in range(capacity)]
        self._timestamp = np.zeros(capacity, dtype=np.float64)

        self._size = 0
        self._cursor = 0
        self._n_added = 0

    # ---- properties ------------------------------------------------------

    def __len__(self) -> int:
        return self._size

    @property
    def is_full(self) -> bool:
        return self._size >= self.capacity

    def beta(self, events_seen: int | None = None) -> float:
        n = events_seen if events_seen is not None else self._n_added
        if self.beta_anneal_events <= 0:
            return self.beta_end
        frac = min(1.0, n / self.beta_anneal_events)
        return self.beta_start + frac * (self.beta_end - self.beta_start)

    # ---- mutation --------------------------------------------------------

    def add(self, t: Transition, initial_priority: float | None = None) -> int:
        """Insert one transition. Returns the storage index used."""
        if t.state_seq.shape != (self.context, self.feature_dim):
            raise ValueError(
                f"state_seq shape {t.state_seq.shape} != "
                f"({self.context}, {self.feature_dim})"
            )
        i = self._cursor
        self._states[i] = t.state_seq
        sc = np.asarray(t.scalars, dtype=np.float32)
        if sc.shape != (self.scalar_dim,):
            # Pad or trim
            padded = np.zeros(self.scalar_dim, dtype=np.float32)
            padded[: min(sc.size, self.scalar_dim)] = sc[: min(sc.size, self.scalar_dim)]
            sc = padded
        self._scalars[i] = sc
        self._ord_row[i] = t.ordinal_row
        self._drivetrain[i] = t.drivetrain_id
        self._cls[i] = min(int(t.class_id), 127)
        self._action[i] = t.action
        self._reward[i] = t.reward
        self._car_ordinal[i] = t.car_ordinal
        self._pseudo[i] = t.pseudo
        self._is_heuristic[i] = t.is_heuristic_row
        self._mode[i] = t.mode
        self._components[i] = dict(t.components)
        self._timestamp[i] = t.timestamp

        # New transitions get the max priority seen so far, so they're sampled
        # at least once and their TD error can update the real priority.
        if initial_priority is not None:
            p = float(initial_priority)
        else:
            p = float(self._priority[: self._size].max()) if self._size > 0 else 1.0
        self._priority[i] = max(p, self.priority_floor)

        self._cursor = (self._cursor + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self._n_added += 1
        return i

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Recompute priorities from new TD errors. Both arrays parallel."""
        pri = (np.abs(td_errors).astype(np.float32) + self.priority_eps) ** self.alpha
        pri = np.maximum(pri, self.priority_floor)
        self._priority[indices] = pri

    # ---- sampling --------------------------------------------------------

    def sample(self, batch_size: int) -> dict:
        """Return a batch of `batch_size` transitions with PER weights.

        Returns dict with keys:
            indices       [B] int64
            states        [B, T, F] float32
            scalars       [B, scalar_dim] float32
            ord_row       [B] int64
            drivetrain    [B] int64
            cls           [B] int64
            action        [B] int64
            reward        [B] float32
            is_weight     [B] float32   importance-sampling weight
            pseudo        [B] bool
            is_heuristic  [B] bool
            car_ordinal   [B] int64
        """
        if self._size == 0:
            raise RuntimeError("sample() on empty buffer")
        n = self._size
        pri = self._priority[:n]
        psum = float(pri.sum())
        if not np.isfinite(psum) or psum <= 0:
            # Degenerate priorities; fall back to uniform
            probs = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            probs = (pri.astype(np.float64) / psum)
            # np.random.Generator.choice is strict that probs sum to 1.0; FP
            # division can leave a tiny epsilon gap. Renormalize via the
            # largest entry so the sum is exact.
            drift = 1.0 - probs.sum()
            if abs(drift) > 1e-12:
                k = int(np.argmax(probs))
                probs[k] += drift
        # Sample with replacement (PER allows it; the IS weight corrects bias)
        idx = self._rng.choice(n, size=batch_size, replace=True, p=probs)
        beta = self.beta()
        # IS weight: w_i = (N * P(i)) ^ (-beta), normalized by max for stability
        w = (n * probs[idx]) ** (-beta)
        w = w / max(w.max(), 1e-9)
        return {
            "indices": idx.astype(np.int64),
            "states": self._states[idx].copy(),
            "scalars": self._scalars[idx].copy(),
            "ord_row": self._ord_row[idx].astype(np.int64),
            "drivetrain": self._drivetrain[idx].astype(np.int64),
            "cls": self._cls[idx].astype(np.int64),
            "action": self._action[idx].astype(np.int64),
            "reward": self._reward[idx].copy(),
            "is_weight": w.astype(np.float32),
            "pseudo": self._pseudo[idx].copy(),
            "is_heuristic": self._is_heuristic[idx].copy(),
            "car_ordinal": self._car_ordinal[idx].astype(np.int64),
        }

    # ---- introspection ---------------------------------------------------

    def per_car_counts(self) -> dict[int, int]:
        if self._size == 0:
            return {}
        ords = self._car_ordinal[: self._size]
        unique, counts = np.unique(ords, return_counts=True)
        return {int(o): int(c) for o, c in zip(unique, counts)}

    def mean_priority(self) -> float:
        if self._size == 0:
            return 0.0
        return float(self._priority[: self._size].mean())

    def oldest_timestamp(self) -> float | None:
        if self._size == 0:
            return None
        return float(self._timestamp[: self._size].min())

    def snapshot_recent_rewards(self, n: int = 100) -> list[dict]:
        """Last-N events for dashboard reward-histogram panel."""
        if self._size == 0:
            return []
        # Walk backward from cursor; the cursor points at the NEXT slot to
        # overwrite, so the most recent slot is (cursor - 1) % capacity.
        out: list[dict] = []
        for k in range(n):
            slot = (self._cursor - 1 - k) % self.capacity
            if k >= self._size:
                break
            out.append({
                "reward": float(self._reward[slot]),
                "action": int(self._action[slot]),
                "components": dict(self._components[slot]),
                "pseudo": bool(self._pseudo[slot]),
                "car_ordinal": int(self._car_ordinal[slot]),
                "timestamp": float(self._timestamp[slot]),
                "mode": self._mode[slot],
            })
        return out

    # ---- persistence -----------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Atomic parquet write of the full buffer state.

        Lossy fields: priorities are NOT persisted (they reset to floor on
        reload by design; see module docstring). Components dict is kept
        as JSON strings.
        """
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self._size == 0:
            # Write an empty file so reload semantics stay consistent
            schema = pa.schema([
                ("car_ordinal", pa.int32()),
                ("action", pa.int8()),
                ("reward", pa.float32()),
            ])
            tmp = p.with_suffix(p.suffix + ".tmp")
            pq.write_table(pa.Table.from_pydict(
                {"car_ordinal": [], "action": [], "reward": []}, schema=schema), tmp)
            tmp.replace(p)
            return
        n = self._size
        # Flatten state arrays into lists (parquet list column)
        states_flat = [self._states[i].flatten().tolist() for i in range(n)]
        scalars_flat = [self._scalars[i].tolist() for i in range(n)]
        components_json = [json.dumps(self._components[i]) for i in range(n)]
        modes = list(self._mode[:n])
        table = pa.table({
            "state_seq": states_flat,
            "context": [self.context] * n,
            "feature_dim": [self.feature_dim] * n,
            "scalars": scalars_flat,
            "ord_row": self._ord_row[:n].tolist(),
            "drivetrain_id": self._drivetrain[:n].tolist(),
            "class_id": self._cls[:n].tolist(),
            "action": self._action[:n].tolist(),
            "reward": self._reward[:n].tolist(),
            "car_ordinal": self._car_ordinal[:n].tolist(),
            "pseudo": self._pseudo[:n].tolist(),
            "is_heuristic": self._is_heuristic[:n].tolist(),
            "mode": modes,
            "components": components_json,
            "timestamp": self._timestamp[:n].tolist(),
        })
        tmp = p.with_suffix(p.suffix + ".tmp")
        pq.write_table(table, tmp, compression="snappy")
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path, *, context: int, feature_dim: int,
             scalar_dim: int = 5, **kwargs) -> "PrioritizedReplayBuffer":
        """Reload a saved buffer. Priorities reset to the floor."""
        import json
        import pyarrow.parquet as pq

        p = Path(path)
        capacity = kwargs.pop("capacity", 4096)
        buf = cls(capacity=capacity, context=context, feature_dim=feature_dim,
                  scalar_dim=scalar_dim, **kwargs)
        if not p.exists():
            return buf
        tbl = pq.read_table(p)
        n = tbl.num_rows
        if n == 0:
            return buf
        for i in range(min(n, capacity)):
            state_flat = np.asarray(tbl.column("state_seq")[i].as_py(), dtype=np.float32)
            state_seq = state_flat.reshape(context, feature_dim)
            scalars = np.asarray(tbl.column("scalars")[i].as_py(), dtype=np.float32)
            comp_raw = tbl.column("components")[i].as_py()
            try:
                comp = json.loads(comp_raw) if comp_raw else {}
            except Exception:
                comp = {}
            t = Transition(
                state_seq=state_seq,
                car_ordinal=int(tbl.column("car_ordinal")[i].as_py()),
                ordinal_row=int(tbl.column("ord_row")[i].as_py()),
                drivetrain_id=int(tbl.column("drivetrain_id")[i].as_py()),
                class_id=int(tbl.column("class_id")[i].as_py()),
                scalars=scalars,
                action=int(tbl.column("action")[i].as_py()),
                reward=float(tbl.column("reward")[i].as_py()),
                components=comp,
                mode=str(tbl.column("mode")[i].as_py()),
                timestamp=float(tbl.column("timestamp")[i].as_py()),
                pseudo=bool(tbl.column("pseudo")[i].as_py()),
                is_heuristic_row=bool(tbl.column("is_heuristic")[i].as_py()),
            )
            buf.add(t, initial_priority=buf.priority_floor)
        return buf
