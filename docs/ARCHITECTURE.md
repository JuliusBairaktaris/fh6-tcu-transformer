# Architecture

This document covers the model class, the per-car specialization mechanism,
the feature and state schemas, the label derivation rules, and the IPC and
checkpoint contract.

Background telemetry facts the design relies on:

- Sim tick rate **62.5 Hz**, UDP at ~140 Hz (2.2 packets/tick). De-duplicated
  by `TimestampMS` and processed at 62.5 Hz.
- Gear value **11** = shift-in-progress transient. Exposed as an
  `is_shifting` flag, not as gear 11.
- Clutch channel is real and populated (0..255).
- The 12-byte FH6 gap carries no shifting-relevant signal and is dropped.
- Reference car for tuning: 700 PI A-class AWD 4-cylinder, max RPM 10000,
  peak power ~272 kW.

---

## 1. Per-tick input features (15 scalars)

Feature vector `x_t ∈ ℝ¹⁵` per simulation tick. All values bounded to
roughly `[-1, 1]` or `[0, 1]`.

| # | Name | Source / formula | Notes |
|--:|------|------------------|-------|
| 1 | `rpm_norm` | `current_engine_rpm / engine_max_rpm` | Per-car explicit. |
| 2 | `d_rpm_dt_norm` | `(rpm_t - rpm_{t-3}) / (3 * sim_dt * engine_max_rpm)` | 3-tick window ≈ 48 ms. Roughly bounded to `[-1, 1]` for realistic engines. |
| 3 | `accel` | `raw_accel / 255` | |
| 4 | `brake` | `raw_brake / 255` | |
| 5 | `clutch` | `raw_clutch / 255` | Always present in stream; meaningful only in Manual-with-Clutch. |
| 6 | `speed_norm` | `speed_ms / 100.0` | 100 m/s = 360 km/h covers realistic FH6 cars. Clipped to `[0, 1.2]`. |
| 7 | `gear_index_norm` | `gear / 10` | Scalar, **not** one-hot. Generalises across cars with different gear counts. |
| 8 | `gears_remaining_up` | `max(0, observed_max_gear_for_this_car - gear) / 10` | Headroom for upshifts. Updated per-car. |
| 9 | `is_shifting` | `1.0 if raw_gear == 11 else 0.0` | Shift-in-progress transient. |
|10 | `torque_scaled` | `torque_nm / 500.0` | Raw value, divided by a fixed sanity divisor. Per-car offset/scale handled by FiLM. |
|11 | `power_scaled` | `power_w / 1e5` | Same scheme. |
|12 | `tsl_up` | `min(ms_since_last_upshift, 5000) / 5000` | Saturating — the curve is smooth up to 5 s, then flat. |
|13 | `tsl_down` | `min(ms_since_last_downshift, 5000) / 5000` | |
|14 | `gear_delta_from_optimal` | `(current_gear - optimal_gear_at_speed) / 4`, clamped to `[-1, 1]` | Positive = over-geared, negative = under-geared, zero = optimal or unknown. |
|15 | `rpm_consistency` | `rpm / expected_steady_rpm[current_gear] - 1`, clamped to `[-1, 1]` | ~0 = steady state, >0 = clutch slip / over-rev transient, <0 = post-shift settling. |

**Normalization decision for torque/power:** raw values divided by fixed sanity
divisors (500 Nm, 100 kW). Per-car offset and gain are learnt by FiLM
conditioning. Rationale:

- A running per-car max is unstable for continual learning: the divisor shifts
  as harder driving exposes higher peak torque, which retroactively changes
  the meaning of old replay samples.
- Theoretical max from engine specs is unavailable (not in telemetry).
- Fixed divisor + FiLM keeps stored telemetry stable forever and gives the
  embedding the job of per-car scaling, which is what conditioning is for.

**Context window:** 64 ticks ≈ 1.02 s at 62.5 Hz. Most shift decisions need
<500 ms of context (RPM trajectory, throttle, current gear). One second
provides slack for downshift planning before corners.

Total tensor per inference: `64 × 15 = 960 floats ≈ 3.8 kB`.

---

## 2. Per-car conditioning vector

Constant within a session for a given car. Resolved once on car-ordinal
change.

| Name | Source / formula | Type |
|------|------------------|------|
| `max_rpm_norm` | `engine_max_rpm / 12000` | scalar |
| `idle_rpm_norm` | `engine_idle_rpm / 2000` | scalar |
| `pi_norm` | `car_performance_index / 1000` | scalar |
| `class_id` | `car_class` (int 0..7) | int → embedded |
| `drivetrain_id` | `drivetrain_type` (0=FWD, 1=RWD, 2=AWD) | int → embedded |
| `num_cylinders` | raw int | scalar (divided by 16) |
| `car_ordinal` | int | int → embedded (vocab grows with seen cars) |
| `peak_power_rpm_norm` | derived from per-car torque curve, see §4 | scalar |

Drivetrain is car-level conditioning, not a per-tick input.

---

## 3. Model architecture

### Candidate comparison

For the problem geometry (15 scalar features × 64 timesteps, 3-class action +
2-scalar regression, <2 ms inference, 16-ms budget per tick, ROCm-on-RDNA4
backend with DirectML as a fallback):

| Class | Params for this task | Inference latency | Continual stability | DirectML support | Pick? |
|-------|---------------------:|------------------:|--------------------:|------------------|:----:|
| Tiny causal Transformer (2 layers, dim 64, 4 heads) | ~140 k | sub-ms CPU; sub-ms DML | Good. Attention is stateless per-step; no recurrent gradient pathologies. | Yes (standard matmul / softmax). | **Yes** |
| Causal TCN (4 dilated blocks, kernel 3, dim 64) | ~80 k | fastest. Easy to vectorise. | Excellent. Convs are easy on EWC. | Yes. | Backup. |
| Small GRU (1 layer, 64) | ~25 k | very fast at inference, but sequential during training. | Mediocre — long-horizon credit assignment is bad. | Yes. | No. |
| Mamba / S4 | ~100 k | fast in theory. | Good. | Poor on DirectML; ROCm support patchy. | No. |

**Selected: tiny causal Transformer.** Reasons:

1. A 2-layer 64-dim model on a 64-token sequence matches the problem geometry
   — attention is not oversized at this scale.
2. Self-attention is stateless across timesteps at inference (no hidden state
   to maintain), which simplifies the continual-learning replay loop.
3. Inference cost is dominated by two `(64, 64) @ (64, 64)` matmuls per
   layer — trivial on CPU and DML.
4. FiLM conditioning slots cleanly between layers.

TCN is retained as a fallback if attention is slow on a given platform;
swappable via `model.type` in `configs/runtime.json`.

### Layer-by-layer spec

Input projection → 2 × Transformer block → final pool → heads.

```
x_seq:      [B, T=64, F=15]
            ↓ Linear(F, D=64)
h:          [B, 64, 64]
            ↓ + sinusoidal position embedding (T=64)
            ↓ TransformerBlock × 2  (with FiLM modulation, see §3.2)
            ↓ take h[:, -1, :]                    (last timestep)
z:          [B, 64]
            ↓
shift_logits  = Linear(64, 3)   → [B, 3]   (hold / up / down)
clutch_press  = Linear(64, 1)   → [B, 1]   (ms, regressed via sigmoid × 200 ms)
clutch_release = Linear(64, 1)  → [B, 1]   (ms, regressed via sigmoid × 200 ms)
```

`TransformerBlock`:

- LayerNorm
- Causal self-attention, 4 heads, head_dim 16, dropout 0 (supervised) / 0.05 (RL)
- Residual
- FiLM(car_features) — per-channel scale and shift, see §3.2
- LayerNorm
- FFN: `Linear(64, 128) → GELU → Linear(128, 64)`
- Residual

Total params: ~140 k. Well under the 2 M budget, leaving room to scale up
if accuracy demands it.

**Scaling heuristic if early eval underperforms:** head_dim 16 is the first
suspect. Bumping `dim` to **96 with 4 heads (head_dim 24)** comes before
adding layers or widening FFN. Adding depth is a last resort — at 64-tick
context the second layer is already enough for the receptive field needed.

### 3.1 Per-car specialization

Three options considered:

1. Per-car LoRA/adapter heads.
2. FiLM conditioning on a learned car ordinal embedding.
3. Per-car fine-tune checkpoints over a global prior.

**Implemented: (2) FiLM conditioning as the primary mechanism**, with **(1)
LoRA on `head_shift`** as a complementary always-on adapter. Both ride on
the same per-car ordinal row.

FiLM rationale:

- One row per car in an embedding table plus a tiny MLP
  `car_features → (γ, β)` per transformer block. Storage cost is one vector
  per car; no separate per-car backbone copy.
- Unseen cars work immediately: a new embedding row is initialized from the
  mean of the existing rows (a no-op specialization that smoothly degrades to
  "global model").
- No checkpoint atomicity drama — per-car state is just an embedding row,
  written into the same checkpoint as the backbone.
- Stable under continual learning: backbone weights stay shared; gradients
  from one car cannot rewrite the model in a way that destroys another car's
  behavior because the specialization channel is the embedding row, which
  receives only that car's gradients.

LoRA-on-head implementation (`fh6shifter/lora.py`):

- A rank-4 LoRA adapter on `head_shift` only (`Linear(64, 3)`), implemented
  as two `nn.Embedding` tables keyed by `car_row`:
  `lora_A: [vocab, out_dim × rank]` and `lora_B: [vocab, rank × in_dim]`.
- `lora_A` is **zero-initialized**, so the initial output is byte-identical
  to the pre-LoRA backbone for every car. The LoRA contribution rises only
  as gradient pressure accumulates.
- "Always on", but eligibility is **emergent**: `nn.Embedding` only routes
  gradient to rows queried in a forward pass. A car never seen never gets
  LoRA weights. A car driven heavily accumulates a per-row adapter that
  shapes its `shift_logits` independently of the FiLM γ/β path.
- Params: vocab=256, rank=4, in_dim=64, out_dim=3 → 256 × (12 + 256) ≈ 69 k
  params, all in `model.state_dict()`. No separate file per car.
- `rank=0` in `ModelConfig` disables the branch entirely (forward is
  byte-identical to the pre-LoRA implementation). Old checkpoints (no
  LoRA keys) load via `strict=False` and the LoRA tables fall back to
  their zero-init values.

Per-car fine-tune over the full backbone is rejected — too easy to drift
away from the global model, and forgetting risk dominates the cost.

### 3.2 FiLM mechanic

```
car_vec  = concat(
    embed_ordinal(car_ordinal),     # [16]
    embed_drivetrain(drivetrain_id), # [4]
    embed_class(class_id),           # [4]
    [max_rpm_norm, idle_rpm_norm, pi_norm, num_cylinders/16, peak_power_rpm_norm]
)                                    # → [29]

# Per-block FiLM head produces (gamma, beta) per channel
gamma, beta = FilmMLP_l(car_vec)     # → [64], [64]
h           = gamma * h + beta       # applied after attention residual
```

`FilmMLP_l`: `Linear(29, 128) → GELU → Linear(128, 128) → split into γ,β` —
one per block. ~30 k params total across the two blocks.

---

## 4. Per-car persistent state schema

One directory per `car_ordinal`. Contents:

```
checkpoints/per_car/{car_ordinal}/
  meta.json                 # Atomically written at every global checkpoint.
                            # Schema mirrors PerCarRecord plus has_lora_head
                            # and lora_row_norm signals.
  head_lora.pt              # Portable backup of the per-row LoRA weights
                            # (rank, alpha, in_dim, out_dim, lora_A, lora_B).
                            # Authoritative copy lives inside the global
                            # checkpoint's state_dict; this file is for
                            # offline analysis, portability, and disaster
                            # recovery. Inference and training do NOT load
                            # from this file at startup.
  torque_curve.parquet      # rolling (rpm, torque, sample_time) at accel/255 > 0.9
                            # (currently not emitted; the rolling curve lives
                            # in CarState in-memory only).
```

`meta.json`:

```json
{
  "car_ordinal": 3852,
  "embedding_row_id": 42,
  "first_seen_unix": 1747567200.0,
  "last_seen_unix": 1747570000.0,
  "samples_observed": 47213,
  "in_race_seconds": 612.8,
  "observed_max_gear": 6,
  "peak_power_rpm_estimate": 7300.0,
  "torque_curve_samples": 412,
  "has_lora_head": false
}
```

`torque_curve.parquet`: ring buffer, max 1024 rows. Columns:
`rpm (float32)`, `torque (float32)`, `tick_index (int64)`. Eviction policy:
drop oldest by `tick_index`. Only rows where `accel/255 > 0.9` are inserted —
the throttle was wide enough that engine torque tracks the dyno curve, not
the driver. Used to derive `peak_power_rpm_estimate` as the RPM that
maximises `rpm × torque` after a smoothing step (binned median + parabolic
fit).

`peak_power_rpm_estimate` initial value before any samples:
`0.85 × engine_max_rpm`. Updated after every 64 new samples.

`embedding_row_id`: stable integer chosen on first sight of this ordinal,
persisted. Allows the embedding table to be a fixed pre-allocated tensor.

---

## 5. Label derivation (self-supervised shift quality)

Labels are derived post-hoc from telemetry alone — no human grading.

### 5.1 Event detection

A shift event is the transition `gear_pre → 11 (transient) → gear_post`,
with `gear_pre ≠ gear_post` and both ≠ 11. Recorded fields per event:

- `t_start` = first tick where `gear == 11` (or transition tick if no
  transient)
- `t_end` = first tick after `t_start` where `gear == gear_post`
- `shift_duration_ms` = `t_end - t_start`
- `direction` ∈ {up, down}
- `gear_pre`, `gear_post`
- Sliding-window state vectors:
  - pre-window: 5 ticks before `t_start` (≈ 80 ms)
  - post-window: 30 ticks after `t_end` (≈ 500 ms)

### 5.2 Quality components (each in `[0, 1]`)

1. **`landing_score`** — how well `rpm_post` (rpm at `t_end + 5 ticks`)
   lands relative to `peak_power_rpm`:
   ```
   landing_score = exp( -0.5 * ((rpm_post - peak_power_rpm) / (0.12 * engine_max_rpm))^2 )
   ```
   Peaks at 1 when post-shift RPM matches peak-power RPM; falls to ~0.6
   within 12% of max RPM.

2. **`no_over_rev`** — penalty for touching the limiter:
   ```
   over_rev = max(rpm in [t_start - 5, t_end + 5]) >= 0.98 * engine_max_rpm
   no_over_rev = 1.0 if not over_rev else 0.0
   ```

3. **`smooth_engagement`** — driveline shock proxy via torque transient:
   ```
   peak_dT_dt = max( |torque[t+1] - torque[t]| ) over t in shift window  # Nm/tick
   smooth_engagement = 1.0 - clip(peak_dT_dt / 200.0, 0.0, 1.0)
   ```
   200 Nm/tick (≈ 12.5 kNm/s) is "harsh"; 0 is "perfectly smooth".

4. **`time_to_recover`** — for downshifts: how long to return to pre-shift
   speed:
   ```
   t_recover = first t in post-window where speed >= 0.98 * speed_pre  (or post-window length if never)
   time_to_recover = 1.0 - clip(t_recover_seconds / 2.0, 0.0, 1.0)
   ```
   For upshifts: skipped (always 1.0), since some speed loss during the
   transient is expected.

### 5.3 Combined quality

```
quality = w_landing  * landing_score
        + w_overrev  * no_over_rev
        + w_smooth   * smooth_engagement
        + w_recover  * time_to_recover
```

Default starting weights (in `configs/runtime.json`, not hardcoded):

```
w_landing = 0.40
w_overrev = 0.30
w_smooth  = 0.15
w_recover = 0.15
```

These are a defensible starting point but **not validated**. Subject to
revision once real shift-event data accumulates and each component can be
correlated with subjective shift quality. Exposed in config so they can be
tuned without retraining infrastructure.

Range `[0, 1]`. Stored alongside each event in the replay buffer.

### 5.4 Action labels

For training the policy head, the per-tick label is the human action at that
tick:

- `hold` (class 0): no shift initiated at this tick
- `up` (class 1): driver-triggered upshift starts at this tick
- `down` (class 2): driver-triggered downshift starts at this tick

The human driver is treated as the demonstration policy. The `quality` score
weights the loss so good demonstration shifts have more influence than
ragged ones.

For the clutch regression heads, labels come from the observed clutch trace:

- `clutch_press_ms` = duration that `clutch > 50` before `is_shifting` goes
  high
- `clutch_release_ms` = duration from `is_shifting` low to `clutch < 50`

Only fitted when the clutch is actually used; otherwise the heads are masked
out of the loss.

### 5.5 Loss

```
loss = sum_over_samples(
    w(quality) * cross_entropy(shift_logits, action_label)
)
+ alpha_clutch * MSE(clutch_press_pred, clutch_press_label)  * mask_clutch
+ alpha_clutch * MSE(clutch_release_pred, clutch_release_label) * mask_clutch
+ lambda_ewc * EWC_penalty(backbone_params, global_anchor)
```

`w(quality) = clamp(quality, 0.2, 1.0)` — every sample contributes at least
20% weight, even on a session full of bad shifts. This prevents the model
from stalling on a car with no clean examples yet (a session of low-quality
demonstrations would otherwise self-reinforce — weak signal produces weak
shifts, which generate more weak labels, and nothing improves). The 0.2
floor is configurable.

The EWC penalty pulls backbone params toward a frozen anchor snapshot of the
warm-start checkpoint, weighted by the diagonal Fisher information. It is
active in **both** training paths:

- **Supervised BC** (`fh6shifter/train.py`): anchor is snapshotted from the
  loaded warm-start on first run (skipped on cold-start — there is no
  meaningful prior to anchor to). Fisher is built lazily from the global
  sample buffer once it accumulates `training.ewc.fisher_samples` entries
  (default 2048). The penalty is a no-op tensor until both pieces are
  ready.
- **Online RL** (`fh6shifter/rl/online_trainer.py`): same anchor + fisher
  files, larger λ (default 1000 vs 100). RL re-uses whatever the supervised
  path already wrote so the two paths share a single source of truth.

Per-car FiLM rows, ordinal embeddings, and the per-car LoRA adapter
parameters are exempt from the EWC mask — they must stay free to drift so
new cars can specialize without backbone pressure pulling them back.

---

## 6. Training and inference IPC

Two long-running processes.

```
                     UDP 127.0.0.1:5555
                          │
                          ▼
            ┌────────────────────────────┐
            │  infer_proc.py             │
            │                            │
            │  - Binds UDP socket        │
            │  - De-dups by TimestampMS  │
            │  - Maintains 64-tick ring  │
            │  - Runs model on each new  │
            │    sim tick                │
            │  - Issues SendInput        │
            │  - Logs (state, action,    │
            │    raw telemetry) to       │
            │    Parquet (append-only)   │
            │  - Watches latest.pt for   │
            │    weight reload           │
            └──────────────┬─────────────┘
                           │  append rows
                           ▼
                ┌──────────────────────┐
                │  data/log/*.parquet  │
                │  (rotated daily)     │
                └──────────────┬───────┘
                               │  scan / sample
                               ▼
            ┌────────────────────────────┐
            │  train_proc.py             │
            │                            │
            │  - Reads log, detects      │
            │    shift events, computes  │
            │    quality, fills replay   │
            │    buffer (reservoir       │
            │    sample per car)         │
            │  - Trains backbone + FiLM  │
            │    on global mix           │
            │  - Optionally trains LoRA  │
            │    head for one car at a   │
            │    time                    │
            │  - Atomically writes       │
            │    checkpoints             │
            └────────────────────────────┘
```

Rationale for file-based IPC (Parquet + checkpoint files) rather than shared
memory or sockets:

- The data rate is low (62.5 Hz × small structs).
- File IO via Parquet append + checkpoint rotate is robust to process
  crashes on either side.
- A Parquet log doubles as a long-term dataset for offline analysis and
  replay.

### 6.1 Inference process

- Binds UDP socket. **Only** the inference process binds — the training
  process never touches the socket.
- For each incoming packet: parse, de-dup by `(TimestampMS, car_ordinal)`,
  drop if duplicate.
- Append to in-memory 64-tick ring buffer. Skip inference if buffer not yet
  full.
- Build per-tick feature vector; build per-car conditioning vector (constant
  within session).
- Run model. Decide action.
- Action gating before issuing keypress:
  - Cooldown: minimum 250 ms between any two issued shifts.
  - Confidence threshold: only act if
    `softmax(shift_logits)[action] > 0.7` (configurable).
  - Sanity: no upshift if `gear == observed_max_gear_for_this_car`; no
    downshift if `gear == 1`.
- On action, write keypress via SendInput.
- Append `(t_recv_ns, packet_bytes, action, confidence)` row to the daily
  Parquet log.
- Watch `checkpoints/global/latest.pt` and
  `checkpoints/per_car/{ord}/latest.pt`:
  - File mtime poll every 250 ms.
  - On change: load into a staging model on the CPU/DML side; once load
    completes, atomically swap the live reference. Inference continues
    uninterrupted on the old weights during load.

### 6.2 Training process

- Polls the Parquet log directory every 1 s for new rows.
- Streams new rows into an event detector that emits shift events with
  `quality`.
- Each event also yields multiple `(state_seq, action_label)` training
  samples — every tick within the pre-window labelled `hold`, the trigger
  tick labelled `up`/`down`, with quality propagated.
- Reservoir replay buffer:
  - Global buffer: 100 k samples, reservoir-sampled across all cars.
  - Per-car buffers: 20 k samples each, FIFO.
- Two training modes alternate:
  - **Global step** (every batch): sample from global buffer, update
    backbone + ordinal embedding + FiLM heads. EWC penalty active.
  - **Per-car step** (only when one car is eligible): sample from that
    car's buffer, update LoRA head and that car's embedding row only.
    Backbone frozen.
- Checkpoint write cadence: every 60 s (configurable). Atomic write
  protocol in §7.

### 6.3 Hot-reload safety

- Inference holds a `current_model` reference. On checkpoint detected:
  - Load full state dict into `staging_model`.
  - Run a smoke inference with a fixed test input; on NaN/inf or shape
    mismatch, reject the checkpoint, log, keep old model.
  - On accept: `current_model = staging_model` (atomic Python reference
    rebind).
- Worst-case cost of a corrupt checkpoint: one smoke inference (~1 ms),
  then discard.

---

## 7. Checkpoint scheme

`checkpoints/global/`:

```
latest.pt
prev.pt
prev2.pt
ewc_anchor.pt          # Fisher-info snapshot for EWC penalty
embedding_index.json   # car_ordinal → embedding_row_id
```

`checkpoints/per_car/{car_ordinal}/`: as in §4.

### Atomic write protocol

For any file `target.pt`:

1. Write to `target.pt.tmp-<uuid>` on the same volume.
2. `os.fsync` on the file descriptor before closing.
3. `os.replace(tmp_path, target_path)` — atomic rename on NTFS for the same
   volume.
4. Rotate: rename old `latest.pt` → `prev.pt` → `prev2.pt` **before** the
   replace, so a prior version is always available as fallback.

Training-process crash mid-write: the partial file is `*.tmp-*` and is
harmless; the previous `latest.pt` is untouched.

Corruption discovered at load time: inference loads `prev.pt`, logs a
warning, and flags `latest.pt` as bad. Training is responsible for
rewriting.

### Embedding table growth

The embedding table starts with capacity 256 ordinal slots. On overflow,
the training process resizes to 2× capacity (copy old weights, zero-init
new rows) and atomically rotates the table. Inference reloads on the next
checkpoint cycle.

New car ordinal seen:

- Allocate the next free row id.
- Initialize that row to the **mean** of all currently-used rows
  (≈ "global" prior).
- Persist `embedding_index.json`.

---

## 8. Risks

| ID | Risk | Severity | Mitigation |
|----|------|---------:|------------|
| R1 | ROCm-on-Windows for RDNA4 not production-ready → DirectML fallback affects perf envelope. | HIGH | `probe_backend.py` verifies. Model is small enough to run on CPU at <2 ms. |
| R2 | DirectML doesn't support some attention ops cleanly. | MEDIUM | Backup plan: swap Transformer for TCN (already specced as backup). |
| R3 | Clutch action data is sparse (5–6% nonzero ticks). Clutch regression heads data-starved. | MEDIUM | Upsample shift events in replay; mask loss when clutch unused. |
| R4 | Distribution shift across cars too large for FiLM. | MEDIUM | Promote eligible cars to LoRA-head specialization. |
| R5 | Catastrophic forgetting on global backbone after a streak of one car. | MEDIUM | EWC penalty + reservoir sampling across cars in global buffer. |
| R6 | Replay buffer divergence from the real distribution as driving style evolves. | LOW | Reservoir over time; periodic decay. |
| R7 | SendInput timing jitter under game load. | LOW | High-priority thread for the keypress; press durations from the model already learn around jitter. |
| R8 | Embedding row stale because the active car changed mid-checkpoint. | LOW | Inference always re-resolves `embedding_row_id` from `car_ordinal` on every tick. |

---

## 9. Locked decisions

- **DirectML viability** — probed via `probe_backend.py`. If the attention
  block exceeds 2 ms inference latency on RX 9070 XT via DirectML, the TCN
  backbone takes over. ZLUDA is not attempted. CPU is a last-resort fallback
  (the model is small enough to make it viable).
- **`is_shifting == 1` ticks** — kept as input feature in the sequence (the
  model needs to see the transient). **Masked from the policy loss
  target.** No decision is being made during the gear transient; including
  those ticks would teach the model to predict "shift" while one is already
  in progress, which is pure noise.
- **Reverse gear (`gear == 0` or `gear < 0`)** — excluded entirely. No
  training samples, no inference, no key emission. Reverse is parking and
  three-point-turn territory and contaminates the shift distribution.
  Inference gates on `gear >= 1`.
- **Activation policy (observe-only → active)** — the model emits no keys
  until both conditions hold:
  1. `session_seconds_on_current_car >= 60`
  2. mean policy entropy over the last 1 s `< 0.5 * log(3)` (50% of max for
     a 3-way softmax)

  The dashboard shows the current state explicitly:
  - `OBSERVING (43s / 60s, entropy 0.92)` while warming up
  - `ACTIVE` once both conditions hold
  - Hotkey to force OBSERVING at any time (safety toggle).
