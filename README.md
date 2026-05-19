# FH6 Transformer Shifter

A real-time, continual-learning shift assistant for Forza Horizon 6. A tiny causal
Transformer reads telemetry over UDP at 62.5 Hz, decides UP / DOWN / HOLD on each
sim tick, and emits keyboard shifts via Win32 SendInput. A second process trains
the same network online — first by behavioral cloning against a hand-tuned
heuristic, then by Double DQN with reward shaped from raw telemetry. A FastAPI
dashboard supervises everything.

**Headline numbers**

| Metric | Value |
|---|---|
| Inference latency (p95, ROCm on RX 9070 XT) | **1.99 ms** |
| Model size | 140k params (2-layer × dim 64 × 4-head causal Transformer) |
| Feature vector | 15 scalars per tick × 64-tick context |
| Per-car specialization | FiLM conditioning + ordinal embedding (no per-car backbones) |
| Training paths | Supervised BC ↔ Online Double DQN (same model, switchable) |
| Stack | PyTorch 2.9 (+rocmsdk), FastAPI, msgpack-over-TCP, Parquet logs, uv |

---

## 1. The engineering problem

Forza streams ~140 UDP packets/sec of vehicle state. A shift decision must be
made every 16 ms with sub-tick latency, and the right decision depends on:

- per-car gear ratios, peak power RPM, and a fuel-cut limit that **isn't** the
  redline the game reports;
- driving intent inferred from pedal trajectory across the last second;
- whether the drivetrain is engaged (clutch-in decouples engine RPM from speed
  and must be handled explicitly);
- and an evolving driving style, which the model has to learn online without
  catastrophically forgetting previously-seen cars.

The project solves this with **three composable layers**:

```mermaid
flowchart TD
    H["<b>1. HEURISTIC</b><br/>Stateful, 4 mode profiles<br/>Ported from a hand-tuned TCU<br/>UP / DOWN / HOLD from telemetry"]
    H --> L["Label source<br/>(training time)"]
    H --> S["Safety floor<br/>(DRIVING mode only)"]
    L --> T
    T["<b>2. TRANSFORMER — ShifterTransformer (~140k params)</b><br/>[B, 64, 15] → Linear → 2× (causal-attn + FiLM + FFN)<br/>FiLM γ, β from per-car embedding row<br/>last-timestep readout → Linear(64, 3) = logits OR Q-values"]
    T --> BC["Supervised BC<br/>cross-entropy vs heuristic labels<br/>(warm-start the network)"]
    T --> RL["Online Double DQN<br/>reward from telemetry + BC-KL anchor + EWC<br/>(refine beyond the heuristic)"]
    BC --> I
    RL --> I
    S --> I
    I["<b>3. INFERENCE</b><br/>argmax → SendInput<br/>+ heuristic safety floor on catastrophic over/under-rev"]
```

The transformer's output head (`Linear(64, 3)`) is **the same layer** in both
training paths — interpreted as logits during supervised BC and as Q-values
during RL. The supervised checkpoint is therefore a valid warm-start for RL,
which is why the system can transition from "imitating the heuristic" to
"improving on it" without retraining from scratch.

---

## 2. Why each piece is the way it is

### Tiny causal Transformer rather than a larger model
A 2-layer × 64-dim × 4-head transformer fits the problem geometry (64 ticks ×
15 features, 3-class action) exactly. Two self-attention layers cover the
receptive field needed for shift decisions (<500 ms of pedal/RPM history).
Going bigger would cost latency without improving accuracy. A TCN backbone is
implemented as a fallback and selectable from config.

### FiLM-per-block car conditioning, not per-car checkpoints
Each transformer block applies `h = γ(car) · h + β(car)`, where `γ` and `β`
come from a small MLP over the car's embedding row plus continuous car
scalars (max RPM, idle RPM, drivetrain, class, num cylinders, peak power
RPM). One row per car in a 1024-entry embedding table; new cars are
initialized from the mean of existing rows so the model starts at "global
prior" and specializes from there. No per-car backbone copies, no
checkpoint-atomicity headaches.

### Strict under-load rev-limit calibration
FH6's `engine_max_rpm` is the headline redline, but real ECUs fuel-cut
8–12% lower. A car reporting 10000 RPM may clamp at 9100 under load. Every
RPM-fraction threshold (`shift up at 88% of rev limit`) is wrong unless the
actual cutoff is discovered. The system tracks the maximum RPM observed at
WOT + clutch-out + in-gear + not-shifting, and only flips
`rev_limit_verified = true` once that value exceeds 80% of the headline.
**There is no fallback**: until the limit is verified, the heuristic
returns HOLD with reason `hold_uncalibrated`, the over-rev reward
component skips, and the inference safety floor skips its over-rev check.
This is strict by design — partial calibration produces all-HOLD labels,
all-HOLD labels produce an all-HOLD model.

### Two training paths, one model
- **Supervised BC** treats `head_shift` as classifier logits and trains via
  cross-entropy against per-tick heuristic labels (routed through a NULL
  embedding row so they shape the shared backbone, not the per-car FiLM
  rows).
- **Online Double DQN** treats `head_shift` as Q-values for {HOLD, UP, DOWN},
  uses γ=0 (event-level bandit) rewards from `reward.py`, prioritized
  replay (4096-event capacity), polyak target update, and adds a permanent
  KL anchor to the BC policy plus an EWC penalty on the backbone.

The mode is a single `rl.enabled` flag in `runtime.json`. The supervised
checkpoint is automatically used as the RL warm-start; the Q-head produces
sensible values immediately because BC cross-entropy produces logits that
are proportional to `log π_BC`.

### Reward function from telemetry alone
13 components in `reward.py` (pure function, fully unit-testable), all
weighted via JSON. Highlights:
- **Two-signal over-rev**: separate signals for "engine spun past the
  fuel-cut" (overshoot) and "needle bounced on the limiter for too long"
  (sustained). Either one fires the penalty; clean late shifts produce
  zero. The single-threshold version fired on every legitimate redline UP.
- **Upshift RPM proximity**: linear positive reward scaling from
  0 at 65% of rev limit up to `coef` at the limit. Trains the model to
  shift *close* to the limiter through gradient, not through a hard
  heuristic gate.
- **Downshift acceleration gain**: did the downshift actually accelerate
  the car? Clipped at zero so brake-into-corner downshifts (which lose
  speed) aren't penalized — they're rewarded by `downshift_landing`
  instead.
- **Gear-match bonus / wrong-gear-hold**: gear-vs-optimal signal computed
  from the empirically-learned per-car `rpm_per_speed` ratios. Bonus on
  shift steps that close the gap; penalty when the model holds the
  wrong gear at speed for ≥ 480 ms.
- **HOLD-at-redline pseudo events**: synthetic events emitted when the
  model fails to shift up at the limiter, so HOLD has downside risk
  even when no real shift fires. Without these, the trivially-optimal
  policy is "never shift, never get penalized".

### Three-state inference mode machine (RL)
| Mode | Record telemetry | Compute reward | Train | Press keys |
|---|---|---|---|---|
| OBSERVING | yes | no | no | no |
| PROPOSING | yes | yes | **yes** | no |
| DRIVING | yes | yes | yes | **yes** (with safety floor) |

Training proceeds in PROPOSING because human-issued shifts still
produce admissible reward signal. DRIVING is opt-in via a dashboard
button. Emergency stop returns to PROPOSING, not OBSERVING — panic
stops kill keypresses but not learning.

### Atomic per-flush Parquet logs + atomic checkpoint rotation
Telemetry log is a directory of small, self-contained Parquet files
written one-per-flush (every few seconds). A hard kill loses at most one
flush; previously-flushed data is durable. Checkpoints write to
`*.tmp-<uuid>` then atomically `os.replace` on the same volume; the
inference process smoke-tests every reloaded weight set with a fixed
input and rejects NaN/inf/shape-mismatch, falling back to the previous
checkpoint without missing a tick.

### Continual learning safeguards
1. **BC-KL anchor**: every RL gradient step adds
   `λ × KL(softmax(Q/τ) ‖ π_BC)` with `λ` decaying from 1.0 to a
   permanent floor of 0.1.
2. **EWC penalty** on backbone parameters in **both** supervised BC
   and RL paths. Anchor is snapshotted from the warm-start checkpoint
   on first run and shared across paths via the same file. Per-car
   FiLM rows and ordinal embeddings are exempt so specialization stays
   free to drift.
3. **FiLM-row LR multiplier (5×)** so per-car specialization moves
   faster than backbone drift.
4. **Per-car LoRA on head_shift** (rank 4, alpha 4). `lora_A` is
   zero-initialized so the initial model output is byte-identical to
   the pre-LoRA backbone for every car. Gradient flows only to rows
   queried in a batch (via `nn.Embedding` lookup), so specialization
   accumulates exclusively for cars that appear in the data. Untouched
   rows stay at zero and contribute nothing.

---

## 3. Project layout

```
fh6shifter/
├── dashboard/          FastAPI server, process supervisor, WS + REST API, static UI
├── telemetry_proc.py   UDP listener + Parquet writer + TCP relay (single binder)
├── infer.py            Relay subscriber, model forward pass, safety floor, SendInput
├── train.py            Dispatcher: supervised BC if rl.enabled=false, else hands off to RL
├── rl/
│   ├── online_trainer.py   Calibration -> anchor build -> online loop; event detection + scoring
│   ├── dqn.py              Double-DQN step (TD + BC-KL + EWC) with polyak target update
│   ├── replay.py           Prioritized replay buffer with Parquet persistence
│   ├── ewc.py              Anchor snapshot + diagonal Fisher computation + penalty
│   └── value_calibration.py  Q-head distillation against frozen BC policy
├── reward.py           13-component telemetry-transient reward (pure function)
├── heuristic.py        v8.2 race-mode TCU port (4 mode profiles, stateful wrapper)
├── features.py         15-dim feature builder + per-car CarState + shift event detection
├── model.py            ShifterTransformer + OrdinalTable (FiLM blocks, NULL_ROW)
├── lora.py             Per-car rank-4 LoRA adapter on head_shift (docs/ARCHITECTURE.md §3.1)
├── per_car_state.py    Auto-detected gear count, minutes driven, rev-limit, rpm_per_speed, peak_power_rpm (schema v3)
├── keyboard.py         Win32 SendInput with busy-gate + release_all_keys
├── telemetry.py        UDP parser, TimestampMS de-dup, 64-tick ring buffer
├── log.py              Atomic per-flush Parquet writer (v2 schema)
├── checkpoints.py      Atomic save / rotate / hot-reload with smoke test
├── status.py           Cross-process JSON status snapshots
└── tools/replay_reward.py   CLI: offline replay of reward over existing parquet logs

tests/                  Pytest-compatible standalone tests for reward, replay, DQN, EWC...
docs/ARCHITECTURE.md    Design rationale and locked decisions
configs/                runtime.json (live-tunable), cars.json, keybinds.json
phase1.py               Original telemetry exploration tool (one-off, for new car probes)
probe_backend.py        ROCm/DirectML/CUDA/CPU latency benchmark
```

---

## 4. Hardware target and measured latencies

| Backend | Transformer p95 | TCN p95 |
|---|---|---|
| ROCm (RX 9070 XT) | 1.99 ms | 1.63 ms |
| CPU | 5.20 ms | 5.05 ms |

ROCm-native via AMD's `torch 2.9.1+rocmsdk` wheel; CUDA-compat layer exposes
the GPU as `cuda:0`. A TCN backbone (4 dilated blocks, kernel 3, dim 64) is
implemented as a fallback in case attention is slow on a given platform —
swap by changing `model.type` in `configs/runtime.json`.

---

## 5. Run it

```powershell
uv sync
uv run python -m fh6shifter.dashboard
```

`uv sync` creates `.venv/`, hard-links the ROCm SDK wheels from
`C:\Program Files\AMD\AMDInstallManager\DownloadedFiles\`, pulls the rest
from PyPI, and locks everything in `uv.lock`.

The dashboard launches a localhost FastAPI server, opens the browser, and
gives you full control over the three child processes (telemetry, training,
inference). Start / stop / restart / log inspection / live config editing
all happen in the UI. A global emergency stop (button + `Ctrl+Shift+F12`
hotkey) kills inference and releases every shift key.

In FH6 → Settings → HUD and Gameplay → Data Out:

- Data Out: **ON**
- IP: `127.0.0.1`
- Port: `5555`

### First-time car setup

1. Start telemetry.
2. Click **Calibrate rev** → alt-tab to game → wait 10 s → bot pins
   clutch + accel for 3 s while the engine pulls to the limiter. This
   is a one-shot probe; the actual under-load rev limit is then
   refined live during driving until `rev_limit_verified=true`.
3. Drive. The supervised loop trains a warm-start on heuristic labels.
4. Optionally flip **RL: off → ON** to switch the same network to
   online Double DQN, then **Engage** to let it press keys in DRIVING
   mode.

---

## 6. Algorithm rationale

Double DQN with γ=0 (event-level bandit) rewards, BC-distillation
warm-start, EWC backbone anchor, prioritized replay, permanent KL anchor
to the BC policy. Picked over PPO / SAC-discrete / full Q-Transformer
because:

- Reward arrives **at the moment of a shift event** (or a HOLD-at-redline
  pseudo event), not as a continuous per-tick signal. γ=0 isolates the
  immediate transient without bootstrapping noise.
- The supervised BC warm-start gives an immediately-usable policy on
  day one. RL is purely a *refinement* step — the BC-KL anchor prevents
  drift, EWC prevents inter-car forgetting.
- Memory budget is tiny (4096 events ≈ 35–70 hours of driving), so
  prioritized replay is cheap and gives ~5× sample efficiency.

---

## 7. Tests

75+ standalone tests in `tests/`. Each file is dual-mode (works as
`python -m tests.test_*` and under pytest):

```powershell
uv run pytest tests/
```

Categories: reward components (per-shift and pseudo events, both signal
paths of over-rev), replay buffer (priority sampling, persistence
round-trip), DQN step (TD + BC-KL + EWC numerics), EWC (anchor build +
Fisher estimation), supervised-BC EWC wiring (`tests/test_train_ewc.py`),
LoRA head (`tests/test_lora.py` — init invariant, gradient routing,
old-checkpoint compatibility, specialization divergence), per-car
state schema v2 → v3 migration + peak-power estimator (`tests/test_per_car_state.py`),
per-car LoRA backup file round-trip (`tests/test_per_car_checkpoint.py`),
value calibration, anti-oscillation gates, parquet schema v1 → v2 migration.

---

## 8. Known limits

- **First session on a never-seen car** runs on the cold-start
  `0.85 × engine_max_rpm` peak-power fallback for the first few minutes.
  Once the binned-median estimator has accumulated WOT torque samples,
  the value is persisted in `per_car_state.json` (schema v3); every
  subsequent session on the same car starts from the refined estimate
  immediately.
- **LoRA-head per-car specialization is always on with rank 4**.
  Eligibility is emergent: `nn.Embedding`'s per-row gradient routing
  means rows never queried never accumulate LoRA weight, so no explicit
  threshold is needed. The dashboard surfaces the specialization norm
  per car so the signal stays observable.
- **Per-car LoRA backup files** (`checkpoints/per_car/{ord}/head_lora.pt`)
  are atomically written at every global checkpoint but are not
  consumed automatically. They exist for offline analysis, portability,
  and disaster recovery; the global `latest.pt` remains the
  authoritative source of truth.

See `docs/ARCHITECTURE.md` for the full design rationale.
