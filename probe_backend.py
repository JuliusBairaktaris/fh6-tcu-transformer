"""Probe available PyTorch backends and benchmark the model.

Decides whether to run on:
  - ROCm/HIP (preferred if available on RDNA 4)
  - DirectML (Windows AMD fallback)
  - CUDA (not expected on this box)
  - CPU (always-works baseline)

For each available backend, runs a single-batch forward pass through a
representative module shape:
  - 2-layer causal Transformer, dim 64, 4 heads, ffn 128, context 64
  - 2-layer causal TCN, dim 64, kernel 3, dilations 1/2/4/8
and reports per-iteration latency over a warm-up + 200 timed iters.

Decision rule:
  - Use Transformer if its attention forward is <= 2 ms on the fastest
    available backend.
  - Else fall back to TCN on the same backend.
  - Else CPU.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, asdict

# -------------------------------------------------------------------- imports

print("== FH6 Shifter backend probe ==\n")

try:
    import torch
    print(f"torch:           {torch.__version__}")
except ImportError:
    print("torch is not installed. Install it before running the model.")
    print("Suggested install order to try:")
    print("  1) pip install torch-directml torch==2.4.* --index-url https://download.pytorch.org/whl/cpu")
    print("  2) ROCm on Windows: only supported via AMD's bundled +rocmsdk wheel")
    print("  3) CPU-only torch is acceptable -- this model is ~140k params.")
    sys.exit(1)

# ---------------------------------------------------------------- backends

@dataclass
class BackendInfo:
    name: str
    device: str
    available: bool
    reason: str = ""


backends: list[BackendInfo] = []

# CUDA
if torch.cuda.is_available():
    backends.append(BackendInfo("cuda", "cuda:0", True,
                                f"CUDA {torch.version.cuda}, device {torch.cuda.get_device_name(0)}"))
else:
    backends.append(BackendInfo("cuda", "cuda:0", False, "torch.cuda.is_available() == False"))

# ROCm / HIP -- torch.version.hip exists when torch was built with ROCm
hip_ver = getattr(torch.version, "hip", None)
if hip_ver and torch.cuda.is_available():
    # ROCm builds expose devices via the CUDA API.
    backends.append(BackendInfo("rocm", "cuda:0", True, f"HIP {hip_ver}"))
else:
    backends.append(BackendInfo("rocm", "cuda:0", False,
                                "torch.version.hip is None or no devices" if not hip_ver else "no devices"))

# DirectML
try:
    import torch_directml  # type: ignore
    dml_dev = torch_directml.device()
    backends.append(BackendInfo("directml", str(dml_dev), True,
                                f"torch_directml {torch_directml.__version__ if hasattr(torch_directml, '__version__') else 'n/a'}"))
except Exception as e:
    backends.append(BackendInfo("directml", "privateuseone:0", False, f"import failed: {e}"))

# CPU always available
backends.append(BackendInfo("cpu", "cpu", True, "always available"))

print("\nAvailable backends:")
for b in backends:
    flag = "OK " if b.available else "-- "
    print(f"  {flag} {b.name:<10}  device={b.device:<20}  {b.reason}")


# ---------------------------------------------------------------- models

CONTEXT = 64
F_IN = 13
DIM = 64
N_HEADS = 4


class TinyCausalTransformer(torch.nn.Module):
    def __init__(self, f_in=F_IN, dim=DIM, n_layers=2, n_heads=N_HEADS, ffn=128, t=CONTEXT):
        super().__init__()
        self.proj = torch.nn.Linear(f_in, dim)
        self.pos = torch.nn.Parameter(torch.zeros(t, dim))
        self.blocks = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(
                d_model=dim, nhead=n_heads, dim_feedforward=ffn,
                dropout=0.0, batch_first=True, norm_first=True,
                activation="gelu",
            ) for _ in range(n_layers)
        ])
        self.causal_mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        self.head_shift = torch.nn.Linear(dim, 3)
        self.head_clutch = torch.nn.Linear(dim, 2)

    def forward(self, x):
        h = self.proj(x) + self.pos
        for blk in self.blocks:
            h = blk(h, src_mask=self.causal_mask.to(h.device))
        last = h[:, -1, :]
        return self.head_shift(last), self.head_clutch(last)


class TinyCausalTCN(torch.nn.Module):
    def __init__(self, f_in=F_IN, dim=DIM, n_blocks=4, kernel=3, t=CONTEXT):
        super().__init__()
        self.proj = torch.nn.Conv1d(f_in, dim, 1)
        self.blocks = torch.nn.ModuleList()
        for i in range(n_blocks):
            d = 2 ** i
            pad = (kernel - 1) * d
            self.blocks.append(torch.nn.Sequential(
                torch.nn.Conv1d(dim, dim, kernel, dilation=d, padding=pad),
                torch.nn.GELU(),
                torch.nn.Conv1d(dim, dim, 1),
            ))
        self.head_shift = torch.nn.Linear(dim, 3)
        self.head_clutch = torch.nn.Linear(dim, 2)

    def forward(self, x):
        h = self.proj(x.transpose(1, 2))
        for blk in self.blocks:
            res = blk(h)
            # trim causal padding so output length matches input length
            res = res[..., : h.shape[-1]]
            h = h + res
        last = h[..., -1]
        return self.head_shift(last), self.head_clutch(last)


# ---------------------------------------------------------------- bench

@dataclass
class BenchResult:
    backend: str
    model: str
    ok: bool
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    error: str = ""


def _bench(model: torch.nn.Module, device, iters: int = 200, warmup: int = 30) -> tuple[float, float, float]:
    model.eval()
    model.to(device)
    x = torch.zeros(1, CONTEXT, F_IN, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x)
            # DirectML / CUDA need a sync to get an honest timer; fall back
            # to cpu sync otherwise.
            if hasattr(torch, "cuda") and torch.cuda.is_available() and "cuda" in str(device):
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    times_ms.sort()
    mean = sum(times_ms) / len(times_ms)
    p50 = times_ms[len(times_ms) // 2]
    p95 = times_ms[int(len(times_ms) * 0.95)]
    return mean, p50, p95


def _make_device(b: BackendInfo):
    if b.name == "cuda" or b.name == "rocm":
        return torch.device("cuda:0")
    if b.name == "directml":
        import torch_directml  # type: ignore
        return torch_directml.device()
    return torch.device("cpu")


results: list[BenchResult] = []

print("\nBenchmarking (batch=1, context=64, features=13):")
print(f"  {'backend':<10} {'model':<12} {'mean_ms':>8} {'p50_ms':>8} {'p95_ms':>8}")

for b in backends:
    if not b.available:
        continue
    try:
        device = _make_device(b)
    except Exception as e:
        results.append(BenchResult(b.name, "-", False, error=f"device init: {e}"))
        continue

    for model_name, ctor in (("transformer", TinyCausalTransformer), ("tcn", TinyCausalTCN)):
        try:
            model = ctor()
            mean, p50, p95 = _bench(model, device)
            results.append(BenchResult(b.name, model_name, True, mean, p50, p95))
            print(f"  {b.name:<10} {model_name:<12} {mean:8.3f} {p50:8.3f} {p95:8.3f}")
        except Exception as e:
            results.append(BenchResult(b.name, model_name, False, error=str(e)))
            print(f"  {b.name:<10} {model_name:<12}  FAILED  {e}")


# ---------------------------------------------------------------- decision

print("\n== Decision ==")

target_budget_ms = 2.0
priority = ["rocm", "directml", "cuda", "cpu"]

def _r(backend: str, model: str) -> BenchResult | None:
    for r in results:
        if r.backend == backend and r.model == model and r.ok:
            return r
    return None

chosen_backend = None
chosen_model = None

for be in priority:
    tr = _r(be, "transformer")
    if tr and tr.p95_ms <= target_budget_ms:
        chosen_backend, chosen_model = be, "transformer"
        break

if chosen_backend is None:
    # Try TCN on the same priority order
    for be in priority:
        tc = _r(be, "tcn")
        if tc and tc.p95_ms <= target_budget_ms:
            chosen_backend, chosen_model = be, "tcn"
            break

if chosen_backend is None:
    # No backend met the 2ms budget at p95. Fall back to fastest mean we have.
    candidates = [r for r in results if r.ok]
    if not candidates:
        print("No backend ran successfully. Investigate before continuing.")
        sys.exit(2)
    candidates.sort(key=lambda r: r.p95_ms)
    best = candidates[0]
    chosen_backend, chosen_model = best.backend, best.model
    print(f"WARN: no backend met {target_budget_ms} ms p95. Using fastest: "
          f"{chosen_backend} / {chosen_model} (p95 {best.p95_ms:.2f} ms).")

print(f"Recommended backend: {chosen_backend}")
print(f"Recommended model:   {chosen_model}")

decision = {
    "backend": chosen_backend,
    "model": chosen_model,
    "budget_ms_target": target_budget_ms,
    "backends_available": [asdict(b) for b in backends],
    "results": [asdict(r) for r in results],
}
from pathlib import Path
Path("reports").mkdir(exist_ok=True)
out_path = Path("reports") / "BACKEND_PROBE.json"
out_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
print(f"\nWrote {out_path}")
