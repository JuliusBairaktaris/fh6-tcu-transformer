"""Per-car LoRA adapter on the shift head.

The per-car specialization channel described in ``docs/ARCHITECTURE.md``
§3.1. Parameters are tiny (~70 k for vocab=256, rank=4, dim=64) and
live inside the same state_dict as the backbone; the adapter is always
on and learns per-car deltas as gradient pressure accumulates.

Initialization follows the LoRA convention:
  * ``lora_A`` (down-projection) zero-init → initial delta = 0 → model
    output is byte-identical to the pre-LoRA backbone for every car.
  * ``lora_B`` (up-projection) small Gaussian → has capacity to absorb
    gradient once the model starts diverging from the global prior.

Per-car gradient flow happens naturally through ``nn.Embedding``: only
the rows queried in a forward pass receive updates. A car never seen
keeps its LoRA row at zero (no contribution).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LoRAHead(nn.Module):
    """Rank-``rank`` low-rank adapter for ``Linear(in_dim, out_dim)``.

    Stored as two ``nn.Embedding`` tables keyed by ``car_row`` so the
    per-car parameters live in a single contiguous tensor (matches the
    FiLM ordinal embedding pattern in ``ShifterTransformer``).

    Forward:
        z      : [B, in_dim]
        row    : [B] long
        delta  = (alpha / rank) * A[row] @ B[row] @ z      → [B, out_dim]
    """

    def __init__(
        self,
        vocab: int,
        in_dim: int,
        out_dim: int,
        rank: int = 4,
        alpha: float = 4.0,
        b_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRAHead requires rank >= 1")
        self.vocab = vocab
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        # A : [vocab, out_dim, rank]  — flattened into Embedding
        # B : [vocab, rank, in_dim]   — flattened into Embedding
        self.lora_A = nn.Embedding(vocab, out_dim * rank)
        self.lora_B = nn.Embedding(vocab, rank * in_dim)
        nn.init.zeros_(self.lora_A.weight)
        nn.init.normal_(self.lora_B.weight, mean=0.0, std=b_init_std)

    def forward(self, z: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        a = self.lora_A(row).view(b, self.out_dim, self.rank)
        bm = self.lora_B(row).view(b, self.rank, self.in_dim)
        bz = torch.bmm(bm, z.unsqueeze(-1))            # [B, rank, 1]
        delta = torch.bmm(a, bz).squeeze(-1)            # [B, out_dim]
        return delta * self.scale

    def per_row_norm(self) -> torch.Tensor:
        """L2 norm of the (A, B) weights for each row.

        Returns ``[vocab]``. Cars with non-zero norm have accumulated
        specialization gradient; cars with norm ≈ 0 (only B's random
        init) are effectively at the global prior. Useful for the
        dashboard's "is this car specialized" signal.
        """
        with torch.no_grad():
            a_norm = self.lora_A.weight.norm(dim=1)       # [vocab]
            b_norm = self.lora_B.weight.norm(dim=1)       # [vocab]
            return torch.sqrt(a_norm * a_norm + b_norm * b_norm)

    def specialization_norm(self, row: int) -> float:
        """Per-car specialization signal. Excludes lora_B's random init
        so cars that have never received a gradient read ~0.

        Returns ``||lora_A[row]||`` which is exactly zero at startup and
        grows only when the row actually receives gradient pressure.
        """
        with torch.no_grad():
            return float(self.lora_A.weight[row].norm().item())

    def export_row(self, row: int) -> dict:
        """Pack one row's (A, B) weights into a serializable dict.

        Used by the training process to write
        ``checkpoints/per_car/{ord}/head_lora.pt`` as a portable backup.
        The global checkpoint remains the authoritative source.
        """
        with torch.no_grad():
            return {
                "rank": int(self.rank),
                "alpha": float(self.scale * self.rank),
                "in_dim": int(self.in_dim),
                "out_dim": int(self.out_dim),
                "lora_A": self.lora_A.weight[row].detach().cpu().clone(),
                "lora_B": self.lora_B.weight[row].detach().cpu().clone(),
            }

    def import_row(self, row: int, payload: dict) -> None:
        """Inverse of ``export_row``. Validates shape/rank match; raises
        ``ValueError`` if the saved file came from an incompatible
        config (different rank or hidden dim)."""
        for k in ("rank", "in_dim", "out_dim", "lora_A", "lora_B"):
            if k not in payload:
                raise ValueError(f"head_lora payload missing key {k!r}")
        if int(payload["rank"]) != self.rank:
            raise ValueError(
                f"head_lora rank mismatch: file has {payload['rank']}, "
                f"model expects {self.rank}")
        if int(payload["in_dim"]) != self.in_dim:
            raise ValueError(
                f"head_lora in_dim mismatch: file has {payload['in_dim']}, "
                f"model expects {self.in_dim}")
        if int(payload["out_dim"]) != self.out_dim:
            raise ValueError(
                f"head_lora out_dim mismatch: file has {payload['out_dim']}, "
                f"model expects {self.out_dim}")
        a = payload["lora_A"]
        b = payload["lora_B"]
        if a.shape != self.lora_A.weight[row].shape:
            raise ValueError(
                f"head_lora lora_A shape mismatch: {a.shape} vs "
                f"{self.lora_A.weight[row].shape}")
        if b.shape != self.lora_B.weight[row].shape:
            raise ValueError(
                f"head_lora lora_B shape mismatch: {b.shape} vs "
                f"{self.lora_B.weight[row].shape}")
        with torch.no_grad():
            self.lora_A.weight[row].copy_(a.to(self.lora_A.weight.device))
            self.lora_B.weight[row].copy_(b.to(self.lora_B.weight.device))
