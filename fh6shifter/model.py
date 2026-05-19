"""Shift policy model: tiny causal Transformer with FiLM car conditioning.

Architecture (locked in docs/ARCHITECTURE.md sec. 3):

    input:  [B, T=64, F=13]  scalar features per tick
    proj:   Linear(13, D=64)
    + sinusoidal positional encoding (T=64)
    block_l (l=0..L-1):
        LayerNorm
        CausalSelfAttention(D=64, heads=4)
        + residual
        FiLM(car_vec -> (gamma, beta)) modulation
        LayerNorm
        FFN: Linear(D, 128) -> GELU -> Linear(128, D)
        + residual
    take last timestep
    heads:
        shift_logits  = Linear(D, 3)
        clutch_params = sigmoid(Linear(D, 2)) * 200 ms

Car conditioning vector (29 dim):
    embed_ordinal(car_ordinal)            # [16]
    embed_drivetrain(drivetrain_id)        # [4]
    embed_class(class_id)                  # [4]
    [max_rpm_norm, idle_rpm_norm, pi_norm, num_cyl_norm, peak_power_rpm_norm]  # [5]

LoRA on output heads is opt-in (see ARCHITECTURE.md sec. 3.1) and lives in
its own module so it can be loaded independently of the global backbone.
"""

from __future__ import annotations

from dataclasses import dataclass

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import LoRAHead

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int = 15
    context: int = 64
    dim: int = 64
    num_layers: int = 2
    num_heads: int = 4
    ffn_dim: int = 128

    ordinal_vocab: int = 256
    ordinal_embed_dim: int = 16
    drivetrain_vocab: int = 4
    drivetrain_embed_dim: int = 4
    class_vocab: int = 8
    class_embed_dim: int = 4
    car_scalar_dim: int = 5

    film_hidden: int = 128
    clutch_max_ms: float = 200.0

    # Dropout applied after each transformer block's FFN. Default 0 so the
    # supervised-BC path is byte-identical. RL training sets this to ~0.05
    # (DroQ-inspired regularization). nn.Dropout has no learned parameters,
    # so changing this never breaks state_dict round-trips.
    dropout: float = 0.0

    # Per-car LoRA adapter on head_shift (docs/ARCHITECTURE.md §3.1).
    # rank=0 disables the LoRA branch entirely (forward == pre-LoRA). With
    # rank>=1 the adapter is "always on"; lora_A is zero-init so initial
    # delta is 0 and per-car specialization accumulates from gradient
    # pressure on the rows actually seen during training.
    lora_rank: int = 4
    lora_alpha: float = 4.0

    @property
    def car_vec_dim(self) -> int:
        return (
            self.ordinal_embed_dim
            + self.drivetrain_embed_dim
            + self.class_embed_dim
            + self.car_scalar_dim
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def sinusoidal_position(context: int, dim: int) -> torch.Tensor:
    """Standard sin/cos positional encoding. Returns [T, D]."""
    pe = torch.zeros(context, dim)
    pos = torch.arange(0, context, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.out = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, T, Hd]
        q, k, v = qkv[0], qkv[1], qkv[2]
        # F.scaled_dot_product_attention with is_causal=True uses the fused
        # kernel on CUDA/ROCm and falls back gracefully elsewhere.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().reshape(b, t, d)
        return self.out(out)


class FiLM(nn.Module):
    """car_vec -> (gamma, beta) applied per channel."""

    def __init__(self, car_vec_dim: int, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(car_vec_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * dim),
        )
        self.dim = dim

    def forward(self, x: torch.Tensor, car_vec: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D],  car_vec: [B, V]
        gb = self.net(car_vec)  # [B, 2D]
        gamma, beta = gb[:, : self.dim], gb[:, self.dim :]
        # broadcast across T
        return gamma.unsqueeze(1) * x + beta.unsqueeze(1)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg.dim, cfg.num_heads)
        self.film = FiLM(cfg.car_vec_dim, cfg.dim, cfg.film_hidden)
        self.ln2 = nn.LayerNorm(cfg.dim)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, cfg.ffn_dim),
            nn.GELU(),
            nn.Linear(cfg.ffn_dim, cfg.dim),
        )
        # nn.Dropout has no parameters -> state_dict round-trip with
        # supervised checkpoints stays valid regardless of cfg.dropout.
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, car_vec: torch.Tensor) -> torch.Tensor:
        h = x + self.attn(self.ln1(x))
        h = self.film(h, car_vec)
        h = h + self.dropout(self.ffn(self.ln2(h)))
        return h


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------

class ShifterTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(cfg.feature_dim, cfg.dim)
        self.register_buffer("pos", sinusoidal_position(cfg.context, cfg.dim))

        # Car embeddings
        self.embed_ordinal = nn.Embedding(cfg.ordinal_vocab, cfg.ordinal_embed_dim)
        self.embed_drivetrain = nn.Embedding(cfg.drivetrain_vocab, cfg.drivetrain_embed_dim)
        self.embed_class = nn.Embedding(cfg.class_vocab, cfg.class_embed_dim)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm_out = nn.LayerNorm(cfg.dim)

        # Heads
        self.head_shift = nn.Linear(cfg.dim, 3)
        self.head_clutch = nn.Linear(cfg.dim, 2)

        self._init_weights()

        # Per-car LoRA on the shift head. Built AFTER _init_weights so
        # the LoRAHead's own lora_A zero-init survives (the generic
        # nn.Embedding pass in _init_weights would otherwise overwrite
        # the zeros with N(0, 0.02), breaking the LoRA "identity at
        # initialization" invariant). rank=0 disables the adapter.
        if cfg.lora_rank > 0:
            self.head_shift_lora: LoRAHead | None = LoRAHead(
                vocab=cfg.ordinal_vocab, in_dim=cfg.dim, out_dim=3,
                rank=cfg.lora_rank, alpha=cfg.lora_alpha,
            )
        else:
            self.head_shift_lora = None

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    # ---------- forward helpers --------------------------------------------

    def car_vec(
        self,
        ordinal_row: torch.Tensor,        # [B] long
        drivetrain_id: torch.Tensor,      # [B] long
        class_id: torch.Tensor,           # [B] long
        scalars: torch.Tensor,            # [B, 5]
    ) -> torch.Tensor:
        v_ord = self.embed_ordinal(ordinal_row)
        v_dt = self.embed_drivetrain(drivetrain_id)
        v_cls = self.embed_class(class_id)
        return torch.cat([v_ord, v_dt, v_cls, scalars], dim=-1)

    def forward(
        self,
        x_seq: torch.Tensor,                # [B, T, F]
        ordinal_row: torch.Tensor,          # [B]
        drivetrain_id: torch.Tensor,        # [B]
        class_id: torch.Tensor,             # [B]
        scalars: torch.Tensor,              # [B, 5]
    ) -> dict[str, torch.Tensor]:
        b, t, _ = x_seq.shape
        assert t == self.cfg.context, f"expected T={self.cfg.context}, got {t}"

        car_vec = self.car_vec(ordinal_row, drivetrain_id, class_id, scalars)  # [B, V]

        h = self.proj(x_seq) + self.pos.unsqueeze(0)
        for blk in self.blocks:
            h = blk(h, car_vec)
        h = self.norm_out(h)
        last = h[:, -1, :]  # [B, D]

        shift_logits = self.head_shift(last)                    # [B, 3]
        # Per-car LoRA delta (docs/ARCHITECTURE.md §3.1). lora_A starts at
        # zero so the initial contribution is 0; rows receive gradient
        # only when the corresponding car appears in a training batch, so
        # specialization accumulates only for cars seen in the data.
        if self.head_shift_lora is not None:
            shift_logits = shift_logits + self.head_shift_lora(last, ordinal_row)
        clutch_raw = self.head_clutch(last)                     # [B, 2]
        clutch_ms = torch.sigmoid(clutch_raw) * self.cfg.clutch_max_ms

        return {
            "shift_logits": shift_logits,
            "clutch_press_ms": clutch_ms[:, 0],
            "clutch_release_ms": clutch_ms[:, 1],
            "hidden_last": last,
        }

    # ---------- utilities --------------------------------------------------

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Embedding table allocation (separate from torch.nn.Embedding so we can
# resize/persist independently)
# ---------------------------------------------------------------------------

class OrdinalTable:
    """car_ordinal -> embedding_row_id, with mean-init for unseen ordinals.

    Persistence is handled by checkpoints/global/embedding_index.json. The
    embedding *weights* live inside the model's nn.Embedding (saved with the
    main checkpoint). This class only manages the integer index mapping.
    """

    # Row 0 is the heuristic prior / null car. Reserved at training time for the
    # bootstrap heuristic samples (see fh6shifter.heuristic). At inference
    # time it is NEVER used: unseen cars are assigned a fresh row >= 1 and
    # initialised from the mean of trained user rows (excluding row 0).
    # This keeps the model's behavior on a brand-new car the average of
    # real user driving on prior cars, not the raw heuristic prior.
    NULL_ROW = 0

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self._mapping: dict[int, int] = {}
        # User cars start from row 1. get_or_assign never returns 0.
        self._next_free: int = 1

    def __len__(self) -> int:
        # Count of user cars only (row 0 is the reserved null prior).
        return self._next_free - 1

    def get_or_assign(self, ordinal: int) -> tuple[int, bool]:
        """Returns (row_id, is_new). Row 0 is never returned -- reserved."""
        if ordinal in self._mapping:
            return self._mapping[ordinal], False
        if self._next_free >= self.vocab_size:
            raise IndexError(f"ordinal table full at {self.vocab_size}; resize required")
        row = self._next_free
        self._mapping[ordinal] = row
        self._next_free += 1
        return row, True

    def get(self, ordinal: int) -> int | None:
        return self._mapping.get(ordinal)

    def to_dict(self) -> dict:
        return {"mapping": {str(k): v for k, v in self._mapping.items()}, "next_free": self._next_free}

    @classmethod
    def from_dict(cls, d: dict, vocab_size: int) -> "OrdinalTable":
        t = cls(vocab_size)
        t._mapping = {int(k): int(v) for k, v in d.get("mapping", {}).items()}
        t._next_free = int(d.get("next_free", len(t._mapping)))
        return t

    def initialize_new_row(self, model: ShifterTransformer, row: int) -> None:
        """Set a freshly-assigned row to the mean of other user rows.

        Row 0 is the heuristic prior -- left at its trained-from-bootstrap state and
        excluded from the mean. New user-car rows start near the average of
        already-seen user cars (or random init if none yet).
        """
        if row == self.NULL_ROW:
            return
        with torch.no_grad():
            w = model.embed_ordinal.weight
            user_rows = [v for k, v in self._mapping.items()
                         if v != row and v != self.NULL_ROW]
            if not user_rows:
                return
            mean = w[user_rows].mean(dim=0)
            w[row] = mean
