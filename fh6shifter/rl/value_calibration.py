"""Value calibration of the Q-head against the warm-start BC policy.

Why this exists:
    The supervised checkpoint's `head_shift` Linear was trained as a 3-way
    classifier (cross-entropy on softmax(logits)). When those logits are
    *reinterpreted* as Q-values, the implicit policy is
    `softmax(Q/tau=1.0)`, which equals the BC policy exactly -- no
    calibration needed at tau=1.

    When `kl_temperature != 1.0` (sharpening or softening the BC anchor
    used during RL), the Q-head needs to be rescaled so that `argmax Q`
    still matches `argmax pi_BC`. That is what this step does.

    It also serves a safety purpose: the calibration step exercises the
    full forward path on real data, so a mismatched checkpoint surfaces
    before any checkpoint with mutated Q-head weights is written.

Protocol:
    1. Snapshot the warm-start head_shift into a frozen "bc_head" reference.
    2. Freeze everything except live head_shift.
    3. For `steps` iterations:
        forward through the (frozen) backbone -> hidden_last
        bc_logits = bc_head(hidden_last)        (frozen reference)
        live_logits = model.head_shift(hidden_last)
        target_probs = softmax(bc_logits)       (the BC policy, frozen)
        log_q = log_softmax(live_logits / tau)
        loss = KL(log_q || target_probs)
        AdamW step on head_shift only
    4. Unfreeze everything for the caller.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from ..model import ShifterTransformer


@dataclass
class CalibrationBatch:
    """One batch of states (no labels needed -- BC head supplies the target)."""
    x_seq: torch.Tensor          # [B, T, F]
    ord_row: torch.Tensor        # [B]
    drivetrain_id: torch.Tensor  # [B]
    class_id: torch.Tensor       # [B]
    scalars: torch.Tensor        # [B, scalar_dim]


@dataclass
class CalibrationResult:
    final_loss: float
    initial_loss: float
    steps_run: int
    argmax_agreement: float       # fraction of states where argmax Q == argmax pi_BC
    history: list[dict]           # [{step, loss}, ...]


def _set_head_only_trainable(model: ShifterTransformer) -> None:
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith("head_shift"))


def _unfreeze_all(model: ShifterTransformer) -> None:
    for p in model.parameters():
        p.requires_grad_(True)


def calibrate_q_head(
    model: ShifterTransformer,
    batches: Iterable[CalibrationBatch],
    *,
    kl_temperature: float = 1.0,
    lr: float = 5e-4,
    steps: int = 500,
    device: torch.device | str = "cpu",
) -> CalibrationResult:
    """Run Q-head calibration. Modifies `model.head_shift` in place.

    `batches` is an iterable; if it is shorter than `steps`, calibration
    stops early. Pass a cyclic iterator to oversample a small reference
    set.

    At kl_temperature=1.0, this is effectively a no-op: target == prediction
    at step 0, loss = 0, no gradient flows. The post-call invariant
    `argmax Q == argmax pi_BC` still holds trivially. The function still
    runs for `steps` iterations for plumbing-test purposes but converges
    instantly.
    """
    device = torch.device(device)
    model.to(device)

    # Frozen BC reference head (same weights as current head_shift)
    bc_head = copy.deepcopy(model.head_shift).to(device)
    for p in bc_head.parameters():
        p.requires_grad_(False)
    bc_head.eval()

    prev_req = {n: p.requires_grad for n, p in model.named_parameters()}
    _set_head_only_trainable(model)

    opt = torch.optim.AdamW(model.head_shift.parameters(), lr=lr)

    history: list[dict] = []
    initial_loss = float("nan")
    steps_run = 0

    for step, batch in enumerate(batches):
        if step >= steps:
            break
        x = batch.x_seq.to(device)
        ord_row = batch.ord_row.to(device)
        dt_id = batch.drivetrain_id.to(device)
        cls_id = batch.class_id.to(device)
        sc = batch.scalars.to(device)

        # Forward through the (frozen) backbone. The BC head needs
        # hidden_last, so the call returns both logits and hidden.
        out = model(x, ord_row, dt_id, cls_id, sc)
        live_logits = out["shift_logits"]
        hidden = out["hidden_last"]
        with torch.no_grad():
            bc_logits = bc_head(hidden)
            target_probs = bc_logits.softmax(dim=-1)

        log_q = F.log_softmax(live_logits / max(kl_temperature, 1e-6), dim=-1)
        loss = F.kl_div(log_q, target_probs, reduction="batchmean")

        if step == 0:
            initial_loss = float(loss.detach().item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append({"step": step, "loss": float(loss.detach().item())})
        steps_run = step + 1

    final_loss = history[-1]["loss"] if history else initial_loss

    # Restore previous requires_grad state
    for n, p in model.named_parameters():
        p.requires_grad_(prev_req.get(n, True))

    # Final agreement metric on the LAST batch (cheap; full-eval is the
    # caller's responsibility if they want a real held-out set).
    agreement = float("nan")
    if history:
        with torch.no_grad():
            out = model(x, ord_row, dt_id, cls_id, sc)
            live_argmax = out["shift_logits"].argmax(dim=-1)
            bc_argmax = bc_head(out["hidden_last"]).argmax(dim=-1)
            agreement = float((live_argmax == bc_argmax).float().mean().item())

    return CalibrationResult(
        final_loss=final_loss,
        initial_loss=initial_loss,
        steps_run=steps_run,
        argmax_agreement=agreement,
        history=history,
    )
