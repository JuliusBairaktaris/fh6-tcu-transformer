"""Elastic Weight Consolidation (Kirkpatrick et al. 2017) for the shifter
backbone.

The intuition: after warm-starting the model on the heuristic-bootstrapped BC
checkpoint, we have a sensible-driving prior. As online RL fine-tunes the
network, EWC penalizes deviations from this anchor *in proportion to how
important each parameter was to the BC policy*. Important parameters are
held nearly fixed; unimportant ones are free to move.

Importance = diagonal of the Fisher information matrix, approximated as
the expectation of squared log-likelihood gradients under the BC policy:

    F_i = E_{s ~ data, a ~ pi_BC(.|s)} [ (d log pi_BC(a|s) / d theta_i)^2 ]

We compute this *once* on a frozen snapshot of the BC checkpoint, then keep
the (F, anchor) pair constant throughout RL training.

What is anchored:
    Everything in the backbone (proj, blocks, norm_out, head_shift, FiLM
    MLPs, head_clutch). These define the "general driving" prior.

What is NOT anchored (free to drift):
    embed_ordinal.weight  (per-car FiLM rows -- the specialization lever)
    embed_drivetrain.weight, embed_class.weight  (when exempt_ordinal_embeddings)

The two exemption flags are independent; the plan exempts both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Param selection
# ---------------------------------------------------------------------------

def _is_exempt(name: str, *, exempt_film_rows: bool,
               exempt_ordinal_embeddings: bool) -> bool:
    """The two exemption flags toggle different name patterns.

    `exempt_film_rows` and `exempt_ordinal_embeddings` both exempt the
    `embed_ordinal.weight` parameter (the per-car rows ARE the FiLM
    specialization rows in this architecture). Either flag suffices.

    `exempt_ordinal_embeddings` additionally exempts the drivetrain and
    class category embeddings, which may need to drift over time.
    """
    if exempt_film_rows and name.startswith("embed_ordinal"):
        return True
    if exempt_ordinal_embeddings:
        if name.startswith("embed_ordinal") or \
           name.startswith("embed_drivetrain") or \
           name.startswith("embed_class"):
            return True
    return False


def backbone_named_params(model: torch.nn.Module, *,
                           exempt_film_rows: bool = True,
                           exempt_ordinal_embeddings: bool = True
                           ) -> list[tuple[str, torch.nn.Parameter]]:
    """Return the (name, param) pairs that EWC anchors -- backbone only."""
    out: list[tuple[str, torch.nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_exempt(name, exempt_film_rows=exempt_film_rows,
                       exempt_ordinal_embeddings=exempt_ordinal_embeddings):
            continue
        out.append((name, p))
    return out


# ---------------------------------------------------------------------------
# Anchor
# ---------------------------------------------------------------------------

def snapshot_anchor(model: torch.nn.Module, *,
                     exempt_film_rows: bool = True,
                     exempt_ordinal_embeddings: bool = True
                     ) -> dict[str, torch.Tensor]:
    """Frozen copy of the EWC-relevant params at warm-start.

    Returns CPU tensors detached from the computation graph.
    """
    params = backbone_named_params(
        model, exempt_film_rows=exempt_film_rows,
        exempt_ordinal_embeddings=exempt_ordinal_embeddings,
    )
    return {n: p.detach().clone().cpu() for n, p in params}


def save_anchor(anchor: dict[str, torch.Tensor], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(anchor, p)


def load_anchor(path: str | Path) -> dict[str, torch.Tensor] | None:
    p = Path(path)
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Fisher information (diagonal approximation)
# ---------------------------------------------------------------------------

@dataclass
class FisherBatch:
    """One mini-batch for Fisher computation.

    Shapes mirror what the model.forward call expects:
        x_seq:   [B, T, F]
        ord_row: [B]
        drivetrain_id: [B]
        class_id: [B]
        scalars: [B, scalar_dim]

    The action sampled from pi_BC is computed internally; the caller does
    NOT pass actions.
    """
    x_seq: torch.Tensor
    ord_row: torch.Tensor
    drivetrain_id: torch.Tensor
    class_id: torch.Tensor
    scalars: torch.Tensor


def compute_diagonal_fisher(
    model: torch.nn.Module,
    batches: Iterable[FisherBatch],
    *,
    exempt_film_rows: bool = True,
    exempt_ordinal_embeddings: bool = True,
    sample_action: bool = True,
    max_samples: int | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the diagonal Fisher information matrix.

    Pseudocode:
        for each sample s in batches:
            logits = model(s) -> [B, 3] (treated as Q-values OR logits)
            log_probs = log_softmax(logits)
            if sample_action: a ~ Categorical(probs)
            else:             a = argmax(probs)
            loss = -log_probs[range, a].sum()
            grads = autograd.grad(loss, params)
            F[name] += grads^2
        F /= total_samples

    Use sample_action=True (default) for the "true" Fisher per Kirkpatrick
    2017; use False to match the simpler empirical-Fisher variant used in
    some implementations.
    """
    named = backbone_named_params(
        model, exempt_film_rows=exempt_film_rows,
        exempt_ordinal_embeddings=exempt_ordinal_embeddings,
    )
    if not named:
        return {}
    device = named[0][1].device
    fisher: dict[str, torch.Tensor] = {
        n: torch.zeros_like(p, device=device) for n, p in named
    }

    # Save and restore the original grad-enabled state of these params.
    prev_req = [p.requires_grad for _, p in named]
    for _, p in named:
        p.requires_grad_(True)

    model.eval()
    total = 0
    for batch in batches:
        out = model(
            batch.x_seq.to(device),
            batch.ord_row.to(device),
            batch.drivetrain_id.to(device),
            batch.class_id.to(device),
            batch.scalars.to(device),
        )
        logits = out["shift_logits"]
        log_probs = F.log_softmax(logits, dim=-1)
        if sample_action:
            probs = log_probs.exp()
            a = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            a = log_probs.argmax(dim=-1)
        # Per-sample log-likelihood; sum over batch for one autograd call
        ll = log_probs.gather(1, a.unsqueeze(-1)).squeeze(-1).sum()
        grads = torch.autograd.grad(
            ll, [p for _, p in named], retain_graph=False, allow_unused=True,
        )
        for (n, _), g in zip(named, grads):
            if g is None:
                continue
            fisher[n] += g.detach() ** 2
        total += int(batch.x_seq.shape[0])
        if max_samples is not None and total >= max_samples:
            break

    if total > 0:
        for n in fisher:
            fisher[n] = fisher[n] / float(total)
    # Restore requires_grad state
    for (_, p), req in zip(named, prev_req):
        p.requires_grad_(req)
    return fisher


def save_fisher(fisher: dict[str, torch.Tensor], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cpu = {n: t.detach().cpu() for n, t in fisher.items()}
    torch.save(cpu, p)


def load_fisher(path: str | Path) -> dict[str, torch.Tensor] | None:
    p = Path(path)
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Penalty term
# ---------------------------------------------------------------------------

def ewc_penalty(
    model: torch.nn.Module,
    anchor: dict[str, torch.Tensor] | None,
    fisher: dict[str, torch.Tensor] | None,
    *,
    lambda_: float,
    exempt_film_rows: bool = True,
    exempt_ordinal_embeddings: bool = True,
) -> torch.Tensor:
    """Compute  lambda * sum_i F_i * (theta_i - theta_anchor_i)^2.

    Returns a scalar tensor on the model's device, with gradients flowing
    back to the live params. Returns zero (still as a tensor) when anchor
    or fisher is unset, so the train step can call this unconditionally.
    """
    device = next(model.parameters()).device
    if anchor is None or fisher is None or lambda_ <= 0:
        return torch.zeros((), device=device)
    total = torch.zeros((), device=device)
    params = backbone_named_params(
        model, exempt_film_rows=exempt_film_rows,
        exempt_ordinal_embeddings=exempt_ordinal_embeddings,
    )
    for n, p in params:
        if n not in anchor or n not in fisher:
            continue
        a = anchor[n].to(device)
        f = fisher[n].to(device)
        total = total + (f * (p - a) ** 2).sum()
    return lambda_ * total
