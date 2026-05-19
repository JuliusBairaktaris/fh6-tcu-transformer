"""Double DQN training step with BC-KL anchor and EWC penalty.

One step = sample a batch from PER, forward through the online model,
compute TD target, TD loss, BC-KL loss against the warm-start BC policy,
EWC penalty against the warm-start backbone, optimize.

Default: discount = 0 (bandit). The target reduces to `r` and the target
network is unused. The infrastructure for non-zero discount is in place
(target_model forward, Double DQN action selection) so flipping
discount > 0 costs no rewrite.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..model import ShifterTransformer
from .ewc import ewc_penalty


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class DQNStepConfig:
    discount: float = 0.0
    double_dqn: bool = True
    bc_anchor_lambda: float = 1.0          # current lambda_bc for this step
    bc_anchor_kl_temperature: float = 1.0
    ewc_lambda: float = 1000.0
    ewc_exempt_film_rows: bool = True
    ewc_exempt_ordinal_embeddings: bool = True
    grad_clip_norm: float = 1.0
    target_polyak_tau: float = 0.005       # 0 = no soft-update this step


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_target_model(online: ShifterTransformer) -> ShifterTransformer:
    """Deep-copy + freeze. Use ONLY for Q-targets, never for forward in the
    online graph."""
    target = copy.deepcopy(online)
    for p in target.parameters():
        p.requires_grad_(False)
    target.eval()
    return target


def polyak_update(online: ShifterTransformer, target: ShifterTransformer,
                  tau: float) -> None:
    """target = tau * online + (1 - tau) * target, in place."""
    if tau <= 0:
        return
    with torch.no_grad():
        for op, tp in zip(online.parameters(), target.parameters()):
            tp.data.mul_(1.0 - tau).add_(op.data, alpha=tau)


def freeze_clone(model: ShifterTransformer) -> ShifterTransformer:
    """Frozen clone for the BC-KL anchor. Different from target_model only
    in intent."""
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------

def dqn_step(
    *,
    online: ShifterTransformer,
    target: ShifterTransformer | None,
    bc_ref: ShifterTransformer | None,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    ewc_anchor: dict | None,
    ewc_fisher: dict | None,
    config: DQNStepConfig,
    next_batch: dict | None = None,
) -> dict[str, float]:
    """Run one DQN training step. Returns a metrics dict.

    `batch` must have the keys produced by PrioritizedReplayBuffer.sample:
        states [B, T, F], scalars [B, S], ord_row [B], drivetrain [B],
        cls [B], action [B], reward [B], is_weight [B], indices [B].

    `next_batch` is only required when config.discount > 0; it should
    mirror `batch` shape but contain s' states. For γ=0 bandit (default),
    pass None.

    On return, the caller should:
      1. Read metrics["td_error_per_sample"] to update PER priorities
      2. Optionally call polyak_update(online, target, tau) -- this fn
         does NOT update the target model itself.
    """
    device = next(online.parameters()).device

    x = torch.as_tensor(batch["states"], device=device)
    sc = torch.as_tensor(batch["scalars"], device=device)
    ord_row = torch.as_tensor(batch["ord_row"], device=device, dtype=torch.long)
    dt_id = torch.as_tensor(batch["drivetrain"], device=device, dtype=torch.long)
    cls_id = torch.as_tensor(batch["cls"], device=device, dtype=torch.long)
    action = torch.as_tensor(batch["action"], device=device, dtype=torch.long)
    reward = torch.as_tensor(batch["reward"], device=device, dtype=torch.float32)
    is_w = torch.as_tensor(batch["is_weight"], device=device, dtype=torch.float32)

    online.train()
    out = online(x, ord_row, dt_id, cls_id, sc)
    q_all = out["shift_logits"]                          # [B, 3] Q-values
    q_taken = q_all.gather(1, action.unsqueeze(-1)).squeeze(-1)   # [B]

    # --- TD target -------------------------------------------------------
    if config.discount > 0 and next_batch is not None and target is not None:
        x2 = torch.as_tensor(next_batch["states"], device=device)
        sc2 = torch.as_tensor(next_batch["scalars"], device=device)
        ord2 = torch.as_tensor(next_batch["ord_row"], device=device, dtype=torch.long)
        dt2 = torch.as_tensor(next_batch["drivetrain"], device=device, dtype=torch.long)
        cls2 = torch.as_tensor(next_batch["cls"], device=device, dtype=torch.long)
        with torch.no_grad():
            if config.double_dqn:
                # Action selection via online, value lookup via target
                q_online_next = online(x2, ord2, dt2, cls2, sc2)["shift_logits"]
                a_star = q_online_next.argmax(dim=-1)
                q_target_next = target(x2, ord2, dt2, cls2, sc2)["shift_logits"]
                q_next = q_target_next.gather(1, a_star.unsqueeze(-1)).squeeze(-1)
            else:
                q_target_next = target(x2, ord2, dt2, cls2, sc2)["shift_logits"]
                q_next = q_target_next.max(dim=-1).values
        td_target = reward + config.discount * q_next
    else:
        # Bandit: target = r
        td_target = reward

    # --- TD loss with PER importance weight ------------------------------
    td_error = (q_taken - td_target.detach())
    td_loss = (is_w * td_error.pow(2)).mean()

    # --- BC-KL anchor ----------------------------------------------------
    bc_kl = torch.zeros((), device=device)
    if bc_ref is not None and config.bc_anchor_lambda > 0:
        with torch.no_grad():
            bc_logits = bc_ref(x, ord_row, dt_id, cls_id, sc)["shift_logits"]
            bc_probs = bc_logits.softmax(dim=-1)
        log_q = F.log_softmax(
            q_all / max(config.bc_anchor_kl_temperature, 1e-6), dim=-1
        )
        bc_kl = F.kl_div(log_q, bc_probs, reduction="batchmean")

    # --- EWC penalty -----------------------------------------------------
    ewc = ewc_penalty(
        online, ewc_anchor, ewc_fisher,
        lambda_=config.ewc_lambda,
        exempt_film_rows=config.ewc_exempt_film_rows,
        exempt_ordinal_embeddings=config.ewc_exempt_ordinal_embeddings,
    )

    total = td_loss + config.bc_anchor_lambda * bc_kl + ewc

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    if config.grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(online.parameters(), config.grad_clip_norm)
    optimizer.step()

    # Per-sample TD error for PER priority update (detached, on CPU)
    with torch.no_grad():
        td_per = td_error.detach().abs().cpu().numpy()

    return {
        "loss_total": float(total.item()),
        "loss_td": float(td_loss.item()),
        "loss_bc_kl": float(bc_kl.item()) if isinstance(bc_kl, torch.Tensor) else 0.0,
        "loss_ewc": float(ewc.item()),
        "td_error_mean": float(td_per.mean()),
        "td_error_per_sample": td_per,   # parallel to batch["indices"]
        "q_mean": float(q_all.mean().item()),
        "q_taken_mean": float(q_taken.mean().item()),
        "reward_mean": float(reward.mean().item()),
    }
