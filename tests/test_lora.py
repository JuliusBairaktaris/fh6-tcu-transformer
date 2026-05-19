"""Tests for fh6shifter.lora and its integration with ShifterTransformer."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fh6shifter.lora import LoRAHead
from fh6shifter.model import ModelConfig, ShifterTransformer


def _tiny_cfg(*, lora_rank: int = 4) -> ModelConfig:
    return ModelConfig(
        feature_dim=4, context=8, dim=16, num_layers=1, num_heads=2,
        ffn_dim=32, ordinal_vocab=8, ordinal_embed_dim=4,
        drivetrain_vocab=3, drivetrain_embed_dim=2,
        class_vocab=4, class_embed_dim=2, car_scalar_dim=3,
        lora_rank=lora_rank,
    )


def test_lora_initial_delta_is_zero() -> None:
    """LoRA convention: lora_A is zero-initialized so the adapter
    contributes zero output at startup. Verifies the forward path
    doesn't leak gradient noise into the model's initial behavior."""
    torch.manual_seed(0)
    lora = LoRAHead(vocab=4, in_dim=16, out_dim=3, rank=4, alpha=4.0)
    z = torch.randn(8, 16)
    row = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    delta = lora(z, row)
    assert delta.shape == (8, 3)
    assert torch.allclose(delta, torch.zeros_like(delta))


def test_lora_delta_nonzero_after_a_drift() -> None:
    """After lora_A receives any update the delta becomes non-zero
    (lora_B is small-random by init, so once A is anywhere outside the
    null subspace the bmm produces a non-zero output)."""
    torch.manual_seed(1)
    lora = LoRAHead(vocab=4, in_dim=16, out_dim=3, rank=4, alpha=4.0)
    with torch.no_grad():
        # Push row 2's A weights off zero.
        lora.lora_A.weight[2] = torch.randn_like(lora.lora_A.weight[2]) * 0.1
    z = torch.randn(4, 16)
    row = torch.tensor([0, 2, 0, 2], dtype=torch.long)
    delta = lora(z, row)
    # Row 0 still zero, row 2 non-zero.
    assert torch.allclose(delta[0], torch.zeros(3))
    assert torch.allclose(delta[2], torch.zeros(3))
    assert not torch.allclose(delta[1], torch.zeros(3), atol=1e-7)
    assert not torch.allclose(delta[3], torch.zeros(3), atol=1e-7)


def test_lora_per_row_norm() -> None:
    """per_row_norm() returns 0 for unspecialized rows (after a's drift
    is reverted) and >0 for the specialized row."""
    torch.manual_seed(2)
    lora = LoRAHead(vocab=4, in_dim=16, out_dim=3, rank=4, alpha=4.0)
    # Initially A is zero, B is N(0, 0.02). per_row_norm includes B norm,
    # so all rows have small non-zero norm.
    norms = lora.per_row_norm()
    assert norms.shape == (4,)
    # All rows initially have similar (small) norm from B's random init.
    assert torch.all(norms > 0)
    # After A drifts on one row, that row's norm grows.
    with torch.no_grad():
        lora.lora_A.weight[2] += 1.0
    norms2 = lora.per_row_norm()
    assert norms2[2] > norms[2] + 1.0


def test_lora_gradient_flows_to_queried_row_only() -> None:
    """Gradient through nn.Embedding only flows to rows queried in the
    forward pass. A car never seen keeps its LoRA row at the init
    values; only seen-car rows accumulate updates."""
    torch.manual_seed(3)
    lora = LoRAHead(vocab=6, in_dim=8, out_dim=3, rank=2, alpha=2.0)
    z = torch.randn(4, 8, requires_grad=False)
    row = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    # Push A off zero so the forward yields non-zero delta and gradient
    # has a non-trivial path back.
    with torch.no_grad():
        lora.lora_A.weight.normal_(mean=0.0, std=0.1)
    delta = lora(z, row)
    loss = delta.sum()
    loss.backward()
    grads = lora.lora_A.weight.grad
    # Rows 1 and 2 should have grads; rows 0, 3, 4, 5 should be exactly 0.
    assert grads[0].abs().sum().item() == 0.0
    assert grads[3].abs().sum().item() == 0.0
    assert grads[4].abs().sum().item() == 0.0
    assert grads[5].abs().sum().item() == 0.0
    assert grads[1].abs().sum().item() > 0
    assert grads[2].abs().sum().item() > 0


def test_model_lora_disabled_when_rank_zero() -> None:
    """cfg.lora_rank=0 disables the LoRA branch entirely. The model
    has no head_shift_lora child and forward() behaves exactly like
    the pre-LoRA implementation."""
    cfg = _tiny_cfg(lora_rank=0)
    model = ShifterTransformer(cfg)
    assert model.head_shift_lora is None
    b = 4
    x = torch.randn(b, cfg.context, cfg.feature_dim)
    out = model(
        x,
        torch.zeros(b, dtype=torch.long),
        torch.zeros(b, dtype=torch.long),
        torch.zeros(b, dtype=torch.long),
        torch.zeros(b, cfg.car_scalar_dim),
    )
    assert out["shift_logits"].shape == (b, 3)


def test_model_lora_active_initial_delta_is_zero() -> None:
    """With LoRA enabled and freshly-initialized weights, the model's
    output must match a model whose LoRA branch was bypassed — confirms
    the zero-init invariant survives the model's _init_weights pass."""
    torch.manual_seed(42)
    cfg = _tiny_cfg(lora_rank=4)
    model = ShifterTransformer(cfg)
    assert model.head_shift_lora is not None
    # lora_A must be all zero immediately after construction.
    assert torch.allclose(
        model.head_shift_lora.lora_A.weight,
        torch.zeros_like(model.head_shift_lora.lora_A.weight),
    )
    # The model's shift_logits must equal a manual head_shift forward
    # (i.e. the LoRA delta is exactly zero).
    b = 4
    x = torch.randn(b, cfg.context, cfg.feature_dim)
    ord_row = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    out = model(
        x, ord_row,
        torch.zeros(b, dtype=torch.long),
        torch.zeros(b, dtype=torch.long),
        torch.zeros(b, cfg.car_scalar_dim),
    )
    # The hidden last must produce identical logits when fed through
    # head_shift directly — LoRA contribution is 0.
    last = out["hidden_last"]
    manual_logits = model.head_shift(last)
    assert torch.allclose(out["shift_logits"], manual_logits, atol=1e-6)


def test_old_checkpoint_loads_non_strict() -> None:
    """A pre-LoRA state_dict (no head_shift_lora keys) must still load
    cleanly via strict=False — the trainer falls back to non-strict
    loading specifically for this case."""
    torch.manual_seed(7)
    cfg_old = _tiny_cfg(lora_rank=0)
    cfg_new = _tiny_cfg(lora_rank=4)
    model_old = ShifterTransformer(cfg_old)
    model_new = ShifterTransformer(cfg_new)
    sd_old = model_old.state_dict()
    missing, unexpected = model_new.load_state_dict(sd_old, strict=False)
    # Missing keys should be exactly the LoRA params.
    assert all("head_shift_lora" in k for k in missing)
    assert not unexpected
    # After non-strict load, lora_A is still zero (kept from init).
    assert torch.allclose(
        model_new.head_shift_lora.lora_A.weight,
        torch.zeros_like(model_new.head_shift_lora.lora_A.weight),
    )


def test_lora_specialization_diverges_under_training() -> None:
    """After a short training loop targeting one specific car ordinal,
    that car's LoRA row accumulates non-zero norm while other rows
    stay near their init norm."""
    torch.manual_seed(11)
    cfg = _tiny_cfg(lora_rank=4)
    model = ShifterTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    b = 8
    target_row = 3
    init_a_norm = model.head_shift_lora.lora_A.weight.norm(dim=1).clone()
    for _ in range(30):
        x = torch.randn(b, cfg.context, cfg.feature_dim)
        ord_row = torch.full((b,), target_row, dtype=torch.long)
        out = model(
            x, ord_row,
            torch.zeros(b, dtype=torch.long),
            torch.zeros(b, dtype=torch.long),
            torch.zeros(b, cfg.car_scalar_dim),
        )
        action = torch.randint(0, 3, (b,))
        loss = F.cross_entropy(out["shift_logits"], action)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    final_a_norm = model.head_shift_lora.lora_A.weight.norm(dim=1)
    # The trained row moved; un-queried rows stayed (numerically) at zero.
    assert final_a_norm[target_row] > 0
    for other in range(cfg.ordinal_vocab):
        if other == target_row:
            continue
        # AdamW with weight_decay 0 means no decay pressure pulls
        # untouched rows; their grads remained zero so the row stays
        # at the init (zeros).
        assert torch.allclose(
            model.head_shift_lora.lora_A.weight[other],
            torch.zeros_like(model.head_shift_lora.lora_A.weight[other]),
        ), f"row {other} drifted unexpectedly"


def main() -> int:
    tests = [
        test_lora_initial_delta_is_zero,
        test_lora_delta_nonzero_after_a_drift,
        test_lora_per_row_norm,
        test_lora_gradient_flows_to_queried_row_only,
        test_model_lora_disabled_when_rank_zero,
        test_model_lora_active_initial_delta_is_zero,
        test_old_checkpoint_loads_non_strict,
        test_lora_specialization_diverges_under_training,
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
