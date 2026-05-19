"""Tests for fh6shifter.rl.value_calibration."""

from __future__ import annotations

import math

import torch

from fh6shifter.model import ModelConfig, ShifterTransformer
from fh6shifter.rl.value_calibration import CalibrationBatch, calibrate_q_head


def _tiny_model(seed: int = 0) -> tuple[ShifterTransformer, ModelConfig]:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        feature_dim=4,
        context=8,
        dim=16,
        num_layers=1,
        num_heads=2,
        ffn_dim=32,
        ordinal_vocab=8,
        ordinal_embed_dim=4,
        drivetrain_vocab=3,
        drivetrain_embed_dim=2,
        class_vocab=4,
        class_embed_dim=2,
    )
    return ShifterTransformer(cfg).to("cpu"), cfg


def _batches(cfg: ModelConfig, n_batches: int, batch_size: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n_batches):
        yield CalibrationBatch(
            x_seq=torch.randn(batch_size, cfg.context, cfg.feature_dim, generator=g),
            ord_row=torch.randint(0, cfg.ordinal_vocab, (batch_size,), generator=g),
            drivetrain_id=torch.randint(0, cfg.drivetrain_vocab, (batch_size,), generator=g),
            class_id=torch.randint(0, cfg.class_vocab, (batch_size,), generator=g),
            scalars=torch.randn(batch_size, cfg.car_scalar_dim, generator=g),
        )


# ---------------------------------------------------------------------------

def test_tau_one_preserves_argmax() -> None:
    """At kl_temperature=1.0, calibration must preserve argmax exactly
    because target == prediction at step 0 -> no gradient."""
    model, cfg = _tiny_model(seed=1)
    # Snapshot reference argmax for a fixed batch
    with torch.no_grad():
        x_ref = torch.randn(4, cfg.context, cfg.feature_dim)
        ord_ref = torch.zeros(4, dtype=torch.long)
        dt_ref = torch.zeros(4, dtype=torch.long)
        cls_ref = torch.zeros(4, dtype=torch.long)
        sc_ref = torch.zeros(4, cfg.car_scalar_dim)
        out_pre = model(x_ref, ord_ref, dt_ref, cls_ref, sc_ref)
        argmax_pre = out_pre["shift_logits"].argmax(dim=-1).clone()

    result = calibrate_q_head(model, _batches(cfg, n_batches=20, seed=10),
                                kl_temperature=1.0, lr=5e-4, steps=20)

    with torch.no_grad():
        out_post = model(x_ref, ord_ref, dt_ref, cls_ref, sc_ref)
        argmax_post = out_post["shift_logits"].argmax(dim=-1)

    assert (argmax_pre == argmax_post).all(), \
        "tau=1 calibration should preserve argmax exactly"
    # At tau=1, loss starts at exactly 0 and stays there
    assert result.initial_loss == 0.0 or math.isclose(result.initial_loss, 0.0, abs_tol=1e-6)


def test_tau_scaling_converges_in_argmax() -> None:
    """At kl_temperature=2.0, head_shift must scale up so that
    argmax Q remains the same despite the division by tau."""
    model, cfg = _tiny_model(seed=2)
    held_out = next(_batches(cfg, 1, batch_size=64, seed=999))
    # Pre-calibration argmax
    with torch.no_grad():
        argmax_pre = model(held_out.x_seq, held_out.ord_row,
                            held_out.drivetrain_id, held_out.class_id,
                            held_out.scalars)["shift_logits"].argmax(dim=-1)

    result = calibrate_q_head(model,
                               _batches(cfg, n_batches=300, batch_size=16, seed=20),
                               kl_temperature=2.0, lr=1e-2, steps=300)

    with torch.no_grad():
        argmax_post = model(held_out.x_seq, held_out.ord_row,
                             held_out.drivetrain_id, held_out.class_id,
                             held_out.scalars)["shift_logits"].argmax(dim=-1)

    # >95% agreement on a held-out set
    agree = (argmax_pre == argmax_post).float().mean().item()
    assert agree >= 0.95, f"tau=2 calibration agreement {agree:.3f} < 0.95"
    # Loss should have come down meaningfully
    assert result.final_loss < result.initial_loss * 0.5, \
        f"calibration didn't reduce loss enough: {result.initial_loss:.4f} -> {result.final_loss:.4f}"


def test_calibration_leaves_backbone_unchanged() -> None:
    """Backbone params must be byte-identical pre/post calibration."""
    model, cfg = _tiny_model(seed=3)
    backbone_pre = {n: p.detach().clone() for n, p in model.named_parameters()
                    if not n.startswith("head_shift")}
    calibrate_q_head(model, _batches(cfg, n_batches=50, seed=30),
                       kl_temperature=2.0, lr=1e-2, steps=50)
    for n, p in model.named_parameters():
        if n.startswith("head_shift"):
            continue
        assert torch.allclose(backbone_pre[n], p), \
            f"backbone param {n} changed during calibration"


def test_returns_history() -> None:
    model, cfg = _tiny_model(seed=4)
    result = calibrate_q_head(model, _batches(cfg, n_batches=5, seed=40),
                                kl_temperature=1.5, lr=1e-3, steps=5)
    assert result.steps_run == 5
    assert len(result.history) == 5
    assert all("step" in h and "loss" in h for h in result.history)


def main() -> int:
    tests = [
        test_tau_one_preserves_argmax,
        test_tau_scaling_converges_in_argmax,
        test_calibration_leaves_backbone_unchanged,
        test_returns_history,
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
