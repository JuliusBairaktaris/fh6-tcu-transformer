"""Tests for fh6shifter.rl.ewc."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch

from fh6shifter.model import ModelConfig, ShifterTransformer
from fh6shifter.rl.ewc import (
    FisherBatch, backbone_named_params, compute_diagonal_fisher,
    ewc_penalty, load_anchor, load_fisher, save_anchor, save_fisher,
    snapshot_anchor,
)


def _tiny_model(seed: int = 0) -> tuple[ShifterTransformer, ModelConfig]:
    """A small model for fast tests. Real config is larger; the logic is
    the same."""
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


def _random_batch(cfg: ModelConfig, batch_size: int = 4, seed: int = 0) -> FisherBatch:
    g = torch.Generator().manual_seed(seed)
    return FisherBatch(
        x_seq=torch.randn(batch_size, cfg.context, cfg.feature_dim, generator=g),
        ord_row=torch.randint(0, cfg.ordinal_vocab, (batch_size,), generator=g),
        drivetrain_id=torch.randint(0, cfg.drivetrain_vocab, (batch_size,), generator=g),
        class_id=torch.randint(0, cfg.class_vocab, (batch_size,), generator=g),
        scalars=torch.randn(batch_size, cfg.car_scalar_dim, generator=g),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_backbone_exempts_ordinal_by_default() -> None:
    model, _ = _tiny_model()
    names = [n for n, _ in backbone_named_params(model)]
    assert all(not n.startswith("embed_ordinal") for n in names)
    # Drivetrain/class exempted too with default flags
    assert all(not n.startswith("embed_drivetrain") for n in names)
    assert all(not n.startswith("embed_class") for n in names)
    # But the transformer blocks ARE included
    assert any("blocks.0" in n for n in names)
    assert any("head_shift" in n for n in names)


def test_backbone_includes_ordinal_when_flag_false() -> None:
    model, _ = _tiny_model()
    names = [n for n, _ in backbone_named_params(
        model, exempt_film_rows=False, exempt_ordinal_embeddings=False)]
    assert any(n.startswith("embed_ordinal") for n in names)


def test_anchor_matches_params() -> None:
    model, _ = _tiny_model(seed=11)
    anchor = snapshot_anchor(model)
    # Every anchor key should round-trip back to the model
    for n, p in model.named_parameters():
        if n in anchor:
            assert torch.allclose(anchor[n], p.detach().cpu())


def test_anchor_persistence_round_trip() -> None:
    model, _ = _tiny_model(seed=22)
    anchor = snapshot_anchor(model)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "anchor.pt"
        save_anchor(anchor, p)
        loaded = load_anchor(p)
        assert loaded is not None
        for k in anchor:
            assert k in loaded
            assert torch.allclose(anchor[k], loaded[k])


def test_fisher_deterministic_with_seed() -> None:
    """Same model + same RNG seed in compute -> same Fisher values."""
    model, cfg = _tiny_model(seed=33)
    batches = [_random_batch(cfg, batch_size=4, seed=7)]
    torch.manual_seed(99)
    f1 = compute_diagonal_fisher(model, batches, sample_action=False)
    torch.manual_seed(99)
    f2 = compute_diagonal_fisher(model, batches, sample_action=False)
    for k in f1:
        assert torch.allclose(f1[k], f2[k]), f"Fisher mismatch on {k}"


def test_fisher_is_nonnegative() -> None:
    """Diagonal Fisher is a sum of squares -- must be >= 0 element-wise."""
    model, cfg = _tiny_model(seed=44)
    batches = [_random_batch(cfg, batch_size=4, seed=i) for i in range(3)]
    fisher = compute_diagonal_fisher(model, batches)
    for k, v in fisher.items():
        assert (v >= 0).all(), f"Fisher has negative entries on {k}"


def test_fisher_persistence_round_trip() -> None:
    model, cfg = _tiny_model(seed=55)
    fisher = compute_diagonal_fisher(model, [_random_batch(cfg, 4, 0)])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "fisher.pt"
        save_fisher(fisher, p)
        loaded = load_fisher(p)
        assert loaded is not None
        for k in fisher:
            assert torch.allclose(fisher[k], loaded[k])


def test_penalty_zero_when_params_equal_anchor() -> None:
    """If theta == theta_anchor everywhere, EWC penalty is exactly 0."""
    model, cfg = _tiny_model(seed=66)
    anchor = snapshot_anchor(model)
    fisher = compute_diagonal_fisher(model, [_random_batch(cfg, 4, 0)])
    pen = ewc_penalty(model, anchor, fisher, lambda_=1000.0)
    assert pen.item() == 0.0


def test_penalty_positive_after_perturbation() -> None:
    """Move a single backbone param; penalty should be > 0."""
    model, cfg = _tiny_model(seed=77)
    anchor = snapshot_anchor(model)
    # Synthetic Fisher: all-ones (so any drift incurs penalty)
    fisher = {n: torch.ones_like(p)
              for n, p in backbone_named_params(model)}
    # Perturb head_shift weight
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "head_shift.weight" in n:
                p.add_(0.5)
    pen = ewc_penalty(model, anchor, fisher, lambda_=1.0)
    assert pen.item() > 0.0


def test_penalty_skips_exempt_params() -> None:
    """Perturbing an EXEMPT param (embed_ordinal) should not raise penalty."""
    model, _ = _tiny_model(seed=88)
    anchor = snapshot_anchor(model)
    # Synthetic Fisher: include the embed_ordinal key with all-ones to make
    # sure exemption is enforced by ewc_penalty, not by Fisher missingness.
    fisher: dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        fisher[n] = torch.ones_like(p)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "embed_ordinal" in n:
                p.add_(10.0)
                break
    pen = ewc_penalty(model, anchor, fisher, lambda_=1.0)
    # Exempt -> penalty stays 0
    assert pen.item() == 0.0


def test_penalty_zero_lambda_short_circuits() -> None:
    model, _ = _tiny_model(seed=99)
    anchor = snapshot_anchor(model)
    fisher = {n: torch.ones_like(p) for n, p in backbone_named_params(model)}
    pen = ewc_penalty(model, anchor, fisher, lambda_=0.0)
    assert pen.item() == 0.0


def main() -> int:
    tests = [
        test_backbone_exempts_ordinal_by_default,
        test_backbone_includes_ordinal_when_flag_false,
        test_anchor_matches_params,
        test_anchor_persistence_round_trip,
        test_fisher_deterministic_with_seed,
        test_fisher_is_nonnegative,
        test_fisher_persistence_round_trip,
        test_penalty_zero_when_params_equal_anchor,
        test_penalty_positive_after_perturbation,
        test_penalty_skips_exempt_params,
        test_penalty_zero_lambda_short_circuits,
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
