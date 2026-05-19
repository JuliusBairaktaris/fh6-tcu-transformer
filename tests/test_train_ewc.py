"""Tests for the EWC wiring in fh6shifter.train (supervised BC path)."""

from __future__ import annotations

import numpy as np
import torch

from fh6shifter.model import ModelConfig, OrdinalTable, ShifterTransformer
from fh6shifter.rl.ewc import snapshot_anchor
from fh6shifter.train import (
    ReservoirBuffer, TrainingSample, _batch_to_tensors, _build_fisher_batches_from_buffer,
    _train_step,
)


def _tiny_model(seed: int = 0) -> tuple[ShifterTransformer, ModelConfig]:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        feature_dim=4, context=8, dim=16, num_layers=1, num_heads=2,
        ffn_dim=32, ordinal_vocab=8, ordinal_embed_dim=4,
        drivetrain_vocab=3, drivetrain_embed_dim=2,
        class_vocab=4, class_embed_dim=2, car_scalar_dim=3,
    )
    return ShifterTransformer(cfg).to("cpu"), cfg


def _make_sample(action: int, cfg: ModelConfig, use_null_car: bool = True,
                  car_ordinal: int = 0, seed: int = 0) -> TrainingSample:
    rng = np.random.default_rng(seed)
    return TrainingSample(
        car_ordinal=car_ordinal,
        drivetrain_id=0,
        class_id=0,
        scalars=rng.standard_normal(cfg.car_scalar_dim).astype(np.float32),
        x_seq=rng.standard_normal((cfg.context, cfg.feature_dim)).astype(np.float32),
        action=action,
        quality=1.0,
        is_shift=(action != 0),
        use_null_car=use_null_car,
    )


def test_train_step_zero_ewc_when_anchor_unset() -> None:
    """No anchor / fisher -> loss_ewc = 0 and loss == loss_ce."""
    model, cfg = _tiny_model(seed=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    table = OrdinalTable(cfg.ordinal_vocab)
    samples = [_make_sample(i % 3, cfg, seed=i) for i in range(6)]
    batch = _batch_to_tensors(samples, torch.device("cpu"), table, cfg.car_scalar_dim)
    metrics = _train_step(model, opt, batch, alpha_heuristic=1.0)
    assert metrics["loss_ewc"] == 0.0
    assert abs(metrics["loss"] - metrics["loss_ce"]) < 1e-6


def test_train_step_ewc_penalty_strictly_positive() -> None:
    """With anchor + fake unit-fisher + lambda>0, the penalty is positive
    after any backward step that moves the params away from the anchor."""
    model, cfg = _tiny_model(seed=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)  # big LR -> guaranteed drift
    table = OrdinalTable(cfg.ordinal_vocab)
    anchor = snapshot_anchor(model)
    # Fake fisher with all-ones for every anchored param. Forces the penalty
    # to be exactly sum((theta - anchor)^2) over anchored params.
    fisher = {k: torch.ones_like(v) for k, v in anchor.items()}

    samples = [_make_sample(i % 3, cfg, seed=i) for i in range(12)]
    batch = _batch_to_tensors(samples, torch.device("cpu"), table, cfg.car_scalar_dim)

    # First step at the anchor -> drift is zero -> penalty is zero.
    m0 = _train_step(model, opt, batch, alpha_heuristic=1.0,
                     ewc_anchor=anchor, ewc_fisher=fisher, ewc_lambda=1.0)
    assert m0["loss_ewc"] >= 0.0  # may be tiny non-zero after first step's grad

    # After several more steps the params have drifted noticeably.
    for _ in range(5):
        m1 = _train_step(model, opt, batch, alpha_heuristic=1.0,
                         ewc_anchor=anchor, ewc_fisher=fisher, ewc_lambda=1.0)
    assert m1["loss_ewc"] > 0.0


def test_train_step_ewc_lambda_zero_is_inactive() -> None:
    """lambda=0 -> EWC term is exactly zero even with anchor + fisher set."""
    model, cfg = _tiny_model(seed=3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    table = OrdinalTable(cfg.ordinal_vocab)
    anchor = snapshot_anchor(model)
    fisher = {k: torch.ones_like(v) for k, v in anchor.items()}
    samples = [_make_sample(i % 3, cfg, seed=i) for i in range(6)]
    batch = _batch_to_tensors(samples, torch.device("cpu"), table, cfg.car_scalar_dim)
    metrics = _train_step(model, opt, batch, alpha_heuristic=1.0,
                          ewc_anchor=anchor, ewc_fisher=fisher, ewc_lambda=0.0)
    assert metrics["loss_ewc"] == 0.0


def test_build_fisher_batches_routes_null_row() -> None:
    """All heuristic samples route through NULL_ROW; user samples without a
    table entry are skipped so Fisher computation never trips an unassigned
    embedding row."""
    _, cfg = _tiny_model(seed=4)
    buf = ReservoirBuffer(capacity=300)
    # 60 heuristic (use_null_car=True) samples balanced across actions.
    for i in range(60):
        buf.add(_make_sample(i % 3, cfg, use_null_car=True, seed=i))
    table = OrdinalTable(cfg.ordinal_vocab)
    batches = _build_fisher_batches_from_buffer(
        buf, table, cfg, torch.device("cpu"),
        samples_target=32, batch_size=16,
    )
    assert len(batches) > 0
    for b in batches:
        # All rows should be NULL_ROW=0
        assert torch.all(b.ord_row == OrdinalTable.NULL_ROW)
        assert b.x_seq.shape[1:] == (cfg.context, cfg.feature_dim)


def main() -> int:
    tests = [
        test_train_step_zero_ewc_when_anchor_unset,
        test_train_step_ewc_penalty_strictly_positive,
        test_train_step_ewc_lambda_zero_is_inactive,
        test_build_fisher_batches_routes_null_row,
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
