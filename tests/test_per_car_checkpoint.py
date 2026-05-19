"""Tests for per-car LoRA backup file persistence.

The global checkpoint is the authoritative source for LoRA weights;
the per-car files are portable backups for offline analysis per
docs/ARCHITECTURE.md §4.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch

from fh6shifter.checkpoints import (
    PerCarCheckpointPaths, load_per_car_lora, save_per_car_lora,
    save_per_car_meta,
)
from fh6shifter.lora import LoRAHead
from fh6shifter.model import ModelConfig, ShifterTransformer


def _tiny_model(seed: int = 0) -> tuple[ShifterTransformer, ModelConfig]:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        feature_dim=4, context=8, dim=16, num_layers=1, num_heads=2,
        ffn_dim=32, ordinal_vocab=8, ordinal_embed_dim=4,
        drivetrain_vocab=3, drivetrain_embed_dim=2,
        class_vocab=4, class_embed_dim=2, car_scalar_dim=3,
        lora_rank=4, lora_alpha=4.0,
    )
    return ShifterTransformer(cfg).to("cpu"), cfg


def test_paths_layout() -> None:
    """for_car creates the per-car directory and exposes the expected
    file paths."""
    with tempfile.TemporaryDirectory() as td:
        paths = PerCarCheckpointPaths.for_car(1234, base=td)
        assert paths.root == Path(td) / "per_car" / "1234"
        assert paths.head_lora == paths.root / "head_lora.pt"
        assert paths.meta == paths.root / "meta.json"
        assert paths.torque_curve == paths.root / "torque_curve.parquet"
        assert paths.root.exists()


def test_export_row_zero_at_init() -> None:
    """A freshly-initialized LoRAHead has lora_A = 0 everywhere; the
    exported row payload must reflect that so a downstream reader sees
    "no specialization"."""
    head = LoRAHead(vocab=4, in_dim=8, out_dim=3, rank=2, alpha=2.0)
    payload = head.export_row(row=2)
    assert payload["rank"] == 2
    assert payload["in_dim"] == 8
    assert payload["out_dim"] == 3
    assert torch.allclose(payload["lora_A"], torch.zeros(3 * 2))


def test_import_row_round_trips_through_disk() -> None:
    """Push a non-zero A weight on one row, save+load, confirm the
    weights survive the round trip."""
    head_src = LoRAHead(vocab=4, in_dim=8, out_dim=3, rank=2, alpha=2.0)
    with torch.no_grad():
        head_src.lora_A.weight[2] = torch.arange(0, 6, dtype=torch.float32) * 0.1
    payload = head_src.export_row(row=2)
    with tempfile.TemporaryDirectory() as td:
        save_per_car_lora(1234, payload, base=td)
        loaded = load_per_car_lora(1234, base=td)
        assert loaded is not None
        head_dst = LoRAHead(vocab=4, in_dim=8, out_dim=3, rank=2, alpha=2.0)
        head_dst.import_row(row=2, payload=loaded)
        assert torch.allclose(head_dst.lora_A.weight[2], head_src.lora_A.weight[2])
        assert torch.allclose(head_dst.lora_B.weight[2], head_src.lora_B.weight[2])
        # Other rows untouched on the destination.
        assert torch.allclose(
            head_dst.lora_A.weight[0], torch.zeros_like(head_dst.lora_A.weight[0]))


def test_load_missing_file_returns_none() -> None:
    with tempfile.TemporaryDirectory() as td:
        assert load_per_car_lora(99999, base=td) is None


def test_import_row_rejects_rank_mismatch() -> None:
    """A payload from a rank=2 model must not silently load into a
    rank=4 model -- shapes don't match and the silent path would
    corrupt the destination."""
    head_src = LoRAHead(vocab=4, in_dim=8, out_dim=3, rank=2, alpha=2.0)
    payload = head_src.export_row(row=0)
    head_dst = LoRAHead(vocab=4, in_dim=8, out_dim=3, rank=4, alpha=4.0)
    try:
        head_dst.import_row(row=0, payload=payload)
    except ValueError as e:
        assert "rank mismatch" in str(e)
        return
    raise AssertionError("expected ValueError on rank mismatch")


def test_save_per_car_meta_writes_valid_json() -> None:
    with tempfile.TemporaryDirectory() as td:
        meta = {
            "car_ordinal": 42,
            "embedding_row_id": 7,
            "peak_power_rpm_estimate": 7300.0,
            "has_lora_head": True,
            "lora_row_norm": 0.0345,
        }
        save_per_car_meta(42, meta, base=td)
        path = Path(td) / "per_car" / "42" / "meta.json"
        assert path.exists()
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded["car_ordinal"] == 42
        assert loaded["peak_power_rpm_estimate"] == 7300.0
        assert loaded["has_lora_head"] is True


def test_specialization_norm_zero_at_init() -> None:
    """The specialization signal excludes lora_B's random init -- a
    freshly-initialized row reports norm 0 because lora_A is zero."""
    head = LoRAHead(vocab=4, in_dim=8, out_dim=3, rank=2, alpha=2.0)
    assert head.specialization_norm(0) == 0.0
    assert head.specialization_norm(3) == 0.0


def test_specialization_norm_grows_with_a() -> None:
    head = LoRAHead(vocab=4, in_dim=8, out_dim=3, rank=2, alpha=2.0)
    with torch.no_grad():
        head.lora_A.weight[1] = torch.ones_like(head.lora_A.weight[1])
    assert head.specialization_norm(0) == 0.0
    assert head.specialization_norm(1) > 0.0


def main() -> int:
    tests = [
        test_paths_layout,
        test_export_row_zero_at_init,
        test_import_row_round_trips_through_disk,
        test_load_missing_file_returns_none,
        test_import_row_rejects_rank_mismatch,
        test_save_per_car_meta_writes_valid_json,
        test_specialization_norm_zero_at_init,
        test_specialization_norm_grows_with_a,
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
