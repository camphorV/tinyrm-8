"""Phase 9 gate tests: the Level 1 width-multiplier sweep.

A full-adder cell has three hidden units at multiplier 1, which is the strict
theoretical minimum. These tests pin the parameter arithmetic and confirm the
sweep produces valid, finite metrics.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

from tiny_computer.config import BIT_WIDTH
from tiny_computer.ripple_adder import (
    ConstructedRippleCarryAdder,
    WideTrainableFullAdderCell,
    WideTrainableRippleCarryAdder,
)

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_phase1_adder_experiments.py"
)


def _load_script_module():
    """Import the Phase 1 experiment script as a module."""
    spec = importlib.util.spec_from_file_location(
        "run_phase1_adder_experiments", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Cell and adder structure
# ---------------------------------------------------------------------------


def test_multiplier_one_matches_constructed_parameter_count() -> None:
    """At multiplier 1 the wide adder has the constructed adder's parameter count."""
    constructed = ConstructedRippleCarryAdder(bit_width=BIT_WIDTH)
    wide = WideTrainableRippleCarryAdder(
        bit_width=BIT_WIDTH, hidden_multiplier=1, seed=0
    )
    constructed_count = sum(
        parameter.numel() for parameter in constructed.parameters()
    )
    wide_count = sum(parameter.numel() for parameter in wide.parameters())
    assert wide_count == constructed_count == 160


def test_parameter_counts_scale_with_multiplier() -> None:
    """Per-cell parameters follow ``18 * m + 2`` and total scales by bit width."""
    expected_per_cell = {1: 20, 2: 38, 4: 74, 8: 146}
    for multiplier, per_cell in expected_per_cell.items():
        cell = WideTrainableFullAdderCell(hidden_multiplier=multiplier, seed=0)
        assert cell.hidden_dim == 3 * multiplier
        assert sum(p.numel() for p in cell.parameters()) == per_cell
        assert per_cell == 18 * multiplier + 2

        adder = WideTrainableRippleCarryAdder(
            bit_width=BIT_WIDTH, hidden_multiplier=multiplier, seed=0
        )
        total = sum(p.numel() for p in adder.parameters())
        assert total == per_cell * BIT_WIDTH


def test_hidden_multiplier_must_be_positive() -> None:
    """A multiplier below 1 is rejected rather than silently clamped."""
    for bad in (0, -1):
        try:
            WideTrainableFullAdderCell(hidden_multiplier=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for multiplier {bad}")
        try:
            WideTrainableRippleCarryAdder(hidden_multiplier=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for multiplier {bad}")


def test_wide_adder_forward_shapes_match_trainable_adder() -> None:
    """The wide adder honours the same forward contract as the baseline."""
    generator = torch.Generator().manual_seed(5)
    a_bits = torch.randint(0, 2, (7, BIT_WIDTH), generator=generator).float()
    b_bits = torch.randint(0, 2, (7, BIT_WIDTH), generator=generator).float()
    adder = WideTrainableRippleCarryAdder(
        bit_width=BIT_WIDTH, hidden_multiplier=2, seed=1
    )
    sum_bits, carry_out = adder(a_bits, b_bits)
    assert sum_bits.shape == (7, BIT_WIDTH)
    assert carry_out.shape == (7, 1)


def test_wide_adder_is_deterministic_for_a_seed() -> None:
    """Two adders built with the same seed start from identical weights."""
    first = WideTrainableRippleCarryAdder(
        bit_width=BIT_WIDTH, hidden_multiplier=4, seed=9
    )
    second = WideTrainableRippleCarryAdder(
        bit_width=BIT_WIDTH, hidden_multiplier=4, seed=9
    )
    for left, right in zip(
        first.state_dict().values(), second.state_dict().values(), strict=True
    ):
        assert torch.equal(left, right)


# ---------------------------------------------------------------------------
# Sweep harness
# ---------------------------------------------------------------------------


def test_width_sweep_smoke_produces_valid_metrics() -> None:
    """A two-epoch sweep returns finite, well-formed metrics."""
    module = _load_script_module()
    sweep = module.evaluate_adder_width_sweep(
        multipliers=(1, 2), seeds=(0,), epochs=2
    )

    assert sweep["bit_width"] == BIT_WIDTH
    assert sweep["num_seeds"] == 1
    assert sweep["multipliers"] == [1, 2]
    results = sweep["results"]
    assert len(results) == 2

    for entry in results:
        assert entry["hidden_multiplier"] in (1, 2)
        assert entry["hidden_units_per_cell"] == 3 * entry["hidden_multiplier"]
        assert entry["total_parameters"] > 0
        for key in (
            "mean_best_exact_sum_pct",
            "max_best_exact_sum_pct",
            "mean_bit_accuracy_pct",
        ):
            value = entry[key]
            assert isinstance(value, float)
            assert value == value, f"{key} is NaN"
            assert 0.0 <= value <= 100.0
        assert len(entry["per_seed_best_exact_sum_pct"]) == 1


def test_width_sweep_is_json_serialisable() -> None:
    """The sweep payload survives a JSON round trip."""
    import json

    module = _load_script_module()
    sweep = module.evaluate_adder_width_sweep(
        multipliers=(1,), seeds=(0,), epochs=1
    )
    encoded = json.dumps(sweep)
    decoded = json.loads(encoded)
    assert decoded["results"][0]["hidden_multiplier"] == 1
    assert decoded["results"][0]["total_parameters"] == 160
