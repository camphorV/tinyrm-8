"""Phase 1 gate: constructed logic gates and ripple-carry adders."""

from __future__ import annotations

import itertools

import pytest
import torch

from tiny_computer.config import BIT_WIDTH
from tiny_computer.logic_gates import (
    ConstructedBitSnap,
    ConstructedLogicGates,
    TrainableLogicGates,
)
from tiny_computer.ripple_adder import (
    ConstructedFullAdderCell,
    ConstructedRippleCarryAdder,
    ConstructedSequentialRippleAdder,
    TrainableRippleCarryAdder,
    TrainableSequentialRippleAdder,
)


def _all_bit_pairs() -> torch.Tensor:
    """Return all four ``(a, b)`` input pairs as a ``(4, 2)`` tensor."""
    pairs = list(itertools.product([0.0, 1.0], repeat=2))
    return torch.tensor(pairs, dtype=torch.float32)


def _int_to_bits_batch(values: torch.Tensor, width: int) -> torch.Tensor:
    """Vectorised LSB-first integer to bit conversion for a 1D tensor."""
    shifts = torch.arange(width, dtype=torch.int64)
    return ((values.unsqueeze(1) >> shifts) & 1).to(torch.float32)


def test_bit_snap_snaps_low_values_to_zero() -> None:
    """Values at or below 0.25 must snap to exactly 0.0."""
    module = ConstructedBitSnap(3)
    inputs = torch.tensor([[-0.20, 0.0, 0.24]], dtype=torch.float32)
    outputs = module(inputs)
    assert torch.allclose(outputs, torch.zeros_like(outputs), atol=1e-7)


def test_bit_snap_snaps_high_values_to_one() -> None:
    """Values at or above 0.75 must snap to exactly 1.0."""
    module = ConstructedBitSnap(3)
    inputs = torch.tensor([[0.76, 1.0, 1.20]], dtype=torch.float32)
    outputs = module(inputs)
    assert torch.allclose(outputs, torch.ones_like(outputs), atol=1e-7)


def test_bit_snap_is_identity_on_exact_bits() -> None:
    """Exact bits must pass through unchanged."""
    module = ConstructedBitSnap(4)
    inputs = torch.tensor([[0.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
    outputs = module(inputs)
    assert torch.allclose(outputs, inputs, atol=1e-7)


def test_constructed_logic_gates_match_truth_tables() -> None:
    """All four gates must be exact on every input pair."""
    module = ConstructedLogicGates()
    inputs = _all_bit_pairs()
    outputs = module(inputs)
    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(outputs, expected)


def test_constructed_logic_gates_are_frozen() -> None:
    """Constructed parameters must not require gradients by default."""
    module = ConstructedLogicGates()
    assert all(not parameter.requires_grad for parameter in module.parameters())


def test_trainable_logic_gates_have_same_shapes() -> None:
    """The trainable twin must expose identical parameter shapes."""
    constructed = ConstructedLogicGates()
    trainable = TrainableLogicGates(seed=0)
    constructed_shapes = [p.shape for p in constructed.parameters()]
    trainable_shapes = [p.shape for p in trainable.parameters()]
    assert constructed_shapes == trainable_shapes


def test_full_adder_cell_matches_all_triplets() -> None:
    """The full adder must be exact on all eight input triplets."""
    cell = ConstructedFullAdderCell()
    triplets = torch.tensor(
        list(itertools.product([0.0, 1.0], repeat=3)), dtype=torch.float32
    )
    outputs = cell(triplets)
    for row_index in range(triplets.shape[0]):
        a, b, carry_in = (int(value) for value in triplets[row_index].tolist())
        total = a + b + carry_in
        expected_sum = float(total % 2)
        expected_carry = float(total // 2)
        assert outputs[row_index, 0].item() == expected_sum
        assert outputs[row_index, 1].item() == expected_carry


@pytest.mark.parametrize("bit_width", [8])
def test_ripple_adder_is_exact_on_all_8bit_pairs(bit_width: int) -> None:
    """Both adder architectures must be exact on all 65,536 8-bit pairs."""
    values = torch.arange(1 << bit_width, dtype=torch.int64)
    a_bits = _int_to_bits_batch(values, bit_width)
    b_bits = _int_to_bits_batch(values, bit_width)

    modular = ConstructedRippleCarryAdder(bit_width=bit_width)
    sequential = ConstructedSequentialRippleAdder(bit_width=bit_width)

    for a_value in range(1 << bit_width):
        a_row = a_bits[a_value : a_value + 1].expand(1 << bit_width, -1)
        modular_sum, modular_carry = modular(a_row, b_bits)
        sequential_sum, sequential_carry = sequential(a_row, b_bits)

        expected = (a_value + values) % (1 << bit_width)
        expected_bits = _int_to_bits_batch(expected, bit_width)
        expected_carry = ((a_value + values) >> bit_width).to(torch.float32)

        assert torch.equal(modular_sum, expected_bits)
        assert torch.equal(sequential_sum, expected_bits)
        assert torch.equal(modular_carry.squeeze(1), expected_carry)
        assert torch.equal(sequential_carry.squeeze(1), expected_carry)


@pytest.mark.parametrize("bit_width", [12, 16])
def test_ripple_adder_generalises_to_other_bit_widths(bit_width: int) -> None:
    """Both adder architectures must be exact on random wider operands."""
    generator = torch.Generator().manual_seed(bit_width)
    num_samples = 2000
    a_values = torch.randint(
        0, 1 << bit_width, (num_samples,), generator=generator, dtype=torch.int64
    )
    b_values = torch.randint(
        0, 1 << bit_width, (num_samples,), generator=generator, dtype=torch.int64
    )
    a_bits = _int_to_bits_batch(a_values, bit_width)
    b_bits = _int_to_bits_batch(b_values, bit_width)

    modular = ConstructedRippleCarryAdder(bit_width=bit_width)
    sequential = ConstructedSequentialRippleAdder(bit_width=bit_width)

    expected = (a_values + b_values) % (1 << bit_width)
    expected_bits = _int_to_bits_batch(expected, bit_width)
    expected_carry = ((a_values + b_values) >> bit_width).to(torch.float32)

    modular_sum, modular_carry = modular(a_bits, b_bits)
    sequential_sum, sequential_carry = sequential(a_bits, b_bits)

    assert torch.equal(modular_sum, expected_bits)
    assert torch.equal(sequential_sum, expected_bits)
    assert torch.equal(modular_carry.squeeze(1), expected_carry)
    assert torch.equal(sequential_carry.squeeze(1), expected_carry)


def test_shared_stage_adder_is_exact() -> None:
    """Weight-tied stages must also be exact."""
    adder = ConstructedRippleCarryAdder(bit_width=BIT_WIDTH, share_stages=True)
    generator = torch.Generator().manual_seed(7)
    a_values = torch.randint(0, 256, (512,), generator=generator, dtype=torch.int64)
    b_values = torch.randint(0, 256, (512,), generator=generator, dtype=torch.int64)
    a_bits = _int_to_bits_batch(a_values, BIT_WIDTH)
    b_bits = _int_to_bits_batch(b_values, BIT_WIDTH)
    sum_bits, _ = adder(a_bits, b_bits)
    expected = _int_to_bits_batch((a_values + b_values) % 256, BIT_WIDTH)
    assert torch.equal(sum_bits, expected)


def test_trainable_adder_matches_constructed_parameter_count() -> None:
    """The trainable twin must have the same parameter count as the constructed one."""
    constructed = ConstructedRippleCarryAdder(bit_width=BIT_WIDTH)
    trainable = TrainableRippleCarryAdder(bit_width=BIT_WIDTH, seed=0)
    constructed_count = sum(p.numel() for p in constructed.parameters())
    trainable_count = sum(p.numel() for p in trainable.parameters())
    assert constructed_count == trainable_count
    assert list(constructed.state_dict().keys()) == list(trainable.state_dict().keys())


def test_trainable_sequential_adder_matches_constructed_parameter_count() -> None:
    """The flat trainable twin must match the flat constructed parameter count."""
    constructed = ConstructedSequentialRippleAdder(bit_width=BIT_WIDTH)
    trainable = TrainableSequentialRippleAdder(bit_width=BIT_WIDTH, seed=0)
    constructed_count = sum(p.numel() for p in constructed.parameters())
    trainable_count = sum(p.numel() for p in trainable.parameters())
    assert constructed_count == trainable_count
    assert list(constructed.state_dict().keys()) == list(trainable.state_dict().keys())


def test_trainable_adder_loads_constructed_weights() -> None:
    """Loading constructed weights must reproduce exact behaviour."""
    constructed = ConstructedRippleCarryAdder(bit_width=BIT_WIDTH)
    trainable = TrainableRippleCarryAdder(bit_width=BIT_WIDTH, seed=0)
    trainable.load_constructed_weights(constructed)
    generator = torch.Generator().manual_seed(11)
    a_values = torch.randint(0, 256, (256,), generator=generator, dtype=torch.int64)
    b_values = torch.randint(0, 256, (256,), generator=generator, dtype=torch.int64)
    a_bits = _int_to_bits_batch(a_values, BIT_WIDTH)
    b_bits = _int_to_bits_batch(b_values, BIT_WIDTH)
    sum_bits, _ = trainable(a_bits, b_bits)
    expected = _int_to_bits_batch((a_values + b_values) % 256, BIT_WIDTH)
    assert torch.equal(sum_bits, expected)


def test_perturbed_adder_deviates_from_constructed() -> None:
    """Perturbation must actually change the weights."""
    constructed = ConstructedRippleCarryAdder(bit_width=BIT_WIDTH)
    trainable = TrainableRippleCarryAdder(bit_width=BIT_WIDTH, seed=0)
    generator = torch.Generator().manual_seed(3)
    trainable.load_perturbed_constructed_weights(constructed, 0.05, generator)
    constructed_weights = torch.cat([p.reshape(-1) for p in constructed.parameters()])
    perturbed_weights = torch.cat([p.reshape(-1) for p in trainable.parameters()])
    assert not torch.allclose(constructed_weights, perturbed_weights)
