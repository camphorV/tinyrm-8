"""Phase 7 gate tests: the three training and evaluation confounders.

Each test targets one confounder and asserts the fix is real rather than
cosmetic:

1. Level 1 adders are evaluated from trained checkpoints, not fresh weights.
2. Basin-stability regimes no longer drift because of weight decay.
3. BPTT warm-starts and uses a curriculum instead of cold-starting with noise.
"""

from __future__ import annotations

import torch

from tiny_computer.config import (
    ADDER_MODULAR_CKPT_NAME,
    ADDER_SEQUENTIAL_CKPT_NAME,
    BIT_WIDTH,
    TRAINING,
    TrainingConfig,
    checkpoint_path,
)
from tiny_computer.constructed_machine import ConstructedExecutionEngine
from tiny_computer.dataset import (
    generate_single_step_dataset,
    generate_unrolled_dataset,
)
from tiny_computer.evaluator import (
    _load_adder_state_dict,
    _transfer_cells_to_width,
    evaluate_adder_bit_width,
    evaluate_level1_adder,
)
from tiny_computer.ripple_adder import (
    ConstructedRippleCarryAdder,
    TrainableRippleCarryAdder,
)
from tiny_computer.trainable_machine import TrainableRegisterMachine
from tiny_computer.trainer import (
    _curriculum_unroll_steps,
    train_from_constructed,
    train_unrolled_bptt,
)


# ---------------------------------------------------------------------------
# Confounder 1: Level 1 checkpoints
# ---------------------------------------------------------------------------


def test_adder_checkpoint_names_are_configured() -> None:
    """The Level 1 checkpoint names live in config, not in the scripts."""
    assert ADDER_MODULAR_CKPT_NAME == "adder_trainable_modular"
    assert ADDER_SEQUENTIAL_CKPT_NAME == "adder_trainable_sequential"
    assert checkpoint_path(ADDER_MODULAR_CKPT_NAME).name.endswith(".pt")
    assert checkpoint_path(ADDER_SEQUENTIAL_CKPT_NAME).name.endswith(".pt")


def test_adder_checkpoint_round_trip(tmp_path, monkeypatch) -> None:
    """A saved adder state dict loads back and reproduces exact addition."""
    constructed = ConstructedRippleCarryAdder(bit_width=BIT_WIDTH)
    state = {
        name: tensor.detach().clone()
        for name, tensor in constructed.state_dict().items()
    }
    path = tmp_path / "adder.pt"
    torch.save(state, path)

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    model = TrainableRippleCarryAdder(bit_width=BIT_WIDTH, seed=0)
    model.load_state_dict(loaded)

    generator = torch.Generator().manual_seed(3)
    a_values = torch.randint(0, 256, (256,), generator=generator, dtype=torch.int64)
    b_values = torch.randint(0, 256, (256,), generator=generator, dtype=torch.int64)
    shifts = torch.arange(BIT_WIDTH, dtype=torch.int64)
    a_bits = ((a_values.unsqueeze(1) >> shifts) & 1).to(torch.float32)
    b_bits = ((b_values.unsqueeze(1) >> shifts) & 1).to(torch.float32)
    expected = (((a_values + b_values) % 256).unsqueeze(1) >> shifts) & 1

    with torch.no_grad():
        sum_bits, _ = model(a_bits, b_bits)
    predicted = (sum_bits >= 0.5).to(torch.int64)
    assert torch.equal(predicted, expected)


def test_cell_transfer_makes_wider_adder_exact() -> None:
    """Trained 8-bit cells transferred into a 16-bit adder stay exact."""
    constructed = ConstructedRippleCarryAdder(bit_width=BIT_WIDTH)
    state = {
        name: tensor.detach().clone()
        for name, tensor in constructed.state_dict().items()
    }
    wider = TrainableRippleCarryAdder(bit_width=16, seed=0)
    _transfer_cells_to_width(state, wider, BIT_WIDTH, 16)

    results = evaluate_adder_bit_width(
        16, 400, seed=11, modular_state=state
    )
    assert results["trainable_modular_exact_sum_percent"] == 100.0
    assert results["constructed_modular_exact_sum_percent"] == 100.0


def test_evaluate_level1_adder_reports_checkpoint_status() -> None:
    """The Level 1 payload states whether trained checkpoints were loaded."""
    payload = evaluate_level1_adder()
    assert "trained_checkpoints_loaded" in payload
    status = payload["trained_checkpoints_loaded"]
    assert set(status) == {"modular", "sequential"}
    assert all(isinstance(value, bool) for value in status.values())
    # Constructed adders must remain exact regardless of checkpoint presence.
    in_distribution = payload["in_distribution"]
    assert in_distribution["constructed_modular_exact_sum_percent"] == 100.0
    assert in_distribution["constructed_sequential_exact_sum_percent"] == 100.0


def test_load_adder_state_dict_returns_none_when_absent(monkeypatch) -> None:
    """A missing checkpoint yields ``None`` rather than raising."""
    monkeypatch.setattr(
        "tiny_computer.evaluator.checkpoint_path",
        lambda name: checkpoint_path("__definitely_missing__"),
    )
    assert _load_adder_state_dict(ADDER_MODULAR_CKPT_NAME) is None


# ---------------------------------------------------------------------------
# Confounder 2: basin stability must not drift
# ---------------------------------------------------------------------------


def test_basin_config_defaults_remove_weight_decay() -> None:
    """The basin defaults are a small learning rate and no weight decay."""
    assert TRAINING.basin_weight_decay == 0.0
    assert TRAINING.basin_learning_rate < TRAINING.learning_rate


def test_train_from_constructed_preserves_exact_solution() -> None:
    """Starting at the exact solution must not degrade it."""
    config = TrainingConfig(
        epochs=2, batch_size=512, single_step_samples=1500, seed=5
    )
    dataset = generate_single_step_dataset(num_samples=1500, seed=5)
    validation = generate_single_step_dataset(num_samples=400, seed=77)
    constructed = ConstructedExecutionEngine(use_bit_snap=True)

    model = TrainableRegisterMachine(use_bit_snap=True)
    history = train_from_constructed(
        model, constructed, dataset, validation, config=config
    )

    assert history.initial_accuracy == 1.0
    assert history.final_accuracy >= 0.999
    assert history.final_parameter_distance < 1e-3


def test_basin_settings_are_overridable_for_contrast() -> None:
    """Explicit arguments still win, so the old behaviour stays reproducible."""
    config = TrainingConfig(
        epochs=1, batch_size=512, single_step_samples=1200, seed=6
    )
    dataset = generate_single_step_dataset(num_samples=1200, seed=6)
    validation = generate_single_step_dataset(num_samples=300, seed=88)
    constructed = ConstructedExecutionEngine(use_bit_snap=True)

    model = TrainableRegisterMachine(use_bit_snap=True)
    history = train_from_constructed(
        model,
        constructed,
        dataset,
        validation,
        config=config,
        learning_rate=3e-3,
        weight_decay=1e-4,
    )
    # With the old settings the exact solution is measurably perturbed.
    assert history.final_parameter_distance > 1e-3


# ---------------------------------------------------------------------------
# Confounder 3: warm start and curriculum unrolling
# ---------------------------------------------------------------------------


def test_curriculum_schedule_is_monotonic_and_clamped() -> None:
    """The curriculum grows the horizon and never exceeds the dataset depth."""
    schedule = TRAINING.bptt_unroll_schedule
    depths = [
        _curriculum_unroll_steps(epoch, 20, 5, schedule) for epoch in range(20)
    ]
    assert depths[0] == 1
    assert depths[-1] == 5
    assert depths == sorted(depths)

    clamped = [
        _curriculum_unroll_steps(epoch, 20, 3, schedule) for epoch in range(20)
    ]
    assert max(clamped) == 3
    assert min(clamped) == 1


def test_bptt_accepts_warm_start_and_does_not_degrade() -> None:
    """A warm-started BPTT run keeps at least its starting accuracy."""
    config = TrainingConfig(
        epochs=2,
        batch_size=256,
        unrolled_trajectories=600,
        unroll_steps=3,
        seed=3,
    )
    dataset = generate_unrolled_dataset(
        num_trajectories=600, unroll_steps=3, seed=3
    )
    validation = generate_unrolled_dataset(
        num_trajectories=120, unroll_steps=3, seed=44
    )
    single = generate_single_step_dataset(num_samples=600, seed=3)
    single_validation = generate_single_step_dataset(num_samples=200, seed=45)
    validation["x"] = single_validation["x"]
    validation["y"] = single_validation["y"]

    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    warm = TrainableRegisterMachine(use_bit_snap=True)
    warm.init_from_constructed(constructed)
    warm_state = {
        name: tensor.detach().clone()
        for name, tensor in warm.state_dict().items()
    }

    model = TrainableRegisterMachine(use_bit_snap=True)
    history = train_unrolled_bptt(
        model,
        dataset,
        validation,
        config=config,
        warm_start_state_dict=warm_state,
    )

    # Warm-starting from the exact circuit means the run begins at 100%.
    assert history.initial_accuracy == 1.0
    assert history.final_accuracy >= 0.99
    assert "unroll_steps" in history.epochs[0]
    assert history.epochs[0]["unroll_steps"] == 1.0


def test_bptt_curriculum_can_be_disabled() -> None:
    """``use_curriculum=False`` restores the flat full-horizon schedule."""
    config = TrainingConfig(
        epochs=1,
        batch_size=256,
        unrolled_trajectories=400,
        unroll_steps=3,
        seed=4,
    )
    dataset = generate_unrolled_dataset(
        num_trajectories=400, unroll_steps=3, seed=4
    )
    validation = generate_unrolled_dataset(
        num_trajectories=80, unroll_steps=3, seed=55
    )
    single_validation = generate_single_step_dataset(num_samples=150, seed=56)
    validation["x"] = single_validation["x"]
    validation["y"] = single_validation["y"]

    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_random(seed=4)
    history = train_unrolled_bptt(
        model,
        dataset,
        validation,
        config=config,
        use_curriculum=False,
    )
    assert history.epochs[0]["unroll_steps"] == 3.0
