"""Phase 4 gate: dataset generation and all four training regimes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tiny_computer import config
from tiny_computer.config import (
    IR_DIM,
    MODEL_TRAINED_1STEP,
    MODEL_TRAINED_5STEP_BPTT,
    MODEL_TRAINED_FROM_CONSTRUCTED,
    NUM_PROGRAM_SLOTS,
    STATE_DIM,
    STEP_INPUT_DIM,
    TRAINING,
    TrainingConfig,
    checkpoint_path,
    perturbed_model_name,
)
from tiny_computer.constructed_machine import ConstructedExecutionEngine
from tiny_computer.dataset import (
    generate_single_step_dataset,
    generate_unrolled_dataset,
    make_rollout_suite,
)
from tiny_computer.trainable_machine import TrainableRegisterMachine
from tiny_computer.trainer import (
    TrainingHistory,
    load_checkpoint,
    save_checkpoint,
    train_from_constructed,
    train_from_perturbed,
    train_single_step,
    train_unrolled_bptt,
    write_training_logs,
)

SMOKE_CONFIG = TrainingConfig(
    batch_size=64,
    learning_rate=3e-3,
    weight_decay=1e-4,
    epochs=2,
    unroll_steps=5,
    unroll_noise_std=0.02,
    unroll_noise_fraction=0.5,
    single_step_samples=500,
    unrolled_trajectories=64,
    seed=7,
    grad_clip_norm=1.0,
)


def test_single_step_dataset_shapes() -> None:
    """The single-step dataset must have the documented shapes and dtype."""
    dataset = generate_single_step_dataset(num_samples=500, seed=3)
    assert dataset["x"].shape == (500, STEP_INPUT_DIM)
    assert dataset["y"].shape == (500, STATE_DIM)
    assert dataset["x"].dtype == torch.float32
    assert dataset["y"].dtype == torch.float32


def test_single_step_dataset_is_binary() -> None:
    """Every dataset feature must be an exact bit."""
    dataset = generate_single_step_dataset(num_samples=300, seed=4)
    for key in ("x", "y"):
        values = dataset[key]
        assert torch.equal(values, (values >= 0.5).to(torch.float32))


def test_single_step_dataset_covers_all_opcodes() -> None:
    """The dataset must contain every opcode in the instruction field."""
    dataset = generate_single_step_dataset(num_samples=2000, seed=5)
    opcode_block = dataset["x"][:, STATE_DIM : STATE_DIM + 4]
    for opcode_index in range(4):
        assert float(opcode_block[:, opcode_index].sum().item()) > 0.0


def test_single_step_dataset_is_deterministic() -> None:
    """The same seed must produce identical tensors."""
    first = generate_single_step_dataset(num_samples=200, seed=11)
    second = generate_single_step_dataset(num_samples=200, seed=11)
    assert torch.equal(first["x"], second["x"])
    assert torch.equal(first["y"], second["y"])


def test_unrolled_dataset_shapes() -> None:
    """The unrolled dataset must have the documented shapes."""
    dataset = generate_unrolled_dataset(
        num_trajectories=32, unroll_steps=5, seed=6
    )
    assert dataset["s0"].shape == (32, STATE_DIM)
    assert dataset["rom"].shape == (32, NUM_PROGRAM_SLOTS, IR_DIM)
    assert dataset["target_states"].shape == (32, 5, STATE_DIM)


def test_unrolled_dataset_targets_are_reachable() -> None:
    """Target states must be the true reference trajectory."""
    from tiny_computer.emulator import ReferenceEmulator
    from tiny_computer.isa import decode_program, decode_state

    dataset = generate_unrolled_dataset(num_trajectories=8, unroll_steps=4, seed=8)
    for row_index in range(8):
        program = decode_program(dataset["rom"][row_index])
        state = decode_state(dataset["s0"][row_index])
        for step_index in range(4):
            state = ReferenceEmulator.step(state, program)
            expected = decode_state(dataset["target_states"][row_index, step_index])
            assert state.pc == expected.pc
            assert state.registers == expected.registers
            assert state.halted == expected.halted


def test_rollout_suite_contains_expected_entries() -> None:
    """The rollout suite must include multiplication, short and long Fibonacci."""
    suite = make_rollout_suite()
    names = [entry["name"] for entry in suite]
    assert "multiplication_7x6" in names
    assert "multiplication_15x17" in names
    assert "fibonacci_6_pairs" in names
    assert "fibonacci_250_pairs" in names
    long_entry = next(entry for entry in suite if entry["name"] == "fibonacci_250_pairs")
    assert long_entry["halt_step"] == 1005


def test_train_single_step_regime_runs() -> None:
    """Regime 1 must run without shape or gradient errors."""
    dataset = generate_single_step_dataset(num_samples=500, seed=21)
    validation = generate_single_step_dataset(num_samples=200, seed=22)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_random(seed=1)
    history = train_single_step(
        model,
        dataset,
        validation,
        config=SMOKE_CONFIG,
        regime_name=MODEL_TRAINED_1STEP,
        device=torch.device("cpu"),
    )
    assert isinstance(history, TrainingHistory)
    assert len(history.epochs) == 2
    assert history.epochs[-1]["loss"] == history.epochs[-1]["loss"]  # not NaN
    assert 0.0 <= history.final_accuracy <= 1.0


def test_train_unrolled_bptt_regime_runs() -> None:
    """Regime 2 must run without shape or gradient errors."""
    dataset = generate_unrolled_dataset(num_trajectories=64, unroll_steps=5, seed=31)
    validation = generate_unrolled_dataset(
        num_trajectories=32, unroll_steps=5, seed=32
    )
    validation["x"] = generate_single_step_dataset(num_samples=128, seed=33)["x"]
    validation["y"] = generate_single_step_dataset(num_samples=128, seed=33)["y"]
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_random(seed=2)
    history = train_unrolled_bptt(
        model,
        dataset,
        validation,
        config=SMOKE_CONFIG,
        regime_name=MODEL_TRAINED_5STEP_BPTT,
        device=torch.device("cpu"),
    )
    assert len(history.epochs) == 2
    assert "validation_unrolled_exact" in history.epochs[-1]


def test_train_from_constructed_regime_runs() -> None:
    """Regime 3 must start at the constructed weights and stay accurate."""
    dataset = generate_single_step_dataset(num_samples=500, seed=41)
    validation = generate_single_step_dataset(num_samples=200, seed=42)
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    history = train_from_constructed(
        model,
        constructed,
        dataset,
        validation,
        config=SMOKE_CONFIG,
        device=torch.device("cpu"),
    )
    assert history.initial_parameter_distance == 0.0
    assert history.initial_accuracy == pytest.approx(1.0)
    assert history.final_parameter_distance is not None


def test_train_from_perturbed_regime_runs() -> None:
    """Regime 4 must run for every configured sigma."""
    dataset = generate_single_step_dataset(num_samples=500, seed=51)
    validation = generate_single_step_dataset(num_samples=200, seed=52)
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    for sigma in (0.01, 0.05):
        model = TrainableRegisterMachine(use_bit_snap=True)
        history = train_from_perturbed(
            model,
            constructed,
            sigma,
            dataset,
            validation,
            config=SMOKE_CONFIG,
            device=torch.device("cpu"),
        )
        assert history.regime == perturbed_model_name(sigma)
        assert history.initial_parameter_distance is not None
        assert history.final_parameter_distance is not None


def test_checkpoint_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Saving and loading a checkpoint must preserve every parameter."""
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_random(seed=13)
    path = save_checkpoint(model, MODEL_TRAINED_1STEP)
    assert path.exists()
    assert path == checkpoint_path(MODEL_TRAINED_1STEP)
    assert path.parent == tmp_path

    restored = TrainableRegisterMachine(use_bit_snap=True)
    load_checkpoint(restored, MODEL_TRAINED_1STEP)
    for original, loaded in zip(
        model.parameters(), restored.parameters(), strict=True
    ):
        assert torch.equal(original, loaded)


def test_training_logs_are_json_serialisable(tmp_path: Path) -> None:
    """Training histories must serialise to valid JSON."""
    history = TrainingHistory(regime="smoke")
    history.epochs.append({"epoch": 1.0, "loss": 0.5})
    history.final_accuracy = 0.9
    output_path = tmp_path / "logs.json"
    write_training_logs([history], output_path)
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["regimes"][0]["regime"] == "smoke"
    assert payload["regimes"][0]["epochs"][0]["loss"] == 0.5


def test_default_training_config_matches_specification() -> None:
    """The default hyperparameters must match the specification."""
    assert TRAINING.batch_size == 1024
    assert TRAINING.unroll_steps == 5
    assert TRAINING.epochs == 20
    assert TRAINING.single_step_samples == 80_000
    assert TRAINING.unrolled_trajectories == 25_000
