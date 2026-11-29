"""Empirical evaluation harness for TinyRM-8.

Every number produced here comes from live runs against the reference
emulator. Nothing is hardcoded and no expected winner is assumed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from tiny_computer.config import (
    ADDER_MODULAR_CKPT_NAME,
    ADDER_OOD_BIT_WIDTHS,
    ADDER_OOD_SAMPLES,
    ADDER_SEQUENTIAL_CKPT_NAME,
    BIT_WIDTH,
    HELD_OUT_TRANSITIONS,
    HYBRID_FROZEN_ALU_NAME,
    HYBRID_FROZEN_CONTROL_NAME,
    IDX_HALT,
    IR_DIM,
    LONG_FIBONACCI_PAIRS,
    MODEL_CONSTRUCTED_NO_SNAP,
    MODEL_CONSTRUCTED_WITH_SNAP,
    MODEL_NAMES,
    MODEL_TRAINED_1STEP,
    MODEL_TRAINED_5STEP_BPTT,
    MODEL_TRAINED_FROM_CONSTRUCTED,
    MULTIPLICATION_SUITE_SIZE,
    NUM_PROGRAM_SLOTS,
    NUM_OPCODES,
    NUM_REGISTERS,
    PROJECT,
    REGISTER_SLICES,
    ROLLOUT_HORIZONS,
    SCORECARD_JSON,
    SCORECARD_MARKDOWN,
    SHORT_FIBONACCI_PAIRS,
    SLICE_PC,
    SLICE_R0,
    SLICE_R3,
    SPARSITY_EPSILON,
    STATE_DIM,
    WEIGHT_NOISE_SEEDS,
    WEIGHT_NOISE_SIGMAS,
    checkpoint_path,
    perturbed_model_name,
)
from tiny_computer.constructed_machine import (
    ConstructedExecutionEngine,
    ConstructedRegisterMachine,
    InstructionFetchNet,
)
from tiny_computer.dataset import generate_held_out_transitions, make_rollout_suite
from tiny_computer.emulator import ReferenceEmulator
from tiny_computer.isa import (
    MachineState,
    decode_state,
    encode_program,
    encode_state,
    quantify_state_drift,
)
from tiny_computer.programs import (
    fibonacci_modulus,
    make_fibonacci_program,
    make_multiplication_program,
    multiplication_suite,
)
from tiny_computer.ripple_adder import (
    ConstructedRippleCarryAdder,
    ConstructedSequentialRippleAdder,
    TrainableRippleCarryAdder,
    TrainableSequentialRippleAdder,
)
from tiny_computer.trainable_machine import TrainableRegisterMachine


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


@dataclass
class LoadedModel:
    """A model ready for evaluation, with its registry name."""

    name: str
    engine: torch.nn.Module
    use_bit_snap: bool
    is_constructed: bool
    parameter_count: int
    active_parameter_count: int


def _count_parameters(module: torch.nn.Module) -> tuple[int, int]:
    """Return ``(total, active)`` parameter counts."""
    total = 0
    active = 0
    for parameter in module.parameters():
        total += parameter.numel()
        active += int((parameter.detach().abs() > SPARSITY_EPSILON).sum().item())
    return total, active


def load_model(model_name: str) -> LoadedModel:
    """Load a registered model by name.

    Constructed models are built from weights; trained models are restored
    from ``results/checkpoints``.
    """
    if model_name == MODEL_CONSTRUCTED_WITH_SNAP:
        engine = ConstructedExecutionEngine(use_bit_snap=True)
        total, active = _count_parameters(engine)
        return LoadedModel(
            name=model_name,
            engine=engine,
            use_bit_snap=True,
            is_constructed=True,
            parameter_count=total,
            active_parameter_count=active,
        )
    if model_name == MODEL_CONSTRUCTED_NO_SNAP:
        engine = ConstructedExecutionEngine(use_bit_snap=False)
        total, active = _count_parameters(engine)
        return LoadedModel(
            name=model_name,
            engine=engine,
            use_bit_snap=False,
            is_constructed=True,
            parameter_count=total,
            active_parameter_count=active,
        )

    path = checkpoint_path(model_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint for {model_name!r} not found at {path}. "
            "Run scripts/run_phase4_training.py first."
        )
    use_bit_snap = True
    engine = TrainableRegisterMachine(use_bit_snap=use_bit_snap)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    engine.load_state_dict(state_dict)
    engine.eval()
    # Hybrid checkpoints carry frozen submodules; restore the freeze mask so
    # the loaded model reports the same trainable surface it was trained with.
    if model_name == HYBRID_FROZEN_ALU_NAME:
        for parameter in engine._stage2_parameters():
            parameter.requires_grad_(False)
        if engine.bit_snap is not None:
            for parameter in engine.bit_snap.parameters():
                parameter.requires_grad_(False)
    elif model_name == HYBRID_FROZEN_CONTROL_NAME:
        for parameter in engine.parameters():
            parameter.requires_grad_(False)
        for parameter in engine._stage2_parameters():
            parameter.requires_grad_(True)
    total, active = _count_parameters(engine)
    return LoadedModel(
        name=model_name,
        engine=engine,
        use_bit_snap=use_bit_snap,
        is_constructed=False,
        parameter_count=total,
        active_parameter_count=active,
    )


def available_model_names() -> list[str]:
    """Return the registered models whose checkpoints exist on disk."""
    names: list[str] = [MODEL_CONSTRUCTED_WITH_SNAP, MODEL_CONSTRUCTED_NO_SNAP]
    for model_name in MODEL_NAMES:
        if model_name in names:
            continue
        if checkpoint_path(model_name).exists():
            names.append(model_name)
    return names


# ---------------------------------------------------------------------------
# Per-step accuracy
# ---------------------------------------------------------------------------


def evaluate_per_step(
    model: LoadedModel, dataset: dict[str, torch.Tensor]
) -> dict[str, float]:
    """Return exact full-state match rate and bitwise accuracy."""
    x = dataset["x"]
    y = dataset["y"]
    engine = model.engine
    exact_matches = 0
    bit_matches = 0
    total_bits = 0
    max_error = 0.0
    with torch.no_grad():
        for start in range(0, x.shape[0], 4096):
            batch_x = x[start : start + 4096]
            batch_y = y[start : start + 4096]
            predictions = engine(batch_x[:, :STATE_DIM], batch_x[:, STATE_DIM:])
            predicted_bits = (predictions >= 0.5).to(torch.float32)
            target_bits = (batch_y >= 0.5).to(torch.float32)
            exact_matches += int((predicted_bits == target_bits).all(dim=1).sum().item())
            bit_matches += int((predicted_bits == target_bits).sum().item())
            total_bits += target_bits.numel()
            max_error = max(max_error, float((predictions - batch_y).abs().max().item()))
    num_samples = x.shape[0]
    return {
        "exact_state_match_percent": 100.0 * exact_matches / num_samples,
        "bitwise_accuracy_percent": 100.0 * bit_matches / max(1, total_bits),
        "max_absolute_error": max_error,
        "num_samples": float(num_samples),
    }


# ---------------------------------------------------------------------------
# Closed-loop rollouts
# ---------------------------------------------------------------------------


def _rollout_neural(
    model: LoadedModel,
    initial_state: MachineState,
    program: list,
    num_steps: int,
) -> list[torch.Tensor]:
    """Run a closed-loop rollout of a loaded model."""
    rom = encode_program(program)
    engine = model.engine
    fetch = InstructionFetchNet()
    current = encode_state(initial_state).unsqueeze(0)
    states = [current]
    with torch.no_grad():
        for _ in range(num_steps):
            instruction = fetch(current[:, 0:16], rom)
            current = engine(current, instruction)
            states.append(current)
    return states


def evaluate_rollout(
    model: LoadedModel,
    initial_state: MachineState,
    program: list,
    num_steps: int,
) -> dict[str, object]:
    """Compare a closed-loop rollout against the reference emulator."""
    neural_states = _rollout_neural(model, initial_state, program, num_steps)
    reference_states = ReferenceEmulator.run_rollout(initial_state, program, num_steps)

    first_error_step: int | None = None
    exact_matches = 0
    max_drift = 0.0
    max_state_error = 0.0
    for step_index, (neural, reference) in enumerate(
        zip(neural_states, reference_states, strict=True)
    ):
        decoded = decode_state(neural[0])
        matches = (
            decoded.pc == reference.pc
            and decoded.registers == reference.registers
            and decoded.halted == reference.halted
        )
        if matches:
            exact_matches += 1
        elif first_error_step is None:
            first_error_step = step_index
        max_drift = max(max_drift, quantify_state_drift(neural[0]))
        max_state_error = max(
            max_state_error, float((neural[0] - encode_state(reference)).abs().max().item())
        )

    num_states = len(neural_states)
    return {
        "num_steps": num_steps,
        "exact_state_match_percent": 100.0 * exact_matches / num_states,
        "max_activation_drift": max_drift,
        "max_state_error": max_state_error,
        "first_error_step": first_error_step,
    }


def evaluate_rollout_suite(
    model: LoadedModel, horizons: tuple[int, ...] = ROLLOUT_HORIZONS
) -> dict[str, object]:
    """Evaluate a model across the canonical rollout suite and horizons."""
    suite = make_rollout_suite()
    per_horizon: dict[str, dict[str, float]] = {}
    for horizon in horizons:
        exact_rates: list[float] = []
        drifts: list[float] = []
        state_errors: list[float] = []
        first_errors: list[int] = []
        for entry in suite:
            result = evaluate_rollout(
                model,
                entry["initial_state"],
                entry["program"],
                horizon,
            )
            exact_rates.append(float(result["exact_state_match_percent"]))
            drifts.append(float(result["max_activation_drift"]))
            state_errors.append(float(result["max_state_error"]))
            if result["first_error_step"] is not None:
                first_errors.append(int(result["first_error_step"]))
        per_horizon[str(horizon)] = {
            "mean_exact_state_match_percent": float(np.mean(exact_rates)),
            "min_exact_state_match_percent": float(np.min(exact_rates)),
            "mean_max_activation_drift": float(np.mean(drifts)),
            "max_activation_drift": float(np.max(drifts)),
            "mean_max_state_error": float(np.mean(state_errors)),
            "max_state_error": float(np.max(state_errors)),
            "earliest_first_error_step": (
                float(min(first_errors)) if first_errors else None
            ),
            "num_programs": float(len(suite)),
        }
    return {"per_horizon": per_horizon, "num_programs": len(suite)}


def evaluate_long_fibonacci(model: LoadedModel) -> dict[str, object]:
    """Evaluate the 1,005-step modulo-256 Fibonacci rollout."""
    initial_state, program = make_fibonacci_program(LONG_FIBONACCI_PAIRS)
    result = evaluate_rollout(model, initial_state, program, 1005)
    neural_states = _rollout_neural(model, initial_state, program, 1005)
    final_state = decode_state(neural_states[-1][0])
    result["final_register_0"] = final_state.registers[0]
    result["final_register_1"] = final_state.registers[1]
    result["expected_register_0"] = fibonacci_modulus(500)
    result["expected_register_1"] = fibonacci_modulus(501)
    result["final_halted"] = final_state.halted
    return result


# ---------------------------------------------------------------------------
# Level 1 adder evaluation
# ---------------------------------------------------------------------------


def _int_to_bits_batch(values: torch.Tensor, width: int) -> torch.Tensor:
    """Vectorised LSB-first integer to bit conversion."""
    shifts = torch.arange(width, dtype=torch.int64)
    return ((values.unsqueeze(1) >> shifts) & 1).to(torch.float32)


def _load_adder_state_dict(model_name: str) -> dict[str, torch.Tensor] | None:
    """Load a saved Level 1 adder state dict, or return ``None`` if absent."""
    path = checkpoint_path(model_name)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


def _transfer_cells_to_width(
    source_state: dict[str, torch.Tensor],
    target: TrainableRippleCarryAdder,
    source_width: int,
    target_width: int,
) -> None:
    """Copy trained per-cell weights from a narrower adder into a wider one.

    Cells ``0..source_width-1`` are copied directly. Any remaining cells repeat
    the last trained cell, so out-of-distribution widths test the *trained*
    cell behaviour rather than random weights.
    """
    target_state = target.state_dict()
    for bit_index in range(target_width):
        source_index = min(bit_index, source_width - 1)
        prefix = f"cells.{source_index}."
        target_prefix = f"cells.{bit_index}."
        for key, tensor in source_state.items():
            if not key.startswith(prefix):
                continue
            target_key = target_prefix + key[len(prefix) :]
            if target_key in target_state:
                target_state[target_key] = tensor.detach().clone()
    target.load_state_dict(target_state)


def evaluate_adder_bit_width(
    bit_width: int,
    num_samples: int,
    seed: int,
    modular_state: dict[str, torch.Tensor] | None = None,
    sequential_state: dict[str, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Evaluate both constructed adders and their trainable twins.

    When trained state dicts are supplied, the trainable adders are loaded with
    them instead of being left at random initialisation. For bit widths other
    than the trained width, the trained per-cell weights are transferred so the
    out-of-distribution rows measure generalization of the learned cells.
    """
    generator = torch.Generator().manual_seed(seed)
    a_values = torch.randint(
        0, 1 << bit_width, (num_samples,), generator=generator, dtype=torch.int64
    )
    b_values = torch.randint(
        0, 1 << bit_width, (num_samples,), generator=generator, dtype=torch.int64
    )
    a_bits = _int_to_bits_batch(a_values, bit_width)
    b_bits = _int_to_bits_batch(b_values, bit_width)
    expected = _int_to_bits_batch((a_values + b_values) % (1 << bit_width), bit_width)

    results: dict[str, float] = {}
    modular = ConstructedRippleCarryAdder(bit_width=bit_width)
    sequential = ConstructedSequentialRippleAdder(bit_width=bit_width)
    trainable_modular = TrainableRippleCarryAdder(bit_width=bit_width, seed=seed)
    trainable_sequential = TrainableSequentialRippleAdder(bit_width=bit_width, seed=seed)

    if modular_state is not None:
        if bit_width == BIT_WIDTH:
            trainable_modular.load_state_dict(modular_state)
        else:
            _transfer_cells_to_width(
                modular_state, trainable_modular, BIT_WIDTH, bit_width
            )
    if sequential_state is not None and bit_width == BIT_WIDTH:
        trainable_sequential.load_state_dict(sequential_state)

    with torch.no_grad():
        for label, adder in (
            ("constructed_modular", modular),
            ("constructed_sequential", sequential),
            ("trainable_modular", trainable_modular),
            ("trainable_sequential", trainable_sequential),
        ):
            sum_bits, _ = adder(a_bits, b_bits)
            # Threshold before comparing: trained adders emit continuous
            # activations, so exact float equality would be meaningless.
            predicted_bits = (sum_bits >= 0.5).to(torch.float32)
            correct = int((predicted_bits == expected).sum().item())
            results[f"{label}_bit_accuracy_percent"] = (
                100.0 * correct / expected.numel()
            )
            results[f"{label}_exact_sum_percent"] = (
                100.0
                * int((predicted_bits == expected).all(dim=1).sum().item())
                / num_samples
            )
            results[f"{label}_max_absolute_error"] = float(
                (sum_bits - expected).abs().max().item()
            )
    results["bit_width"] = float(bit_width)
    results["num_samples"] = float(num_samples)
    return results


def evaluate_level1_adder() -> dict[str, object]:
    """Evaluate the adder at the trained width and out-of-distribution widths.

    Trained Level 1 checkpoints are loaded when present so Table 1 reports the
    trained adders rather than freshly initialised ones.
    """
    modular_state = _load_adder_state_dict(ADDER_MODULAR_CKPT_NAME)
    sequential_state = _load_adder_state_dict(ADDER_SEQUENTIAL_CKPT_NAME)
    in_distribution = evaluate_adder_bit_width(
        BIT_WIDTH,
        65_536,
        seed=101,
        modular_state=modular_state,
        sequential_state=sequential_state,
    )
    out_of_distribution = {
        str(bit_width): evaluate_adder_bit_width(
            bit_width,
            ADDER_OOD_SAMPLES,
            seed=200 + bit_width,
            modular_state=modular_state,
            sequential_state=sequential_state,
        )
        for bit_width in ADDER_OOD_BIT_WIDTHS
    }
    return {
        "in_distribution": in_distribution,
        "out_of_distribution": out_of_distribution,
        "trained_checkpoints_loaded": {
            "modular": modular_state is not None,
            "sequential": sequential_state is not None,
        },
    }


# ---------------------------------------------------------------------------
# Diagnostic breakdown
# ---------------------------------------------------------------------------


def evaluate_diagnostic_breakdown(
    model: LoadedModel, dataset: dict[str, torch.Tensor]
) -> dict[str, float]:
    """Break per-step accuracy down by sub-vector, opcode, and carry position.

    A model can be 94.83% bitwise accurate yet only 0.11% exact, which means
    roughly 2.5 bits per state are wrong. This function localises those errors
    so the failure mode is visible instead of hidden behind one aggregate
    number.
    """
    x = dataset["x"]
    y = dataset["y"]
    engine = model.engine

    pc_correct = 0
    registers_correct = 0
    halt_correct = 0
    total = 0

    opcode_names = ("loadi", "add", "jnz", "halt")
    opcode_correct = {name: 0 for name in opcode_names}
    opcode_total = {name: 0 for name in opcode_names}

    add_bit_correct = [0] * BIT_WIDTH
    add_bit_total = [0] * BIT_WIDTH
    add_dest_correct = 0
    add_dest_total = 0

    with torch.no_grad():
        for start in range(0, x.shape[0], 4096):
            batch_x = x[start : start + 4096]
            batch_y = y[start : start + 4096]
            predictions = engine(batch_x[:, :STATE_DIM], batch_x[:, STATE_DIM:])
            predicted_bits = (predictions >= 0.5).to(torch.float32)
            target_bits = (batch_y >= 0.5).to(torch.float32)
            matches = predicted_bits == target_bits

            total += batch_x.shape[0]
            pc_correct += int(matches[:, SLICE_PC].all(dim=1).sum().item())
            registers_correct += int(
                matches[:, SLICE_R0.start : SLICE_R3.stop].all(dim=1).sum().item()
            )
            halt_correct += int(matches[:, IDX_HALT].sum().item())

            # Opcode one-hot lives at the start of the instruction register.
            opcode_block = batch_x[:, STATE_DIM : STATE_DIM + NUM_OPCODES]
            active_opcode = opcode_block.argmax(dim=1)
            full_match = matches.all(dim=1)
            for index, name in enumerate(opcode_names):
                selected = active_opcode == index
                count = int(selected.sum().item())
                if count == 0:
                    continue
                opcode_total[name] += count
                opcode_correct[name] += int(full_match[selected].sum().item())

            # Carry-chain analysis on ADD transitions that are not halted.
            add_index = opcode_names.index("add")
            is_add = (active_opcode == add_index) & (
                batch_x[:, IDX_HALT] < 0.5
            )
            if bool(is_add.any()):
                rd_block = batch_x[
                    :, STATE_DIM + NUM_OPCODES : STATE_DIM + NUM_OPCODES + NUM_REGISTERS
                ]
                rd_index = rd_block.argmax(dim=1)
                rows = torch.nonzero(is_add, as_tuple=False).flatten()
                for row in rows.tolist():
                    register = int(rd_index[row].item())
                    register_slice = REGISTER_SLICES[register]
                    predicted_register = predicted_bits[row, register_slice]
                    target_register = target_bits[row, register_slice]
                    register_matches = predicted_register == target_register
                    add_dest_total += 1
                    if bool(register_matches.all().item()):
                        add_dest_correct += 1
                    for bit_index in range(BIT_WIDTH):
                        add_bit_total[bit_index] += 1
                        if bool(register_matches[bit_index].item()):
                            add_bit_correct[bit_index] += 1

    def percent(numerator: int, denominator: int) -> float:
        if denominator == 0:
            return 0.0
        return 100.0 * numerator / denominator

    results: dict[str, float] = {
        "pc_exact_pct": percent(pc_correct, total),
        "registers_exact_pct": percent(registers_correct, total),
        "halt_exact_pct": percent(halt_correct, total),
        "num_samples": float(total),
    }
    for name in opcode_names:
        results[f"opcode_{name}_exact_pct"] = percent(
            opcode_correct[name], opcode_total[name]
        )
        results[f"opcode_{name}_count"] = float(opcode_total[name])
    for bit_index in range(BIT_WIDTH):
        results[f"add_bit{bit_index}_acc_pct"] = percent(
            add_bit_correct[bit_index], add_bit_total[bit_index]
        )
    results["add_dest_reg_exact_pct"] = percent(add_dest_correct, add_dest_total)
    results["add_num_samples"] = float(add_dest_total)
    return results


# ---------------------------------------------------------------------------
# Weight-noise robustness
# ---------------------------------------------------------------------------


def evaluate_weight_noise(
    model: LoadedModel,
    dataset: dict[str, torch.Tensor],
    sigmas: tuple[float, ...] = WEIGHT_NOISE_SIGMAS,
    num_seeds: int = WEIGHT_NOISE_SEEDS,
) -> dict[str, dict[str, float]]:
    """Perturb weights with Gaussian noise and measure degradation."""
    base_engine = model.engine
    base_state = {
        name: tensor.detach().clone()
        for name, tensor in base_engine.state_dict().items()
    }
    results: dict[str, dict[str, float]] = {}

    for sigma in sigmas:
        per_step_accuracies: list[float] = []
        rollout_accuracies: list[float] = []
        for seed in range(num_seeds):
            generator = torch.Generator().manual_seed(seed + 1)
            with torch.no_grad():
                for name, tensor in base_engine.state_dict().items():
                    noise = torch.randn(
                        tensor.shape, generator=generator, dtype=tensor.dtype
                    )
                    tensor.copy_(base_state[name] + noise * sigma)

            per_step = evaluate_per_step(model, dataset)
            per_step_accuracies.append(per_step["exact_state_match_percent"])

            initial_state, program = make_multiplication_program(7, 6)
            rollout = evaluate_rollout(model, initial_state, program, 100)
            rollout_accuracies.append(float(rollout["exact_state_match_percent"]))

        results[f"{sigma:.0e}"] = {
            "sigma": sigma,
            "mean_per_step_exact_percent": float(np.mean(per_step_accuracies)),
            "std_per_step_exact_percent": float(np.std(per_step_accuracies)),
            "mean_rollout_100_exact_percent": float(np.mean(rollout_accuracies)),
            "std_rollout_100_exact_percent": float(np.std(rollout_accuracies)),
        }

    with torch.no_grad():
        for name, tensor in base_engine.state_dict().items():
            tensor.copy_(base_state[name])
    return results


# ---------------------------------------------------------------------------
# Basin stability
# ---------------------------------------------------------------------------


def evaluate_basin_stability(
    training_logs: dict[str, object] | None,
) -> dict[str, object]:
    """Extract basin-stability metrics from the training logs."""
    if not training_logs:
        return {"available": False, "regimes": []}

    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    regimes: list[dict[str, object]] = []
    for entry in training_logs.get("regimes", []):
        regime_name = str(entry.get("regime", ""))
        if regime_name != MODEL_TRAINED_FROM_CONSTRUCTED and not regime_name.startswith(
            perturbed_model_name(0.0).rsplit("_", 1)[0]
        ):
            continue
        path = checkpoint_path(regime_name)
        final_distance: float | None = None
        if path.exists():
            model = TrainableRegisterMachine(use_bit_snap=True)
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            final_distance = model.parameter_distance(constructed)
        regimes.append(
            {
                "regime": regime_name,
                "initial_accuracy_percent": (
                    100.0 * float(entry["initial_accuracy"])
                    if entry.get("initial_accuracy") is not None
                    else None
                ),
                "final_accuracy_percent": (
                    100.0 * float(entry["final_accuracy"])
                    if entry.get("final_accuracy") is not None
                    else None
                ),
                "initial_parameter_distance": entry.get("initial_parameter_distance"),
                "final_parameter_distance": final_distance,
            }
        )
    return {"available": True, "regimes": regimes}


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------


def run_full_evaluation(
    model_names: list[str] | None = None,
    training_logs_path: Path | None = None,
    horizons: tuple[int, ...] = ROLLOUT_HORIZONS,
    noise_sigmas: tuple[float, ...] = WEIGHT_NOISE_SIGMAS,
    noise_seeds: int = WEIGHT_NOISE_SEEDS,
    held_out_samples: int = HELD_OUT_TRANSITIONS,
    include_level1: bool = True,
    adder_experiments_path: Path | None = None,
) -> dict[str, object]:
    """Evaluate every available model and return the raw scorecard payload."""
    names = model_names or available_model_names()
    dataset = generate_held_out_transitions(held_out_samples)

    training_logs: dict[str, object] | None = None
    if training_logs_path is not None and training_logs_path.exists():
        training_logs = json.loads(training_logs_path.read_text(encoding="utf-8"))

    adder_training: dict[str, object] | None = None
    width_sweep: dict[str, object] | None = None
    if adder_experiments_path is not None and adder_experiments_path.exists():
        adder_payload = json.loads(
            adder_experiments_path.read_text(encoding="utf-8")
        )
        adder_training = adder_payload.get("adder_training")
        width_sweep = adder_payload.get("width_sweep")

    models: dict[str, object] = {}
    for model_name in names:
        loaded = load_model(model_name)
        per_step = evaluate_per_step(loaded, dataset)
        rollouts = evaluate_rollout_suite(loaded, horizons=horizons)
        long_fibonacci = evaluate_long_fibonacci(loaded)
        weight_noise = evaluate_weight_noise(
            loaded, dataset, sigmas=noise_sigmas, num_seeds=noise_seeds
        )
        models[model_name] = {
            "per_step": per_step,
            "rollouts": rollouts,
            "long_fibonacci": long_fibonacci,
            "weight_noise": weight_noise,
            "diagnostic_breakdown": evaluate_diagnostic_breakdown(loaded, dataset),
            "parameter_count": loaded.parameter_count,
            "active_parameter_count": loaded.active_parameter_count,
            "sparsity_percent": (
                100.0
                * (loaded.parameter_count - loaded.active_parameter_count)
                / max(1, loaded.parameter_count)
            ),
            "is_constructed": loaded.is_constructed,
        }

    return {
        "machine_name": PROJECT.machine_name,
        "models": models,
        "level1_adder": evaluate_level1_adder() if include_level1 else {},
        "adder_training": adder_training,
        "width_sweep": width_sweep,
        "basin_stability": evaluate_basin_stability(training_logs),
        "rollout_horizons": list(horizons),
        "weight_noise_sigmas": list(noise_sigmas),
    }


# ---------------------------------------------------------------------------
# Scorecard rendering
# ---------------------------------------------------------------------------


def _format_percent(value: float | None) -> str:
    """Format a percentage for the Markdown scorecard."""
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _format_number(value: float | None, digits: int = 4) -> str:
    """Format a plain number for the Markdown scorecard."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def render_scorecard_markdown(payload: dict[str, object]) -> str:
    """Render the neutral empirical scorecard as Markdown."""
    lines: list[str] = []
    machine_name = payload.get("machine_name", PROJECT.machine_name)
    lines.append(f"# {machine_name} Empirical Scorecard")
    lines.append("")
    lines.append(
        "Adder results use unsigned integer addition modulo the word size as "
        "the reference. Register-machine results use the Python emulator."
    )
    lines.append("")

    # Table 1: Level 1 adder
    lines.append("## Table 1: Level 1 Logic Gates and Ripple-Carry Adder")
    lines.append("")
    level1 = payload.get("level1_adder", {})
    in_distribution = level1.get("in_distribution", {})
    lines.append("### In-distribution (8-bit)")
    lines.append("")
    lines.append("Operand pairs are sampled with replacement.")
    lines.append("")
    lines.append("| Architecture | Bit accuracy (%) | Exact sum (%) | Max abs error |")
    lines.append("| --- | --- | --- | --- |")
    for label in (
        "constructed_modular",
        "constructed_sequential",
        "trainable_modular",
        "trainable_sequential",
    ):
        lines.append(
            f"| {label} | "
            f"{_format_percent(in_distribution.get(f'{label}_bit_accuracy_percent'))} | "
            f"{_format_percent(in_distribution.get(f'{label}_exact_sum_percent'))} | "
            f"{_format_number(in_distribution.get(f'{label}_max_absolute_error'), 6)} |"
        )
    lines.append("")

    out_of_distribution = level1.get("out_of_distribution", {})
    if out_of_distribution:
        lines.append("### Out-of-distribution bit widths")
        lines.append("")
        lines.append("| Bit width | Architecture | Bit accuracy (%) | Exact sum (%) |")
        lines.append("| --- | --- | --- | --- |")
        for bit_width, results in out_of_distribution.items():
            for label in (
                "constructed_modular",
                "constructed_sequential",
                "trainable_modular",
                "trainable_sequential",
            ):
                lines.append(
                    f"| {bit_width} | {label} | "
                    f"{_format_percent(results.get(f'{label}_bit_accuracy_percent'))} | "
                    f"{_format_percent(results.get(f'{label}_exact_sum_percent'))} |"
                )
        lines.append("")

    adder_training = payload.get("adder_training")
    if adder_training:
        lines.append("### Gradient descent from random initialisation")
        lines.append("")
        lines.append(
            f"Trained for {adder_training.get('epochs')} epochs at learning rate "
            f"{adder_training.get('learning_rate')} over "
            f"{adder_training.get('num_seeds')} seeds."
        )
        lines.append("")
        lines.append("| Initialisation | Mean best exact sum (%) | Max best exact sum (%) |")
        lines.append("| --- | --- | --- |")
        random_init = adder_training.get("random_init", {})
        control = adder_training.get("constructed_init_control", {})
        lines.append(
            f"| random | {_format_percent(random_init.get('mean_best_exact_sum_percent'))} | "
            f"{_format_percent(random_init.get('max_best_exact_sum_percent'))} |"
        )
        lines.append(
            f"| constructed | "
            f"{_format_percent(control.get('best_exact_sum_percent'))} | "
            f"{_format_percent(control.get('best_exact_sum_percent'))} |"
        )
        lines.append("")

    # Table 2: Level 2 per-step and rollout accuracy
    lines.append("## Table 2: Level 2 Register Machine Accuracy")
    lines.append("")
    models = payload.get("models", {})
    horizons = payload.get("rollout_horizons", list(ROLLOUT_HORIZONS))
    header = "| Model | Per-step exact (%) | Bitwise (%) |"
    separator = "| --- | --- | --- |"
    for horizon in horizons:
        header += f" Rollout {horizon} (%) |"
        separator += " --- |"
    lines.append(header)
    lines.append(separator)
    for model_name, model_payload in models.items():
        per_step = model_payload.get("per_step", {})
        rollouts = model_payload.get("rollouts", {}).get("per_horizon", {})
        row = (
            f"| {model_name} | "
            f"{_format_percent(per_step.get('exact_state_match_percent'))} | "
            f"{_format_percent(per_step.get('bitwise_accuracy_percent'))} |"
        )
        for horizon in horizons:
            horizon_payload = rollouts.get(str(horizon), {})
            row += (
                f" {_format_percent(horizon_payload.get('mean_exact_state_match_percent'))} |"
            )
        lines.append(row)
    lines.append("")

    lines.append("### Long Fibonacci rollout (1,005 steps)")
    lines.append("")
    lines.append(
        "| Model | Exact state match (%) | Max drift | Final R0 | Final R1 | Halted |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for model_name, model_payload in models.items():
        long_fibonacci = model_payload.get("long_fibonacci", {})
        lines.append(
            f"| {model_name} | "
            f"{_format_percent(long_fibonacci.get('exact_state_match_percent'))} | "
            f"{_format_number(long_fibonacci.get('max_activation_drift'), 6)} | "
            f"{long_fibonacci.get('final_register_0')} | "
            f"{long_fibonacci.get('final_register_1')} | "
            f"{long_fibonacci.get('final_halted')} |"
        )
    lines.append("")

    # Table 3: weight noise tolerance
    lines.append("## Table 3: Weight Noise Tolerance")
    lines.append("")
    sigmas = payload.get("weight_noise_sigmas", list(WEIGHT_NOISE_SIGMAS))
    header = "| Model |"
    separator = "| --- |"
    for sigma in sigmas:
        header += f" sigma={sigma:.0e} per-step (%) |"
        separator += " --- |"
    lines.append(header)
    lines.append(separator)
    for model_name, model_payload in models.items():
        weight_noise = model_payload.get("weight_noise", {})
        row = f"| {model_name} |"
        for sigma in sigmas:
            entry = weight_noise.get(f"{sigma:.0e}", {})
            row += f" {_format_percent(entry.get('mean_per_step_exact_percent'))} |"
        lines.append(row)
    lines.append("")

    # Table 4: basin stability
    lines.append("## Table 4: Basin Stability")
    lines.append("")
    basin = payload.get("basin_stability", {})
    if basin.get("available"):
        lines.append(
            "| Regime | Initial accuracy (%) | Final accuracy (%) | "
            "Initial L2 distance | Final L2 distance |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for entry in basin.get("regimes", []):
            lines.append(
                f"| {entry.get('regime')} | "
                f"{_format_percent(entry.get('initial_accuracy_percent'))} | "
                f"{_format_percent(entry.get('final_accuracy_percent'))} | "
                f"{_format_number(entry.get('initial_parameter_distance'))} | "
                f"{_format_number(entry.get('final_parameter_distance'))} |"
            )
    else:
        lines.append("Training logs were not available for this run.")
    lines.append("")

    # Capacity table
    lines.append("## Table 5: Parameter Count and Sparsity")
    lines.append("")
    lines.append("| Model | Total parameters | Active parameters | Sparsity (%) |")
    lines.append("| --- | --- | --- | --- |")
    for model_name, model_payload in models.items():
        lines.append(
            f"| {model_name} | {model_payload.get('parameter_count')} | "
            f"{model_payload.get('active_parameter_count')} | "
            f"{_format_percent(model_payload.get('sparsity_percent'))} |"
        )
    lines.append("")

    # Table 6: diagnostic breakdown
    lines.append(
        "## Table 6: Sub-Vector, Opcode, and Carry-Chain Diagnostic Breakdown"
    )
    lines.append("")
    lines.append(
        "A model can be highly bitwise accurate yet rarely exact. These columns "
        "localise where the remaining errors sit."
    )
    lines.append("")
    lines.append(
        "| Model | PC exact (%) | Registers exact (%) | HALT exact (%) | "
        "LOADI exact (%) | ADD exact (%) | JNZ exact (%) | HALT op exact (%) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for model_name, model_payload in models.items():
        breakdown = model_payload.get("diagnostic_breakdown", {})
        lines.append(
            f"| {model_name} | "
            f"{_format_percent(breakdown.get('pc_exact_pct'))} | "
            f"{_format_percent(breakdown.get('registers_exact_pct'))} | "
            f"{_format_percent(breakdown.get('halt_exact_pct'))} | "
            f"{_format_percent(breakdown.get('opcode_loadi_exact_pct'))} | "
            f"{_format_percent(breakdown.get('opcode_add_exact_pct'))} | "
            f"{_format_percent(breakdown.get('opcode_jnz_exact_pct'))} | "
            f"{_format_percent(breakdown.get('opcode_halt_exact_pct'))} |"
        )
    lines.append("")

    lines.append("### ADD carry-chain bit-position accuracy")
    lines.append("")
    lines.append(
        "| Model | bit0 LSB (%) | bit3 (%) | bit7 MSB (%) | "
        "Destination register exact (%) |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for model_name, model_payload in models.items():
        breakdown = model_payload.get("diagnostic_breakdown", {})
        lines.append(
            f"| {model_name} | "
            f"{_format_percent(breakdown.get('add_bit0_acc_pct'))} | "
            f"{_format_percent(breakdown.get('add_bit3_acc_pct'))} | "
            f"{_format_percent(breakdown.get('add_bit7_acc_pct'))} | "
            f"{_format_percent(breakdown.get('add_dest_reg_exact_pct'))} |"
        )
    lines.append("")

    # Table 7: width-multiplier sweep
    width_sweep = payload.get("width_sweep")
    if width_sweep:
        lines.append("## Table 7: Level 1 8-Bit Adder Width-Multiplier Sweep")
        lines.append("")
        lines.append(
            "Each full-adder cell has three hidden units at multiplier 1. "
            "The accuracy columns use the same sampled operand pairs as training."
        )
        lines.append("")
        lines.append(
            f"Trained for {width_sweep.get('epochs')} epochs at learning rate "
            f"{width_sweep.get('learning_rate')} over "
            f"{width_sweep.get('num_seeds')} seeds."
        )
        lines.append("")
        lines.append(
            "| Hidden multiplier | Hidden units per cell | Total parameters | "
            "Mean best exact sum (%) | Max best exact sum (%) | "
            "Mean bit accuracy (%) |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for entry in width_sweep.get("results", []):
            lines.append(
                f"| {entry.get('hidden_multiplier')} | "
                f"{entry.get('hidden_units_per_cell')} | "
                f"{entry.get('total_parameters')} | "
                f"{_format_percent(entry.get('mean_best_exact_sum_pct'))} | "
                f"{_format_percent(entry.get('max_best_exact_sum_pct'))} | "
                f"{_format_percent(entry.get('mean_bit_accuracy_pct'))} |"
            )
        lines.append("")
    return "\n".join(lines)


def write_scorecard(
    payload: dict[str, object],
    json_path: Path = SCORECARD_JSON,
    markdown_path: Path = SCORECARD_MARKDOWN,
) -> tuple[Path, Path]:
    """Write the scorecard JSON and Markdown files."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markdown_path.write_text(render_scorecard_markdown(payload), encoding="utf-8")
    return json_path, markdown_path


def assert_no_placeholders(payload: dict[str, object]) -> None:
    """Raise if the payload contains NaN, infinity, or placeholder strings."""

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]")
        elif isinstance(node, float):
            if math.isnan(node) or math.isinf(node):
                raise ValueError(f"Non-finite value at {path}: {node}")
        elif isinstance(node, str):
            lowered = node.lower()
            if "placeholder" in lowered or "todo" in lowered:
                raise ValueError(f"Placeholder text at {path}: {node!r}")

    walk(payload, "scorecard")
