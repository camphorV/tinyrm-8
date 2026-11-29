"""Training routines for the four TinyRM-8 optimization regimes.

Every regime uses ``torch.optim.AdamW`` with a cosine-annealed learning rate
and a combined MSE + SmoothL1 loss on the 49-dimensional state vector.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from torch import nn

from tiny_computer.config import (
    HYBRID_FROZEN_ALU_NAME,
    HYBRID_FROZEN_CONTROL_NAME,
    MODEL_TRAINED_1STEP,
    MODEL_TRAINED_5STEP_BPTT,
    MODEL_TRAINED_FROM_CONSTRUCTED,
    STATE_DIM,
    TRAINING,
    TrainingConfig,
    checkpoint_path,
    perturbed_model_name,
)
from tiny_computer.constructed_machine import (
    ConstructedExecutionEngine,
    InstructionFetchNet,
)
from tiny_computer.trainable_machine import TrainableRegisterMachine


def select_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def configure_cpu_threads() -> None:
    """Use every logical core when running on CPU."""
    import os

    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, os.cpu_count() or 1))


def state_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Combined MSE + SmoothL1 loss on the state vector."""
    mse = nn.functional.mse_loss(predictions, targets)
    smooth = nn.functional.smooth_l1_loss(predictions, targets, beta=0.1)
    return mse + smooth


@dataclass
class TrainingHistory:
    """Per-epoch metrics recorded during training."""

    regime: str
    epochs: list[dict[str, float]] = field(default_factory=list)
    initial_parameter_distance: float | None = None
    final_parameter_distance: float | None = None
    initial_accuracy: float | None = None
    final_accuracy: float | None = None
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""
        return {
            "regime": self.regime,
            "epochs": self.epochs,
            "initial_parameter_distance": self.initial_parameter_distance,
            "final_parameter_distance": self.final_parameter_distance,
            "initial_accuracy": self.initial_accuracy,
            "final_accuracy": self.final_accuracy,
            "duration_seconds": self.duration_seconds,
        }


def _exact_match_rate(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Return the fraction of rows that match exactly after thresholding."""
    predicted_bits = (predictions >= 0.5).to(torch.float32)
    target_bits = (targets >= 0.5).to(torch.float32)
    row_matches = (predicted_bits == target_bits).all(dim=1)
    return float(row_matches.to(torch.float32).mean().item())


def _bitwise_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """Return the fraction of individual bits that match after thresholding."""
    predicted_bits = (predictions >= 0.5).to(torch.float32)
    target_bits = (targets >= 0.5).to(torch.float32)
    return float((predicted_bits == target_bits).to(torch.float32).mean().item())


def _make_optimizer(
    model: nn.Module, config: TrainingConfig
) -> torch.optim.Optimizer:
    """Build the AdamW optimizer used by every regime.

    Only parameters with ``requires_grad`` are handed to the optimizer, so
    frozen submodules in the hybrid models are never updated.
    """
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("Model has no trainable parameters")
    return torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def _make_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build a cosine annealing schedule over the full training run."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps)
    )


def _evaluate_single_step(
    model: TrainableRegisterMachine,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 4096,
) -> tuple[float, float]:
    """Return ``(exact_match_rate, bitwise_accuracy)`` on a dataset."""
    model.eval()
    exact_total = 0.0
    bit_total = 0.0
    num_batches = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            batch_x = x[start : start + batch_size]
            batch_y = y[start : start + batch_size]
            predictions = model(batch_x[:, :STATE_DIM], batch_x[:, STATE_DIM:])
            exact_total += _exact_match_rate(predictions, batch_y)
            bit_total += _bitwise_accuracy(predictions, batch_y)
            num_batches += 1
    model.train()
    if num_batches == 0:
        return 0.0, 0.0
    return exact_total / num_batches, bit_total / num_batches


def _evaluate_unrolled(
    model: TrainableRegisterMachine,
    fetch: InstructionFetchNet,
    s0: torch.Tensor,
    rom: torch.Tensor,
    target_states: torch.Tensor,
    batch_size: int = 1024,
) -> float:
    """Return the exact-match rate of a 5-step unrolled rollout."""
    model.eval()
    total = 0.0
    num_batches = 0
    with torch.no_grad():
        for start in range(0, s0.shape[0], batch_size):
            batch_s0 = s0[start : start + batch_size]
            batch_rom = rom[start : start + batch_size]
            batch_targets = target_states[start : start + batch_size]
            current = batch_s0
            matches = torch.ones(current.shape[0], dtype=torch.float32)
            for step_index in range(batch_targets.shape[1]):
                instruction = fetch(current[:, 0:16], batch_rom)
                current = model(current, instruction)
                step_match = (
                    (current >= 0.5).to(torch.float32)
                    == (batch_targets[:, step_index] >= 0.5).to(torch.float32)
                ).all(dim=1)
                matches = matches * step_match.to(torch.float32)
            total += float(matches.mean().item())
            num_batches += 1
    model.train()
    if num_batches == 0:
        return 0.0
    return total / num_batches


def train_single_step(
    model: TrainableRegisterMachine,
    dataset: dict[str, torch.Tensor],
    validation: dict[str, torch.Tensor],
    config: TrainingConfig = TRAINING,
    regime_name: str = MODEL_TRAINED_1STEP,
    device: torch.device | None = None,
) -> TrainingHistory:
    """Regime 1: train on single-step ``(x_t -> s_{t+1})`` pairs."""
    device = device or select_device()
    model.to(device)
    x = dataset["x"].to(device)
    y = dataset["y"].to(device)
    validation_x = validation["x"].to(device)
    validation_y = validation["y"].to(device)

    optimizer = _make_optimizer(model, config)
    steps_per_epoch = max(1, x.shape[0] // config.batch_size)
    scheduler = _make_scheduler(optimizer, steps_per_epoch * config.epochs)
    history = TrainingHistory(regime=regime_name)
    started = time.perf_counter()

    initial_exact, _ = _evaluate_single_step(model, validation_x, validation_y)
    history.initial_accuracy = initial_exact

    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    for epoch in range(config.epochs):
        permutation = torch.randperm(x.shape[0], generator=generator)
        epoch_loss = 0.0
        num_batches = 0
        for start in range(0, x.shape[0] - config.batch_size + 1, config.batch_size):
            indices = permutation[start : start + config.batch_size]
            batch_x = x[indices]
            batch_y = y[indices]
            predictions = model(batch_x[:, :STATE_DIM], batch_x[:, STATE_DIM:])
            loss = state_loss(predictions, batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
            num_batches += 1

        exact, bitwise = _evaluate_single_step(model, validation_x, validation_y)
        history.epochs.append(
            {
                "epoch": float(epoch + 1),
                "loss": epoch_loss / max(1, num_batches),
                "validation_exact": exact,
                "validation_bitwise": bitwise,
            }
        )

    history.final_accuracy = history.epochs[-1]["validation_exact"]
    history.duration_seconds = time.perf_counter() - started
    return history


def _curriculum_unroll_steps(
    epoch: int, total_epochs: int, max_unroll_steps: int, schedule: tuple[int, ...]
) -> int:
    """Return the active unroll depth for ``epoch`` under a curriculum.

    The schedule is split evenly across the run. Values are clamped to
    ``max_unroll_steps`` so a caller that requests a shorter horizon still gets
    a valid curriculum.
    """
    stages = [min(value, max_unroll_steps) for value in schedule]
    if not stages:
        return max_unroll_steps
    stage_count = len(stages)
    stage_index = min(
        stage_count - 1, int(epoch * stage_count / max(1, total_epochs))
    )
    return max(1, stages[stage_index])


def train_unrolled_bptt(
    model: TrainableRegisterMachine,
    dataset: dict[str, torch.Tensor],
    validation: dict[str, torch.Tensor],
    config: TrainingConfig = TRAINING,
    regime_name: str = MODEL_TRAINED_5STEP_BPTT,
    device: torch.device | None = None,
    warm_start_state_dict: dict[str, torch.Tensor] | None = None,
    use_curriculum: bool = True,
) -> TrainingHistory:
    """Regime 2: train with unrolled backpropagation through time.

    Two confounders are removed relative to a naive implementation:

    * ``warm_start_state_dict`` lets the run begin from an already-trained
      single-step model instead of random weights.
    * Curriculum unrolling grows the horizon (1 -> 3 -> full) and only injects
      state noise in the final stage, so steps 2..N are not fed garbage
      intermediate states from epoch 1.
    """
    device = device or select_device()
    model.to(device)
    if warm_start_state_dict is not None:
        model.load_state_dict(warm_start_state_dict)
    fetch = InstructionFetchNet()
    s0 = dataset["s0"].to(device)
    rom = dataset["rom"].to(device)
    target_states = dataset["target_states"].to(device)
    validation_s0 = validation["s0"].to(device)
    validation_rom = validation["rom"].to(device)
    validation_targets = validation["target_states"].to(device)

    bptt_config = replace(config, learning_rate=config.bptt_learning_rate)
    optimizer = _make_optimizer(model, bptt_config)
    steps_per_epoch = max(1, s0.shape[0] // config.batch_size)
    scheduler = _make_scheduler(optimizer, steps_per_epoch * config.epochs)
    history = TrainingHistory(regime=regime_name)
    started = time.perf_counter()

    history.initial_accuracy = _evaluate_unrolled(
        model, fetch, validation_s0, validation_rom, validation_targets
    )

    generator = torch.Generator(device="cpu").manual_seed(config.seed + 1)
    noise_generator = torch.Generator(device="cpu").manual_seed(config.seed + 2)
    max_unroll_steps = target_states.shape[1]

    for epoch in range(config.epochs):
        if use_curriculum:
            unroll_steps = _curriculum_unroll_steps(
                epoch,
                config.epochs,
                max_unroll_steps,
                config.bptt_unroll_schedule,
            )
        else:
            unroll_steps = max_unroll_steps
        # Noise is only applied once the curriculum has reached full depth.
        apply_noise = unroll_steps >= max_unroll_steps

        permutation = torch.randperm(s0.shape[0], generator=generator)
        epoch_loss = 0.0
        num_batches = 0
        for start in range(0, s0.shape[0] - config.batch_size + 1, config.batch_size):
            indices = permutation[start : start + config.batch_size]
            batch_s0 = s0[indices]
            batch_rom = rom[indices]
            batch_targets = target_states[indices]

            current = batch_s0
            loss = torch.zeros((), device=device)
            for step_index in range(unroll_steps):
                if (
                    apply_noise
                    and step_index > 0
                    and config.unroll_noise_std > 0.0
                    and float(torch.rand(1, generator=noise_generator).item())
                    < config.unroll_noise_fraction
                ):
                    noise = torch.randn(
                        current.shape, generator=noise_generator
                    ).to(device)
                    current = current + noise * config.unroll_noise_std
                instruction = fetch(current[:, 0:16], batch_rom)
                current = model(current, instruction)
                loss = loss + state_loss(current, batch_targets[:, step_index])
            loss = loss / unroll_steps

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())
            num_batches += 1

        unrolled_accuracy = _evaluate_unrolled(
            model, fetch, validation_s0, validation_rom, validation_targets
        )
        single_exact, single_bitwise = _evaluate_single_step(
            model, validation["x"].to(device), validation["y"].to(device)
        )
        history.epochs.append(
            {
                "epoch": float(epoch + 1),
                "loss": epoch_loss / max(1, num_batches),
                "unroll_steps": float(unroll_steps),
                "validation_unrolled_exact": unrolled_accuracy,
                "validation_exact": single_exact,
                "validation_bitwise": single_bitwise,
            }
        )

    history.final_accuracy = history.epochs[-1]["validation_exact"]
    history.duration_seconds = time.perf_counter() - started
    return history


def train_from_constructed(
    model: TrainableRegisterMachine,
    constructed: ConstructedExecutionEngine,
    dataset: dict[str, torch.Tensor],
    validation: dict[str, torch.Tensor],
    config: TrainingConfig = TRAINING,
    regime_name: str = MODEL_TRAINED_FROM_CONSTRUCTED,
    device: torch.device | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
) -> TrainingHistory:
    """Regime 3: start at the exact constructed weights and keep training.

    The default optimizer settings come from ``TRAINING.basin_learning_rate``
    and ``TRAINING.basin_weight_decay``. AdamW's decoupled weight decay shrinks
    the exact integer hinge weights toward zero even when the loss is already
    zero, which previously produced artificial drift from 100% to 86.86%.
    """
    model.init_from_constructed(constructed)
    basin_config = replace(
        config,
        learning_rate=(
            config.basin_learning_rate if learning_rate is None else learning_rate
        ),
        weight_decay=(
            config.basin_weight_decay if weight_decay is None else weight_decay
        ),
    )
    history = train_single_step(
        model,
        dataset,
        validation,
        config=basin_config,
        regime_name=regime_name,
        device=device,
    )
    history.initial_parameter_distance = 0.0
    history.final_parameter_distance = model.parameter_distance(constructed)
    return history


def train_from_perturbed(
    model: TrainableRegisterMachine,
    constructed: ConstructedExecutionEngine,
    sigma: float,
    dataset: dict[str, torch.Tensor],
    validation: dict[str, torch.Tensor],
    config: TrainingConfig = TRAINING,
    device: torch.device | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
) -> TrainingHistory:
    """Regime 4: start near the constructed weights and measure recovery."""
    model.init_from_perturbed_constructed(constructed, sigma, seed=config.seed)
    basin_config = replace(
        config,
        learning_rate=(
            config.basin_learning_rate if learning_rate is None else learning_rate
        ),
        weight_decay=(
            config.basin_weight_decay if weight_decay is None else weight_decay
        ),
    )
    history = train_single_step(
        model,
        dataset,
        validation,
        config=basin_config,
        regime_name=perturbed_model_name(sigma),
        device=device,
    )
    history.initial_parameter_distance = sigma * (
        sum(parameter.numel() for parameter in model.parameters()) ** 0.5
    )
    history.final_parameter_distance = model.parameter_distance(constructed)
    return history


def train_hybrid_frozen_alu(
    model: TrainableRegisterMachine,
    constructed: ConstructedExecutionEngine,
    dataset: dict[str, torch.Tensor],
    validation: dict[str, torch.Tensor],
    config: TrainingConfig = TRAINING,
    device: torch.device | None = None,
    seed: int | None = None,
) -> TrainingHistory:
    """Train the control path with the exact Stage 2 ALU frozen."""
    model.init_hybrid_frozen_alu(
        constructed, seed=config.seed if seed is None else seed
    )
    return train_single_step(
        model,
        dataset,
        validation,
        config=config,
        regime_name=HYBRID_FROZEN_ALU_NAME,
        device=device,
    )


def train_hybrid_frozen_control(
    model: TrainableRegisterMachine,
    constructed: ConstructedExecutionEngine,
    dataset: dict[str, torch.Tensor],
    validation: dict[str, torch.Tensor],
    config: TrainingConfig = TRAINING,
    device: torch.device | None = None,
    seed: int | None = None,
) -> TrainingHistory:
    """Train only the Stage 2 ALU with the exact control path frozen."""
    model.init_hybrid_frozen_control(
        constructed, seed=config.seed if seed is None else seed
    )
    return train_single_step(
        model,
        dataset,
        validation,
        config=config,
        regime_name=HYBRID_FROZEN_CONTROL_NAME,
        device=device,
    )


def save_checkpoint(model: nn.Module, model_name: str) -> Path:
    """Save a model ``state_dict`` under ``results/checkpoints``."""
    path = checkpoint_path(model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_checkpoint(model: nn.Module, model_name: str) -> nn.Module:
    """Load a model ``state_dict`` from ``results/checkpoints``."""
    path = checkpoint_path(model_name)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model


def write_training_logs(histories: list[TrainingHistory], path: Path) -> None:
    """Write all training histories to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"regimes": [history.to_dict() for history in histories]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
