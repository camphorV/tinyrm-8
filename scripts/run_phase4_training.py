"""Phase 4: train all four TinyRM-8 optimization regimes.

Saves checkpoints to ``results/checkpoints`` and training curves to
``results/training_logs.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_computer.config import (  # noqa: E402
    HYBRID_FROZEN_ALU_NAME,
    HYBRID_FROZEN_CONTROL_NAME,
    MODEL_TRAINED_1STEP,
    MODEL_TRAINED_5STEP_BPTT,
    MODEL_TRAINED_FROM_CONSTRUCTED,
    PERTURBATION_SIGMAS,
    TRAINING_LOGS_JSON,
    TRAINING,
    TrainingConfig,
    checkpoint_path,
    perturbed_model_name,
)
from tiny_computer.constructed_machine import ConstructedExecutionEngine  # noqa: E402
from tiny_computer.dataset import (  # noqa: E402
    generate_single_step_dataset,
    generate_unrolled_dataset,
)
from tiny_computer.trainable_machine import TrainableRegisterMachine  # noqa: E402
from tiny_computer.trainer import (  # noqa: E402
    TrainingHistory,
    configure_cpu_threads,
    save_checkpoint,
    select_device,
    train_from_constructed,
    train_from_perturbed,
    train_hybrid_frozen_alu,
    train_hybrid_frozen_control,
    train_single_step,
    train_unrolled_bptt,
    write_training_logs,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs",
        type=int,
        default=TRAINING.epochs,
        help="Number of training epochs per regime",
    )
    parser.add_argument(
        "--single-step-samples",
        type=int,
        default=TRAINING.single_step_samples,
        help="Number of single-step training samples",
    )
    parser.add_argument(
        "--unrolled-trajectories",
        type=int,
        default=TRAINING.unrolled_trajectories,
        help="Number of unrolled training trajectories",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TRAINING.batch_size,
        help="Mini-batch size",
    )
    parser.add_argument(
        "--skip-bptt",
        action="store_true",
        help="Skip the 5-step BPTT regime",
    )
    return parser.parse_args()


def main() -> None:
    """Train every regime and persist checkpoints plus logs."""
    args = parse_args()
    configure_cpu_threads()
    device = select_device()
    print(f"Device: {device}")

    config = TrainingConfig(
        batch_size=args.batch_size,
        learning_rate=TRAINING.learning_rate,
        weight_decay=TRAINING.weight_decay,
        epochs=args.epochs,
        unroll_steps=TRAINING.unroll_steps,
        unroll_noise_std=TRAINING.unroll_noise_std,
        unroll_noise_fraction=TRAINING.unroll_noise_fraction,
        single_step_samples=args.single_step_samples,
        unrolled_trajectories=args.unrolled_trajectories,
        seed=TRAINING.seed,
        grad_clip_norm=TRAINING.grad_clip_norm,
    )

    print("Generating single-step dataset...")
    dataset = generate_single_step_dataset(
        num_samples=config.single_step_samples, seed=config.seed
    )
    validation = generate_single_step_dataset(
        num_samples=max(2_000, config.single_step_samples // 10),
        seed=config.seed + 500,
    )

    histories: list[TrainingHistory] = []
    constructed = ConstructedExecutionEngine(use_bit_snap=True)

    print("Regime 1: trained_1step")
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_random(seed=config.seed)
    history = train_single_step(
        model,
        dataset,
        validation,
        config=config,
        regime_name=MODEL_TRAINED_1STEP,
        device=device,
    )
    save_checkpoint(model, MODEL_TRAINED_1STEP)
    histories.append(history)
    print(f"  final validation exact: {history.final_accuracy:.4f}")

    if not args.skip_bptt:
        print("Generating unrolled dataset...")
        unrolled = generate_unrolled_dataset(
            num_trajectories=config.unrolled_trajectories,
            unroll_steps=config.unroll_steps,
            seed=config.seed,
        )
        unrolled_validation = generate_unrolled_dataset(
            num_trajectories=max(512, config.unrolled_trajectories // 20),
            unroll_steps=config.unroll_steps,
            seed=config.seed + 900,
        )
        unrolled_validation["x"] = validation["x"]
        unrolled_validation["y"] = validation["y"]

        print("Regime 2: trained_5step_bptt")
        model = TrainableRegisterMachine(use_bit_snap=True)
        # Warm-start from the trained single-step model so the unrolled run
        # begins from a working machine instead of random weights.
        warm_start = {
            name: tensor.detach().clone()
            for name, tensor in torch.load(
                checkpoint_path(MODEL_TRAINED_1STEP),
                map_location="cpu",
                weights_only=True,
            ).items()
        }
        history = train_unrolled_bptt(
            model,
            unrolled,
            unrolled_validation,
            config=config,
            regime_name=MODEL_TRAINED_5STEP_BPTT,
            device=device,
            warm_start_state_dict=warm_start,
        )
        save_checkpoint(model, MODEL_TRAINED_5STEP_BPTT)
        histories.append(history)
        print(f"  final validation exact: {history.final_accuracy:.4f}")

    print("Regime 3: trained_from_constructed")
    model = TrainableRegisterMachine(use_bit_snap=True)
    history = train_from_constructed(
        model,
        constructed,
        dataset,
        validation,
        config=config,
        regime_name=MODEL_TRAINED_FROM_CONSTRUCTED,
        device=device,
    )
    save_checkpoint(model, MODEL_TRAINED_FROM_CONSTRUCTED)
    histories.append(history)
    print(
        f"  initial exact: {history.initial_accuracy:.4f} "
        f"final exact: {history.final_accuracy:.4f} "
        f"L2 distance: {history.final_parameter_distance:.4f}"
    )

    for sigma in PERTURBATION_SIGMAS:
        regime_name = perturbed_model_name(sigma)
        print(f"Regime 4: {regime_name}")
        model = TrainableRegisterMachine(use_bit_snap=True)
        history = train_from_perturbed(
            model,
            constructed,
            sigma,
            dataset,
            validation,
            config=config,
            device=device,
        )
        save_checkpoint(model, regime_name)
        histories.append(history)
        print(
            f"  initial exact: {history.initial_accuracy:.4f} "
            f"final exact: {history.final_accuracy:.4f} "
            f"L2 distance: {history.final_parameter_distance:.4f}"
        )

    print(f"Hybrid: {HYBRID_FROZEN_ALU_NAME}")
    model = TrainableRegisterMachine(use_bit_snap=True)
    history = train_hybrid_frozen_alu(
        model, constructed, dataset, validation, config=config, device=device
    )
    save_checkpoint(model, HYBRID_FROZEN_ALU_NAME)
    histories.append(history)
    print(f"  final validation exact: {history.final_accuracy:.4f}")

    print(f"Hybrid: {HYBRID_FROZEN_CONTROL_NAME}")
    model = TrainableRegisterMachine(use_bit_snap=True)
    history = train_hybrid_frozen_control(
        model, constructed, dataset, validation, config=config, device=device
    )
    save_checkpoint(model, HYBRID_FROZEN_CONTROL_NAME)
    histories.append(history)
    print(f"  final validation exact: {history.final_accuracy:.4f}")

    write_training_logs(histories, TRAINING_LOGS_JSON)
    print(f"Wrote {TRAINING_LOGS_JSON}")
    print("All checkpoints saved.")


if __name__ == "__main__":
    main()
