"""Phase 1 experiments: constructed vs trained logic gates and adders.

Writes raw measurements to ``results/phase1_adder_experiments.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tiny_computer.config import (  # noqa: E402
    ADDER_EXPERIMENTS_JSON,
    ADDER_MODULAR_CKPT_NAME,
    ADDER_OOD_BIT_WIDTHS,
    ADDER_OOD_SAMPLES,
    ADDER_SEQUENTIAL_CKPT_NAME,
    BIT_WIDTH,
    checkpoint_path,
)
from tiny_computer.evaluator import evaluate_adder_bit_width  # noqa: E402
from tiny_computer.logic_gates import (  # noqa: E402
    ConstructedLogicGates,
    TrainableLogicGates,
)
from tiny_computer.ripple_adder import (  # noqa: E402
    ConstructedRippleCarryAdder,
    ConstructedSequentialRippleAdder,
    TrainableRippleCarryAdder,
    TrainableSequentialRippleAdder,
    WideTrainableRippleCarryAdder,
)


def evaluate_logic_gates() -> dict[str, object]:
    """Compare constructed and randomly initialised logic gates."""
    inputs = torch.tensor(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=torch.float32
    )
    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    results: dict[str, object] = {}
    with torch.no_grad():
        constructed = ConstructedLogicGates()
        constructed_output = constructed(inputs)
        results["constructed"] = {
            "exact_match_percent": 100.0
            * int((constructed_output == expected).sum().item())
            / expected.numel(),
            "max_absolute_error": float(
                (constructed_output - expected).abs().max().item()
            ),
        }
        for seed in (0, 1, 2):
            trainable = TrainableLogicGates(seed=seed)
            trainable_output = trainable(inputs)
            results[f"trainable_seed_{seed}"] = {
                "exact_match_percent": 100.0
                * int((trainable_output == expected).sum().item())
                / expected.numel(),
                "max_absolute_error": float(
                    (trainable_output - expected).abs().max().item()
                ),
            }
    return results


def _adder_batch(
    bit_width: int, num_samples: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(a_bits, b_bits, expected_sum_bits)`` for a bit width."""
    generator = torch.Generator().manual_seed(seed)
    a_values = torch.randint(
        0, 1 << bit_width, (num_samples,), generator=generator, dtype=torch.int64
    )
    b_values = torch.randint(
        0, 1 << bit_width, (num_samples,), generator=generator, dtype=torch.int64
    )
    shifts = torch.arange(bit_width, dtype=torch.int64)
    a_bits = ((a_values.unsqueeze(1) >> shifts) & 1).to(torch.float32)
    b_bits = ((b_values.unsqueeze(1) >> shifts) & 1).to(torch.float32)
    expected = (((a_values + b_values) % (1 << bit_width)).unsqueeze(1) >> shifts) & 1
    return a_bits, b_bits, expected.to(torch.float32)


def _train_adder(
    model: TrainableRippleCarryAdder,
    a_bits: torch.Tensor,
    b_bits: torch.Tensor,
    expected: torch.Tensor,
    epochs: int,
    learning_rate: float,
) -> tuple[float, float, list[dict[str, float]], dict[str, torch.Tensor]]:
    """Train an adder and return ``(final_loss, best_exact, curve, best_state)``.

    The best state dict is captured at the epoch with the highest exact-sum
    accuracy so the caller can persist the strongest model rather than the last
    one.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # The adder emits post-ReLU activations in [0, inf), so a regression loss on
    # the bit values is the correct objective here.
    loss_function = torch.nn.MSELoss()
    curve: list[dict[str, float]] = []
    best_exact = 0.0
    final_loss = float("nan")
    best_state: dict[str, torch.Tensor] = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }

    for epoch in range(epochs):
        sum_bits, _ = model(a_bits, b_bits)
        loss = loss_function(sum_bits, expected)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())
        if epoch % 50 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                exact = float(
                    ((sum_bits >= 0.5).to(torch.float32) == expected)
                    .all(dim=1)
                    .to(torch.float32)
                    .mean()
                    .item()
                )
            if exact >= best_exact:
                best_exact = exact
                best_state = {
                    name: tensor.detach().clone()
                    for name, tensor in model.state_dict().items()
                }
            curve.append(
                {
                    "epoch": float(epoch + 1),
                    "loss": final_loss,
                    "exact_sum_percent": 100.0 * exact,
                }
            )
    return final_loss, 100.0 * best_exact, curve, best_state


def evaluate_adder_training(
    bit_width: int,
    epochs: int = 1500,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    learning_rate: float = 5e-3,
    save_checkpoints: bool = True,
) -> dict[str, object]:
    """Train randomly initialised adders from several seeds.

    Reports the full distribution rather than a single lucky or unlucky run,
    and includes a constructed-initialisation control that should stay exact.

    When ``save_checkpoints`` is set, the best modular and sequential state
    dicts found across the seeds are written to ``results/checkpoints`` so the
    evaluator can report trained adders instead of freshly initialised ones.
    """
    a_bits, b_bits, expected = _adder_batch(bit_width, 4096, seed=bit_width)

    random_runs: list[dict[str, object]] = []
    best_modular_exact = -1.0
    best_modular_state: dict[str, torch.Tensor] | None = None
    for seed in seeds:
        model = TrainableRippleCarryAdder(bit_width=bit_width, seed=seed)
        final_loss, best_exact, curve, best_state = _train_adder(
            model, a_bits, b_bits, expected, epochs, learning_rate
        )
        if best_exact > best_modular_exact:
            best_modular_exact = best_exact
            best_modular_state = best_state
        random_runs.append(
            {
                "seed": seed,
                "final_loss": final_loss,
                "best_exact_sum_percent": best_exact,
                "curve": curve,
            }
        )

    # The sequential architecture is trained once per seed as well so the
    # checkpoint reflects a genuinely trained model.
    best_sequential_exact = -1.0
    best_sequential_state: dict[str, torch.Tensor] | None = None
    sequential_runs: list[dict[str, object]] = []
    for seed in seeds:
        sequential = TrainableSequentialRippleAdder(bit_width=bit_width, seed=seed)
        seq_loss, seq_exact, seq_curve, seq_state = _train_adder(
            sequential, a_bits, b_bits, expected, epochs, learning_rate
        )
        if seq_exact > best_sequential_exact:
            best_sequential_exact = seq_exact
            best_sequential_state = seq_state
        sequential_runs.append(
            {
                "seed": seed,
                "final_loss": seq_loss,
                "best_exact_sum_percent": seq_exact,
                "curve": seq_curve,
            }
        )

    constructed = ConstructedRippleCarryAdder(bit_width=bit_width)
    control = TrainableRippleCarryAdder(bit_width=bit_width, seed=0)
    control.load_constructed_weights(constructed)
    control_loss, control_exact, control_curve, _ = _train_adder(
        control, a_bits, b_bits, expected, epochs, learning_rate
    )

    saved_paths: dict[str, str] = {}
    if save_checkpoints:
        if best_modular_state is not None:
            modular_path = checkpoint_path(ADDER_MODULAR_CKPT_NAME)
            modular_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_modular_state, modular_path)
            saved_paths["modular"] = modular_path.relative_to(
                ADDER_EXPERIMENTS_JSON.parent
            ).as_posix()
        if best_sequential_state is not None:
            sequential_path = checkpoint_path(ADDER_SEQUENTIAL_CKPT_NAME)
            sequential_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_sequential_state, sequential_path)
            saved_paths["sequential"] = sequential_path.relative_to(
                ADDER_EXPERIMENTS_JSON.parent
            ).as_posix()

    best_values = [float(run["best_exact_sum_percent"]) for run in random_runs]
    sequential_values = [
        float(run["best_exact_sum_percent"]) for run in sequential_runs
    ]
    return {
        "bit_width": bit_width,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "num_seeds": len(seeds),
        "random_init": {
            "mean_best_exact_sum_percent": sum(best_values) / len(best_values),
            "max_best_exact_sum_percent": max(best_values),
            "min_best_exact_sum_percent": min(best_values),
            "runs": random_runs,
        },
        "random_init_sequential": {
            "mean_best_exact_sum_percent": sum(sequential_values)
            / len(sequential_values),
            "max_best_exact_sum_percent": max(sequential_values),
            "min_best_exact_sum_percent": min(sequential_values),
            "runs": sequential_runs,
        },
        "constructed_init_control": {
            "final_loss": control_loss,
            "best_exact_sum_percent": control_exact,
            "curve": control_curve,
        },
        "saved_checkpoints": saved_paths,
    }


def evaluate_adder_width_sweep(
    multipliers: tuple[int, ...] = (1, 2, 4, 8),
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 1500,
    learning_rate: float = 5e-3,
    bit_width: int = BIT_WIDTH,
) -> dict[str, object]:
    """Measure training-pair accuracy as the full-adder cell width increases."""
    a_bits, b_bits, expected = _adder_batch(bit_width, 4096, seed=bit_width)
    results: list[dict[str, object]] = []

    for multiplier in multipliers:
        exact_values: list[float] = []
        bit_values: list[float] = []
        parameter_count = 0
        hidden_units = 0
        for seed in seeds:
            model = WideTrainableRippleCarryAdder(
                bit_width=bit_width, hidden_multiplier=multiplier, seed=seed
            )
            parameter_count = sum(
                parameter.numel() for parameter in model.parameters()
            )
            hidden_units = model.hidden_dim
            _, best_exact, _, _ = _train_adder(
                model, a_bits, b_bits, expected, epochs, learning_rate
            )
            with torch.no_grad():
                sum_bits, _ = model(a_bits, b_bits)
            predicted = (sum_bits >= 0.5).to(torch.float32)
            bit_accuracy = (
                100.0
                * int((predicted == expected).sum().item())
                / expected.numel()
            )
            exact_values.append(best_exact)
            bit_values.append(bit_accuracy)

        results.append(
            {
                "hidden_multiplier": multiplier,
                "hidden_units_per_cell": hidden_units,
                "total_parameters": parameter_count,
                "mean_best_exact_sum_pct": sum(exact_values) / len(exact_values),
                "max_best_exact_sum_pct": max(exact_values),
                "mean_bit_accuracy_pct": sum(bit_values) / len(bit_values),
                "per_seed_best_exact_sum_pct": exact_values,
            }
        )

    return {
        "bit_width": bit_width,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "num_seeds": len(seeds),
        "multipliers": list(multipliers),
        "results": results,
    }


def main() -> None:
    """Run the Phase 1 experiment suite and write the JSON report."""
    payload: dict[str, object] = {
        "logic_gates": evaluate_logic_gates(),
        "adders": {
            "in_distribution": evaluate_adder_bit_width(
                BIT_WIDTH, 65_536, seed=101
            ),
            "out_of_distribution": {
                str(bit_width): evaluate_adder_bit_width(
                    bit_width, ADDER_OOD_SAMPLES, seed=200 + bit_width
                )
                for bit_width in ADDER_OOD_BIT_WIDTHS
            },
        },
        "adder_training": evaluate_adder_training(BIT_WIDTH),
        "width_sweep": evaluate_adder_width_sweep(),
        "constructed_parameter_counts": {
            "modular": sum(
                parameter.numel()
                for parameter in ConstructedRippleCarryAdder(
                    bit_width=BIT_WIDTH
                ).parameters()
            ),
            "sequential": sum(
                parameter.numel()
                for parameter in ConstructedSequentialRippleAdder(
                    bit_width=BIT_WIDTH
                ).parameters()
            ),
            "trainable_modular": sum(
                parameter.numel()
                for parameter in TrainableRippleCarryAdder(
                    bit_width=BIT_WIDTH
                ).parameters()
            ),
            "trainable_sequential": sum(
                parameter.numel()
                for parameter in TrainableSequentialRippleAdder(
                    bit_width=BIT_WIDTH
                ).parameters()
            ),
        },
    }

    ADDER_EXPERIMENTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    ADDER_EXPERIMENTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {ADDER_EXPERIMENTS_JSON}")
    print(
        "Constructed 8-bit exact sum: "
        f"{payload['adders']['in_distribution']['constructed_modular_exact_sum_percent']:.2f}%"
    )
    training = payload["adder_training"]
    print(
        "Trained 8-bit exact sum (mean over "
        f"{training['num_seeds']} seeds): "
        f"{training['random_init']['mean_best_exact_sum_percent']:.2f}% "
        f"(max {training['random_init']['max_best_exact_sum_percent']:.2f}%)"
    )
    print(
        "Constructed-init control exact sum: "
        f"{training['constructed_init_control']['best_exact_sum_percent']:.2f}%"
    )
    sweep = payload["width_sweep"]
    print("Width-multiplier sweep (8-bit exact sum, mean over seeds):")
    for entry in sweep["results"]:
        print(
            f"  m={entry['hidden_multiplier']} "
            f"({entry['hidden_units_per_cell']} hidden units, "
            f"{entry['total_parameters']} params): "
            f"{entry['mean_best_exact_sum_pct']:.2f}% "
            f"(max {entry['max_best_exact_sum_pct']:.2f}%)"
        )


if __name__ == "__main__":
    main()
