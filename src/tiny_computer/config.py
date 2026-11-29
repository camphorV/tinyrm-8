"""Central configuration for the TinyRM-8 project.

Every naming decision (project name, package name, model names, result file
names, API route prefixes) is derived from the single ``PROJECT`` block below.
Change a value there and it propagates everywhere in the codebase.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import environ
from pathlib import Path

# ---------------------------------------------------------------------------
# Single source of truth for naming. Change these and everything follows.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectNaming:
    """Names used across code, artifacts, and the web application."""

    machine_name: str = "TinyRM-8"
    package_name: str = "tiny_computer"
    display_title: str = "TinyRM-8 Neural Register Machine"
    results_dir_name: str = "results"
    checkpoints_dir_name: str = "checkpoints"
    scorecard_json_name: str = "scorecard.json"
    scorecard_markdown_name: str = "scorecard.md"
    training_logs_name: str = "training_logs.json"
    adder_experiments_name: str = "phase1_adder_experiments.json"
    api_prefix: str = "/api"
    app_module: str = "tiny_computer.app"
    app_object: str = "app"


PROJECT = ProjectNaming()

# ---------------------------------------------------------------------------
# Machine geometry
# ---------------------------------------------------------------------------

NUM_REGISTERS: int = 4
BIT_WIDTH: int = 8
NUM_PROGRAM_SLOTS: int = 16
NUM_OPCODES: int = 4

REGISTER_BITS: int = NUM_REGISTERS * BIT_WIDTH  # 32
STATE_DIM: int = NUM_PROGRAM_SLOTS + REGISTER_BITS + 1  # 49
IR_DIM: int = (
    NUM_OPCODES + NUM_REGISTERS + NUM_REGISTERS + BIT_WIDTH + NUM_PROGRAM_SLOTS
)  # 36
STEP_INPUT_DIM: int = STATE_DIM + IR_DIM  # 85

# ---------------------------------------------------------------------------
# State vector slices (indices 0..48)
# ---------------------------------------------------------------------------

SLICE_PC: slice = slice(0, 16)
SLICE_R0: slice = slice(16, 24)
SLICE_R1: slice = slice(24, 32)
SLICE_R2: slice = slice(32, 40)
SLICE_R3: slice = slice(40, 48)
IDX_HALT: int = 48

REGISTER_SLICES: tuple[slice, ...] = (SLICE_R0, SLICE_R1, SLICE_R2, SLICE_R3)

# ---------------------------------------------------------------------------
# Instruction register slices (indices 0..35)
# ---------------------------------------------------------------------------

SLICE_OP: slice = slice(0, 4)
SLICE_IR_RD: slice = slice(4, 8)
SLICE_IR_RS: slice = slice(8, 12)
SLICE_IR_IMM: slice = slice(12, 20)
SLICE_IR_ADDR: slice = slice(20, 36)

# Opcode one-hot positions inside SLICE_OP
OPCODE_NAMES: tuple[str, ...] = ("LOADI", "ADD", "JNZ", "HALT")
IDX_OP_LOADI: int = 0
IDX_OP_ADD: int = 1
IDX_OP_JNZ: int = 2
IDX_OP_HALT: int = 3

# ---------------------------------------------------------------------------
# Numeric conventions
# ---------------------------------------------------------------------------

DTYPE_NAME: str = "float32"
BIT_THRESHOLD: float = 0.5
EXACT_TOLERANCE: float = 1e-6
SNAP_LOW: float = 0.25
SNAP_HIGH: float = 0.75

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = (
    PROJECT_ROOT / (environ.get("TINYRM_RESULTS_DIR") or PROJECT.results_dir_name)
).resolve()
CHECKPOINTS_DIR: Path = RESULTS_DIR / PROJECT.checkpoints_dir_name
SCORECARD_JSON: Path = RESULTS_DIR / PROJECT.scorecard_json_name
SCORECARD_MARKDOWN: Path = RESULTS_DIR / PROJECT.scorecard_markdown_name
TRAINING_LOGS_JSON: Path = RESULTS_DIR / PROJECT.training_logs_name
ADDER_EXPERIMENTS_JSON: Path = RESULTS_DIR / PROJECT.adder_experiments_name

# ---------------------------------------------------------------------------
# Model registry names (single source for checkpoints, API, and scorecard)
# ---------------------------------------------------------------------------

MODEL_CONSTRUCTED_WITH_SNAP: str = "constructed_with_snap"
MODEL_CONSTRUCTED_NO_SNAP: str = "constructed_no_snap"
MODEL_TRAINED_1STEP: str = "trained_1step"
MODEL_TRAINED_5STEP_BPTT: str = "trained_5step_bptt"
MODEL_TRAINED_FROM_CONSTRUCTED: str = "trained_from_constructed"
MODEL_TRAINED_FROM_PERTURBED_PREFIX: str = "trained_from_perturbed_"

# Hybrid neuro-symbolic ablations: one half of the engine is the exact
# constructed circuit, the other half is trained from random initialisation.
HYBRID_FROZEN_ALU_NAME: str = "hybrid_frozen_alu"
HYBRID_FROZEN_CONTROL_NAME: str = "hybrid_frozen_control"

PERTURBATION_SIGMAS: tuple[float, ...] = (0.01, 0.05, 0.10)


def perturbed_model_name(sigma: float) -> str:
    """Return the registry name for a perturbed-initialization model."""
    return f"{MODEL_TRAINED_FROM_PERTURBED_PREFIX}{sigma:.2f}"


MODEL_NAMES: tuple[str, ...] = (
    MODEL_CONSTRUCTED_WITH_SNAP,
    MODEL_CONSTRUCTED_NO_SNAP,
    MODEL_TRAINED_1STEP,
    MODEL_TRAINED_5STEP_BPTT,
    MODEL_TRAINED_FROM_CONSTRUCTED,
) + tuple(perturbed_model_name(sigma) for sigma in PERTURBATION_SIGMAS) + (
    HYBRID_FROZEN_ALU_NAME,
    HYBRID_FROZEN_CONTROL_NAME,
)

TRAINED_MODEL_NAMES: tuple[str, ...] = MODEL_NAMES[2:]

# Level 1 trained adder checkpoints. These are produced by
# ``scripts/run_phase1_adder_experiments.py`` and consumed by
# ``evaluator.evaluate_level1_adder`` so Table 1 reports the trained adders
# rather than freshly initialised ones.
ADDER_MODULAR_CKPT_NAME: str = "adder_trainable_modular"
ADDER_SEQUENTIAL_CKPT_NAME: str = "adder_trainable_sequential"


def checkpoint_path(model_name: str) -> Path:
    """Return the checkpoint file path for a registered model name."""
    return CHECKPOINTS_DIR / f"{model_name}.pt"


# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters shared by every training regime."""

    batch_size: int = 1024
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 20
    unroll_steps: int = 5
    unroll_noise_std: float = 0.02
    unroll_noise_fraction: float = 0.5
    single_step_samples: int = 80_000
    unrolled_trajectories: int = 25_000
    seed: int = 42
    grad_clip_norm: float = 1.0

    # Basin-stability regimes start at (or near) the exact constructed
    # solution. AdamW's decoupled weight decay shrinks the integer hinge
    # weights toward zero even when the loss is already zero, which produced
    # artificial drift from 100% down to 86.86%. These settings remove that
    # confounder.
    basin_learning_rate: float = 1e-4
    basin_weight_decay: float = 0.0

    # Curriculum BPTT: unroll 1 step, then 3, then the full horizon, and only
    # inject state noise in the final stage. Cold-starting a 5-step unroll with
    # noise feeds garbage intermediate states into steps 2..5 from epoch 1.
    bptt_learning_rate: float = 1e-3
    bptt_unroll_schedule: tuple[int, ...] = (1, 3, 5)


TRAINING = TrainingConfig()

# ---------------------------------------------------------------------------
# Evaluation settings
# ---------------------------------------------------------------------------

ROLLOUT_HORIZONS: tuple[int, ...] = (1, 10, 50, 100, 500, 1000)
WEIGHT_NOISE_SIGMAS: tuple[float, ...] = (1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1)
WEIGHT_NOISE_SEEDS: int = 10
HELD_OUT_TRANSITIONS: int = 10_000
MULTIPLICATION_SUITE_SIZE: int = 20
SHORT_FIBONACCI_PAIRS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
LONG_FIBONACCI_PAIRS: int = 250
LONG_FIBONACCI_STEPS: int = 1005
ADDER_OOD_BIT_WIDTHS: tuple[int, ...] = (12, 16)
ADDER_OOD_SAMPLES: int = 2000
SPARSITY_EPSILON: float = 1e-5

# ---------------------------------------------------------------------------
# API settings
# ---------------------------------------------------------------------------

MAX_STEP_BATCH: int = 1000
DEFAULT_MAX_ROLLOUT_STEPS: int = 1000
