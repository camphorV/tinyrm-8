"""Phase 0 gate: environment, dependencies, and configuration sanity."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tiny_computer import config


def test_torch_imports_and_default_dtype() -> None:
    """Torch must import and default to float32."""
    assert torch.get_default_dtype() == torch.float32


def test_numpy_imports() -> None:
    """NumPy must import and expose a modern version."""
    assert np.__version__.startswith("2.")


def test_fastapi_imports() -> None:
    """FastAPI must import cleanly."""
    import fastapi

    assert fastapi.__version__


def test_config_dimensions_are_consistent() -> None:
    """The declared dimensions must agree with the machine geometry."""
    assert config.NUM_REGISTERS == 4
    assert config.BIT_WIDTH == 8
    assert config.NUM_PROGRAM_SLOTS == 16
    assert config.NUM_OPCODES == 4
    assert config.STATE_DIM == 49
    assert config.IR_DIM == 36
    assert config.STEP_INPUT_DIM == 85


def test_config_slices_cover_state_exactly() -> None:
    """State slices must tile indices 0..48 without gaps or overlap."""
    covered: list[int] = []
    covered.extend(range(*config.SLICE_PC.indices(config.STATE_DIM)))
    for register_slice in config.REGISTER_SLICES:
        covered.extend(range(*register_slice.indices(config.STATE_DIM)))
    covered.append(config.IDX_HALT)
    assert sorted(covered) == list(range(config.STATE_DIM))


def test_config_slices_cover_instruction_exactly() -> None:
    """Instruction slices must tile indices 0..35 without gaps or overlap."""
    covered: list[int] = []
    for instruction_slice in (
        config.SLICE_OP,
        config.SLICE_IR_RD,
        config.SLICE_IR_RS,
        config.SLICE_IR_IMM,
        config.SLICE_IR_ADDR,
    ):
        covered.extend(range(*instruction_slice.indices(config.IR_DIM)))
    assert sorted(covered) == list(range(config.IR_DIM))


def test_project_naming_is_single_source() -> None:
    """Artifact paths must derive from the naming configuration."""
    assert config.SCORECARD_JSON.name == config.PROJECT.scorecard_json_name
    assert config.SCORECARD_MARKDOWN.name == config.PROJECT.scorecard_markdown_name
    assert config.CHECKPOINTS_DIR.name == config.PROJECT.checkpoints_dir_name
    assert config.RESULTS_DIR.name == config.PROJECT.results_dir_name


def test_model_registry_names_are_unique() -> None:
    """Registered model names must be unique and cover every perturbation."""
    assert len(set(config.MODEL_NAMES)) == len(config.MODEL_NAMES)
    for sigma in config.PERTURBATION_SIGMAS:
        assert config.perturbed_model_name(sigma) in config.MODEL_NAMES


@pytest.mark.parametrize("model_name", config.MODEL_NAMES)
def test_checkpoint_paths_are_inside_results(model_name: str) -> None:
    """Every checkpoint path must live under the results directory."""
    path = config.checkpoint_path(model_name)
    assert path.parent == config.CHECKPOINTS_DIR
    assert path.suffix == ".pt"
