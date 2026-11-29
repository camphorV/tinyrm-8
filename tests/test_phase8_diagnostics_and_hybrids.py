"""Phase 8 gate tests: hybrid ablations and diagnostic breakdown.

The hybrid models isolate one half of the machine at a time:

* ``hybrid_frozen_alu`` keeps the exact Stage 2 ALU and trains the control path.
* ``hybrid_frozen_control`` keeps the exact control path and trains the ALU.

The diagnostic breakdown localises per-step errors by sub-vector, opcode, and
carry-chain bit position.
"""

from __future__ import annotations

import torch

from tiny_computer.config import (
    BIT_WIDTH,
    HYBRID_FROZEN_ALU_NAME,
    HYBRID_FROZEN_CONTROL_NAME,
    MODEL_NAMES,
    TRAINED_MODEL_NAMES,
    TrainingConfig,
)
from tiny_computer.constructed_machine import ConstructedExecutionEngine
from tiny_computer.dataset import (
    generate_held_out_transitions,
    generate_single_step_dataset,
)
from tiny_computer.evaluator import (
    evaluate_diagnostic_breakdown,
    load_model,
)
from tiny_computer.trainable_machine import TrainableRegisterMachine
from tiny_computer.trainer import (
    _make_optimizer,
    train_hybrid_frozen_alu,
    train_hybrid_frozen_control,
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_hybrid_models_are_registered() -> None:
    """Both hybrid names live in the registry and the trained subset."""
    assert HYBRID_FROZEN_ALU_NAME == "hybrid_frozen_alu"
    assert HYBRID_FROZEN_CONTROL_NAME == "hybrid_frozen_control"
    assert HYBRID_FROZEN_ALU_NAME in MODEL_NAMES
    assert HYBRID_FROZEN_CONTROL_NAME in MODEL_NAMES
    assert HYBRID_FROZEN_ALU_NAME in TRAINED_MODEL_NAMES
    assert HYBRID_FROZEN_CONTROL_NAME in TRAINED_MODEL_NAMES
    assert len(MODEL_NAMES) == 10


# ---------------------------------------------------------------------------
# Freeze masks
# ---------------------------------------------------------------------------


def test_frozen_alu_freezes_stage2_and_leaves_control_trainable() -> None:
    """Stage 2 and the bit-snap are frozen; Stages 1, 3, 4 stay trainable."""
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_hybrid_frozen_alu(constructed, seed=1)

    stage2 = model._stage2_parameters()
    control = model._control_parameters()
    assert stage2, "Stage 2 must have parameters"
    assert control, "Control path must have parameters"
    assert all(not parameter.requires_grad for parameter in stage2)
    assert all(parameter.requires_grad for parameter in control)
    assert model.bit_snap is not None
    assert all(
        not parameter.requires_grad for parameter in model.bit_snap.parameters()
    )


def test_frozen_control_freezes_control_and_leaves_stage2_trainable() -> None:
    """Stages 1, 3, 4 are frozen; only Stage 2 is trainable."""
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_hybrid_frozen_control(constructed, seed=1)

    stage2 = model._stage2_parameters()
    control = model._control_parameters()
    assert all(parameter.requires_grad for parameter in stage2)
    assert all(not parameter.requires_grad for parameter in control)


def test_frozen_alu_copies_exact_stage2_weights() -> None:
    """The frozen ALU is bitwise identical to the constructed Stage 2."""
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_hybrid_frozen_alu(constructed, seed=2)

    constructed_state = constructed.state_dict()
    own_state = model.state_dict()
    frozen_keys = [
        key
        for key in own_state
        if key.startswith(("stage2_adder.", "stage2_nonzero.", "bit_snap."))
    ]
    assert frozen_keys
    for key in frozen_keys:
        assert torch.equal(constructed_state[key], own_state[key]), key


def test_frozen_control_copies_exact_control_weights() -> None:
    """The frozen control path is bitwise identical to the constructed one."""
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_hybrid_frozen_control(constructed, seed=2)

    constructed_state = constructed.state_dict()
    own_state = model.state_dict()
    control_keys = [
        key
        for key in own_state
        if not key.startswith(("stage2_adder.", "stage2_nonzero."))
    ]
    assert control_keys
    for key in control_keys:
        assert torch.equal(constructed_state[key], own_state[key]), key


def test_frozen_alu_weights_are_unchanged_after_training() -> None:
    """Two epochs of training must not move a single frozen weight."""
    config = TrainingConfig(
        epochs=2, batch_size=512, single_step_samples=1200, seed=3
    )
    dataset = generate_single_step_dataset(num_samples=1200, seed=3)
    validation = generate_single_step_dataset(num_samples=300, seed=91)
    constructed = ConstructedExecutionEngine(use_bit_snap=True)

    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_hybrid_frozen_alu(constructed, seed=3)
    before = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    train_hybrid_frozen_alu(
        model, constructed, dataset, validation, config=config
    )
    after = model.state_dict()
    frozen_keys = [
        key
        for key in after
        if key.startswith(("stage2_adder.", "stage2_nonzero.", "bit_snap."))
    ]
    changed = [key for key in frozen_keys if not torch.equal(before[key], after[key])]
    assert changed == [], f"Frozen weights moved: {changed}"


def test_frozen_control_weights_are_unchanged_after_training() -> None:
    """Training the ALU must not move the frozen control path."""
    config = TrainingConfig(
        epochs=2, batch_size=512, single_step_samples=1200, seed=4
    )
    dataset = generate_single_step_dataset(num_samples=1200, seed=4)
    validation = generate_single_step_dataset(num_samples=300, seed=92)
    constructed = ConstructedExecutionEngine(use_bit_snap=True)

    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_hybrid_frozen_control(constructed, seed=4)
    before = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    train_hybrid_frozen_control(
        model, constructed, dataset, validation, config=config
    )
    after = model.state_dict()
    control_keys = [
        key
        for key in after
        if not key.startswith(("stage2_adder.", "stage2_nonzero."))
    ]
    changed = [key for key in control_keys if not torch.equal(before[key], after[key])]
    assert changed == [], f"Frozen weights moved: {changed}"


def test_optimizer_only_receives_trainable_parameters() -> None:
    """The optimizer must never see a frozen parameter."""
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_hybrid_frozen_alu(constructed, seed=5)

    optimizer = _make_optimizer(model, TrainingConfig())
    optimized = optimizer.param_groups[0]["params"]
    assert optimized
    assert all(parameter.requires_grad for parameter in optimized)
    trainable_count = sum(
        1 for parameter in model.parameters() if parameter.requires_grad
    )
    assert len(optimized) == trainable_count


def test_optimizer_rejects_fully_frozen_model() -> None:
    """A model with nothing to train raises instead of silently doing nothing."""
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_from_constructed(constructed)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    try:
        _make_optimizer(model, TrainingConfig())
    except ValueError as error:
        assert "no trainable parameters" in str(error).lower()
    else:
        raise AssertionError("Expected ValueError for a fully frozen model")


# ---------------------------------------------------------------------------
# Diagnostic breakdown
# ---------------------------------------------------------------------------


def test_diagnostic_breakdown_is_exact_for_constructed_models() -> None:
    """Every sub-vector, opcode, and bit position is 100% for the construction."""
    dataset = generate_held_out_transitions(1500)
    for model_name in ("constructed_with_snap", "constructed_no_snap"):
        model = load_model(model_name)
        breakdown = evaluate_diagnostic_breakdown(model, dataset)
        for key in (
            "pc_exact_pct",
            "registers_exact_pct",
            "halt_exact_pct",
            "opcode_loadi_exact_pct",
            "opcode_add_exact_pct",
            "opcode_jnz_exact_pct",
            "opcode_halt_exact_pct",
            "add_bit0_acc_pct",
            "add_bit3_acc_pct",
            "add_bit7_acc_pct",
            "add_dest_reg_exact_pct",
        ):
            assert breakdown[key] == 100.0, f"{model_name}:{key}"


def test_diagnostic_breakdown_reports_every_bit_position() -> None:
    """All eight ADD bit positions are present and bounded."""
    dataset = generate_held_out_transitions(800)
    model = load_model("constructed_with_snap")
    breakdown = evaluate_diagnostic_breakdown(model, dataset)
    for bit_index in range(BIT_WIDTH):
        key = f"add_bit{bit_index}_acc_pct"
        assert key in breakdown
        assert 0.0 <= breakdown[key] <= 100.0


def test_diagnostic_breakdown_covers_all_opcodes() -> None:
    """Each opcode bucket has samples and a bounded accuracy."""
    dataset = generate_held_out_transitions(1200)
    model = load_model("constructed_with_snap")
    breakdown = evaluate_diagnostic_breakdown(model, dataset)
    for name in ("loadi", "add", "jnz", "halt"):
        assert breakdown[f"opcode_{name}_count"] > 0, name
        assert 0.0 <= breakdown[f"opcode_{name}_exact_pct"] <= 100.0
    assert breakdown["add_num_samples"] > 0
    assert breakdown["num_samples"] == 1200.0


def test_diagnostic_breakdown_detects_a_broken_model() -> None:
    """A randomly initialised model must not score 100% on the breakdown."""
    dataset = generate_held_out_transitions(600)
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    model = TrainableRegisterMachine(use_bit_snap=True)
    model.init_random(seed=17)
    model.eval()

    from tiny_computer.evaluator import LoadedModel

    loaded = LoadedModel(
        name="random_probe",
        engine=model,
        use_bit_snap=True,
        is_constructed=False,
        parameter_count=0,
        active_parameter_count=0,
    )
    breakdown = evaluate_diagnostic_breakdown(loaded, dataset)
    assert breakdown["pc_exact_pct"] < 100.0
    assert breakdown["registers_exact_pct"] < 100.0
    # The constructed reference must still be perfect on the same data.
    reference = evaluate_diagnostic_breakdown(
        load_model("constructed_with_snap"), dataset
    )
    assert reference["pc_exact_pct"] == 100.0
    assert constructed is not None
