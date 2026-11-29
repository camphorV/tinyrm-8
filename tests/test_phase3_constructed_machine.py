"""Phase 3 gate: the hand-constructed register machine must be bit-exact."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tiny_computer.config import (
    BIT_WIDTH,
    IDX_HALT,
    NUM_PROGRAM_SLOTS,
    NUM_REGISTERS,
    SLICE_PC,
    STATE_DIM,
    STEP_INPUT_DIM,
)
from tiny_computer.constructed_machine import (
    ConstructedExecutionEngine,
    ConstructedRegisterMachine,
    InstructionFetchNet,
)
from tiny_computer.emulator import ReferenceEmulator
from tiny_computer.isa import (
    Instruction,
    MachineState,
    decode_state,
    encode_instruction,
    encode_program,
    encode_state,
    quantify_state_drift,
)
from tiny_computer.programs import (
    generate_random_program_and_state,
    make_fibonacci_program,
    make_multiplication_program,
)
from tiny_computer.trainable_machine import TrainableRegisterMachine


def _transition_batch(
    rng: np.random.Generator, num_samples: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(x, y)`` single-step transition tensors from the reference emulator."""
    inputs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    for _ in range(num_samples):
        initial_state, program = generate_random_program_and_state(rng)
        next_state = ReferenceEmulator.step(initial_state, program)
        instruction = program[initial_state.pc]
        inputs.append(
            torch.cat([encode_state(initial_state), encode_instruction(instruction)])
        )
        targets.append(encode_state(next_state))
    return torch.stack(inputs), torch.stack(targets), torch.zeros(num_samples)


def test_instruction_fetch_net_selects_the_right_line() -> None:
    """The 16-way MUX must return the ROM line selected by the one-hot PC."""
    fetch = InstructionFetchNet()
    _, program = make_multiplication_program(7, 6)
    rom = encode_program(program)
    for slot_index in range(NUM_PROGRAM_SLOTS):
        pc = torch.zeros(1, NUM_PROGRAM_SLOTS, dtype=torch.float32)
        pc[0, slot_index] = 1.0
        fetched = fetch(pc, rom)
        assert torch.equal(fetched[0], rom[slot_index])


def test_instruction_fetch_net_broadcasts_rom() -> None:
    """A 2D ROM must broadcast across a batch of program counters."""
    fetch = InstructionFetchNet()
    _, program = make_multiplication_program(3, 4)
    rom = encode_program(program)
    pc = torch.zeros(5, NUM_PROGRAM_SLOTS, dtype=torch.float32)
    pc[:, 2] = 1.0
    fetched = fetch(pc, rom)
    assert fetched.shape == (5, 36)
    for row_index in range(5):
        assert torch.equal(fetched[row_index], rom[2])


def test_constructed_and_trainable_have_identical_parameters() -> None:
    """Both engines must expose the same keys, shapes, and parameter count."""
    constructed = ConstructedExecutionEngine(use_bit_snap=True)
    trainable = TrainableRegisterMachine(use_bit_snap=True)
    constructed_state = constructed.state_dict()
    trainable_state = trainable.state_dict()
    assert list(constructed_state.keys()) == list(trainable_state.keys())
    for key in constructed_state:
        assert constructed_state[key].shape == trainable_state[key].shape
    constructed_count = sum(p.numel() for p in constructed.parameters())
    trainable_count = sum(p.numel() for p in trainable.parameters())
    assert constructed_count == trainable_count


def test_constructed_and_trainable_match_without_bit_snap() -> None:
    """The no-snap variants must also be structurally identical."""
    constructed = ConstructedExecutionEngine(use_bit_snap=False)
    trainable = TrainableRegisterMachine(use_bit_snap=False)
    assert list(constructed.state_dict().keys()) == list(trainable.state_dict().keys())
    assert sum(p.numel() for p in constructed.parameters()) == sum(
        p.numel() for p in trainable.parameters()
    )


def test_constructed_engine_is_frozen() -> None:
    """Constructed parameters must not require gradients."""
    engine = ConstructedExecutionEngine()
    assert all(not parameter.requires_grad for parameter in engine.parameters())


def test_constructed_engine_matches_emulator_on_random_transitions() -> None:
    """10,000 random transitions must match the reference emulator exactly."""
    rng = np.random.default_rng(2024)
    inputs, targets, _ = _transition_batch(rng, 10_000)
    assert inputs.shape == (10_000, STEP_INPUT_DIM)
    assert targets.shape == (10_000, STATE_DIM)

    engine = ConstructedExecutionEngine(use_bit_snap=True)
    with torch.no_grad():
        predictions = engine(inputs[:, :STATE_DIM], inputs[:, STATE_DIM:])

    max_error = float((predictions - targets).abs().max().item())
    assert max_error < 1e-6, f"max error {max_error}"
    assert torch.equal(predictions, targets)


def test_constructed_engine_matches_emulator_without_bit_snap() -> None:
    """The no-snap engine must also be exact on binary inputs."""
    rng = np.random.default_rng(555)
    inputs, targets, _ = _transition_batch(rng, 2_000)
    engine = ConstructedExecutionEngine(use_bit_snap=False)
    with torch.no_grad():
        predictions = engine(inputs[:, :STATE_DIM], inputs[:, STATE_DIM:])
    assert torch.equal(predictions, targets)


def _rollout_constructed(
    initial_state: MachineState,
    program: list[Instruction],
    num_steps: int,
    use_bit_snap: bool = True,
    noise_std: float = 0.0,
    seed: int = 0,
) -> tuple[list[MachineState], list[torch.Tensor], list[MachineState]]:
    """Roll out the constructed machine and the reference emulator side by side."""
    machine = ConstructedRegisterMachine(use_bit_snap=use_bit_snap)
    rom = encode_program(program)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        neural_states = machine.rollout(
            encode_state(initial_state),
            rom,
            num_steps,
            noise_std=noise_std,
            generator=generator,
        )
    reference_states = ReferenceEmulator.run_rollout(initial_state, program, num_steps)
    decoded = [decode_state(state[0]) for state in neural_states]
    return decoded, neural_states, reference_states


@pytest.mark.parametrize(
    ("a_value", "b_value"),
    [(7, 6), (15, 17)],
)
def test_constructed_rollout_multiplication(a_value: int, b_value: int) -> None:
    """Closed-loop multiplication rollouts must match the emulator at every step."""
    initial_state, program = make_multiplication_program(a_value, b_value)
    decoded, neural_states, reference_states = _rollout_constructed(
        initial_state, program, num_steps=60
    )
    for step_index, (neural, reference) in enumerate(
        zip(decoded, reference_states, strict=True)
    ):
        assert neural.pc == reference.pc, f"pc mismatch at step {step_index}"
        assert neural.registers == reference.registers, (
            f"register mismatch at step {step_index}"
        )
        assert neural.halted == reference.halted, f"halt mismatch at step {step_index}"
        assert quantify_state_drift(neural_states[step_index][0]) == 0.0


def test_constructed_rollout_short_fibonacci() -> None:
    """The 29-step Fibonacci rollout must be exact at every step."""
    initial_state, program = make_fibonacci_program(6)
    decoded, neural_states, reference_states = _rollout_constructed(
        initial_state, program, num_steps=29
    )
    for step_index, (neural, reference) in enumerate(
        zip(decoded, reference_states, strict=True)
    ):
        assert neural.registers == reference.registers, (
            f"register mismatch at step {step_index}"
        )
        assert neural.pc == reference.pc
        assert neural.halted == reference.halted
        assert quantify_state_drift(neural_states[step_index][0]) == 0.0
    assert decoded[-1].registers[0] == 144
    assert decoded[-1].registers[1] == 233


def test_constructed_rollout_long_fibonacci_1005_steps() -> None:
    """The 1,005-step Fibonacci rollout must be exact at every step."""
    initial_state, program = make_fibonacci_program(250)
    decoded, neural_states, reference_states = _rollout_constructed(
        initial_state, program, num_steps=1005
    )
    assert len(decoded) == 1006
    for step_index, (neural, reference) in enumerate(
        zip(decoded, reference_states, strict=True)
    ):
        assert neural.registers == reference.registers, (
            f"register mismatch at step {step_index}: "
            f"{neural.registers} != {reference.registers}"
        )
        assert neural.pc == reference.pc, f"pc mismatch at step {step_index}"
        assert neural.halted == reference.halted
        assert quantify_state_drift(neural_states[step_index][0]) == 0.0
    assert decoded[-1].halted is True
    assert decoded[-1].registers[2] == 0


def test_constructed_rollout_survives_activation_noise_with_bit_snap() -> None:
    """Bit-snap must clamp N(0, 0.08^2) state noise across 1,005 steps."""
    initial_state, program = make_fibonacci_program(250)
    decoded, _, reference_states = _rollout_constructed(
        initial_state,
        program,
        num_steps=1005,
        use_bit_snap=True,
        noise_std=0.08,
        seed=17,
    )
    for step_index, (neural, reference) in enumerate(
        zip(decoded, reference_states, strict=True)
    ):
        assert neural.registers == reference.registers, (
            f"register mismatch at step {step_index} under noise"
        )
        assert neural.pc == reference.pc
        assert neural.halted == reference.halted


def test_constructed_rollout_without_bit_snap_degrades_under_noise() -> None:
    """Without bit-snap, injected noise must eventually corrupt the state.

    This is a negative control: it confirms the noise is actually applied and
    that the bit-snap restorer is what provides the robustness.
    """
    initial_state, program = make_fibonacci_program(250)
    decoded, _, reference_states = _rollout_constructed(
        initial_state,
        program,
        num_steps=1005,
        use_bit_snap=False,
        noise_std=0.08,
        seed=17,
    )
    mismatches = sum(
        1
        for neural, reference in zip(decoded, reference_states, strict=True)
        if neural.registers != reference.registers
    )
    assert mismatches > 0


def test_constructed_engine_handles_halted_states() -> None:
    """A halted state must be a fixed point of the constructed engine."""
    rng = np.random.default_rng(31)
    initial_state, program = generate_random_program_and_state(rng)
    halted_state = MachineState(
        pc=initial_state.pc, registers=initial_state.registers, halted=True
    )
    instruction = program[halted_state.pc]
    engine = ConstructedExecutionEngine()
    with torch.no_grad():
        prediction = engine(
            encode_state(halted_state).unsqueeze(0),
            encode_instruction(instruction).unsqueeze(0),
        )
    assert torch.equal(prediction[0], encode_state(halted_state))


def test_constructed_engine_handles_all_opcodes() -> None:
    """Every opcode must be exercised exactly by the constructed engine."""
    program = [
        Instruction(opcode="LOADI", rd=0, imm=200),
        Instruction(opcode="LOADI", rd=1, imm=100),
        Instruction(opcode="ADD", rd=0, rs=1),
        Instruction(opcode="JNZ", rd=0, addr=6),
        Instruction(opcode="HALT"),
        Instruction(opcode="HALT"),
        Instruction(opcode="HALT"),
    ]
    engine = ConstructedExecutionEngine()
    state = MachineState(pc=0, registers=[0, 0, 0, 0])
    for _ in range(6):
        instruction = program[state.pc]
        expected = ReferenceEmulator.step(state, program)
        with torch.no_grad():
            prediction = engine(
                encode_state(state).unsqueeze(0),
                encode_instruction(instruction).unsqueeze(0),
            )
        state = decode_state(prediction[0])
        assert state.pc == expected.pc
        assert state.registers == expected.registers
        assert state.halted == expected.halted


def test_constructed_engine_handles_carry_chains() -> None:
    """Addition must propagate carries across all eight bit positions."""
    program = [
        Instruction(opcode="LOADI", rd=0, imm=255),
        Instruction(opcode="LOADI", rd=1, imm=1),
        Instruction(opcode="ADD", rd=0, rs=1),
        Instruction(opcode="HALT"),
    ]
    engine = ConstructedExecutionEngine()
    state = MachineState(pc=0, registers=[0, 0, 0, 0])
    for _ in range(4):
        instruction = program[state.pc]
        with torch.no_grad():
            prediction = engine(
                encode_state(state).unsqueeze(0),
                encode_instruction(instruction).unsqueeze(0),
            )
        state = decode_state(prediction[0])
    assert state.registers[0] == 0
    assert state.halted is True


def test_constructed_engine_pc_wraps() -> None:
    """The program counter must wrap from slot 15 to slot 0."""
    program = [Instruction(opcode="LOADI", rd=0, imm=1)] * NUM_PROGRAM_SLOTS
    engine = ConstructedExecutionEngine()
    state = MachineState(pc=15, registers=[0, 0, 0, 0])
    with torch.no_grad():
        prediction = engine(
            encode_state(state).unsqueeze(0),
            encode_instruction(program[15]).unsqueeze(0),
        )
    decoded = decode_state(prediction[0])
    assert decoded.pc == 0


def test_constructed_engine_batches_independently() -> None:
    """Batched transitions must not interfere with one another."""
    rng = np.random.default_rng(808)
    inputs, targets, _ = _transition_batch(rng, 64)
    engine = ConstructedExecutionEngine()
    with torch.no_grad():
        batched = engine(inputs[:, :STATE_DIM], inputs[:, STATE_DIM:])
        single_rows = [
            engine(inputs[row : row + 1, :STATE_DIM], inputs[row : row + 1, STATE_DIM:])
            for row in range(inputs.shape[0])
        ]
    stacked = torch.cat(single_rows, dim=0)
    assert torch.equal(batched, stacked)
    assert torch.equal(batched, targets)


def test_constructed_engine_output_is_non_negative() -> None:
    """The final ReLU must keep every output activation non-negative."""
    rng = np.random.default_rng(404)
    inputs, _, _ = _transition_batch(rng, 256)
    engine = ConstructedExecutionEngine()
    with torch.no_grad():
        predictions = engine(inputs[:, :STATE_DIM], inputs[:, STATE_DIM:])
    assert float(predictions.min().item()) >= 0.0


def test_constructed_engine_ignores_irrelevant_register_bits() -> None:
    """Changing an unused register must not change the result of LOADI."""
    program = [Instruction(opcode="LOADI", rd=0, imm=77), Instruction(opcode="HALT")]
    engine = ConstructedExecutionEngine()
    first = MachineState(pc=0, registers=[0, 0, 0, 0])
    second = MachineState(pc=0, registers=[0, 255, 128, 3])
    with torch.no_grad():
        first_prediction = engine(
            encode_state(first).unsqueeze(0),
            encode_instruction(program[0]).unsqueeze(0),
        )
        second_prediction = engine(
            encode_state(second).unsqueeze(0),
            encode_instruction(program[0]).unsqueeze(0),
        )
    assert torch.equal(first_prediction[0, 16:24], second_prediction[0, 16:24])
    assert decode_state(first_prediction[0]).registers[0] == 77
    assert decode_state(second_prediction[0]).registers[0] == 77


def test_bit_snap_restores_drifted_inputs() -> None:
    """The engine with bit-snap must tolerate drift inside the guaranteed band.

    The restorer is exact for perturbations in ``[-0.24, 0.24]``: every value
    stays on the correct side of the 0.25 / 0.75 hinges.
    """
    rng = np.random.default_rng(77)
    inputs, targets, _ = _transition_batch(rng, 512)
    engine = ConstructedExecutionEngine(use_bit_snap=True)
    generator = torch.Generator().manual_seed(5)
    noise = torch.empty(inputs.shape).uniform_(-0.24, 0.24, generator=generator)
    drifted = inputs + noise
    with torch.no_grad():
        predictions = engine(drifted[:, :STATE_DIM], drifted[:, STATE_DIM:])
    assert torch.equal(predictions, targets)


def test_register_count_and_bit_width_constants() -> None:
    """The machine geometry must match the specification."""
    assert NUM_REGISTERS == 4
    assert BIT_WIDTH == 8
    assert NUM_PROGRAM_SLOTS == 16
    assert STATE_DIM == 49
    assert IDX_HALT == 48
    assert SLICE_PC == slice(0, 16)
