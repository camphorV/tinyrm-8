"""Phase 2 gate: ISA codecs, assembler, emulator, and benchmark programs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tiny_computer.config import (
    BIT_WIDTH,
    IDX_HALT,
    IR_DIM,
    NUM_PROGRAM_SLOTS,
    NUM_REGISTERS,
    SLICE_IR_ADDR,
    SLICE_IR_IMM,
    SLICE_IR_RD,
    SLICE_IR_RS,
    SLICE_OP,
    SLICE_PC,
    STATE_DIM,
)
from tiny_computer.emulator import ReferenceEmulator
from tiny_computer.isa import (
    Instruction,
    MachineState,
    assemble,
    bits_to_int,
    decode_instruction,
    decode_program,
    decode_state,
    disassemble,
    encode_instruction,
    encode_program,
    encode_state,
    int_to_bits,
    quantify_state_drift,
)
from tiny_computer.programs import (
    fibonacci_modulus,
    generate_random_program_and_state,
    make_fibonacci_program,
    make_multiplication_program,
)


def test_int_to_bits_is_lsb_first() -> None:
    """Bit 0 must be the least significant bit."""
    bits = int_to_bits(0b00000101, 8)
    assert bits.tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_bits_to_int_round_trips() -> None:
    """Every 8-bit value must survive an encode/decode round trip."""
    for value in range(256):
        assert bits_to_int(int_to_bits(value, 8)) == value


def test_bits_to_int_thresholds_at_half() -> None:
    """Values below 0.5 must decode as 0 and values at or above as 1."""
    bits = torch.tensor([0.49, 0.5, 0.51, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert bits_to_int(bits) == 0b110


def test_encode_decode_state_are_inverses() -> None:
    """500 random states must round trip exactly."""
    rng = np.random.default_rng(1234)
    for _ in range(500):
        state = MachineState(
            pc=int(rng.integers(0, NUM_PROGRAM_SLOTS)),
            registers=[int(rng.integers(0, 256)) for _ in range(NUM_REGISTERS)],
            halted=bool(rng.integers(0, 2)),
        )
        tensor = encode_state(state)
        assert tensor.shape == (STATE_DIM,)
        assert tensor.dtype == torch.float32
        decoded = decode_state(tensor)
        assert decoded.pc == state.pc
        assert decoded.registers == state.registers
        assert decoded.halted == state.halted


def test_encode_state_layout_matches_specification() -> None:
    """PC, registers, and HALT must land at the documented indices."""
    state = MachineState(pc=3, registers=[1, 2, 3, 4], halted=True)
    tensor = encode_state(state)
    assert tensor[SLICE_PC].tolist() == [0.0, 0.0, 0.0, 1.0] + [0.0] * 12
    assert tensor[16:24].tolist() == int_to_bits(1, 8).tolist()
    assert tensor[24:32].tolist() == int_to_bits(2, 8).tolist()
    assert tensor[32:40].tolist() == int_to_bits(3, 8).tolist()
    assert tensor[40:48].tolist() == int_to_bits(4, 8).tolist()
    assert tensor[IDX_HALT].item() == 1.0


def test_quantify_state_drift_is_zero_on_exact_bits() -> None:
    """An exact binary state must report zero drift."""
    state = MachineState(pc=0, registers=[0, 255, 128, 1], halted=False)
    assert quantify_state_drift(encode_state(state)) == 0.0


def test_quantify_state_drift_detects_deviation() -> None:
    """A single drifted feature must be reported."""
    tensor = torch.zeros(STATE_DIM, dtype=torch.float32)
    tensor[5] = 0.8
    assert abs(quantify_state_drift(tensor) - 0.2) < 1e-6


def test_encode_decode_instruction_are_inverses() -> None:
    """Every instruction form must round trip exactly."""
    instructions = [
        Instruction(opcode="LOADI", rd=2, imm=200),
        Instruction(opcode="ADD", rd=1, rs=3),
        Instruction(opcode="JNZ", rd=0, addr=9),
        Instruction(opcode="HALT"),
    ]
    for instruction in instructions:
        tensor = encode_instruction(instruction)
        assert tensor.shape == (IR_DIM,)
        decoded = decode_instruction(tensor)
        assert decoded.opcode == instruction.opcode
        assert decoded.rd == instruction.rd
        assert decoded.rs == instruction.rs
        assert decoded.imm == instruction.imm
        assert decoded.addr == instruction.addr


def test_encode_instruction_layout_matches_specification() -> None:
    """Opcode, selectors, immediate, and address must land at documented indices."""
    instruction = Instruction(opcode="JNZ", rd=2, rs=1, imm=0b1010_0101, addr=7)
    tensor = encode_instruction(instruction)
    assert tensor[SLICE_OP].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert tensor[SLICE_IR_RD].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert tensor[SLICE_IR_RS].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert tensor[SLICE_IR_IMM].tolist() == int_to_bits(0b1010_0101, 8).tolist()
    assert tensor[SLICE_IR_ADDR].tolist() == [0.0] * 7 + [1.0] + [0.0] * 8


def test_encode_program_pads_with_halt() -> None:
    """Short programs must be padded with HALT instructions."""
    program = [Instruction(opcode="LOADI", rd=0, imm=5)]
    tensor = encode_program(program)
    assert tensor.shape == (NUM_PROGRAM_SLOTS, IR_DIM)
    decoded = decode_program(tensor)
    assert decoded[0].opcode == "LOADI"
    for slot_index in range(1, NUM_PROGRAM_SLOTS):
        assert decoded[slot_index].opcode == "HALT"


def test_assemble_parses_all_mnemonics() -> None:
    """The assembler must handle comments, blank lines, and every mnemonic."""
    source = """
    # a comment
    LOADI R0, 42
    ADD R1, R0

    JNZ R2, 4   # trailing comment
    HALT
    """
    instructions = assemble(source)
    assert [instruction.opcode for instruction in instructions] == [
        "LOADI",
        "ADD",
        "JNZ",
        "HALT",
    ]
    assert instructions[0].rd == 0
    assert instructions[0].imm == 42
    assert instructions[1].rd == 1
    assert instructions[1].rs == 0
    assert instructions[2].rd == 2
    assert instructions[2].addr == 4


def test_assemble_rejects_unknown_mnemonic() -> None:
    """Unknown mnemonics must raise a helpful error."""
    with pytest.raises(ValueError, match="Unknown mnemonic"):
        assemble("MULT R0, R1")


def test_disassemble_round_trips_through_assembler() -> None:
    """Disassembly must be re-assemblable to the same program."""
    _, program = make_multiplication_program(7, 6)
    text = disassemble(program)
    assert assemble(text) == program


def test_emulator_halted_state_is_a_fixed_point() -> None:
    """A halted machine must not change."""
    _, program = make_multiplication_program(3, 4)
    state = MachineState(pc=2, registers=[9, 8, 7, 6], halted=True)
    next_state = ReferenceEmulator.step(state, program)
    assert next_state.pc == state.pc
    assert next_state.registers == state.registers
    assert next_state.halted is True


def test_emulator_loadi_and_add() -> None:
    """LOADI and ADD must follow the specification."""
    program = [
        Instruction(opcode="LOADI", rd=0, imm=200),
        Instruction(opcode="LOADI", rd=1, imm=100),
        Instruction(opcode="ADD", rd=0, rs=1),
        Instruction(opcode="HALT"),
    ]
    state = MachineState(pc=0, registers=[0, 0, 0, 0], halted=False)
    state = ReferenceEmulator.step(state, program)
    assert state.registers[0] == 200
    assert state.pc == 1
    state = ReferenceEmulator.step(state, program)
    assert state.registers[1] == 100
    state = ReferenceEmulator.step(state, program)
    assert state.registers[0] == 44  # (200 + 100) mod 256
    assert state.pc == 3


def test_emulator_jnz_taken_and_not_taken() -> None:
    """JNZ must branch only when the tested register is non-zero."""
    program = [
        Instruction(opcode="JNZ", rd=0, addr=5),
        Instruction(opcode="HALT"),
    ]
    taken = ReferenceEmulator.step(
        MachineState(pc=0, registers=[1, 0, 0, 0]), program
    )
    assert taken.pc == 5
    not_taken = ReferenceEmulator.step(
        MachineState(pc=0, registers=[0, 0, 0, 0]), program
    )
    assert not_taken.pc == 1


def test_emulator_pc_wraps_modulo_sixteen() -> None:
    """The program counter must wrap from 15 back to 0."""
    program = [Instruction(opcode="HALT")] * NUM_PROGRAM_SLOTS
    program[15] = Instruction(opcode="LOADI", rd=0, imm=1)
    state = MachineState(pc=15, registers=[0, 0, 0, 0])
    next_state = ReferenceEmulator.step(state, program)
    assert next_state.pc == 0


def test_multiplication_program_7_times_6() -> None:
    """7 x 6 must halt with R0 = 42 and R2 = 0."""
    initial_state, program = make_multiplication_program(7, 6)
    trajectory = ReferenceEmulator.run_until_halt(initial_state, program)
    final = trajectory[-1]
    assert final.halted is True
    assert final.registers[0] == 42
    assert final.registers[2] == 0


def test_multiplication_program_15_times_17() -> None:
    """15 x 17 must halt with R0 = 255 and R2 = 0."""
    initial_state, program = make_multiplication_program(15, 17)
    trajectory = ReferenceEmulator.run_until_halt(initial_state, program)
    final = trajectory[-1]
    assert final.halted is True
    assert final.registers[0] == 255
    assert final.registers[2] == 0


def test_multiplication_program_matches_modular_arithmetic() -> None:
    """Every operand pair must match ``(a * b) mod 256``."""
    for a_value in (0, 1, 2, 13, 100, 255):
        for b_value in (1, 2, 5, 17, 200):
            initial_state, program = make_multiplication_program(a_value, b_value)
            final = ReferenceEmulator.run_until_halt(initial_state, program)[-1]
            assert final.registers[0] == (a_value * b_value) % 256
            assert final.registers[2] == 0


def test_fibonacci_program_six_pairs() -> None:
    """Six pairs must halt at step 29 with R0 = 144 and R1 = 233."""
    initial_state, program = make_fibonacci_program(6)
    trajectory = ReferenceEmulator.run_until_halt(initial_state, program)
    final = trajectory[-1]
    assert final.halted is True
    assert final.registers[0] == 144
    assert final.registers[1] == 233
    assert final.registers[2] == 0
    assert len(trajectory) - 1 == 29


def test_fibonacci_program_250_pairs() -> None:
    """250 pairs must halt at step 1005 and match closed-form Fibonacci."""
    initial_state, program = make_fibonacci_program(250)
    trajectory = ReferenceEmulator.run_until_halt(initial_state, program)
    final = trajectory[-1]
    assert final.halted is True
    assert len(trajectory) - 1 == 1005
    assert final.registers[0] == fibonacci_modulus(500)
    assert final.registers[1] == fibonacci_modulus(501)
    assert final.registers[2] == 0


def test_fibonacci_modulus_matches_iterative_definition() -> None:
    """Fast doubling must agree with the iterative recurrence."""
    previous, current = 0, 1
    for index in range(600):
        assert fibonacci_modulus(index) == previous % 256
        previous, current = current, previous + current


def test_random_program_generator_produces_valid_programs() -> None:
    """Generated programs must be executable and cover every opcode."""
    rng = np.random.default_rng(99)
    seen_opcodes: set[str] = set()
    for _ in range(200):
        initial_state, program = generate_random_program_and_state(rng)
        assert 1 <= len(program) <= NUM_PROGRAM_SLOTS
        assert program[-1].opcode == "HALT"
        for instruction in program:
            seen_opcodes.add(instruction.opcode)
        trajectory = ReferenceEmulator.run_rollout(initial_state, program, max_steps=50)
        assert len(trajectory) == 51
    assert seen_opcodes == {"LOADI", "ADD", "JNZ", "HALT"}


def test_random_program_generator_is_deterministic() -> None:
    """The same seed must produce the same program."""
    first_state, first_program = generate_random_program_and_state(
        np.random.default_rng(7)
    )
    second_state, second_program = generate_random_program_and_state(
        np.random.default_rng(7)
    )
    assert first_state == second_state
    assert first_program == second_program


def test_run_rollout_returns_requested_length() -> None:
    """Rollouts must return ``max_steps + 1`` states."""
    initial_state, program = make_multiplication_program(2, 3)
    trajectory = ReferenceEmulator.run_rollout(initial_state, program, max_steps=17)
    assert len(trajectory) == 18
    assert trajectory[0] == initial_state


def test_instruction_rejects_out_of_range_fields() -> None:
    """Invalid field values must be rejected at construction time."""
    with pytest.raises(ValueError):
        Instruction(opcode="LOADI", rd=4)
    with pytest.raises(ValueError):
        Instruction(opcode="LOADI", imm=256)
    with pytest.raises(ValueError):
        Instruction(opcode="JNZ", addr=16)
    with pytest.raises(ValueError):
        Instruction(opcode="NOP")


def test_machine_state_rejects_invalid_values() -> None:
    """Invalid state values must be rejected at construction time."""
    with pytest.raises(ValueError):
        MachineState(pc=16)
    with pytest.raises(ValueError):
        MachineState(registers=[0, 0, 0])
    with pytest.raises(ValueError):
        MachineState(registers=[0, 0, 0, 256])


def test_bit_width_constant_is_eight() -> None:
    """The ISA is defined for 8-bit registers."""
    assert BIT_WIDTH == 8
