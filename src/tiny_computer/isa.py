"""TinyRM-8 instruction set architecture: data structures and tensor codecs.

The machine state is a 49-dimensional binary vector and the instruction
register is a 36-dimensional binary vector. This module provides bijective
encoders and decoders between the human-readable dataclasses and those
tensors, plus a small assembler.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from tiny_computer.config import (
    BIT_THRESHOLD,
    BIT_WIDTH,
    IDX_HALT,
    IDX_OP_ADD,
    IDX_OP_HALT,
    IDX_OP_JNZ,
    IDX_OP_LOADI,
    IR_DIM,
    NUM_PROGRAM_SLOTS,
    NUM_REGISTERS,
    OPCODE_NAMES,
    REGISTER_SLICES,
    SLICE_IR_ADDR,
    SLICE_IR_IMM,
    SLICE_IR_RD,
    SLICE_IR_RS,
    SLICE_OP,
    SLICE_PC,
    STATE_DIM,
)

OPCODE_TO_INDEX: dict[str, int] = {
    "LOADI": IDX_OP_LOADI,
    "ADD": IDX_OP_ADD,
    "JNZ": IDX_OP_JNZ,
    "HALT": IDX_OP_HALT,
}
INDEX_TO_OPCODE: dict[int, str] = {index: name for name, index in OPCODE_TO_INDEX.items()}


@dataclass
class Instruction:
    """One TinyRM-8 instruction.

    Attributes:
        opcode: One of ``LOADI``, ``ADD``, ``JNZ``, ``HALT``.
        rd: Destination (or tested) register index in ``0..3``.
        rs: Source register index in ``0..3``.
        imm: 8-bit immediate value in ``0..255``.
        addr: Jump target program slot in ``0..15``.
    """

    opcode: str
    rd: int = 0
    rs: int = 0
    imm: int = 0
    addr: int = 0

    def __post_init__(self) -> None:
        if self.opcode not in OPCODE_TO_INDEX:
            raise ValueError(f"Unknown opcode: {self.opcode!r}")
        if not 0 <= self.rd < NUM_REGISTERS:
            raise ValueError(f"rd out of range: {self.rd}")
        if not 0 <= self.rs < NUM_REGISTERS:
            raise ValueError(f"rs out of range: {self.rs}")
        if not 0 <= self.imm < (1 << BIT_WIDTH):
            raise ValueError(f"imm out of range: {self.imm}")
        if not 0 <= self.addr < NUM_PROGRAM_SLOTS:
            raise ValueError(f"addr out of range: {self.addr}")

    def to_source(self) -> str:
        """Render the instruction as human-readable assembly."""
        if self.opcode == "LOADI":
            return f"LOADI R{self.rd}, {self.imm}"
        if self.opcode == "ADD":
            return f"ADD R{self.rd}, R{self.rs}"
        if self.opcode == "JNZ":
            return f"JNZ R{self.rd}, {self.addr}"
        return "HALT"


@dataclass
class MachineState:
    """Architectural state of a TinyRM-8 machine.

    Attributes:
        pc: Program counter in ``0..15``.
        registers: Four integers in ``0..255``.
        halted: Whether the machine has executed ``HALT``.
    """

    pc: int = 0
    registers: list[int] = field(default_factory=lambda: [0] * NUM_REGISTERS)
    halted: bool = False

    def copy(self) -> MachineState:
        """Return a deep copy of this state."""
        return MachineState(pc=self.pc, registers=list(self.registers), halted=self.halted)

    def __post_init__(self) -> None:
        if len(self.registers) != NUM_REGISTERS:
            raise ValueError(
                f"Expected {NUM_REGISTERS} registers, got {len(self.registers)}"
            )
        if not 0 <= self.pc < NUM_PROGRAM_SLOTS:
            raise ValueError(f"pc out of range: {self.pc}")
        for index, value in enumerate(self.registers):
            if not 0 <= value < (1 << BIT_WIDTH):
                raise ValueError(f"register R{index} out of range: {value}")


def int_to_bits(value: int, width: int = BIT_WIDTH) -> torch.Tensor:
    """Encode ``value`` as an LSB-first ``float32`` bit tensor of shape ``(width,)``."""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} does not fit in {width} bits")
    bits = [(value >> bit_index) & 1 for bit_index in range(width)]
    return torch.tensor(bits, dtype=torch.float32)


def bits_to_int(bits: torch.Tensor) -> int:
    """Decode an LSB-first bit tensor to an integer using a 0.5 threshold."""
    flat = bits.reshape(-1)
    value = 0
    for bit_index in range(flat.numel()):
        if float(flat[bit_index].item()) >= BIT_THRESHOLD:
            value |= 1 << bit_index
    return value


def one_hot(index: int, size: int) -> torch.Tensor:
    """Return a ``float32`` one-hot vector of length ``size``."""
    if not 0 <= index < size:
        raise ValueError(f"index {index} out of range for one-hot of size {size}")
    vector = torch.zeros(size, dtype=torch.float32)
    vector[index] = 1.0
    return vector


def encode_state(state: MachineState) -> torch.Tensor:
    """Encode a :class:`MachineState` as a ``(49,)`` ``float32`` tensor."""
    tensor = torch.zeros(STATE_DIM, dtype=torch.float32)
    tensor[SLICE_PC] = one_hot(state.pc, NUM_PROGRAM_SLOTS)
    for register_index, register_slice in enumerate(REGISTER_SLICES):
        tensor[register_slice] = int_to_bits(state.registers[register_index], BIT_WIDTH)
    tensor[IDX_HALT] = 1.0 if state.halted else 0.0
    return tensor


def decode_state(tensor: torch.Tensor) -> MachineState:
    """Decode a ``(49,)`` tensor back into a :class:`MachineState`."""
    flat = tensor.reshape(-1)
    if flat.numel() != STATE_DIM:
        raise ValueError(f"Expected {STATE_DIM} state features, got {flat.numel()}")
    pc = int(torch.argmax(flat[SLICE_PC]).item())
    registers = [
        bits_to_int(flat[register_slice]) for register_slice in REGISTER_SLICES
    ]
    halted = float(flat[IDX_HALT].item()) >= BIT_THRESHOLD
    return MachineState(pc=pc, registers=registers, halted=halted)


def quantify_state_drift(tensor: torch.Tensor) -> float:
    """Return ``max_j min(|s_j - 0|, |s_j - 1|)`` over the state vector."""
    flat = tensor.reshape(-1).to(torch.float32)
    distance_to_zero = flat.abs()
    distance_to_one = (flat - 1.0).abs()
    per_feature = torch.minimum(distance_to_zero, distance_to_one)
    return float(per_feature.max().item())


def encode_instruction(instruction: Instruction) -> torch.Tensor:
    """Encode an :class:`Instruction` as a ``(36,)`` ``float32`` tensor."""
    tensor = torch.zeros(IR_DIM, dtype=torch.float32)
    tensor[SLICE_OP] = one_hot(OPCODE_TO_INDEX[instruction.opcode], len(OPCODE_NAMES))
    tensor[SLICE_IR_RD] = one_hot(instruction.rd, NUM_REGISTERS)
    tensor[SLICE_IR_RS] = one_hot(instruction.rs, NUM_REGISTERS)
    tensor[SLICE_IR_IMM] = int_to_bits(instruction.imm, BIT_WIDTH)
    tensor[SLICE_IR_ADDR] = one_hot(instruction.addr, NUM_PROGRAM_SLOTS)
    return tensor


def decode_instruction(tensor: torch.Tensor) -> Instruction:
    """Decode a ``(36,)`` tensor back into an :class:`Instruction`."""
    flat = tensor.reshape(-1)
    if flat.numel() != IR_DIM:
        raise ValueError(f"Expected {IR_DIM} instruction features, got {flat.numel()}")
    opcode_index = int(torch.argmax(flat[SLICE_OP]).item())
    rd = int(torch.argmax(flat[SLICE_IR_RD]).item())
    rs = int(torch.argmax(flat[SLICE_IR_RS]).item())
    imm = bits_to_int(flat[SLICE_IR_IMM])
    addr = int(torch.argmax(flat[SLICE_IR_ADDR]).item())
    return Instruction(
        opcode=INDEX_TO_OPCODE[opcode_index], rd=rd, rs=rs, imm=imm, addr=addr
    )


def encode_program(instructions: list[Instruction]) -> torch.Tensor:
    """Encode a program as a ``(16, 36)`` tensor, padding with ``HALT``."""
    if len(instructions) > NUM_PROGRAM_SLOTS:
        raise ValueError(
            f"Program has {len(instructions)} instructions, "
            f"maximum is {NUM_PROGRAM_SLOTS}"
        )
    program = torch.zeros(NUM_PROGRAM_SLOTS, IR_DIM, dtype=torch.float32)
    for slot_index, instruction in enumerate(instructions):
        program[slot_index] = encode_instruction(instruction)
    for slot_index in range(len(instructions), NUM_PROGRAM_SLOTS):
        program[slot_index] = encode_instruction(Instruction(opcode="HALT"))
    return program


def decode_program(program: torch.Tensor) -> list[Instruction]:
    """Decode a ``(16, 36)`` program tensor into a list of instructions."""
    if program.shape != (NUM_PROGRAM_SLOTS, IR_DIM):
        raise ValueError(
            f"Expected program shape {(NUM_PROGRAM_SLOTS, IR_DIM)}, got {tuple(program.shape)}"
        )
    return [decode_instruction(program[slot_index]) for slot_index in range(NUM_PROGRAM_SLOTS)]


def _parse_register(token: str) -> int:
    """Parse a register token such as ``R2`` into its index."""
    cleaned = token.strip().upper()
    if not cleaned.startswith("R"):
        raise ValueError(f"Expected a register token like R0..R3, got {token!r}")
    index = int(cleaned[1:])
    if not 0 <= index < NUM_REGISTERS:
        raise ValueError(f"Register index out of range: {index}")
    return index


def assemble(source_code: str) -> list[Instruction]:
    """Parse assembly source into a list of :class:`Instruction` objects.

    Supports ``#`` comments, blank lines, and the four TinyRM-8 mnemonics.
    """
    instructions: list[Instruction] = []
    for line_number, raw_line in enumerate(source_code.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        mnemonic = parts[0].upper()
        try:
            if mnemonic == "LOADI":
                instructions.append(
                    Instruction(opcode="LOADI", rd=_parse_register(parts[1]), imm=int(parts[2]))
                )
            elif mnemonic == "ADD":
                instructions.append(
                    Instruction(
                        opcode="ADD",
                        rd=_parse_register(parts[1]),
                        rs=_parse_register(parts[2]),
                    )
                )
            elif mnemonic == "JNZ":
                instructions.append(
                    Instruction(
                        opcode="JNZ",
                        rd=_parse_register(parts[1]),
                        addr=int(parts[2]),
                    )
                )
            elif mnemonic == "HALT":
                instructions.append(Instruction(opcode="HALT"))
            else:
                raise ValueError(f"Unknown mnemonic {mnemonic!r}")
        except (IndexError, ValueError) as error:
            raise ValueError(f"Line {line_number}: {error}") from error
    return instructions


def disassemble(instructions: list[Instruction]) -> str:
    """Render a program as assembly source text."""
    return "\n".join(instruction.to_source() for instruction in instructions)
