"""Canonical TinyRM-8 benchmark programs and a random program generator."""

from __future__ import annotations

import numpy as np

from tiny_computer.config import BIT_WIDTH, NUM_PROGRAM_SLOTS, NUM_REGISTERS
from tiny_computer.isa import Instruction, MachineState

MODULUS: int = 1 << BIT_WIDTH
DECREMENT_CONSTANT: int = MODULUS - 1


def make_multiplication_program(a: int, b: int) -> tuple[MachineState, list[Instruction]]:
    """Build a repeated-addition program computing ``R0 = (a * b) mod 256``.

    Requires ``b >= 1``. ``R2`` is the loop counter and ends at ``0``.
    """
    if b < 1:
        raise ValueError("b must be at least 1 for the repeated-addition program")
    if not 0 <= a < MODULUS:
        raise ValueError(f"a must be in 0..{MODULUS - 1}")
    if not 0 <= b < MODULUS:
        raise ValueError(f"b must be in 0..{MODULUS - 1}")

    program = [
        Instruction(opcode="LOADI", rd=0, imm=0),
        Instruction(opcode="LOADI", rd=1, imm=a),
        Instruction(opcode="LOADI", rd=2, imm=b),
        Instruction(opcode="LOADI", rd=3, imm=DECREMENT_CONSTANT),
        Instruction(opcode="ADD", rd=0, rs=1),
        Instruction(opcode="ADD", rd=2, rs=3),
        Instruction(opcode="JNZ", rd=2, addr=4),
        Instruction(opcode="HALT"),
    ]
    initial_state = MachineState(pc=0, registers=[0, 0, 0, 0], halted=False)
    return initial_state, program


def make_fibonacci_program(num_pairs: int) -> tuple[MachineState, list[Instruction]]:
    """Build a program producing Fibonacci pairs in ``R0`` and ``R1``.

    After ``num_pairs`` loop iterations the machine holds
    ``R0 = F(2 * num_pairs) mod 256`` and ``R1 = F(2 * num_pairs + 1) mod 256``.
    """
    if not 1 <= num_pairs <= 250:
        raise ValueError("num_pairs must be in 1..250")

    program = [
        Instruction(opcode="LOADI", rd=0, imm=0),
        Instruction(opcode="LOADI", rd=1, imm=1),
        Instruction(opcode="LOADI", rd=2, imm=num_pairs),
        Instruction(opcode="LOADI", rd=3, imm=DECREMENT_CONSTANT),
        Instruction(opcode="ADD", rd=0, rs=1),
        Instruction(opcode="ADD", rd=1, rs=0),
        Instruction(opcode="ADD", rd=2, rs=3),
        Instruction(opcode="JNZ", rd=2, addr=4),
        Instruction(opcode="HALT"),
    ]
    initial_state = MachineState(pc=0, registers=[0, 0, 0, 0], halted=False)
    return initial_state, program


def fibonacci_modulus(index: int) -> int:
    """Return ``F(index) mod 256`` using fast doubling."""
    return _fib_pair(index)[0] % MODULUS


def _fib_pair(index: int) -> tuple[int, int]:
    """Return ``(F(index), F(index + 1))`` exactly using fast doubling."""
    if index == 0:
        return 0, 1
    a, b = _fib_pair(index // 2)
    c = a * (2 * b - a)
    d = a * a + b * b
    if index % 2 == 0:
        return c, d
    return d, c + d


def generate_random_program_and_state(
    rng: np.random.Generator,
) -> tuple[MachineState, list[Instruction]]:
    """Generate a random program and matching initial state.

    Programs mix ``LOADI``, ``ADD``, bounded forward and backward ``JNZ``
    loops, and a terminating ``HALT`` so that training traces cover every
    instruction, carry chains, taken and not-taken branches, and halted
    states.
    """
    program: list[Instruction] = []
    num_instructions = int(rng.integers(4, 13))

    # Seed the registers so that arithmetic and branches have real operands.
    for register_index in range(NUM_REGISTERS):
        program.append(
            Instruction(
                opcode="LOADI",
                rd=register_index,
                imm=int(rng.integers(0, MODULUS)),
            )
        )

    while len(program) < num_instructions:
        choice = float(rng.random())
        if choice < 0.30:
            program.append(
                Instruction(
                    opcode="LOADI",
                    rd=int(rng.integers(0, NUM_REGISTERS)),
                    imm=int(rng.integers(0, MODULUS)),
                )
            )
        elif choice < 0.65:
            program.append(
                Instruction(
                    opcode="ADD",
                    rd=int(rng.integers(0, NUM_REGISTERS)),
                    rs=int(rng.integers(0, NUM_REGISTERS)),
                )
            )
        else:
            current_index = len(program)
            # Bias towards backward jumps so loops actually iterate, but keep
            # forward jumps so not-taken and skip patterns also appear.
            if rng.random() < 0.6 and current_index > 0:
                target = int(rng.integers(0, current_index))
            else:
                target = int(rng.integers(0, NUM_PROGRAM_SLOTS))
            program.append(
                Instruction(
                    opcode="JNZ",
                    rd=int(rng.integers(0, NUM_REGISTERS)),
                    addr=target,
                )
            )

    program.append(Instruction(opcode="HALT"))
    program = program[:NUM_PROGRAM_SLOTS]
    # Pad to the full ROM so that any jump target is a valid slot.
    while len(program) < NUM_PROGRAM_SLOTS:
        program.append(Instruction(opcode="HALT"))

    initial_registers = [int(rng.integers(0, MODULUS)) for _ in range(NUM_REGISTERS)]
    initial_state = MachineState(
        pc=int(rng.integers(0, len(program))),
        registers=initial_registers,
        halted=bool(rng.random() < 0.05),
    )
    return initial_state, program


def make_halted_state(rng: np.random.Generator) -> MachineState:
    """Return a random already-halted state."""
    return MachineState(
        pc=int(rng.integers(0, NUM_PROGRAM_SLOTS)),
        registers=[int(rng.integers(0, MODULUS)) for _ in range(NUM_REGISTERS)],
        halted=True,
    )


def multiplication_suite(size: int = 20) -> list[tuple[int, int]]:
    """Return a deterministic suite of ``(a, b)`` multiplication operands."""
    pairs: list[tuple[int, int]] = []
    for index in range(size):
        a = (index * 13 + 7) % MODULUS
        b = (index * 7 + 3) % 251 + 1
        pairs.append((a, b))
    return pairs
