"""Ground-truth TinyRM-8 reference emulator in pure Python.

This is the authoritative transition function that every neural model is
compared against. It is deliberately simple and free of tensor operations.
"""

from __future__ import annotations

from tiny_computer.config import BIT_WIDTH, NUM_PROGRAM_SLOTS
from tiny_computer.isa import Instruction, MachineState

MODULUS: int = 1 << BIT_WIDTH


class ReferenceEmulator:
    """Exact TinyRM-8 interpreter."""

    @staticmethod
    def step(state: MachineState, program: list[Instruction]) -> MachineState:
        """Execute one instruction and return the next state.

        A halted machine is a fixed point: the returned state is an unchanged
        copy.
        """
        if state.halted:
            return state.copy()

        next_state = state.copy()
        if state.pc >= len(program):
            # Defensive: an out-of-range program counter behaves like HALT.
            next_state.halted = True
            return next_state
        instruction = program[state.pc]

        if instruction.opcode == "LOADI":
            next_state.registers[instruction.rd] = instruction.imm % MODULUS
            next_state.pc = (state.pc + 1) % NUM_PROGRAM_SLOTS
        elif instruction.opcode == "ADD":
            total = state.registers[instruction.rd] + state.registers[instruction.rs]
            next_state.registers[instruction.rd] = total % MODULUS
            next_state.pc = (state.pc + 1) % NUM_PROGRAM_SLOTS
        elif instruction.opcode == "JNZ":
            if state.registers[instruction.rd] != 0:
                next_state.pc = instruction.addr % NUM_PROGRAM_SLOTS
            else:
                next_state.pc = (state.pc + 1) % NUM_PROGRAM_SLOTS
        elif instruction.opcode == "HALT":
            next_state.halted = True
            next_state.pc = state.pc
        else:
            raise ValueError(f"Unknown opcode: {instruction.opcode!r}")

        return next_state

    @staticmethod
    def run_rollout(
        initial_state: MachineState,
        program: list[Instruction],
        max_steps: int = 1000,
    ) -> list[MachineState]:
        """Return the trajectory ``[s_0, s_1, ..., s_T]`` of length ``max_steps + 1``."""
        trajectory = [initial_state.copy()]
        current = initial_state
        for _ in range(max_steps):
            current = ReferenceEmulator.step(current, program)
            trajectory.append(current.copy())
        return trajectory

    @staticmethod
    def run_until_halt(
        initial_state: MachineState,
        program: list[Instruction],
        max_steps: int = 100_000,
    ) -> list[MachineState]:
        """Run until the machine halts or ``max_steps`` transitions elapse."""
        trajectory = [initial_state.copy()]
        current = initial_state
        for _ in range(max_steps):
            if current.halted:
                break
            current = ReferenceEmulator.step(current, program)
            trajectory.append(current.copy())
        return trajectory
