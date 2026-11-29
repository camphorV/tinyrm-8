"""Dataset generation for TinyRM-8 training.

All datasets are pre-materialised ``torch.float32`` tensors so that training
epochs are pure vectorised matrix multiplication with no Python loop overhead.
"""

from __future__ import annotations

import numpy as np
import torch

from tiny_computer.config import (
    BIT_WIDTH,
    IR_DIM,
    NUM_PROGRAM_SLOTS,
    NUM_REGISTERS,
    STATE_DIM,
    STEP_INPUT_DIM,
    TRAINING,
)
from tiny_computer.emulator import ReferenceEmulator
from tiny_computer.isa import (
    Instruction,
    MachineState,
    encode_instruction,
    encode_program,
    encode_state,
)
from tiny_computer.programs import (
    generate_random_program_and_state,
    make_fibonacci_program,
    make_multiplication_program,
)

MODULUS: int = 1 << BIT_WIDTH


def _encode_transition(
    state: MachineState, program: list[Instruction]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(x, y)`` for one reference transition."""
    next_state = ReferenceEmulator.step(state, program)
    instruction = program[state.pc]
    step_input = torch.cat([encode_state(state), encode_instruction(instruction)])
    return step_input, encode_state(next_state)


def _sample_benchmark_transitions(
    rng: np.random.Generator, num_samples: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Sample transitions from multiplication and Fibonacci trajectories."""
    samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    while len(samples) < num_samples:
        if rng.random() < 0.5:
            a_value = int(rng.integers(0, MODULUS))
            b_value = int(rng.integers(1, MODULUS))
            initial_state, program = make_multiplication_program(a_value, b_value)
        else:
            num_pairs = int(rng.integers(1, 251))
            initial_state, program = make_fibonacci_program(num_pairs)

        trajectory = ReferenceEmulator.run_until_halt(initial_state, program)
        step_index = int(rng.integers(0, len(trajectory)))
        samples.append(_encode_transition(trajectory[step_index], program))
    return samples


def generate_single_step_dataset(
    num_samples: int = TRAINING.single_step_samples,
    seed: int = TRAINING.seed,
) -> dict[str, torch.Tensor]:
    """Build a single-step transition dataset.

    Covers all four opcodes, taken and not-taken branches, halted states, and
    trajectories from the multiplication and Fibonacci benchmarks.

    Returns:
        ``{"x": (N, 85), "y": (N, 49)}``
    """
    rng = np.random.default_rng(seed)
    inputs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []

    num_benchmark = num_samples // 3
    for step_input, target in _sample_benchmark_transitions(rng, num_benchmark):
        inputs.append(step_input)
        targets.append(target)

    while len(inputs) < num_samples:
        initial_state, program = generate_random_program_and_state(rng)
        step_input, target = _encode_transition(initial_state, program)
        inputs.append(step_input)
        targets.append(target)

    x = torch.stack(inputs[:num_samples])
    y = torch.stack(targets[:num_samples])
    assert x.shape == (num_samples, STEP_INPUT_DIM)
    assert y.shape == (num_samples, STATE_DIM)
    return {"x": x, "y": y}


def generate_unrolled_dataset(
    num_trajectories: int = TRAINING.unrolled_trajectories,
    unroll_steps: int = TRAINING.unroll_steps,
    seed: int = TRAINING.seed,
) -> dict[str, torch.Tensor]:
    """Build a multi-step trajectory dataset for BPTT training.

    Returns:
        ``"s0"``: ``(N, 49)`` initial states
        ``"rom"``: ``(N, 16, 36)`` program ROMs
        ``"target_states"``: ``(N, unroll_steps, 49)`` ground-truth states
    """
    rng = np.random.default_rng(seed + 1)
    initial_states: list[torch.Tensor] = []
    roms: list[torch.Tensor] = []
    target_sequences: list[torch.Tensor] = []

    while len(initial_states) < num_trajectories:
        choice = rng.random()
        if choice < 0.30:
            a_value = int(rng.integers(0, MODULUS))
            b_value = int(rng.integers(1, MODULUS))
            initial_state, program = make_multiplication_program(a_value, b_value)
        elif choice < 0.55:
            num_pairs = int(rng.integers(1, 251))
            initial_state, program = make_fibonacci_program(num_pairs)
        else:
            initial_state, program = generate_random_program_and_state(rng)

        trajectory = ReferenceEmulator.run_rollout(
            initial_state, program, max_steps=unroll_steps
        )
        initial_states.append(encode_state(trajectory[0]))
        roms.append(encode_program(program))
        target_sequences.append(
            torch.stack([encode_state(state) for state in trajectory[1:]])
        )

    s0 = torch.stack(initial_states)
    rom = torch.stack(roms)
    target_states = torch.stack(target_sequences)
    assert s0.shape == (num_trajectories, STATE_DIM)
    assert rom.shape == (num_trajectories, NUM_PROGRAM_SLOTS, IR_DIM)
    assert target_states.shape == (num_trajectories, unroll_steps, STATE_DIM)
    return {"s0": s0, "rom": rom, "target_states": target_states}


def generate_held_out_transitions(
    num_samples: int = 10_000, seed: int = 9_999
) -> dict[str, torch.Tensor]:
    """Build a held-out single-step dataset with a disjoint seed."""
    return generate_single_step_dataset(num_samples=num_samples, seed=seed)


def make_rollout_suite() -> list[dict[str, object]]:
    """Return the canonical closed-loop rollout suite used by the evaluator.

    Each entry carries a name, the initial state, the program, and the number
    of steps required to reach the halt state.
    """
    suite: list[dict[str, object]] = []

    for index, (a_value, b_value) in enumerate(
        [(7, 6), (15, 17), (3, 11), (13, 19), (25, 9)]
    ):
        initial_state, program = make_multiplication_program(a_value, b_value)
        trajectory = ReferenceEmulator.run_until_halt(initial_state, program)
        suite.append(
            {
                "name": f"multiplication_{a_value}x{b_value}",
                "initial_state": initial_state,
                "program": program,
                "halt_step": len(trajectory) - 1,
            }
        )

    for num_pairs in (1, 2, 3, 4, 5, 6):
        initial_state, program = make_fibonacci_program(num_pairs)
        trajectory = ReferenceEmulator.run_until_halt(initial_state, program)
        suite.append(
            {
                "name": f"fibonacci_{num_pairs}_pairs",
                "initial_state": initial_state,
                "program": program,
                "halt_step": len(trajectory) - 1,
            }
        )

    initial_state, program = make_fibonacci_program(250)
    suite.append(
        {
            "name": "fibonacci_250_pairs",
            "initial_state": initial_state,
            "program": program,
            "halt_step": 1005,
        }
    )
    return suite


def random_register_state(rng: np.random.Generator) -> MachineState:
    """Return a random non-halted state with random registers."""
    return MachineState(
        pc=int(rng.integers(0, NUM_PROGRAM_SLOTS)),
        registers=[int(rng.integers(0, MODULUS)) for _ in range(NUM_REGISTERS)],
        halted=False,
    )
