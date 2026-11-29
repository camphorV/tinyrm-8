"""Level 2: the TinyRM-8 register machine constructed inside ReLU weights.

The engine is a fixed-depth feedforward network that maps
``(state_t, instruction_t)`` to ``state_{t+1}``. Every operation is an exact
ReLU identity on binary inputs, so the constructed network reproduces the
reference emulator bit for bit.

Layer plan (all ``torch.float32``)::

    bit_snap      : Linear(85, 170) -> ReLU -> Linear(170, 85)      [optional]
    stage1        : Linear(85, 149) -> ReLU -> Linear(149, 101)
    stage2_adder  : 8 x [Linear(29, 29) -> ReLU -> Linear(29, 29) -> ReLU]
    stage2_nonzero: Linear(29, 31) -> ReLU -> Linear(31, 29)
    stage3        : Linear(108, 123) -> ReLU -> Linear(123, 123) -> ReLU
    stage4        : Linear(123, 267) -> ReLU -> Linear(267, 49) -> ReLU

The same submodule names and shapes are used by
:class:`tiny_computer.trainable_machine.TrainableRegisterMachine`, so the two
models have identical ``state_dict`` keys and parameter counts.
"""

from __future__ import annotations

import torch
from torch import nn

from tiny_computer.config import (
    BIT_WIDTH,
    IDX_HALT,
    NUM_PROGRAM_SLOTS,
    NUM_REGISTERS,
    SLICE_IR_ADDR,
    SLICE_IR_IMM,
    SLICE_IR_RD,
    SLICE_IR_RS,
    SLICE_OP,
    SLICE_PC,
    STATE_DIM,
    STEP_INPUT_DIM,
)
from tiny_computer.logic_gates import ConstructedBitSnap

# ---------------------------------------------------------------------------
# Stage dimensions
# ---------------------------------------------------------------------------

STAGE1_HIDDEN: int = STEP_INPUT_DIM + 2 * NUM_REGISTERS * BIT_WIDTH  # 149
STAGE1_OUT: int = STEP_INPUT_DIM + 2 * BIT_WIDTH  # 101

STAGE2_DIM: int = 2 * BIT_WIDTH + BIT_WIDTH + 1 + 3 + 1  # 29
STAGE2_HIDDEN: int = STAGE2_DIM + 2  # 31

STAGE3_IN: int = 108
STAGE3_HIDDEN: int = 119
STAGE3_OUT: int = 124

STAGE4_HIDDEN: int = 268
STAGE4_OUT: int = STATE_DIM

# ---------------------------------------------------------------------------
# Stage 1 layout
# ---------------------------------------------------------------------------

S1_PASSTHROUGH: slice = slice(0, STEP_INPUT_DIM)
S1_RD_UNITS: int = STEP_INPUT_DIM
S1_RS_UNITS: int = STEP_INPUT_DIM + NUM_REGISTERS * BIT_WIDTH

S1_OUT_PASSTHROUGH: slice = slice(0, STEP_INPUT_DIM)
S1_OUT_V_RD: slice = slice(STEP_INPUT_DIM, STEP_INPUT_DIM + BIT_WIDTH)
S1_OUT_V_RS: slice = slice(STEP_INPUT_DIM + BIT_WIDTH, STEP_INPUT_DIM + 2 * BIT_WIDTH)

# ---------------------------------------------------------------------------
# Stage 2 layout
# ---------------------------------------------------------------------------

S2_V_RD: slice = slice(0, BIT_WIDTH)
S2_V_RS: slice = slice(BIT_WIDTH, 2 * BIT_WIDTH)
S2_V_SUM: slice = slice(2 * BIT_WIDTH, 3 * BIT_WIDTH)
S2_CARRY: int = 3 * BIT_WIDTH
S2_HIDDEN: int = 3 * BIT_WIDTH + 1
S2_F_NZ: int = 3 * BIT_WIDTH + 4

# ---------------------------------------------------------------------------
# Stage 3 layout
# ---------------------------------------------------------------------------

S3_PC: slice = slice(0, NUM_PROGRAM_SLOTS)
S3_REGISTERS: slice = slice(NUM_PROGRAM_SLOTS, NUM_PROGRAM_SLOTS + NUM_REGISTERS * BIT_WIDTH)
S3_IMM: slice = slice(48, 56)
S3_ADDR: slice = slice(56, 72)
S3_V_SUM: slice = slice(72, 80)
S3_OP: slice = slice(80, 84)
S3_IR_RD: slice = slice(84, 88)
S3_HALT: int = 88
S3_F_NZ: int = 89
S3_CONTROL: slice = slice(90, 106)
S3_SCRATCH: slice = slice(106, 108)

# Hidden layer 1: raw hinges that only depend on the stage-3 input.
S3H_DO_LOADI: int = 108
S3H_DO_ADD: int = 112
S3H_PC_STAY_RAW: int = 116
S3H_PC_STAY_HINGE: int = 117
S3H_PC_JUMP: int = 118

# Readout layer: final control gates, including the ``keep`` hinge that needs
# ``do_loadi`` and ``do_add`` from hidden layer 1.
S3O_DO_LOADI: int = 108
S3O_DO_ADD: int = 112
S3O_KEEP: int = 116
S3O_PC_STAY: int = 120
S3O_PC_JUMP: int = 121
S3O_PC_INC: int = 122

# ---------------------------------------------------------------------------
# Stage 4 layout
# ---------------------------------------------------------------------------

S4_REG_KEEP: int = 124
S4_REG_LOADI: int = 156
S4_REG_ADD: int = 188
S4_PC_STAY: int = 220
S4_PC_JUMP: int = 236
S4_PC_INC: int = 252


def _set_identity(layer: nn.Linear) -> None:
    """Turn ``layer`` into an exact identity map."""
    with torch.no_grad():
        layer.weight.copy_(torch.eye(layer.in_features, layer.out_features))
        layer.bias.zero_()


def _zero(layer: nn.Linear) -> None:
    """Zero every weight and bias of ``layer``."""
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()


class InstructionFetchNet(nn.Module):
    """Parameter-free 16-way ReLU multiplexer that fetches an instruction.

    ``IR[k] = sum_i ReLU(PC[i] + ROM[i, k] - 1)``

    Shapes:
        ``pc``:  ``(batch_size, 16)``
        ``rom``: ``(batch_size, 16, 36)`` or ``(16, 36)``
        returns: ``(batch_size, 36)``
    """

    def forward(self, pc: torch.Tensor, rom: torch.Tensor) -> torch.Tensor:
        """Fetch the instruction selected by the one-hot program counter."""
        if rom.dim() == 2:
            rom = rom.unsqueeze(0)
        if rom.shape[0] == 1 and pc.shape[0] != 1:
            rom = rom.expand(pc.shape[0], -1, -1)
        combined = pc.unsqueeze(-1) + rom - 1.0
        activated = torch.relu(combined)
        return activated.sum(dim=1)


class _EngineBase(nn.Module):
    """Shared submodule construction and forward wiring for both engines."""

    def __init__(self, use_bit_snap: bool = True) -> None:
        super().__init__()
        self.use_bit_snap = use_bit_snap
        self.bit_snap: ConstructedBitSnap | None = (
            ConstructedBitSnap(STEP_INPUT_DIM) if use_bit_snap else None
        )
        self.stage1 = nn.Sequential(
            nn.Linear(STEP_INPUT_DIM, STAGE1_HIDDEN),
            nn.ReLU(),
            nn.Linear(STAGE1_HIDDEN, STAGE1_OUT),
        )
        adder_layers: list[nn.Module] = []
        for _ in range(BIT_WIDTH):
            adder_layers.append(nn.Linear(STAGE2_DIM, STAGE2_DIM))
            adder_layers.append(nn.ReLU())
            adder_layers.append(nn.Linear(STAGE2_DIM, STAGE2_DIM))
            adder_layers.append(nn.ReLU())
        self.stage2_adder = nn.Sequential(*adder_layers)
        self.stage2_nonzero = nn.Sequential(
            nn.Linear(STAGE2_DIM, STAGE2_HIDDEN),
            nn.ReLU(),
            nn.Linear(STAGE2_HIDDEN, STAGE2_DIM),
        )
        self.stage3 = nn.Sequential(
            nn.Linear(STAGE3_IN, STAGE3_HIDDEN),
            nn.ReLU(),
            nn.Linear(STAGE3_HIDDEN, STAGE3_OUT),
            nn.ReLU(),
        )
        self.stage4 = nn.Sequential(
            nn.Linear(STAGE3_OUT, STAGE4_HIDDEN),
            nn.ReLU(),
            nn.Linear(STAGE4_HIDDEN, STAGE4_OUT),
            nn.ReLU(),
        )

    # -- forward wiring -----------------------------------------------------

    def _assemble_stage2_input(self, stage1_output: torch.Tensor) -> torch.Tensor:
        """Build the 29-dimensional adder working vector."""
        batch_size = stage1_output.shape[0]
        working = torch.zeros(
            batch_size,
            STAGE2_DIM,
            dtype=stage1_output.dtype,
            device=stage1_output.device,
        )
        working[:, S2_V_RD] = stage1_output[:, S1_OUT_V_RD]
        working[:, S2_V_RS] = stage1_output[:, S1_OUT_V_RS]
        return working

    def _assemble_stage3_input(
        self,
        step_input: torch.Tensor,
        stage2_output: torch.Tensor,
    ) -> torch.Tensor:
        """Build the 108-dimensional control-decoder input vector."""
        batch_size = step_input.shape[0]
        working = torch.zeros(
            batch_size,
            STAGE3_IN,
            dtype=step_input.dtype,
            device=step_input.device,
        )
        working[:, S3_PC] = step_input[:, SLICE_PC]
        working[:, S3_REGISTERS] = step_input[:, 16:48]
        working[:, S3_IMM] = step_input[:, 61:69]
        working[:, S3_ADDR] = step_input[:, 69:85]
        working[:, S3_V_SUM] = stage2_output[:, S2_V_SUM]
        working[:, S3_OP] = step_input[:, 49:53]
        working[:, S3_IR_RD] = step_input[:, 53:57]
        working[:, S3_HALT] = step_input[:, IDX_HALT]
        working[:, S3_F_NZ] = stage2_output[:, S2_F_NZ]
        return working

    def forward(self, state: torch.Tensor, instruction: torch.Tensor) -> torch.Tensor:
        """Map ``(state_t, instruction_t)`` to ``state_{t+1}``.

        Shapes:
            ``state``: ``(batch_size, 49)``
            ``instruction``: ``(batch_size, 36)``
            returns: ``(batch_size, 49)``
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if instruction.dim() == 1:
            instruction = instruction.unsqueeze(0)

        step_input = torch.cat([state, instruction], dim=-1)
        if self.bit_snap is not None:
            step_input = self.bit_snap(step_input)

        stage1_output = self.stage1(step_input)
        stage2_input = self._assemble_stage2_input(stage1_output)
        stage2_adder_output = self.stage2_adder(stage2_input)
        stage2_output = self.stage2_nonzero(stage2_adder_output)
        stage3_input = self._assemble_stage3_input(step_input, stage2_output)
        stage3_output = self.stage3(stage3_input)
        return self.stage4(stage3_output)


class ConstructedExecutionEngine(_EngineBase):
    """Exact hand-built TinyRM-8 transition network.

    All parameters are frozen by default. Pass ``requires_grad=True`` to keep
    them differentiable (used when copying into a trainable twin).
    """

    def __init__(self, use_bit_snap: bool = True, requires_grad: bool = False) -> None:
        super().__init__(use_bit_snap=use_bit_snap)
        self._install_weights()
        if not requires_grad:
            for parameter in self.parameters():
                parameter.requires_grad_(False)

    # -- weight construction ------------------------------------------------

    def _install_weights(self) -> None:
        """Write every exact weight matrix and bias vector."""
        self._install_stage1()
        self._install_stage2()
        self._install_stage3()
        self._install_stage4()

    def _install_stage1(self) -> None:
        """Identity passthrough plus the ``rd`` and ``rs`` operand MUX units."""
        hidden_layer: nn.Linear = self.stage1[0]
        readout_layer: nn.Linear = self.stage1[2]
        _zero(hidden_layer)
        _zero(readout_layer)

        with torch.no_grad():
            # Identity passthrough of the 85 input features.
            for feature in range(STEP_INPUT_DIM):
                hidden_layer.weight[feature, feature] = 1.0

            # rd operand MUX: ReLU(IR_RD[r] + R_r[b] - 1)
            for register_index in range(NUM_REGISTERS):
                for bit_index in range(BIT_WIDTH):
                    unit = S1_RD_UNITS + register_index * BIT_WIDTH + bit_index
                    hidden_layer.weight[unit, 49 + 4 + register_index] = 1.0
                    hidden_layer.weight[unit, 16 + register_index * BIT_WIDTH + bit_index] = 1.0
                    hidden_layer.bias[unit] = -1.0

            # rs operand MUX: ReLU(IR_RS[r] + R_r[b] - 1)
            for register_index in range(NUM_REGISTERS):
                for bit_index in range(BIT_WIDTH):
                    unit = S1_RS_UNITS + register_index * BIT_WIDTH + bit_index
                    hidden_layer.weight[unit, 49 + 8 + register_index] = 1.0
                    hidden_layer.weight[unit, 16 + register_index * BIT_WIDTH + bit_index] = 1.0
                    hidden_layer.bias[unit] = -1.0

            # Readout: pass the input through, then sum the MUX units per bit.
            for feature in range(STEP_INPUT_DIM):
                readout_layer.weight[feature, feature] = 1.0
            for bit_index in range(BIT_WIDTH):
                for register_index in range(NUM_REGISTERS):
                    readout_layer.weight[
                        STEP_INPUT_DIM + bit_index,
                        S1_RD_UNITS + register_index * BIT_WIDTH + bit_index,
                    ] = 1.0
                    readout_layer.weight[
                        STEP_INPUT_DIM + BIT_WIDTH + bit_index,
                        S1_RS_UNITS + register_index * BIT_WIDTH + bit_index,
                    ] = 1.0

    def _install_stage2(self) -> None:
        """Eight ripple-carry stages followed by the non-zero detector."""
        for bit_index in range(BIT_WIDTH):
            hidden_layer: nn.Linear = self.stage2_adder[4 * bit_index]
            readout_layer: nn.Linear = self.stage2_adder[4 * bit_index + 2]
            _set_identity(hidden_layer)
            _set_identity(readout_layer)
            with torch.no_grad():
                for hinge_index in range(3):
                    row = S2_HIDDEN + hinge_index
                    hidden_layer.weight[row].zero_()
                    hidden_layer.weight[row, bit_index] = 1.0
                    hidden_layer.weight[row, BIT_WIDTH + bit_index] = 1.0
                    hidden_layer.weight[row, S2_CARRY] = 1.0
                    hidden_layer.bias[row] = -float(hinge_index)

                sum_row = 2 * BIT_WIDTH + bit_index
                readout_layer.weight[sum_row].zero_()
                readout_layer.weight[sum_row, S2_HIDDEN] = 1.0
                readout_layer.weight[sum_row, S2_HIDDEN + 1] = -2.0
                readout_layer.weight[sum_row, S2_HIDDEN + 2] = 2.0
                readout_layer.bias[sum_row] = 0.0

                readout_layer.weight[S2_CARRY].zero_()
                readout_layer.weight[S2_CARRY, S2_HIDDEN + 1] = 1.0
                readout_layer.weight[S2_CARRY, S2_HIDDEN + 2] = -1.0
                readout_layer.bias[S2_CARRY] = 0.0

        hidden_layer = self.stage2_nonzero[0]
        readout_layer = self.stage2_nonzero[2]
        _zero(hidden_layer)
        _zero(readout_layer)
        with torch.no_grad():
            for feature in range(STAGE2_DIM):
                hidden_layer.weight[feature, feature] = 1.0
                readout_layer.weight[feature, feature] = 1.0
            for bit_index in range(BIT_WIDTH):
                hidden_layer.weight[STAGE2_DIM, bit_index] = 1.0
                hidden_layer.weight[STAGE2_DIM + 1, bit_index] = 1.0
            hidden_layer.bias[STAGE2_DIM] = 0.0
            hidden_layer.bias[STAGE2_DIM + 1] = -1.0
            readout_layer.weight[S2_F_NZ].zero_()
            readout_layer.weight[S2_F_NZ, STAGE2_DIM] = 1.0
            readout_layer.weight[S2_F_NZ, STAGE2_DIM + 1] = -1.0

    def _install_stage3(self) -> None:
        """Control-signal decoder built from exact ReLU hinges."""
        hidden_layer: nn.Linear = self.stage3[0]
        readout_layer: nn.Linear = self.stage3[2]
        _zero(hidden_layer)
        _zero(readout_layer)

        with torch.no_grad():
            for feature in range(STAGE3_IN):
                hidden_layer.weight[feature, feature] = 1.0

            for register_index in range(NUM_REGISTERS):
                loadi_row = S3H_DO_LOADI + register_index
                hidden_layer.weight[loadi_row, S3_OP.start + 0] = 1.0
                hidden_layer.weight[loadi_row, S3_IR_RD.start + register_index] = 1.0
                hidden_layer.weight[loadi_row, S3_HALT] = -1.0
                hidden_layer.bias[loadi_row] = -1.0

                add_row = S3H_DO_ADD + register_index
                hidden_layer.weight[add_row, S3_OP.start + 1] = 1.0
                hidden_layer.weight[add_row, S3_IR_RD.start + register_index] = 1.0
                hidden_layer.weight[add_row, S3_HALT] = -1.0
                hidden_layer.bias[add_row] = -1.0

            hidden_layer.weight[S3H_PC_STAY_RAW, S3_HALT] = 1.0
            hidden_layer.weight[S3H_PC_STAY_RAW, S3_OP.start + 3] = 1.0
            hidden_layer.bias[S3H_PC_STAY_RAW] = 0.0

            hidden_layer.weight[S3H_PC_STAY_HINGE, S3_HALT] = 1.0
            hidden_layer.weight[S3H_PC_STAY_HINGE, S3_OP.start + 3] = 1.0
            hidden_layer.bias[S3H_PC_STAY_HINGE] = -1.0

            hidden_layer.weight[S3H_PC_JUMP, S3_OP.start + 2] = 1.0
            hidden_layer.weight[S3H_PC_JUMP, S3_F_NZ] = 1.0
            hidden_layer.weight[S3H_PC_JUMP, S3_HALT] = -1.0
            hidden_layer.bias[S3H_PC_JUMP] = -1.0

            # Readout: pass everything through, then expose the control gates.
            for feature in range(STAGE3_IN):
                readout_layer.weight[feature, feature] = 1.0
            for register_index in range(NUM_REGISTERS):
                readout_layer.weight[S3O_DO_LOADI + register_index, S3H_DO_LOADI + register_index] = 1.0
                readout_layer.weight[S3O_DO_ADD + register_index, S3H_DO_ADD + register_index] = 1.0
                # keep_r = ReLU(1 - do_loadi_r - do_add_r)
                readout_layer.weight[S3O_KEEP + register_index, S3H_DO_LOADI + register_index] = -1.0
                readout_layer.weight[S3O_KEEP + register_index, S3H_DO_ADD + register_index] = -1.0
                readout_layer.bias[S3O_KEEP + register_index] = 1.0
            readout_layer.weight[S3O_PC_STAY, S3H_PC_STAY_RAW] = 1.0
            readout_layer.weight[S3O_PC_STAY, S3H_PC_STAY_HINGE] = -1.0
            readout_layer.weight[S3O_PC_JUMP, S3H_PC_JUMP] = 1.0
            readout_layer.weight[S3O_PC_INC, S3H_PC_STAY_RAW] = -1.0
            readout_layer.weight[S3O_PC_INC, S3H_PC_STAY_HINGE] = 1.0
            readout_layer.weight[S3O_PC_INC, S3H_PC_JUMP] = -1.0
            readout_layer.bias[S3O_PC_INC] = 1.0

    def _install_stage4(self) -> None:
        """Register, program-counter, and halt-flag writeback MUX."""
        hidden_layer: nn.Linear = self.stage4[0]
        readout_layer: nn.Linear = self.stage4[2]
        _zero(hidden_layer)
        _zero(readout_layer)

        with torch.no_grad():
            for feature in range(STAGE3_OUT):
                hidden_layer.weight[feature, feature] = 1.0
            for register_index in range(NUM_REGISTERS):
                for bit_index in range(BIT_WIDTH):
                    keep_row = S4_REG_KEEP + register_index * BIT_WIDTH + bit_index
                    hidden_layer.weight[keep_row, S3O_KEEP + register_index] = 1.0
                    hidden_layer.weight[
                        keep_row, S3_REGISTERS.start + register_index * BIT_WIDTH + bit_index
                    ] = 1.0
                    hidden_layer.bias[keep_row] = -1.0

                    loadi_row = S4_REG_LOADI + register_index * BIT_WIDTH + bit_index
                    hidden_layer.weight[loadi_row, S3O_DO_LOADI + register_index] = 1.0
                    hidden_layer.weight[loadi_row, S3_IMM.start + bit_index] = 1.0
                    hidden_layer.bias[loadi_row] = -1.0

                    add_row = S4_REG_ADD + register_index * BIT_WIDTH + bit_index
                    hidden_layer.weight[add_row, S3O_DO_ADD + register_index] = 1.0
                    hidden_layer.weight[add_row, S3_V_SUM.start + bit_index] = 1.0
                    hidden_layer.bias[add_row] = -1.0

            for slot_index in range(NUM_PROGRAM_SLOTS):
                stay_row = S4_PC_STAY + slot_index
                hidden_layer.weight[stay_row, S3O_PC_STAY] = 1.0
                hidden_layer.weight[stay_row, S3_PC.start + slot_index] = 1.0
                hidden_layer.bias[stay_row] = -1.0

                jump_row = S4_PC_JUMP + slot_index
                hidden_layer.weight[jump_row, S3O_PC_JUMP] = 1.0
                hidden_layer.weight[jump_row, S3_ADDR.start + slot_index] = 1.0
                hidden_layer.bias[jump_row] = -1.0

                inc_row = S4_PC_INC + slot_index
                previous_slot = (slot_index - 1) % NUM_PROGRAM_SLOTS
                hidden_layer.weight[inc_row, S3O_PC_INC] = 1.0
                hidden_layer.weight[inc_row, S3_PC.start + previous_slot] = 1.0
                hidden_layer.bias[inc_row] = -1.0

            for slot_index in range(NUM_PROGRAM_SLOTS):
                readout_layer.weight[slot_index, S4_PC_STAY + slot_index] = 1.0
                readout_layer.weight[slot_index, S4_PC_JUMP + slot_index] = 1.0
                readout_layer.weight[slot_index, S4_PC_INC + slot_index] = 1.0

            for register_index in range(NUM_REGISTERS):
                for bit_index in range(BIT_WIDTH):
                    output_row = 16 + register_index * BIT_WIDTH + bit_index
                    readout_layer.weight[
                        output_row, S4_REG_KEEP + register_index * BIT_WIDTH + bit_index
                    ] = 1.0
                    readout_layer.weight[
                        output_row, S4_REG_LOADI + register_index * BIT_WIDTH + bit_index
                    ] = 1.0
                    readout_layer.weight[
                        output_row, S4_REG_ADD + register_index * BIT_WIDTH + bit_index
                    ] = 1.0

            readout_layer.weight[IDX_HALT, S3O_PC_STAY] = 1.0


class ConstructedRegisterMachine(nn.Module):
    """Closed-loop wrapper: fetch, execute, and roll out the constructed machine.

    When ``use_bit_snap`` is enabled the incoming state is snapped before the
    instruction fetch so that activation noise cannot corrupt the program
    counter used by the 16-way MUX.
    """

    def __init__(self, use_bit_snap: bool = True) -> None:
        super().__init__()
        self.use_bit_snap = use_bit_snap
        self.engine = ConstructedExecutionEngine(use_bit_snap=use_bit_snap)
        self.fetch = InstructionFetchNet()
        self.state_snap = ConstructedBitSnap(STATE_DIM) if use_bit_snap else None

    def step(self, state: torch.Tensor, rom: torch.Tensor) -> torch.Tensor:
        """Advance one clock cycle."""
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if self.state_snap is not None:
            state = self.state_snap(state)
        instruction = self.fetch(state[:, SLICE_PC], rom)
        return self.engine(state, instruction)

    def rollout(
        self,
        initial_state: torch.Tensor,
        rom: torch.Tensor,
        num_steps: int,
        noise_std: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> list[torch.Tensor]:
        """Return ``[s_0, s_1, ..., s_num_steps]`` for a closed-loop rollout."""
        if initial_state.dim() == 1:
            initial_state = initial_state.unsqueeze(0)
        states = [initial_state]
        current = initial_state
        for _ in range(num_steps):
            if noise_std > 0.0:
                noise = torch.randn(
                    current.shape,
                    dtype=current.dtype,
                    device=current.device,
                    generator=generator,
                )
                current = current + noise * noise_std
            current = self.step(current, rom)
            states.append(current)
        return states


def engine_parameter_count(use_bit_snap: bool = True) -> int:
    """Return the total parameter count of the constructed engine."""
    engine = ConstructedExecutionEngine(use_bit_snap=use_bit_snap)
    return sum(parameter.numel() for parameter in engine.parameters())
