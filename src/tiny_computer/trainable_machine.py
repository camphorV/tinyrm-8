"""Trainable twin of the constructed TinyRM-8 execution engine.

The module structure, layer dimensions, and parameter shapes are identical to
:class:`tiny_computer.constructed_machine.ConstructedExecutionEngine`, so a
constructed ``state_dict`` can be loaded directly and the two models can be
compared parameter for parameter.
"""

from __future__ import annotations

import torch
from torch import nn

from tiny_computer.constructed_machine import (
    ConstructedExecutionEngine,
    InstructionFetchNet,
    _EngineBase,
)


class TrainableRegisterMachine(_EngineBase):
    """Same architecture as the constructed engine, with trainable parameters."""

    def __init__(self, use_bit_snap: bool = True) -> None:
        super().__init__(use_bit_snap=use_bit_snap)
        for parameter in self.parameters():
            parameter.requires_grad_(True)

    # -- initialisation strategies -----------------------------------------

    def init_random(self, seed: int) -> None:
        """Kaiming-uniform initialisation for every linear layer."""
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    fan_in = module.weight.shape[1]
                    bound = 1.0 / max(fan_in, 1) ** 0.5
                    module.weight.copy_(
                        torch.empty_like(module.weight).uniform_(
                            -bound, bound, generator=generator
                        )
                    )
                    module.bias.copy_(
                        torch.empty_like(module.bias).uniform_(
                            -bound, bound, generator=generator
                        )
                    )

    def init_from_constructed(self, constructed_model: ConstructedExecutionEngine) -> None:
        """Copy the exact constructed weights."""
        self.load_state_dict(constructed_model.state_dict())

    def init_from_perturbed_constructed(
        self,
        constructed_model: ConstructedExecutionEngine,
        noise_std: float,
        seed: int,
    ) -> None:
        """Copy constructed weights and add i.i.d. Gaussian noise to each tensor."""
        self.load_state_dict(constructed_model.state_dict())
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in self.parameters():
                noise = torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
                parameter.add_(noise * noise_std)

    def parameter_distance(self, other: nn.Module) -> float:
        """Return the L2 distance between this model's weights and ``other``'s."""
        total = 0.0
        with torch.no_grad():
            for own_parameter, other_parameter in zip(
                self.parameters(), other.parameters(), strict=True
            ):
                difference = own_parameter.detach() - other_parameter.detach()
                total += float(torch.sum(difference * difference).item())
        return total**0.5

    # -- hybrid neuro-symbolic initialisation -------------------------------

    def _stage2_modules(self) -> list[nn.Module]:
        """Return the submodules that make up the Stage 2 ALU."""
        return [self.stage2_adder, self.stage2_nonzero]

    def _stage2_parameters(self) -> list[nn.Parameter]:
        """Return every parameter belonging to the Stage 2 ALU."""
        parameters: list[nn.Parameter] = []
        for module in self._stage2_modules():
            parameters.extend(module.parameters())
        return parameters

    def _control_parameters(self) -> list[nn.Parameter]:
        """Return every trainable-path parameter outside the Stage 2 ALU.

        The bit-snap restorer is excluded: it is part of the exact construction
        and is frozen alongside Stage 2 in the frozen-ALU hybrid.
        """
        stage2_ids = {id(parameter) for parameter in self._stage2_parameters()}
        snap_ids: set[int] = set()
        if self.bit_snap is not None:
            snap_ids = {id(parameter) for parameter in self.bit_snap.parameters()}
        return [
            parameter
            for parameter in self.parameters()
            if id(parameter) not in stage2_ids and id(parameter) not in snap_ids
        ]

    def _randomize_parameters(
        self, parameters: list[nn.Parameter], seed: int
    ) -> None:
        """Fan-in scaled uniform initialisation for a specific parameter list."""
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in parameters:
                if parameter.dim() < 2:
                    bound = 1.0 / max(parameter.shape[0], 1) ** 0.5
                else:
                    bound = 1.0 / max(parameter.shape[1], 1) ** 0.5
                parameter.copy_(
                    torch.empty_like(parameter).uniform_(
                        -bound, bound, generator=generator
                    )
                )

    def init_hybrid_frozen_alu(
        self, constructed_model: ConstructedExecutionEngine, seed: int = 42
    ) -> None:
        """Freeze the exact Stage 2 ALU; train Stages 1, 3, and 4.

        This isolates the question "can gradient descent learn the control
        logic when the arithmetic is already exact?".
        """
        self.init_random(seed=seed)
        constructed_state = constructed_model.state_dict()
        own_state = self.state_dict()
        stage2_prefixes = ("stage2_adder.", "stage2_nonzero.")
        for key, tensor in constructed_state.items():
            if key.startswith(stage2_prefixes) and key in own_state:
                own_state[key] = tensor.detach().clone()
        if self.bit_snap is not None and constructed_model.bit_snap is not None:
            for key, tensor in constructed_state.items():
                if key.startswith("bit_snap.") and key in own_state:
                    own_state[key] = tensor.detach().clone()
        self.load_state_dict(own_state)

        for parameter in self._stage2_parameters():
            parameter.requires_grad_(False)
        if self.bit_snap is not None:
            for parameter in self.bit_snap.parameters():
                parameter.requires_grad_(False)
        for parameter in self._control_parameters():
            parameter.requires_grad_(True)
    def init_hybrid_frozen_control(
        self, constructed_model: ConstructedExecutionEngine, seed: int = 42
    ) -> None:
        """Freeze the exact control path; train only the Stage 2 ALU.

        This isolates the question "can gradient descent learn the arithmetic
        when the control logic is already exact?".
        """
        self.init_from_constructed(constructed_model)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        stage2_parameters = self._stage2_parameters()
        self._randomize_parameters(stage2_parameters, seed=seed)
        for parameter in stage2_parameters:
            parameter.requires_grad_(True)


class TrainableRegisterMachineRunner(nn.Module):
    """Closed-loop wrapper around :class:`TrainableRegisterMachine`.

    Mirrors :class:`tiny_computer.constructed_machine.ConstructedRegisterMachine`
    so both can be rolled out with the same code path.
    """

    def __init__(self, use_bit_snap: bool = True) -> None:
        super().__init__()
        self.use_bit_snap = use_bit_snap
        self.engine = TrainableRegisterMachine(use_bit_snap=use_bit_snap)
        self.fetch = InstructionFetchNet()

    def step(self, state: torch.Tensor, rom: torch.Tensor) -> torch.Tensor:
        """Advance one clock cycle."""
        if state.dim() == 1:
            state = state.unsqueeze(0)
        instruction = self.fetch(state[:, 0:16], rom)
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
