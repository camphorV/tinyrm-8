"""Exact ReLU constructions of a full adder and n-bit ripple-carry adders.

Two equivalent architectures are provided:

* :class:`ConstructedRippleCarryAdder` - a modular ``nn.ModuleList`` of
  identical full-adder cells, one per bit position.
* :class:`ConstructedSequentialRippleAdder` - a flat homogeneous
  ``nn.Sequential`` of ``2 * bit_width`` layers that carries every untouched
  bit forward through identity rows. Because all bits are non-negative,
  ``ReLU(z) = z`` on those rows, so the flat network is exactly equivalent.

Both are compared against randomly initialised networks with identical
parameter shapes.
"""

from __future__ import annotations

import torch
from torch import nn

from tiny_computer.config import BIT_WIDTH


def _freeze(module: nn.Module) -> nn.Module:
    """Disable gradient tracking on every parameter of ``module``."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class ConstructedFullAdderCell(nn.Module):
    """One exact 1-bit full adder expressed as ``Linear(3, 3) -> ReLU -> Linear(3, 2)``.

    Hidden units for ``s = a + b + c_in``:
        ``h0 = ReLU(s)``, ``h1 = ReLU(s - 1)``, ``h2 = ReLU(s - 2)``

    Readout:
        ``sum = h0 - 2 * h1 + 2 * h2``
        ``carry_out = h1 - h2``

    Shapes:
        input:  ``(batch_size, 3)`` ordered ``(a, b, c_in)``
        output: ``(batch_size, 2)`` ordered ``(sum, carry_out)``
    """

    def __init__(self, requires_grad: bool = False) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, 3)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(3, 2)
        self._install_weights()
        if not requires_grad:
            _freeze(self)

    def _install_weights(self) -> None:
        """Write the exact full-adder weights."""
        with torch.no_grad():
            self.fc1.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0],
                    ],
                    dtype=torch.float32,
                )
            )
            self.fc1.bias.copy_(
                torch.tensor([0.0, -1.0, -2.0], dtype=torch.float32)
            )
            self.fc2.weight.copy_(
                torch.tensor(
                    [
                        [1.0, -2.0, 2.0],
                        [0.0, 1.0, -1.0],
                    ],
                    dtype=torch.float32,
                )
            )
            self.fc2.bias.zero_()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ``(sum, carry_out)`` for ``(a, b, c_in)`` rows."""
        return self.fc2(self.activation(self.fc1(inputs)))


class ConstructedRippleCarryAdder(nn.Module):
    """Exact n-bit ripple-carry adder built from modular full-adder cells.

    Shapes:
        ``a_bits``: ``(batch_size, bit_width)`` LSB first
        ``b_bits``: ``(batch_size, bit_width)`` LSB first
        returns ``(sum_bits, carry_out)`` with shapes
        ``(batch_size, bit_width)`` and ``(batch_size, 1)``
    """

    def __init__(
        self,
        bit_width: int = BIT_WIDTH,
        share_stages: bool = False,
        requires_grad: bool = False,
    ) -> None:
        super().__init__()
        self.bit_width = bit_width
        self.share_stages = share_stages
        if share_stages:
            self.shared_cell = ConstructedFullAdderCell(requires_grad=requires_grad)
            self.cells = None
        else:
            self.shared_cell = None
            self.cells = nn.ModuleList(
                [
                    ConstructedFullAdderCell(requires_grad=requires_grad)
                    for _ in range(bit_width)
                ]
            )

    def cell_at(self, bit_index: int) -> ConstructedFullAdderCell:
        """Return the full-adder cell used for ``bit_index``."""
        if self.share_stages:
            assert self.shared_cell is not None
            return self.shared_cell
        assert self.cells is not None
        return self.cells[bit_index]

    def forward(
        self, a_bits: torch.Tensor, b_bits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add two LSB-first bit vectors and return ``(sum_bits, carry_out)``."""
        batch_size = a_bits.shape[0]
        carry = torch.zeros(batch_size, 1, dtype=a_bits.dtype, device=a_bits.device)
        sum_columns: list[torch.Tensor] = []
        for bit_index in range(self.bit_width):
            cell_input = torch.cat(
                [a_bits[:, bit_index : bit_index + 1], b_bits[:, bit_index : bit_index + 1], carry],
                dim=1,
            )
            cell_output = self.cell_at(bit_index)(cell_input)
            sum_columns.append(cell_output[:, 0:1])
            carry = cell_output[:, 1:2]
        sum_bits = torch.cat(sum_columns, dim=1)
        return sum_bits, carry


class ConstructedSequentialRippleAdder(nn.Module):
    """Exact n-bit adder as a flat ``nn.Sequential`` of ``2 * bit_width`` layers.

    The working vector has dimension ``3 * bit_width + 4``:

    * ``[0, n)``            - ``a`` bits, passed through unchanged
    * ``[n, 2n)``           - ``b`` bits, passed through unchanged
    * ``[2n, 3n)``          - accumulated sum bits
    * ``[3n]``              - running carry
    * ``[3n + 1, 3n + 4)``  - scratch units ``h0, h1, h2`` for the active stage

    Even layers compute the three ReLU hinge units for the current bit; odd
    layers read them out into the sum bit and the next carry.

    Shapes:
        ``a_bits``: ``(batch_size, bit_width)`` LSB first
        ``b_bits``: ``(batch_size, bit_width)`` LSB first
        returns ``(sum_bits, carry_out)`` with shapes
        ``(batch_size, bit_width)`` and ``(batch_size, 1)``
    """

    def __init__(self, bit_width: int = BIT_WIDTH, requires_grad: bool = False) -> None:
        super().__init__()
        self.bit_width = bit_width
        self.working_dim = 3 * bit_width + 4
        self.index_a = 0
        self.index_b = bit_width
        self.index_sum = 2 * bit_width
        self.index_carry = 3 * bit_width
        self.index_hidden = 3 * bit_width + 1
        layers: list[nn.Module] = []
        for bit_index in range(bit_width):
            layers.append(self._make_hidden_layer(bit_index))
            layers.append(self._make_readout_layer(bit_index))
        self.layers = nn.Sequential(*layers)
        if not requires_grad:
            _freeze(self)

    def _identity_layer(self) -> nn.Linear:
        """Return a linear layer that reproduces its input exactly."""
        layer = nn.Linear(self.working_dim, self.working_dim)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(self.working_dim, dtype=torch.float32))
            layer.bias.zero_()
        return layer

    def _make_hidden_layer(self, bit_index: int) -> nn.Module:
        """Build the layer that computes ``h0, h1, h2`` for ``bit_index``."""
        layer = self._identity_layer()
        with torch.no_grad():
            for hinge_index, hinge_bias in enumerate((0.0, -1.0, -2.0)):
                row = self.index_hidden + hinge_index
                layer.weight[row].zero_()
                layer.weight[row, self.index_a + bit_index] = 1.0
                layer.weight[row, self.index_b + bit_index] = 1.0
                layer.weight[row, self.index_carry] = 1.0
                layer.bias[row] = hinge_bias
        return nn.Sequential(layer, nn.ReLU())

    def _make_readout_layer(self, bit_index: int) -> nn.Module:
        """Build the layer that writes ``sum_bit`` and the next carry."""
        layer = self._identity_layer()
        with torch.no_grad():
            sum_row = self.index_sum + bit_index
            layer.weight[sum_row].zero_()
            layer.weight[sum_row, self.index_hidden] = 1.0
            layer.weight[sum_row, self.index_hidden + 1] = -2.0
            layer.weight[sum_row, self.index_hidden + 2] = 2.0
            layer.bias[sum_row] = 0.0

            layer.weight[self.index_carry].zero_()
            layer.weight[self.index_carry, self.index_hidden + 1] = 1.0
            layer.weight[self.index_carry, self.index_hidden + 2] = -1.0
            layer.bias[self.index_carry] = 0.0
        return nn.Sequential(layer, nn.ReLU())

    def forward(
        self, a_bits: torch.Tensor, b_bits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add two LSB-first bit vectors and return ``(sum_bits, carry_out)``."""
        batch_size = a_bits.shape[0]
        working = torch.zeros(
            batch_size, self.working_dim, dtype=a_bits.dtype, device=a_bits.device
        )
        working[:, self.index_a : self.index_a + self.bit_width] = a_bits
        working[:, self.index_b : self.index_b + self.bit_width] = b_bits
        output = self.layers(working)
        sum_bits = output[:, self.index_sum : self.index_sum + self.bit_width]
        carry_out = output[:, self.index_carry : self.index_carry + 1]
        return sum_bits, carry_out


class TrainableRippleCarryAdder(nn.Module):
    """Randomly initialised twin of :class:`ConstructedRippleCarryAdder`.

    Identical layer shapes and parameter count; only the values differ.
    """

    def __init__(
        self,
        bit_width: int = BIT_WIDTH,
        share_stages: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.bit_width = bit_width
        self.share_stages = share_stages
        if share_stages:
            self.shared_cell = ConstructedFullAdderCell(requires_grad=True)
            self.cells = None
            cells = [self.shared_cell]
        else:
            self.shared_cell = None
            self.cells = nn.ModuleList(
                [ConstructedFullAdderCell(requires_grad=True) for _ in range(bit_width)]
            )
            cells = list(self.cells)
        self._randomize(cells, seed)

    def _randomize(self, cells: list[nn.Module], seed: int | None) -> None:
        """Overwrite the constructed weights with fan-in scaled random values.

        A plain ``U(-1, 1)`` initialisation explodes through sixteen stacked
        layers, so the baseline uses the standard PyTorch fan-in bound. This
        keeps the comparison fair: the architecture and parameter count are
        unchanged, only the starting point is sane.
        """
        generator = None
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for cell in cells:
                for module in cell.modules():
                    if not isinstance(module, nn.Linear):
                        continue
                    bound = 1.0 / max(module.weight.shape[1], 1) ** 0.5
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

    def cell_at(self, bit_index: int) -> ConstructedFullAdderCell:
        """Return the full-adder cell used for ``bit_index``."""
        if self.share_stages:
            assert self.shared_cell is not None
            return self.shared_cell
        assert self.cells is not None
        return self.cells[bit_index]

    def forward(
        self, a_bits: torch.Tensor, b_bits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add two LSB-first bit vectors and return ``(sum_bits, carry_out)``."""
        batch_size = a_bits.shape[0]
        carry = torch.zeros(batch_size, 1, dtype=a_bits.dtype, device=a_bits.device)
        sum_columns: list[torch.Tensor] = []
        for bit_index in range(self.bit_width):
            cell_input = torch.cat(
                [a_bits[:, bit_index : bit_index + 1], b_bits[:, bit_index : bit_index + 1], carry],
                dim=1,
            )
            cell_output = self.cell_at(bit_index)(cell_input)
            sum_columns.append(cell_output[:, 0:1])
            carry = cell_output[:, 1:2]
        sum_bits = torch.cat(sum_columns, dim=1)
        return sum_bits, carry

    def load_constructed_weights(
        self, constructed: ConstructedRippleCarryAdder
    ) -> None:
        """Copy the exact constructed weights into this trainable module."""
        self.load_state_dict(constructed.state_dict())

    def load_perturbed_constructed_weights(
        self,
        constructed: ConstructedRippleCarryAdder,
        noise_std: float,
        generator: torch.Generator,
    ) -> None:
        """Copy constructed weights and add Gaussian noise to every tensor."""
        self.load_state_dict(constructed.state_dict())
        with torch.no_grad():
            for parameter in self.parameters():
                noise = torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
                parameter.add_(noise * noise_std)


class WideTrainableFullAdderCell(nn.Module):
    """Overparameterised full-adder cell with a configurable hidden width.

    The exact construction needs three hidden units (``ReLU(s)``,
    ``ReLU(s - 1)``, ``ReLU(s - 2)``). Randomly initialised cells with exactly
    three units frequently suffer dying ReLUs or settle into the ``0.130510``
    local minimum. This cell multiplies the hidden width by ``hidden_multiplier``
    so the effect of overparameterisation can be measured directly.

    Shapes:
        input:  ``(batch_size, 3)`` ordered ``(a, b, c_in)``
        output: ``(batch_size, 2)`` ordered ``(sum, carry_out)``
    """

    def __init__(self, hidden_multiplier: int = 1, seed: int | None = None) -> None:
        super().__init__()
        if hidden_multiplier < 1:
            raise ValueError("hidden_multiplier must be at least 1")
        self.hidden_multiplier = hidden_multiplier
        self.hidden_dim = 3 * hidden_multiplier
        self.fc1 = nn.Linear(3, self.hidden_dim)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(self.hidden_dim, 2)
        self._randomize(seed)

    def _randomize(self, seed: int | None) -> None:
        """Fan-in scaled uniform initialisation."""
        generator = None
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for module in (self.fc1, self.fc2):
                bound = 1.0 / max(module.weight.shape[1], 1) ** 0.5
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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ``(sum, carry_out)`` for ``(a, b, c_in)`` rows."""
        return self.fc2(self.activation(self.fc1(inputs)))


class WideTrainableRippleCarryAdder(nn.Module):
    """Ripple-carry adder built from overparameterised full-adder cells.

    Same ``forward`` contract as :class:`TrainableRippleCarryAdder`, so the two
    are interchangeable in the evaluation harness.

    Shapes:
        ``a_bits``: ``(batch_size, bit_width)`` LSB first
        ``b_bits``: ``(batch_size, bit_width)`` LSB first
        returns ``(sum_bits, carry_out)`` with shapes
        ``(batch_size, bit_width)`` and ``(batch_size, 1)``
    """

    def __init__(
        self,
        bit_width: int = BIT_WIDTH,
        hidden_multiplier: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if hidden_multiplier < 1:
            raise ValueError("hidden_multiplier must be at least 1")
        self.bit_width = bit_width
        self.hidden_multiplier = hidden_multiplier
        self.hidden_dim = 3 * hidden_multiplier
        self.cells = nn.ModuleList(
            [
                WideTrainableFullAdderCell(
                    hidden_multiplier=hidden_multiplier,
                    seed=None if seed is None else seed + bit_index,
                )
                for bit_index in range(bit_width)
            ]
        )

    def cell_at(self, bit_index: int) -> WideTrainableFullAdderCell:
        """Return the full-adder cell used for ``bit_index``."""
        return self.cells[bit_index]

    def forward(
        self, a_bits: torch.Tensor, b_bits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add two LSB-first bit vectors and return ``(sum_bits, carry_out)``."""
        batch_size = a_bits.shape[0]
        carry = torch.zeros(batch_size, 1, dtype=a_bits.dtype, device=a_bits.device)
        sum_columns: list[torch.Tensor] = []
        for bit_index in range(self.bit_width):
            cell_input = torch.cat(
                [
                    a_bits[:, bit_index : bit_index + 1],
                    b_bits[:, bit_index : bit_index + 1],
                    carry,
                ],
                dim=1,
            )
            cell_output = self.cell_at(bit_index)(cell_input)
            sum_columns.append(cell_output[:, 0:1])
            carry = cell_output[:, 1:2]
        sum_bits = torch.cat(sum_columns, dim=1)
        return sum_bits, carry


class TrainableSequentialRippleAdder(nn.Module):
    """Randomly initialised twin of :class:`ConstructedSequentialRippleAdder`."""

    def __init__(
        self, bit_width: int = BIT_WIDTH, seed: int | None = None
    ) -> None:
        super().__init__()
        self.bit_width = bit_width
        self.working_dim = 3 * bit_width + 4
        self.index_a = 0
        self.index_b = bit_width
        self.index_sum = 2 * bit_width
        self.index_carry = 3 * bit_width
        self.index_hidden = 3 * bit_width + 1
        layers: list[nn.Module] = []
        for _ in range(bit_width):
            layers.append(
                nn.Sequential(
                    nn.Linear(self.working_dim, self.working_dim), nn.ReLU()
                )
            )
            layers.append(
                nn.Sequential(
                    nn.Linear(self.working_dim, self.working_dim), nn.ReLU()
                )
            )
        self.layers = nn.Sequential(*layers)
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for module in self.modules():
                    if not isinstance(module, nn.Linear):
                        continue
                    bound = 1.0 / max(module.weight.shape[1], 1) ** 0.5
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

    def forward(
        self, a_bits: torch.Tensor, b_bits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add two LSB-first bit vectors and return ``(sum_bits, carry_out)``."""
        batch_size = a_bits.shape[0]
        working = torch.zeros(
            batch_size, self.working_dim, dtype=a_bits.dtype, device=a_bits.device
        )
        working[:, self.index_a : self.index_a + self.bit_width] = a_bits
        working[:, self.index_b : self.index_b + self.bit_width] = b_bits
        output = self.layers(working)
        sum_bits = output[:, self.index_sum : self.index_sum + self.bit_width]
        carry_out = output[:, self.index_carry : self.index_carry + 1]
        return sum_bits, carry_out

    def load_constructed_weights(
        self, constructed: ConstructedSequentialRippleAdder
    ) -> None:
        """Copy the exact constructed weights into this trainable module."""
        self.load_state_dict(constructed.state_dict())

    def load_perturbed_constructed_weights(
        self,
        constructed: ConstructedSequentialRippleAdder,
        noise_std: float,
        generator: torch.Generator,
    ) -> None:
        """Copy constructed weights and add Gaussian noise to every tensor."""
        self.load_state_dict(constructed.state_dict())
        with torch.no_grad():
            for parameter in self.parameters():
                noise = torch.randn(
                    parameter.shape,
                    dtype=parameter.dtype,
                    device=parameter.device,
                    generator=generator,
                )
                parameter.add_(noise * noise_std)
