"""Exact ReLU constructions of digital logic primitives.

Every module here stores its behaviour in ``nn.Linear`` parameters so that the
same architecture can be used either as a frozen hand-built circuit or as a
trainable network. All tensors are ``torch.float32``.
"""

from __future__ import annotations

import torch
from torch import nn

from tiny_computer.config import SNAP_HIGH, SNAP_LOW


def _freeze(module: nn.Module) -> nn.Module:
    """Disable gradient tracking on every parameter of ``module``."""
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class ConstructedBitSnap(nn.Module):
    """Two-hinge digital restorer ``ReLU(2x - 0.5) - ReLU(2x - 1.5)``.

    Values in ``(-inf, 0.25]`` map to exactly ``0.0`` and values in
    ``[0.75, +inf)`` map to exactly ``1.0``. Values in between are mapped
    linearly, which is the only region where the restorer is not a hard snap.

    Shapes:
        input:  ``(batch_size, num_features)``
        output: ``(batch_size, num_features)``
    """

    def __init__(self, num_features: int, requires_grad: bool = False) -> None:
        super().__init__()
        self.num_features = num_features
        self.expand = nn.Linear(num_features, 2 * num_features)
        self.contract = nn.Linear(2 * num_features, num_features)
        self.activation = nn.ReLU()
        self._install_weights()
        if not requires_grad:
            _freeze(self)

    def _install_weights(self) -> None:
        """Write the exact hinge weights into the two linear layers."""
        num_features = self.num_features
        with torch.no_grad():
            self.expand.weight.zero_()
            self.expand.bias.zero_()
            self.contract.weight.zero_()
            self.contract.bias.zero_()
            for feature in range(num_features):
                # First hinge: ReLU(2x - 0.5)
                self.expand.weight[feature, feature] = 2.0
                self.expand.bias[feature] = -SNAP_LOW * 2.0
                # Second hinge: ReLU(2x - 1.5)
                self.expand.weight[num_features + feature, feature] = 2.0
                self.expand.bias[num_features + feature] = -SNAP_HIGH * 2.0
                # Readout: +1 for the first hinge, -1 for the second hinge.
                self.contract.weight[feature, feature] = 1.0
                self.contract.weight[feature, num_features + feature] = -1.0

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Snap each feature towards the nearest exact bit."""
        return self.contract(self.activation(self.expand(inputs)))


class ConstructedLogicGates(nn.Module):
    """Exact NOT/AND/OR/XOR built from three ReLU hidden units.

    Hidden units for inputs ``(a, b)``:
        ``h0 = ReLU(1 - a)``
        ``h1 = ReLU(a + b)``
        ``h2 = ReLU(a + b - 1)``

    Readout:
        ``NOT(a) = h0``
        ``AND(a, b) = h2``
        ``OR(a, b) = h1 - h2``
        ``XOR(a, b) = h1 - 2 * h2``

    Shapes:
        input:  ``(batch_size, 2)``
        output: ``(batch_size, 4)`` ordered ``[NOT, AND, OR, XOR]``
    """

    def __init__(self, requires_grad: bool = False) -> None:
        super().__init__()
        self.hidden = nn.Linear(2, 3)
        self.activation = nn.ReLU()
        self.readout = nn.Linear(3, 4)
        self._install_weights()
        if not requires_grad:
            _freeze(self)

    def _install_weights(self) -> None:
        """Write the exact gate weights."""
        with torch.no_grad():
            self.hidden.weight.copy_(
                torch.tensor(
                    [
                        [-1.0, 0.0],
                        [1.0, 1.0],
                        [1.0, 1.0],
                    ],
                    dtype=torch.float32,
                )
            )
            self.hidden.bias.copy_(
                torch.tensor([1.0, 0.0, -1.0], dtype=torch.float32)
            )
            self.readout.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 1.0, -1.0],
                        [0.0, 1.0, -2.0],
                    ],
                    dtype=torch.float32,
                )
            )
            self.readout.bias.zero_()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return ``[NOT(a), AND(a, b), OR(a, b), XOR(a, b)]``."""
        return self.readout(self.activation(self.hidden(inputs)))


class TrainableLogicGates(nn.Module):
    """Same architecture as :class:`ConstructedLogicGates`, random init.

    Shapes:
        input:  ``(batch_size, 2)``
        output: ``(batch_size, 4)`` ordered ``[NOT, AND, OR, XOR]``
    """

    def __init__(self, seed: int | None = None) -> None:
        super().__init__()
        self.hidden = nn.Linear(2, 3)
        self.activation = nn.ReLU()
        self.readout = nn.Linear(3, 4)
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                for parameter in self.parameters():
                    parameter.copy_(
                        torch.empty_like(parameter).uniform_(
                            -1.0, 1.0, generator=generator
                        )
                    )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the four gate outputs for the given input pairs."""
        return self.readout(self.activation(self.hidden(inputs)))
