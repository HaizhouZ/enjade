"""Material-owned frame views. The host registry never points back to a World."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from enjade.backend.runtime import Tensor


class DomainKind(str, Enum):
    RIGID = "rigid"
    FEM = "fem"
    MPM = "mpm"
    FLUID = "fluid"


@dataclass(frozen=True, slots=True)
class MotionSamples:
    """Borrowed views at the committed frame time and the immutable reset origin."""

    positions: Tensor
    velocities: Tensor
    origin: Tensor

    def __post_init__(self) -> None:
        if (
            self.positions.shape != self.velocities.shape
            or self.positions.shape != self.origin.shape
            or self.positions.shape[1:] != (3,)
        ):
            raise ValueError("Inconsistent material motion layout")


class Generation:
    """Identity of published bindings. Borrowers keep only a weak token."""
