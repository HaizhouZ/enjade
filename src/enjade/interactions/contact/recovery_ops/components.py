"""Read-only phase view of mutable plane recovery state."""

from cutlass.cute import Float, Integer
from kCuteDSL.core import GMemReadWrite, KernelComponent
from kCuteDSL.types import F32

from enjade.interactions.contact.recovery_ops.spec import PlanesSpec


class PlaneStateRead(KernelComponent[PlanesSpec]):
    def __init__(self, spec: PlanesSpec, state: GMemReadWrite[F32]) -> None:
        super().__init__(spec, state)
        self._state = state

    def __getitem__(
        self, coord: tuple[int | Integer, int | Integer, int | Integer, int | Integer]
    ) -> float | Float:
        return self._state.load(coord)

    def load(
        self, coord: tuple[int | Integer, int | Integer, int | Integer, int | Integer]
    ) -> float | Float:
        return self._state.load(coord)

    def store(
        self,
        value: float | Float,
        coord: tuple[int | Integer, int | Integer, int | Integer, int | Integer],
    ) -> None:
        self._state.store(value, coord)
