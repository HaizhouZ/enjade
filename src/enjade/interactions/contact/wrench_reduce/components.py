"""Accumulate force and moment about a body's origin."""

from cutlass.cute import Integer
from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.interactions.contact.wrench_reduce.spec import WrenchSpec


class WrenchAccumulator(KernelComponent[WrenchSpec]):
    def __init__(
        self, spec: WrenchSpec, positions: GMemRead[F32], origins: GMemRead[F32]
    ) -> None:
        super().__init__(spec, positions, origins)
        self._positions = positions
        self._origins = origins

    @cute.jit
    def add(
        self,
        total: CuteTensorLike,
        body: int | Integer,
        vertex: int | Integer,
        force: CuteTensorLike,
    ) -> None:
        for k in cutlass.range_constexpr(3):
            a, b = (k + 1) % 3, (k + 2) % 3
            total[k] += force[k]
            total[3 + k] += (
                self._positions.load((vertex, a)) - self._origins.load((body, a))
            ) * force[b] - (
                self._positions.load((vertex, b)) - self._origins.load((body, b))
            ) * force[a]
