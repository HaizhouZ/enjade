"""Side and opponent classification for incident contact rows."""

from cutlass.cute import Boolean, Float, Int32, Integer
from kCuteDSL.core import GMemRead, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.core.fields.spec import Field
from enjade.interactions.contact.area_weights.spec import AreaSpec


class AreaGeometry(KernelComponent[AreaSpec]):
    def __init__(
        self,
        spec: AreaSpec,
        ids: GMemRead[I32],
        weights: GMemRead[F32],
        state: GMemRead[F32],
        integers: GMemRead[I32],
    ) -> None:
        super().__init__(spec, ids, weights, state, integers)
        self._ids, self._weights, self._state, self._integers = (
            ids,
            weights,
            state,
            integers,
        )

    @cute.jit
    def side(
        self,
        normal: CuteTensorLike,
        world: int | Integer,
        slot: int | Integer,
        weight: float | Float,
    ) -> bool | Boolean:
        projection = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            projection += normal[k] * self._state.load((world, slot, 4 + k))
        return projection * weight >= 0

    @cute.jit
    def opponent(
        self, world: int | Integer, slot: int | Integer, corner: int | Integer
    ) -> Int32:
        component = cutlass.Int32(-1)
        for j in cutlass.range_constexpr(4):
            v = cutlass.Int32(self._ids.load((world, j, slot)))
            if (
                v >= 0
                and cutlass.Float32(self._weights.load((world, j, slot)))
                * cutlass.Float32(self._weights.load((world, corner, slot)))
                < 0
            ):
                component = cutlass.Int32(
                    self._integers.load(
                        (
                            world,
                            cutlass.Int32(
                                self._integers.load((0, Field.contact_component))
                            )
                            + v,
                        )
                    )
                )
        return component
