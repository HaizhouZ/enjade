"""Monotone propagation to ancestors shared by concurrent leaf workers."""

from cutlass.cute import Integer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.geometry.features.common import element_ptr
from enjade.solver.hybrid_dat.refit.spec import GrowthSpec


class AncestorUpdates(KernelComponent[GrowthSpec]):
    def __init__(
        self, spec: GrowthSpec, boxes: Addressable, dirty: Addressable
    ) -> None:
        super().__init__(spec, boxes, dirty)
        self._boxes = boxes
        self._dirty = dirty

    @cute.jit
    def propagate(
        self,
        world: Integer,
        node: Integer,
        offset: Integer,
        outside: int | Integer,
        lo: CuteTensorLike,
        hi: CuteTensorLike,
    ) -> None:
        cute.arch.atomic_or(
            element_ptr(self._dirty, world, offset + node), cutlass.Int32(1)
        )
        if outside != 0:
            for k in cutlass.range_constexpr(3):
                # Negative IEEE floats are ordered by reversed unsigned bits.
                a = element_ptr(self._boxes, world, node, 0, k)
                b = element_ptr(self._boxes, world, node, 1, k)
                low = lo[k].bitcast(cutlass.Int32)
                high = hi[k].bitcast(cutlass.Int32)
                if low >= 0:
                    cute.arch.atomic_min(cute.recast_ptr(a, dtype=cutlass.Int32), low)
                else:
                    cute.arch.atomic_max(
                        cute.recast_ptr(a, dtype=cutlass.Uint32),
                        low.bitcast(cutlass.Uint32),
                    )
                if high >= 0:
                    cute.arch.atomic_max(cute.recast_ptr(b, dtype=cutlass.Int32), high)
                else:
                    cute.arch.atomic_min(
                        cute.recast_ptr(b, dtype=cutlass.Uint32),
                        high.bitcast(cutlass.Uint32),
                    )
