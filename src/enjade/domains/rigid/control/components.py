"""Atomic publication of per-world joint control errors."""

from cutlass.cute import Pointer
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute
from kCuteDSL.types import IndexLike


class ControlStatus[S: KernelSpec](KernelComponent[S]):
    def __init__(
        self,
        spec: S,
        address: Pointer,
        world_stride: IndexLike,
        column_stride: IndexLike,
    ) -> None:
        super().__init__(spec, address, world_stride, column_stride)
        self._address = address
        self._world_stride = world_stride
        self._column_stride = column_stride

    def __setitem__(self, world: IndexLike, value: IndexLike) -> None:
        cute.arch.atomic_or(
            self._address + self._world_stride * world + self._column_stride * 2, value
        )
