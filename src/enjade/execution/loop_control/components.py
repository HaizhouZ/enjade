"""Accumulate failing worlds in the shared frame status."""

from cutlass.cute import Int32, Int64, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.execution.loop_control.spec import LatchSpec


class FrameStatus(KernelComponent[LatchSpec]):
    def __init__(self, spec: LatchSpec, ptr: Pointer, stride: Int64) -> None:
        super().__init__(spec, ptr, stride)
        self._ptr = ptr
        self._stride = stride

    def __getitem__(self, index: int) -> Int32:
        assert index == 1
        return cute.make_tensor(
            self._ptr, cute.make_layout((4,), stride=(self._stride,))
        )[index]

    def __setitem__(self, index: int, value: Int32) -> None:
        assert index in (2, 3)
        if index == 2:
            cute.arch.atomic_or(self._ptr + 2 * self._stride, value)
        else:
            cute.arch.atomic_max(self._ptr + 3 * self._stride, value)
