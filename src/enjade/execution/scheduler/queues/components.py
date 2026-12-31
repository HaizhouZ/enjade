"""Atomic access to the page allocator and the queue audit table."""

from cutlass.cute import Int32, Int64, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.execution.scheduler.queues.spec import QueueSpec


class PageCounters(KernelComponent[QueueSpec]):
    """Reserve a consecutive range, then publish the high-water mark."""

    def __init__(self, spec: QueueSpec, ptr: Pointer) -> None:
        super().__init__(spec, ptr)
        self._ptr = ptr

    def __getitem__(self, request: tuple[Int32, Int32]) -> Int32:
        capacity, count = request
        start = capacity - cute.arch.atomic_add(self._ptr, -count)
        cute.arch.atomic_max(self._ptr + 1, start + count)
        return start

    def __setitem__(self, index: int, value: Int32) -> None:
        assert index == 2
        cute.make_tensor(self._ptr, cute.make_layout((3,)))[index] = value


class AuditSlots(KernelComponent[QueueSpec]):
    """Return the previous slot value while atomically testing a queue claim."""

    def __init__(self, spec: QueueSpec, ptr: Pointer) -> None:
        super().__init__(spec, ptr)
        self._ptr = ptr

    def __getitem__(self, claim: tuple[int | Integer, Int64, Int64]) -> Int64:
        index, expected, value = claim
        return cute.arch.atomic_cas(self._ptr + index, cmp=expected, val=value)
