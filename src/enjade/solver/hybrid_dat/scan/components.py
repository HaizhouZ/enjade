"""Single-writer candidate records and atomic allocation across warps."""

from cutlass.cute import Integer
from kCuteDSL.core import GMemReadWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32

from enjade.backend.device.common import warp_increment
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import leading_slice
from enjade.core.fields.spec import Field
from enjade.core.geometry.features.common import element_ptr
from enjade.solver.hybrid_dat.scan.spec import ScanSpec


class ActiveSlots(KernelComponent[ScanSpec]):
    def __init__(self, spec: ScanSpec, counts: Addressable) -> None:
        super().__init__(spec, counts)
        self._counts = counts

    def __getitem__(self, w: int | Integer) -> Integer:
        return cute.arch.atomic_add(element_ptr(self._counts, w), cutlass.Int32(1))


class ScanCounters(KernelComponent[ScanSpec]):
    def __init__(self, spec: ScanSpec, status: Addressable) -> None:
        super().__init__(spec, status)
        self._status = status

    def __getitem__(self, key: tuple[int | Integer, bool]) -> Integer:
        w, warp = key
        if warp:
            return warp_increment(leading_slice(self._status, w), 0)
        return cute.arch.atomic_add(element_ptr(self._status, w, 0), cutlass.Int32(1))

    def __setitem__(self, key: tuple[int | Integer, int], value: Integer) -> None:
        cute.arch.atomic_or(element_ptr(self._status, *key), value)


class ScanRows(KernelComponent[ScanSpec]):
    def __init__(
        self,
        spec: ScanSpec,
        status: GMemReadWrite[I32],
        count: GMemReadWrite[I32],
        records: Addressable,
    ) -> None:
        super().__init__(spec, status, count, records)
        self._status = status
        self._count = count
        self._records = records

    @cute.jit
    def reserve(self, w: int | Integer) -> Integer:
        return self._status.load((w, False))

    @cute.jit
    def reserve_warp(self, w: int | Integer) -> Integer:
        return self._status.load((w, True))

    @cute.jit
    def flag(self, w: int | Integer, value: Integer) -> None:
        self._status.store(value, (w, 2))

    @cute.jit
    def activate(self, w: int | Integer) -> Integer:
        return self._count.load(w)

    @cute.jit
    def publish(self, w: int | Integer, count: Integer) -> None:
        cute.arch.atomic_max(
            element_ptr(self._records, w, Field.candidate_count), count
        )

    @cute.jit
    def record(
        self, w: int | Integer, index: int | Integer, value: int | Integer
    ) -> None:
        self._records[w, index] = value
