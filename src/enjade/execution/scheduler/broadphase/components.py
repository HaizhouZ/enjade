from __future__ import annotations

from dataclasses import dataclass

from cutlass.cute import Float32, Int32, Integer, Pointer
from kCuteDSL.contracts import ContractBase
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    KernelComponent,
    KernelSpec,
)
from kCuteDSL.dsl import cute
from kCuteDSL.dsl import cutlass as c
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.execution.scheduler.broadphase.spec import (
    BuildSpec,
    TileSpec,
)


@dataclass(frozen=True)
class Scene(ContractBase):
    bounds: GMemRead[F32]
    dop: GMemRead[F32]
    x: GMemRead[F32]
    step: GMemRead[F32]
    settings: GMemRead[F32]
    control: GMemRead[I32]
    size: GMemReadWrite[I32]
    rows: GMemWrite[I32]
    status: GMemWrite[I32]
    cap: Int32
    slack: Float32


class CounterBank[S: KernelSpec](KernelComponent[S]):
    """Atomic allocation and overflow publication on a shared integer queue."""

    def __init__(self, spec: S, base: Pointer) -> None:
        super().__init__(spec, base)
        self._base = base

    def __getitem__(self, request: tuple[Int32 | int, Int32]) -> Int32:
        index, amount = request
        return cute.arch.atomic_add(self._base + index, amount)

    def __setitem__(self, index: int, value: Int32) -> None:
        cute.arch.atomic_or(self._base + index, value)


class CellHeads(KernelComponent[TileSpec]):
    def __init__(self, spec: TileSpec, base: Pointer) -> None:
        super().__init__(spec, base)
        self._base = base

    def __getitem__(self, request: tuple[Int32, Int32]) -> Int32:
        cell, at = request
        return cute.arch.atomic_exch(self._base + cell, at)


class BucketWriter(KernelComponent[BuildSpec]):
    """One atomic word per bucket followed by packed indices and aligned records."""

    def __init__(self, spec: BuildSpec, base: Pointer) -> None:
        super().__init__(spec, base)
        self._base = base

    def __getitem__(self, index: int | Integer) -> Int32:
        return cute.arch.atomic_add(self._base + index, c.Int32(1))

    def __setitem__(
        self, index: int | Integer | tuple[Int32, Int32], value: int | Integer
    ) -> None:
        if isinstance(index, tuple):
            offset, slot = index
            address = cute.recast_ptr(self._base + offset, dtype=c.Uint16) + slot
        else:
            address = self._base + index
        cute.make_tensor(address, cute.make_layout(1))[0] = value


class BucketReader[S: KernelSpec](KernelComponent[S]):
    """Read packed 16-bit IDs, scalar headers and aligned eight-word records."""

    def __init__(self, spec: S, base: Pointer) -> None:
        super().__init__(spec, base)
        self._base = base

    def __getitem__(
        self, index: int | Integer | tuple[Int32, Int32] | tuple[Int32]
    ) -> Int32 | CuteTensorLike:
        if isinstance(index, tuple):
            if len(index) == 1:
                (record,) = local_arrays(1, (8,), c.Int32)
                src = cute.make_tensor(
                    (self._base + index[0]).align(16), cute.make_layout(8)
                )
                cute.autovec_copy(src, record)
                return record
            offset, slot = index
            address = cute.recast_ptr(self._base + offset, dtype=c.Uint16) + slot
            return c.Int32(cute.make_tensor(address, cute.make_layout(1))[0]) & 0xFFFF
        return cute.make_tensor(self._base + index, cute.make_layout(1))[0]
