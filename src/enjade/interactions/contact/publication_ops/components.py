"""Atomic counters and carrier release for contact publication."""

from cutlass.cute import Int32, Integer, Pointer
from kCuteDSL.core import GMemReadWrite, KernelComponent, KernelSpec
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32

from enjade.interactions.contact.publication_ops.spec import RoundPublishSpec


class PublicationAtomics[S: KernelSpec](KernelComponent[S]):
    def __init__(
        self,
        spec: S,
        degrees: Pointer,
        control: Pointer,
        status: Pointer,
        heads: Pointer,
        geometry: Pointer,
        degree_stride: int | Integer,
        control_stride: int | Integer,
        status_stride: int | Integer,
        head_stride: int | Integer,
        head_width: int | Integer,
        geometry_world_stride: int | Integer,
        geometry_row_stride: int | Integer,
    ) -> None:
        super().__init__(
            spec,
            degrees,
            control,
            status,
            heads,
            geometry,
            degree_stride,
            control_stride,
            status_stride,
            head_stride,
            head_width,
            geometry_world_stride,
            geometry_row_stride,
        )
        self._degrees, self._control, self._status = degrees, control, status
        self._heads, self._geometry = heads, geometry
        self._degree_stride, self._control_stride = degree_stride, control_stride
        self._status_stride, self._head_stride, self._head_width = (
            status_stride,
            head_stride,
            head_width,
        )
        self._geometry_world_stride, self._geometry_row_stride = (
            geometry_world_stride,
            geometry_row_stride,
        )

    @cute.jit
    def increment_degree(self, world: int | Integer, vertex: int | Integer) -> None:
        cute.arch.atomic_add(
            self._degrees + world * self._degree_stride + vertex + 1, cutlass.Int32(1)
        )

    @cute.jit
    def reserve_birth(self, world: int | Integer) -> Int32:
        return cute.arch.atomic_add(
            self._control + world * self._control_stride + 2, cutlass.Int32(1)
        )

    @cute.jit
    def mark_control(self, world: int | Integer) -> None:
        cute.arch.atomic_or(
            self._control + world * self._control_stride + 3, cutlass.Int32(1)
        )

    @cute.jit
    def flag_overflow(self, world: int | Integer) -> None:
        cute.arch.atomic_or(
            self._status + world * self._status_stride + 2, cutlass.Int32(1)
        )

    @cute.jit
    def release(
        self, world: int | Integer, index: int | Integer, capacity: int | Integer
    ) -> None:
        empty = (cutlass.Int64(-1)).bitcast(cutlass.Uint64)
        key = cute.recast_ptr(
            self._heads + world * self._head_width + 2 * index, dtype=cutlass.Uint64
        )
        carrier = cute.recast_ptr(
            self._geometry
            + world * self._geometry_world_stride
            + index * self._geometry_row_stride
            + 8,
            dtype=cutlass.Uint64,
        )
        cute.make_tensor(key, cute.make_layout(1))[0] = empty
        cute.make_tensor(
            self._heads + world * self._head_stride + 2 * capacity + index,
            cute.make_layout(1),
        )[0] = cutlass.Int32(-1)
        cute.make_tensor(carrier, cute.make_layout(1))[0] = empty


class FreeCounter[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, pointer: Pointer, stride: int | Integer) -> None:
        super().__init__(spec, pointer, stride)
        self._pointer, self._stride = pointer, stride

    @cute.jit
    def take(self, world: int | Integer) -> Int32:
        return cute.arch.atomic_add(
            self._pointer + world * self._stride, cutlass.Int32(-1)
        )


class BorrowedFree(KernelComponent[RoundPublishSpec]):
    """Borrow a read/write free list through phase-specific read or write views."""

    def __init__(self, spec: RoundPublishSpec, source: GMemReadWrite[I32]) -> None:
        super().__init__(spec, source)
        self._source = source

    def __getitem__(self, coord: tuple[int | Integer, int | Integer]) -> int | Integer:
        return self._source.load(coord)

    def __setitem__(
        self, coord: tuple[int | Integer, int | Integer], value: int | Integer
    ) -> None:
        self._source.store(value, coord)
