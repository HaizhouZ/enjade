"""Atomic ownership of response-carrier hash and status slots."""

from cutlass.cute import Int32, Integer, Pointer, Uint64
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute, cutlass


class CarrierAtomics[S: KernelSpec](KernelComponent[S]):
    def __init__(
        self,
        spec: S,
        heads: Pointer,
        geometry: Pointer,
        status: Pointer,
        head_stride: int | Integer,
        head_width: int | Integer,
        geometry_world_stride: int | Integer,
        geometry_row_stride: int | Integer,
        status_stride: int | Integer,
    ) -> None:
        super().__init__(
            spec,
            heads,
            geometry,
            status,
            head_stride,
            head_width,
            geometry_world_stride,
            geometry_row_stride,
            status_stride,
        )
        self._heads, self._geometry, self._status = heads, geometry, status
        self._head_stride = head_stride
        self._head_width = head_width
        self._geometry_world_stride, self._geometry_row_stride = (
            geometry_world_stride,
            geometry_row_stride,
        )
        self._status_stride = status_stride

    @cute.jit
    def claim_key(
        self, world: int | Integer, index: int | Integer, empty: Uint64, token: Uint64
    ) -> Uint64:
        pointer = cute.recast_ptr(
            self._heads + world * self._head_width + 2 * index, dtype=cutlass.Uint64
        )
        return cute.arch.atomic_cas(pointer, cmp=empty, val=token)

    @cute.jit
    def claim_slot(
        self, world: int | Integer, index: int | Integer, expected: Int32, value: Int32
    ) -> Int32:
        return cute.arch.atomic_cas(
            self._heads + world * self._head_stride + index, cmp=expected, val=value
        )

    @cute.jit
    def reserve(self, world: int | Integer, index: int | Integer) -> Int32:
        return cute.arch.atomic_add(
            self._heads + world * self._head_stride + index, cutlass.Int32(1)
        )

    @cute.jit
    def min_support(
        self, world: int | Integer, index: int | Integer, token: Uint64
    ) -> None:
        pointer = cute.recast_ptr(
            self._geometry
            + world * self._geometry_world_stride
            + index * self._geometry_row_stride
            + 8,
            dtype=cutlass.Uint64,
        )
        cute.arch.atomic_min(pointer, token)

    @cute.jit
    def flag(self, world: int | Integer, value: Int32) -> None:
        cute.arch.atomic_or(self._status + world * self._status_stride + 2, value)
