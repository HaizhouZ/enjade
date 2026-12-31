"""Borrowed atomic destinations for mesh connectivity and validation."""

from cutlass.cute import Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import IndexLike

from enjade.core.layout.mesh_init.spec import ComparisonSpec, MeshSpec


class EdgeIncidence(KernelComponent[MeshSpec]):
    """Reduce the last incident triangle and count all nonrepresentatives."""

    def __init__(
        self, spec: MeshSpec, address: Pointer, pitch: IndexLike, stride: IndexLike
    ) -> None:
        super().__init__(spec, address, pitch, stride)
        self._address = address
        self._pitch = pitch
        self._stride = stride

    def __setitem__(self, group: IndexLike, index: IndexLike) -> None:
        row = self._address + group * self._pitch
        cute.arch.atomic_max(row, index)
        cute.arch.atomic_add(row + self._stride, 1)


class IndexReport(KernelComponent[MeshSpec]):
    """Bitwise errors in word zero and a missing-row count in word one."""

    def __init__(self, spec: MeshSpec, address: Pointer, stride: IndexLike) -> None:
        super().__init__(spec, address, stride)
        self._address = address
        self._stride = stride

    def __setitem__(self, index: int, value: IndexLike) -> None:
        if index == 0:
            cute.arch.atomic_or(self._address, value)
        else:
            assert index == 1
            cute.arch.atomic_add(self._address + cutlass.Int32(self._stride), value)


class ComponentParents(KernelComponent[MeshSpec]):
    """Monotone parent array. Assigning a parent links the two current roots."""

    def __init__(
        self, spec: MeshSpec, address: Pointer, count: IndexLike, stride: IndexLike
    ) -> None:
        super().__init__(spec, address, count, stride)
        self._address = address
        self._count = count
        self._stride = stride

    @cute.jit
    def __setitem__(self, first: IndexLike, second: IndexLike) -> None:
        parent = cute.make_tensor(
            self._address, cute.make_layout((self._count,), stride=(self._stride,))
        )
        a, b = cutlass.Int32(first), cutlass.Int32(second)
        done = cutlass.Boolean(False)
        while not done:
            while cutlass.Int32(parent[a]) != a:
                a = cutlass.Int32(parent[a])
            while cutlass.Int32(parent[b]) != b:
                b = cutlass.Int32(parent[b])
            if a == b:
                done = True
            else:
                high, low = max(a, b), min(a, b)
                old = cutlass.Int32(
                    cute.arch.atomic_min(self._address + high * self._stride, low)
                )
                if old == high:
                    done = True
                else:
                    a, b = old, cutlass.Int32(low)


class ShellReport(KernelComponent[ComparisonSpec]):
    """Flag invalid shell thickness and reduce its positive maximum in the same report."""

    def __init__(self, spec: ComparisonSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int, value: Integer) -> None:
        if index == 2:
            cute.arch.atomic_or(self._address + cutlass.Int32(2), value)
        else:
            assert index == 4
            maximum = cute.recast_ptr(
                self._address + cutlass.Int32(4), dtype=cutlass.Uint64
            )
            cute.arch.atomic_max(maximum, value)
