"""Atomic grid support and numeric assembly outputs."""

from cutlass.cute import Float32, Integer, Pointer, Uint32
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.mpm.mpm_grid_assembly.spec import GridAssemblySpec


class BitsOr(KernelComponent[GridAssemblySpec]):
    def __init__(self, spec: GridAssemblySpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Uint32) -> None:
        cute.arch.atomic_or(self._address + index, value)


class VectorAdd(KernelComponent[GridAssemblySpec]):
    def __init__(self, spec: GridAssemblySpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)
