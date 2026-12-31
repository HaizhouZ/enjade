"""Atomic particle binning, diagnostics and wall reaction."""

from cutlass.cute import Float32, Int32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.fluid.transport_particles.spec import ParticleSpec


class Exchange(KernelComponent[ParticleSpec]):
    def __init__(self, spec: ParticleSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int | Integer, Int32]) -> Int32:
        index, value = request
        return cute.arch.atomic_exch(self._address + index, value)


class FloatAdd(KernelComponent[ParticleSpec]):
    def __init__(self, spec: ParticleSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)
