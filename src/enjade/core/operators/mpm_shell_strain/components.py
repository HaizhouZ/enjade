"""Atomic shell scatter."""

from cutlass.cute import Float32, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.core.operators.mpm_shell_strain.spec import StrainSpec


class VectorAdd(KernelComponent[StrainSpec]):
    def __init__(self, spec: StrainSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)
