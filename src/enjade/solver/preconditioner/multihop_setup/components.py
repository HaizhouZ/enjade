"""Atomic claims in the sparse setup hash table and reverse lists."""

from cutlass.cute import Int32, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.solver.preconditioner.multihop_setup.spec import MultihopSetupSpec


class SetupAtomics(KernelComponent[MultihopSetupSpec]):
    def __init__(self, spec: MultihopSetupSpec, keys: Pointer, index: Pointer) -> None:
        super().__init__(spec, keys, index)
        self._keys = keys
        self._index = index

    @cute.jit
    def claim(self, at: Int32, word: Int32) -> Int32:
        return cute.arch.atomic_cas(self._keys + at, cmp=cutlass.Int32(-1), val=word)

    @cute.jit
    def fail(self, flag: Int32) -> None:
        cute.arch.atomic_or(self._index, flag)

    @cute.jit
    def append(self, at: Int32) -> Int32:
        return cute.arch.atomic_add(self._index + at, cutlass.Int32(1))
