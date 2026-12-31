"""Reserve contiguous candidate slots for the accepted children of one node."""

from cutlass.cute import Integer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.backend.device.spec import Addressable
from enjade.core.geometry.features.common import element_ptr
from enjade.solver.hybrid_dat.traversal.spec import QuerySpec


class QueryReservations(KernelComponent[QuerySpec]):
    def __init__(self, spec: QuerySpec, sizes: Addressable) -> None:
        super().__init__(spec, sizes)
        self._sizes = sizes

    def __getitem__(self, key: tuple[Integer, Integer]) -> Integer:
        return cute.arch.atomic_add(element_ptr(self._sizes, key[0]), key[1])
