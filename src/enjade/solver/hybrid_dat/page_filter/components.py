"""Reserve one index per accepted pair in the warp."""

from cutlass.cute import Integer
from kCuteDSL.core import KernelComponent, KernelSpec

from enjade.backend.device.common import warp_increment
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import leading_slice


class PairSlots[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, sizes: Addressable) -> None:
        super().__init__(spec, sizes)
        self._sizes = sizes

    def __getitem__(self, key: tuple[Integer, int | Integer]) -> Integer:
        return warp_increment(leading_slice(self._sizes, key[0]), key[1])
