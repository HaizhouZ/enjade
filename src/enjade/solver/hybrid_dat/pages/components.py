"""Atomic operations on strided page metadata, shared across worlds."""

from cutlass.cute import Int32, Integer
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute, cutlass

from enjade.backend.device.common import warp_increment
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import leading_slice
from enjade.core.geometry.features.common import element_ptr
from enjade.solver.hybrid_dat.pages.spec import PageSpec


class PageCounters[S: KernelSpec](KernelComponent[S]):
    """Load an existing count or reserve a range and return its old offset."""

    def __init__(self, spec: S, storage: Addressable) -> None:
        super().__init__(spec, storage)
        self._storage = storage

    def __getitem__(
        self,
        key: tuple[Integer, Integer | int] | tuple[Integer, Integer | int, Integer],
    ) -> Int32:
        if len(key) == 3:
            return cute.arch.atomic_add(
                element_ptr(self._storage, key[0], key[1]), key[2]
            )
        return cutlass.Int32(self._storage[key])

    def __setitem__(self, key: tuple[Integer, int], value: Integer) -> None:
        cute.arch.atomic_max(element_ptr(self._storage, *key), value)


class PageControl(KernelComponent[PageSpec]):
    """Reserve one row per active lane with one counter update per warp."""

    def __init__(self, spec: PageSpec, storage: Addressable) -> None:
        super().__init__(spec, storage)
        self._storage = storage

    def __getitem__(self, key: tuple[Integer, int] | Integer) -> Integer:
        if isinstance(key, tuple):
            return cutlass.Int32(self._storage[key])
        return warp_increment(leading_slice(self._storage, key), 1)

    def __setitem__(self, key: tuple[Integer, int], value: Integer) -> None:
        self._storage[key] = value


class PageFlags[S: KernelSpec](KernelComponent[S]):
    """Merge overflow bits or vertex dependency bits without losing concurrent writes."""

    def __init__(self, spec: S, storage: Addressable) -> None:
        super().__init__(spec, storage)
        self._storage = storage

    def __setitem__(
        self,
        key: tuple[Integer, int | Integer] | tuple[Integer, Integer, Integer],
        value: Integer,
    ) -> None:
        cute.arch.atomic_or(element_ptr(self._storage, *key), value)
