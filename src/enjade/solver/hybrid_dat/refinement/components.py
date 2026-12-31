"""Shared minimum over plane and feature bounds for each owner."""

from cutlass.cute import Float, Integer
from kCuteDSL.core import KernelComponent, KernelSpec
from kCuteDSL.dsl import cute

from enjade.backend.device.spec import Addressable
from enjade.core.geometry.features.common import element_ptr


class StepMinimum[S: KernelSpec](KernelComponent[S]):
    def __init__(self, spec: S, storage: Addressable) -> None:
        super().__init__(spec, storage)
        self._storage = storage

    def __setitem__(
        self, key: tuple[Integer, int | Integer], value: float | Float
    ) -> None:
        cute.arch.atomic_fmin(element_ptr(self._storage, *key), value)
