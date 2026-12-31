"""Atomic diagnostic updates during particle initialization."""

from cutlass.cute import Float32, Int32, Int64, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from enjade.backend.device.spec import Addressable
from enjade.domains.mpm.mpm_state.spec import StateSpec


class ParticleStatus(KernelComponent[StateSpec]):
    def __init__(self, spec: StateSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __getitem__(self, request: tuple[int | Integer, Int32]) -> Int32:
        index, value = request
        return cute.arch.atomic_or(self._address + index, value)

    def __setitem__(self, request: tuple[int, int | Integer], value: Int32) -> None:
        operation, index = request
        if cutlass.const_expr(operation == 0):
            cute.arch.atomic_max(self._address + index, value)
        elif cutlass.const_expr(operation == 1):
            cute.arch.atomic_or(self._address + index, value)
        else:
            cute.arch.atomic_add(self._address + index, value)


class WorldStatus(KernelComponent[StateSpec]):
    def __init__(self, spec: StateSpec, tensor: Addressable) -> None:
        super().__init__(spec, tensor)
        self._tensor = tensor

    def __getitem__(self, coord: tuple[int, int]) -> Int32:
        return self._tensor[coord]

    def __setitem__(self, coord: tuple[int, int], value: Int32) -> None:
        cute.arch.atomic_or(
            self._tensor.iterator + cute.crd2idx(coord, self._tensor.layout), value
        )


class VectorAdd(KernelComponent[StateSpec]):
    def __init__(self, spec: StateSpec, address: Pointer) -> None:
        super().__init__(spec, address)
        self._address = address

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index, value)


class MatrixAdd(KernelComponent[StateSpec]):
    def __init__(self, spec: StateSpec, address: Pointer, stride: Int64) -> None:
        super().__init__(spec, address, stride)
        self._address = address
        self._stride = stride

    def __setitem__(
        self, coord: tuple[int | Integer, int | Integer], value: Float32
    ) -> None:
        row, col = coord
        cute.arch.atomic_add(self._address + row * self._stride + col, value)
