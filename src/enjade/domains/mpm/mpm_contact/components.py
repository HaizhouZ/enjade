"""Atomic contact assembly destinations."""

from cutlass.cute import Float32, Int64, Integer, Pointer
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute

from enjade.domains.mpm.mpm_contact.spec import ContactSpec


class VectorAdd(KernelComponent[ContactSpec]):
    def __init__(self, spec: ContactSpec, address: Pointer, stride: Int64) -> None:
        super().__init__(spec, address, stride)
        self._address = address
        self._stride = stride

    def __setitem__(self, index: int | Integer, value: Float32) -> None:
        cute.arch.atomic_add(self._address + index * self._stride, value)


class MatrixAdd(KernelComponent[ContactSpec]):
    def __init__(
        self,
        spec: ContactSpec,
        address: Pointer,
        row_stride: Int64,
        column_stride: Int64,
    ) -> None:
        super().__init__(spec, address, row_stride, column_stride)
        self._address = address
        self._row_stride = row_stride
        self._column_stride = column_stride

    def __setitem__(
        self, coord: tuple[int | Integer, int | Integer], value: Float32
    ) -> None:
        row, column = coord
        cute.arch.atomic_add(
            self._address + row * self._row_stride + column * self._column_stride, value
        )
