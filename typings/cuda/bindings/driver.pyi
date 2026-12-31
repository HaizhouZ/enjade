"""Used portion of the cuda-bindings 13.5.0 Cython driver API."""

from enum import IntEnum
from typing import Literal, SupportsInt

class CUstream:
    def __init__(self, handle: int) -> None: ...
    def __int__(self) -> int: ...
    def getPtr(self) -> int: ...

class CUresult(IntEnum):
    CUDA_SUCCESS = 0
    CUDA_ERROR_NOT_READY = 600

class CUpointer_attribute(IntEnum):
    CU_POINTER_ATTRIBUTE_BUFFER_ID = 7

def cuStreamQuery(hStream: SupportsInt) -> tuple[CUresult]: ...
def cuMemGetAddressRange(dptr: int) -> tuple[CUresult, SupportsInt, int]: ...
def cuPointerGetAttribute(
    attribute: Literal[CUpointer_attribute.CU_POINTER_ATTRIBUTE_BUFFER_ID], ptr: int
) -> tuple[CUresult, int]: ...
def cuMemsetD8Async(
    dstDevice: int, uc: int, N: int, hStream: SupportsInt
) -> tuple[CUresult]: ...
def cuMemsetD16Async(
    dstDevice: int, us: int, N: int, hStream: SupportsInt
) -> tuple[CUresult]: ...
def cuMemsetD32Async(
    dstDevice: int, ui: int, N: int, hStream: SupportsInt
) -> tuple[CUresult]: ...
