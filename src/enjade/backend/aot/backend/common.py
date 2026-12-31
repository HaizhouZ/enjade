"""Native CuTe device atomics and CUDA graph continuation."""

from cutlass.cute import Integer, Pointer, Uint32, Uint64
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass


@common_kernel
@cute.jit
def atomic_cas(
    destination: Pointer, expected: int | Integer, value: int | Integer
) -> Integer:
    """Compare and swap through the caller's native device pointer."""
    return cute.arch.atomic_cas(destination, cmp=expected, val=value)


@common_kernel
@cute.jit
def warp_bitor(value: int | Integer, mask: int | Integer) -> Uint32:
    return cute.arch.warp_redux_sync(cutlass.Uint32(value), "or", mask_and_clamp=mask)


@cute.extern(name="cudaGraphSetConditional", overloaded=False)
def set_conditional(handle: Uint64, active: Uint32) -> None: ...
