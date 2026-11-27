"""Native CuTe device atomics and CUDA graph continuation."""

import cutlass
from cutlass import cute


@cute.jit
def atomic_cas(destination, expected, value):
    """Compare and swap through the caller's native device pointer."""
    return cute.arch.atomic_cas(destination, cmp=expected, val=value)


@cute.jit
def warp_bitor(value, mask):
    return cute.arch.warp_redux_sync(cutlass.Uint32(value), "or", mask_and_clamp=mask)


@cute.extern(name="cudaGraphSetConditional", overloaded=False)
def set_conditional(handle: cutlass.Uint64, active: cutlass.Uint32) -> None:
    ...
