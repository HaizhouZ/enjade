"""Compile-time numerical buffer views and local arrays."""

from cutlass.cute import Integer, Numeric
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.spec import LocalTensor


@common_kernel
@cute.jit
def local_arrays(
    count: int, shape: tuple[int, ...] = (3,), dtype: type = cutlass.Float32
) -> tuple[LocalTensor, ...]:
    """Separate row-major local buffers, created at expansion time."""
    layout = cute.make_ordered_layout(shape, order=tuple(reversed(range(len(shape)))))
    return tuple(cute.make_rmem_tensor(layout, dtype) for _ in range(count))


@common_kernel
@cute.jit
def view(
    buffer: Addressable,
    shape: tuple[int | Integer, ...],
    *,
    offset: int | Integer | None = None,
    dtype: type[Numeric] | None = None,
) -> Addressable:
    """A contiguous row-major view at the caller's element offset."""
    pointer = buffer.iterator if offset is None else buffer.iterator + offset
    if cutlass.const_expr(dtype is not None):
        pointer = cute.recast_ptr(pointer, dtype=dtype)
    layout = cute.make_ordered_layout(shape, order=tuple(reversed(range(len(shape)))))
    return cute.make_tensor(pointer, layout)


@common_kernel
@cute.jit
def leading_slice(buffer: CuteTensorLike, index: int | Integer) -> LocalTensor:
    return buffer[(index, *([None] * (cute.rank(buffer.shape) - 1)))]
