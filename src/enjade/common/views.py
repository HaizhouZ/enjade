"""Compile-time numerical buffer views and local arrays."""

import cutlass
from cutlass import cute


@cute.jit
def local_arrays(count, shape=(3,), dtype=cutlass.Float32):
    """Separate row-major local buffers, created at expansion time."""
    layout = cute.make_ordered_layout(shape, order=tuple(reversed(range(len(shape)))))
    return tuple(cute.make_rmem_tensor(layout, dtype) for _ in range(count))


@cute.jit
def view(buffer, shape, *, offset=None, dtype=None):
    """A contiguous row-major view at the caller's element offset."""
    pointer = buffer.iterator if offset is None else buffer.iterator + offset
    if cutlass.const_expr(dtype is not None):
        pointer = cute.recast_ptr(pointer, dtype=dtype)
    layout = cute.make_ordered_layout(shape, order=tuple(reversed(range(len(shape)))))
    return cute.make_tensor(pointer, layout)


@cute.jit
def leading_slice(buffer, index):
    return buffer[(index, *([None] * (cute.rank(buffer.shape) - 1)))]
