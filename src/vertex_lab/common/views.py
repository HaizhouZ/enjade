"""Compile-time numerical buffer views and local arrays."""

from math import prod


def local_arrays(count, shape=(3,), dtype="float32"):
    """Separate local buffers, created at expansion time without a device loop."""
    import tilelang.language.common as T

    return tuple(T.alloc_local(shape, dtype) for _ in range(count))


def view(buffer, shape, *, offset=None, dtype=None):
    """A compile-time buffer view; preserve the caller's exact address expression."""
    import tilelang.language.common as T

    pointer = (
        buffer.access_ptr("rw")
        if offset is None
        else buffer.access_ptr("rw", offset=offset)
    )
    return T.make_tensor(pointer, shape, dtype or buffer.dtype)


def leading_slice(buffer, index):
    """Select a contiguous leading slice without packing or device work."""
    shape = tuple(buffer.shape[1:])
    return view(buffer, shape, offset=index * prod(shape))
