"""Strided views for a fixed world tile and runtime batch extent."""

from math import prod
import tilelang.language.common as T


def world_view(tensor, axis, world, width=1):
    shape = tuple(tensor.shape)
    strides = tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
    # Disabled operands retain a single dummy world and must not be offset.
    selected = T.if_then_else(shape[axis] == 1, 0, world)
    extent = 1 if width == 1 else T.min(width, shape[axis] - selected)
    return T.make_tensor(
        tensor.access_ptr("rw", offset=selected * strides[axis]),
        tuple(extent if i == axis else dim for i, dim in enumerate(shape)),
        tensor.dtype,
        strides=strides,
    )
