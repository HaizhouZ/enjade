"""Compile immutable packed-ABI header reads into geometry address constants."""

from tilelang import tvm
from .fields import Field

_MUTABLE = frozenset(
    (Field.candidate_count, Field.contact_count, Field.dat_vertex_count)
)


def specialize_header(function, layout, ni):
    if layout is None:
        return function
    if len(layout) < Field.length_scale + 1:
        raise ValueError("Incomplete packed geometry header")
    tir = tvm.tirx

    def substitute(node):
        if not isinstance(node, tir.BufferLoad):
            return None
        buffer = node.buffer
        # This producer creates exactly this world-local packed integer view.
        # Do not substitute other integer arrays or dynamic element indices.
        if buffer.name != "I" or buffer.dtype != "int32" or len(buffer.shape) != 1:
            return None
        if not isinstance(buffer.shape[0], tir.IntImm) or int(buffer.shape[0]) != ni:
            return None
        index = node.indices[0]
        if isinstance(index, tir.IntImm):
            field = int(index)
            if 0 <= field <= Field.length_scale and field not in _MUTABLE:
                return tir.const(int(layout[field]), node.dtype)
        return None

    return function.with_body(
        tir.stmt_functor.ir_transform(
            function.body, None, substitute, ["tirx.BufferLoad"]
        )
    )
