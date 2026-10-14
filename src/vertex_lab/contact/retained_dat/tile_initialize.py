# ruff: noqa: E741
"""DAT vector and count initialization with disjoint, single-writer ownership."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field


def initialize_program():
    worlds, ni, extent = (T.dynamic(x) for x in ("worlds", "ni", "extent"))

    @T.prim_func
    def main(
        Header: T.Tensor((worlds, ni), "int32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        Previous: T.Tensor((worlds, extent), "float32"),
        Next: T.Tensor((worlds, extent), "float32"),
        Caps: T.Tensor((worlds, extent), "float32"),
        ActiveCount: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(T.ceildiv(extent, 128), worlds, threads=128) as (block, w):
            v = block * 128 + T.get_thread_binding()
            if v < extent:
                Previous[w, v], Next[w, v], Caps[w, v] = 0, 1, 1
            if v < 2:
                Count[w, v] = 0
                Sizes[w, v] = 0
            if v == 0:
                Header[w, Field.candidate_count] = 0
                Header[w, Field.contact_count] = 0
                ActiveCount[w] = 0

    return main
