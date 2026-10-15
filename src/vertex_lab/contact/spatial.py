# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""BVH refit and query direction for dynamic-radius search."""

from itertools import product

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import argument, arguments, view
from vertex_lab.common.fields import Field
from vertex_lab.contact.arguments import MotionBounds
from vertex_lab.contact.shape_bounds import search_bound


@T.macro
def edge_direction(
    ids,
    direction,
    own_node,
    node,
    I,
    F,
    Q,
    Bounds,
    Dirty,
    NodeDirty,
    world,
    node_offset,
    predict,
    margin,
    slack,
    scale,
    accepted,
    Delta=None,
    curved=False,
):
    # Each original direction is tested independently: grow-only cached bounds
    # need not be symmetric. Preserve directed rows for AL/history and DAT.
    target_node = node if direction == 0 else own_node
    dirty = T.alloc_var("int32", init=NodeDirty[world, node_offset + target_node])
    for h in T.unroll(2):
        v = ids[2 * direction + h]
        dirty = T.max(dirty, Dirty[world, v])
    accepted[0] = T.int32(dirty != 0)
    for k in T.serial(3):
        lower = T.alloc_var("float32", init=T.infinity("float32"))
        upper = T.alloc_var("float32", init=-T.infinity("float32"))
        for h in T.unroll(2):
            v = ids[2 * direction + h]
            future = T.if_then_else(
                predict != 0,
                F[I[Field.inertia] + v * 3 + k],
                Q[v, k] + (Delta[world, v, k] if Delta is not None else 0.0),
            )
            bend = Delta[world, v, 3] if curved else 0.0
            lower = T.min(lower, T.min(Q[v, k], future) - bend)
            upper = T.max(upper, T.max(Q[v, k], future) + bend)
        if lower > Bounds[target_node, 1, k] + margin + 2 * slack + 1e-6 * T.max(
            scale, T.abs(lower)
        ) or upper < Bounds[target_node, 0, k] - margin - 2 * slack - 1e-6 * T.max(
            scale, T.abs(upper)
        ):
            accepted[0] = 0


@variants(
    *(
        (kind, leaf, 128, curved, analytic, clear)
        for kind, leaf, curved, analytic, clear in product(
            (0, 1), (True, False), (True, False), (False, True), (False, True)
        )
    )
)
def refit_program(
    kind, leaf, tile=128, curved=False, analytic=False, clear_query=False
):
    return make_refit(kind, leaf, tile, curved, analytic, clear_query)


@variants(*product((0, 1), (False, True), (False, True)))
def morton_refit_program(kind, curved=False, analytic=False):
    return make_refit(kind, True, 128, curved, analytic, False, ordered=True)


def make_refit(kind, leaf, tile, curved, analytic, clear_query, ordered=False):
    worlds, n, ni, nf, nn, count = T.dynamic("worlds n ni nf nn count")

    @T.prim_func
    def main():
        p = arguments(
            ArgAllI=T.Tensor((worlds, ni), "int32"),
            ArgAllF=T.Tensor((worlds, nf), "float32"),
            ArgAllQ=T.Tensor((worlds, n, 3), "float32"),
            ArgAllTree=T.Tensor((worlds, nn, 4), "int32"),
            ArgAllLevel=T.Tensor((worlds, count), "int32"),
            ArgAllBounds=T.Tensor((worlds, nn, 2, 3), "float32"),
            predict=T.int32,
        )
        if clear_query:
            QuerySizes = argument("QuerySizes", T.Tensor((worlds,), "int32"))
        if ordered:
            LeafBounds = argument(
                "LeafBounds", T.Tensor((worlds, count, 2, 3), "float32")
            )
            LeafIds = argument("LeafIds", T.Tensor((worlds, count), "int32"))
        Delta = argument(
            "Delta",
            T.Tensor((worlds, n, 10 if analytic else 4 if curved else 3), "float32"),
        )
        AllI = view(p.ArgAllI, (worlds * ni,), dtype="int32")
        AllF = view(p.ArgAllF, (worlds * nf,), dtype="float32")
        AllQ = view(p.ArgAllQ, (worlds * n, 3), dtype="float32")
        AllTree = view(p.ArgAllTree, (worlds * nn, 4), dtype="int32")
        if clear_query:
            AllBounds = view(p.ArgAllBounds, (worlds * nn, 2, 3), dtype="float32")
            AllLevel = view(p.ArgAllLevel, (worlds * count,), dtype="int32")
        else:
            AllLevel = view(p.ArgAllLevel, (worlds * count,), dtype="int32")
            AllBounds = view(p.ArgAllBounds, (worlds * nn, 2, 3), dtype="float32")
        with T.Kernel(T.ceildiv(count, tile), worlds) as (bx, world):
            if clear_query and bx == 0:
                QuerySizes[world] = 0
            I = view(AllI, (ni,), offset=world * ni, dtype="int32")
            bounds_state = MotionBounds(I, Delta, world, curved, analytic)
            F = view(AllF, (nf,), offset=world * nf, dtype="float32")
            Q = view(AllQ, (n, 3), offset=world * (n * 3), dtype="float32")
            Tree = view(AllTree, (nn, 4), offset=world * (nn * 4), dtype="int32")
            Level = view(AllLevel, (count,), offset=world * count, dtype="int32")
            Bounds = view(
                AllBounds, (nn, 2, 3), offset=world * (nn * 2 * 3), dtype="float32"
            )
            for j in T.Parallel(tile):
                index = bx * tile + j
                if index < count:
                    node = T.alloc_var("int32", init=Level[index])
                    for k in T.unroll(3):
                        if leaf:
                            primitive = T.alloc_var("int32", init=Tree[node, 3])
                            if ordered and k == 0:
                                LeafIds[world, index] = primitive
                            lo = T.alloc_var("float32", init=T.infinity("float32"))
                            hi = T.alloc_var("float32", init=-T.infinity("float32"))
                            for h in T.unroll(3 if kind == 0 else 2):
                                vertex = T.alloc_var(
                                    "int32",
                                    init=I[
                                        I[Field.surface_tri_indices] + primitive * 3 + h
                                    ]
                                    if kind == 0
                                    else I[
                                        I[Field.surface_edge_indices]
                                        + primitive * 4
                                        + h
                                        + 2
                                    ],
                                )
                                future = T.alloc_var(
                                    "float32",
                                    init=T.if_then_else(
                                        p.predict != 0,
                                        F[I[Field.inertia] + vertex * 3 + k],
                                        Q[vertex, k] + Delta[world, vertex, k],
                                    ),
                                )
                                lo = T.min(
                                    lo,
                                    search_bound(
                                        bounds_state, vertex, k, 0, Q[vertex, k], future
                                    ),
                                )
                                hi = T.max(
                                    hi,
                                    search_bound(
                                        bounds_state, vertex, k, 1, Q[vertex, k], future
                                    ),
                                )
                            if ordered:
                                LeafBounds[world, index, 0, k] = lo
                                LeafBounds[world, index, 1, k] = hi
                            else:
                                Bounds[node, 0, k] = lo
                                Bounds[node, 1, k] = hi
                        else:
                            a = T.alloc_var("int32", init=Tree[node, 0])
                            b = T.alloc_var("int32", init=Tree[node, 1])
                            Bounds[node, 0, k] = T.min(Bounds[a, 0, k], Bounds[b, 0, k])
                            Bounds[node, 1, k] = T.max(Bounds[a, 1, k], Bounds[b, 1, k])

    return main
