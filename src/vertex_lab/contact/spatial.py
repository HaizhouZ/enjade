# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""BVH refit and query direction for VBD and dynamic-radius search."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.fields import Field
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
    tight=False,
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
        if tight:
            rlo = T.alloc_var("float32", init=T.infinity("float32"))
            rhi = T.alloc_var("float32", init=-T.infinity("float32"))
            for h in T.unroll(2):
                v = ids[2 * (1 - direction) + h]
                future = T.if_then_else(
                    predict != 0, F[I[Field.inertia] + v * 3 + k], Q[v, k]
                )
                rlo = T.min(rlo, T.min(Q[v, k], future))
                rhi = T.max(rhi, T.max(Q[v, k], future))
            padding = (
                margin
                + 3 * slack
                + 1e-6
                * T.max(
                    scale,
                    T.max(
                        T.max(T.abs(lower), T.abs(upper)),
                        T.max(T.abs(rlo), T.abs(rhi)),
                    ),
                )
            )
            if lower > rhi + padding or upper < rlo - padding:
                accepted[0] = 0


@variants((0, False, 128), (0, True, 128), (1, False, 128), (1, True, 128))
def refit_program(kind, leaf, tile=128):
    worlds, n, ni, nf, nn, count = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "nn", "count")
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllTree: T.Tensor((worlds, nn, 4), "int32"),
        ArgAllLevel: T.Tensor((worlds, count), "int32"),
        ArgAllBounds: T.Tensor((worlds, nn, 2, 3), "float32"),
        predict: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllTree = T.make_tensor(ArgAllTree.access_ptr("rw"), (worlds * nn, 4), "int32")
        AllLevel = T.make_tensor(
            ArgAllLevel.access_ptr("rw"), (worlds * count,), "int32"
        )
        AllBounds = T.make_tensor(
            ArgAllBounds.access_ptr("rw"), (worlds * nn, 2, 3), "float32"
        )
        with T.Kernel(T.ceildiv(count, tile), worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Tree = T.make_tensor(
                AllTree.access_ptr("rw", offset=world * (nn * 4)), (nn, 4), "int32"
            )
            Level = T.make_tensor(
                AllLevel.access_ptr("rw", offset=world * count),
                (count,),
                "int32",
            )
            Bounds = T.make_tensor(
                AllBounds.access_ptr("rw", offset=world * (nn * 2 * 3)),
                (nn, 2, 3),
                "float32",
            )
            for j in T.Parallel(tile):
                index = bx * tile + j
                if index < count:
                    node = T.alloc_var("int32", init=Level[index])
                    for k in T.unroll(3):
                        if leaf:
                            primitive = T.alloc_var("int32", init=Tree[node, 3])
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
                                        predict != 0,
                                        F[I[Field.inertia] + vertex * 3 + k],
                                        Q[vertex, k],
                                    ),
                                )
                                lo = T.min(lo, T.min(Q[vertex, k], future))
                                hi = T.max(hi, T.max(Q[vertex, k], future))
                            Bounds[node, 0, k] = lo
                            Bounds[node, 1, k] = hi
                        else:
                            a = T.alloc_var("int32", init=Tree[node, 0])
                            b = T.alloc_var("int32", init=Tree[node, 1])
                            Bounds[node, 0, k] = T.min(Bounds[a, 0, k], Bounds[b, 0, k])
                            Bounds[node, 1, k] = T.max(Bounds[a, 1, k], Bounds[b, 1, k])

    return main


@variants(
    (0, True, 128, True, False),
    (0, False, 128, True, False),
    (1, True, 128, True, False),
    (1, False, 128, True, False),
    (0, True, 128, False, False),
    (0, False, 128, False, False),
    (1, True, 128, False, False),
    (1, False, 128, False, False),
    (0, True, 128, True, True),
    (0, False, 128, True, True),
    (1, True, 128, True, True),
    (1, False, 128, True, True),
    (0, True, 128, False, True),
    (0, False, 128, False, True),
    (1, True, 128, False, True),
    (1, False, 128, False, True),
)
def dat_refit_program(kind, leaf, tile=128, curved=False, analytic=False):
    worlds, n, ni, nf, nn, count = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "nn", "count")
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllTree: T.Tensor((worlds, nn, 4), "int32"),
        ArgAllLevel: T.Tensor((worlds, count), "int32"),
        ArgAllBounds: T.Tensor((worlds, nn, 2, 3), "float32"),
        predict: T.int32,
        Delta: T.Tensor(
            (worlds, n, 10 if analytic else (4 if curved else 3)), "float32"
        ),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllTree = T.make_tensor(ArgAllTree.access_ptr("rw"), (worlds * nn, 4), "int32")
        AllLevel = T.make_tensor(
            ArgAllLevel.access_ptr("rw"), (worlds * count,), "int32"
        )
        AllBounds = T.make_tensor(
            ArgAllBounds.access_ptr("rw"), (worlds * nn, 2, 3), "float32"
        )
        with T.Kernel(T.ceildiv(count, tile), worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Tree = T.make_tensor(
                AllTree.access_ptr("rw", offset=world * (nn * 4)), (nn, 4), "int32"
            )
            Level = T.make_tensor(
                AllLevel.access_ptr("rw", offset=world * count),
                (count,),
                "int32",
            )
            Bounds = T.make_tensor(
                AllBounds.access_ptr("rw", offset=world * (nn * 2 * 3)),
                (nn, 2, 3),
                "float32",
            )
            for j in T.Parallel(tile):
                index = bx * tile + j
                if index < count:
                    node = T.alloc_var("int32", init=Level[index])
                    for k in T.unroll(3):
                        if leaf:
                            primitive = T.alloc_var("int32", init=Tree[node, 3])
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
                                        predict != 0,
                                        F[I[Field.inertia] + vertex * 3 + k],
                                        Q[vertex, k] + Delta[world, vertex, k],
                                    ),
                                )
                                lo = T.min(
                                    lo,
                                    search_bound(
                                        I,
                                        Delta,
                                        world,
                                        vertex,
                                        k,
                                        0,
                                        Q[vertex, k],
                                        future,
                                        curved,
                                        analytic,
                                    ),
                                )
                                hi = T.max(
                                    hi,
                                    search_bound(
                                        I,
                                        Delta,
                                        world,
                                        vertex,
                                        k,
                                        1,
                                        Q[vertex, k],
                                        future,
                                        curved,
                                        analytic,
                                    ),
                                )
                            Bounds[node, 0, k] = lo
                            Bounds[node, 1, k] = hi
                        else:
                            a = T.alloc_var("int32", init=Tree[node, 0])
                            b = T.alloc_var("int32", init=Tree[node, 1])
                            Bounds[node, 0, k] = T.min(Bounds[a, 0, k], Bounds[b, 0, k])
                            Bounds[node, 1, k] = T.max(Bounds[a, 1, k], Bounds[b, 1, k])

    return main
