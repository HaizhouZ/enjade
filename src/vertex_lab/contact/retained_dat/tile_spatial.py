# ruff: noqa: E741
"""Refittable AABB tree traversal and complete-identity history hash in TileLang."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.contact.tile_shape_bounds import search_bound


def refit_program(kind, leaf, tile=128, curved=False, analytic=False):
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
