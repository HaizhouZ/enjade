# ruff: noqa: E741
"""Refittable AABB tree traversal and complete-identity history hash in TileLang."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_runtime import emit_pair


@jit
def make_refit(
    n: int,
    ni: int,
    nf: int,
    nn: int,
    count: int,
    kind: int,
    leaf: bool,
    tile: int = 128,
    worlds: int = 1,
):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * (ni),), "int32"),
        AllF: T.Tensor((worlds * (nf),), "float32"),
        AllQ: T.Tensor((worlds * (n), 3), "float32"),
        AllTree: T.Tensor((worlds * (nn), 4), "int32"),
        AllLevel: T.Tensor((worlds * (max(count, 1)),), "int32"),
        AllBounds: T.Tensor((worlds * (nn), 2, 3), "float32"),
        predict: T.int32,
    ):
        with T.Kernel(T.ceildiv(max(count, 1), tile), worlds) as (bx, world):
            I = T.make_tensor(
                AllI.access_ptr("rw", offset=world * (ni)), (ni,), "int32"
            )
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * (nf)), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
            )
            Tree = T.make_tensor(
                AllTree.access_ptr("rw", offset=world * ((nn) * (4))), (nn, 4), "int32"
            )
            Level = T.make_tensor(
                AllLevel.access_ptr("rw", offset=world * (max(count, 1))),
                (max(count, 1),),
                "int32",
            )
            Bounds = T.make_tensor(
                AllBounds.access_ptr("rw", offset=world * ((nn) * (2) * (3))),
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
                                    init=I[I[Field.tri_indices] + primitive * 3 + h]
                                    if kind == 0
                                    else I[
                                        I[Field.edge_indices] + primitive * 4 + h + 2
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


@jit
def make_query(
    n: int,
    ne: int,
    ni: int,
    nf: int,
    nn: int,
    cap: int,
    kind: int,
    tile: int = 128,
    worlds: int = 1,
    interleave: bool = False,
):
    jobs = n if kind == 0 else ne
    query_tile = max(1, tile // worlds) if interleave else tile
    world_tile = worlds if interleave else 1

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * (ni),), "int32"),
        AllF: T.Tensor((worlds * (nf),), "float32"),
        AllQ: T.Tensor((worlds * (n), 3), "float32"),
        AllRest: T.Tensor((worlds * (n), 3), "float32"),
        AllCount: T.Tensor((worlds * (3),), "int32"),
        AllKeys: T.Tensor((worlds * (cap), 3), "int32"),
        AllSettings: T.Tensor((worlds * (14),), "float32"),
        AllTree: T.Tensor((worlds * (nn), 4), "int32"),
        AllBounds: T.Tensor((worlds * (nn), 2, 3), "float32"),
        predict: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(max(jobs, 1), query_tile), 1 if interleave else worlds
        ) as (bx, batch_world):
            for query_index, world_index in T.Parallel(query_tile, world_tile):
                world = world_index if interleave else batch_world
                I = T.make_tensor(
                    AllI.access_ptr("rw", offset=world * (ni)), (ni,), "int32"
                )
                F = T.make_tensor(
                    AllF.access_ptr("rw", offset=world * (nf)), (nf,), "float32"
                )
                Q = T.make_tensor(
                    AllQ.access_ptr("rw", offset=world * ((n) * (3))), (n, 3), "float32"
                )
                Rest = T.make_tensor(
                    AllRest.access_ptr("rw", offset=world * ((n) * (3))),
                    (n, 3),
                    "float32",
                )
                Count = T.make_tensor(
                    AllCount.access_ptr("rw", offset=world * (3)), (3,), "int32"
                )
                Keys = T.make_tensor(
                    AllKeys.access_ptr("rw", offset=world * ((cap) * (3))),
                    (cap, 3),
                    "int32",
                )
                Settings = T.make_tensor(
                    AllSettings.access_ptr("rw", offset=world * (14)), (14,), "float32"
                )
                Tree = T.make_tensor(
                    AllTree.access_ptr("rw", offset=world * ((nn) * (4))),
                    (nn, 4),
                    "int32",
                )
                Bounds = T.make_tensor(
                    AllBounds.access_ptr("rw", offset=world * ((nn) * (2) * (3))),
                    (nn, 2, 3),
                    "float32",
                )
                left = T.alloc_var("int32", init=bx * query_tile + query_index)
                if left < jobs:
                    lo = T.alloc_local((3,), "float32")
                    hi = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        lo[k] = T.infinity("float32")
                        hi[k] = -T.infinity("float32")
                        for h in T.unroll(1 if kind == 0 else 2):
                            vertex = T.alloc_var(
                                "int32",
                                init=left
                                if kind == 0
                                else I[I[Field.edge_indices] + left * 4 + h + 2],
                            )
                            future = T.alloc_var(
                                "float32",
                                init=T.if_then_else(
                                    predict != 0,
                                    F[I[Field.inertia] + vertex * 3 + k],
                                    Q[vertex, k],
                                ),
                            )
                            lo[k] = T.min(lo[k], T.min(Q[vertex, k], future))
                            hi[k] = T.max(hi[k], T.max(Q[vertex, k], future))
                    node = T.alloc_var("int32", init=0)
                    while node < nn:
                        overlap = T.alloc_var("int32", init=1)
                        for k in T.unroll(3):
                            if (
                                lo[k] > Bounds[node, 1, k] + Settings[1]
                                or hi[k] < Bounds[node, 0, k] - Settings[1]
                            ):
                                overlap = 0
                        right = T.alloc_var("int32", init=Tree[node, 3])
                        if overlap != 0 and right >= 0:
                            emit_pair(
                                kind,
                                left,
                                right,
                                I,
                                F,
                                Q,
                                Rest,
                                Count,
                                Keys,
                                Settings,
                                predict,
                                cap,
                            )
                        if overlap != 0 and right < 0:
                            node += 1
                        else:
                            node = Tree[node, 2]

    return main
