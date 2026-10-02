# ruff: noqa: E741
"""Conservative broad-phase reuse. All validity decisions remain on device."""

import tilelang.language.common as T
from vertex_lab.tile_body_math import pair_ownership
from .fields import Field
from .tile_backend import jit
from .tile_runtime import pair_geometry


@T.macro
def separating_gap(kind, ids, Q, normal, gap, scale, length_scale=1.0):
    values = T.alloc_local((4,), "float32")
    scale[0] = length_scale
    for h in T.unroll(4):
        values[h] = 0.0
        for k in T.unroll(3):
            values[h] += Q[ids[h], k] * normal[k]
            scale[0] = T.max(scale[0], T.abs(Q[ids[h], k]))
    if kind == 0:
        lo_a = values[0]
        hi_a = values[0]
        lo_b = T.min(values[1], T.min(values[2], values[3]))
        hi_b = T.max(values[1], T.max(values[2], values[3]))
        gap[0] = T.max(lo_a - hi_b, lo_b - hi_a)
    else:
        gap[0] = T.max(
            T.min(values[0], values[1]) - T.max(values[2], values[3]),
            T.min(values[2], values[3]) - T.max(values[0], values[1]),
        )


@T.macro
def pair_dirty(kind, left, right, I, Dirty, world, result):
    result[0] = 0
    if kind == 0:
        result[0] = Dirty[world, left]
        for j in T.unroll(3):
            result[0] = T.max(
                result[0], Dirty[world, I[I[Field.surface_tri_indices] + 3 * right + j]]
            )
    else:
        for j in T.unroll(2):
            result[0] = T.max(
                result[0], Dirty[world, I[I[Field.surface_edge_indices] + 4 * left + j + 2]]
            )
            result[0] = T.max(
                result[0], Dirty[world, I[I[Field.surface_edge_indices] + 4 * right + j + 2]]
            )


@T.macro
def queue_leaf(kind, left, right, I, Count, world, capacity, Rows, Sizes):
    ids = T.alloc_local((4,), "int32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.surface_tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.surface_edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.surface_edge_indices] + right * 4 + h + 2]
    ownership = T.alloc_local((2,), "int32")
    pair_ownership(I, ids, ownership)
    valid = T.alloc_var("int32", init=1 - ownership[0])
    for a in T.unroll(1 if kind == 0 else 2):
        for b in T.unroll(1 if kind == 0 else 2, 4):
            if ids[a] == ids[b]:
                valid = 0
    if valid != 0:
        row = T.alloc_var("int32", init=T.atomic_add(Sizes[world], 1, return_prev=True))
        if row < capacity:
            Rows[world, row, 0] = left
            Rows[world, row, 1] = right
        else:
            T.atomic_or(Count[2], 5)


@jit
def make_group_query(
    cache_cap,
    cap,
    interleave,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    node_offset,
    tile,
    total_nodes,
    worlds,
    tight_leaves=False,
):
    jobs = n if kind == 0 else ne
    query_tile = max(1, tile // worlds) if interleave else tile
    world_tile = worlds if interleave else 1

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllRest: T.Tensor((worlds * n, 3), "float32"),
        AllCount: T.Tensor((worlds * 3,), "int32"),
        AllKeys: T.Tensor((worlds * cap, 3), "int32"),
        AllSettings: T.Tensor((worlds * 14,), "float32"),
        AllTree: T.Tensor((worlds * nn, 4), "int32"),
        AllBounds: T.Tensor((worlds * nn, 2, 3), "float32"),
        Cache: T.Tensor((worlds, cache_cap, 4), "int32"),
        Axes: T.Tensor((worlds, cache_cap, 4), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
        predict: T.int32,
        QueryRows: T.Tensor((worlds, cache_cap, 2), "int32"),
        QuerySizes: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(
            T.ceildiv(max(jobs, 1), query_tile), 1 if interleave else worlds
        ) as (bx, batch_world):
            for query_index, world_index in T.Parallel(query_tile, world_tile):
                world = world_index if interleave else batch_world
                I = T.make_tensor(
                    AllI.access_ptr("rw", offset=world * ni), (ni,), "int32"
                )
                F = T.make_tensor(
                    AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
                )
                Q = T.make_tensor(
                    AllQ.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
                )
                T.make_tensor(
                    AllRest.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
                )
                Count = T.make_tensor(
                    AllCount.access_ptr("rw", offset=world * 3), (3,), "int32"
                )
                Settings = T.make_tensor(
                    AllSettings.access_ptr("rw", offset=world * 14), (14,), "float32"
                )
                Tree = T.make_tensor(
                    AllTree.access_ptr("rw", offset=world * (nn * 4)), (nn, 4), "int32"
                )
                Bounds = T.make_tensor(
                    AllBounds.access_ptr("rw", offset=world * (nn * 2 * 3)),
                    (nn, 2, 3),
                    "float32",
                )
                left = T.alloc_var("int32", init=bx * query_tile + query_index)
                if left < jobs and Control[world, 0] != 0:
                    query_dirty = T.alloc_var("int32", init=0)
                    for h in T.unroll(1 if kind == 0 else 2):
                        v = (
                            left
                            if kind == 0
                            else I[I[Field.surface_edge_indices] + left * 4 + h + 2]
                        )
                        query_dirty = T.max(query_dirty, Dirty[world, v])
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
                                else I[I[Field.surface_edge_indices] + left * 4 + h + 2],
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
                        if (
                            query_dirty == 0
                            and NodeDirty[world, node_offset + node] == 0
                        ):
                            overlap = 0
                        for k in T.unroll(3):
                            if lo[k] > Bounds[node, 1, k] + Settings[
                                1
                            ] + 2 * slack + 1e-06 * T.max(
                                F[I[Field.length_scale]], T.abs(lo[k])
                            ) or hi[k] < Bounds[node, 0, k] - Settings[
                                1
                            ] - 2 * slack - 1e-06 * T.max(
                                F[I[Field.length_scale]], T.abs(hi[k])
                            ):
                                overlap = 0
                        right = T.alloc_var("int32", init=Tree[node, 3])
                        if tight_leaves and overlap != 0 and right >= 0:
                            # Grow-only tree bounds include obsolete space. Admit
                            # pairs using current covered positions before the queue.
                            for k in T.unroll(3):
                                rlo = T.alloc_var("float32", init=T.infinity("float32"))
                                rhi = T.alloc_var(
                                    "float32", init=-T.infinity("float32")
                                )
                                for h in T.unroll(3 if kind == 0 else 2):
                                    leaf_vertex = (
                                        I[I[Field.surface_tri_indices] + right * 3 + h]
                                        if kind == 0
                                        else I[
                                            I[Field.surface_edge_indices] + right * 4 + h + 2
                                        ]
                                    )
                                    leaf_future = T.if_then_else(
                                        predict != 0,
                                        F[I[Field.inertia] + leaf_vertex * 3 + k],
                                        Q[leaf_vertex, k],
                                    )
                                    rlo = T.min(
                                        rlo, T.min(Q[leaf_vertex, k], leaf_future)
                                    )
                                    rhi = T.max(
                                        rhi, T.max(Q[leaf_vertex, k], leaf_future)
                                    )
                                padding = (
                                    Settings[1]
                                    + 3 * slack
                                    + 1e-6
                                    * T.max(
                                        F[I[Field.length_scale]],
                                        T.max(
                                            T.max(T.abs(lo[k]), T.abs(hi[k])),
                                            T.max(T.abs(rlo), T.abs(rhi)),
                                        ),
                                    )
                                )
                                if lo[k] > rhi + padding or hi[k] < rlo - padding:
                                    overlap = 0
                        if overlap != 0 and right >= 0:
                            queue_leaf(
                                kind,
                                left,
                                right,
                                I,
                                Count,
                                world,
                                cache_cap,
                                QueryRows,
                                QuerySizes,
                            )
                        if overlap != 0 and right < 0:
                            node += 1
                        else:
                            node = Tree[node, 2]

    return main


@T.macro
def filter_cache_pair(
    kind,
    left,
    right,
    I,
    F,
    Q,
    Rest,
    Settings,
    Cache,
    Axes,
    Control,
    Count,
    world,
    cap,
    slack,
    predict,
    GroupOfRaw,
    GroupCounts,
    triangles,
):
    ids = T.alloc_local((4,), "int32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.surface_tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.surface_edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.surface_edge_indices] + right * 4 + h + 2]
    ownership = T.alloc_local((2,), "int32")
    pair_ownership(I, ids, ownership)
    valid = T.alloc_var("int32", init=1 - ownership[0])
    for a in T.unroll(1 if kind == 0 else 2):
        for b in T.unroll(1 if kind == 0 else 2, 4):
            if ids[a] == ids[b]:
                valid = 0
    if valid != 0 and ownership[1] != 0 and Settings[8] > 0:
        xr = T.alloc_local((4, 3), "float32")
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        for h in T.unroll(4):
            for k in T.unroll(3):
                xr[h, k] = Rest[ids[h], k]
        pair_geometry(
            kind,
            xr,
            weights,
            normal,
            distance,
        )
        if distance[0] < Settings[8]:
            valid = 0
    axis = T.alloc_local((3,), "float32")
    if valid != 0:
        x = T.alloc_local((4, 3), "float32")
        weights_now = T.alloc_local((4,), "float32")
        distance_now = T.alloc_local((1,), "float32")
        gap = T.alloc_local((1,), "float32")
        scale = T.alloc_local((1,), "float32")
        for h in T.unroll(4):
            for k in T.unroll(3):
                x[h, k] = Q[ids[h], k]
        pair_geometry(
            kind,
            x,
            weights_now,
            axis,
            distance_now,
        )
        for k in T.unroll(3):
            axis[k] = T.if_then_else(
                T.abs(axis[k]) < T.infinity("float32"), axis[k], 0.0
            )
        separating_gap(kind, ids, Q, axis, gap, scale, F[I[Field.length_scale]])
        length = T.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
        one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
        if predict == 0 and gap[0] > Settings[
            1
        ] * length + 2 * slack * one_norm + 1e-06 * scale[0] * T.max(1.0, one_norm):
            valid = 0
    if valid != 0:
        row = T.alloc_var(
            "int32", init=T.atomic_add(Control[world, 1], 1, return_prev=True)
        )
        if row < cap:
            primary = T.if_then_else(kind == 0, right, triangles + left)
            Cache[world, row, 3] = T.if_then_else(kind == 0, left, right)
            GroupOfRaw[world, row, 0] = primary
            GroupOfRaw[world, row, 1] = T.atomic_add(
                GroupCounts[world, primary], 1, return_prev=True
            )
            for k in T.unroll(3):
                Cache[world, row, k] = T.reinterpret(axis[k], "int32")
        else:
            T.atomic_or(Count[2], 5)


@jit
def make_group_pair_filter(
    cache_cap,
    cap,
    groups,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    tile,
    total_nodes,
    triangles,
    worlds,
):
    jobs = T.ceildiv(n if kind == 0 else ne, tile)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllRest: T.Tensor((worlds * n, 3), "float32"),
        AllCount: T.Tensor((worlds * 3,), "int32"),
        AllKeys: T.Tensor((worlds * cap, 3), "int32"),
        AllSettings: T.Tensor((worlds * 14,), "float32"),
        AllTree: T.Tensor((worlds * nn, 4), "int32"),
        AllBounds: T.Tensor((worlds * nn, 2, 3), "float32"),
        Cache: T.Tensor((worlds, cache_cap, 4), "int32"),
        Axes: T.Tensor((worlds, cache_cap, 4), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
        predict: T.int32,
        QueryRows: T.Tensor((worlds, cache_cap, 2), "int32"),
        QuerySizes: T.Tensor((worlds,), "int32"),
        GroupOfRaw: T.Tensor((worlds, cache_cap, 2), "int32"),
        GroupCounts: T.Tensor((worlds, groups), "int32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Rest = T.make_tensor(
                AllRest.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Count = T.make_tensor(
                AllCount.access_ptr("rw", offset=world * 3), (3,), "int32"
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * 14), (14,), "float32"
            )
            for step in T.serial(
                T.ceildiv(T.min(QuerySizes[world], cache_cap), jobs * tile)
            ):
                for j in T.Parallel(tile):
                    row = (step * jobs + bx) * tile + j
                    if row < T.min(QuerySizes[world], cache_cap):
                        filter_cache_pair(
                            kind,
                            QueryRows[world, row, 0],
                            QueryRows[world, row, 1],
                            I,
                            F,
                            Q,
                            Rest,
                            Settings,
                            Cache,
                            Axes,
                            Control,
                            Count,
                            world,
                            cache_cap,
                            slack,
                            predict,
                            GroupOfRaw,
                            GroupCounts,
                            triangles,
                        )

    return main


@jit
def make_query_grow(kind, leaves, n, ni, nn, node_offset, tile, total_nodes, worlds):

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        Q: T.Tensor((worlds * n, 3), "float32"),
        Tree: T.Tensor((worlds * nn, 4), "int32"),
        Leaf: T.Tensor((worlds * leaves,), "int32"),
        Parents: T.Tensor((worlds, nn), "int32"),
        Bounds: T.Tensor((worlds * nn, 2, 3), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
        QuerySizes: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(T.ceildiv(leaves, tile), worlds) as (bx, world):
            if bx == 0:
                QuerySizes[world] = 0
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            for j in T.Parallel(tile):
                item = bx * tile + j
                if item < leaves and Control[world, 0] != 0:
                    node = T.alloc_var("int32", init=Leaf[world * leaves + item])
                    primitive = Tree[world * nn + node, 3]
                    changed = T.alloc_var("int32", init=0)
                    for h in T.unroll(3 if kind == 0 else 2):
                        v = (
                            I[I[Field.surface_tri_indices] + primitive * 3 + h]
                            if kind == 0
                            else I[I[Field.surface_edge_indices] + primitive * 4 + h + 2]
                        )
                        changed = T.max(changed, Dirty[world, v])
                    if changed != 0:
                        lo = T.alloc_local((3,), "float32")
                        hi = T.alloc_local((3,), "float32")
                        for k in T.unroll(3):
                            lo[k] = T.infinity("float32")
                            hi[k] = -T.infinity("float32")
                            for h in T.unroll(3 if kind == 0 else 2):
                                v = (
                                    I[I[Field.surface_tri_indices] + primitive * 3 + h]
                                    if kind == 0
                                    else I[
                                        I[Field.surface_edge_indices] + primitive * 4 + h + 2
                                    ]
                                )
                                lo[k] = T.min(lo[k], Q[world * n + v, k])
                                hi[k] = T.max(hi[k], Q[world * n + v, k])
                        outside = T.alloc_var("int32", init=0)
                        for k in T.unroll(3):
                            if (
                                lo[k] < Bounds[world * nn + node, 0, k]
                                or hi[k] > Bounds[world * nn + node, 1, k]
                            ):
                                outside = 1
                            lo[k] -= slack
                            hi[k] += slack
                        while node >= 0:
                            T.atomic_or(NodeDirty[world, node_offset + node], 1)
                            if outside != 0:
                                for k in T.unroll(3):
                                    T.atomic_min(Bounds[world * nn + node, 0, k], lo[k])
                                    T.atomic_max(Bounds[world * nn + node, 1, k], hi[k])
                            node = Parents[world, node]

    return main


@jit
def make_query_refit(count, kind, leaf, n, nf, ni, nn, tile, worlds):

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllTree: T.Tensor((worlds * nn, 4), "int32"),
        AllLevel: T.Tensor((worlds * max(count, 1),), "int32"),
        AllBounds: T.Tensor((worlds * nn, 2, 3), "float32"),
        predict: T.int32,
        QuerySizes: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(T.ceildiv(max(count, 1), tile), worlds) as (bx, world):
            if bx == 0:
                QuerySizes[world] = 0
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
                AllLevel.access_ptr("rw", offset=world * max(count, 1)),
                (max(count, 1),),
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
                                    init=I[I[Field.surface_tri_indices] + primitive * 3 + h]
                                    if kind == 0
                                    else I[
                                        I[Field.surface_edge_indices] + primitive * 4 + h + 2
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
