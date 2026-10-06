# ruff: noqa: E741
"""Conservative broad-phase reuse. All validity decisions remain on device."""

import tilelang.language.common as T
import torch
from vertex_lab.tile_warp_contact import warp_increment
from vertex_lab.tile_body_math import pair_ownership
from vertex_lab.fields import Field
from .radius import local_pair_radius
from vertex_lab.tile_backend import jit, grouped_jit
from .tile_runtime import pair_geometry


@T.macro
def separating_gap(kind, ids, Q, normal, gap, scale):
    values = T.alloc_local((4,), "float32")
    scale[0] = 1.0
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
                result[0],
                Dirty[world, I[I[Field.surface_edge_indices] + 4 * left + j + 2]],
            )
            result[0] = T.max(
                result[0],
                Dirty[world, I[I[Field.surface_edge_indices] + 4 * right + j + 2]],
            )


@T.macro
def queue_leaf(
    kind, left, right, I, Count, world, capacity, Rows, Sizes, aggregate=False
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
    if valid != 0:
        row = T.alloc_var("int32", init=0)
        if aggregate:
            reserved = T.alloc_local((1,), "int32")
            warp_increment(Sizes, world, reserved)
            row = reserved[0]
        else:
            row = T.atomic_add(Sizes[world], 1, return_prev=True)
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
    curved=False,
):
    jobs = n if kind == 0 else ne
    aggregate = n <= 1024 and torch.cuda.get_device_capability()[0] >= 8
    query_lanes = 32 if n <= 1024 and not interleave else 1
    query_tile = (max(1, tile // worlds) if interleave else tile) // query_lanes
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
        Motion: T.Tensor((worlds, n), "float32"),
        Physical: T.Tensor((worlds * 14,), "float32"),
        Delta: T.Tensor((worlds, n, 4 if curved else 3), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(max(jobs, 1), query_tile), 1 if interleave else worlds
        ) as (bx, batch_world):
            for query_index, world_index, node_lane in T.Parallel(
                query_tile, world_tile, query_lanes
            ):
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
                _settings = T.make_tensor(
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
                                else I[
                                    I[Field.surface_edge_indices] + left * 4 + h + 2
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
                            lo[k] = T.min(
                                lo[k],
                                T.min(Q[vertex, k], future)
                                - (Delta[world, vertex, 3] if curved else 0),
                            )
                            hi[k] = T.max(
                                hi[k],
                                T.max(Q[vertex, k], future)
                                + (Delta[world, vertex, 3] if curved else 0),
                            )
                    node = T.alloc_var("int32", init=node_lane)
                    while node < nn:
                        overlap = T.alloc_var("int32", init=1)
                        if (
                            query_dirty == 0
                            and NodeDirty[world, node_offset + node] == 0
                        ):
                            overlap = 0
                        right = T.alloc_var("int32", init=Tree[node, 3])
                        if query_lanes > 1 and right < 0:
                            overlap = 0
                        radius = T.alloc_local((1,), "float32")
                        radius[0] = Physical[world * 14 + 1]
                        for k in T.unroll(3):
                            if lo[k] > Bounds[node, 1, k] + radius[
                                0
                            ] + 2 * slack + 1e-06 * T.max(1.0, T.abs(lo[k])) or hi[
                                k
                            ] < Bounds[node, 0, k] - radius[
                                0
                            ] - 2 * slack - 1e-06 * T.max(1.0, T.abs(hi[k])):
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
                                aggregate,
                            )
                        if query_lanes > 1:
                            node += query_lanes
                        elif overlap != 0 and right < 0:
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
    Motion,
    physical_margin,
    aggregate=False,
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
    radius = T.alloc_local((1,), "float32")
    local_pair_radius(kind, left, right, I, Motion, world, physical_margin, radius)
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
        pair_geometry(kind, xr, weights, normal, distance, F[I[Field.dat_eps]])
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
        pair_geometry(kind, x, weights_now, axis, distance_now, F[I[Field.dat_eps]])
        for k in T.unroll(3):
            axis[k] = T.if_then_else(
                T.abs(axis[k]) < T.infinity("float32"), axis[k], 0.0
            )
        separating_gap(kind, ids, Q, axis, gap, scale)
        length = T.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
        one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
        if predict == 0 and gap[0] > radius[
            0
        ] * length + 2 * slack * one_norm + 1e-06 * scale[0] * T.max(1.0, one_norm):
            valid = 0
    if valid != 0:
        row = T.alloc_var("int32", init=0)
        if aggregate:
            counter = T.make_tensor(
                Control.access_ptr("rw", offset=world * 6), (6,), "int32"
            )
            reserved = T.alloc_local((1,), "int32")
            warp_increment(counter, 1, reserved)
            row = reserved[0]
        else:
            row = T.atomic_add(Control[world, 1], 1, return_prev=True)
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
    aggregate = n <= 1024 and torch.cuda.get_device_capability()[0] >= 8
    jobs = T.ceildiv(n if kind == 0 else ne, tile)
    if n <= 1024:
        jobs = max(jobs, min(T.ceildiv(cache_cap, tile), max(1, 128 // worlds)))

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
        Motion: T.Tensor((worlds, n), "float32"),
        Physical: T.Tensor((worlds * 14,), "float32"),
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
                            Motion,
                            Physical[world * 14 + 1],
                            aggregate,
                        )

    return main


@jit
def make_query_grow(
    kind,
    leaves,
    n,
    ni,
    nn,
    node_offset,
    tile,
    total_nodes,
    worlds,
    depth,
    curved=False,
):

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
        Delta: T.Tensor((worlds, n, 4 if curved else 3), "float32"),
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
                            else I[
                                I[Field.surface_edge_indices] + primitive * 4 + h + 2
                            ]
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
                                        I[Field.surface_edge_indices]
                                        + primitive * 4
                                        + h
                                        + 2
                                    ]
                                )
                                x = Q[world * n + v, k]
                                end = x + Delta[world, v, k]
                                lo[k] = T.min(
                                    lo[k],
                                    T.min(x, end)
                                    - (Delta[world, v, 3] if curved else 0),
                                )
                                hi[k] = T.max(
                                    hi[k],
                                    T.max(x, end)
                                    + (Delta[world, v, 3] if curved else 0),
                                )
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


@T.macro
def grow_level(Box, Flags, Tree, Levels, world, nn, count, start, level, packed):
    for entry in T.Parallel(T.ceildiv(count, 32) * 32):
        parent_node = T.alloc_var("int32", init=entry)
        if packed:
            if entry < count:
                parent_node = Levels[world, start + entry]
        if (
            entry < count
            and parent_node < nn
            and (packed or Levels[world, parent_node] == level)
        ):
            child_a = Tree[world * nn + parent_node, 0]
            child_b = Tree[world * nn + parent_node, 1]
            for k in T.unroll(3):
                Box[parent_node, 0, k] = T.min(
                    Box[parent_node, 0, k],
                    T.min(Box[child_a, 0, k], Box[child_b, 0, k]),
                )
                Box[parent_node, 1, k] = T.max(
                    Box[parent_node, 1, k],
                    T.max(Box[child_a, 1, k], Box[child_b, 1, k]),
                )
            Flags[parent_node] = Flags[parent_node] | Flags[child_a] | Flags[child_b]
    T.sync_threads()


def grow_levels(Box, Flags, Tree, Levels, world, nn, lengths, offsets, packed):
    # Python planning loop emits fixed-size IR phases; no runtime all-node scan.
    for level in range(1, len(lengths)):
        grow_level(
            Box,
            Flags,
            Tree,
            Levels,
            world,
            nn,
            lengths[level],
            offsets[level],
            level,
            packed,
        )


@grouped_jit
def make_query_grow_small(
    kind,
    leaves,
    n,
    ni,
    nn,
    node_offset,
    tile,
    total_nodes,
    worlds,
    depth,
    curved=False,
    level_lengths=None,
):

    padded = 1 << (int(nn) - 1).bit_length()
    lengths = tuple(level_lengths) if level_lengths is not None else (padded,) * depth
    offsets = tuple(sum(lengths[:level]) for level in range(depth))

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
        Delta: T.Tensor((worlds, n, 4 if curved else 3), "float32"),
        Levels: T.Tensor((worlds, nn), "int32"),
    ):
        with T.Kernel(worlds, threads=128) as world:
            Box = T.alloc_shared((padded, 2, 3), "float32")
            Flags = T.alloc_shared((padded,), "int32")
            for once in T.Parallel(1):
                QuerySizes[world] = 0
            if Control[world, 0] != 0:
                for node, side, k in T.Parallel(padded, 2, 3):
                    Box[node, side, k] = T.if_then_else(
                        node < nn, Bounds[world * nn + node, side, k], 0.0
                    )
                for node in T.Parallel(padded):
                    Flags[node] = T.if_then_else(
                        node < nn, NodeDirty[world, node_offset + node], 0
                    )
                T.sync_threads()
                I = T.make_tensor(
                    AllI.access_ptr("rw", offset=world * ni), (ni,), "int32"
                )
                for item in T.Parallel(leaves):
                    if item < leaves and Control[world, 0] != 0:
                        leaf_node = T.alloc_var(
                            "int32", init=Leaf[world * leaves + item]
                        )
                        primitive = Tree[world * nn + leaf_node, 3]
                        changed = T.alloc_var("int32", init=0)
                        for h in T.unroll(3 if kind == 0 else 2):
                            v = (
                                I[I[Field.surface_tri_indices] + primitive * 3 + h]
                                if kind == 0
                                else I[
                                    I[Field.surface_edge_indices]
                                    + primitive * 4
                                    + h
                                    + 2
                                ]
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
                                        I[
                                            I[Field.surface_tri_indices]
                                            + primitive * 3
                                            + h
                                        ]
                                        if kind == 0
                                        else I[
                                            I[Field.surface_edge_indices]
                                            + primitive * 4
                                            + h
                                            + 2
                                        ]
                                    )
                                    x = Q[world * n + v, k]
                                    end = x + Delta[world, v, k]
                                    lo[k] = T.min(
                                        lo[k],
                                        T.min(x, end)
                                        - (Delta[world, v, 3] if curved else 0),
                                    )
                                    hi[k] = T.max(
                                        hi[k],
                                        T.max(x, end)
                                        + (Delta[world, v, 3] if curved else 0),
                                    )
                            outside = T.alloc_var("int32", init=0)
                            for k in T.unroll(3):
                                if (
                                    lo[k] < Bounds[world * nn + leaf_node, 0, k]
                                    or hi[k] > Bounds[world * nn + leaf_node, 1, k]
                                ):
                                    outside = 1
                                lo[k] -= slack
                                hi[k] += slack
                            Flags[leaf_node] = 1
                            if outside != 0:
                                for k in T.unroll(3):
                                    Box[leaf_node, 0, k] = T.min(
                                        Box[leaf_node, 0, k], lo[k]
                                    )
                                    Box[leaf_node, 1, k] = T.max(
                                        Box[leaf_node, 1, k], hi[k]
                                    )
                T.sync_threads()
                grow_levels(
                    Box,
                    Flags,
                    Tree,
                    Levels,
                    world,
                    nn,
                    lengths,
                    offsets,
                    level_lengths is not None,
                )
                for node, side, k in T.Parallel(padded, 2, 3):
                    if node < nn:
                        Bounds[world * nn + node, side, k] = Box[node, side, k]
                for node in T.Parallel(padded):
                    if node < nn:
                        NodeDirty[world, node_offset + node] = Flags[node]

    return main


@jit
def make_query_refit(count, kind, leaf, n, nf, ni, nn, tile, worlds, curved=False):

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
        Delta: T.Tensor((worlds, n, 4 if curved else 3), "float32"),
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
                                    T.min(Q[vertex, k], future)
                                    - (Delta[world, vertex, 3] if curved else 0),
                                )
                                hi = T.max(
                                    hi,
                                    T.max(Q[vertex, k], future)
                                    + (Delta[world, vertex, 3] if curved else 0),
                                )
                            Bounds[node, 0, k] = lo
                            Bounds[node, 1, k] = hi
                        else:
                            a = T.alloc_var("int32", init=Tree[node, 0])
                            b = T.alloc_var("int32", init=Tree[node, 1])
                            Bounds[node, 0, k] = T.min(Bounds[a, 0, k], Bounds[b, 0, k])
                            Bounds[node, 1, k] = T.max(Bounds[a, 1, k], Bounds[b, 1, k])

    return main
