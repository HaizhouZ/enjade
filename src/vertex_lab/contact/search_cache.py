# ruff: noqa: E741
"""Conservative broad-phase reuse. All validity decisions remain on device."""

from vertex_lab.aot.declarations import variants
from vertex_lab.common.types import SearchCache
import tilelang.language.common as T
from vertex_lab.model.body_math import pair_ownership
from vertex_lab.common.fields import Field
from vertex_lab.solver.integration import pair_geometry
from vertex_lab.contact.spatial import edge_direction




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
                result[0],
                Dirty[world, I[I[Field.surface_edge_indices] + 4 * left + j + 2]],
            )
            result[0] = T.max(
                result[0],
                Dirty[world, I[I[Field.surface_edge_indices] + 4 * right + j + 2]],
            )


@T.macro
def queue_leaf(
    kind,
    left,
    right,
    I,
    Count,
    world,
    capacity,
    Rows,
    Sizes,
    output_left=None,
    output_right=None,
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
        row = T.alloc_var("int32", init=T.atomic_add(Sizes[world], 1, return_prev=True))
        if row < capacity:
            Rows[world, row, 0] = left if output_left is None else output_left
            Rows[world, row, 1] = right if output_right is None else output_right
        else:
            T.atomic_or(Count[2], 5)


@variants((0, False, 128), (1, False, 128), (0, True, 128), (1, True, 128))
def group_query_program(kind, tight_leaves=False, tile=128):
    worlds, n, ni, nf, nn, cap, cache_cap, total_nodes = (
        T.dynamic(x)
        for x in ("worlds", "n", "ni", "nf", "nn", "cap", "cache_cap", "total_nodes")
    )
    interleave = False
    query_tile = tile
    world_tile = 1

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllRest: T.Tensor((worlds, n, 3), "float32"),
        ArgAllCount: T.Tensor((worlds, 3), "int32"),
        ArgAllKeys: T.Tensor((worlds, cap, 2), "int32"),
        ArgAllSettings: T.Tensor((worlds, 14), "float32"),
        ArgAllTree: T.Tensor((worlds, nn, 4), "int32"),
        ArgAllBounds: T.Tensor((worlds, nn, 2, 3), "float32"),
        Cache: T.Tensor((worlds, cache_cap, 4), "int32"),
        Axes: T.Tensor((worlds, cache_cap, 4), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
        predict: T.int32,
        QueryLeafPairs: T.Tensor((worlds, cache_cap, 2), "int32"),
        QuerySizes: T.Tensor((worlds,), "int32"),
        jobs: T.int32,
        node_offset: T.int32,
        QueryIds: T.Tensor((worlds, T.dynamic("query_count")), "int32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllRest = T.make_tensor(ArgAllRest.access_ptr("rw"), (worlds * n, 3), "float32")
        AllCount = T.make_tensor(ArgAllCount.access_ptr("rw"), (worlds * 3,), "int32")
        AllSettings = T.make_tensor(
            ArgAllSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        AllTree = T.make_tensor(ArgAllTree.access_ptr("rw"), (worlds * nn, 4), "int32")
        AllBounds = T.make_tensor(
            ArgAllBounds.access_ptr("rw"), (worlds * nn, 2, 3), "float32"
        )
        with T.Kernel(
            T.ceildiv(T.max(jobs, 1), query_tile), 1 if interleave else worlds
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
                if (
                    left < jobs
                    and (kind != 0 or left < I[Field.collision_vertex_count])
                    and Control[world, 0] != 0
                ):
                    own_node = T.alloc_var("int32", init=-1)
                    if kind == 1:
                        own_node = QueryIds[world, jobs + left] - 1
                    left = QueryIds[world, left]
                    query_dirty = T.alloc_var("int32", init=0)
                    for h in T.unroll(1 if kind == 0 else 2):
                        v = (
                            left
                            if kind == 0
                            else I[I[Field.surface_edge_indices] + left * 4 + h + 2]
                        )
                        query_dirty = T.max(query_dirty, Dirty[world, v])
                    if kind == 1:
                        query_dirty = T.max(
                            query_dirty, NodeDirty[world, node_offset + own_node]
                        )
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
                                    Q[vertex, k],
                                ),
                            )
                            lo[k] = T.min(lo[k], T.min(Q[vertex, k], future))
                            hi[k] = T.max(hi[k], T.max(Q[vertex, k], future))
                        if kind == 1:
                            lo[k] = Bounds[own_node, 0, k]
                            hi[k] = Bounds[own_node, 1, k]
                    node = T.alloc_var("int32", init=own_node + 1 if kind == 1 else 0)
                    while node < nn:
                        overlap = T.alloc_var("int32", init=1)
                        if (
                            query_dirty == 0
                            and NodeDirty[world, node_offset + node] == 0
                        ):
                            overlap = 0
                        for k in T.unroll(3):
                            pad_scale = T.alloc_var(
                                "float32", init=F[I[Field.length_scale]]
                            )
                            if kind == 1:
                                pad_scale = T.max(
                                    pad_scale,
                                    T.max(
                                        T.max(T.abs(lo[k]), T.abs(hi[k])),
                                        T.max(
                                            T.abs(Bounds[node, 0, k]),
                                            T.abs(Bounds[node, 1, k]),
                                        ),
                                    ),
                                )
                            if lo[k] > Bounds[node, 1, k] + Settings[
                                1
                            ] + 2 * slack + 1e-06 * T.max(
                                pad_scale, T.abs(lo[k])
                            ) or hi[k] < Bounds[node, 0, k] - Settings[
                                1
                            ] - 2 * slack - 1e-06 * T.max(pad_scale, T.abs(hi[k])):
                                overlap = 0
                        right = T.alloc_var("int32", init=Tree[node, 3])
                        if tight_leaves and kind == 0 and overlap != 0 and right >= 0:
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
                                            I[Field.surface_edge_indices]
                                            + right * 4
                                            + h
                                            + 2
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
                            if kind == 1:
                                queue_leaf(
                                    kind,
                                    left,
                                    right,
                                    I,
                                    Count,
                                    world,
                                    cache_cap,
                                    QueryLeafPairs,
                                    QuerySizes,
                                    own_node,
                                    node,
                                )
                            else:
                                queue_leaf(
                                    kind,
                                    left,
                                    right,
                                    I,
                                    Count,
                                    world,
                                    cache_cap,
                                    QueryLeafPairs,
                                    QuerySizes,
                                )
                        if overlap != 0 and right < 0:
                            node += 1
                        else:
                            node = Tree[node, 2]

    return main


@T.macro
def filter_cache_pair(cache, kind, left, right, world, cap, slack, predict, triangles):
    ids = T.alloc_local((4,), "int32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = cache.integers[cache.integers[Field.surface_tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = cache.integers[cache.integers[Field.surface_edge_indices] + left * 4 + h + 2]
            ids[h + 2] = cache.integers[cache.integers[Field.surface_edge_indices] + right * 4 + h + 2]
    ownership = T.alloc_local((2,), "int32")
    pair_ownership(cache.integers, ids, ownership)
    valid = T.alloc_var("int32", init=1 - ownership[0])
    for a in T.unroll(1 if kind == 0 else 2):
        for b in T.unroll(1 if kind == 0 else 2, 4):
            if ids[a] == ids[b]:
                valid = 0
    if valid != 0 and ownership[1] != 0 and cache.settings[8] > 0:
        xr = T.alloc_local((4, 3), "float32")
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        for h in T.unroll(4):
            for k in T.unroll(3):
                xr[h, k] = cache.rest[ids[h], k]
        pair_geometry(
            kind,
            xr,
            weights,
            normal,
            distance,
        )
        if distance[0] < cache.settings[8]:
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
                x[h, k] = cache.positions[ids[h], k]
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
        separating_gap(kind, ids, cache.positions, axis, gap, scale, cache.scalars[cache.integers[Field.length_scale]])
        length = T.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
        one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
        if predict == 0 and gap[0] > cache.settings[
            1
        ] * length + 2 * slack * one_norm + 1e-06 * scale[0] * T.max(1.0, one_norm):
            valid = 0
    if valid != 0:
        row = T.alloc_var(
            "int32", init=T.atomic_add(cache.control[world, 1], 1, return_prev=True)
        )
        if row < cap:
            primary = T.if_then_else(kind == 0, right, triangles + left)
            cache.entries[world, row, 3] = T.if_then_else(kind == 0, left, right)
            cache.groups[world, row, 0] = primary
            cache.groups[world, row, 1] = T.atomic_add(
                cache.group_counts[world, primary], 1, return_prev=True
            )
            for k in T.unroll(3):
                cache.entries[world, row, k] = T.reinterpret(axis[k], "int32")
        else:
            T.atomic_or(cache.count[2], 5)


@variants((0, 128), (1, 128))
def group_pair_filter_program(kind, tile=128):
    worlds, n, ni, nf, nn, cap, cache_cap, total_nodes, groups = (
        T.dynamic(x)
        for x in (
            "worlds",
            "n",
            "ni",
            "nf",
            "nn",
            "cap",
            "cache_cap",
            "total_nodes",
            "groups",
        )
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllRest: T.Tensor((worlds, n, 3), "float32"),
        ArgAllCount: T.Tensor((worlds, 3), "int32"),
        ArgAllKeys: T.Tensor((worlds, cap, 2), "int32"),
        ArgAllSettings: T.Tensor((worlds, 14), "float32"),
        ArgAllTree: T.Tensor((worlds, nn, 4), "int32"),
        ArgAllBounds: T.Tensor((worlds, nn, 2, 3), "float32"),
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
        jobs: T.int32,
        triangles: T.int32,
        tight_leaves: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllRest = T.make_tensor(ArgAllRest.access_ptr("rw"), (worlds * n, 3), "float32")
        AllCount = T.make_tensor(ArgAllCount.access_ptr("rw"), (worlds * 3,), "int32")
        AllSettings = T.make_tensor(
            ArgAllSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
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
            Tree = T.make_tensor(
                ArgAllTree.access_ptr("rw", offset=world * nn * 4), (nn, 4), "int32"
            )
            Bounds = T.make_tensor(
                ArgAllBounds.access_ptr("rw", offset=world * nn * 6),
                (nn, 2, 3),
                "float32",
            )
            for step in T.serial(
                T.ceildiv(
                    T.min(QuerySizes[world], cache_cap) * (2 if kind == 1 else 1),
                    jobs * tile,
                )
            ):
                for j in T.Parallel(tile):
                    row = (step * jobs + bx) * tile + j
                    if row < T.min(QuerySizes[world], cache_cap) * (
                        2 if kind == 1 else 1
                    ):
                        left = T.alloc_var(
                            "int32",
                            init=QueryRows[world, row // (2 if kind == 1 else 1), 0],
                        )
                        right = T.alloc_var(
                            "int32",
                            init=QueryRows[world, row // (2 if kind == 1 else 1), 1],
                        )
                        accepted = T.alloc_local((1,), "int32")
                        accepted[0] = 1
                        if kind == 1:
                            own_node = T.alloc_var("int32", init=left)
                            node = T.alloc_var("int32", init=right)
                            left = Tree[own_node, 3]
                            right = Tree[node, 3]
                            ids = T.alloc_local((4,), "int32")
                            for h in T.unroll(2):
                                ids[h] = I[
                                    I[Field.surface_edge_indices] + 4 * left + h + 2
                                ]
                                ids[h + 2] = I[
                                    I[Field.surface_edge_indices] + 4 * right + h + 2
                                ]
                            edge_direction(
                                ids,
                                row % 2,
                                own_node,
                                node,
                                I,
                                F,
                                Q,
                                Bounds,
                                Dirty,
                                NodeDirty,
                                world,
                                total_nodes - nn,
                                predict,
                                Settings[1],
                                slack,
                                F[I[Field.length_scale]],
                                accepted,
                                tight=tight_leaves != 0,
                            )
                            original_left = T.alloc_var("int32", init=left)
                            left = T.if_then_else(row % 2 == 0, left, right)
                            right = T.if_then_else(row % 2 == 0, right, original_left)
                        if accepted[0] != 0:
                            filter_cache_pair(
                                SearchCache(
                                    integers=I,
                                    scalars=F,
                                    positions=Q,
                                    rest=Rest,
                                    settings=Settings,
                                    entries=Cache,
                                    axes=Axes,
                                    control=Control,
                                    count=Count,
                                    groups=GroupOfRaw,
                                    group_counts=GroupCounts,
                                ),
                                kind,
                                left,
                                right,
                                world,
                                cache_cap,
                                slack,
                                predict,
                                triangles,
                            )

    return main


@variants((0, 128), (1, 128))
def query_grow_program(kind, tile=128):
    worlds, n, ni, nn, leaves, total_nodes = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nn", "leaves", "total_nodes")
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgQ: T.Tensor((worlds, n, 3), "float32"),
        ArgTree: T.Tensor((worlds, nn, 4), "int32"),
        ArgLeaf: T.Tensor((worlds, leaves), "int32"),
        Parents: T.Tensor((worlds, nn), "int32"),
        ArgBounds: T.Tensor((worlds, nn, 2, 3), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
        QuerySizes: T.Tensor((worlds,), "int32"),
        node_offset: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Tree = T.make_tensor(ArgTree.access_ptr("rw"), (worlds * nn, 4), "int32")
        Bounds = T.make_tensor(
            ArgBounds.access_ptr("rw"), (worlds * nn, 2, 3), "float32"
        )
        Leaf = T.make_tensor(ArgLeaf.access_ptr("rw"), (worlds * leaves,), "int32")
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


@variants((0, False, 128), (1, False, 128), (0, True, 128), (1, True, 128))
def query_refit_program(kind, leaf, tile=128):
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
        QuerySizes: T.Tensor((worlds,), "int32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllTree = T.make_tensor(ArgAllTree.access_ptr("rw"), (worlds * nn, 4), "int32")
        AllBounds = T.make_tensor(
            ArgAllBounds.access_ptr("rw"), (worlds * nn, 2, 3), "float32"
        )
        AllLevel = T.make_tensor(
            ArgAllLevel.access_ptr("rw"), (worlds * count,), "int32"
        )
        with T.Kernel(T.ceildiv(count, tile), worlds) as (bx, world):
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
