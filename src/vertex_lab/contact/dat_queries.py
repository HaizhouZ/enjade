# ruff: noqa: E741
"""Conservative broad-phase reuse. All validity decisions remain on device."""

from vertex_lab.aot.declarations import variants
from vertex_lab.common.types import SearchCache
import tilelang.language.common as T
from vertex_lab.common.device import warp_increment
from vertex_lab.model.body_math import pair_ownership
from vertex_lab.common.fields import Field
from vertex_lab.contact.shape_bounds import local_pair_radius
from vertex_lab.contact.shape_bounds import (
    search_bound,
    vertex_shape,
    shape_pair_eligible,
)
from vertex_lab.contact.dat_contact import pair_geometry
from vertex_lab.contact.spatial import edge_direction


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
    aggregate=False,
    output_left=None,
    output_right=None,
    analytic=False,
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
    eligible = shape_pair_eligible(kind, left, right, I) if analytic else True
    valid = T.alloc_var("int32", init=T.int32(ownership[0] == 0 and eligible))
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
            Rows[world, row, 0] = left if output_left is None else output_left
            Rows[world, row, 1] = right if output_right is None else output_right
        else:
            T.atomic_or(Count[2], 5)


@variants(
    (0, False, 128, False),
    (0, True, 128, False),
    (1, False, 128, False),
    (1, True, 128, False),
    (0, False, 128, True),
    (0, True, 128, True),
    (1, False, 128, True),
    (1, True, 128, True),
)
def group_query_program(kind, curved=False, tile=128, analytic=False):
    worlds, ni, nf, n, cap, nn, cache_cap, total_nodes = (
        T.dynamic(name)
        for name in ("worlds", "ni", "nf", "n", "cap", "nn", "cache_cap", "total_nodes")
    )
    # A single layout per primitive operation, independent of batch extent.
    query_lanes = 8 if kind == 0 else 2
    query_tile = tile // query_lanes

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllRest: T.Tensor((worlds, n, 3), "float32"),
        AllCount: T.Tensor((worlds, 3), "int32"),
        AllKeys: T.Tensor((worlds, cap, 2), "int32"),
        AllSettings: T.Tensor((worlds, 14), "float32"),
        AllTree: T.Tensor((worlds, nn, 4), "int32"),
        AllBounds: T.Tensor((worlds, nn, 2, 3), "float32"),
        Cache: T.Tensor((worlds, cache_cap, 4), "int32"),
        Axes: T.Tensor((worlds, cache_cap, 4), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
        predict: T.int32,
        QueryLeafPairs: T.Tensor((worlds, cache_cap, 2), "int32"),
        QuerySizes: T.Tensor((worlds,), "int32"),
        Motion: T.Tensor((worlds, n), "float32"),
        Physical: T.Tensor((worlds, 14), "float32"),
        Delta: T.Tensor(
            (worlds, n, 10 if analytic else (4 if curved else 3)), "float32"
        ),
        jobs: T.int32,
        node_offset: T.int32,
        QueryPlan: T.Tensor((worlds, T.dynamic("plan_count"), 2), "int32"),
    ):
        # VT's eight subtrees benefit from aligned world lanes; EE retains
        # adjacent primitive ownership. The single-world layout is unchanged.
        with T.Kernel(
            T.ceildiv(
                T.max(jobs, 1),
                (
                    T.if_then_else(worlds == 1, query_tile, query_tile // 8)
                    if kind == 0
                    else query_tile
                ),
            ),
            T.ceildiv(worlds, 8 if kind == 0 else 1),
            threads=tile,
        ) as (
            bx,
            batch_world,
        ):
            for flat_lane in T.Parallel(tile):
                node_lane = flat_lane // query_tile
                query_index = (flat_lane % query_tile) >> (
                    T.if_then_else(worlds == 1, 0, 3) if kind == 0 else 0
                )
                world = (
                    (batch_world * 8 + (flat_lane & T.if_then_else(worlds == 1, 0, 7)))
                    if kind == 0
                    else batch_world
                )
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
                left = T.alloc_var(
                    "int32",
                    init=bx
                    * (
                        T.if_then_else(worlds == 1, query_tile, query_tile // 8)
                        if kind == 0
                        else query_tile
                    )
                    + query_index,
                )
                if (
                    world < worlds
                    and left < jobs
                    and (kind != 0 or left < I[Field.collision_vertex_count])
                    and Control[world, 0] != 0
                ):
                    own_node = T.alloc_var("int32", init=-1)
                    if kind == 1:
                        own_node = QueryPlan[world, left, 1] - 1
                    left = QueryPlan[world, left, 0]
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
                                    Q[vertex, k] + Delta[world, vertex, k],
                                ),
                            )
                            lo[k] = T.min(
                                lo[k],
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
                            hi[k] = T.max(
                                hi[k],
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
                        if kind == 1:
                            lo[k] = Bounds[own_node, 0, k]
                            hi[k] = Bounds[own_node, 1, k]
                    node = T.alloc_var(
                        "int32", init=QueryPlan[world, jobs + node_lane, 0]
                    )
                    stop = T.alloc_var(
                        "int32", init=QueryPlan[world, jobs + node_lane, 1]
                    )
                    if kind == 1:
                        node = T.max(node, own_node + 1)
                    while node < stop:
                        overlap = T.alloc_var("int32", init=1)
                        if (
                            query_dirty == 0
                            and NodeDirty[world, node_offset + node] == 0
                        ):
                            overlap = 0
                        # Escape and leaf share one aligned 64-bit metadata load.
                        # Issue it before bounds work rather than serializing an
                        # escape load behind the completed overlap decision.
                        links = T.alloc_local((2,), "int32")
                        for component in T.vectorized(2):
                            links[component] = Tree[node, 2 + component]
                        right = T.alloc_var("int32", init=links[1])
                        box = T.alloc_local((6,), "float32")
                        for pair in T.unroll(3):
                            for component in T.vectorized(2):
                                coord = 2 * pair + component
                                box[coord] = Bounds[node, coord // 3, coord % 3]
                        radius = T.alloc_local((1,), "float32")
                        radius[0] = Physical[world, 1]
                        for k in T.unroll(3):
                            pad_scale = T.alloc_var("float32", init=1.0)
                            if kind == 1:
                                pad_scale = T.max(
                                    1.0,
                                    T.max(
                                        T.max(T.abs(lo[k]), T.abs(hi[k])),
                                        T.max(T.abs(box[k]), T.abs(box[k + 3])),
                                    ),
                                )
                            if lo[k] > box[k + 3] + radius[
                                0
                            ] + 2 * slack + 1e-06 * T.max(
                                pad_scale, T.abs(lo[k])
                            ) or hi[k] < box[k] - radius[0] - 2 * slack - 1e-06 * T.max(
                                pad_scale, T.abs(hi[k])
                            ):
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
                                    True,
                                    own_node,
                                    node,
                                    analytic=analytic,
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
                                    True,
                                    analytic=analytic,
                                )
                        if overlap != 0 and right < 0:
                            node += 1
                        else:
                            node = links[0]

    return main


@T.macro
def filter_cache_pair(
    cache,
    kind,
    left,
    right,
    world,
    cap,
    slack,
    predict,
    triangles,
    Motion,
    physical_margin,
    aggregate=False,
    analytic=False,
):
    ids = T.alloc_local((4,), "int32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = cache.integers[cache.integers[Field.surface_tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = cache.integers[cache.integers[Field.surface_edge_indices] + left * 4 + h + 2]
            ids[h + 2] = cache.integers[cache.integers[Field.surface_edge_indices] + right * 4 + h + 2]
    radius = T.alloc_local((1,), "float32")
    local_pair_radius(
        kind, left, right, cache.integers, Motion, world, physical_margin, radius, analytic=analytic
    )
    ownership = T.alloc_local((2,), "int32")
    pair_ownership(cache.integers, ids, ownership)
    eligible = shape_pair_eligible(kind, left, right, cache.integers) if analytic else True
    valid = T.alloc_var("int32", init=T.int32(ownership[0] == 0 and eligible))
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
        pair_geometry(kind, xr, weights, normal, distance, cache.scalars[cache.integers[Field.dat_eps]])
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
        sa = vertex_shape(cache.integers, ids[0]) if analytic else -1
        sb = vertex_shape(cache.integers, ids[1]) if analytic else -1
        if analytic and kind == 0 and (sa >= 0 or sb >= 0):
            for k in T.unroll(3):
                axis[k] = x[0, k] - x[1, k]
            norm2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]
            for k in T.unroll(3):
                axis[k] /= T.max(T.sqrt(norm2), 1e-30)
        else:
            pair_geometry(kind, x, weights_now, axis, distance_now, cache.scalars[cache.integers[Field.dat_eps]])
        for k in T.unroll(3):
            axis[k] = T.if_then_else(
                T.abs(axis[k]) < T.infinity("float32"), axis[k], 0.0
            )
        separating_gap(kind, ids, cache.positions, axis, gap, scale)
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
                cache.control.access_ptr("rw", offset=world * 6), (6,), "int32"
            )
            reserved = T.alloc_local((1,), "int32")
            warp_increment(counter, 1, reserved)
            row = reserved[0]
        else:
            row = T.atomic_add(cache.control[world, 1], 1, return_prev=True)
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


@variants(
    (0, 128, True, False),
    (1, 128, True, False),
    (0, 128, True, True),
    (1, 128, True, True),
)
def group_pair_filter_program(kind, tile=128, aggregate=True, analytic=False):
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
        Motion: T.Tensor((worlds, n), "float32"),
        ArgPhysical: T.Tensor((worlds, 14), "float32"),
        jobs: T.int32,
        triangles: T.int32,
        SearchDelta: T.Tensor((worlds, n, T.dynamic("delta_width")), "float32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllRest = T.make_tensor(ArgAllRest.access_ptr("rw"), (worlds * n, 3), "float32")
        AllCount = T.make_tensor(ArgAllCount.access_ptr("rw"), (worlds * 3,), "int32")
        AllSettings = T.make_tensor(
            ArgAllSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        Physical = T.make_tensor(
            ArgPhysical.access_ptr("rw"), (worlds * 14,), "float32"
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
                                Physical[world * 14 + 1],
                                slack,
                                1.0,
                                accepted,
                                SearchDelta,
                                SearchDelta.shape[2] >= 4,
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
                                Motion,
                                Physical[world * 14 + 1],
                                aggregate,
                                analytic=analytic,
                            )

    return main


@variants(
    (0, 128, True, False),
    (1, 128, True, False),
    (0, 128, False, False),
    (1, 128, False, False),
    (0, 128, True, True),
    (1, 128, True, True),
    (0, 128, False, True),
    (1, 128, False, True),
)
def query_grow_program(kind, tile=128, curved=False, aggregate=False, analytic=False):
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
        Delta: T.Tensor(
            (worlds, n, 10 if analytic else (4 if curved else 3)), "float32"
        ),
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
                                x = Q[world * n + v, k]
                                end = x + Delta[world, v, k]
                                lo[k] = T.min(
                                    lo[k],
                                    search_bound(
                                        I,
                                        Delta,
                                        world,
                                        v,
                                        k,
                                        0,
                                        x,
                                        end,
                                        curved,
                                        analytic,
                                    ),
                                )
                                hi[k] = T.max(
                                    hi[k],
                                    search_bound(
                                        I,
                                        Delta,
                                        world,
                                        v,
                                        k,
                                        1,
                                        x,
                                        end,
                                        curved,
                                        analytic,
                                    ),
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
                            if aggregate:
                                mask = T.call_extern(
                                    "uint32",
                                    "__match_any_sync",
                                    T.call_extern("uint32", "__activemask"),
                                    node,
                                )
                                leader = T.call_extern("int32", "__ffs", mask) - 1
                                if T.call_extern("int32", "__popc", mask) > 1:
                                    moving = T.call_extern(
                                        "uint32", "__ballot_sync", mask, outside != 0
                                    )
                                    for k in T.unroll(3):
                                        low = T.reinterpret(
                                            T.if_then_else(
                                                outside != 0,
                                                lo[k],
                                                T.infinity("float32"),
                                            ),
                                            "int32",
                                        )
                                        high = T.reinterpret(
                                            T.if_then_else(
                                                outside != 0,
                                                hi[k],
                                                -T.infinity("float32"),
                                            ),
                                            "int32",
                                        )
                                        low = low ^ ((low >> 31) & 0x7FFFFFFF)
                                        high = high ^ ((high >> 31) & 0x7FFFFFFF)
                                        low = T.call_extern(
                                            "int32", "__reduce_min_sync", mask, low
                                        )
                                        high = T.call_extern(
                                            "int32", "__reduce_max_sync", mask, high
                                        )
                                        lo[k] = T.reinterpret(
                                            low ^ ((low >> 31) & 0x7FFFFFFF), "float32"
                                        )
                                        hi[k] = T.reinterpret(
                                            high ^ ((high >> 31) & 0x7FFFFFFF),
                                            "float32",
                                        )
                                    outside = T.Cast("int32", moving != 0)
                                if T.get_thread_binding() % 32 != leader:
                                    node = -1
                            if node >= 0:
                                marked = T.atomic_max(
                                    NodeDirty[world, node_offset + node],
                                    1,
                                    return_prev=True,
                                )
                                expanded = T.alloc_var("int32", init=0)
                                if outside != 0:
                                    for k in T.unroll(3):
                                        old_lo = T.atomic_min(
                                            Bounds[world * nn + node, 0, k],
                                            lo[k],
                                            return_prev=True,
                                        )
                                        old_hi = T.atomic_max(
                                            Bounds[world * nn + node, 1, k],
                                            hi[k],
                                            return_prev=True,
                                        )
                                        if lo[k] < old_lo or hi[k] > old_hi:
                                            expanded = 1
                                # An earlier updater owns propagation of absorbed
                                # extremes. The first dirty writer still visits its
                                # parent, even when this leaf needs no expansion.
                                outside = expanded
                                if marked != 0 and expanded == 0:
                                    node = -1
                                else:
                                    node = Parents[world, node]

    return main


@variants(
    (0, 128, False, False),
    (0, 128, True, False),
    (1, 128, False, False),
    (1, 128, True, False),
    (0, 128, False, True),
    (0, 128, True, True),
    (1, 128, False, True),
    (1, 128, True, True),
)
def query_grow_warp_program(kind, tile=128, curved=False, analytic=False):
    """Stable AOT entry: unique leaf stores and non-returning ancestor unions."""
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
        Delta: T.Tensor(
            (worlds, n, 10 if analytic else (4 if curved else 3)), "float32"
        ),
        node_offset: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Tree = T.make_tensor(ArgTree.access_ptr("rw"), (worlds * nn, 4), "int32")
        Bounds = T.make_tensor(
            ArgBounds.access_ptr("rw"), (worlds * nn, 2, 3), "float32"
        )
        SignedBounds = T.make_tensor(
            ArgBounds.access_ptr("rw"), (worlds * nn, 2, 3), "int32"
        )
        UnsignedBounds = T.make_tensor(
            ArgBounds.access_ptr("rw"), (worlds * nn, 2, 3), "uint32"
        )
        Leaf = T.make_tensor(ArgLeaf.access_ptr("rw"), (worlds * leaves,), "int32")
        with T.Kernel(T.ceildiv(leaves, tile), worlds, threads=tile) as (bx, world):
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
                                    search_bound(
                                        I,
                                        Delta,
                                        world,
                                        v,
                                        k,
                                        0,
                                        x,
                                        end,
                                        curved,
                                        analytic,
                                    ),
                                )
                                hi[k] = T.max(
                                    hi[k],
                                    search_bound(
                                        I,
                                        Delta,
                                        world,
                                        v,
                                        k,
                                        1,
                                        x,
                                        end,
                                        curved,
                                        analytic,
                                    ),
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
                        # One thread owns this leaf; atomics are only needed
                        # above it, where different leaves can meet.
                        NodeDirty[world, node_offset + node] = 1
                        if outside != 0:
                            for k in T.unroll(3):
                                lo[k] = T.min(Bounds[world * nn + node, 0, k], lo[k])
                                hi[k] = T.max(Bounds[world * nn + node, 1, k], hi[k])
                                Bounds[world * nn + node, 0, k] = lo[k]
                                Bounds[world * nn + node, 1, k] = hi[k]
                        node = Parents[world, node]
                        while node >= 0:
                            T.atomic_or(NodeDirty[world, node_offset + node], 1)
                            if outside != 0:
                                for k in T.unroll(3):
                                    # IEEE float order: positive bits use signed
                                    # order; negative bits use reversed unsigned
                                    # order. Test sign bits to include signed zero.
                                    low_bits = T.reinterpret(lo[k], "int32")
                                    high_bits = T.reinterpret(hi[k], "int32")
                                    if low_bits >= 0:
                                        T.atomic_min(
                                            SignedBounds[world * nn + node, 0, k],
                                            low_bits,
                                        )
                                    else:
                                        T.atomic_max(
                                            UnsignedBounds[world * nn + node, 0, k],
                                            T.reinterpret(lo[k], "uint32"),
                                        )
                                    if high_bits >= 0:
                                        T.atomic_max(
                                            SignedBounds[world * nn + node, 1, k],
                                            high_bits,
                                        )
                                    else:
                                        T.atomic_min(
                                            UnsignedBounds[world * nn + node, 1, k],
                                            T.reinterpret(hi[k], "uint32"),
                                        )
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


@variants(
    (0, True, True, False),
    (1, True, True, False),
    (0, True, True, True),
    (1, True, True, True),
    (0, False, True, False),
    (1, False, True, False),
    policy="grouped_jit",
)
def query_grow_small_program(kind, curved=False, packed=True, analytic=False):
    worlds, n, ni, nn, leaves, total_nodes, depth = (
        T.dynamic(x)
        for x in ("worlds", "n", "ni", "nn", "leaves", "total_nodes", "depth")
    )

    padded = T.ceildiv(nn, 32) * 32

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
        Delta: T.Tensor(
            (worlds, n, 10 if analytic else (4 if curved else 3)), "float32"
        ),
        Levels: T.Tensor((worlds, nn), "int32"),
        LevelRanges: T.Tensor((depth, 2), "int32"),
        node_offset: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Tree = T.make_tensor(ArgTree.access_ptr("rw"), (worlds * nn, 4), "int32")
        Leaf = T.make_tensor(ArgLeaf.access_ptr("rw"), (worlds * leaves,), "int32")
        Bounds = T.make_tensor(
            ArgBounds.access_ptr("rw"), (worlds * nn, 2, 3), "float32"
        )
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
                                        search_bound(
                                            I,
                                            Delta,
                                            world,
                                            v,
                                            k,
                                            0,
                                            x,
                                            end,
                                            curved,
                                            analytic,
                                        ),
                                    )
                                    hi[k] = T.max(
                                        hi[k],
                                        search_bound(
                                            I,
                                            Delta,
                                            world,
                                            v,
                                            k,
                                            1,
                                            x,
                                            end,
                                            curved,
                                            analytic,
                                        ),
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
                for level in T.serial(1, depth):
                    grow_level(
                        Box,
                        Flags,
                        Tree,
                        Levels,
                        world,
                        nn,
                        LevelRanges[level, 0],
                        LevelRanges[level, 1],
                        level,
                        packed,
                    )
                for node, side, k in T.Parallel(padded, 2, 3):
                    if node < nn:
                        Bounds[world * nn + node, side, k] = Box[node, side, k]
                for node in T.Parallel(padded):
                    if node < nn:
                        NodeDirty[world, node_offset + node] = Flags[node]

    return main


@variants(
    (0, False, 128, True, False),
    (1, False, 128, True, False),
    (0, False, 128, False, False),
    (1, False, 128, False, False),
    (0, False, 128, True, True),
    (1, False, 128, True, True),
    (0, False, 128, False, True),
    (1, False, 128, False, True),
    (0, True, 128, False, False),
    (0, True, 128, False, True),
    (0, True, 128, True, False),
    (0, True, 128, True, True),
    (1, True, 128, False, False),
    (1, True, 128, False, True),
    (1, True, 128, True, False),
    (1, True, 128, True, True),
)
def query_refit_program(kind, leaf, tile=128, curved=False, analytic=False):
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
        Delta: T.Tensor(
            (worlds, n, 10 if analytic else (4 if curved else 3)), "float32"
        ),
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
