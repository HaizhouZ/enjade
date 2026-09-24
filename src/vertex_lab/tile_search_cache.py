# ruff: noqa: E741
"""Conservative broad-phase reuse. All validity decisions remain on device."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_runtime import emit_pair, pair_geometry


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
def cache_pair(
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
):
    ids = T.alloc_local((4,), "int32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.edge_indices] + right * 4 + h + 2]
    valid = T.alloc_var("int32", init=1)
    for a in T.unroll(1 if kind == 0 else 2):
        for b in T.unroll(1 if kind == 0 else 2, 4):
            if ids[a] == ids[b]:
                valid = 0
    if valid != 0 and Settings[8] > 0:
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
        if predict == 0 and gap[0] > Settings[
            1
        ] * length + 2 * slack * one_norm + 1e-6 * scale[0] * T.max(1.0, one_norm):
            valid = 0
    if valid != 0:
        row = T.alloc_var(
            "int32", init=T.atomic_add(Control[world, 1], 1, return_prev=True)
        )
        if row < cap:
            Cache[world, Control[world, 3] % 2, row, 0] = kind
            Cache[world, Control[world, 3] % 2, row, 1] = left
            Cache[world, Control[world, 3] % 2, row, 2] = right
            for k in T.unroll(3):
                Axes[world, Control[world, 3] % 2, row, k] = axis[k]
        else:
            T.atomic_or(Count[2], 5)


@jit
def make_cache_guard(worlds: int, n: int, force: bool = False, tile: int = 256):
    @T.prim_func
    def main(
        Q: T.Tensor((worlds * n, 3), "float32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        Settings: T.Tensor((worlds * 14,), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
    ):
        with T.Kernel(worlds) as world:
            forced = T.alloc_fragment((tile,), "int32")
            all_dirty = T.alloc_fragment((1,), "int32")
            dirty = T.alloc_fragment((tile,), "int32")
            any_dirty = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(tile):
                forced[j] = T.int32(force) | T.int32(Control[world, 2] == 0)
                dirty[j] = 0
                if j < 14:
                    if Settings[world * 14 + j] != Saved[world, j]:
                        forced[j] = 1
            T.reduce_max(forced, all_dirty, dim=0)
            for step in T.serial(T.ceildiv(n, tile)):
                for j in T.Parallel(tile):
                    v = step * tile + j
                    if v < n:
                        changed = T.alloc_var("int32", init=all_dirty[0])
                        for k in T.unroll(3):
                            if T.abs(Q[world * n + v, k] - Anchor[world, v, k]) > slack:
                                changed = 1
                        Dirty[world, v] = changed
                        dirty[j] = T.max(dirty[j], changed)
                        if changed != 0:
                            for k in T.unroll(3):
                                Anchor[world, v, k] = Q[world * n + v, k]
            T.reduce_max(dirty, any_dirty, dim=0)
            for j in T.Parallel(tile):
                if j < 14 and all_dirty[0] != 0:
                    Saved[world, j] = Settings[world * 14 + j]
            Control[world, 0] = any_dirty[0]
            Control[world, 5] = all_dirty[0]
            if any_dirty[0] != 0:
                Control[world, 4] = T.if_then_else(
                    all_dirty[0] != 0, 0, Control[world, 1]
                )
                Control[world, 1] = 0
                Control[world, 2] = 1
                Control[world, 3] = T.if_then_else(force, 0, Control[world, 3]) + 1

    return main


@T.macro
def pair_dirty(kind, left, right, I, Dirty, world, result):
    result[0] = 0
    if kind == 0:
        result[0] = Dirty[world, left]
        for j in T.unroll(3):
            result[0] = T.max(
                result[0], Dirty[world, I[I[Field.tri_indices] + 3 * right + j]]
            )
    else:
        for j in T.unroll(2):
            result[0] = T.max(
                result[0], Dirty[world, I[I[Field.edge_indices] + 4 * left + j + 2]]
            )
            result[0] = T.max(
                result[0], Dirty[world, I[I[Field.edge_indices] + 4 * right + j + 2]]
            )


@jit
def make_cache_commit(
    worlds: int, n: int, ni: int, cache_cap: int, total_nodes: int, tile: int = 128
):
    jobs = max(1, T.ceildiv(n, tile))

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Cache: T.Tensor((worlds, 2, cache_cap, 3), "int32"),
        Axes: T.Tensor((worlds, 2, cache_cap, 3), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            if Control[world, 0] != 0:
                for step in T.serial(T.ceildiv(total_nodes, jobs * tile)):
                    for j in T.Parallel(tile):
                        node = (step * jobs + bx) * tile + j
                        if node < total_nodes:
                            NodeDirty[world, node] = 0
                for step in T.serial(
                    T.ceildiv(T.min(Control[world, 4], cache_cap), jobs * tile)
                ):
                    for j in T.Parallel(tile):
                        e = (step * jobs + bx) * tile + j
                        if e < T.min(Control[world, 4], cache_cap):
                            old_bank = 1 - Control[world, 3] % 2
                            new_bank = Control[world, 3] % 2
                            changed = T.alloc_local((1,), "int32")
                            kind = Cache[world, old_bank, e, 0]
                            left = Cache[world, old_bank, e, 1]
                            right = Cache[world, old_bank, e, 2]
                            if kind == 0:
                                pair_dirty(0, left, right, I, Dirty, world, changed)
                            else:
                                pair_dirty(1, left, right, I, Dirty, world, changed)
                            if changed[0] == 0:
                                row = T.alloc_var(
                                    "int32",
                                    init=T.atomic_add(
                                        Control[world, 1], 1, return_prev=True
                                    ),
                                )
                                for k in T.unroll(3):
                                    Cache[world, new_bank, row, k] = Cache[
                                        world, old_bank, e, k
                                    ]
                                    Axes[world, new_bank, row, k] = Axes[
                                        world, old_bank, e, k
                                    ]

    return main


@jit
def make_grow_bounds(
    worlds: int,
    n: int,
    ni: int,
    nn: int,
    leaves: int,
    kind: int,
    total_nodes: int,
    node_offset: int,
    tile: int = 128,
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
    ):
        with T.Kernel(T.ceildiv(leaves, tile), worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            for j in T.Parallel(tile):
                item = bx * tile + j
                if item < leaves and Control[world, 0] != 0:
                    node = T.alloc_var("int32", init=Leaf[world * leaves + item])
                    primitive = Tree[world * nn + node, 3]
                    changed = T.alloc_var("int32", init=0)
                    for h in T.unroll(3 if kind == 0 else 2):
                        v = (
                            I[I[Field.tri_indices] + primitive * 3 + h]
                            if kind == 0
                            else I[I[Field.edge_indices] + primitive * 4 + h + 2]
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
                                    I[I[Field.tri_indices] + primitive * 3 + h]
                                    if kind == 0
                                    else I[
                                        I[Field.edge_indices] + primitive * 4 + h + 2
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


@T.macro
def emit_cached_pair(
    kind, left, right, I, F, Q, Rest, Count, Keys, Settings, predict, cap, axis
):
    ids = T.alloc_local((4,), "int32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.edge_indices] + right * 4 + h + 2]
    gap = T.alloc_local((1,), "float32")
    scale = T.alloc_local((1,), "float32")
    separating_gap(kind, ids, Q, axis, gap, scale)
    length = T.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
    one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
    # Reject only a proven separating gap; an indeterminate axis must not
    # suppress a pair that the original current-geometry predicate accepts.
    if predict != 0 or not (
        gap[0] > Settings[1] * length + 1e-6 * scale[0] * T.max(1.0, one_norm)
    ):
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
            rest_checked=True,
        )


@jit
def make_cached_emit(
    worlds: int, n: int, ni: int, nf: int, cap: int, cache_cap: int, tile: int = 128
):
    jobs = max(1, T.ceildiv(n, tile))

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllRest: T.Tensor((worlds * n, 3), "float32"),
        AllCount: T.Tensor((worlds * 3,), "int32"),
        AllKeys: T.Tensor((worlds * cap, 3), "int32"),
        AllSettings: T.Tensor((worlds * 14,), "float32"),
        Cache: T.Tensor((worlds, 2, cache_cap, 3), "int32"),
        Axes: T.Tensor((worlds, 2, cache_cap, 3), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        predict: T.int32,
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
            Keys = T.make_tensor(
                AllKeys.access_ptr("rw", offset=world * cap * 3), (cap, 3), "int32"
            )
            Settings = T.make_tensor(
                AllSettings.access_ptr("rw", offset=world * 14), (14,), "float32"
            )
            for step in T.serial(
                T.ceildiv(T.min(Control[world, 1], cache_cap), jobs * tile)
            ):
                for j in T.Parallel(tile):
                    e = (step * jobs + bx) * tile + j
                    if e < T.min(Control[world, 1], cache_cap):
                        axis = T.alloc_local((3,), "float32")
                        for k in T.unroll(3):
                            axis[k] = T.if_then_else(
                                T.abs(Axes[world, Control[world, 3] % 2, e, k])
                                < T.infinity("float32"),
                                Axes[world, Control[world, 3] % 2, e, k],
                                0.0,
                            )
                        if Cache[world, Control[world, 3] % 2, e, 0] == 0:
                            emit_cached_pair(
                                0,
                                Cache[world, Control[world, 3] % 2, e, 1],
                                Cache[world, Control[world, 3] % 2, e, 2],
                                I,
                                F,
                                Q,
                                Rest,
                                Count,
                                Keys,
                                Settings,
                                predict,
                                cap,
                                axis,
                            )
                        else:
                            emit_cached_pair(
                                1,
                                Cache[world, Control[world, 3] % 2, e, 1],
                                Cache[world, Control[world, 3] % 2, e, 2],
                                I,
                                F,
                                Q,
                                Rest,
                                Count,
                                Keys,
                                Settings,
                                predict,
                                cap,
                                axis,
                            )

    return main


@jit
def make_cached_query(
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
    cache_cap: int = 1,
    total_nodes: int = 1,
    node_offset: int = 0,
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
        Cache: T.Tensor((worlds, 2, cache_cap, 3), "int32"),
        Axes: T.Tensor((worlds, 2, cache_cap, 3), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, total_nodes), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        slack: T.float32,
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
                if left < jobs and Control[world, 0] != 0:
                    query_dirty = T.alloc_var("int32", init=0)
                    for h in T.unroll(1 if kind == 0 else 2):
                        v = (
                            left
                            if kind == 0
                            else I[I[Field.edge_indices] + left * 4 + h + 2]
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
                        if (
                            query_dirty == 0
                            and NodeDirty[world, node_offset + node] == 0
                        ):
                            overlap = 0
                        for k in T.unroll(3):
                            if lo[k] > Bounds[node, 1, k] + Settings[
                                1
                            ] + 2 * slack + 1e-6 * T.max(1.0, T.abs(lo[k])) or hi[
                                k
                            ] < Bounds[node, 0, k] - Settings[
                                1
                            ] - 2 * slack - 1e-6 * T.max(1.0, T.abs(hi[k])):
                                overlap = 0
                        right = T.alloc_var("int32", init=Tree[node, 3])
                        if overlap != 0 and right >= 0:
                            cache_pair(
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
                                cache_cap,
                                slack,
                                predict,
                            )
                        if overlap != 0 and right < 0:
                            node += 1
                        else:
                            node = Tree[node, 2]

    return main
