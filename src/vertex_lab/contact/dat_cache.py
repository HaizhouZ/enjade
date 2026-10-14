"""Incremental primary groups; clean cache pages never move."""

# ruff: noqa: E741
import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import view
from vertex_lab.common.device import warp_increment
from vertex_lab.common.fields import Field
from vertex_lab.contact.shape_bounds import local_pair_radius


@T.macro
def retain_row(Canonical, Raw, Queue, Counts, Control, Failure, w, e, primary, cap):
    counters = view(Control, (6,), offset=w * 6, dtype="int32")
    group_counts = view(
        Counts, (Counts.shape[1],), offset=w * Counts.shape[1], dtype="int32"
    )
    reserved = T.alloc_local((1,), "int32")
    order = T.alloc_local((1,), "int32")
    warp_increment(counters, 1, reserved)
    warp_increment(group_counts, primary, order)
    row = reserved[0]
    ordinal = order[0]
    if row < cap:
        for k in T.unroll(4):
            Raw[w, row, k] = Canonical[w, e, k]
        Queue[w, row, 0] = primary
        Queue[w, row, 1] = ordinal
    else:
        T.atomic_or(Failure[w, 2], 5)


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


@variants((128,))
def group_commit_program(tile=128):
    worlds, n, ni, cap, groups, nodes, pages = T.dynamic(
        "worlds n ni cap groups nodes pages"
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, nodes), "int32"),
        Canonical: T.Tensor((worlds, pages * 16, 4), "int32"),
        Heads: T.Tensor((worlds, groups), "int32"),
        Lengths: T.Tensor((worlds, groups), "int32"),
        Mask: T.Tensor((worlds, groups, 32), "int32"),
        Changed: T.Tensor((worlds, groups), "int32"),
        Pages: T.Tensor((worlds, pages, 3), "int32"),
        Free: T.Tensor((worlds, pages), "int32"),
        State: T.Tensor((worlds, 3), "int32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        Queue: T.Tensor((worlds, cap, 2), "int32"),
        Counts: T.Tensor((worlds, groups), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Failure: T.Tensor((worlds, 3), "int32"),
        jobs: T.int32,
        triangles: T.int32,
    ):
        with T.Kernel(jobs, worlds, threads=tile) as (bx, w):
            t = T.get_thread_binding()
            lane = t % 32
            warp = t // 32
            I = view(ArgAllI, (ni,), offset=w * ni, dtype="int32")
            dirty_mask = T.alloc_shared((32,), "int32")
            if Control[w, 0] != 0:
                for stripe in T.serial(8):
                    bucket = stripe * 128 + t
                    bucket_dirty = T.alloc_var("int32", init=0)
                    for v in T.serial(
                        T.ceildiv(bucket * n, 1024), T.ceildiv((bucket + 1) * n, 1024)
                    ):
                        bucket_dirty = bucket_dirty | Dirty[w, v]
                    bits = T.call_extern(
                        "uint32",
                        "__ballot_sync",
                        T.uint32(4294967295),
                        bucket_dirty != 0,
                    )
                    if lane == 0:
                        dirty_mask[stripe * 4 + warp] = T.int32(bits)
                T.sync_threads()
                for step in T.serial(T.ceildiv(nodes, jobs * tile)):
                    x = (step * jobs + bx) * tile + t
                    if x < nodes:
                        NodeDirty[w, x] = 0
                if Control[w, 5] != 0:
                    for step in T.serial(T.ceildiv(pages, jobs * tile)):
                        page = (step * jobs + bx) * tile + t
                        if page < pages:
                            Free[w, page] = pages - 1 - page
                            Pages[w, page, 0] = -1
                            Pages[w, page, 1] = -1
                            Pages[w, page, 2] = 0
                    if bx == 0 and t == 0:
                        State[w, 0] = pages
                        State[w, 1] = 0
                        State[w, 2] = 0
                for step in T.serial(T.ceildiv(groups, jobs * (tile // 32))):
                    primary = (step * jobs + bx) * (tile // 32) + warp
                    if primary < groups:
                        affected = T.alloc_var(
                            "int32", init=T.int32(Control[w, 5] != 0)
                        )
                        affected = affected | T.call_extern(
                            "int32",
                            "__any_sync",
                            T.uint32(4294967295),
                            (Mask[w, primary, lane] & dirty_mask[lane]) != 0,
                        )
                        if lane == 0:
                            Changed[w, primary] = affected
                        if Control[w, 5] != 0:
                            if lane == 0:
                                Heads[w, primary] = -1
                                Lengths[w, primary] = 0
                                for k in T.unroll(32):
                                    Mask[w, primary, k] = 0
                        elif affected != 0:
                            page = T.alloc_var("int32", init=Heads[w, primary])
                            while page >= 0:
                                if lane < Pages[w, page, 2]:
                                    e = page * 16 + lane
                                    secondary = Canonical[w, e, 3]
                                    changed = T.alloc_local((1,), "int32")
                                    if primary < triangles:
                                        pair_dirty(
                                            0, secondary, primary, I, Dirty, w, changed
                                        )
                                    else:
                                        pair_dirty(
                                            1,
                                            primary - triangles,
                                            secondary,
                                            I,
                                            Dirty,
                                            w,
                                            changed,
                                        )
                                    if changed[0] == 0:
                                        retain_row(
                                            Canonical,
                                            Raw,
                                            Queue,
                                            Counts,
                                            Control,
                                            Failure,
                                            w,
                                            e,
                                            primary,
                                            cap,
                                        )
                                page = Pages[w, page, 0]

    return main


@variants((256,))
def group_prefix_tiles_program(tile=256):
    worlds, cap, groups, pages = T.dynamic("worlds cap groups pages")

    @T.prim_func
    def main(
        Control: T.Tensor((worlds, 6), "int32"),
        Counts: T.Tensor((worlds, groups), "int32"),
        Heads: T.Tensor((worlds, groups), "int32"),
        Lengths: T.Tensor((worlds, groups), "int32"),
        Changed: T.Tensor((worlds, groups), "int32"),
        Canonical: T.Tensor((worlds, pages * 16, 4), "int32"),
        Pages: T.Tensor((worlds, pages, 3), "int32"),
        Free: T.Tensor((worlds, pages), "int32"),
        State: T.Tensor((worlds, 3), "int32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        Queue: T.Tensor((worlds, cap, 2), "int32"),
        Failure: T.Tensor((worlds, 3), "int32"),
    ):
        with T.Kernel(T.ceildiv(groups, tile // 32), worlds, threads=tile) as (bx, w):
            t = T.get_thread_binding()
            lane = t % 32
            primary = bx * (tile // 32) + t // 32
            if Control[w, 0] != 0 and primary < groups:
                # Query arrivals may touch a group with no old dirty dependency.
                copy_old = T.alloc_var(
                    "int32",
                    init=T.int32(Changed[w, primary] == 0 and Counts[w, primary] > 0),
                )
                if Changed[w, primary] != 0 or copy_old != 0:
                    page = T.alloc_var("int32", init=Heads[w, primary])
                    while page >= 0:
                        next_page = Pages[w, page, 0]
                        if copy_old != 0 and lane < Pages[w, page, 2]:
                            retain_row(
                                Canonical,
                                Raw,
                                Queue,
                                Counts,
                                Control,
                                Failure,
                                w,
                                page * 16 + lane,
                                primary,
                                cap,
                            )
                        T.evaluate(
                            T.call_extern("int32", "__syncwarp", T.uint32(4294967295))
                        )
                        if lane == 0:
                            slot = T.atomic_add(State[w, 0], 1, return_prev=True)
                            Free[w, slot] = page
                            Pages[w, page, 2] = 0
                            Pages[w, page, 1] = -1
                        page = next_page
                    if lane == 0:
                        Changed[w, primary] = 1
                        Heads[w, primary] = -1
                        T.atomic_add(State[w, 2], -Lengths[w, primary])
                        Lengths[w, primary] = 0

    return main


@variants((256,))
def group_prefix_offsets_program(tile=256):
    worlds, cap, groups, pages = T.dynamic("worlds cap groups pages")

    @T.prim_func
    def main(
        Control: T.Tensor((worlds, 6), "int32"),
        Counts: T.Tensor((worlds, groups), "int32"),
        Heads: T.Tensor((worlds, groups), "int32"),
        Lengths: T.Tensor((worlds, groups), "int32"),
        Changed: T.Tensor((worlds, groups), "int32"),
        Mask: T.Tensor((worlds, groups, 32), "int32"),
        Pages: T.Tensor((worlds, pages, 3), "int32"),
        Free: T.Tensor((worlds, pages), "int32"),
        State: T.Tensor((worlds, 3), "int32"),
        Failure: T.Tensor((worlds, 3), "int32"),
        capacity: T.int32,
    ):
        with T.Kernel(T.ceildiv(groups, tile), worlds, threads=tile) as (bx, w):
            for t in T.Parallel(tile):
                primary = bx * tile + t
                if Control[w, 0] != 0 and primary < groups and Changed[w, primary] != 0:
                    count = Counts[w, primary]
                    needed = T.ceildiv(count, 16)
                    end = T.atomic_add(State[w, 0], -needed, return_prev=True)
                    old_total = T.atomic_add(State[w, 2], count, return_prev=True)
                    if end >= needed and old_total + count <= capacity:
                        Lengths[w, primary] = count
                        previous = T.alloc_var("int32", init=-1)
                        for j in T.serial(needed):
                            page = Free[w, end - 1 - j]
                            if j == 0:
                                Heads[w, primary] = page
                            else:
                                Pages[w, previous, 0] = page
                            Pages[w, page, 0] = -1
                            Pages[w, page, 1] = primary
                            Pages[w, page, 2] = T.min(16, count - j * 16)
                            T.atomic_max(State[w, 1], page + 1)
                            previous = page
                    else:
                        T.atomic_or(Failure[w, 2], 5)
                    for k in T.unroll(32):
                        Mask[w, primary, k] = 0

    return main


@variants((128,))
def group_scatter_program(tile=128):
    worlds, n, ni, cap, groups, pages = T.dynamic("worlds n ni cap groups pages")

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        Queue: T.Tensor((worlds, cap, 2), "int32"),
        Heads: T.Tensor((worlds, groups), "int32"),
        Mask: T.Tensor((worlds, groups, 32), "int32"),
        Canonical: T.Tensor((worlds, pages * 16, 4), "int32"),
        Pages: T.Tensor((worlds, pages, 3), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        jobs: T.int32,
        triangles: T.int32,
    ):
        with T.Kernel(jobs, worlds, threads=tile) as (bx, w):
            I = view(ArgAllI, (ni,), offset=w * ni, dtype="int32")
            if bx == 0:
                for k in T.Parallel(2):
                    Sizes[w, k] = 0
            if Control[w, 0] != 0:
                for step in T.serial(T.ceildiv(T.min(Control[w, 1], cap), jobs * tile)):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < T.min(Control[w, 1], cap):
                            primary = Queue[w, row, 0]
                            ordinal = Queue[w, row, 1]
                            page = T.alloc_var("int32", init=Heads[w, primary])
                            for skip in T.serial(ordinal // 16):
                                if page >= 0:
                                    page = Pages[w, page, 0]
                            if page >= 0:
                                for k in T.unroll(4):
                                    Canonical[w, page * 16 + ordinal % 16, k] = Raw[
                                        w, row, k
                                    ]
                                secondary = Raw[w, row, 3]
                                ids = T.alloc_local((4,), "int32")
                                if primary < triangles:
                                    ids[0] = secondary
                                    for k in T.unroll(3):
                                        ids[k + 1] = I[
                                            I[Field.surface_tri_indices]
                                            + 3 * primary
                                            + k
                                        ]
                                else:
                                    for k in T.unroll(2):
                                        ids[k] = I[
                                            I[Field.surface_edge_indices]
                                            + 4 * (primary - triangles)
                                            + 2
                                            + k
                                        ]
                                        ids[k + 2] = I[
                                            I[Field.surface_edge_indices]
                                            + 4 * secondary
                                            + 2
                                            + k
                                        ]
                                for k in T.unroll(4):
                                    bucket = ids[k] * 1024 // n
                                    bit = T.uint32(1) << (bucket % 32)
                                    active = T.call_extern("uint32", "__activemask")
                                    peers = T.call_extern(
                                        "uint32",
                                        "__match_any_sync",
                                        active,
                                        primary * 32 + bucket // 32,
                                    )
                                    merged = T.call_extern(
                                        "uint32", "__reduce_or_sync", peers, bit
                                    )
                                    leader = T.call_extern("int32", "__ffs", peers) - 1
                                    if T.get_thread_binding() % 32 == leader:
                                        T.atomic_or(
                                            Mask[w, primary, bucket // 32],
                                            T.int32(merged),
                                        )

    return main


@variants((128, False), (128, True))
def group_filter_program(tile=128, analytic=False):
    worlds, n, ni, cap, groups, pages = T.dynamic("worlds n ni cap groups pages")

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgQ: T.Tensor((worlds, n, 3), "float32"),
        ArgSettings: T.Tensor((worlds, 14), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Canonical: T.Tensor((worlds, pages * 16, 4), "int32"),
        Pages: T.Tensor((worlds, pages, 3), "int32"),
        State: T.Tensor((worlds, 3), "int32"),
        Queue: T.Tensor((worlds, cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        predict: T.int32,
        Motion: T.Tensor((worlds, n), "float32"),
        ArgPhysical: T.Tensor((worlds, 14), "float32"),
        jobs: T.int32,
        triangles: T.int32,
    ):
        AllI = view(ArgAllI, (worlds * ni,), dtype="int32")
        Q = view(ArgQ, (worlds * n, 3), dtype="float32")
        Physical = view(ArgPhysical, (worlds * 14,), dtype="float32")
        with T.Kernel(jobs, worlds) as (bx, w):
            I = view(AllI, (ni,), offset=w * ni, dtype="int32")
            counter = view(Sizes, (2,), offset=w * 2, dtype="int32")
            points = T.alloc_shared((tile // 16, 3, 3), "float32")
            if bx == 0:
                for once in T.Parallel(1):
                    Control[w, 1] = State[w, 2]
            for step in T.serial(T.ceildiv(State[w, 1], jobs * (tile // 16))):
                for j in T.Parallel(tile // 16):
                    page = (step * jobs + bx) * (tile // 16) + j
                    if page < State[w, 1] and Pages[w, page, 2] > 0:
                        p = Pages[w, page, 1]
                        for h in T.unroll(3):
                            v = T.alloc_var("int32", init=0)
                            if p < triangles:
                                v = I[I[Field.surface_tri_indices] + 3 * p + h]
                            elif h < 2:
                                v = I[
                                    I[Field.surface_edge_indices]
                                    + 4 * (p - triangles)
                                    + 2
                                    + h
                                ]
                            for k in T.unroll(3):
                                points[j, h, k] = Q[w * n + v, k]
                T.sync_threads()
                for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                    g = j // 16
                    page = (step * jobs + bx) * (tile // 16) + g
                    if page < State[w, 1]:
                        if j % 16 < Pages[w, page, 2]:
                            p = Pages[w, page, 1]
                            e = page * 16 + j % 16
                            record = T.alloc_local((4,), "int32")
                            for component in T.vectorized(4):
                                record[component] = Canonical[w, e, component]
                            secondary = record[3]
                            kind = T.int32(p >= triangles)
                            axis = T.alloc_local((3,), "float32")
                            values = T.alloc_local((4,), "float32")
                            scale = T.alloc_var("float32", init=1.0)
                            for k in T.unroll(3):
                                raw_axis = T.reinterpret(record[k], "float32")
                                axis[k] = T.if_then_else(
                                    T.abs(raw_axis) < T.infinity("float32"),
                                    raw_axis,
                                    0.0,
                                )
                            for h in T.unroll(4):
                                values[h] = 0.0
                                for k in T.unroll(3):
                                    coord = T.alloc_var("float32", init=0.0)
                                    if kind == 0:
                                        if h == 0:
                                            coord = Q[w * n + secondary, k]
                                        else:
                                            coord = points[g, h - 1, k]
                                    else:
                                        if h < 2:
                                            coord = points[g, h, k]
                                        else:
                                            secondary_vertex = I[
                                                I[Field.surface_edge_indices]
                                                + 4 * secondary
                                                + h
                                            ]
                                            coord = Q[w * n + secondary_vertex, k]
                                    values[h] += coord * axis[k]
                                    scale = T.max(scale, T.abs(coord))
                            gap = T.alloc_var("float32", init=0.0)
                            if kind == 0:
                                gap = T.max(
                                    values[0]
                                    - T.max(values[1], T.max(values[2], values[3])),
                                    T.min(values[1], T.min(values[2], values[3]))
                                    - values[0],
                                )
                            else:
                                gap = T.max(
                                    T.min(values[0], values[1])
                                    - T.max(values[2], values[3]),
                                    T.min(values[2], values[3])
                                    - T.max(values[0], values[1]),
                                )
                            length = T.sqrt(
                                axis[0] * axis[0]
                                + axis[1] * axis[1]
                                + axis[2] * axis[2]
                            )
                            one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
                            radius = T.alloc_local((1,), "float32")
                            local_pair_radius(
                                kind,
                                T.if_then_else(kind == 0, secondary, p - triangles),
                                T.if_then_else(kind == 0, p, secondary),
                                I,
                                Motion,
                                w,
                                Physical[w * 14 + 1],
                                radius,
                                analytic=analytic,
                            )
                            if predict != 0 or not (
                                gap
                                > radius[0] * length
                                + 1e-6 * scale * T.max(1.0, one_norm)
                            ):
                                index = T.alloc_var("int32", init=0)
                                reserved = T.alloc_local((1,), "int32")
                                warp_increment(counter, kind, reserved)
                                index = reserved[0]
                                target = T.if_then_else(
                                    kind == 0, index, cap - 1 - index
                                )
                                Queue[w, target, 0] = T.if_then_else(
                                    kind == 0, secondary, p - triangles
                                )
                                Queue[w, target, 1] = T.if_then_else(
                                    kind == 0, p, secondary
                                )

                T.sync_threads()

    return main
