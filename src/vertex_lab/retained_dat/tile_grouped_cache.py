"""Canonical grouped primitive pairs; raw storage is used only during rebuild."""

# ruff: noqa: E741
import tilelang.language.common as T
from vertex_lab.tile_warp_contact import warp_increment
from .tile_search_cache import pair_dirty
from vertex_lab.fields import Field
from .radius import local_pair_radius


def group_commit_program(wide=False, tile=128):
    worlds, n, ni, cap, groups, nodes = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "cap", "groups", "nodes")
    )
    bins = T.ceildiv(cap, tile)
    width = 5 if wide else 4

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, nodes), "int32"),
        Canonical: T.Tensor((worlds, cap, width), "int32"),
        Headers: T.Tensor((worlds, groups + bins), "int32"),
        Tiles: T.Tensor((worlds, bins, 2), "int32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        Queue: T.Tensor((worlds, cap, 2), "int32"),
        Counts: T.Tensor((worlds, groups), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        jobs: T.int32,
        triangles: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            if Control[world, 0] != 0:
                for step in T.serial(T.ceildiv(nodes, jobs * tile)):
                    for j in T.Parallel(tile):
                        x = (step * jobs + bx) * tile + j
                        if x < nodes:
                            NodeDirty[world, x] = 0
                for step in T.serial(
                    T.ceildiv(T.min(Control[world, 4], cap), jobs * tile)
                ):
                    for j in T.Parallel(tile):
                        e = (step * jobs + bx) * tile + j
                        if e < T.min(Control[world, 4], cap):
                            packed = T.uint32(Canonical[world, e, 3])
                            secondary = T.int32(packed & T.uint32(33554431))
                            tag = T.int32(packed >> 25)
                            if wide:
                                secondary = Canonical[world, e, 3]
                                tag = Canonical[world, e, 4]
                            b = e // tile
                            g = Tiles[world, b, 0] + ((tag - Tiles[world, b, 0]) & 127)
                            primary = Headers[world, g + b]
                            kind = T.int32(primary >= triangles)
                            left = T.if_then_else(
                                kind == 0, secondary, primary - triangles
                            )
                            right = T.if_then_else(kind == 0, primary, secondary)
                            changed = T.alloc_local((1,), "int32")
                            if kind == 0:
                                pair_dirty(0, left, right, I, Dirty, world, changed)
                            else:
                                pair_dirty(1, left, right, I, Dirty, world, changed)
                            if changed[0] == 0:
                                row = T.atomic_add(
                                    Control[world, 1], 1, return_prev=True
                                )
                                for k in T.unroll(3):
                                    Raw[world, row, k] = Canonical[world, e, k]
                                Raw[world, row, 3] = secondary
                                Queue[world, row, 0] = primary
                                Queue[world, row, 1] = T.atomic_add(
                                    Counts[world, primary], 1, return_prev=True
                                )

    return main


def group_prefix_program(tile=256):
    worlds, groups = (T.dynamic(x) for x in ("worlds", "groups"))

    @T.prim_func
    def main(
        Control: T.Tensor((worlds, 6), "int32"),
        Counts: T.Tensor((worlds, groups), "int32"),
        Offsets: T.Tensor((worlds, groups + 1), "int32"),
        Ordinals: T.Tensor((worlds, groups), "int32"),
    ):
        with T.Kernel(worlds) as w:
            count = T.alloc_shared((tile,), "int32")
            nonempty = T.alloc_shared((tile,), "int32")
            carry = T.alloc_local((1,), "int32")
            dense = T.alloc_local((1,), "int32")
            carry[0] = 0
            dense[0] = 0
            if Control[w, 0] != 0:
                for step in T.serial(T.ceildiv(groups, tile)):
                    for j in T.Parallel(tile):
                        g = step * tile + j
                        count[j] = 0
                        if g < groups:
                            count[j] = Counts[w, g]
                        nonempty[j] = T.int32(count[j] > 0)
                    T.cumsum(count, count)
                    T.cumsum(nonempty, nonempty)
                    for j in T.Parallel(tile):
                        g = step * tile + j
                        if g < groups:
                            Offsets[w, g] = carry[0] + T.if_then_else(
                                j == 0, 0, count[j - 1]
                            )
                            Ordinals[w, g] = dense[0] + nonempty[j] - 1
                    carry[0] += count[tile - 1]
                    dense[0] += nonempty[tile - 1]
                Offsets[w, groups] = carry[0]

    return main


def group_prefix_tiles_program(tile=256):
    worlds, groups = (T.dynamic(x) for x in ("worlds", "groups"))
    chunks = T.ceildiv(groups, tile)

    @T.prim_func
    def main(
        Control: T.Tensor((worlds, 6), "int32"),
        Counts: T.Tensor((worlds, groups), "int32"),
        Offsets: T.Tensor((worlds, groups + 1), "int32"),
        Ordinals: T.Tensor((worlds, groups), "int32"),
        Totals: T.Tensor((worlds, chunks, 2), "int32"),
    ):
        with T.Kernel(chunks, worlds) as (block, w):
            count = T.alloc_shared((tile,), "int32")
            nonempty = T.alloc_shared((tile,), "int32")
            if Control[w, 0] != 0:
                for j in T.Parallel(tile):
                    g = block * tile + j
                    count[j] = T.if_then_else(g < groups, Counts[w, g], 0)
                    nonempty[j] = T.int32(count[j] > 0)
                T.cumsum(count, count)
                T.cumsum(nonempty, nonempty)
                for j in T.Parallel(tile):
                    g = block * tile + j
                    if g < groups:
                        Offsets[w, g] = T.if_then_else(j == 0, 0, count[j - 1])
                        Ordinals[w, g] = nonempty[j] - 1
                for once in T.Parallel(1):
                    Totals[w, block, 0] = count[tile - 1]
                    Totals[w, block, 1] = nonempty[tile - 1]

    return main


def group_prefix_offsets_program(tile=256):
    worlds, groups = (T.dynamic(x) for x in ("worlds", "groups"))
    chunks = T.ceildiv(groups, tile)

    @T.prim_func
    def main(
        Control: T.Tensor((worlds, 6), "int32"),
        Offsets: T.Tensor((worlds, groups + 1), "int32"),
        Ordinals: T.Tensor((worlds, groups), "int32"),
        Totals: T.Tensor((worlds, chunks, 2), "int32"),
    ):
        with T.Kernel(chunks, worlds) as (block, w):
            partial = T.alloc_fragment((2, 128), "int32")
            sums = T.alloc_fragment((2,), "int32")
            offsets = T.alloc_shared((2,), "int32")
            if Control[w, 0] != 0:
                for k, j in T.Parallel(2, 128):
                    partial[k, j] = 0
                    for stripe in T.serial(T.ceildiv(chunks, 128)):
                        index = stripe * 128 + j
                        if index < block:
                            partial[k, j] += Totals[w, index, k]
                T.reduce_sum(partial, sums, dim=1)
                for k in T.Parallel(2):
                    offsets[k] = sums[k]
                T.sync_threads()
                for j in T.Parallel(tile):
                    g = block * tile + j
                    if g < groups:
                        Offsets[w, g] += offsets[0]
                        Ordinals[w, g] += offsets[1]
                if block == chunks - 1:
                    for once in T.Parallel(1):
                        Offsets[w, groups] = offsets[0] + Totals[w, block, 0]

    return main


def group_scatter_program(wide=False, tile=128):
    worlds, cap, groups = (T.dynamic(x) for x in ("worlds", "cap", "groups"))
    bins = T.ceildiv(cap, tile)
    width = 5 if wide else 4

    @T.prim_func
    def main(
        Control: T.Tensor((worlds, 6), "int32"),
        Raw: T.Tensor((worlds, cap, 4), "int32"),
        Queue: T.Tensor((worlds, cap, 2), "int32"),
        Offsets: T.Tensor((worlds, groups + 1), "int32"),
        Ordinals: T.Tensor((worlds, groups), "int32"),
        Canonical: T.Tensor((worlds, cap, width), "int32"),
        Headers: T.Tensor((worlds, groups + bins), "int32"),
        Tiles: T.Tensor((worlds, bins, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        jobs: T.int32,
    ):
        with T.Kernel(jobs, worlds) as (bx, w):
            if bx == 0:
                Sizes[w, 0] = 0
                Sizes[w, 1] = 0
            if Control[w, 0] != 0:
                for step in T.serial(T.ceildiv(T.min(Control[w, 1], cap), jobs * tile)):
                    for j in T.Parallel(tile):
                        row = (step * jobs + bx) * tile + j
                        if row < T.min(Control[w, 1], cap):
                            primary = Queue[w, row, 0]
                            start = Offsets[w, primary]
                            target = start + Queue[w, row, 1]
                            g = Ordinals[w, primary]
                            b = target // tile
                            record = T.alloc_local((4,), "int32")
                            for k in T.vectorized(4):
                                record[k] = Raw[w, row, k]
                            if wide:
                                for k in T.unroll(4):
                                    Canonical[w, target, k] = record[k]
                                Canonical[w, target, 4] = g & 127
                            else:
                                record[3] = T.int32(
                                    T.uint32(record[3]) | (T.uint32(g & 127) << 25)
                                )
                                for k in T.vectorized(4):
                                    Canonical[w, target, k] = record[k]
                            if target == start or target % tile == 0:
                                Headers[w, g + b] = primary
                            if target % tile == 0:
                                Tiles[w, b, 0] = g
                            if target % tile == tile - 1 or target + 1 == T.min(
                                Control[w, 1], cap
                            ):
                                Tiles[w, b, 1] = g

    return main


def group_filter_program(wide=False, tile=128, aggregate=True):
    worlds, n, ni, cap, groups = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "cap", "groups")
    )
    bins = T.ceildiv(cap, tile)
    width = 5 if wide else 4

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgQ: T.Tensor((worlds, n, 3), "float32"),
        ArgSettings: T.Tensor((worlds, 14), "float32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Canonical: T.Tensor((worlds, cap, width), "int32"),
        Headers: T.Tensor((worlds, groups + bins), "int32"),
        Tiles: T.Tensor((worlds, bins, 2), "int32"),
        Queue: T.Tensor((worlds, cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        predict: T.int32,
        Motion: T.Tensor((worlds, n), "float32"),
        ArgPhysical: T.Tensor((worlds, 14), "float32"),
        jobs: T.int32,
        triangles: T.int32,
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        Q = T.make_tensor(ArgQ.access_ptr("rw"), (worlds * n, 3), "float32")
        Physical = T.make_tensor(
            ArgPhysical.access_ptr("rw"), (worlds * 14,), "float32"
        )
        with T.Kernel(jobs, worlds) as (bx, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            counter = T.make_tensor(Sizes.access_ptr("rw", offset=w * 2), (2,), "int32")
            primary = T.alloc_shared((tile,), "int32")
            points = T.alloc_shared((tile, 3, 3), "float32")
            for step in T.serial(T.ceildiv(T.min(Control[w, 1], cap), jobs * tile)):
                b = step * jobs + bx
                if b * tile < T.min(Control[w, 1], cap):
                    first = Tiles[w, b, 0]
                    last = Tiles[w, b, 1]
                    for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                        if j <= last - first:
                            p = Headers[w, first + j + b]
                            primary[j] = p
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
                    for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                        e = b * tile + j
                        if e < T.min(Control[w, 1], cap):
                            record = T.alloc_local((width,), "int32")
                            for component in T.vectorized(4):
                                record[component] = Canonical[w, e, component]
                            if wide:
                                record[4] = Canonical[w, e, 4]
                            packed = T.uint32(record[3])
                            secondary = T.int32(packed & T.uint32(33554431))
                            tag = T.int32(packed >> 25)
                            if wide:
                                secondary = record[3]
                                tag = record[4]
                            g = (tag - first) & 127
                            p = primary[g]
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
                            )
                            if predict != 0 or not (
                                gap
                                > radius[0] * length
                                + 1e-6 * scale * T.max(1.0, one_norm)
                            ):
                                index = T.alloc_var("int32", init=0)
                                if aggregate:
                                    reserved = T.alloc_local((1,), "int32")
                                    warp_increment(counter, kind, reserved)
                                    index = reserved[0]
                                else:
                                    index = T.atomic_add(
                                        Sizes[w, kind], 1, return_prev=True
                                    )
                                target = T.if_then_else(
                                    kind == 0, index, cap - 1 - index
                                )
                                Queue[w, target, 0] = T.if_then_else(
                                    kind == 0, secondary, p - triangles
                                )
                                Queue[w, target, 1] = T.if_then_else(
                                    kind == 0, p, secondary
                                )

    return main
