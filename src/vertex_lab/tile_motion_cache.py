# ruff: noqa: E741
"""Conservative motion boxes and incremental DAT pairs; no contact history."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_runtime import pair_geometry


@jit
def make_motion_prepare(worlds, n, ni, nf, tile=128):
    blocks = T.ceildiv(n, tile)

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Target: T.Tensor((worlds, n, 3), "float32"),
        Boxes: T.Tensor((worlds, n, 2, 3), "float32"),
        Covered: T.Tensor((worlds, n, 2, 3), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Moving: T.Tensor((worlds, n), "int32"),
        Partial: T.Tensor((worlds, blocks), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        color: T.int32,
        slack: T.float32,
    ):
        with T.Kernel(blocks, worlds) as (block, w):
            changed = T.alloc_fragment((tile,), "int32")
            total = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(tile):
                v = block * tile + j
                changed[j] = 0
                if v < n:
                    # -1 resets coverage; -2 moves every vertex with incremental coverage.
                    changed[j] = T.int32(color == -1)
                    moving = T.alloc_var("int32", init=0)
                    for k in T.unroll(3):
                        x = Q[w, v, k]
                        e = T.alloc_var(
                            "float32",
                            init=T.if_then_else(
                                color < 0
                                or I[w, I[w, Field.particle_colors] + v] == color,
                                D[w, v, k],
                                0.0,
                            ),
                        )
                        if (
                            I[w, I[w, Field.particle_flags] + v] & 1 == 0
                            or F[w, I[w, Field.particle_mass] + v] == 0
                        ):
                            e = Target[w, v, k] - x
                        D[w, v, k] = e
                        if T.ieee_fmaf(e, 1.0, x) != x:
                            moving = 1
                        F[w, I[w, Field.reference] + 3 * v + k] = x
                        # Covers endpoint arithmetic and FP32 publication rounding.
                        pad = 4.76837158203125e-7 * (T.abs(x) + T.abs(e)) + 1e-30
                        lo = T.min(x, x + e) - pad
                        hi = T.max(x, x + e) + pad
                        Boxes[w, v, 0, k] = lo
                        Boxes[w, v, 1, k] = hi
                        if lo < Covered[w, v, 0, k] or hi > Covered[w, v, 1, k]:
                            changed[j] = 1
                        if not (
                            T.abs(lo) < T.infinity("float32")
                            and T.abs(hi) < T.infinity("float32")
                        ):
                            T.atomic_or(Status[w, 2], 2)
                    if changed[j] != 0:
                        for k in T.unroll(3):
                            Covered[w, v, 0, k] = Boxes[w, v, 0, k] - slack
                            Covered[w, v, 1, k] = Boxes[w, v, 1, k] + slack
                    Dirty[w, v] = changed[j]
                    Moving[w, v] = moving
                    Factors[w, v] = 1.0
            T.reduce_max(changed, total, dim=0)
            Partial[w, block] = total[0]

    return main


@jit
def make_motion_control(worlds, n, tile=128):
    blocks = T.ceildiv(n, tile)
    extent = 1 << (int(blocks) - 1).bit_length()

    @T.prim_func
    def main(
        Partial: T.Tensor((worlds, blocks), "int32"),
        Control: T.Tensor((worlds, 8), "int32"),
        color: T.int32,
    ):
        with T.Kernel(worlds) as w:
            flags = T.alloc_fragment((extent,), "int32")
            dirty = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(extent):
                flags[j] = 0
                if j < blocks:
                    flags[j] = Partial[w, j]
            T.reduce_max(flags, dirty, dim=0)
            for j in T.Parallel(1):
                Control[w, 0] = dirty[0]
                Control[w, 2] = 0
                Control[w, 4] = 0
                Control[w, 7] = color
                if dirty[0] != 0:
                    Control[w, 3] += 1

    return main


@jit
def make_motion_retain(worlds, n, cap, nodes, tile=128):
    jobs = T.ceildiv(n, tile)

    @T.prim_func
    def main(
        Dirty: T.Tensor((worlds, n), "int32"),
        NodeDirty: T.Tensor((worlds, nodes), "int32"),
        Bounds: T.Tensor((worlds, nodes, 2, 3), "float32"),
        Pairs: T.Tensor((worlds, cap, 5), "int32"),
        Scratch: T.Tensor((worlds, cap, 5), "int32"),
        Control: T.Tensor((worlds, 8), "int32"),
        reset: T.int32,
    ):
        with T.Kernel(jobs, worlds) as (bx, w):
            if Control[w, 0] != 0:
                for step in T.serial(T.ceildiv(nodes, jobs * tile)):
                    for j in T.Parallel(tile):
                        node = (step * jobs + bx) * tile + j
                        if node < nodes:
                            NodeDirty[w, node] = 0
                            if reset != 0:
                                for k in T.unroll(3):
                                    Bounds[w, node, 0, k] = T.infinity("float32")
                                    Bounds[w, node, 1, k] = -T.infinity("float32")
                if reset == 0:
                    for step in T.serial(T.ceildiv(Control[w, 1], jobs * tile)):
                        for j in T.Parallel(tile):
                            p = (step * jobs + bx) * tile + j
                            if p < Control[w, 1]:
                                changed = T.alloc_var("int32", init=0)
                                for h in T.unroll(4):
                                    changed = changed | Dirty[w, Pairs[w, p, h + 1]]
                                if changed == 0:
                                    row = T.atomic_add(
                                        Control[w, 2], 1, return_prev=True
                                    )
                                    for h in T.unroll(5):
                                        Scratch[w, row, h] = Pairs[w, p, h]

    return main


@jit
def make_motion_grow(worlds, n, ni, nodes, nn, leaves, offset, kind, tile=128):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Covered: T.Tensor((worlds, n, 2, 3), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Tree: T.Tensor((worlds, nn, 4), "int32"),
        Leaves: T.Tensor((worlds, leaves), "int32"),
        Parents: T.Tensor((worlds, nn), "int32"),
        Bounds: T.Tensor((worlds, nodes, 2, 3), "float32"),
        NodeDirty: T.Tensor((worlds, nodes), "int32"),
        Control: T.Tensor((worlds, 8), "int32"),
    ):
        with T.Kernel(T.ceildiv(leaves, tile), worlds) as (bx, w):
            for j in T.Parallel(tile):
                ix = bx * tile + j
                if ix < leaves and Control[w, 0] != 0:
                    leaf = Leaves[w, ix]
                    primitive = Tree[w, leaf, 3]
                    changed = T.alloc_var("int32", init=0)
                    lo = T.alloc_local((3,), "float32")
                    hi = T.alloc_local((3,), "float32")
                    for k in T.unroll(3):
                        lo[k] = T.infinity("float32")
                        hi[k] = -T.infinity("float32")
                    for h in T.unroll(3 if kind == 0 else 2):
                        v = (
                            I[w, I[w, Field.tri_indices] + 3 * primitive + h]
                            if kind == 0
                            else I[w, I[w, Field.edge_indices] + 4 * primitive + h + 2]
                        )
                        changed = changed | Dirty[w, v]
                        for k in T.unroll(3):
                            lo[k] = T.min(lo[k], Covered[w, v, 0, k])
                            hi[k] = T.max(hi[k], Covered[w, v, 1, k])
                    if changed != 0:
                        node = T.alloc_var("int32", init=leaf)
                        while node >= 0:
                            T.atomic_or(NodeDirty[w, offset + node], 1)
                            for k in T.unroll(3):
                                T.atomic_min(Bounds[w, offset + node, 0, k], lo[k])
                                T.atomic_max(Bounds[w, offset + node, 1, k], hi[k])
                            node = Parents[w, node]

    return main


@jit
def make_motion_refit(worlds, n, ni, nodes, nn, offset, kind, leaf, count, tile=128):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Covered: T.Tensor((worlds, n, 2, 3), "float32"),
        Tree: T.Tensor((worlds, nn, 4), "int32"),
        Level: T.Tensor((worlds, count), "int32"),
        Bounds: T.Tensor((worlds, nodes, 2, 3), "float32"),
    ):
        with T.Kernel(T.ceildiv(count, tile), worlds) as (bx, w):
            for j in T.Parallel(tile):
                index = bx * tile + j
                if index < count:
                    node = Level[w, index]
                    for k in T.unroll(3):
                        lo = T.alloc_var("float32", init=T.infinity("float32"))
                        hi = T.alloc_var("float32", init=-T.infinity("float32"))
                        if leaf:
                            primitive = Tree[w, node, 3]
                            for h in T.unroll(3 if kind == 0 else 2):
                                vertex = (
                                    I[w, I[w, Field.tri_indices] + 3 * primitive + h]
                                    if kind == 0
                                    else I[
                                        w,
                                        I[w, Field.edge_indices]
                                        + 4 * primitive
                                        + h
                                        + 2,
                                    ]
                                )
                                lo = T.min(lo, Covered[w, vertex, 0, k])
                                hi = T.max(hi, Covered[w, vertex, 1, k])
                        else:
                            a, b = Tree[w, node, 0], Tree[w, node, 1]
                            lo = T.min(
                                Bounds[w, offset + a, 0, k], Bounds[w, offset + b, 0, k]
                            )
                            hi = T.max(
                                Bounds[w, offset + a, 1, k], Bounds[w, offset + b, 1, k]
                            )
                        Bounds[w, offset + node, 0, k] = lo
                        Bounds[w, offset + node, 1, k] = hi

    return main


@jit
def make_motion_query(worlds, n, ni, nodes, nn, offset, kind, ne, cap, tile=128):
    count = n if kind == 0 else ne

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        Covered: T.Tensor((worlds, n, 2, 3), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Tree: T.Tensor((worlds, nn, 4), "int32"),
        Bounds: T.Tensor((worlds, nodes, 2, 3), "float32"),
        NodeDirty: T.Tensor((worlds, nodes), "int32"),
        Scratch: T.Tensor((worlds, cap, 5), "int32"),
        Control: T.Tensor((worlds, 8), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
    ):
        with T.Kernel(T.ceildiv(count, tile), worlds) as (bx, w):
            for j in T.Parallel(tile):
                left = bx * tile + j
                if left < count and Control[w, 0] != 0:
                    lo = T.alloc_local((3,), "float32")
                    hi = T.alloc_local((3,), "float32")
                    ids = T.alloc_local((4,), "int32")
                    changed = T.alloc_var("int32", init=0)
                    for k in T.unroll(3):
                        lo[k] = T.infinity("float32")
                        hi[k] = -T.infinity("float32")
                    for h in T.unroll(1 if kind == 0 else 2):
                        v = (
                            left
                            if kind == 0
                            else I[w, I[w, Field.edge_indices] + 4 * left + h + 2]
                        )
                        ids[h] = v
                        changed = changed | Dirty[w, v]
                        for k in T.unroll(3):
                            lo[k] = T.min(lo[k], Covered[w, v, 0, k])
                            hi[k] = T.max(hi[k], Covered[w, v, 1, k])
                    node = T.alloc_var("int32", init=0)
                    while node < nn:
                        overlap = T.alloc_var(
                            "int32",
                            init=T.int32(
                                changed != 0 or NodeDirty[w, offset + node] != 0
                            ),
                        )
                        for k in T.unroll(3):
                            if (
                                lo[k] > Bounds[w, offset + node, 1, k]
                                or hi[k] < Bounds[w, offset + node, 0, k]
                            ):
                                overlap = 0
                        right = Tree[w, node, 3]
                        if overlap != 0 and right >= 0:
                            valid = T.alloc_var(
                                "int32", init=1 if kind == 0 else T.int32(left < right)
                            )
                            for h in T.unroll(3 if kind == 0 else 2):
                                v = (
                                    I[w, I[w, Field.tri_indices] + 3 * right + h]
                                    if kind == 0
                                    else I[
                                        w, I[w, Field.edge_indices] + 4 * right + h + 2
                                    ]
                                )
                                ids[h + (1 if kind == 0 else 2)] = v
                                for a in T.unroll(1 if kind == 0 else 2):
                                    if v == ids[a]:
                                        valid = 0
                            # Stale ancestors are conservative; only actual changed
                            # endpoints may replace pairs removed by retain.
                            pair_changed = T.alloc_var("int32", init=0)
                            for h in T.unroll(4):
                                pair_changed = pair_changed | Dirty[w, ids[h]]
                            if valid != 0 and pair_changed != 0:
                                # Growing leaf bounds may contain obsolete space.
                                # Test the current covered boxes before admission.
                                for k in T.unroll(3):
                                    rlo = T.alloc_var(
                                        "float32", init=T.infinity("float32")
                                    )
                                    rhi = T.alloc_var(
                                        "float32", init=-T.infinity("float32")
                                    )
                                    for h in T.unroll(1 if kind == 0 else 2, 4):
                                        rlo = T.min(rlo, Covered[w, ids[h], 0, k])
                                        rhi = T.max(rhi, Covered[w, ids[h], 1, k])
                                    if lo[k] > rhi or hi[k] < rlo:
                                        valid = 0
                                if valid != 0:
                                    row = T.atomic_add(
                                        Control[w, 2], 1, return_prev=True
                                    )
                                    if row < cap:
                                        Scratch[w, row, 0] = kind
                                        for h in T.unroll(4):
                                            Scratch[w, row, h + 1] = ids[h]
                                    else:
                                        T.atomic_or(Status[w, 2], 1)
                        if overlap != 0 and right < 0:
                            node += 1
                        else:
                            node = Tree[w, node, 2]

    return main


@jit
def make_motion_publish(worlds, n, cap, tile=128):
    @T.prim_func
    def main(
        Pairs: T.Tensor((worlds, cap, 5), "int32"),
        Scratch: T.Tensor((worlds, cap, 5), "int32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Axes: T.Tensor((worlds, cap, 3), "float32"),
        Control: T.Tensor((worlds, 8), "int32"),
    ):
        with T.Kernel(32, worlds) as (bx, w):
            if Control[w, 0] != 0:
                count = T.min(Control[w, 2], cap)
                for step in T.serial(T.ceildiv(count, 32 * tile)):
                    for j in T.Parallel(tile):
                        row = (step * 32 + bx) * tile + j
                        if row < count:
                            for h in T.unroll(5):
                                Pairs[w, row, h] = Scratch[w, row, h]
                            x = T.alloc_local((4, 3), "float32")
                            normal = T.alloc_local((3,), "float32")
                            weights = T.alloc_local((4,), "float32")
                            distance = T.alloc_local((1,), "float32")
                            for h in T.unroll(4):
                                for k in T.unroll(3):
                                    x[h, k] = (
                                        Q[w, Scratch[w, row, h + 1], k]
                                        - Q[w, Scratch[w, row, 1], k]
                                    )
                            pair_geometry(
                                Scratch[w, row, 0], x, weights, normal, distance
                            )
                            for k in T.unroll(3):
                                Axes[w, row, k] = normal[k]
                if bx == 0:
                    Control[w, 1] = count

    return main
