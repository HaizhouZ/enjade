# ruff: noqa: E741
"""GPU material normalization, canonical IDs and compact material records."""

import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field


@T.macro
def power_scale(value, clamp):
    exponent = T.alloc_var("int32", init=0)
    if value != 0:
        exponent = T.call_extern("int32", "ilogb", T.float64(value)) + 1
        if clamp:
            exponent = T.min(127, T.max(-126, exponent))
    return T.float32(T.call_extern("float64", "ldexp", T.float64(1), exponent))


@variants(())
def maxima_program():
    worlds, ni, nf, metadata = T.dynamic("worlds ni nf metadata")

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Counts: T.Tensor((3,), "int32"),
        Maxima: T.Tensor((14,), "float64"),
        Meta: T.Tensor((metadata,), "int32"),
    ):
        with T.Kernel(14, threads=128) as field:
            values = T.alloc_fragment((128,), "float64")
            total = T.alloc_fragment((1,), "float64")
            offset = T.alloc_var("int32", init=0)
            count = T.alloc_var("int32", init=0)
            stride = T.alloc_var("int32", init=1)
            column = T.alloc_var("int32", init=0)
            if field < 5:
                header = T.if_then_else(
                    field == 0,
                    Field.tri_poses,
                    T.if_then_else(
                        field == 1,
                        Field.tri_areas,
                        T.if_then_else(
                            field == 2,
                            Field.edge_rest_length,
                            T.if_then_else(
                                field == 3, Field.edge_rest_angle, Field.tet_poses
                            ),
                        ),
                    ),
                )
                offset = I[0, header]
                count = T.if_then_else(
                    field == 0,
                    Counts[0] * 4,
                    T.if_then_else(
                        field == 1,
                        Counts[0],
                        T.if_then_else(field == 4, Counts[2] * 9, Counts[1]),
                    ),
                )
            else:
                kind = (field - 5) // 3
                column = (field - 5) % 3
                stride = T.if_then_else(kind == 0, 5, T.if_then_else(kind == 1, 2, 3))
                offset = I[
                    0,
                    T.if_then_else(
                        kind == 0,
                        Field.tri_materials,
                        T.if_then_else(
                            kind == 1,
                            Field.edge_bending_properties,
                            Field.tet_materials,
                        ),
                    ),
                ]
                if kind != 1 or column < 2:
                    count = Counts[kind]
            T.clear(values)
            for block in T.serial(T.ceildiv(count * worlds, 128)):
                for lane in T.Parallel(128):
                    index = block * 128 + lane
                    if index < count * worlds:
                        value = T.float64(
                            F[
                                index // count,
                                offset + (index % count) * stride + column,
                            ]
                        )
                        if not T.call_extern("bool", "isfinite", value):
                            T.atomic_or(Meta[9], 1)
                        values[lane] = T.max(values[lane], T.abs(value))
            T.reduce_max(values, total, dim=0)
            for once in T.Parallel(1):
                Maxima[field] = total[0]

    return main


@variants(())
def scales_program():
    @T.prim_func
    def main(
        Maxima: T.Tensor((14,), "float64"),
        Geometry: T.Tensor((5,), "float32"),
        Material: T.Tensor((3, 6), "float32"),
    ):
        with T.Kernel(1, threads=32):
            for k in T.Parallel(5):
                Geometry[k] = power_scale(Maxima[k], True)
            for kind, field in T.Parallel(3, 6):
                value = T.alloc_var("float64", init=0)
                if field < 3:
                    value = Maxima[5 + kind * 3 + field]
                elif field == 3 and kind != 1:
                    value = Maxima[5 + kind * 3] + Maxima[6 + kind * 3]
                elif field == 4 and kind != 1:
                    value = 1
                Material[kind, field] = power_scale(value, False)

    return main


@variants(*[(kind, geometry) for kind in range(3) for geometry in (False, True)])
def material_keys_program(kind, geometry):
    worlds, ni, nf, n, width = T.dynamic("worlds ni nf n width")

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Scale: T.Tensor((5,), "float32"),
        Keys: T.Tensor((n, width), "uint32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < n:
                    for w in T.serial(worlds):
                        for c in T.serial(width // worlds):
                            value = T.alloc_var("float32", init=0)
                            if geometry:
                                if kind == 0:
                                    value = (
                                        F[w, I[0, Field.tri_poses] + 4 * e + c]
                                        / Scale[0]
                                        if c < 4
                                        else F[w, I[0, Field.tri_areas] + e] / Scale[1]
                                    )
                                elif kind == 1:
                                    value = (
                                        F[w, I[0, Field.edge_rest_length] + e]
                                        / Scale[2]
                                        if c == 0
                                        else F[w, I[0, Field.edge_rest_angle] + e]
                                        / Scale[3]
                                    )
                                else:
                                    value = (
                                        F[w, I[0, Field.tet_poses] + 9 * e + c]
                                        / Scale[4]
                                    )
                            else:
                                header = (
                                    Field.tri_materials
                                    if kind == 0
                                    else Field.edge_bending_properties
                                    if kind == 1
                                    else Field.tet_materials
                                )
                                stride = 5 if kind == 0 else 2 if kind == 1 else 3
                                value = F[w, I[0, header] + stride * e + c]
                            Keys[e, w * (width // worlds) + c] = T.reinterpret(
                                value, "uint32"
                            )

    return main


@variants((0,), (1,), (2,))
def record_flags_program(kind):
    ni, n = T.dynamic("ni n")

    @T.prim_func
    def main(I: T.Tensor((ni,), "int32"), Flags: T.Tensor((n,), "int32")):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < n:
                    valid = T.alloc_var("bool", init=True)
                    for k in T.unroll(3 if kind == 0 else 4):
                        field = (
                            Field.tri_indices
                            if kind == 0
                            else Field.edge_indices
                            if kind == 1
                            else Field.tet_indices
                        )
                        valid = (
                            valid and I[I[field] + (3 if kind == 0 else 4) * e + k] >= 0
                        )
                    Flags[e] = T.Cast("int32", valid)

    return main


@variants((0,), (1,), (2,))
def records_program(kind):
    ni, n = T.dynamic("ni n")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Flags: T.Tensor((n,), "int32"),
        Prefix: T.Tensor((n,), "int32"),
        Geo: T.Tensor((n,), "int32"),
        Mat: T.Tensor((n,), "int32"),
        Records: T.Tensor((n, 7), "int32"),
        Meta: T.Tensor((10,), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < n:
                    if Flags[e] != 0:
                        row = Prefix[e] - 1
                        Records[row, 0], Records[row, 1], Records[row, 2] = (
                            e,
                            Geo[e],
                            Mat[e],
                        )
                        Records[row, 6] = 0
                        for k in T.unroll(3 if kind == 0 else 4):
                            field = (
                                Field.tri_indices
                                if kind == 0
                                else Field.edge_indices
                                if kind == 1
                                else Field.tet_indices
                            )
                            Records[row, 3 + k] = I[
                                I[field] + (3 if kind == 0 else 4) * e + k
                            ]
                        for k in T.unroll(3 if kind == 0 else 4):
                            soft = T.if_then_else(
                                I[Field.body_count] > 0,
                                I[Field.soft_vertex_count],
                                I[Field.vertex_count],
                            )
                            if Records[row, 3 + k] >= soft:
                                T.atomic_or(Meta[9], 2)
                    if e == n - 1:
                        Meta[6 + kind] = Prefix[e]

    return main


@variants((0,), (1,))
def elements_program(kind):
    n, ng, nm = T.dynamic("n ng nm")

    @T.prim_func
    def main(
        Records: T.Tensor((n, 7), "int32"),
        Geometry: T.Tensor((ng, 1, 4 if kind == 0 else 2), "float32"),
        Area: T.Tensor((ng, 1), "float32"),
        Material: T.Tensor((nm, 1, 4 if kind == 0 else 2), "float32"),
        Tail: T.Tensor((nm, 1, 2 if kind == 0 else 1), "uint32"),
        GS: T.Tensor((5,), "float32"),
        MS: T.Tensor((3, 6), "float32"),
        Elements: T.Tensor((n, 17), "uint32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                e = block * 128 + lane
                if e < n:
                    g, m = Records[e, 1], Records[e, 2]
                    for k in T.unroll(17):
                        Elements[e, k] = 0
                    for k in T.unroll(4):
                        Elements[e, k] = T.Cast("uint32", Records[e, 3 + k])
                    Elements[e, 4], Elements[e, 5] = (
                        T.uint32(kind),
                        T.Cast("uint32", Records[e, 0]),
                    )
                    Elements[e, 6] = Tail[m, 0, 1 if kind == 0 else 0]
                    for k in T.unroll(4 if kind == 0 else 2):
                        value = T.call_extern(
                            "float",
                            "__fmul_rn",
                            Geometry[g, 0, k],
                            GS[0 if kind == 0 else 2 + k],
                        )
                        Elements[e, 7 + k] = T.reinterpret(value, "uint32")
                        value = T.call_extern(
                            "float", "__fmul_rn", Material[m, 0, k], MS[kind, k]
                        )
                        Elements[e, 11 + k] = T.reinterpret(value, "uint32")
                    measure = T.alloc_var("float32", init=1)
                    if kind == 0:
                        value = T.call_extern(
                            "float",
                            "__fmul_rn",
                            T.reinterpret(Tail[m, 0, 0], "float32"),
                            MS[0, 4],
                        )
                        value = T.call_extern("float", "__fadd_rn", T.float32(1), value)
                        Elements[e, 15] = T.reinterpret(value, "uint32")
                        measure = Area[g, 0] * GS[1]
                    Elements[e, 16] = T.reinterpret(measure, "uint32")

    return main


@variants(())
def topology_keys_program():
    elements, pairs = T.dynamic("elements pairs")

    @T.prim_func
    def main(
        Elements: T.Tensor((elements, 17), "int32"),
        Corners: T.Tensor((elements * 4, 2), "uint32"),
        Pairs: T.Tensor((pairs, 2), "uint32"),
        Sources: T.Tensor((pairs,), "int32"),
        soft: T.int32,
    ):
        with T.Kernel(T.ceildiv(T.max(elements * 10, soft), 128), threads=128) as block:
            for lane in T.Parallel(128):
                job = block * 128 + lane
                if job < elements * 4:
                    e, c = job // 4, job % 4
                    arity = T.if_then_else(Elements[e, 4] == 0, 3, 4)
                    Corners[job, 0] = T.if_then_else(
                        c < arity,
                        T.Cast("uint32", Elements[e, c]),
                        T.uint32(0xFFFFFFFF),
                    )
                    Corners[job, 1] = T.Cast("uint32", job)
                if job < elements * 10:
                    e, pair = job // 10, job % 10
                    arity = T.if_then_else(Elements[e, 4] == 0, 3, 4)
                    Pairs[job, 0], Pairs[job, 1] = (
                        T.uint32(0xFFFFFFFF),
                        T.uint32(0xFFFFFFFF),
                    )
                    Sources[job] = -1
                    index = T.alloc_var("int32", init=0)
                    for a in T.unroll(4):
                        for b in T.unroll(a, 4):
                            if a < arity and b < arity:
                                if index == pair:
                                    v, u = Elements[e, a], Elements[e, b]
                                    Pairs[job, 0], Pairs[job, 1] = (
                                        T.Cast("uint32", T.min(v, u)),
                                        T.Cast("uint32", T.max(v, u)),
                                    )
                                    i = T.if_then_else(v <= u, a, b)
                                    j = T.if_then_else(v <= u, b, a)
                                    Sources[job] = e * 16 + i * 4 + j
                                index += 1
                if job < soft:
                    Pairs[elements * 10 + job, 0] = T.Cast("uint32", job)
                    Pairs[elements * 10 + job, 1] = T.Cast("uint32", job)
                    Sources[elements * 10 + job] = -1

    return main


@variants(("flags",), ("publish",))
def pair_sources_program(mode):
    n, pairs = T.dynamic("n pairs")

    @T.prim_func
    def main(
        Keys: T.Tensor((n, 2), "uint32"),
        Order: T.Tensor((n,), "int32"),
        Codes: T.Tensor((n,), "int32"),
        Groups: T.Tensor((n,), "int32"),
        Prefix: T.Tensor((n,), "int32"),
        Pairs: T.Tensor((pairs, 2), "int32"),
        Offsets: T.Tensor((pairs + 1,), "int32"),
        Sources: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    raw = Order[i]
                    valid = Codes[raw] >= 0
                    if mode == "flags":
                        Prefix[i] = T.Cast("int32", valid)
                    else:
                        group = Groups[raw]
                        if valid:
                            Sources[Prefix[i] - 1] = Codes[raw]
                        if i == 0 or Groups[Order[T.max(0, i - 1)]] != group:
                            if group <= pairs:
                                Offsets[group] = Prefix[i] - T.Cast("int32", valid)
                            if group < pairs:
                                for k in T.unroll(2):
                                    Pairs[group, k] = T.Cast("int32", Keys[raw, k])
                        if i == n - 1:
                            Offsets[pairs] = Prefix[i]

    return main


@variants(())
def directed_keys_program():
    pairs = T.dynamic("pairs")

    @T.prim_func
    def main(
        Pairs: T.Tensor((pairs, 2), "int32"),
        Offsets: T.Tensor((pairs + 1,), "int32"),
        Keys: T.Tensor((pairs * 2, 2), "uint32"),
    ):
        with T.Kernel(T.ceildiv(pairs, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < pairs:
                    for side in T.unroll(2):
                        valid = Offsets[i] < Offsets[i + 1] and (
                            side == 0 or Pairs[i, 0] != Pairs[i, 1]
                        )
                        for k in T.unroll(2):
                            Keys[2 * i + side, k] = T.if_then_else(
                                valid,
                                T.Cast("uint32", Pairs[i, (k + side) % 2]),
                                T.uint32(0xFFFFFFFF),
                            )

    return main


@variants(())
def csr_program():
    n, vertices, entries = T.dynamic("n vertices entries")

    @T.prim_func
    def main(
        Keys: T.Tensor((n, 2), "uint32"),
        Order: T.Tensor((n,), "int32"),
        Rows: T.Tensor((vertices + 1,), "int32"),
        Values: T.Tensor((entries,), "int32"),
    ):
        with T.Kernel(
            T.ceildiv(T.max(vertices + 1, entries), 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i <= vertices:
                    low = T.alloc_var("int32", init=0)
                    high = T.alloc_var("int32", init=n)
                    while low < high:
                        mid = (low + high) // 2
                        if Keys[Order[mid], 0] < T.Cast("uint32", i):
                            low = mid + 1
                        else:
                            high = mid
                    Rows[i] = low
                if i < entries:
                    Values[i] = T.Cast("int32", Keys[Order[i], 1])

    return main


@variants(())
def capacity_program():
    soft, entries = T.dynamic("soft entries")

    @T.prim_func
    def main(
        Rows: T.Tensor((soft + 1,), "int32"),
        Cols: T.Tensor((entries,), "int32"),
        Meta: T.Tensor((3,), "int32"),
    ):
        with T.Kernel(1, threads=128):
            totals = T.alloc_fragment((128,), "int32")
            reduced = T.alloc_fragment((1,), "int32")
            T.clear(totals)
            for block in T.serial(T.ceildiv(soft, 128)):
                for lane in T.Parallel(128):
                    row = block * 128 + lane
                    if row < soft:
                        degree = T.max(8, Rows[row + 1] - Rows[row])
                        padded = T.alloc_var("int32", init=1)
                        while padded < degree:
                            padded *= 2
                        totals[lane] += padded
            T.reduce_sum(totals, reduced, dim=0)
            for once in T.Parallel(1):
                Meta[0], Meta[1] = Rows[soft], reduced[0]

    return main


@variants(("uint16",), ("uint32",))
def cast_ids_program(dtype):
    n = T.dynamic("n")

    @T.prim_func
    def main(Input: T.Tensor((n,), "int32"), Output: T.Tensor((n,), dtype)):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    Output[i] = T.Cast(dtype, Input[i])

    return main


@variants(("bits",), ("degrees",))
def support_program(mode):
    soft, nodes, words, cols = T.dynamic("soft nodes words cols")

    @T.prim_func
    def main(
        Rows: T.Tensor((soft + 1,), "int32"),
        Cols: T.Tensor((cols,), "int32"),
        Bits: T.Tensor((nodes, words), "int32"),
        Degrees: T.Tensor((nodes,), "int32"),
    ):
        with T.Kernel(T.ceildiv(nodes, 128), threads=128) as block:
            for lane in T.Parallel(128):
                row = block * 128 + lane
                if row < nodes:
                    if mode == "bits":
                        for w in T.serial(words):
                            Bits[row, w] = 0
                        if row < soft:
                            for entry in T.serial(Rows[row], Rows[row + 1]):
                                col = Cols[entry]
                                if col != row:
                                    Bits[row, col // 32] = Bits[
                                        row, col // 32
                                    ] | T.Cast(
                                        "int32", T.uint32(1) << T.uint32(col % 32)
                                    )
                        else:
                            for col in T.serial(soft, nodes):
                                Bits[row, col // 32] = Bits[row, col // 32] | T.Cast(
                                    "int32", T.uint32(1) << T.uint32(col % 32)
                                )
                    else:
                        count = T.alloc_var("int32", init=0)
                        for w in T.serial(words):
                            count += T.call_extern(
                                "int32", "__popc", T.Cast("uint32", Bits[row, w])
                            )
                        Degrees[row] = T.bitwise_not(count)

    return main


@variants(())
def arena_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Tree: T.Tensor((n,), "int8"), pool: T.int32, unit: T.int32, occupied: T.int32
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                node = block * 128 + lane
                if node < n:
                    value = T.alloc_var("int32", init=-1)
                    if node > 0:
                        depth = 31 - T.call_extern("int32", "__clz", node)
                        span = pool >> depth
                        base = (node - (1 << depth)) * span
                        parent_base = (base // (span * 2)) * (span * 2)
                        if node == 1 or (
                            parent_base < occupied and parent_base + 2 * span > occupied
                        ):
                            free = T.min(span, T.max(0, base + span - occupied)) // unit
                            if free > 0:
                                value = 31 - T.call_extern("int32", "__clz", free)
                    Tree[node] = T.Cast("int8", value)

    return main


@variants(())
def intervals_program():
    geometry, nodes = T.dynamic("geometry nodes")

    @T.prim_func
    def main(
        Offsets: T.Tensor((geometry + 1,), "int32"),
        Ends: T.Tensor((geometry,), "int32"),
        Reserve: T.Tensor((4 * geometry,), "int32"),
        Rows: T.Tensor((4 * nodes + 1,), "int32"),
        reserve: T.int32,
        dense: T.int32,
    ):
        with T.Kernel(
            T.ceildiv(T.max(4 * geometry, 4 * nodes + 1), 128), threads=128
        ) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < 4 * geometry:
                    Reserve[i] = T.if_then_else(i < geometry, reserve, 0)
                if i <= geometry:
                    Offsets[i] = T.if_then_else(i < geometry, i * reserve, 0)
                if i < geometry:
                    Ends[i] = i * reserve
                if i < 4 * nodes + 1:
                    Rows[i] = 0
                    if dense != 0 and i < 4 * nodes:
                        if i % 4 < 2:
                            Rows[i] = (i // 4) * nodes
                        elif i % 4 == 2:
                            Rows[i] = nodes

    return main


@variants(())
def work_plan_program():
    dofs, blocks = T.dynamic("dofs blocks")

    @T.prim_func
    def main(
        Bounds: T.Tensor((blocks + 1,), "int32"),
        Start: T.Tensor((dofs,), "int32"),
        Size: T.Tensor((dofs,), "int32"),
        soft: T.int32,
        first_mixed: T.int32,
        partition_step: T.float64,
    ):
        with T.Kernel(T.ceildiv(T.max(dofs, blocks + 1), 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < dofs:
                    width = T.if_then_else(i < 3 * soft, 3, 6)
                    base = T.if_then_else(i < 3 * soft, 0, 3 * soft)
                    Start[i] = base + (i - base) // width * width
                    Size[i] = width
                if i <= blocks:
                    if partition_step > 0:
                        unit = T.Cast("int32", T.float64(i) * partition_step)
                        Bounds[i] = T.min(unit, soft) * 3 + T.max(0, unit - soft) * 6
                    else:
                        full = soft // 96
                        Bounds[i] = T.if_then_else(
                            i <= full,
                            i * 288,
                            full * 288 + first_mixed + (i - full - 1) * 288,
                        )
                    if i == blocks:
                        Bounds[i] = dofs

    return main
