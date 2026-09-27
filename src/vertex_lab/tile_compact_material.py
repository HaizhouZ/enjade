# ruff: noqa: E741
"""Direct parameterized TileLang baseline material and two-worker local kernels."""

import tilelang.language.common as T
from .fields import Field
from .tile_backend import jit
from .tile_math import membrane, bending, tet, determinant
from .precompute_math import sym_index
from .tile_contact_slots import slot_contact
from .tile_plane_store import plane_force
from .tile_backend import compact_local_residency


@T.macro
def load_generic_corners(
    count, Generic, Q16, qcenter, color, bx, step, vv, w, order, corners, x
):
    qtmp = T.alloc_local((4,), "float16")
    for h in T.unroll(count):
        corners[h, 0] = T.int32(Generic[color, bx, step, vv, 5 + h])
        if order == h:
            for k in T.unroll(3):
                x[h, k] = T.float32(qcenter[k])
        else:
            for j in T.vectorized(4):
                qtmp[j] = Q16[corners[h, 0], w, j]
            for k in T.unroll(3):
                x[h, k] = T.float32(qtmp[k])


@T.macro
def finish_local(
    worlds,
    subgroup,
    Jobs,
    color,
    bx,
    AllI,
    AllF,
    AllQ,
    AllD,
    ni,
    nf,
    n,
    layout,
    ContactH,
    partial,
    PlaneState,
    PlaneActive,
    PlaneDepth,
    PlaneTable,
    planes,
):
    for local_v, w in T.Parallel(8, worlds):
        vv = local_v + subgroup * 8
        vertex = Jobs[color, bx, vv]
        if vertex >= 0:
            if (
                AllI[w, layout[Field.particle_flags] + vertex] & 1 != 0
                and AllF[w, layout[Field.particle_mass] + vertex] != 0
            ):
                T.make_tensor(
                    AllI.access_ptr("rw", offset=w * ni), (ni,), "int32", strides=(1,)
                )
                F = T.make_tensor(
                    AllF.access_ptr("rw", offset=w * nf), (nf,), "float32", strides=(1,)
                )
                Q = T.make_tensor(
                    AllQ.access_ptr("rw", offset=w * (3 * n)),
                    (n, 3),
                    "float32",
                    strides=(3, 1),
                )
                ff = T.alloc_local((3,), "float32")
                hh = T.alloc_local((3, 3), "float32")
                cf = T.alloc_local((3,), "float32")
                ch = T.alloc_local((3, 3), "float32")
                for j in T.unroll(3):
                    ff[j] = 0.0
                    cf[j] = 0.0
                    for k in T.unroll(3):
                        hh[j, k] = 0.0
                        ch[j, k] = ContactH[0, vertex, sym_index(j, k, 3), w]
                for part in T.unroll(2):
                    for j in T.unroll(3):
                        ff[j] += partial[j, local_v, part, w]
                        cf[j] += partial[12 + j, local_v, part, w]
                        for k in T.unroll(3):
                            hh[j, k] += partial[3 + j * 3 + k, local_v, part, w]
                            ch[j, k] += partial[15 + j * 3 + k, local_v, part, w]
                for j in T.unroll(3):
                    for k in T.unroll(3):
                        if k >= j:
                            ContactH[0, vertex, sym_index(j, k, 3), w] = ch[j, k]
                        else:
                            ch[j, k] = ch[k, j]
                plane_force(
                    vertex,
                    w,
                    planes,
                    F,
                    Q,
                    layout,
                    PlaneState,
                    PlaneActive,
                    PlaneDepth,
                    PlaneTable,
                    cf,
                    ch,
                )
                mass = F[layout[Field.particle_mass] + vertex]
                invdt2 = 1.0 / (F[layout[Field.dt]] * F[layout[Field.dt]])
                for j in T.unroll(3):
                    ff[j] = ff[j] + (
                        (F[layout[Field.inertia] + 3 * vertex + j] - Q[vertex, j])
                        * (mass * invdt2)
                        + cf[j]
                    )
                    for k in T.unroll(3):
                        hh[j, k] = (
                            hh[j, k]
                            + T.if_then_else(j == k, mass * invdt2, 0.0)
                            + ch[j, k]
                        )
                det = T.alloc_var("float32", init=determinant(hh))
                if T.abs(det) > 1e-08:
                    inv = 1.0 / det
                    for k in T.unroll(3):
                        a, b = ((k + 1) % 3, (k + 2) % 3)
                        co0 = hh[1, a] * hh[2, b] - hh[2, a] * hh[1, b]
                        co1 = hh[2, a] * hh[0, b] - hh[0, a] * hh[2, b]
                        co2 = hh[0, a] * hh[1, b] - hh[1, a] * hh[0, b]
                        AllD[w, 3 * vertex + k] += (
                            co0 * ff[0] + co1 * ff[1] + co2 * ff[2]
                        ) * inv
            else:
                for k in T.unroll(3):
                    AllD[w, 3 * vertex + k] = 0.0


@T.macro
def assemble_contacts(
    I,
    F,
    layout,
    vertex,
    part,
    w,
    ContactData,
    ContactResponse,
    ContactPrevious,
    cf,
    ch,
    SlotWeights,
):
    for batch_contact in T.serial(
        T.ceildiv(
            I[layout[Field.contact_offsets] + vertex + 1]
            - I[layout[Field.contact_offsets] + vertex],
            2,
        )
    ):
        p = I[layout[Field.contact_offsets] + vertex] + batch_contact * 2 + part
        if p < I[layout[Field.contact_offsets] + vertex + 1]:
            entry = I[layout[Field.contact_inc] + p]
            slot_contact(
                entry // 4,
                entry % 4,
                p,
                0,
                w,
                F,
                layout,
                ContactData,
                ContactResponse,
                ContactPrevious,
                cf,
                ch,
                SlotWeights,
            )


@T.macro
def assemble_membrane(e, order, I, F, Q, ff, hh, layout, x, corners, numbers, flags):
    membrane(
        e,
        order,
        I,
        F,
        Q,
        F[layout[Field.dt]],
        ff,
        hh,
        static_layout=layout,
        bind_scalars=True,
        element_positions=(x,),
        record=(corners, numbers, 0, 0),
        material_flags=flags,
        prepared=True,
        material_record=True,
    )


@T.macro
def assemble_bending(e, order, I, F, Q, ff, hh, layout, x, corners, numbers, flags):
    bending(
        e,
        order,
        I,
        F,
        Q,
        F[layout[Field.dt]],
        ff,
        hh,
        static_layout=layout,
        bind_scalars=True,
        element_positions=(x,),
        record=(corners, numbers, 0, 0),
        material_flags=flags,
        prepared=True,
        contracted=True,
        compact=True,
        reuse_indices=True,
        stream_geometry=True,
    )


@T.macro
def assemble_tet(e, order, I, F, Q, ff, hh, layout, x, corners, numbers, flags):
    tet(
        e,
        order,
        I,
        F,
        Q,
        F[layout[Field.dt]],
        ff,
        hh,
        static_layout=layout,
        bind_scalars=True,
        element_positions=(x,),
        record=(corners, numbers, 0, 0),
        material_flags=flags,
        compact=True,
        prepared_record=True,
        material_record=True,
        reconstruct_gradient=True,
        early_gradient=True,
    )


def table_component(table, row, world, component):
    return (
        table[row, world, component] if len(table.shape) == 3 else table[0, component]
    )


def table_tail(table, row, world):
    return table[row, world] if len(table.shape) == 2 else table[0]


@T.macro
def assemble_record(
    kind,
    e,
    order,
    I,
    F,
    Q,
    ff,
    hh,
    layout,
    x,
    corners,
    g,
    mat,
    w,
    cg,
    cgt,
    cm,
    cmt,
    Prior0,
    Prior1,
    Prior2,
    Prior2Tail,
    geometry_scales,
    material_scales,
):
    numbers = T.alloc_local((21, 1), "float32")
    prior4 = T.alloc_local((4,), "float16")
    prior2 = T.alloc_local((2,), "float16")
    if kind == 0:
        for j in T.unroll(21):
            numbers[j, 0] = 0.0
        numbers[0, 0] = (
            T.float32(table_component(cm, mat, w, 0)) * material_scales[0][0]
        )
        numbers[1, 0] = (
            T.float32(table_component(cm, mat, w, 1)) * material_scales[0][1]
        )
        numbers[2, 0] = (
            T.float32(table_component(cm, mat, w, 2)) * material_scales[0][2]
        )
        numbers[19, 0] = (
            T.float32(table_component(cm, mat, w, 3)) * material_scales[0][3]
        )
        numbers[20, 0] = (
            1.0 + T.float32(table_component(cmt, mat, w, 0)) * material_scales[0][4]
        )
        flags = T.int32(T.reinterpret(table_component(cmt, mat, w, 1), "uint16"))
        for j in T.unroll(4):
            numbers[3 + j, 0] = (
                T.float32(table_component(cg, g, w, j)) * geometry_scales[0]
            )
        numbers[7, 0] = T.float32(table_tail(cgt, g, w)) * geometry_scales[1]
        if flags & 2 != 0:
            for vc in T.vectorized(4):
                prior4[vc] = Prior0[e, w, vc]
            for j in T.unroll(3):
                numbers[8 + j, 0] = T.float32(prior4[j]) + T.float32(j != 1)
        assemble_membrane(e, order, I, F, Q, ff, hh, layout, x, corners, numbers, flags)
    elif kind == 1:
        for j in T.unroll(21):
            numbers[j, 0] = 0.0
        numbers[0, 0] = (
            T.float32(table_component(cm, mat, w, 0)) * material_scales[1][0]
        )
        numbers[1, 0] = (
            T.float32(table_component(cm, mat, w, 1)) * material_scales[1][1]
        )
        flags = T.int32(T.reinterpret(table_component(cmt, mat, w, 0), "uint16"))
        numbers[2, 0] = T.float32(table_component(cg, g, w, 0)) * geometry_scales[2]
        numbers[3, 0] = T.float32(table_component(cg, g, w, 1)) * geometry_scales[3]
        if flags & 2 != 0:
            for vc in T.vectorized(2):
                prior2[vc] = Prior1[e, w, vc]
            numbers[4, 0] = T.float32(prior2[0]) + numbers[3, 0]
            numbers[5, 0] = T.float32(T.reinterpret(prior2[1], "uint16"))
        assemble_bending(e, order, I, F, Q, ff, hh, layout, x, corners, numbers, flags)
    elif kind == 2:
        for j in T.unroll(21):
            numbers[j, 0] = 0.0
        numbers[0, 0] = (
            T.float32(table_component(cm, mat, w, 0)) * material_scales[2][0]
        )
        numbers[1, 0] = (
            T.float32(table_component(cm, mat, w, 1)) * material_scales[2][1]
        )
        numbers[2, 0] = (
            T.float32(table_component(cm, mat, w, 2)) * material_scales[2][2]
        )
        numbers[19, 0] = (
            T.float32(table_component(cm, mat, w, 3)) * material_scales[2][3]
        )
        numbers[20, 0] = (
            1.0 + T.float32(table_component(cmt, mat, w, 0)) * material_scales[2][4]
        )
        flags = T.int32(T.reinterpret(table_component(cmt, mat, w, 1), "uint16"))
        for j in T.unroll(8):
            numbers[3 + j, 0] = (
                T.float32(table_component(cg, g, w, j)) * geometry_scales[4]
            )
        numbers[11, 0] = T.float32(table_tail(cgt, g, w)) * geometry_scales[4]
        numbers[12, 0] = F[layout[Field.prior_tet_state] + e * 19]
        if flags & 2 != 0:
            for vc in T.vectorized(4):
                prior4[vc] = Prior2[e, w, vc]
            for vc in T.vectorized(2):
                prior2[vc] = Prior2Tail[e, w, vc]
            numbers[13, 0] = T.float32(prior4[0]) + 1.0
            numbers[14, 0] = T.float32(prior4[1]) + 0.0
            numbers[15, 0] = T.float32(prior4[2]) + 0.0
            numbers[16, 0] = T.float32(prior4[3]) + 1.0
            numbers[17, 0] = T.float32(prior2[0]) + 0.0
            numbers[18, 0] = T.float32(prior2[1]) + 1.0
        assemble_tet(e, order, I, F, Q, ff, hh, layout, x, corners, numbers, flags)


@jit
def make_uniform_local(
    n,
    worlds,
    ni,
    nf,
    cap,
    layout,
    geo_counts,
    mat_counts,
    element_counts,
    geometry_scales,
    material_scales,
    id_dtype,
    colors,
    blocks,
    steps,
    aliases,
    geos,
    mats,
    gslots,
    mslots,
    programs,
    ops_width,
    planes,
):

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        AllD: T.Tensor((worlds, 3 * n), "float32"),
        Q16: T.Tensor((n, worlds, 4), "float16"),
        ContactData: T.Tensor((worlds, 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        ContactH: T.Tensor((1, n, 6, worlds), "float32"),
        ContactPrevious: T.Tensor((1, 4 * cap, 2, worlds), "float32"),
        Geo0: T.Tensor((max(1, geo_counts[0]), worlds, 4), "float16"),
        Mat0: T.Tensor((max(1, mat_counts[0]), worlds, 4), "float16"),
        Mat0Tail: T.Tensor((max(1, mat_counts[0]), worlds, 2), "float16"),
        Geo0Tail: T.Tensor((max(1, geo_counts[0]), worlds), "float16"),
        Geo1: T.Tensor((max(1, geo_counts[1]), worlds, 2), "float16"),
        Mat1: T.Tensor((max(1, mat_counts[1]), worlds, 2), "float16"),
        Mat1Tail: T.Tensor((max(1, mat_counts[1]), worlds, 1), "uint16"),
        Geo2: T.Tensor((max(1, geo_counts[2]), worlds, 8), "float16"),
        Mat2: T.Tensor((max(1, mat_counts[2]), worlds, 4), "float16"),
        Mat2Tail: T.Tensor((max(1, mat_counts[2]), worlds, 2), "float16"),
        Geo2Tail: T.Tensor((max(1, geo_counts[2]), worlds), "float16"),
        Prior0: T.Tensor((max(1, element_counts[0]), worlds, 4), "float16"),
        Prior1: T.Tensor((max(1, element_counts[1]), worlds, 2), "float16"),
        Prior2: T.Tensor((max(1, element_counts[2]), worlds, 4), "float16"),
        Prior2Tail: T.Tensor((max(1, element_counts[2]), worlds, 2), "float16"),
        Jobs: T.Tensor((colors, blocks, 16), "int32"),
        BlockProgram: T.Tensor((colors, blocks), "int32"),
        Elements: T.Tensor((colors, blocks, steps, 16), id_dtype),
        Aliases: T.Tensor((colors, blocks, aliases, 16), id_dtype),
        GeoBinding: T.Tensor((colors, blocks, geos), id_dtype),
        MatBinding: T.Tensor((colors, blocks, mats), id_dtype),
        GeoKinds: T.Tensor((colors, blocks, geos), id_dtype),
        MatKinds: T.Tensor((colors, blocks, mats), id_dtype),
        GSlots: T.Tensor((colors, blocks, gslots, 16), id_dtype),
        MSlots: T.Tensor((colors, blocks, mslots, 16), id_dtype),
        Ops: T.Tensor((programs, steps, ops_width), id_dtype),
        Steps: T.Tensor((programs,), "int32"),
        AliasCounts: T.Tensor((programs,), "int32"),
        color: T.int32,
        PlaneState: T.Tensor((max(1, planes), n, 4, worlds), "float32"),
        PlaneActive: T.Tensor((max(1, planes), n, worlds), "int32"),
        PlaneDepth: T.Tensor((max(1, planes), n, worlds), "float32"),
        PlaneTable: T.Tensor((worlds, max(1, planes), 22), "float32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
    ):
        with T.Kernel(2 * blocks, threads=128) as physical_bx:
            compact_local_residency()
            bx = physical_bx // 2
            subgroup = physical_bx % 2
            program = BlockProgram[color, bx]
            schedule = T.alloc_shared((steps, ops_width), id_dtype)
            T.copy(Ops[program, 0:steps, 0:ops_width], schedule)
            cg = T.alloc_shared((geos, worlds, 8), "float16")
            cgt = T.alloc_shared((geos, worlds), "float16")
            cm = T.alloc_shared((mats, worlds, 4), "float16")
            cmt = T.alloc_shared((mats, worlds, 2), "float16")
            gs = T.alloc_shared((gslots, 16), id_dtype)
            ms = T.alloc_shared((mslots, 16), id_dtype)
            T.copy(GSlots[color, bx, 0:gslots, 0:16], gs)
            T.copy(MSlots[color, bx, 0:mslots, 0:16], ms)
            for slot, w in T.Parallel(geos, worlds):
                kind = T.int32(GeoKinds[color, bx, slot])
                row = T.int32(GeoBinding[color, bx, slot])
                if kind == 0:
                    for j in T.vectorized(4):
                        cg[slot, w, j] = Geo0[row, w, j]
                    cgt[slot, w] = Geo0Tail[row, w]
                elif kind == 1:
                    for j in T.vectorized(2):
                        cg[slot, w, j] = Geo1[row, w, j]
                elif kind == 2:
                    for j in T.vectorized(8):
                        cg[slot, w, j] = Geo2[row, w, j]
                    cgt[slot, w] = Geo2Tail[row, w]
            for slot, w in T.Parallel(mats, worlds):
                kind = T.int32(MatKinds[color, bx, slot])
                row = T.int32(MatBinding[color, bx, slot])
                if kind == 0:
                    for j in T.vectorized(4):
                        cm[slot, w, j] = Mat0[row, w, j]
                    for j in T.vectorized(2):
                        cmt[slot, w, j] = Mat0Tail[row, w, j]
                elif kind == 1:
                    for j in T.vectorized(2):
                        cm[slot, w, j] = Mat1[row, w, j]
                    cmt[slot, w, 0] = T.reinterpret(Mat1Tail[row, w, 0], "float16")
                elif kind == 2:
                    for j in T.vectorized(4):
                        cm[slot, w, j] = Mat2[row, w, j]
                    for j in T.vectorized(2):
                        cmt[slot, w, j] = Mat2Tail[row, w, j]
            partial = T.alloc_shared((24, 8, 2, worlds), "float32")
            qs = T.alloc_shared((aliases, 8, worlds, 4), "float16")
            for alias, local_v, w in T.Parallel(aliases, 8, worlds):
                vv = local_v + subgroup * 8
                if alias < AliasCounts[program] and Jobs[color, bx, vv] >= 0:
                    for j in T.vectorized(4):
                        qs[alias, local_v, w, j] = Q16[
                            T.int32(Aliases[color, bx, alias, vv]), w, j
                        ]
            T.sync_threads()
            for local_v, part, w in T.Parallel(8, 2, worlds):
                vv = local_v + subgroup * 8
                vertex = Jobs[color, bx, vv]
                I = T.make_tensor(
                    AllI.access_ptr("rw", offset=w * ni), (ni,), "int32", strides=(1,)
                )
                F = T.make_tensor(
                    AllF.access_ptr("rw", offset=w * nf), (nf,), "float32", strides=(1,)
                )
                Q = T.make_tensor(
                    AllQ.access_ptr("rw", offset=w * (3 * n)),
                    (n, 3),
                    "float32",
                    strides=(3, 1),
                )
                ff = T.alloc_local((3,), "float32")
                hh = T.alloc_local((3, 3), "float32")
                x = T.alloc_local((4, 3), "float32")
                corners = T.alloc_local((4, 1), "int32")
                qtmp = T.alloc_local((4,), "float16")
                cf = T.alloc_local((3,), "float32")
                ch = T.alloc_local((3, 3), "float32")
                for j in T.unroll(3):
                    ff[j] = 0.0
                    cf[j] = 0.0
                    for k in T.unroll(3):
                        hh[j, k] = 0.0
                        ch[j, k] = 0.0
                if vertex >= 0:
                    if (
                        AllI[w, layout[Field.particle_flags] + vertex] & 1 != 0
                        and AllF[w, layout[Field.particle_mass] + vertex] != 0
                    ):
                        for j in T.unroll(3):
                            ff[j] = 0.0
                            for k in T.unroll(3):
                                hh[j, k] = 0.0
                        for batch in T.serial(T.ceildiv(Steps[program], 2)):
                            step = batch * 2 + part
                            if step < Steps[program]:
                                kind = T.int32(schedule[step, 0])
                                order = T.int32(schedule[step, 1])
                                g = T.int32(gs[T.int32(schedule[step, 2]), vv])
                                mat = T.int32(ms[T.int32(schedule[step, 3]), vv])
                                e = T.int32(Elements[color, bx, step, vv])
                                for h in T.unroll(4):
                                    if h < 3 or kind != 0:
                                        corners[h, 0] = T.int32(
                                            Aliases[
                                                color,
                                                bx,
                                                T.int32(schedule[step, 4 + h]),
                                                vv,
                                            ]
                                        )
                                        for j in T.vectorized(4):
                                            qtmp[j] = qs[
                                                T.int32(schedule[step, 4 + h]),
                                                local_v,
                                                w,
                                                j,
                                            ]
                                        for k in T.unroll(3):
                                            x[h, k] = T.float32(qtmp[k])
                                assemble_record(
                                    kind,
                                    e,
                                    order,
                                    I,
                                    F,
                                    Q,
                                    ff,
                                    hh,
                                    layout,
                                    x,
                                    corners,
                                    g,
                                    mat,
                                    w,
                                    cg,
                                    cgt,
                                    cm,
                                    cmt,
                                    Prior0,
                                    Prior1,
                                    Prior2,
                                    Prior2Tail,
                                    geometry_scales,
                                    material_scales,
                                )
                        assemble_contacts(
                            I,
                            F,
                            layout,
                            vertex,
                            part,
                            w,
                            ContactData,
                            ContactResponse,
                            ContactPrevious,
                            cf,
                            ch,
                            SlotWeights,
                        )
                for j in T.unroll(3):
                    partial[j, local_v, part, w] = ff[j]
                    partial[12 + j, local_v, part, w] = cf[j]
                    for k in T.unroll(3):
                        partial[3 + j * 3 + k, local_v, part, w] = hh[j, k]
                        partial[15 + j * 3 + k, local_v, part, w] = ch[j, k]
            T.sync_threads()
            finish_local(
                worlds,
                subgroup,
                Jobs,
                color,
                bx,
                AllI,
                AllF,
                AllQ,
                AllD,
                ni,
                nf,
                n,
                layout,
                ContactH,
                partial,
                PlaneState,
                PlaneActive,
                PlaneDepth,
                PlaneTable,
                planes,
            )

    return main


@jit
def make_generic_local(
    n,
    worlds,
    ni,
    nf,
    cap,
    layout,
    geo_counts,
    mat_counts,
    element_counts,
    geometry_scales,
    material_scales,
    id_dtype,
    sentinel,
    colors,
    blocks,
    steps,
    planes,
):

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        AllD: T.Tensor((worlds, 3 * n), "float32"),
        Q16: T.Tensor((n, worlds, 4), "float16"),
        ContactData: T.Tensor((worlds, 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        ContactH: T.Tensor((1, n, 6, worlds), "float32"),
        ContactPrevious: T.Tensor((1, 4 * cap, 2, worlds), "float32"),
        Geo0: T.Tensor((max(1, geo_counts[0]), worlds, 4), "float16"),
        Mat0: T.Tensor((max(1, mat_counts[0]), worlds, 4), "float16"),
        Mat0Tail: T.Tensor((max(1, mat_counts[0]), worlds, 2), "float16"),
        Geo0Tail: T.Tensor((max(1, geo_counts[0]), worlds), "float16"),
        Geo1: T.Tensor((max(1, geo_counts[1]), worlds, 2), "float16"),
        Mat1: T.Tensor((max(1, mat_counts[1]), worlds, 2), "float16"),
        Mat1Tail: T.Tensor((max(1, mat_counts[1]), worlds, 1), "uint16"),
        Geo2: T.Tensor((max(1, geo_counts[2]), worlds, 8), "float16"),
        Mat2: T.Tensor((max(1, mat_counts[2]), worlds, 4), "float16"),
        Mat2Tail: T.Tensor((max(1, mat_counts[2]), worlds, 2), "float16"),
        Geo2Tail: T.Tensor((max(1, geo_counts[2]), worlds), "float16"),
        Prior0: T.Tensor((max(1, element_counts[0]), worlds, 4), "float16"),
        Prior1: T.Tensor((max(1, element_counts[1]), worlds, 2), "float16"),
        Prior2: T.Tensor((max(1, element_counts[2]), worlds, 4), "float16"),
        Prior2Tail: T.Tensor((max(1, element_counts[2]), worlds, 2), "float16"),
        Jobs: T.Tensor((colors, blocks, 16), "int32"),
        Generic: T.Tensor((colors, blocks, steps, 16, 9), id_dtype),
        color: T.int32,
        PlaneState: T.Tensor((max(1, planes), n, 4, worlds), "float32"),
        PlaneActive: T.Tensor((max(1, planes), n, worlds), "int32"),
        PlaneDepth: T.Tensor((max(1, planes), n, worlds), "float32"),
        PlaneTable: T.Tensor((worlds, max(1, planes), 22), "float32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
    ):
        with T.Kernel(2 * blocks, threads=128) as physical_bx:
            compact_local_residency()
            bx = physical_bx // 2
            subgroup = physical_bx % 2
            partial = T.alloc_shared((24, 8, 2, worlds), "float32")
            center = T.alloc_shared((8, worlds, 4), "float16")
            for local_v, w in T.Parallel(8, worlds):
                vv = local_v + subgroup * 8
                vertex = Jobs[color, bx, vv]
                if vertex >= 0:
                    for j in T.vectorized(4):
                        center[local_v, w, j] = Q16[vertex, w, j]
            T.sync_threads()
            for local_v, part, w in T.Parallel(8, 2, worlds):
                vv = local_v + subgroup * 8
                vertex = Jobs[color, bx, vv]
                I = T.make_tensor(
                    AllI.access_ptr("rw", offset=w * ni), (ni,), "int32", strides=(1,)
                )
                F = T.make_tensor(
                    AllF.access_ptr("rw", offset=w * nf), (nf,), "float32", strides=(1,)
                )
                Q = T.make_tensor(
                    AllQ.access_ptr("rw", offset=w * (3 * n)),
                    (n, 3),
                    "float32",
                    strides=(3, 1),
                )
                ff = T.alloc_local((3,), "float32")
                hh = T.alloc_local((3, 3), "float32")
                x = T.alloc_local((4, 3), "float32")
                corners = T.alloc_local((4, 1), "int32")
                gtmp = T.alloc_local((1, 8), "float16")
                gttmp = T.alloc_local((1,), "float16")
                mtmp = T.alloc_local((1, 4), "float16")
                mttmp = T.alloc_local((1, 2), "float16")
                qcenter = T.alloc_local((4,), "float16")
                cf = T.alloc_local((3,), "float32")
                ch = T.alloc_local((3, 3), "float32")
                for j in T.unroll(3):
                    ff[j] = 0.0
                    cf[j] = 0.0
                    for k in T.unroll(3):
                        hh[j, k] = 0.0
                        ch[j, k] = 0.0
                if vertex >= 0:
                    if (
                        AllI[w, layout[Field.particle_flags] + vertex] & 1 != 0
                        and AllF[w, layout[Field.particle_mass] + vertex] != 0
                    ):
                        for j in T.unroll(3):
                            ff[j] = 0.0
                            for k in T.unroll(3):
                                hh[j, k] = 0.0
                        for vc in T.vectorized(4):
                            qcenter[vc] = center[local_v, w, vc]
                        for batch in T.serial((steps + 1) // 2):
                            step = batch * 2 + part
                            if step < steps:
                                if Generic[color, bx, step, vv, 0] != sentinel:
                                    kind = T.int32(Generic[color, bx, step, vv, 0])
                                    e = T.int32(Generic[color, bx, step, vv, 1])
                                    order = T.int32(Generic[color, bx, step, vv, 2])
                                    g = T.int32(Generic[color, bx, step, vv, 3])
                                    m = T.int32(Generic[color, bx, step, vv, 4])
                                    if kind == 0:
                                        load_generic_corners(
                                            3,
                                            Generic,
                                            Q16,
                                            qcenter,
                                            color,
                                            bx,
                                            step,
                                            vv,
                                            w,
                                            order,
                                            corners,
                                            x,
                                        )
                                        for vc in T.vectorized(4):
                                            gtmp[0, vc] = Geo0[g, w, vc]
                                        for vc in T.vectorized(4):
                                            mtmp[0, vc] = Mat0[m, w, vc]
                                        for vc in T.vectorized(2):
                                            mttmp[0, vc] = Mat0Tail[m, w, vc]
                                        gttmp[0] = Geo0Tail[g, w]
                                        assemble_record(
                                            kind,
                                            e,
                                            order,
                                            I,
                                            F,
                                            Q,
                                            ff,
                                            hh,
                                            layout,
                                            x,
                                            corners,
                                            0,
                                            0,
                                            w,
                                            gtmp,
                                            gttmp,
                                            mtmp,
                                            mttmp,
                                            Prior0,
                                            Prior1,
                                            Prior2,
                                            Prior2Tail,
                                            geometry_scales,
                                            material_scales,
                                        )
                                    elif kind == 1:
                                        load_generic_corners(
                                            4,
                                            Generic,
                                            Q16,
                                            qcenter,
                                            color,
                                            bx,
                                            step,
                                            vv,
                                            w,
                                            order,
                                            corners,
                                            x,
                                        )
                                        for vc in T.vectorized(2):
                                            gtmp[0, vc] = Geo1[g, w, vc]
                                        for vc in T.vectorized(2):
                                            mtmp[0, vc] = Mat1[m, w, vc]
                                        mttmp[0, 0] = T.reinterpret(
                                            Mat1Tail[m, w, 0], "float16"
                                        )
                                        assemble_record(
                                            kind,
                                            e,
                                            order,
                                            I,
                                            F,
                                            Q,
                                            ff,
                                            hh,
                                            layout,
                                            x,
                                            corners,
                                            0,
                                            0,
                                            w,
                                            gtmp,
                                            gttmp,
                                            mtmp,
                                            mttmp,
                                            Prior0,
                                            Prior1,
                                            Prior2,
                                            Prior2Tail,
                                            geometry_scales,
                                            material_scales,
                                        )
                                    elif kind == 2:
                                        load_generic_corners(
                                            4,
                                            Generic,
                                            Q16,
                                            qcenter,
                                            color,
                                            bx,
                                            step,
                                            vv,
                                            w,
                                            order,
                                            corners,
                                            x,
                                        )
                                        for vc in T.vectorized(8):
                                            gtmp[0, vc] = Geo2[g, w, vc]
                                        for vc in T.vectorized(4):
                                            mtmp[0, vc] = Mat2[m, w, vc]
                                        for vc in T.vectorized(2):
                                            mttmp[0, vc] = Mat2Tail[m, w, vc]
                                        gttmp[0] = Geo2Tail[g, w]
                                        assemble_record(
                                            kind,
                                            e,
                                            order,
                                            I,
                                            F,
                                            Q,
                                            ff,
                                            hh,
                                            layout,
                                            x,
                                            corners,
                                            0,
                                            0,
                                            w,
                                            gtmp,
                                            gttmp,
                                            mtmp,
                                            mttmp,
                                            Prior0,
                                            Prior1,
                                            Prior2,
                                            Prior2Tail,
                                            geometry_scales,
                                            material_scales,
                                        )
                        assemble_contacts(
                            I,
                            F,
                            layout,
                            vertex,
                            part,
                            w,
                            ContactData,
                            ContactResponse,
                            ContactPrevious,
                            cf,
                            ch,
                            SlotWeights,
                        )
                for j in T.unroll(3):
                    partial[j, local_v, part, w] = ff[j]
                    partial[12 + j, local_v, part, w] = cf[j]
                    for k in T.unroll(3):
                        partial[3 + j * 3 + k, local_v, part, w] = hh[j, k]
                        partial[15 + j * 3 + k, local_v, part, w] = ch[j, k]
            T.sync_threads()
            finish_local(
                worlds,
                subgroup,
                Jobs,
                color,
                bx,
                AllI,
                AllF,
                AllQ,
                AllD,
                ni,
                nf,
                n,
                layout,
                ContactH,
                partial,
                PlaneState,
                PlaneActive,
                PlaneDepth,
                PlaneTable,
                planes,
            )

    return main
