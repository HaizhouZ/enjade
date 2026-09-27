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
from .tile_types import (
    LocalSystem,
    ElementState,
    GenericAccess,
    ElasticMaterial,
    BendingMaterial,
    MaterialTables,
    MaterialHistory,
    WorldState,
    LocalContacts,
    LocalBatch,
    PlaneContacts,
)


@T.macro
def load_generic_corners(source, element, kind):
    qtmp = T.alloc_local((4,), "float16")
    for h in T.unroll(3 if kind == 0 else 4):
        element.vertices[h, 0] = T.int32(
            source.records[
                source.color, source.block, source.step, source.vertex_lane, 5 + h
            ]
        )
        if element.corner == h:
            for k in T.unroll(3):
                element.positions[h, k] = T.float32(source.center[k])
        else:
            for j in T.vectorized(4):
                qtmp[j] = source.positions[element.vertices[h, 0], source.world, j]
            for k in T.unroll(3):
                element.positions[h, k] = T.float32(qtmp[k])


@T.macro
def finish_local(batch, planes, ContactH, partial, Jobs, color, bx, subgroup):
    AllI, AllF = batch.integers, batch.scalars
    AllQ, AllD, layout = batch.positions, batch.displacement, batch.layout
    worlds, nf, n = AllF.shape[0], AllF.shape[1], AllQ.shape[1] // 3
    for local_v, w in T.Parallel(8, worlds):
        vv = local_v + subgroup * 8
        vertex = Jobs[color, bx, vv]
        if vertex >= 0:
            if (
                AllI[w, layout[Field.particle_flags] + vertex] & 1 != 0
                and AllF[w, layout[Field.particle_mass] + vertex] != 0
            ):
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
                plane_force(vertex, w, planes, F, Q, layout, LocalSystem(cf, ch))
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
def assemble_contacts(state, contacts, system, vertex, part, w):
    I, layout = state.integers, state.layout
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
            slot_contact(entry // 4, entry % 4, p, w, contacts, system)


def table_component(table, row, world, component):
    return (
        table[row, world, component] if len(table.shape) == 3 else table[0, component]
    )


def table_tail(table, row, world):
    return table[row, world] if len(table.shape) == 2 else table[0]


def constant_at(values, index):
    """Index a compile-time tuple; unrolled component loops fold this selection."""
    value = values[-1]
    for component in range(len(values) - 2, -1, -1):
        value = T.if_then_else(index == component, values[component], value)
    return value


@T.macro
def assemble_record(kind, element, state, system, tables, history, g, mat, w):
    """Decode one compact record, then assemble its named material law."""
    e = element.index
    dt = state.scalars[state.layout[Field.dt]]
    coefficients = T.alloc_local((5,), "float32")
    rest = T.alloc_local((9,), "float32")
    metric = T.alloc_local((6,), "float32")
    prior4 = T.alloc_local((4,), "float16")
    prior2 = T.alloc_local((2,), "float16")
    # Each branch is a material law, not a separate copy of the worker loop.
    if kind == 0:
        decode_elastic_coefficients(tables, 0, mat, w, coefficients)
        membrane_flags = T.int32(
            T.reinterpret(table_component(tables.coefficient_tail, mat, w, 1), "uint16")
        )
        for j in T.unroll(4):
            rest[j] = (
                T.float32(table_component(tables.geometry, g, w, j))
                * tables.geometry_scales[0]
            )
        area = (
            T.float32(table_tail(tables.geometry_tail, g, w))
            * tables.geometry_scales[1]
        )
        if membrane_flags & 2 != 0:
            for vc in T.vectorized(4):
                prior4[vc] = history.membrane[e, w, vc]
            for j in T.unroll(3):
                metric[j] = T.float32(prior4[j]) + T.float32(j != 1)
        membrane(
            element,
            ElasticMaterial(coefficients, rest, metric, area, membrane_flags),
            dt,
            system,
        )
    elif kind == 1:
        for j in T.unroll(2):
            coefficients[j] = T.float32(
                table_component(tables.coefficients, mat, w, j)
            ) * constant_at(tables.material_scales[1], j)
            rest[j] = T.float32(
                table_component(tables.geometry, g, w, j)
            ) * constant_at(tables.geometry_scales[2:4], j)
        bending_flags = T.int32(
            T.reinterpret(table_component(tables.coefficient_tail, mat, w, 0), "uint16")
        )
        metric[0] = 0.0
        metric[1] = 0.0
        if bending_flags & 2 != 0:
            for vc in T.vectorized(2):
                prior2[vc] = history.bending[e, w, vc]
            metric[0] = T.float32(prior2[0]) + rest[1]
            metric[1] = T.float32(T.reinterpret(prior2[1], "uint16"))
        bending(
            element,
            BendingMaterial(
                coefficients[0],
                coefficients[1],
                rest[0],
                rest[1],
                metric[0],
                metric[1],
                bending_flags,
            ),
            dt,
            system,
        )
    elif kind == 2:
        decode_elastic_coefficients(tables, 2, mat, w, coefficients)
        tet_flags = T.int32(
            T.reinterpret(table_component(tables.coefficient_tail, mat, w, 1), "uint16")
        )
        for j in T.unroll(8):
            rest[j] = (
                T.float32(table_component(tables.geometry, g, w, j))
                * tables.geometry_scales[4]
            )
        rest[8] = (
            T.float32(table_tail(tables.geometry_tail, g, w))
            * tables.geometry_scales[4]
        )
        volume = state.scalars[state.layout[Field.prior_tet_state] + e * 19]
        if tet_flags & 2 != 0:
            for vc in T.vectorized(4):
                prior4[vc] = history.tet[e, w, vc]
            for vc in T.vectorized(2):
                prior2[vc] = history.tet_tail[e, w, vc]
            for j in T.unroll(4):
                metric[j] = T.float32(prior4[j]) + T.float32(j == 0 or j == 3)
            for j in T.unroll(2):
                metric[4 + j] = T.float32(prior2[j]) + T.float32(j == 1)
        tet(
            element,
            ElasticMaterial(coefficients, rest, metric, volume, tet_flags),
            dt,
            system,
        )


@T.macro
def decode_elastic_coefficients(tables, kind, row, world, out):
    for j in T.unroll(4):
        out[j] = T.float32(
            table_component(tables.coefficients, row, world, j)
        ) * constant_at(tables.material_scales[kind], j)
    out[4] = (
        1.0
        + T.float32(table_component(tables.coefficient_tail, row, world, 0))
        * tables.material_scales[kind][4]
    )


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
        batch_state = LocalBatch(AllI, AllF, AllQ, AllD, layout)
        plane_contacts = PlaneContacts(
            PlaneState, PlaneActive, PlaneDepth, PlaneTable, planes
        )
        history = MaterialHistory(Prior0, Prior1, Prior2, Prior2Tail)
        contacts = LocalContacts(
            ContactData, ContactResponse, ContactPrevious, SlotWeights
        )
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
            tables = MaterialTables(cg, cgt, cm, cmt, geometry_scales, material_scales)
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
                state = WorldState(I, F, Q, layout)
                material_system = LocalSystem(ff, hh)
                contact_system = LocalSystem(cf, ch)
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
                                    ElementState(e, order, x, corners),
                                    state,
                                    material_system,
                                    tables,
                                    history,
                                    g,
                                    mat,
                                    w,
                                )
                        assemble_contacts(
                            state, contacts, contact_system, vertex, part, w
                        )
                for j in T.unroll(3):
                    partial[j, local_v, part, w] = ff[j]
                    partial[12 + j, local_v, part, w] = cf[j]
                    for k in T.unroll(3):
                        partial[3 + j * 3 + k, local_v, part, w] = hh[j, k]
                        partial[15 + j * 3 + k, local_v, part, w] = ch[j, k]
            T.sync_threads()
            finish_local(
                batch_state,
                plane_contacts,
                ContactH,
                partial,
                Jobs,
                color,
                bx,
                subgroup,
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
        batch_state = LocalBatch(AllI, AllF, AllQ, AllD, layout)
        plane_contacts = PlaneContacts(
            PlaneState, PlaneActive, PlaneDepth, PlaneTable, planes
        )
        history = MaterialHistory(Prior0, Prior1, Prior2, Prior2Tail)
        contacts = LocalContacts(
            ContactData, ContactResponse, ContactPrevious, SlotWeights
        )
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
                tables = MaterialTables(
                    gtmp, gttmp, mtmp, mttmp, geometry_scales, material_scales
                )
                qcenter = T.alloc_local((4,), "float16")
                cf = T.alloc_local((3,), "float32")
                ch = T.alloc_local((3, 3), "float32")
                state = WorldState(I, F, Q, layout)
                material_system = LocalSystem(ff, hh)
                contact_system = LocalSystem(cf, ch)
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
                                    element = ElementState(e, order, x, corners)
                                    access = GenericAccess(
                                        Generic, Q16, qcenter, color, bx, step, vv, w
                                    )
                                    # Keep each kind's loads and arithmetic in one branch.
                                    if kind == 0:
                                        load_generic_corners(access, element, 0)
                                        for vc in T.vectorized(4):
                                            gtmp[0, vc] = Geo0[g, w, vc]
                                        for vc in T.vectorized(4):
                                            mtmp[0, vc] = Mat0[m, w, vc]
                                        for vc in T.vectorized(2):
                                            mttmp[0, vc] = Mat0Tail[m, w, vc]
                                        gttmp[0] = Geo0Tail[g, w]
                                        assemble_record(
                                            0,
                                            element,
                                            state,
                                            material_system,
                                            tables,
                                            history,
                                            0,
                                            0,
                                            w,
                                        )
                                    elif kind == 1:
                                        load_generic_corners(access, element, 1)
                                        for vc in T.vectorized(2):
                                            gtmp[0, vc] = Geo1[g, w, vc]
                                        for vc in T.vectorized(2):
                                            mtmp[0, vc] = Mat1[m, w, vc]
                                        mttmp[0, 0] = T.reinterpret(
                                            Mat1Tail[m, w, 0], "float16"
                                        )
                                        assemble_record(
                                            1,
                                            element,
                                            state,
                                            material_system,
                                            tables,
                                            history,
                                            0,
                                            0,
                                            w,
                                        )
                                    elif kind == 2:
                                        load_generic_corners(access, element, 2)
                                        for vc in T.vectorized(8):
                                            gtmp[0, vc] = Geo2[g, w, vc]
                                        for vc in T.vectorized(4):
                                            mtmp[0, vc] = Mat2[m, w, vc]
                                        for vc in T.vectorized(2):
                                            mttmp[0, vc] = Mat2Tail[m, w, vc]
                                        gttmp[0] = Geo2Tail[g, w]
                                        assemble_record(
                                            2,
                                            element,
                                            state,
                                            material_system,
                                            tables,
                                            history,
                                            0,
                                            0,
                                            w,
                                        )
                        assemble_contacts(
                            state, contacts, contact_system, vertex, part, w
                        )
                for j in T.unroll(3):
                    partial[j, local_v, part, w] = ff[j]
                    partial[12 + j, local_v, part, w] = cf[j]
                    for k in T.unroll(3):
                        partial[3 + j * 3 + k, local_v, part, w] = hh[j, k]
                        partial[15 + j * 3 + k, local_v, part, w] = ch[j, k]
            T.sync_threads()
            finish_local(
                batch_state,
                plane_contacts,
                ContactH,
                partial,
                Jobs,
                color,
                bx,
                subgroup,
            )

    return main
