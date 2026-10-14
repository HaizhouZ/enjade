# ruff: noqa: E741
"""Direct parameterized TileLang baseline material and two-worker local kernels."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.device import world_view
from vertex_lab.common.fields import Field
from vertex_lab.common.math import membrane, bending, tet, determinant
from vertex_lab.common.math import sym_index
from vertex_lab.contact.contact_slots import slot_contact
from vertex_lab.assembly.plane_store import plane_force
from vertex_lab.aot.backend import compact_local_residency
from vertex_lab.common.types import (
    MaterialAssembly,
    LocalSystem,
    ElementState,
    GenericAccess,
    ElasticMaterial,
    BendingMaterial,
    MaterialTables,
    MaterialCatalog,
    MaterialHistory,
    WorldState,
    LocalContacts,
    LocalBatch,
    PlaneContacts,
)


@T.macro
def load_generic_corners(
    source, element, kind, patch=False, patch_ids=None, positions=True
):
    qtmp = T.alloc_local((4,), "float32")
    for h in T.unroll(3 if kind == 0 else 4):
        element.vertices[h, 0] = T.int32(
            source.records[
                source.color, source.block, source.step, source.vertex_lane, 5 + h
            ]
        )
        if not positions:
            pass
        elif patch_ids is not None:
            if element.corner == h:
                for k in T.unroll(3):
                    element.positions[h, k] = source.center[k]
            else:
                for j in T.vectorized(4):
                    qtmp[j] = source.positions[
                        patch_ids[element.vertices[h, 0]], source.world, j
                    ]
                for k in T.unroll(3):
                    element.positions[h, k] = qtmp[k]
        elif patch:
            for k in T.unroll(3):
                element.positions[h, k] = source.positions[
                    element.vertices[h, 0], source.world, k
                ]
        elif element.corner == h:
            for k in T.unroll(3):
                element.positions[h, k] = T.float32(source.center[k])
        else:
            for j in T.vectorized(4):
                qtmp[j] = source.positions[element.vertices[h, 0], source.world, j]
            for k in T.unroll(3):
                element.positions[h, k] = T.float32(qtmp[k])


@T.macro
def finish_local(batch, planes, ContactH, partial, Jobs, color, bx, subgroup):
    AllI, AllF = (batch.integers, batch.scalars)
    AllQ, AllD, layout = (batch.positions, batch.displacement, batch.layout)
    worlds, nf, n = (partial.shape[3], AllF.shape[1], AllQ.shape[1] // 3)
    centers = partial.shape[1]
    worker_parts = 1
    vals = T.alloc_fragment((centers, worker_parts, worlds), "float32")
    for local_v, worker_part, local_w in T.Parallel(centers, worker_parts, worlds):
        w = local_w
        vals[local_v, worker_part, local_w] = 0
        vv = local_v + subgroup * centers
        vertex = T.if_then_else(w < AllI.shape[0], Jobs[color, bx, vv], -1)
        if (
            vertex >= 0
            and worker_part == 0
            and (T.get_thread_binding() < centers * worker_parts * worlds)
        ):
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
                        ch[j, k] = 0.0
                for part in T.unroll(2):
                    for j in T.unroll(3):
                        ff[j] += partial[j, local_v, part, local_w]
                        cf[j] += partial[12 + j, local_v, part, local_w]
                        for k in T.unroll(3):
                            hh[j, k] += partial[3 + j * 3 + k, local_v, part, local_w]
                            if k >= j:
                                ch[j, k] += partial[
                                    15 + sym_index(j, k, 3), local_v, part, local_w
                                ]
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
def assemble_contacts(state, contacts, system, vertex, part, w, parts=2):
    I, layout = (state.integers, state.layout)
    for batch_contact in T.serial(
        T.ceildiv(
            I[layout[Field.contact_offsets] + vertex + 1]
            - I[layout[Field.contact_offsets] + vertex],
            parts,
        )
    ):
        p = I[layout[Field.contact_offsets] + vertex] + batch_contact * parts + part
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


def coefficient_scale(values, kind, index):
    return (
        constant_at(values[kind], index)
        if isinstance(values, tuple)
        else values[kind, index]
    )


def geometry_scale(values, index, offset=0):
    return (
        constant_at(values[offset:], index)
        if isinstance(values, tuple)
        else values[offset + index]
    )


@T.macro
def assemble_record(
    kind, element, state, system, tables, history, g, mat, w, timestep=None
):
    """Decode one compact record, then assemble its named material law."""
    e = element.index
    dt = state.scalars[state.layout[Field.dt]] if timestep is None else timestep
    coefficients = T.alloc_local((5,), "float32")
    rest = T.alloc_local((9,), "float32")
    metric = T.alloc_local((6,), "float32")
    prior4 = T.alloc_local((4,), "float32")
    prior2 = T.alloc_local((2,), "float32")
    if kind == 0:
        decode_elastic_coefficients(tables, 0, mat, w, coefficients)
        membrane_flags = T.int32(
            T.reinterpret(table_component(tables.coefficient_tail, mat, w, 1), "uint32")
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
        material = ElasticMaterial(coefficients, rest, metric, area, membrane_flags)
        membrane(element, material, dt, system)
    elif kind == 1:
        for j in T.unroll(2):
            coefficients[j] = T.float32(
                table_component(tables.coefficients, mat, w, j)
            ) * coefficient_scale(tables.material_scales, 1, j)
            rest[j] = T.float32(
                table_component(tables.geometry, g, w, j)
            ) * geometry_scale(tables.geometry_scales, j, 2)
        bending_flags = T.int32(
            T.reinterpret(table_component(tables.coefficient_tail, mat, w, 0), "uint32")
        )
        metric[0] = 0.0
        metric[1] = 0.0
        if bending_flags & 2 != 0:
            for vc in T.vectorized(2):
                prior2[vc] = history.bending[e, w, vc]
            metric[0] = T.float32(prior2[0]) + rest[1]
            metric[1] = T.float32(T.reinterpret(prior2[1], "uint32"))
        material = BendingMaterial(
            coefficients[0],
            coefficients[1],
            rest[0],
            rest[1],
            metric[0],
            metric[1],
            bending_flags,
        )
        bending(
            element,
            material,
            dt,
            system,
            state.scalars[state.layout[Field.length_scale]],
        )
    elif kind == 2:
        decode_elastic_coefficients(tables, 2, mat, w, coefficients)
        tet_flags = T.int32(
            T.reinterpret(table_component(tables.coefficient_tail, mat, w, 1), "uint32")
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
        material = ElasticMaterial(coefficients, rest, metric, volume, tet_flags)
        tet(element, material, dt, system)


@T.macro
def decode_elastic_coefficients(tables, kind, row, world, out):
    for j in T.unroll(4):
        out[j] = T.float32(
            table_component(tables.coefficients, row, world, j)
        ) * coefficient_scale(tables.material_scales, kind, j)
    out[4] = 1.0 + T.float32(
        table_component(tables.coefficient_tail, row, world, 0)
    ) * coefficient_scale(tables.material_scales, kind, 4)


@T.macro
def consume_kind(kind, element, access, assembly, g, m, w, patch_capacity):
    tables, catalog = (assembly.tables, assembly.catalog)
    gtmp, gttmp = (tables.geometry, tables.geometry_tail)
    mtmp, mttmp = (tables.coefficients, tables.coefficient_tail)
    load_generic_corners(access, element, kind, patch_capacity != 0, None, True)
    for vc in T.vectorized((4, 2, 8)[kind]):
        gtmp[0, vc] = catalog.geometry[kind][g, w, vc]
    for vc in T.vectorized(2 if kind == 1 else 4):
        mtmp[0, vc] = catalog.coefficients[kind][m, w, vc]
    if kind == 1:
        mttmp[0, 0] = T.reinterpret(catalog.coefficient_tail[1][m, w, 0], "float32")
    else:
        for vc in T.vectorized(2):
            mttmp[0, vc] = catalog.coefficient_tail[kind][m, w, vc]
        gttmp[0] = catalog.geometry_tail[kind][g, w]
    assemble_record(
        kind,
        element,
        assembly.state,
        assembly.system,
        tables,
        assembly.history,
        0,
        0,
        w,
    )


@T.macro
def consume_record(
    kind, element, access, assembly, g, m, w, material_kinds, patch_capacity=0
):
    if material_kinds & 1 != 0 and (material_kinds == 1 or kind == 0):
        consume_kind(0, element, access, assembly, g, m, w, patch_capacity)
    elif material_kinds & 2 != 0 and (material_kinds == 2 or kind == 1):
        consume_kind(1, element, access, assembly, g, m, w, patch_capacity)
    elif material_kinds & 4 != 0 and (material_kinds == 4 or kind == 2):
        consume_kind(2, element, access, assembly, g, m, w, patch_capacity)


@variants(
    ("uint16", 3, 8, 2, False, 1),
    ("uint16", 0, 8, 2, False, 1),
    ("uint16", 3, 8, 2, False, 8),
    ("uint16", 4, 8, 2, False, 1),
    ("uint16", 7, 8, 2, False, 1),
    ("uint16", 1, 8, 2, False, 1),
    policy="compact_jit",
)
def generic_local_program(
    id_dtype,
    material_kinds,
    centers=8,
    material_parts=2,
    patch=False,
    world_tile=1,
):
    batch_worlds = T.dynamic("batch_worlds")
    if world_tile not in (1, 8):
        raise ValueError("Supported material world tiles are 1 and 8")
    worlds = world_tile
    n, ni, nf, cap, colors, blocks, steps, plane_storage = (
        T.dynamic(s)
        for s in (
            "n",
            "ni",
            "nf",
            "cap",
            "colors",
            "blocks",
            "steps",
            "plane_storage",
        )
    )
    geo_counts = tuple((T.dynamic(f"ng{k}") for k in range(3)))
    mat_counts = tuple((T.dynamic(f"nm{k}") for k in range(3)))
    element_counts = tuple((T.dynamic(f"ne{k}") for k in range(3)))
    patch_capacity = T.dynamic("patch_capacity") if patch else 1
    sentinel = 65535 if id_dtype == "uint16" else 4294967295
    threads = 128

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((batch_worlds, ni), "int32"),
        ArgAllF: T.Tensor((batch_worlds, nf), "float32"),
        ArgAllQ: T.Tensor((batch_worlds, 3 * n), "float32"),
        ArgAllD: T.Tensor((batch_worlds, 3 * n), "float32"),
        ArgQ32: T.Tensor((n, batch_worlds, 4), "float32"),
        ArgContactData: T.Tensor(
            (batch_worlds, T.dynamic("contact_fields"), cap), "float32"
        ),
        ArgContactResponse: T.Tensor((batch_worlds, 5, cap), "float32"),
        ArgContactH: T.Tensor((1, n, 6, batch_worlds), "float32"),
        ArgContactPrevious: T.Tensor((1, 4 * cap, 2, batch_worlds), "float32"),
        ArgGeo0: T.Tensor((geo_counts[0], batch_worlds, 4), "float32"),
        ArgMat0: T.Tensor((mat_counts[0], batch_worlds, 4), "float32"),
        ArgMat0Tail: T.Tensor((mat_counts[0], batch_worlds, 2), "float32"),
        ArgGeo0Tail: T.Tensor((geo_counts[0], batch_worlds), "float32"),
        ArgGeo1: T.Tensor((geo_counts[1], batch_worlds, 2), "float32"),
        ArgMat1: T.Tensor((mat_counts[1], batch_worlds, 2), "float32"),
        ArgMat1Tail: T.Tensor((mat_counts[1], batch_worlds, 1), "uint32"),
        ArgGeo2: T.Tensor((geo_counts[2], batch_worlds, 8), "float32"),
        ArgMat2: T.Tensor((mat_counts[2], batch_worlds, 4), "float32"),
        ArgMat2Tail: T.Tensor((mat_counts[2], batch_worlds, 2), "float32"),
        ArgGeo2Tail: T.Tensor((geo_counts[2], batch_worlds), "float32"),
        ArgPrior0: T.Tensor((element_counts[0], batch_worlds, 4), "float32"),
        ArgPrior1: T.Tensor((element_counts[1], batch_worlds, 2), "float32"),
        ArgPrior2: T.Tensor((element_counts[2], batch_worlds, 4), "float32"),
        ArgPrior2Tail: T.Tensor((element_counts[2], batch_worlds, 2), "float32"),
        Jobs: T.Tensor((colors, blocks, 16), "int32"),
        Generic: T.Tensor((colors, blocks, steps, 16, 9), id_dtype),
        BlockSteps: T.Tensor((colors, blocks, 2), "int32"),
        PatchVertices: T.Tensor(
            (
                colors if patch else 1,
                blocks if patch else 1,
                2 if patch else 1,
                patch_capacity,
            ),
            "int32",
        ),
        PatchCounts: T.Tensor(
            (colors if patch else 1, blocks if patch else 1, 2 if patch else 1), "int32"
        ),
        color: T.int32,
        active_blocks: T.int32,
        ArgPlaneState: T.Tensor(
            (plane_storage, n, T.dynamic("plane_fields"), batch_worlds), "float32"
        ),
        ArgPlaneActive: T.Tensor((plane_storage, n, batch_worlds), "int32"),
        ArgPlaneDepth: T.Tensor((plane_storage, n, batch_worlds), "float32"),
        ArgPlaneTable: T.Tensor((batch_worlds, plane_storage, 22), "float32"),
        ArgSlotWeights: T.Tensor((batch_worlds, 4, cap), "float32"),
        GeometryScale: T.Tensor((5,), "float32"),
        MaterialScale: T.Tensor((3, 6), "float32"),
        plane_count: T.int32,
    ):
        with T.Kernel(
            T.max(1, 16 // centers * active_blocks),
            T.ceildiv(batch_worlds, worlds),
            threads=threads,
        ) as (physical_bx, world_block):
            world = world_block * worlds
            AllI = world_view(ArgAllI, 0, world, worlds)
            AllF = world_view(ArgAllF, 0, world, worlds)
            AllQ = world_view(ArgAllQ, 0, world, worlds)
            AllD = world_view(ArgAllD, 0, world, worlds)
            Q32 = world_view(ArgQ32, 1, world, worlds)
            ContactData = world_view(ArgContactData, 0, world, worlds)
            ContactResponse = world_view(ArgContactResponse, 0, world, worlds)
            ContactH = world_view(ArgContactH, 3, world, worlds)
            ContactPrevious = world_view(ArgContactPrevious, 3, world, worlds)
            Geo0 = world_view(ArgGeo0, 1, world, worlds)
            Mat0 = world_view(ArgMat0, 1, world, worlds)
            Mat0Tail = world_view(ArgMat0Tail, 1, world, worlds)
            Geo0Tail = world_view(ArgGeo0Tail, 1, world, worlds)
            Geo1 = world_view(ArgGeo1, 1, world, worlds)
            Mat1 = world_view(ArgMat1, 1, world, worlds)
            Mat1Tail = world_view(ArgMat1Tail, 1, world, worlds)
            Geo2 = world_view(ArgGeo2, 1, world, worlds)
            Mat2 = world_view(ArgMat2, 1, world, worlds)
            Mat2Tail = world_view(ArgMat2Tail, 1, world, worlds)
            Geo2Tail = world_view(ArgGeo2Tail, 1, world, worlds)
            Prior0 = world_view(ArgPrior0, 1, world, worlds)
            Prior1 = world_view(ArgPrior1, 1, world, worlds)
            Prior2 = world_view(ArgPrior2, 1, world, worlds)
            Prior2Tail = world_view(ArgPrior2Tail, 1, world, worlds)
            PlaneState = world_view(ArgPlaneState, 3, world, worlds)
            PlaneActive = world_view(ArgPlaneActive, 2, world, worlds)
            PlaneDepth = world_view(ArgPlaneDepth, 2, world, worlds)
            PlaneTable = world_view(ArgPlaneTable, 0, world, worlds)
            SlotWeights = world_view(ArgSlotWeights, 0, world, worlds)
            layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
            batch_state = LocalBatch(AllI, AllF, AllQ, AllD, layout)
            plane_contacts = PlaneContacts(
                PlaneState, PlaneActive, PlaneDepth, PlaneTable, plane_count
            )
            catalog = MaterialCatalog(
                (Geo0, Geo1, Geo2),
                (Geo0Tail, Geo1, Geo2Tail),
                (Mat0, Mat1, Mat2),
                (Mat0Tail, Mat1Tail, Mat2Tail),
            )
            history = MaterialHistory(Prior0, Prior1, Prior2, Prior2Tail)
            contacts = LocalContacts(
                ContactData, ContactResponse, ContactPrevious, SlotWeights
            )
            compact_local_residency()
            bx = physical_bx // (16 // centers)
            subgroup = physical_bx % (16 // centers)
            partial = T.alloc_shared((21, centers, 2, worlds), "float32")
            if worlds == 8 and centers == 8:
                T.annotate_layout(
                    {
                        partial: T.Layout(
                            partial.shape,
                            lambda ch, cv, part, ww: (
                                ch * 128
                                + (
                                    cv // 4 * 8
                                    + part * 4
                                    + T.bitwise_xor(cv % 4, part * 2)
                                )
                                * 8
                                + ww
                            ),
                        )
                    }
                )
            if material_parts > 2:
                material_partial = T.alloc_shared(
                    (21, centers, material_parts, worlds), "float32"
                )
            else:
                material_partial = partial
            center = T.alloc_shared((centers, worlds, 4), "float32")
            patch_q = T.alloc_shared((patch_capacity, worlds, 3), "float32")
            if patch:
                for node, local_w in T.Parallel(patch_capacity, worlds):
                    w = local_w
                    if node < PatchCounts[color, bx, subgroup] and w < AllI.shape[0]:
                        vertex = PatchVertices[color, bx, subgroup, node]
                        for j in T.unroll(3):
                            patch_q[node, local_w, j] = Q32[vertex, w, j]
            if material_kinds != 0 and (not patch):
                for local_v, w in T.Parallel(centers, worlds):
                    vv = local_v + subgroup * centers
                    vertex = T.if_then_else(w < AllI.shape[0], Jobs[color, bx, vv], -1)
                    if vertex >= 0:
                        for j in T.vectorized(4):
                            center[local_v, w, j] = Q32[vertex, w, j]
            T.sync_threads()
            for local_v, worker, local_w in T.Parallel(centers, material_parts, worlds):
                w = local_w
                vv = local_v + subgroup * centers
                vertex = T.if_then_else(w < AllI.shape[0], Jobs[color, bx, vv], -1)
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
                gtmp = T.alloc_local((1, 8), "float32")
                gttmp = T.alloc_local((1,), "float32")
                mtmp = T.alloc_local((1, 4), "float32")
                mttmp = T.alloc_local((1, 2), "float32")
                tables = MaterialTables(
                    gtmp, gttmp, mtmp, mttmp, GeometryScale, MaterialScale
                )
                qcenter = T.alloc_local((4,), "float32")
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
                        if material_kinds != 0 and (not patch):
                            for vc in T.vectorized(4):
                                qcenter[vc] = center[local_v, w, vc]
                        for batch in T.serial(
                            T.ceildiv(
                                BlockSteps[color, bx, subgroup * centers // 8],
                                material_parts,
                            )
                        ):
                            step = batch * material_parts + worker
                            if step < steps:
                                if Generic[color, bx, step, vv, 0] != sentinel:
                                    kind = T.int32(Generic[color, bx, step, vv, 0])
                                    e = T.int32(Generic[color, bx, step, vv, 1])
                                    order = T.int32(Generic[color, bx, step, vv, 2])
                                    g = T.int32(Generic[color, bx, step, vv, 3])
                                    m = T.int32(Generic[color, bx, step, vv, 4])
                                    element = ElementState(e, order, x, corners)
                                    access = GenericAccess(
                                        Generic,
                                        patch_q if patch else Q32,
                                        qcenter,
                                        color,
                                        bx,
                                        step,
                                        vv,
                                        local_w if patch else w,
                                    )
                                    consume_record(
                                        kind,
                                        element,
                                        access,
                                        MaterialAssembly(
                                            state,
                                            material_system,
                                            tables,
                                            catalog,
                                            history,
                                        ),
                                        g,
                                        m,
                                        w,
                                        material_kinds,
                                        patch,
                                    )
                        if material_parts == 2:
                            assemble_contacts(
                                state, contacts, contact_system, vertex, worker, w
                            )
                for j in T.unroll(3):
                    material_partial[j, local_v, worker, local_w] = ff[j]
                    material_partial[12 + j, local_v, worker, local_w] = cf[j]
                    for k in T.unroll(3):
                        material_partial[3 + j * 3 + k, local_v, worker, local_w] = hh[
                            j, k
                        ]
                        if k >= j:
                            material_partial[
                                15 + sym_index(j, k, 3), local_v, worker, local_w
                            ] = ch[j, k]
            T.sync_threads()
            if material_parts > 2:
                for local_v, part, w in T.Parallel(centers, 2, worlds):
                    for channel in T.unroll(21):
                        value = T.alloc_var("float32", init=0)
                        for stripe in T.unroll(material_parts // 2):
                            value += material_partial[
                                channel, local_v, part + 2 * stripe, w
                            ]
                        partial[channel, local_v, part, w] = value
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
