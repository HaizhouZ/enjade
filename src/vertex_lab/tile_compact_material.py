# ruff: noqa: E741
"""Direct parameterized TileLang baseline material and two-worker local kernels."""

import tilelang.language.common as T
from .fields import Field
from .tile_backend import compact_jit
from .tile_math import membrane, bending, tet, determinant
from .tile_local_pcg import (
    elastic_action,
    bending_action,
    contact_action,
    finish_action,
    inverse3,
)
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
def load_generic_corners(source, element, kind, patch=False, patch_ids=None):
    qtmp = T.alloc_local((4,), "float32")
    for h in T.unroll(3 if kind == 0 else 4):
        element.vertices[h, 0] = T.int32(
            source.records[
                source.color, source.block, source.step, source.vertex_lane, 5 + h
            ]
        )
        if patch_ids is not None:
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
def finish_local(
    batch,
    planes,
    ContactH,
    partial,
    Jobs,
    color,
    bx,
    subgroup,
    pcg,
    PcgDisplacement,
    PcgInv,
    PcgResidual,
    PcgDirection,
    PcgProducts,
    PcgDiagnostic,
    product_offset,
    rf=False,
    RFHistory=None,
    RFScalars=None,
):
    AllI, AllF = batch.integers, batch.scalars
    AllQ, AllD, layout = batch.positions, batch.displacement, batch.layout
    worlds, nf, n = partial.shape[3], AllF.shape[1], AllQ.shape[1] // 3
    centers = partial.shape[1]
    vals = T.alloc_fragment((centers, worlds), "float32")
    reduced = T.alloc_fragment((worlds,), "float32")
    for local_v, local_w in T.Parallel(centers, worlds):
        w = local_w
        vals[local_v, local_w] = 0
        vv = local_v + subgroup * centers
        vertex = Jobs[color, bx, vv]
        # Both material workers contribute, but only one owner may accumulate D.
        if vertex >= 0 and T.get_thread_binding() < centers * worlds:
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
                        # Refresh resets this vertex; colors visit it only once.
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
                if pcg == "init":
                    for k in T.unroll(3):
                        PcgDisplacement[vertex, k, w] = 0.0
                if pcg == "init":
                    inv = T.alloc_local((3, 3), "float32")
                    inverse3(hh, inv)
                    for j in T.unroll(3):
                        z = T.alloc_var("float32", init=0)
                        for k in T.unroll(3):
                            if not rf:
                                z += inv[j, k] * ff[k]
                            if k >= j:
                                PcgInv[vertex, sym_index(j, k, 3), w] = inv[j, k]
                        PcgResidual[vertex, j, w] = ff[j]
                        if rf:
                            e = RFHistory[vertex, j, w]
                            PcgDirection[vertex, j, w] = e
                        else:
                            PcgDirection[vertex, j, w] = z
                            vals[local_v, local_w] += ff[j] * z
                    if not (det > 0):
                        T.atomic_add(PcgDiagnostic[w, 0], 1)
                elif T.abs(det) > 1e-08:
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
                    if pcg == "init":
                        PcgDisplacement[vertex, k, w] = 0.0
                    else:
                        AllD[w, 3 * vertex + k] = 0.0
                if pcg == "init":
                    for k in T.unroll(3):
                        PcgResidual[vertex, k, w] = 0
                        PcgDirection[vertex, k, w] = 0
                        if rf:
                            RFHistory[vertex, k, w] = 0
                    for k in T.unroll(6):
                        PcgInv[vertex, k, w] = 0
    if pcg == "init" and not rf:
        T.reduce_sum(vals, reduced, dim=0)
        for w in T.Parallel(worlds):
            PcgProducts[0, product_offset + (16 // centers) * bx + subgroup, w] = (
                reduced[w]
            )


@T.macro
def assemble_contacts(state, contacts, system, vertex, part, w, parts=2):
    I, layout = state.integers, state.layout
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


@T.macro
def assemble_record(
    kind,
    element,
    state,
    system,
    tables,
    history,
    g,
    mat,
    w,
    pcg,
    direction,
    timestep=None,
    length_scale=None,
):
    """Decode one compact record, then assemble its named material law."""
    e = element.index
    dt = state.scalars[state.layout[Field.dt]] if timestep is None else timestep
    coefficients = T.alloc_local((5,), "float32")
    rest = T.alloc_local((9,), "float32")
    metric = T.alloc_local((6,), "float32")
    prior4 = T.alloc_local((4,), "float32")
    prior2 = T.alloc_local((2,), "float32")
    # Each branch is a material law, not a separate copy of the worker loop.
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
        if pcg == "action":
            elastic_action(
                0,
                element,
                material,
                dt,
                direction,
                w,
                system.force,
            )
        else:
            membrane(element, material, dt, system)
    elif kind == 1:
        for j in T.unroll(2):
            coefficients[j] = T.float32(
                table_component(tables.coefficients, mat, w, j)
            ) * constant_at(tables.material_scales[1], j)
            rest[j] = T.float32(
                table_component(tables.geometry, g, w, j)
            ) * constant_at(tables.geometry_scales[2:4], j)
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
        if pcg == "action":
            bending_action(
                element,
                material,
                dt,
                state.scalars[state.layout[Field.length_scale]]
                if length_scale is None
                else length_scale,
                direction,
                w,
                system.force,
            )
        else:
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
        if pcg == "action":
            elastic_action(
                2,
                element,
                material,
                dt,
                direction,
                w,
                system.force,
            )
        else:
            tet(element, material, dt, system)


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


@compact_jit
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
    material_kinds,
    colors,
    blocks,
    steps,
    planes,
    pcg=False,
    products_count=1,
    product_offset=0,
    patch_capacity=0,
    rf=False,
    solver_n=0,
    bodies=0,
    contact_parts=2,
    cached_contacts=False,
    centers=8,
):
    solver_n = solver_n or n
    soft_n = solver_n - 2 * bodies
    prefetch_kind = pcg == "action" and patch_capacity > 0
    cooperative = pcg and contact_parts > 2
    threads = max(32, centers * contact_parts * worlds) if pcg else 128
    warp_merge = (
        pcg == "action"
        and patch_capacity > 0
        and worlds in (2, 4, 8, 16)
        and not cooperative
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        AllD: T.Tensor((worlds, 3 * n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        ContactData: T.Tensor((worlds, 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        ContactH: T.Tensor((1, n, 6, worlds), "float32"),
        ContactPrevious: T.Tensor((1, 4 * cap, 2, worlds), "float32"),
        Geo0: T.Tensor((max(1, geo_counts[0]), worlds, 4), "float32"),
        Mat0: T.Tensor((max(1, mat_counts[0]), worlds, 4), "float32"),
        Mat0Tail: T.Tensor((max(1, mat_counts[0]), worlds, 2), "float32"),
        Geo0Tail: T.Tensor((max(1, geo_counts[0]), worlds), "float32"),
        Geo1: T.Tensor((max(1, geo_counts[1]), worlds, 2), "float32"),
        Mat1: T.Tensor((max(1, mat_counts[1]), worlds, 2), "float32"),
        Mat1Tail: T.Tensor((max(1, mat_counts[1]), worlds, 1), "uint32"),
        Geo2: T.Tensor((max(1, geo_counts[2]), worlds, 8), "float32"),
        Mat2: T.Tensor((max(1, mat_counts[2]), worlds, 4), "float32"),
        Mat2Tail: T.Tensor((max(1, mat_counts[2]), worlds, 2), "float32"),
        Geo2Tail: T.Tensor((max(1, geo_counts[2]), worlds), "float32"),
        Prior0: T.Tensor((max(1, element_counts[0]), worlds, 4), "float32"),
        Prior1: T.Tensor((max(1, element_counts[1]), worlds, 2), "float32"),
        Prior2: T.Tensor((max(1, element_counts[2]), worlds, 4), "float32"),
        Prior2Tail: T.Tensor((max(1, element_counts[2]), worlds, 2), "float32"),
        Jobs: T.Tensor((colors, blocks, 16), "int32"),
        Generic: T.Tensor((colors, blocks, steps, 16, 9), id_dtype),
        BlockSteps: T.Tensor((colors, blocks, 2), "int32"),
        PatchVertices: T.Tensor(
            (
                colors if patch_capacity else 1,
                blocks if patch_capacity else 1,
                2 if patch_capacity else 1,
                max(1, patch_capacity),
            ),
            "int32",
        ),
        PatchCounts: T.Tensor(
            (
                colors if patch_capacity else 1,
                blocks if patch_capacity else 1,
                2 if patch_capacity else 1,
            ),
            "int32",
        ),
        color: T.int32,
        active_blocks: T.int32,
        PlaneState: T.Tensor((max(1, planes), n, 4, worlds), "float32"),
        PlaneActive: T.Tensor((max(1, planes), n, worlds), "int32"),
        PlaneDepth: T.Tensor((max(1, planes), n, worlds), "float32"),
        PlaneTable: T.Tensor((worlds, max(1, planes), 22), "float32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        BodyPose: T.Tensor(
            (worlds if bodies else 1, max(1, bodies), 7 if bodies else 1), "float32"
        ),
        PcgInv: T.Tensor(
            (solver_n if pcg else 1, 6 if pcg else 1, worlds if pcg else 1), "float32"
        ),
        PcgResidual: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, worlds if pcg else 1), "float32"
        ),
        PcgDirection: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, worlds if pcg else 1), "float32"
        ),
        PcgAction: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, worlds if pcg else 1), "float32"
        ),
        PcgDisplacement: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, worlds if pcg else 1), "float32"
        ),
        PcgProducts: T.Tensor((1, products_count, worlds if pcg else 1), "float32"),
        PcgDiagnostic: T.Tensor((worlds if pcg else 1, 3 if pcg else 1), "int32"),
        RFHistory: T.Tensor(
            (solver_n if rf else 1, 3 if rf else 1, worlds if rf else 1), "float32"
        ),
        RFImage: T.Tensor(
            (solver_n if rf else 1, 3 if rf else 1, worlds if rf else 1), "float32"
        ),
        RFSeed: T.Tensor(
            (3 if rf else 1, products_count if rf else 1, worlds if rf else 1),
            "float32",
        ),
        RFScalars: T.Tensor(
            (5 if rf else 1, worlds if rf else 1), "float32" if rf else "float64"
        ),
    ):
        batch_state = LocalBatch(AllI, AllF, AllQ, AllD, layout)
        plane_contacts = PlaneContacts(
            PlaneState, PlaneActive, PlaneDepth, PlaneTable, planes
        )
        history = MaterialHistory(Prior0, Prior1, Prior2, Prior2Tail)
        contacts = LocalContacts(
            ContactData, ContactResponse, ContactPrevious, SlotWeights
        )
        with T.Kernel(
            T.max(1, (16 // centers) * active_blocks), threads=threads
        ) as physical_bx:
            compact_local_residency()
            bx = physical_bx // (16 // centers)
            subgroup = physical_bx % (16 // centers)
            if warp_merge:
                partial = T.alloc_fragment((3, centers, 2, worlds), "float32")
            else:
                partial = T.alloc_shared(
                    (3 if pcg == "action" else 21, centers, 2, worlds), "float32"
                )
            center = T.alloc_shared((centers, worlds, 4), "float32")
            patch_q = T.alloc_shared(
                (max(1, patch_capacity) if pcg != "action" else 1, worlds, 3),
                "float32",
            )
            patch_p = T.alloc_shared(
                (
                    max(1, patch_capacity) if pcg == "action" else 1,
                    3 if pcg == "action" else 1,
                    worlds,
                ),
                "float32",
            )
            patch_ids = T.alloc_shared((max(1, patch_capacity),), "int32")
            if patch_capacity:
                for node, local_w in T.Parallel(patch_capacity, worlds):
                    w = local_w
                    if node < PatchCounts[color, bx, subgroup]:
                        vertex = PatchVertices[color, bx, subgroup, node]
                        if pcg != "action":
                            for j in T.unroll(3):
                                patch_q[node, local_w, j] = Q32[vertex, w, j]
                        elif local_w == 0:
                            patch_ids[node] = vertex
                        if pcg == "action":
                            for j in T.unroll(3):
                                patch_p[node, j, local_w] = PcgDirection[vertex, j, w]
            if not patch_capacity or pcg == "action":
                for local_v, w in T.Parallel(centers, worlds):
                    vv = local_v + subgroup * centers
                    vertex = Jobs[color, bx, vv]
                    if vertex >= 0:
                        for j in T.vectorized(4):
                            center[local_v, w, j] = Q32[vertex, w, j]
            T.sync_threads()
            for local_v, part, local_w in T.Parallel(centers, 2, worlds):
                w = local_w
                vv = local_v + subgroup * centers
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
                gtmp = T.alloc_local((1, 8), "float32")
                gttmp = T.alloc_local((1,), "float32")
                mtmp = T.alloc_local((1, 4), "float32")
                mttmp = T.alloc_local((1, 2), "float32")
                tables = MaterialTables(
                    gtmp, gttmp, mtmp, mttmp, geometry_scales, material_scales
                )
                qcenter = T.alloc_local((4,), "float32")
                pending_kind = T.alloc_var(id_dtype, init=sentinel)
                current_kind = T.alloc_var("int32", init=sentinel)
                local_dt = T.alloc_var("float32", init=0)
                local_scale = T.alloc_var("float32", init=0)
                if prefetch_kind:
                    local_dt = F[layout[Field.dt]]
                    local_scale = F[layout[Field.length_scale]]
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
                        if not patch_capacity or pcg == "action":
                            for vc in T.vectorized(4):
                                qcenter[vc] = center[local_v, w, vc]
                        if prefetch_kind and part < steps:
                            pending_kind = Generic[color, bx, part, vv, 0]
                        for batch in T.serial(
                            T.ceildiv(
                                BlockSteps[color, bx, (subgroup * centers) // 8], 2
                            )
                        ):
                            step = batch * 2 + part
                            if prefetch_kind:
                                current_kind = T.int32(pending_kind)
                                # Fetch the next control value while this incidence's
                                # gathers and arithmetic are still independent of it.
                                if step + 2 < steps:
                                    pending_kind = Generic[color, bx, step + 2, vv, 0]
                            if step < steps:
                                if (
                                    current_kind
                                    if prefetch_kind
                                    else Generic[color, bx, step, vv, 0]
                                ) != sentinel:
                                    kind = (
                                        current_kind
                                        if prefetch_kind
                                        else T.int32(Generic[color, bx, step, vv, 0])
                                    )
                                    e = T.int32(Generic[color, bx, step, vv, 1])
                                    order = T.int32(Generic[color, bx, step, vv, 2])
                                    g = T.int32(Generic[color, bx, step, vv, 3])
                                    m = T.int32(Generic[color, bx, step, vv, 4])
                                    element = ElementState(e, order, x, corners)
                                    access = GenericAccess(
                                        Generic,
                                        patch_q
                                        if patch_capacity and pcg != "action"
                                        else Q32,
                                        qcenter,
                                        color,
                                        bx,
                                        step,
                                        vv,
                                        local_w
                                        if patch_capacity and pcg != "action"
                                        else w,
                                    )
                                    # Keep each kind's loads and arithmetic in one branch.
                                    if material_kinds & 1 != 0 and (
                                        material_kinds == 1 or kind == 0
                                    ):
                                        load_generic_corners(
                                            access,
                                            element,
                                            0,
                                            patch_capacity != 0,
                                            patch_ids
                                            if patch_capacity and pcg == "action"
                                            else None,
                                        )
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
                                            pcg,
                                            patch_p if patch_capacity else PcgDirection,
                                            local_dt if prefetch_kind else None,
                                            local_scale if prefetch_kind else None,
                                        )
                                    elif material_kinds & 2 != 0 and (
                                        material_kinds == 2 or kind == 1
                                    ):
                                        load_generic_corners(
                                            access,
                                            element,
                                            1,
                                            patch_capacity != 0,
                                            patch_ids
                                            if patch_capacity and pcg == "action"
                                            else None,
                                        )
                                        for vc in T.vectorized(2):
                                            gtmp[0, vc] = Geo1[g, w, vc]
                                        for vc in T.vectorized(2):
                                            mtmp[0, vc] = Mat1[m, w, vc]
                                        mttmp[0, 0] = T.reinterpret(
                                            Mat1Tail[m, w, 0], "float32"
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
                                            pcg,
                                            patch_p if patch_capacity else PcgDirection,
                                            local_dt if prefetch_kind else None,
                                            local_scale if prefetch_kind else None,
                                        )
                                    elif material_kinds & 4 != 0 and (
                                        material_kinds == 4 or kind == 2
                                    ):
                                        load_generic_corners(
                                            access,
                                            element,
                                            2,
                                            patch_capacity != 0,
                                            patch_ids
                                            if patch_capacity and pcg == "action"
                                            else None,
                                        )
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
                                            pcg,
                                            patch_p if patch_capacity else PcgDirection,
                                            local_dt if prefetch_kind else None,
                                            local_scale if prefetch_kind else None,
                                        )
                        if not cooperative:
                            if pcg == "action":
                                contact_action(
                                    state,
                                    contacts,
                                    SlotIds,
                                    PcgDirection,
                                    ff,
                                    vertex,
                                    part,
                                    w,
                                    BodyPose,
                                    soft_n,
                                    bodies,
                                    cached=cached_contacts,
                                )
                            else:
                                assemble_contacts(
                                    state, contacts, contact_system, vertex, part, w
                                )
                for j in T.unroll(3):
                    partial[j, local_v, part, local_w] = ff[j]
                    if pcg != "action":
                        partial[12 + j, local_v, part, local_w] = cf[j]
                        for k in T.unroll(3):
                            partial[3 + j * 3 + k, local_v, part, local_w] = hh[j, k]
                            if k >= j:
                                partial[
                                    15 + sym_index(j, k, 3), local_v, part, local_w
                                ] = ch[j, k]
            if not warp_merge:
                T.sync_threads()
            if cooperative:
                contact_partial = T.alloc_shared(
                    (3 if pcg == "action" else 9, centers, contact_parts, worlds),
                    "float32",
                )
                for local_v, part, w in T.Parallel(centers, contact_parts, worlds):
                    vertex = Jobs[color, bx, subgroup * centers + local_v]
                    I = T.make_tensor(
                        AllI.access_ptr("rw", offset=w * ni), (ni,), "int32"
                    )
                    F = T.make_tensor(
                        AllF.access_ptr("rw", offset=w * nf), (nf,), "float32"
                    )
                    Q = T.make_tensor(
                        AllQ.access_ptr("rw", offset=w * 3 * n), (n, 3), "float32"
                    )
                    cf = T.alloc_local((3,), "float32")
                    ch = T.alloc_local((3, 3), "float32")
                    for j in T.unroll(3):
                        cf[j] = 0
                        for k in T.unroll(3):
                            ch[j, k] = 0
                    if vertex >= 0:
                        if (
                            I[layout[Field.particle_flags] + vertex] & 1 != 0
                            and F[layout[Field.particle_mass] + vertex] != 0
                        ):
                            state = WorldState(I, F, Q, layout)
                            if pcg == "action":
                                contact_action(
                                    state,
                                    contacts,
                                    SlotIds,
                                    PcgDirection,
                                    cf,
                                    vertex,
                                    part,
                                    w,
                                    BodyPose,
                                    soft_n,
                                    bodies,
                                    contact_parts,
                                    cached_contacts,
                                )
                            else:
                                assemble_contacts(
                                    state,
                                    contacts,
                                    LocalSystem(cf, ch),
                                    vertex,
                                    part,
                                    w,
                                    contact_parts,
                                )
                    for j in T.unroll(3):
                        contact_partial[j, local_v, part, w] = cf[j]
                        if pcg != "action":
                            for k in T.unroll(j, 3):
                                contact_partial[
                                    3 + sym_index(j, k, 3), local_v, part, w
                                ] = ch[j, k]
                T.sync_threads()
                for local_v, part, w in T.Parallel(centers, 2, worlds):
                    for j in T.unroll(3):
                        total = T.alloc_var("float32", init=0)
                        for worker in T.unroll(contact_parts // 2):
                            total += contact_partial[j, local_v, part + 2 * worker, w]
                        if pcg == "action":
                            partial[j, local_v, part, w] += total
                        else:
                            partial[12 + j, local_v, part, w] = total
                    if pcg != "action":
                        for j in T.unroll(6):
                            total = T.alloc_var("float32", init=0)
                            for worker in T.unroll(contact_parts // 2):
                                total += contact_partial[
                                    3 + j, local_v, part + 2 * worker, w
                                ]
                            partial[15 + j, local_v, part, w] = total
                T.sync_threads()
            if pcg == "action":
                finish_action(
                    batch_state,
                    plane_contacts,
                    partial,
                    Jobs,
                    color,
                    bx,
                    subgroup,
                    PcgDirection,
                    PcgAction,
                    PcgProducts,
                    product_offset,
                    warp_merge,
                    center if prefetch_kind else None,
                    rf,
                    PcgResidual,
                    RFImage,
                    RFSeed,
                )
            else:
                finish_local(
                    batch_state,
                    plane_contacts,
                    ContactH,
                    partial,
                    Jobs,
                    color,
                    bx,
                    subgroup,
                    pcg,
                    PcgDisplacement,
                    PcgInv,
                    PcgResidual,
                    PcgDirection,
                    PcgProducts,
                    PcgDiagnostic,
                    product_offset,
                    rf,
                    RFHistory,
                    RFScalars,
                )

    return main
