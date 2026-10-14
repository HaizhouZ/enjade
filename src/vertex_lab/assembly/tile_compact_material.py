# ruff: noqa: E741
"""Direct parameterized TileLang baseline material and two-worker local kernels."""

import tilelang.language.common as T
from vertex_lab.common.tile_world import world_view
from vertex_lab.common.fields import Field
from vertex_lab.common.tile_math import (
    membrane,
    bending,
    tet,
    determinant,
    membrane_prepared,
    bending_prepared,
    tet_prepared,
)
from vertex_lab.solver.tile_local_pcg import (
    elastic_action,
    bending_action,
    contact_action,
    finish_action,
    inverse3,
)
from vertex_lab.common.tile_math import sym_index
from vertex_lab.contact.tile_contact_slots import slot_contact
from vertex_lab.assembly.tile_plane_store import plane_force
from vertex_lab.aot.tile_backend import compact_local_residency
from vertex_lab.common.tile_types import (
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


from vertex_lab.aot.kernel_api import (
    make_generic_local as make_generic_local,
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
    warp_merge=False,
):
    AllI, AllF = batch.integers, batch.scalars
    AllQ, AllD, layout = batch.positions, batch.displacement, batch.layout
    worlds, nf, n = partial.shape[3], AllF.shape[1], AllQ.shape[1] // 3
    centers = partial.shape[1]
    worker_parts = 2 if warp_merge else 1
    vals = T.alloc_fragment((centers, worker_parts, worlds), "float32")
    reduced = T.alloc_fragment((worker_parts, worlds), "float32")
    for local_v, worker_part, local_w in T.Parallel(centers, worker_parts, worlds):
        w = local_w
        vals[local_v, worker_part, local_w] = 0
        vv = local_v + subgroup * centers
        vertex = T.if_then_else(w < AllI.shape[0], Jobs[color, bx, vv], -1)
        merged = T.alloc_local((21 if warp_merge else 1,), "float32")
        if warp_merge:
            for channel in T.unroll(21):
                own = partial[channel, local_v, worker_part, local_w]
                peer = T.call_extern(
                    "float32", "__shfl_xor_sync", T.uint32(4294967295), own, worlds, 32
                )
                merged[channel] = (0.0 + own) + peer
        # Both workers exchange, then part0 alone completes/publishes the vertex.
        if (
            vertex >= 0
            and worker_part == 0
            and T.get_thread_binding() < centers * worker_parts * worlds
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
                        # Refresh resets this vertex; colors visit it only once.
                        ch[j, k] = 0.0
                if warp_merge:
                    for j in T.unroll(3):
                        ff[j] = merged[j]
                        cf[j] = merged[12 + j]
                        for k in T.unroll(3):
                            hh[j, k] = merged[3 + j * 3 + k]
                            if k >= j:
                                ch[j, k] = merged[15 + sym_index(j, k, 3)]
                else:
                    for part in T.unroll(2):
                        for j in T.unroll(3):
                            ff[j] += partial[j, local_v, part, local_w]
                            cf[j] += partial[12 + j, local_v, part, local_w]
                            for k in T.unroll(3):
                                hh[j, k] += partial[
                                    3 + j * 3 + k, local_v, part, local_w
                                ]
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
                            vals[local_v, worker_part, local_w] += ff[j] * z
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
        for part, w in T.Parallel(worker_parts, worlds):
            if part == 0 and w < AllI.shape[0]:
                PcgProducts[0, product_offset + (16 // centers) * bx + subgroup, w] = (
                    reduced[part, w]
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
    action_cache=None,
    prepared_state=None,
    prepared_kinds=7,
):
    """Decode one compact record, then assemble its named material law."""
    if prepared_state is not None:
        offset = (
            0
            if kind == 0
            else (history.membrane.shape[0] if prepared_kinds & 1 else 0)
            if kind == 1
            else (history.membrane.shape[0] if prepared_kinds & 1 else 0)
            + (history.bending.shape[0] if prepared_kinds & 2 else 0)
        )
        count = (
            history.membrane.shape[0]
            if kind == 0
            else history.bending.shape[0]
            if kind == 1
            else history.tet.shape[0]
        )
        cache = T.make_tensor(
            prepared_state.access_ptr(
                "rw", offset=32 * offset * prepared_state.strides[0] + w
            ),
            (count, 32),
            "float32",
            strides=(prepared_state.strides[0], count * prepared_state.strides[0]),
        )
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
        if pcg in ("action", "prepare_action"):
            elastic_action(
                0,
                element,
                material,
                dt,
                direction,
                w,
                system.force,
                cache
                if prepared_state is not None
                else action_cache[0]
                if action_cache is not None
                else None,
                pcg == "prepare_action",
            )
        elif prepared_state is not None:
            geometry = T.alloc_local((8, 3), "float32")
            tangent = T.alloc_local((8,), "float32")
            for a in T.unroll(8):
                for j in T.unroll(3):
                    geometry[a, j] = cache[e, a * 3 + j]
                tangent[a] = cache[e, 24 + a]
            membrane_prepared(element, material, dt, system, geometry, tangent)
        else:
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
        if pcg in ("action", "prepare_action"):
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
                cache
                if prepared_state is not None
                else action_cache[1]
                if action_cache is not None
                else None,
                pcg == "prepare_action",
            )
        elif prepared_state is not None:
            grad = T.alloc_local((3,), "float32")
            theta = T.alloc_local((1,), "float32")
            valid = T.alloc_local((1,), "int32")
            for j in T.unroll(3):
                grad[j] = cache[e, 15 + element.corner * 3 + j]
            theta[0], valid[0] = cache[e, 13], T.int32(cache[e, 14])
            bending_prepared(element, material, dt, system, grad, theta, valid)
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
        if pcg in ("action", "prepare_action"):
            elastic_action(
                2,
                element,
                material,
                dt,
                direction,
                w,
                system.force,
                cache
                if prepared_state is not None
                else action_cache[2]
                if action_cache is not None
                else None,
                pcg == "prepare_action",
            )
        elif prepared_state is not None:
            geometry = T.alloc_local((8, 3), "float32")
            for a in T.unroll(8):
                for j in T.unroll(3):
                    geometry[a, j] = cache[e, a * 3 + j]
            tet_prepared(element, material, dt, system, geometry)
        else:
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
def consume_record(
    kind,
    element,
    access,
    state,
    system,
    tables,
    catalog,
    history,
    g,
    m,
    w,
    pcg,
    direction,
    material_kinds,
    patch_capacity=0,
    patch_ids=None,
    timestep=None,
    length_scale=None,
    action_cache=None,
    prepared_state=None,
    prepared_kinds=7,
):
    gtmp, gttmp = tables.geometry, tables.geometry_tail
    mtmp, mttmp = tables.coefficients, tables.coefficient_tail
    # Keep each kind's loads and arithmetic in one branch.
    if material_kinds & 1 != 0 and (material_kinds == 1 or kind == 0):
        load_generic_corners(
            access,
            element,
            0,
            patch_capacity != 0,
            patch_ids if patch_capacity and pcg == "action" else None,
            prepared_state is None or prepared_kinds & 1 == 0,
        )
        for vc in T.vectorized(4):
            gtmp[0, vc] = catalog.geometry[0][g, w, vc]
        for vc in T.vectorized(4):
            mtmp[0, vc] = catalog.coefficients[0][m, w, vc]
        for vc in T.vectorized(2):
            mttmp[0, vc] = catalog.coefficient_tail[0][m, w, vc]
        gttmp[0] = catalog.geometry_tail[0][g, w]
        assemble_record(
            0,
            element,
            state,
            system,
            tables,
            history,
            0,
            0,
            w,
            pcg,
            direction,
            timestep,
            length_scale,
            action_cache,
            prepared_state if prepared_kinds & 1 else None,
            prepared_kinds,
        )
    elif material_kinds & 2 != 0 and (material_kinds == 2 or kind == 1):
        load_generic_corners(
            access,
            element,
            1,
            patch_capacity != 0,
            patch_ids if patch_capacity and pcg == "action" else None,
            prepared_state is None or prepared_kinds & 2 == 0,
        )
        for vc in T.vectorized(2):
            gtmp[0, vc] = catalog.geometry[1][g, w, vc]
        for vc in T.vectorized(2):
            mtmp[0, vc] = catalog.coefficients[1][m, w, vc]
        mttmp[0, 0] = T.reinterpret(catalog.coefficient_tail[1][m, w, 0], "float32")
        assemble_record(
            1,
            element,
            state,
            system,
            tables,
            history,
            0,
            0,
            w,
            pcg,
            direction,
            timestep,
            length_scale,
            action_cache,
            prepared_state if prepared_kinds & 2 else None,
            prepared_kinds,
        )
    elif material_kinds & 4 != 0 and (material_kinds == 4 or kind == 2):
        load_generic_corners(
            access,
            element,
            2,
            patch_capacity != 0,
            patch_ids if patch_capacity and pcg == "action" else None,
            prepared_state is None or prepared_kinds & 4 == 0,
        )
        for vc in T.vectorized(8):
            gtmp[0, vc] = catalog.geometry[2][g, w, vc]
        for vc in T.vectorized(4):
            mtmp[0, vc] = catalog.coefficients[2][m, w, vc]
        for vc in T.vectorized(2):
            mttmp[0, vc] = catalog.coefficient_tail[2][m, w, vc]
        gttmp[0] = catalog.geometry_tail[2][g, w]
        assemble_record(
            2,
            element,
            state,
            system,
            tables,
            history,
            0,
            0,
            w,
            pcg,
            direction,
            timestep,
            length_scale,
            action_cache,
            prepared_state if prepared_kinds & 4 else None,
            prepared_kinds,
        )


def generic_local_program(
    id_dtype,
    material_kinds,
    pcg=False,
    rf=False,
    bodies=False,
    contact_parts=2,
    cached_contacts=False,
    centers=8,
    material_parts=2,
    init_phase="",
    patch=False,
    world_tile=1,
    assembled_material=False,
    prepared_material=False,
    prefetch_record=False,
    paired_centers=False,
):
    if pcg or rf:
        raise ValueError("Native PCG execution was removed; use PCG")
    if assembled_material and pcg != "action":
        raise ValueError("Experimental assembled material input requires PCG action")
    prepared_kinds = 7 if prepared_material is True else int(prepared_material)
    need_positions = (material_kinds & prepared_kinds) != material_kinds
    if paired_centers:
        if centers != 8 or pcg != "action" or world_tile != 1 or patch:
            raise ValueError(
                "Paired centers requires the contiguous eight-center action"
            )
        centers = 16
    batch_worlds = (
        1 if world_tile == 1 and pcg == "action" else T.dynamic("batch_worlds")
    )
    if world_tile not in (1, 8):
        raise ValueError("Supported material world tiles are 1 and 8")
    worlds = world_tile
    n, ni, nf, cap, colors, blocks, steps, solver_n, body_storage, plane_storage = (
        T.dynamic(s)
        for s in (
            "n",
            "ni",
            "nf",
            "cap",
            "colors",
            "blocks",
            "steps",
            "solver_n",
            "body_storage",
            "plane_storage",
        )
    )
    geo_counts = tuple(T.dynamic(f"ng{k}") for k in range(3))
    mat_counts = tuple(T.dynamic(f"nm{k}") for k in range(3))
    element_counts = tuple(T.dynamic(f"ne{k}") for k in range(3))
    products_count = T.dynamic("products_count") if pcg else 1
    patch_capacity = T.dynamic("patch_capacity") if patch else 1
    sentinel = 65535 if id_dtype == "uint16" else 4294967295
    if init_phase not in ("", "material", "contact") or (init_phase and pcg != "init"):
        raise ValueError("Initialization phases require PCG init")
    prefetch_kind = pcg == "action" and patch > 0
    if prefetch_record and not prefetch_kind:
        raise ValueError("Record prefetch requires the patched action traversal")
    cooperative = init_phase == "contact" or (
        pcg and not init_phase and (contact_parts > 2 or material_parts > 2)
    )
    threads = (
        max(
            32,
            centers
            * (
                material_parts
                if init_phase == "material"
                else max(contact_parts, material_parts)
            )
            * worlds,
        )
        if pcg
        else 128
    )
    warp_merge = (
        (pcg == "action" or (pcg == "init" and rf))
        and not init_phase
        and centers == 8
        and patch > 0
        and worlds in (2, 4, 8, 16)
        and not cooperative
        and material_parts == 2
    )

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
        ArgInitMaterial: T.Tensor(
            (
                T.dynamic("state_values")
                if prepared_material
                else n
                if init_phase
                else 1,
                1 if prepared_material else 12 if init_phase else 1,
                1 if prepared_material else 2 if init_phase else 1,
                batch_worlds if init_phase or prepared_material else 1,
            ),
            "float32",
        ),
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
            (
                colors if patch else 1,
                blocks if patch else 1,
                2 if patch else 1,
            ),
            "int32",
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
        ArgSlotIds: T.Tensor((batch_worlds, 4, cap), "int32"),
        ArgBodyPose: T.Tensor(
            (
                batch_worlds if bodies else 1,
                body_storage if bodies else 1,
                7 if bodies else 1,
            ),
            "float32",
        ),
        ArgPcgInv: T.Tensor(
            (solver_n if pcg else 1, 6 if pcg else 1, batch_worlds if pcg else 1),
            "float32",
        ),
        ArgPcgResidual: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, batch_worlds if pcg else 1),
            "float32",
        ),
        ArgPcgDirection: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, batch_worlds if pcg else 1),
            "float32",
        ),
        ArgPcgAction: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, batch_worlds if pcg else 1),
            "float32",
        ),
        ArgPcgDisplacement: T.Tensor(
            (solver_n if pcg else 1, 3 if pcg else 1, batch_worlds if pcg else 1),
            "float32",
        ),
        ArgPcgProducts: T.Tensor(
            (1, products_count, batch_worlds if pcg else 1), "float32"
        ),
        ArgPcgDiagnostic: T.Tensor(
            (batch_worlds if pcg else 1, 3 if pcg else 1), "int32"
        ),
        ArgRFHistory: T.Tensor(
            (solver_n if rf else 1, 3 if rf else 1, batch_worlds if rf else 1),
            "float32",
        ),
        ArgRFImage: T.Tensor(
            (solver_n if rf else 1, 3 if rf else 1, batch_worlds if rf else 1),
            "float32",
        ),
        ArgRFSeed: T.Tensor(
            (3 if rf else 1, products_count if rf else 1, batch_worlds if rf else 1),
            "float32",
        ),
        ArgRFScalars: T.Tensor(
            (5 if rf else 1, batch_worlds if rf else 1), "float32" if rf else "float64"
        ),
        GeometryScale: T.Tensor((5,), "float32"),
        MaterialScale: T.Tensor((3, 6), "float32"),
        product_offset: T.int32,
        plane_count: T.int32,
    ):
        with T.Kernel(
            T.max(1, (16 // centers) * active_blocks),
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
            InitMaterial = world_view(ArgInitMaterial, 3, world, worlds)
            if prepared_material and init_phase == "material":
                # The state prefix and split-initialization partials have
                # disjoint lifetimes/storage but share one typed native input.
                state_size = 32 * (
                    (element_counts[0] if prepared_kinds & 1 else 0)
                    + (element_counts[1] if prepared_kinds & 2 else 0)
                    + (element_counts[2] if prepared_kinds & 4 else 0)
                )
                InitPartial = T.make_tensor(
                    ArgInitMaterial.access_ptr(
                        "rw", offset=state_size * batch_worlds + world
                    ),
                    (n, 12, 2, worlds),
                    "float32",
                    strides=(24 * batch_worlds, 2 * batch_worlds, batch_worlds, 1),
                )
            else:
                InitPartial = InitMaterial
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
            SlotIds = world_view(ArgSlotIds, 0, world, worlds)
            BodyPose = world_view(ArgBodyPose, 0, world, worlds)
            PcgInv = world_view(ArgPcgInv, 2, world, worlds)
            PcgResidual = world_view(ArgPcgResidual, 2, world, worlds)
            PcgDirection = world_view(ArgPcgDirection, 2, world, worlds)
            PcgAction = world_view(ArgPcgAction, 2, world, worlds)
            PcgDisplacement = world_view(ArgPcgDisplacement, 2, world, worlds)
            PcgProducts = world_view(ArgPcgProducts, 2, world, worlds)
            PcgDiagnostic = world_view(ArgPcgDiagnostic, 0, world, worlds)
            RFHistory = world_view(ArgRFHistory, 2, world, worlds)
            RFImage = world_view(ArgRFImage, 2, world, worlds)
            RFSeed = world_view(ArgRFSeed, 2, world, worlds)
            RFScalars = world_view(ArgRFScalars, 1, world, worlds)
            layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
            soft_n = solver_n - 2 * body_storage if bodies else solver_n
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
            if warp_merge:
                partial = T.alloc_fragment(
                    (3 if pcg == "action" else 21, centers, 2, worlds), "float32"
                )
                if pcg == "init":
                    T.annotate_layout(
                        {
                            partial: T.Fragment(
                                partial.shape,
                                forward_thread_fn=lambda channel, vertex, part, world: (
                                    (vertex * 2 + part) * worlds + world
                                ),
                                forward_index_fn=lambda channel, vertex, part, world: (
                                    channel
                                ),
                            )
                        }
                    )
            else:
                partial = T.alloc_shared(
                    (3 if pcg == "action" else 21, centers, 2, worlds), "float32"
                )
            if not warp_merge and worlds == 8 and centers == 8:
                # Both producer (center, worker, world) and consumer
                # (center, world) warps use all banks without padding.
                T.annotate_layout(
                    {
                        partial: T.Layout(
                            partial.shape,
                            lambda ch, cv, part, ww: (
                                ch * 128
                                + (
                                    (cv // 4) * 8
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
                    (3 if pcg == "action" else 21, centers, material_parts, worlds),
                    "float32",
                )
            else:
                material_partial = partial
            center = T.alloc_shared((centers, worlds, 4), "float32")
            patch_q = T.alloc_shared(
                (patch_capacity if pcg != "action" else 1, worlds, 3), "float32"
            )
            patch_p = T.alloc_shared(
                (
                    patch_capacity if pcg == "action" else 1,
                    3 if pcg == "action" else 1,
                    worlds,
                ),
                "float32",
            )
            patch_ids = T.alloc_shared((patch_capacity,), "int32")
            if patch and not assembled_material and not prepared_material:
                for node, local_w in T.Parallel(patch_capacity, worlds):
                    w = local_w
                    if node < PatchCounts[color, bx, subgroup] and w < AllI.shape[0]:
                        vertex = PatchVertices[color, bx, subgroup, node]
                        if pcg != "action":
                            for j in T.unroll(3):
                                patch_q[node, local_w, j] = Q32[vertex, w, j]
                        elif local_w == 0:
                            patch_ids[node] = vertex
                        if pcg == "action":
                            for j in T.unroll(3):
                                patch_p[node, j, local_w] = PcgDirection[vertex, j, w]
            # The action tail also uses center for analytic-plane response.
            if (need_positions and (not patch or prepared_material)) or pcg == "action":
                for local_v, w in T.Parallel(centers, worlds):
                    vv = local_v + subgroup * centers
                    vertex = T.if_then_else(w < AllI.shape[0], Jobs[color, bx, vv], -1)
                    if vertex >= 0:
                        for j in T.vectorized(4):
                            center[local_v, w, j] = Q32[vertex, w, j]
            T.sync_threads()
            if init_phase != "contact":
                for local_v, worker, local_w in T.Parallel(
                    centers, material_parts, worlds
                ):
                    w = local_w
                    vv = local_v + subgroup * centers
                    vertex = T.if_then_else(w < AllI.shape[0], Jobs[color, bx, vv], -1)
                    I = T.make_tensor(
                        AllI.access_ptr("rw", offset=w * ni),
                        (ni,),
                        "int32",
                        strides=(1,),
                    )
                    F = T.make_tensor(
                        AllF.access_ptr("rw", offset=w * nf),
                        (nf,),
                        "float32",
                        strides=(1,),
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
                    pending_kind = T.alloc_var(id_dtype, init=sentinel)
                    current_kind = T.alloc_var("int32", init=sentinel)
                    pending_record = T.alloc_local((4,), "int32")
                    current_record = T.alloc_local((4,), "int32")
                    local_dt = T.alloc_var("float32", init=0)
                    local_scale = T.alloc_var("float32", init=0)
                    if prefetch_kind and w < AllI.shape[0]:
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
                    if assembled_material and vertex >= 0 and worker == 0:
                        for j in T.unroll(3):
                            ff[j] = PcgAction[vertex, j, w]
                    if vertex >= 0:
                        if (
                            AllI[w, layout[Field.particle_flags] + vertex] & 1 != 0
                            and AllF[w, layout[Field.particle_mass] + vertex] != 0
                        ):
                            if need_positions and (
                                not patch or prepared_material or pcg == "action"
                            ):
                                for vc in T.vectorized(4):
                                    qcenter[vc] = center[local_v, w, vc]
                            if prefetch_kind and worker < steps:
                                pending_kind = Generic[color, bx, worker, vv, 0]
                                if prefetch_record:
                                    for j in T.unroll(4):
                                        pending_record[j] = T.int32(
                                            Generic[color, bx, worker, vv, 1 + j]
                                        )
                            for batch in T.serial(
                                0
                                if assembled_material
                                else T.ceildiv(
                                    T.max(
                                        BlockSteps[color, bx, 0],
                                        BlockSteps[color, bx, 1],
                                    )
                                    if paired_centers
                                    else BlockSteps[
                                        color, bx, (subgroup * centers) // 8
                                    ],
                                    material_parts,
                                )
                            ):
                                step = batch * material_parts + worker
                                if prefetch_kind:
                                    current_kind = T.int32(pending_kind)
                                    if prefetch_record:
                                        for j in T.unroll(4):
                                            current_record[j] = pending_record[j]
                                    # Fetch the next control value while this incidence's
                                    # gathers and arithmetic are still independent of it.
                                    if step + material_parts < steps:
                                        pending_kind = Generic[
                                            color, bx, step + material_parts, vv, 0
                                        ]
                                        if prefetch_record:
                                            for j in T.unroll(4):
                                                pending_record[j] = T.int32(
                                                    Generic[
                                                        color,
                                                        bx,
                                                        step + material_parts,
                                                        vv,
                                                        1 + j,
                                                    ]
                                                )
                                if step < steps:
                                    if (
                                        current_kind
                                        if prefetch_kind
                                        else Generic[color, bx, step, vv, 0]
                                    ) != sentinel:
                                        kind = (
                                            current_kind
                                            if prefetch_kind
                                            else T.int32(
                                                Generic[color, bx, step, vv, 0]
                                            )
                                        )
                                        e = (
                                            current_record[0]
                                            if prefetch_record
                                            else T.int32(
                                                Generic[color, bx, step, vv, 1]
                                            )
                                        )
                                        order = (
                                            current_record[1]
                                            if prefetch_record
                                            else T.int32(
                                                Generic[color, bx, step, vv, 2]
                                            )
                                        )
                                        g = (
                                            current_record[2]
                                            if prefetch_record
                                            else T.int32(
                                                Generic[color, bx, step, vv, 3]
                                            )
                                        )
                                        m = (
                                            current_record[3]
                                            if prefetch_record
                                            else T.int32(
                                                Generic[color, bx, step, vv, 4]
                                            )
                                        )
                                        element = ElementState(e, order, x, corners)
                                        access = GenericAccess(
                                            Generic,
                                            patch_q
                                            if patch
                                            and pcg != "action"
                                            and not prepared_material
                                            else Q32,
                                            qcenter,
                                            color,
                                            bx,
                                            step,
                                            vv,
                                            local_w if patch and pcg != "action" else w,
                                        )
                                        consume_record(
                                            kind,
                                            element,
                                            access,
                                            state,
                                            material_system,
                                            tables,
                                            catalog,
                                            history,
                                            g,
                                            m,
                                            w,
                                            pcg,
                                            patch_p
                                            if patch and not prepared_material
                                            else PcgDirection,
                                            material_kinds,
                                            patch if not prepared_material else False,
                                            patch_ids
                                            if not prepared_material
                                            else None,
                                            local_dt if prefetch_kind else None,
                                            local_scale if prefetch_kind else None,
                                            None,
                                            InitMaterial if prepared_material else None,
                                            prepared_kinds,
                                        )
                            if (
                                not init_phase
                                and not cooperative
                                and material_parts == 2
                            ):
                                if pcg == "action":
                                    contact_action(
                                        state,
                                        contacts,
                                        SlotIds,
                                        PcgDirection,
                                        ff,
                                        vertex,
                                        worker,
                                        w,
                                        BodyPose,
                                        soft_n,
                                        bodies,
                                        cached=cached_contacts,
                                    )
                                else:
                                    assemble_contacts(
                                        state,
                                        contacts,
                                        contact_system,
                                        vertex,
                                        worker,
                                        w,
                                    )
                    if warp_merge and pcg == "init":
                        packed_partial = T.alloc_local((21,), "float32")
                        for j in T.unroll(3):
                            packed_partial[j] = ff[j]
                            packed_partial[12 + j] = cf[j]
                            for k in T.unroll(3):
                                packed_partial[3 + j * 3 + k] = hh[j, k]
                                if k >= j:
                                    packed_partial[15 + sym_index(j, k, 3)] = ch[j, k]
                        for channel in T.unroll(21):
                            material_partial[channel, local_v, worker, local_w] = (
                                packed_partial[channel]
                            )
                    else:
                        for j in T.unroll(3):
                            material_partial[j, local_v, worker, local_w] = ff[j]
                            if pcg != "action":
                                material_partial[12 + j, local_v, worker, local_w] = cf[
                                    j
                                ]
                                for k in T.unroll(3):
                                    material_partial[
                                        3 + j * 3 + k, local_v, worker, local_w
                                    ] = hh[j, k]
                                    if k >= j:
                                        material_partial[
                                            15 + sym_index(j, k, 3),
                                            local_v,
                                            worker,
                                            local_w,
                                        ] = ch[j, k]
                if not warp_merge:
                    T.sync_threads()
                if material_parts > 2:
                    for local_v, part, w in T.Parallel(centers, 2, worlds):
                        for channel in T.unroll(3 if pcg == "action" else 21):
                            value = T.alloc_var("float32", init=0)
                            for stripe in T.unroll(material_parts // 2):
                                value += material_partial[
                                    channel, local_v, part + 2 * stripe, w
                                ]
                            partial[channel, local_v, part, w] = value
                    T.sync_threads()
            if init_phase:
                for local_v, part, w in T.Parallel(centers, 2, worlds):
                    vertex = T.if_then_else(
                        w < AllI.shape[0],
                        Jobs[color, bx, subgroup * centers + local_v],
                        -1,
                    )
                    if vertex >= 0:
                        for channel in T.unroll(12):
                            if init_phase == "material":
                                InitPartial[vertex, channel, part, w] = partial[
                                    channel, local_v, part, w
                                ]
                            else:
                                partial[channel, local_v, part, w] = InitMaterial[
                                    vertex, channel, part, w
                                ]
                T.sync_threads()
            if cooperative:
                contact_partial = T.alloc_shared(
                    (3 if pcg == "action" else 9, centers, contact_parts, worlds),
                    "float32",
                )
                for local_v, part, w in T.Parallel(centers, contact_parts, worlds):
                    vertex = T.if_then_else(
                        w < AllI.shape[0],
                        Jobs[color, bx, subgroup * centers + local_v],
                        -1,
                    )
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
                if paired_centers:
                    for half in T.unroll(2):
                        half_partial = T.make_tensor_from_addr(
                            partial.access_ptr("rw", offset=half * 8 * 2 * worlds),
                            (3, 8, 2, worlds),
                            "float32",
                            strides=(16 * 2 * worlds, 2 * worlds, worlds, 1),
                            storage_scope="shared",
                        )
                        finish_action(
                            batch_state,
                            plane_contacts,
                            half_partial,
                            Jobs,
                            color,
                            bx,
                            half,
                            PcgDirection,
                            PcgAction,
                            PcgProducts,
                            product_offset,
                            False,
                            None,
                            rf,
                            PcgResidual,
                            RFImage,
                            RFSeed,
                        )
                else:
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
            elif init_phase != "material":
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
                    warp_merge,
                )

    return main
