# ruff: noqa: E741
"""Shared candidate geometry, with prediction and stable-slot publication."""

import tilelang.language.common as T
from vertex_lab.tile_body_math import pair_ownership
from .fields import Field
from .tile_runtime import pair_geometry
from .tile_dat_geometry import reference_geometry
from .tile_contact_slots import publish_geometry, find_slot
from .tile_contact_dedup import (
    canonical_feature_geometry,
    stage_response,
    ordered_support,
    scalar_matches,
    response_ids,
)
from .tile_types import GeometryState, ContactPair, ContactSlots, ContactModel


from vertex_lab.kernel_api import (
    make_prediction_geometry as make_prediction_geometry,
    make_slot_geometry as make_slot_geometry,
)


@T.macro
def write_new_contact(state, pair, row):
    I, F = state.integers, state.scalars
    state.keys[row, 0] = pair.kind
    state.keys[row, 1] = pair.left
    state.keys[row, 2] = pair.right
    for h in T.unroll(4):
        source = (h + 1) % 4 if pair.kind == 0 else h
        I[I[Field.contact_ids] + row * 4 + h] = pair.ids[source]
        F[I[Field.contact_weights] + row * 4 + h] = pair.weights[source]
    for k in T.unroll(3):
        F[I[Field.contact_normals] + row * 3 + k] = pair.normal[k]
        F[I[Field.contact_slip_offset] + row * 3 + k] = 0.0
    F[I[Field.contact_params] + row * 7 + 5] = state.settings[0]


@T.macro
def write_slot_contact(
    state,
    pair,
    row,
    world,
    first,
    slots,
    model,
    local_table=None,
    local_enabled=True,
    matched_slot=None,
):
    slot = T.alloc_var("int32", init=-1)
    if matched_slot is None:
        slot = find_slot(
            pair.kind,
            pair.left,
            pair.right,
            world,
            slots.keys,
            slots.table,
            local_table,
            local_enabled,
        )
    else:
        slot = matched_slot
    slots.rows[world, row] = slot
    if slot >= 0:
        slots.seen[world, slot] = slots.control[world, 0]
        ids = T.alloc_local((4,), "int32")
        weights = T.alloc_local((4,), "float32")
        for h in T.unroll(4):
            source = (h + 1) % 4 if pair.kind == 0 else h
            ids[h] = pair.ids[source]
            weights[h] = pair.weights[source]
        publish_geometry(
            world,
            pair.normal,
            ids,
            weights,
            state.settings[0],
            slot,
            0,
            first,
            model,
            slots,
        )
    else:
        birth = T.atomic_add(slots.control[world, 2], 1, return_prev=True)
        slots.births[world, birth] = row
        T.atomic_or(slots.control[world, 3], 1)
        write_new_contact(state, pair, row)


@T.macro
def publish_response(
    I,
    F,
    Raw,
    Geometry,
    Heads,
    batch,
    slots,
    model,
    count,
    n,
    w,
    row,
    first,
    local_table=None,
    local_enabled=True,
):
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    grad = T.alloc_local((4, 3), "float32")
    ordered_support(I, Raw, Geometry, w, row, ids, weights, grad)
    keep = T.alloc_var("int32", init=1)
    other = T.alloc_var("int32", init=-1)
    if ids[0] < n:
        other = Heads[
            w,
            T.int32(T.reinterpret(Geometry[w, row, 8], "uint32") % T.uint32(n)),
        ]
    while other >= 0 and keep != 0:
        precedes = T.alloc_var("bool", init=False)
        tied = T.alloc_var("bool", init=True)
        for k in T.unroll(3):
            if tied and Raw[w, other, k] < Raw[w, row, k]:
                precedes = True
            if Raw[w, other, k] != Raw[w, row, k]:
                tied = False
        if (
            Raw[w, row, 0] < 2
            and Raw[w, other, 0] < 2
            and (precedes or (tied and other < row))
            and (
                T.reinterpret(Geometry[w, row, 8], "uint32")
                == T.reinterpret(Geometry[w, other, 8], "uint32")
            )
        ):
            oid = T.alloc_local((4,), "int32")
            ow = T.alloc_local((4,), "float32")
            og = T.alloc_local((4, 3), "float32")
            ordered_support(I, Raw, Geometry, w, other, oid, ow, og)
            equal = T.alloc_local((1,), "int32")
            equal[0] = 1
            scalar_matches(
                Geometry[w, row, 7],
                Geometry[w, other, 7],
                equal,
                1e-6 * F[I[Field.length_scale]],
            )
            for h in T.unroll(4):
                if ids[h] != oid[h]:
                    equal[0] = 0
                scalar_matches(weights[h], ow[h], equal)
                for k in T.unroll(3):
                    scalar_matches(grad[h, k], og[h, k], equal)
            if equal[0] != 0:
                keep = 0
        other = Raw[w, other, 3]
    matched = T.alloc_var("int32", init=-1)
    if keep != 0:
        matched = find_slot(
            Raw[w, row, 0],
            Raw[w, row, 1],
            Raw[w, row, 2],
            w,
            slots.keys,
            slots.table,
            local_table,
            local_enabled,
        )
    if keep != 0:
        response_ids(I, Raw, w, row, ids)
        normal = T.alloc_local((3,), "float32")
        for h in T.unroll(4):
            weights[h] = Geometry[w, row, h]
        for k in T.unroll(3):
            normal[k] = Geometry[w, row, 4 + k]
        output = T.atomic_add(count[1], 1, return_prev=True)
        pair = ContactPair(
            Raw[w, row, 0],
            Raw[w, row, 1],
            Raw[w, row, 2],
            ids,
            weights,
            normal,
        )
        if output < Raw.shape[1]:
            write_slot_contact(
                batch,
                pair,
                output,
                w,
                first,
                slots,
                model,
                local_table,
                local_enabled,
                matched,
            )
        else:
            T.atomic_or(count[2], 1)


@T.macro
def emit_pair(
    state,
    kind,
    left,
    right,
    predict,
    world,
    slots,
    model,
    first,
    cache_dat_geometry=True,
    response_groups=None,
    persistent=None,
    local_table=None,
    local_enabled=True,
):
    # Persistent refresh owns current-anchor geometry for previous live keys.
    # Reject here, before even gathering coordinates, rather than after the
    # closest-feature calculation. Native VBD still needs its DAT candidates.
    existing = T.alloc_var("int32", init=-1)
    if not cache_dat_geometry:
        if slots is not None:
            existing = find_slot(kind, left, right, world, slots.keys, slots.table)
        elif persistent is not None:
            existing = find_slot(
                kind,
                left,
                right,
                world,
                persistent[0],
                persistent[1],
                local_table,
                local_enabled,
            )
    if cache_dat_geometry or (existing < 0 and (kind == 0 or left < right)):
        emit_pair_geometry(
            state,
            kind,
            left,
            right,
            predict,
            world,
            slots,
            model,
            first,
            cache_dat_geometry,
            response_groups,
            persistent,
            local_table,
            local_enabled,
        )


@T.macro
def emit_pair_geometry(
    state,
    kind,
    left,
    right,
    predict,
    world,
    slots,
    model,
    first,
    cache_dat_geometry=True,
    response_groups=None,
    persistent=None,
    local_table=None,
    local_enabled=True,
):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    I, F, Q = state.integers, state.scalars, state.positions
    settings, count = state.settings, state.count
    cap = state.keys.shape[0]
    ids = T.alloc_local((4,), "int32")
    x = T.alloc_local((4, 3), "float32")
    lo = T.alloc_local((4, 3), "float32")
    hi = T.alloc_local((4, 3), "float32")
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.surface_tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.surface_edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.surface_edge_indices] + right * 4 + h + 2]
    ownership = T.alloc_local((2,), "int32")
    pair_ownership(I, ids, ownership)
    valid = T.alloc_var("int32", init=1 - ownership[0])
    if kind == 0:
        for h in T.unroll(1, 4):
            if ids[0] == ids[h]:
                valid = 0
    else:
        if left == right:
            valid = 0
        for a in T.unroll(2):
            for b in T.unroll(2):
                if ids[a] == ids[b + 2]:
                    valid = 0
    for h in T.unroll(4):
        for k in T.unroll(3):
            x[h, k] = Q[ids[h], k]
            future = T.if_then_else(
                predict != 0, F[I[Field.inertia] + ids[h] * 3 + k], x[h, k]
            )
            lo[h, k] = T.min(x[h, k], future)
            hi[h, k] = T.max(x[h, k], future)
    for k in T.unroll(3):
        if kind == 0:
            if (
                lo[0, k] > T.max(hi[1, k], T.max(hi[2, k], hi[3, k])) + settings[1]
                or hi[0, k] < T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - settings[1]
            ):
                valid = 0
        elif (
            T.min(lo[0, k], lo[1, k]) > T.max(hi[2, k], hi[3, k]) + settings[1]
            or T.max(hi[0, k], hi[1, k]) < T.min(lo[2, k], lo[3, k]) - settings[1]
        ):
            valid = 0
    if valid != 0:
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        pair_geometry(
            kind,
            x,
            weights,
            normal,
            distance,
        )
        if distance[0] < settings[1] or predict != 0:
            if cache_dat_geometry:
                row = T.alloc_var(
                    "int32", init=T.atomic_add(count[0], 1, return_prev=True)
                )
                if row < cap:
                    I[I[Field.dat_candidates] + row * 5] = kind
                    for h in T.unroll(4):
                        I[I[Field.dat_candidates] + row * 5 + h + 1] = ids[h]
                    prepared = T.alloc_local((10,), "float32")
                    reference_geometry(row, I, F, prepared)
                    for component in T.unroll(10):
                        state.dat_geometry[world, row, component] = prepared[component]
                else:
                    T.atomic_or(count[2], 1)
            existing = T.alloc_var("int32", init=-1)
            if cache_dat_geometry:
                if slots is not None:
                    existing = find_slot(
                        kind, left, right, world, slots.keys, slots.table
                    )
                elif persistent is not None:
                    existing = find_slot(
                        kind,
                        left,
                        right,
                        world,
                        persistent[0],
                        persistent[1],
                        local_table,
                        local_enabled,
                    )
            if (
                existing < 0
                and distance[0] > 1e-12 * F[I[Field.length_scale]]
                and (kind == 0 or left < right)
            ):
                contact = T.alloc_var("int32", init=0)
                if response_groups is not None:
                    contact = T.atomic_add(
                        response_groups[0][world, response_groups[0].shape[1] - 1],
                        1,
                        return_prev=True,
                    )
                else:
                    contact = T.atomic_add(count[1], 1, return_prev=True)
                if contact < cap:
                    pair = ContactPair(kind, left, right, ids, weights, normal)
                    if response_groups is not None:
                        canonical_feature_geometry(ids, x, weights, normal, distance)
                        stage_response(
                            pair,
                            distance[0],
                            contact,
                            world,
                            response_groups[0],
                            response_groups[1],
                            state.dat_geometry,
                        )
                    elif slots is None:
                        write_new_contact(state, pair, contact)
                    else:
                        write_slot_contact(
                            state, pair, contact, world, first, slots, model
                        )
                else:
                    T.atomic_or(count[2], 1)


@T.macro
def scan_geometry(
    batch,
    queue,
    sizes,
    kind,
    predict,
    tile,
    slots=None,
    model=None,
    first=0,
    jobs_limit=4,
    cache_dat_geometry=True,
    response_groups=None,
    persistent=None,
):
    worlds = sizes.shape[0]
    n, ni, nf = (
        batch.positions.shape[0] // worlds,
        batch.integers.shape[0] // worlds,
        batch.scalars.shape[0] // worlds,
    )
    cap, cache_cap = batch.keys.shape[0] // worlds, queue.shape[1]
    jobs = T.min(T.ceildiv(cap, tile), jobs_limit)
    with T.Kernel(jobs, worlds) as (bx, world):
        state = GeometryState(
            T.make_tensor(
                batch.integers.access_ptr("rw", offset=world * ni), (ni,), "int32"
            ),
            T.make_tensor(
                batch.scalars.access_ptr("rw", offset=world * nf), (nf,), "float32"
            ),
            T.make_tensor(
                batch.positions.access_ptr("rw", offset=world * n * 3),
                (n, 3),
                "float32",
            ),
            T.make_tensor(
                batch.count.access_ptr("rw", offset=world * 3), (3,), "int32"
            ),
            T.make_tensor(
                batch.keys.access_ptr("rw", offset=world * cap * 3), (cap, 3), "int32"
            ),
            T.make_tensor(
                batch.settings.access_ptr("rw", offset=world * 14), (14,), "float32"
            ),
            batch.dat_geometry,
        )
        total = T.alloc_var("int32", init=0)
        if kind < 0:
            total = sizes[world, 0] + sizes[world, 1]
        else:
            total = sizes[world, kind]
        for step in T.serial(T.ceildiv(total, jobs * tile)):
            for j in T.Parallel(tile):
                slot = (step * jobs + bx) * tile + j
                if slot < total:
                    pair_kind = T.alloc_var("int32", init=kind)
                    source = T.alloc_var("int32", init=0)
                    if kind < 0:
                        pair_kind = T.int32(slot >= sizes[world, 0])
                        source = T.if_then_else(
                            pair_kind == 0,
                            slot,
                            cache_cap - 1 - (slot - sizes[world, 0]),
                        )
                    else:
                        source = slot if kind == 0 else cache_cap - 1 - slot
                    emit_pair(
                        state,
                        pair_kind if kind < 0 else kind,
                        queue[world, source, 0],
                        queue[world, source, 1],
                        predict,
                        world,
                        slots,
                        model,
                        first,
                        cache_dat_geometry,
                        response_groups,
                        persistent,
                    )


def prediction_geometry_program(kind, tile=128):
    worlds, n, ni, nf, cap, cache_cap = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap", "cache_cap")
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllCount: T.Tensor((worlds, 3), "int32"),
        ArgAllKeys: T.Tensor((worlds, cap, 3), "int32"),
        ArgAllSettings: T.Tensor((worlds, 14), "float32"),
        predict: T.int32,
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        DATGeometry: T.Tensor((worlds, cap, 10), "float32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllCount = T.make_tensor(ArgAllCount.access_ptr("rw"), (worlds * 3,), "int32")
        AllKeys = T.make_tensor(ArgAllKeys.access_ptr("rw"), (worlds * cap, 3), "int32")
        AllSettings = T.make_tensor(
            ArgAllSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        batch = GeometryState(
            AllI, AllF, AllQ, AllCount, AllKeys, AllSettings, DATGeometry
        )
        scan_geometry(batch, Queue, Sizes, kind, predict, tile)

    return main


def slot_geometry_program(kind, tile=128, cache_dat_geometry=True):
    worlds, ni, nf, n, cap, cache_cap, hash_size, words = (
        T.dynamic(name)
        for name in (
            "worlds",
            "ni",
            "nf",
            "n",
            "cap",
            "cache_cap",
            "hash_size",
            "words",
        )
    )

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, n, 3), "float32"),
        AllCount: T.Tensor((worlds, 3), "int32"),
        AllKeys: T.Tensor((worlds, cap, 3), "int32"),
        AllSettings: T.Tensor((worlds, 14), "float32"),
        predict: T.int32,
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        SlotKeys: T.Tensor((worlds, 3, cap), "int32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        SlotData: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        SlotState: T.Tensor((worlds, 4, cap), "float32"),
        SlotSeen: T.Tensor((worlds, cap), "int32"),
        SlotControl: T.Tensor((worlds, 4), "int32"),
        SlotRows: T.Tensor((worlds, cap), "int32"),
        SlotBirths: T.Tensor((worlds, cap), "int32"),
        SlotTable: T.Tensor((worlds, hash_size), "int32"),
        SlotMask: T.Tensor((words, cap, worlds), "uint32"),
        SlotDegrees: T.Tensor((worlds, n + 1), "int32"),
        first: T.int32,
        DATGeometry: T.Tensor((worlds, cap, 10), "float32"),
        jobs_limit: T.int32,
    ):
        batch = GeometryState(
            T.make_tensor(AllI.access_ptr("rw"), (worlds * ni,), "int32"),
            T.make_tensor(AllF.access_ptr("rw"), (worlds * nf,), "float32"),
            T.make_tensor(AllQ.access_ptr("rw"), (worlds * n, 3), "float32"),
            T.make_tensor(AllCount.access_ptr("rw"), (worlds * 3,), "int32"),
            T.make_tensor(AllKeys.access_ptr("rw"), (worlds * cap, 3), "int32"),
            T.make_tensor(AllSettings.access_ptr("rw"), (worlds * 14,), "float32"),
            DATGeometry,
        )
        slots = ContactSlots(
            SlotKeys,
            SlotIds,
            SlotWeights,
            SlotData,
            SlotState,
            SlotSeen,
            SlotControl,
            SlotRows,
            SlotBirths,
            SlotTable,
            SlotMask,
            SlotDegrees,
        )
        model = ContactModel(
            T.make_tensor(AllI.access_ptr("rw"), (worlds, ni), "int32"),
            T.make_tensor(AllF.access_ptr("rw"), (worlds, nf), "float32"),
            T.make_tensor(AllSettings.access_ptr("r"), (worlds, 14), "float32"),
            words * 32,
            T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32"),
        )
        scan_geometry(
            batch,
            Queue,
            Sizes,
            kind,
            predict,
            tile,
            slots,
            model,
            first,
            jobs_limit,
            cache_dat_geometry,
        )

    return main
