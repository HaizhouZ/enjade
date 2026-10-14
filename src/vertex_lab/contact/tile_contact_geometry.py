# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Current and persistent contact geometry with stable-slot publication."""

import tilelang.language.common as T
from vertex_lab.model.tile_body_math import pair_ownership
from vertex_lab.common.fields import Field
from vertex_lab.solver.tile_runtime import pair_geometry
from vertex_lab.contact.tile_vbd_dat import reference_geometry
from vertex_lab.contact.tile_contact_slots import publish_geometry, publish_primitive, release_response
from vertex_lab.contact.tile_shape_bounds import vertex_shape
from vertex_lab.contact.tile_primitive_geometry import primitive_pair, primitive_ids, primitive_distance
from vertex_lab.contact.tile_contact_identity import stage_response
from vertex_lab.contact.tile_contact_identity import feature_ids, physical_mesh_geometry
from vertex_lab.common.tile_types import GeometryState, ContactPair
from vertex_lab.aot.kernel_api import (
    make_prediction_geometry as make_prediction_geometry,
)
from vertex_lab.contact.tile_contact_slots import EPISODE_THRESHOLD
from vertex_lab.contact.tile_contact_identity import mesh_geometry
from vertex_lab.common.tile_types import ContactSlots, ContactModel
from vertex_lab.aot.kernel_api import (
    make_persistent_geometry as make_persistent_geometry,
)


@T.macro
def write_slot_contact(
    state,
    pair,
    row,
    world,
    first,
    slots,
    model,
    matched_slot=None,
):
    slot = matched_slot
    slots.rows[world, row] = slot
    rekey = (
        slots.keys[world, 0, slot] != pair.left
        or slots.keys[world, 1, slot] != pair.right
    )
    slots.seen[world, slot] = T.if_then_else(
        rekey, -slots.control[world, 0], slots.control[world, 0]
    )
    if rekey:
        # Both representations refer to the same geometric carrier. Its
        # first side fixes orientation even when a closest endpoint changes.
        edge_base = state.integers[state.integers[Field.contact_features]]
        shape_base = state.integers[state.integers[Field.contact_features] + 2]
        carrier = T.reinterpret(slots.data[world, 3, slot], "int32")
        if carrier < shape_base:
            left0 = T.alloc_var("int32", init=carrier)
            left1 = T.alloc_var("int32", init=-1)
            if carrier >= edge_base:
                left0 = state.integers[
                    state.integers[Field.surface_edge_indices]
                    + 4 * (carrier - edge_base)
                    + 2
                ]
                left1 = state.integers[
                    state.integers[Field.surface_edge_indices]
                    + 4 * (carrier - edge_base)
                    + 3
                ]
            old_left = (
                slots.ids[world, 0, slot] == left0 or slots.ids[world, 0, slot] == left1
            )
            new_left = pair.ids[0] == left0 or pair.ids[0] == left1
            if old_left != new_left:
                for k in T.unroll(3):
                    slots.state[world, slot, k] = -slots.state[world, slot, k]
                    slots.state[world, slot, 4 + k] = -slots.state[world, slot, 4 + k]
        slots.keys[world, 0, slot], slots.keys[world, 1, slot] = pair.left, pair.right
        for h in T.unroll(4):
            slots.ids[world, h, slot] = pair.ids[h]
        T.atomic_or(slots.control[world, 3], 1)
        if model.response is None:
            if model.integers[world, Field.color_count] > 1:
                for word in T.serial(T.ceildiv(model.colors, 32)):
                    mask = T.alloc_var("uint32", init=0)
                    for h in T.unroll(4):
                        vertex = pair.ids[h]
                        if vertex >= 0:
                            color = model.integers[
                                world, model.layout[Field.particle_colors] + vertex
                            ]
                            if color // 32 == word:
                                mask = mask | T.uint32(1) << color % 32
                    slots.mask[word, slot, world] = mask
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    for h in T.unroll(4):
        source = h
        ids[h] = pair.ids[source]
        weights[h] = pair.weights[source]
    if pair.points is not None:
        publish_primitive(
            world,
            pair.normal,
            ids,
            weights,
            state.settings[0],
            pair.points,
            slot,
            0,
            first,
            model,
            slots,
        )
    else:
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


@T.macro
def publish_response(
    I,
    F,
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
):
    cap = Geometry.shape[1]
    source = Heads[w, 3 * cap + row]
    a, b = Heads[w, 2 * source], Heads[w, 2 * source + 1]
    matched = Heads[w, 2 * cap + source]
    if matched < 0:
        birth = T.atomic_add(slots.control[w, 2], 1, return_prev=True)
        slots.births[w, birth] = row
        slots.rows[w, row] = -2 - source
        T.atomic_or(slots.control[w, 3], 1)
    else:
        ids = T.alloc_local((4,), "int32")
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        packet = T.alloc_local((8,), "float32")
        for part in T.unroll(2):
            T.evaluate(
                T.call_extern(
                    "void",
                    "contact_load4",
                    T.address_of(packet[4 * part]),
                    T.address_of(Geometry[w, source, 4 * part]),
                )
            )
        feature_ids(I, a, b, ids, analytic=model.prior is not None)
        for h in T.unroll(4):
            weights[h] = packet[h]
        for k in T.unroll(3):
            normal[k] = packet[4 + k]
        if model.prior is not None and a >= I[I[Field.contact_features] + 2]:
            points = T.alloc_local((4, 3), "float32")
            for h in T.unroll(4):
                for k in T.unroll(3):
                    points[h, k] = Geometry[w, source, 10 + 3 * h + k]
            pair = ContactPair(2, a, b, ids, weights, normal, points)
            write_slot_contact(
                batch, pair, row, w, first, slots, model, matched_slot=matched
            )
        else:
            pair = ContactPair(0, a, b, ids, weights, normal)
            write_slot_contact(
                batch, pair, row, w, first, slots, model, matched_slot=matched
            )

        release_response(Heads, Geometry, w, source)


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
):
    shape = T.alloc_var("bool", init=False)
    if state.pose is not None and response_groups is not None and kind == 0:
        sa = vertex_shape(state.integers, left)
        sb = vertex_shape(
            state.integers,
            state.integers[state.integers[Field.surface_tri_indices] + 3 * right],
        )
        shape = sa >= 0 or sb >= 0
    if state.pose is not None and shape:
        pair = T.alloc_local((2,), "int32")
        primitive_pair(state.integers, left, right, pair, canonical=True)
        emit_pair_geometry(
            state,
            2,
            pair[0],
            pair[1],
            predict,
            world,
            slots,
            model,
            first,
            cache_dat_geometry,
            response_groups,
            primitive=True,
        )
    elif cache_dat_geometry or kind == 0 or left < right:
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
    primitive=False,
):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    I, F, Q = state.integers, state.scalars, state.positions
    settings, count = state.settings, state.count
    cap = state.keys.shape[0]
    physical_key = T.alloc_local((2,), "int32")
    physical_ids = T.alloc_local((4,), "int32")
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    normal = T.alloc_local((3,), "float32")
    distance = T.alloc_local((1,), "float32")
    valid = T.alloc_var("int32", init=1)
    points = T.alloc_local((4, 3), "float32")
    if primitive:
        status = T.alloc_local((1,), "int32")
        primitive_ids(I, left, right, ids)
        primitive_distance(
            I,
            F,
            Q,
            state.pose,
            world,
            left,
            right,
            weights,
            normal,
            distance,
            points,
            status,
            key=physical_key,
            ids=ids,
        )
        valid = T.int32(status[0] == 1)
        if valid == 0:
            T.atomic_or(count[2], 32)
    else:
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
        if kind == 1:
            for side in T.unroll(2):
                aa, bb = ids[2 * side], ids[2 * side + 1]
                saved = T.alloc_var("int32", init=T.min(aa, bb))
                ids[2 * side + 1] = T.max(aa, bb)
                ids[2 * side] = saved
        ownership = T.alloc_local((2,), "int32")
        pair_ownership(I, ids, ownership)
        valid = 1 - ownership[0]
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
                    or hi[0, k]
                    < T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - settings[1]
                ):
                    valid = 0
            elif (
                T.min(lo[0, k], lo[1, k]) > T.max(hi[2, k], hi[3, k]) + settings[1]
                or T.max(hi[0, k], hi[1, k]) < T.min(lo[2, k], lo[3, k]) - settings[1]
            ):
                valid = 0
        if valid != 0:
            if response_groups is not None:
                physical_mesh_geometry(
                    I,
                    Q,
                    kind,
                    left,
                    right,
                    x,
                    ids,
                    physical_key,
                    physical_ids,
                    weights,
                    normal,
                    distance,
                )
            else:
                pair_geometry(kind, x, weights, normal, distance)
    if valid != 0:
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
            if (
                response_groups is not None
                and distance[0] > 1e-12 * F[I[Field.length_scale]]
                and (primitive or kind == 0 or left < right)
            ):
                pair = ContactPair(
                    kind, left, right, ids if primitive else physical_ids,
                    weights, normal, points if primitive else None,
                )
                stage_response(
                    I, pair, physical_key, distance[0], world,
                    response_groups[0], response_groups[1], count,
                )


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
                batch.keys.access_ptr("rw", offset=world * cap * 2), (cap, 2), "int32"
            ),
            T.make_tensor(
                batch.settings.access_ptr("rw", offset=world * 14), (14,), "float32"
            ),
            batch.dat_geometry,
            batch.pose,
            batch.motion,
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
        ArgAllKeys: T.Tensor((worlds, cap, 2), "int32"),
        ArgAllSettings: T.Tensor((worlds, 14), "float32"),
        predict: T.int32,
        Queue: T.Tensor((worlds, cache_cap, 2), "int32"),
        Sizes: T.Tensor((worlds, 2), "int32"),
        DATGeometry: T.Tensor((worlds, cap, T.dynamic("geometry_fields")), "float32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllCount = T.make_tensor(ArgAllCount.access_ptr("rw"), (worlds * 3,), "int32")
        AllKeys = T.make_tensor(ArgAllKeys.access_ptr("rw"), (worlds * cap, 2), "int32")
        AllSettings = T.make_tensor(
            ArgAllSettings.access_ptr("rw"), (worlds * 14,), "float32"
        )
        batch = GeometryState(
            AllI, AllF, AllQ, AllCount, AllKeys, AllSettings, DATGeometry
        )
        scan_geometry(batch, Queue, Sizes, kind, predict, tile)

    return main


@T.macro
def persistent_contact(
    F,
    Q,
    Count,
    Settings,
    SlotKeys,
    Ids,
    Weights,
    Data,
    Previous,
    Geometry,
    Heads,
    batch,
    slots,
    model,
    layout,
    n,
    cap,
    w,
    row,
    first,
    primitive=False,
):
    slot = Previous[w, row]
    key = T.alloc_local((2,), "int32")
    support = T.alloc_local((2,), "int32")
    support[0], support[1] = (
        T.reinterpret(Data[w, 3, slot], "int32"),
        T.reinterpret(Data[w, 4, slot], "int32"),
    )
    key[0], key[1] = support[0], support[1]
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    normal = T.alloc_local((3,), "float32")
    distance = T.alloc_local((1,), "float32")
    points = T.alloc_local((4, 3), "float32")
    status = T.alloc_local((1,), "int32")
    status[0] = 1
    meta = batch.integers[Field.contact_features]
    shape = batch.integers[meta + 2]
    if primitive:
        feature_ids(batch.integers, key[0], key[1], ids, analytic=True)
        primitive_distance(
            batch.integers,
            batch.scalars,
            batch.positions,
            batch.pose,
            w,
            key[0] - shape,
            T.if_then_else(key[1] >= shape, key[1] - shape, -1),
            weights,
            normal,
            distance,
            points,
            status,
            feature=ids,
            key=key,
            ids=ids,
        )
        if status[0] == 3:
            T.atomic_or(Count[w, 2], 32)
    else:
        mesh_geometry(
            batch.integers, batch.positions, key, ids, weights, normal, distance
        )
    if status[0] != 3 and (
        distance[0] < Settings[w, 1] or slots.state[w, slot, 7] >= EPISODE_THRESHOLD
    ):
        if distance[0] < Settings[w, 1]:
            slots.state[w, slot, 7] = 1.0
        if (
            (status[0] == 2)
            if primitive
            else (distance[0] <= 1e-12 * F[w, layout[Field.length_scale]])
        ):
            key[0], key[1] = SlotKeys[w, 0, slot], SlotKeys[w, 1, slot]
            for h in T.unroll(4):
                ids[h] = Ids[w, h, slot]
                weights[h] = Weights[w, h, slot]
                if primitive:
                    for k in T.unroll(3):
                        points[h, k] = Data[w, 20 + 3 * h + k, slot]
            for k in T.unroll(3):
                normal[k] = slots.state[w, slot, 4 + k]
        pair = ContactPair(
            2 if primitive else 0,
            key[0],
            key[1],
            ids,
            weights,
            normal,
            points if primitive else None,
        )
        stage_response(
            batch.integers,
            pair,
            key,
            distance[0],
            w,
            Heads,
            Geometry,
            batch.count,
            known_slot=slot,
            support_given=support,
            slots=slots,
        )


def persistent_geometry_program(analytic=False):
    worlds, n, ni, nf, cap, size, words = (
        T.dynamic(name) for name in ("worlds", "n", "ni", "nf", "cap", "size", "words")
    )

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Count: T.Tensor((worlds, 3), "int32"),
        Keys: T.Tensor((worlds, cap, 2), "int32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        SlotKeys: T.Tensor((worlds, 2, cap), "int32"),
        Ids: T.Tensor((worlds, 4, cap), "int32"),
        Weights: T.Tensor((worlds, 4, cap), "float32"),
        Data: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        State: T.Tensor((worlds, cap, 8), "float32"),
        Seen: T.Tensor((worlds, cap), "int32"),
        Control: T.Tensor((worlds, 4), "int32"),
        Rows: T.Tensor((worlds, cap), "int32"),
        Births: T.Tensor((worlds, cap), "int32"),
        Mask: T.Tensor((words, cap, worlds), "uint32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Previous: T.Tensor((worlds, cap), "int32"),
        Geometry: T.Tensor((worlds, cap, T.dynamic("geometry_fields")), "float32"),
        Heads: T.Tensor((worlds, 4 * cap + 2), "int32"),
        first: T.int32,
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        BodyPrior: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        jobs: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs, worlds, threads=128) as (block, w):
            ii = T.make_tensor(I.access_ptr("rw", offset=w * ni), (ni,), "int32")
            ff = T.make_tensor(F.access_ptr("rw", offset=w * nf), (nf,), "float32")
            qq = T.make_tensor(Q.access_ptr("rw", offset=w * n * 3), (n, 3), "float32")
            cc = T.make_tensor(Count.access_ptr("rw", offset=w * 3), (3,), "int32")
            kk = T.make_tensor(
                Keys.access_ptr("rw", offset=w * cap * 2), (cap, 2), "int32"
            )
            ss = T.make_tensor(
                Settings.access_ptr("rw", offset=w * 14), (14,), "float32"
            )
            batch = GeometryState(
                ii, ff, qq, cc, kk, ss, Geometry, BodyPose if analytic else None
            )
            slots = ContactSlots(
                SlotKeys,
                Ids,
                Weights,
                Data,
                State,
                Seen,
                Control,
                Rows,
                Births,
                Mask,
                Degrees,
            )
            model = ContactModel(
                I, F, Settings, words * 32, layout, BodyPrior if analytic else None
            )
            for step in T.serial(T.ceildiv(Control[w, 1], jobs * 128)):
                for lane in T.Parallel(128):
                    row = (step * jobs + block) * 128 + lane
                    if row < Control[w, 1]:
                        if (
                            analytic
                            and SlotKeys[w, 0, Previous[w, row]]
                            >= ii[ii[Field.contact_features] + 2]
                        ):
                            persistent_contact(
                                F,
                                Q,
                                Count,
                                Settings,
                                SlotKeys,
                                Ids,
                                Weights,
                                Data,
                                Previous,
                                Geometry,
                                Heads,
                                batch,
                                slots,
                                model,
                                layout,
                                n,
                                cap,
                                w,
                                row,
                                first,
                                primitive=True,
                            )
                        else:
                            persistent_contact(
                                F,
                                Q,
                                Count,
                                Settings,
                                SlotKeys,
                                Ids,
                                Weights,
                                Data,
                                Previous,
                                Geometry,
                                Heads,
                                batch,
                                slots,
                                model,
                                layout,
                                n,
                                cap,
                                w,
                                row,
                                first,
                                primitive=False,
                            )

    return main
