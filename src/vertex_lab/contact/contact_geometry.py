# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Current and persistent contact geometry with stable-slot publication."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.common.arguments import arguments, local_arrays, view
from vertex_lab.common.fields import Field
from vertex_lab.common.types import (
    ContactModel,
    ContactPair,
    GeometryState,
)
from vertex_lab.contact.arguments import (
    ContactGeometry,
    GeometryBuffers,
    SlotBuffers,
    geometry_world,
    packet4,
)
from vertex_lab.contact.contact import mesh_ids
from vertex_lab.contact.contact_identity import (
    feature_ids,
    mesh_geometry,
    physical_mesh_geometry,
    stage_response,
)
from vertex_lab.contact.contact_slots import (
    EPISODE_THRESHOLD,
    publish_geometry,
    publish_primitive,
    release_response,
)
from vertex_lab.contact.primitive_geometry import (
    primitive_distance,
    primitive_ids,
    primitive_pair,
)
from vertex_lab.contact.shape_bounds import vertex_shape
from vertex_lab.model.body_math import pair_ownership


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
    ids = T.alloc_local((4,), "int32")
    weights = T.alloc_local((4,), "float32")
    for h in T.unroll(4):
        source = h
        ids[h] = pair.ids[source]
        weights[h] = pair.weights[source]
    if pair.points is not None:
        publish_primitive(
            world,
            ContactGeometry(ids, weights, pair.normal, pair.points),
            state.settings[0],
            slot,
            0,
            first,
            model,
            slots,
        )
    else:
        publish_geometry(
            world,
            ContactGeometry(ids, weights, pair.normal),
            state.settings[0],
            slot,
            0,
            first,
            model,
            slots,
        )


@T.macro
def publish_response(I, Geometry, Heads, batch, slots, model, w, row, first):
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
            packet4(packet[4 * part], Geometry[w, source, 4 * part])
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
def emit_pair(state, kind, left, right, world, response_groups):
    shape = T.alloc_var("bool", init=False)
    if state.pose is not None and kind == 0:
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
            state, 2, pair[0], pair[1], world, response_groups, primitive=True
        )
    elif kind == 0 or left < right:
        emit_pair_geometry(state, kind, left, right, world, response_groups)


@T.macro
def emit_pair_geometry(
    state, kind, left, right, world, response_groups, primitive=False
):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    I, F, Q = state.integers, state.scalars, state.positions
    settings, count = state.settings, state.count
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
            state,
            world,
            left,
            right,
            ContactGeometry(
                ids, weights, normal, points, distance, status, physical_key
            ),
        )
        valid = T.int32(status[0] == 1)
        if valid == 0:
            T.atomic_or(count[2], 32)
    else:
        x, lo, hi = local_arrays(3, (4, 3), "float32")
        mesh_ids(I, kind, left, right, ids)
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
                    0 != 0, F[I[Field.inertia] + ids[h] * 3 + k], x[h, k]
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
    if valid != 0:
        if distance[0] < settings[1] or 0 != 0:
            if distance[0] > 1e-12 * F[I[Field.length_scale]] and (
                primitive or kind == 0 or left < right
            ):
                pair = ContactPair(
                    kind,
                    left,
                    right,
                    ids if primitive else physical_ids,
                    weights,
                    normal,
                    points if primitive else None,
                )
                stage_response(
                    I,
                    pair,
                    physical_key,
                    distance[0],
                    world,
                    response_groups[0],
                    response_groups[1],
                    count,
                )


@T.macro
def scan_geometry(batch, queue, sizes, jobs_limit, response_groups):
    tile = 128
    worlds = sizes.shape[0]
    n, ni, nf = (
        batch.positions.shape[0] // worlds,
        batch.integers.shape[0] // worlds,
        batch.scalars.shape[0] // worlds,
    )
    cap, cache_cap = batch.keys.shape[0] // worlds, queue.shape[1]
    jobs = T.min(T.ceildiv(cap, tile), jobs_limit)
    with T.Kernel(jobs, worlds) as (bx, world):
        state = geometry_world(batch, world, (n, ni, nf, cap))
        total = T.alloc_var("int32", init=0)
        total = sizes[world, 0] + sizes[world, 1]
        for step in T.serial(T.ceildiv(total, jobs * tile)):
            for j in T.Parallel(tile):
                slot = (step * jobs + bx) * tile + j
                if slot < total:
                    pair_kind = T.alloc_var("int32", init=-1)
                    source = T.alloc_var("int32", init=0)
                    pair_kind = T.int32(slot >= sizes[world, 0])
                    source = T.if_then_else(
                        pair_kind == 0,
                        slot,
                        cache_cap - 1 - (slot - sizes[world, 0]),
                    )
                    emit_pair(
                        state,
                        pair_kind,
                        queue[world, source, 0],
                        queue[world, source, 1],
                        world,
                        response_groups,
                    )


@T.macro
def persistent_contact(
    Count, Previous, Geometry, Heads, batch, slots, model, w, row, primitive=False
):
    slot = Previous[w, row]
    key = T.alloc_local((2,), "int32")
    support = T.alloc_local((2,), "int32")
    support[0], support[1] = (
        T.reinterpret(slots.data[w, 3, slot], "int32"),
        T.reinterpret(slots.data[w, 4, slot], "int32"),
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
            batch,
            w,
            key[0] - shape,
            T.if_then_else(key[1] >= shape, key[1] - shape, -1),
            ContactGeometry(ids, weights, normal, points, distance, status, key),
            feature=ids,
        )
        if status[0] == 3:
            T.atomic_or(Count[w, 2], 32)
    else:
        mesh_geometry(
            batch.integers, batch.positions, key, ids, weights, normal, distance
        )
    if status[0] != 3 and (
        distance[0] < model.settings[w, 1]
        or slots.state[w, slot, 7] >= EPISODE_THRESHOLD
    ):
        if distance[0] < model.settings[w, 1]:
            slots.state[w, slot, 7] = 1.0
        if (
            (status[0] == 2)
            if primitive
            else (
                distance[0]
                <= 1e-12 * model.scalars[w, model.layout[Field.length_scale]]
            )
        ):
            key[0], key[1] = slots.keys[w, 0, slot], slots.keys[w, 1, slot]
            for h in T.unroll(4):
                ids[h] = slots.ids[w, h, slot]
                weights[h] = slots.weights[w, h, slot]
                if primitive:
                    for k in T.unroll(3):
                        points[h, k] = slots.data[w, 20 + 3 * h + k, slot]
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


@variants((False,), (True,))
def persistent_geometry_program(analytic=False):
    worlds, n, ni, nf, cap, size, words = T.dynamic("worlds n ni nf cap size words")

    dimensions = dict(
        worlds=worlds,
        n=n,
        ni=ni,
        nf=nf,
        cap=cap,
        contact_fields=T.dynamic("contact_fields"),
    )

    @T.prim_func
    def main():
        geometry_buffers = GeometryBuffers.declare(dimensions)
        slot_buffers = SlotBuffers.declare(
            dimensions,
            names={"keys": "SlotKeys"},
        )
        kernel_inputs = arguments(
            Geometry=T.Tensor((worlds, cap, T.dynamic("geometry_fields")), "float32"),
            Heads=T.Tensor((worlds, 4 * cap + 2), "int32"),
            first=T.int32,
            BodyPose=T.Tensor(
                (
                    T.dynamic("pose_worlds"),
                    T.dynamic("pose_bodies"),
                    T.dynamic("pose_fields"),
                ),
                "float32",
            ),
            BodyPrior=T.Tensor(
                (
                    T.dynamic("pose_worlds"),
                    T.dynamic("pose_bodies"),
                    T.dynamic("pose_fields"),
                ),
                "float32",
            ),
            jobs=T.int32,
        )
        layout = view(geometry_buffers.integers, (ni,), dtype="int32")
        with T.Kernel(kernel_inputs.jobs, worlds, threads=128) as (block, w):
            ii = view(geometry_buffers.integers, (ni,), offset=w * ni, dtype="int32")
            ff = view(geometry_buffers.scalars, (nf,), offset=w * nf, dtype="float32")
            qq = view(
                geometry_buffers.positions, (n, 3), offset=w * n * 3, dtype="float32"
            )
            cc = view(geometry_buffers.count, (3,), offset=w * 3, dtype="int32")
            kk = view(
                geometry_buffers.keys, (cap, 2), offset=w * cap * 2, dtype="int32"
            )
            ss = view(geometry_buffers.settings, (14,), offset=w * 14, dtype="float32")
            batch = GeometryState(
                ii,
                ff,
                qq,
                cc,
                kk,
                ss,
                kernel_inputs.Geometry,
                kernel_inputs.BodyPose if analytic else None,
            )
            slots = slot_buffers
            model = ContactModel(
                geometry_buffers.integers,
                geometry_buffers.scalars,
                geometry_buffers.settings,
                layout,
                kernel_inputs.BodyPrior if analytic else None,
            )
            for step in T.serial(
                T.ceildiv(slot_buffers.control[w, 1], kernel_inputs.jobs * 128)
            ):
                for lane in T.Parallel(128):
                    row = (step * kernel_inputs.jobs + block) * 128 + lane
                    if row < slot_buffers.control[w, 1]:
                        if (
                            analytic
                            and slot_buffers.keys[w, 0, slot_buffers.previous[w, row]]
                            >= ii[ii[Field.contact_features] + 2]
                        ):
                            persistent_contact(
                                geometry_buffers.count,
                                slot_buffers.previous,
                                kernel_inputs.Geometry,
                                kernel_inputs.Heads,
                                batch,
                                slots,
                                model,
                                w,
                                row,
                                primitive=True,
                            )
                        else:
                            persistent_contact(
                                geometry_buffers.count,
                                slot_buffers.previous,
                                kernel_inputs.Geometry,
                                kernel_inputs.Heads,
                                batch,
                                slots,
                                model,
                                w,
                                row,
                                primitive=False,
                            )

    return main
