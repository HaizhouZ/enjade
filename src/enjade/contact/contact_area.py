# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# ruff: noqa: E741
"""ContactAlgo ownership, identity, geometry, slots and response publication."""
from __future__ import annotations


import cutlass
from cutlass import cute
from enjade.contact.views import contact_layout, element_ptr
from enjade.aot.declarations import batched_kernel, kernel_launcher, kernel_exports, tensor_arguments, variants
from enjade.common.fields import Field
from enjade.common.views import leading_slice, local_arrays, view
from enjade.contact.geometry import pair_geometry, mesh_witness, plane_witness
from enjade.contact.views import (
    _feature_ids, _reduce_key, _geometry_support, _primitive_distance, _prepare_mesh,
    ContactGeometryData,
    ContactPairData,
    copy_packet,
)
from enjade.common.math import cross, dot, sym_index
from enjade.contact.response import mesh_soft_contact_width, projected_force, warmstart_force, contact_frame
from enjade.model.body_math import pose_matrix, relative_position
from enjade.contact import response as contact_response
from enjade.contact.response import affine_point_jacobian, _mpm_compliance, rigid_jacobian, diagonal_compliance


EPISODE_DECAY = 0.9
MPM_FIELDS = ("arg_mpm_mapped", "arg_mpm_weights", "arg_mpm_grid_ids", "arg_mpm_layout")

from typing import Optional

@cute.jit
def _normal_compliance(world, ids, weights, normal, points, material, dofs, arg_assembly_data_bulk_diagonal: cute.Tensor, arg_body_basis: Optional[cute.Tensor], arg_body_trial: Optional[cute.Tensor], arg_integration_integers: cute.Tensor, arg_integration_trial: cute.Tensor):
    soft = (
        cutlass.Int32(arg_integration_integers[world, Field.soft_vertex_count])
        if dofs else cute.size(arg_integration_trial, mode=[1])
    )
    bases, = local_arrays(1, (4,), cutlass.Int32)
    jac = cute.make_rmem_tensor(cute.make_layout((4, max(3, dofs))), cutlass.Float32)
    widths, = local_arrays(1, (4,), cutlass.Int32)
    for c in cutlass.range_constexpr(4):
        bases[c] = -1
        widths[c] = 3
        for j in cutlass.range(max(3, dofs), unroll_full=True):
            jac[c, j] = 0.0
        if ids[c] >= 0:
            if ids[c] < soft:
                bases[c] = 3 * ids[c]
                for j in cutlass.range_constexpr(3):
                    jac[c, j] = weights[c] * normal[j]
            elif cutlass.const_expr(dofs):
                body = cutlass.Int32(arg_integration_integers[
                    world, cutlass.Int32(arg_integration_integers[world, Field.vertex_body]) + ids[c]
                ])
                bases[c] = 3 * soft + dofs * body
                widths[c] = dofs
                if cutlass.const_expr(dofs == 6):
                    assert arg_body_trial is not None
                    rigid_jacobian(jac, c, points, c, weights[c], normal, arg_body_trial, world, body)
                else:
                    assert arg_body_basis is not None
                    for j in cutlass.range(12, unroll_full=True):
                        coefficient = cutlass.Float32(0.0)
                        for k in cutlass.range_constexpr(3):
                            value = affine_point_jacobian(arg_body_basis, world, body, leading_slice(material, c), k, j)
                            coefficient += normal[k] * value
                        jac[c, j] = weights[c] * coefficient
    return diagonal_compliance(world, arg_assembly_data_bulk_diagonal, bases, widths, jac, 4, max(3, dofs))


@cute.jit
def _key_hash(a, b, *, arg_history_response_geometry: cute.Tensor):
    size = cute.size(arg_history_response_geometry, mode=[1])
    value = cutlass.Uint32(cutlass.Uint32(a) * cutlass.Uint32(73856093) ^ cutlass.Uint32(b) * cutlass.Uint32(19349663))
    value = value ^ (value >> 16)
    value *= cutlass.Uint32(2246822507)
    value = value ^ (value >> 13)
    # Widen before modulo: the runtime UInt32 remainder can lower as signed.
    # A high-bit hash must stay nonnegative, including non-power-of-two tables.
    return cutlass.Int32(cutlass.Int64(value) % cutlass.Int64(size))


@cute.jit
def _contact_radius(pair, w, settings, integers, scalars, publish: cutlass.Constexpr = False):
    radius = cutlass.Float32(settings[w, 0])
    if cutlass.const_expr(publish and contact_response.CLOTH_FB):
        radius = cutlass.Float32(0.)
        for h in cutlass.range_constexpr(4):
            if pair.ids[h] >= 0 and pair.ids[h] < integers[w, Field.soft_vertex_count] and pair.weights[h] != 0.:
                radius = cutlass.Float32(0.0005)
    base = integers[w, Field.collision_thickness]
    for corner in cutlass.range_constexpr(4):
        vertex = pair.ids[corner]
        if vertex >= 0:
            radius += abs(pair.weights[corner]) * cutlass.Float32(scalars[w, base + vertex])
    return radius


@cute.jit
def _carrier_ptr(geometry, w, index):
    # Packet words 8 and 9 form a single atomic support key.
    return cute.recast_ptr(element_ptr(geometry, w, index, 8), dtype=cutlass.Uint64)


@cute.jit
def _stage_response(pair, key, distance, w, first: cutlass.Int32, known_slot=None, support_given=None, *, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    # Birth/step entry require physical-radius admission. Once admitted,
    # retain the row for this timestep; complementarity owns unloading.
    radius = _contact_radius(pair, w, arg_integration_settings, arg_integration_integers, arg_integration_scalars)
    admitted = distance <= radius
    if cutlass.const_expr(known_slot is not None):
        assert known_slot is not None
        admitted = admitted or first == 0
    # A negative membership reserves clearance for a dependent sample
    # without duplicating the current proxy's compliant response.
    mask = arg_integration_integers[w, Field.collision_vertex_mask]
    if mask != 0:
        for j in cutlass.range_constexpr(4):
            vertex = pair.ids[j]
            if vertex >= 0 and vertex < arg_integration_integers[w, Field.soft_vertex_count]:
                admitted = admitted and arg_integration_integers[w, mask + vertex] > 0
    # Zero-width contacts have only the unilateral DAT constraint.
    if admitted and radius > 0:
        _stage_active_response(pair, key, distance, w, known_slot, support_given, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_status=arg_integration_status)


@cute.jit
def _stage_active_response(pair, key, distance, w, known_slot=None, support_given=None, *, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor):
    from enjade.aot.backend import atomic_cas
    from enjade.common.views import leading_slice

    Heads, Geometry = arg_history_response_heads, arg_history_response_geometry
    Count = leading_slice(arg_integration_status, w)
    support, = local_arrays(1, (2,), cutlass.Int32)
    if cutlass.const_expr(support_given is None):
        _geometry_support(w, pair.kind, pair.left, pair.right, support, source_integers=arg_integration_integers)
    else:
        assert support_given is not None
        support[0], support[1] = support_given[0], support_given[1]
    cap = cute.size(Geometry, mode=[1])
    table = view(Heads, (2 * cap + 1,), offset=w * cute.size(Heads, mode=[1]), dtype=cutlass.Uint64)
    empty = (cutlass.Int64(-1)).bitcast(cutlass.Uint64)
    token = cutlass.Uint64(cutlass.Uint32(key[0])) | (cutlass.Uint64(cutlass.Uint32(key[1])) << 32)
    index = cutlass.Int32(_key_hash(key[0], key[1], arg_history_response_geometry=arg_history_response_geometry))
    found = cutlass.Boolean(False)
    inserted = cutlass.Boolean(False)
    attempts = cutlass.Int32(0)
    while not found and attempts < cap:
        prior = atomic_cas(element_ptr(table, index), empty, token)
        if prior == empty or prior == token:
            found = True
            inserted = prior == empty
        else:
            index = (index + 1) % cap
            attempts += 1
    if not found:
        cute.arch.atomic_or(element_ptr(Count, 2), cutlass.Int32(1))
    else:
        if cutlass.const_expr(known_slot is not None):
            assert known_slot is not None
            own = known_slot
            current = cutlass.Int32(atomic_cas(element_ptr(Heads, w, 2 * cap + index), -1, own))
            done = cutlass.Boolean(current == -1 or current == own)
            while not done:
                ka, kb = arg_history_keys[w, 0, current], arg_history_keys[w, 1, current]
                ua, ub = arg_history_keys[w, 0, own], arg_history_keys[w, 1, own]
                old_same = ka == key[0] and kb == key[1]
                own_same = ua == key[0] and ub == key[1]
                oa = arg_history_data[w, 3, current].bitcast(cutlass.Int32)
                ob = arg_history_data[w, 4, current].bitcast(cutlass.Int32)
                sa, sb = support[0], support[1]
                # Prefer the original feature, then the lowest carrier and feature keys.
                earlier_key = ua < ka or (ua == ka and ub < kb)
                before = sa < oa or (sa == oa and (sb < ob or (sb == ob and earlier_key)))
                if (own_same and not old_same) or (own_same == old_same and before):
                    observed = atomic_cas(element_ptr(Heads, w, 2 * cap + index), current, own)
                    done = observed == current
                    current = observed
                else:
                    done = True
        else:
            support_token = (cutlass.Uint64(cutlass.Uint32(support[0])) << 32) | cutlass.Uint64(
                cutlass.Uint32(support[1])
            )
            cute.arch.atomic_min(_carrier_ptr(Geometry, w, index), support_token)
        if inserted:
            output = cute.arch.atomic_add(element_ptr(Heads, w, 4 * cap), cutlass.Int32(1))
            Heads[w, 3 * cap + output] = index
            packet, = local_arrays(1, (8,), cutlass.Float32)
            for h in cutlass.range_constexpr(4):
                packet[h] = pair.weights[h]
            for k in cutlass.range_constexpr(3):
                packet[4 + k] = pair.normal[k]
            packet[7] = distance
            copy_packet(element_ptr(Geometry, w, index, 0), packet.iterator)
            if cutlass.const_expr(pair.points is not None):
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        Geometry[w, index, 10 + 3 * h + k] = pair.points[h, k]


@cute.jit
def _emit_pair(kind, left, right, world, analytic, mesh_support, extended, first: cutlass.Int32, *, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    from enjade.contact.geometry import primitive_pair
    from enjade.contact.geometry import vertex_shape

    I = leading_slice(arg_integration_integers, world)
    shape = cutlass.Boolean(False)
    if analytic and kind == 0:
        sa = vertex_shape(I, left)
        sb = vertex_shape(I, I[cutlass.Int32(I[Field.surface_tri_indices]) + 3 * right])
        shape = sa >= 0 or sb >= 0
    if analytic and shape:
        pair, = local_arrays(1, (2,), cutlass.Int32)
        primitive_pair(I, left, right, pair, canonical=True)
        # Persistent geometry runs first at this same anchor. A pair of
        # primitives has a unique carrier and cannot change feature. Reuse
        # only a successfully separated pair, falling back on a hash miss,
        # a different carrier, an overlap or any mixed mesh pair.
        reuse = cutlass.Boolean(False)
        if pair[1] >= 0:
            base = I[I[Field.contact_features] + 2]
            a, b = base + pair[0], base + pair[1]
            cap = cute.size(arg_history_response_geometry, mode=[1])
            at = _key_hash(a, b, arg_history_response_geometry=arg_history_response_geometry)
            heads = arg_history_response_heads
            if heads[world, 2 * cap + at] >= 0:
                reuse = (heads[world, 2 * at] == a and heads[world, 2 * at + 1] == b
                         and arg_history_response_geometry[world, at, 7] > 0)
        if not reuse:
            _emit_pair_geometry(2, pair[0], pair[1], world, first, primitive=True, mesh_support=mesh_support, extended=extended, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)
    elif kind == 0 or left < right:
        _emit_pair_geometry(kind, left, right, world, first, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)


def _pair_workspace(key, kind, left, right, primitive):
    """Allocate one witness record for narrow phase and history admission."""
    ids, = local_arrays(1, (4,), cutlass.Int32)
    weights, = local_arrays(1, (4,))
    normal, = local_arrays(1)
    distance, = local_arrays(1, (1,))
    status, = local_arrays(1, (1,), cutlass.Int32)
    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32) if primitive else None
    return ContactPairData(ids, weights, normal, points, distance, status, key,
                           kind=kind, left=left, right=right)


@cute.jit
def _emit_pair_geometry(kind, left, right, world, first: cutlass.Int32, primitive: cutlass.Constexpr = False, *, mesh_support=False, extended=False, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    from enjade.contact.geometry import primitive_ids

    I = leading_slice(arg_integration_integers, world)
    F = leading_slice(arg_integration_scalars, world)
    settings = leading_slice(arg_integration_settings, world)
    count = leading_slice(arg_integration_status, world)
    physical_key, = local_arrays(1, (2,), cutlass.Int32)
    pair = _pair_workspace(physical_key, kind, left, right, primitive)
    ids, distance, status = pair.ids, pair.distance, pair.status
    valid = cutlass.Boolean(True)
    if cutlass.const_expr(primitive):
        primitive_ids(I, left, right, ids)
        _primitive_distance(world, left, right, pair, mesh_support=mesh_support, extended=extended, source_integers=arg_integration_integers,
                            source_scalars=arg_integration_scalars, source_positions=arg_integration_positions,
                            source_pose=arg_body_anchor)
        valid = status[0] == 1
        if not valid:
            cute.arch.atomic_or(element_ptr(count, 2), cutlass.Int32(32))
    else:
        x, = local_arrays(1, (4, 3))
        valid, _ = _prepare_mesh(I, F, leading_slice(arg_integration_positions, world),
                                    kind, left, right, ids, x, settings[1])
        if valid:
            # Keep the source order until the nearest features have been identified.
            meta = I[Field.contact_features]
            physical_key[0] = ids[0] if kind == 0 else I[meta] + left
            physical_key[1] = I[meta + 1] + right if kind == 0 else I[meta] + right
            _resolve_mesh_pair(world, kind, x, physical_key, ids, pair.weights, pair.normal, distance,
                               arg_integration_integers, arg_integration_positions)
    if valid:
        if distance[0] < settings[1] and distance[0] > 1e-12 * F[I[Field.length_scale]]:
            _stage_response(pair, physical_key, distance[0], world, first, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)


@cute.jit
def _match_slot(world, row, slot, a, b, ids, I, rows, seen, keys, data, state, previous_ids, control):
    rows[world, row] = slot
    rekey = keys[world, 0, slot] != a or keys[world, 1, slot] != b
    epoch = control[world, 0]
    seen[world, slot] = -epoch if rekey else epoch
    if rekey:
        # The carrier fixes orientation even if the closest endpoint changes.
        features = I[Field.contact_features]
        carrier = data[world, 3, slot].bitcast(cutlass.Int32)
        if carrier < I[features + 2]:
            left0, left1 = carrier, cutlass.Int32(-1)
            if carrier >= I[features]:
                edge = I[Field.surface_edge_indices] + 4 * (carrier - I[features])
                left0, left1 = I[edge + 2], I[edge + 3]
            old = previous_ids[world, 0, slot]
            old_left = old == left0 or old == left1
            new_left = ids[0] == left0 or ids[0] == left1
            if old_left != new_left:
                for k in cutlass.range_constexpr(3):
                    state[world, slot, k] = -state[world, slot, k]
                    state[world, slot, 4 + k] = -state[world, slot, 4 + k]
        keys[world, 0, slot], keys[world, 1, slot] = a, b
        for h in cutlass.range_constexpr(4):
            previous_ids[world, h, slot] = ids[h]
        cute.arch.atomic_or(element_ptr(control, world, 3), cutlass.Int32(1))


@cute.jit
def _publish_response(w, row, analytic, first: cutlass.Int32, allocation=None, *, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor):

    Geometry, Heads = arg_history_response_geometry, arg_history_response_heads
    I = leading_slice(arg_integration_integers, w)
    cap = cute.size(Geometry, mode=[1])
    if cutlass.const_expr(allocation is None):
        source = Heads[w, 3 * cap + row]
        matched = Heads[w, 2 * cap + source]
    else:
        source, matched = allocation
        arg_history_data[w, 3, matched] = Geometry[w, source, 9]
        arg_history_data[w, 4, matched] = Geometry[w, source, 8]
    if matched < 0:
        birth = cute.arch.atomic_add(element_ptr(arg_history_control, w, 2), cutlass.Int32(1))
        arg_history_births[w, birth] = row
        arg_history_rows[w, row] = -2 - source
        cute.arch.atomic_or(element_ptr(arg_history_control, w, 3), cutlass.Int32(1))
    else:
        a, b = Heads[w, 2 * source], Heads[w, 2 * source + 1]
        ids, = local_arrays(1, (4,), cutlass.Int32)
        weights, = local_arrays(1, (4,))
        normal, = local_arrays(1)
        _feature_ids(w, a, b, ids, analytic=analytic, source_integers=arg_integration_integers)
        for h in cutlass.range_constexpr(4):
            weights[h] = Geometry[w, source, h]
        for k in cutlass.range_constexpr(3):
            normal[k] = Geometry[w, source, 4 + k]
        if cutlass.const_expr(allocation is None):
            _match_slot(w, row, matched, a, b, ids, I, arg_history_rows, arg_history_seen, arg_history_keys,
                        arg_history_data, arg_history_state, arg_history_ids, arg_history_control)
        born = 0 if cutlass.const_expr(allocation is None) else 1
        if (a >= I[I[Field.contact_features] + 2] if cutlass.const_expr(analytic) else False):
            if cutlass.const_expr(analytic):
                points, = local_arrays(1, (4, 3))
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        points[h, k] = Geometry[w, source, 10 + 3 * h + k]
                pair = ContactGeometryData(ids, weights, normal, points)
                _publish_geometry(w, pair, matched, born, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings)
        else:
            pair = ContactGeometryData(ids, weights, normal)
            _publish_geometry(w, pair, matched, born, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings)
        _release_response(w, source, arg_history_response_geometry=Geometry, arg_history_response_heads=Heads)


@cute.jit
def _finish_point(world, row, q_world, positions=None, analytic=False, *, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor):
    Q = arg_integration_trial if positions is None else positions
    Counts = arg_integration_status
    Settings = arg_integration_settings
    Ids, Weights = arg_history_ids, arg_history_weights
    Data, State = arg_history_data, arg_history_state
    Rows, Previous = arg_history_rows, arg_history_previous
    pose = arg_trial_pose if analytic else None
    slot = cutlass.Int32(Rows[world, row])
    if slot >= 0:
        Previous[world, row] = slot
        history_packet, = local_arrays(1, (8,), cutlass.Float32)
        copy_packet(history_packet.iterator, element_ptr(State, world, slot, 0))
        x, normal, lam, force = local_arrays(4, (3,), cutlass.Float32)
        if cutlass.const_expr(pose is not None):
            assert pose is not None
            point_positions = view(
                Q, (cute.size(Q, mode=[1]), 3), offset=q_world * cute.size(Q, mode=[1]) * 3, dtype=cutlass.Float32
            )
            relative_position(Data, pose, point_positions, Ids, Weights, world, slot, x)
        else:
            for k in cutlass.range_constexpr(3):
                x[k] = 0.0
            for corner in cutlass.range_constexpr(4):
                v = cutlass.Int32(Ids[world, corner, slot])
                if v >= 0:
                    for k in cutlass.range_constexpr(3):
                        x[k] += cutlass.Float32(Weights[world, corner, slot]) * cutlass.Float32(Q[q_world, v, k])
        for k in cutlass.range_constexpr(3):
            normal[k] = history_packet[4 + k]
            lam[k] = history_packet[k]
        depth = cutlass.Float32(Data[world, 15, slot]) - dot(normal, x)
        kn = history_packet[3]
        # This scalar controls penalty growth only. History force comes
        # exclusively from the completed linear recovery below.
        if dot(lam, normal) + kn * depth > 0:
            history_packet[3] += cutlass.Float32(Settings[world, 5]) * max(depth, 0.0)
        for k in cutlass.range_constexpr(3):
            force[k] = cutlass.Float32(arg_inputs[world, slot, 17 + k])
        fn = dot(force, normal)
        for k in cutlass.range_constexpr(3):
            history_packet[k] = force[k]
            if not abs(force[k]) < cutlass.Float32(float("inf")):
                cute.arch.atomic_or(element_ptr(Counts, world, 2), cutlass.Int32(2))
                # MotoSim episode lifetime, independent of AVBD warmstart gamma.
        history_packet[7] = (1.0 if fn > 0 else history_packet[7] * EPISODE_DECAY)
        if not abs(history_packet[3]) < cutlass.Float32(float("inf")):
            cute.arch.atomic_or(element_ptr(Counts, world, 2), cutlass.Int32(2))

        copy_packet(element_ptr(State, world, slot, 0), history_packet.iterator)


@cute.jit
def _mesh_geometry(w, key, ids, weights, normal, distance, *, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor):
    I = leading_slice(arg_integration_integers, w)
    Q = leading_slice(arg_integration_positions, w)
    meta = cutlass.Int32(I[Field.contact_features])
    edge, face = cutlass.Int32(I[meta]), cutlass.Int32(I[meta + 1])
    _feature_ids(w, key[0], key[1], ids, source_integers=arg_integration_integers)
    if key[0] < edge and key[1] < face:
        _point_feature_geometry(w, key, ids, weights, normal, distance, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions)
    else:
        x = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        for h in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(3):
                x[h, k] = cutlass.Float32(Q[ids[h], k])
        _resolve_mesh_pair(w, 0 if key[0] < edge else 1, x, key, ids, weights, normal, distance,
                           arg_integration_integers, arg_integration_positions)


@cute.jit
def _persistent_contact(w, row, first: cutlass.Int32, primitive: cutlass.Constexpr = False, *, mesh_support=False, extended=False, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    I = leading_slice(arg_integration_integers, w)
    slot = cutlass.Int32(arg_history_previous[w, row])
    key, support = local_arrays(2, (2,), cutlass.Int32)
    support[0], support[1] = (
        (cutlass.Float32(arg_history_data[w, 3, slot])).bitcast(cutlass.Int32),
        (cutlass.Float32(arg_history_data[w, 4, slot])).bitcast(cutlass.Int32),
    )
    key[0], key[1] = support[0], support[1]
    pair = _pair_workspace(key, 2 if primitive else 0, key[0], key[1], primitive)
    ids, weights, normal = pair.ids, pair.weights, pair.normal
    points, distance, status = pair.points, pair.distance, pair.status
    status[0] = 1
    meta = cutlass.Int32(I[Field.contact_features])
    shape = cutlass.Int32(I[meta + 2])
    if cutlass.const_expr(primitive):
        _feature_ids(w, key[0], key[1], ids, analytic=True, source_integers=arg_integration_integers)
        _primitive_distance(w, key[0] - shape, key[1] - shape if key[1] >= shape else -1,
                            pair, feature=ids, mesh_support=mesh_support, extended=extended, source_integers=arg_integration_integers,
                            source_scalars=arg_integration_scalars, source_positions=arg_integration_positions,
                            source_pose=arg_body_anchor)
        if status[0] == 3:
            cute.arch.atomic_or(element_ptr(arg_integration_status, w, 2), cutlass.Int32(32))
    else:
        _mesh_geometry(w, key, ids, weights, normal, distance, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions)
    # Persistent rows bypass the broad phase. Retire disabled supports
    # through the same free list as contacts that have left the radius.
    active = cutlass.Boolean(True)
    mask = I[Field.collision_vertex_mask]
    if mask != 0:
        for h in cutlass.range_constexpr(4):
            vertex = arg_history_ids[w, h, slot]
            if vertex >= 0 and vertex < I[Field.soft_vertex_count]:
                active = active and I[mask + vertex] > 0
    if active and status[0] != 3 and (
        first == 0 or distance[0] < cutlass.Float32(arg_integration_settings[w, 1])
    ):
        scale = arg_integration_scalars[w, arg_integration_integers[0, Field.length_scale]]
        if (status[0] == 2 if primitive else distance[0] <= 1e-12 * scale):
            key[0], key[1] = (
                cutlass.Int32(arg_history_keys[w, 0, slot]),
                cutlass.Int32(arg_history_keys[w, 1, slot]),
            )
            for h in cutlass.range_constexpr(4):
                ids[h] = cutlass.Int32(arg_history_ids[w, h, slot])
                weights[h] = cutlass.Float32(arg_history_weights[w, h, slot])
                if cutlass.const_expr(primitive):
                    for k in cutlass.range_constexpr(3):
                        points[h, k] = cutlass.Float32(arg_history_data[w, 20 + 3 * h + k, slot])
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(arg_history_state[w, slot, 4 + k])
        _stage_response(
            pair, key, distance[0], w, first, known_slot=slot, support_given=support, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)


@cute.jit
def _publish_geometry(world, pair, slot, born, first: cutlass.Int32, *, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor):
    rho = _contact_radius(pair, world, arg_integration_settings, arg_integration_integers, arg_integration_scalars, True)
    normal, ids, weights = pair.normal, pair.ids, pair.weights
    local_points = pair.points
    I, F, Settings = (arg_integration_integers, arg_integration_scalars, arg_integration_settings)
    Ids, Weights, Data, State = (
        arg_history_ids,
        arg_history_weights,
        arg_history_data,
        arg_history_state,
    )
    Degrees = arg_degrees
    history_packet, = local_arrays(1, (8,), cutlass.Float32)
    if born != 0:
        for k in cutlass.range_constexpr(8):
            history_packet[k] = 0.0
        history_packet[7] = 1.0
    else:
        copy_packet(history_packet.iterator, element_ptr(State, world, slot, 0))
    mu = cutlass.Float32(Settings[world, 2])
    eta = cutlass.Float32(Settings[world, 3])
    history, old, weighted_old = local_arrays(3)
    for k in cutlass.range_constexpr(3):
        old[k] = history_packet[4 + k]
        weighted_old[k] = 0.0
    stiff = warmstart_force(
        history_packet,
        old,
        normal,
        born == 0,
        first,
        (mu, cutlass.Float32(Settings[world, 4]), cutlass.Float32(Settings[world, 6]), cutlass.Float32(Settings[world, 7])),
        history,
        cutlass.Int32(arg_integration_integers[world, Field.preserve_contact_force]) != 0,
    )
    for k in cutlass.range_constexpr(3):
        history_packet[k] = history[k]
    history_packet[3] = stiff
    for corner in cutlass.range_constexpr(4):
        vertex = ids[corner]
        weight = weights[corner]
        if born != 0:
            Ids[world, corner, slot] = vertex
        Weights[world, corner, slot] = weight
        marker = cutlass.Int32(0)
        if vertex >= 0:
            cute.arch.atomic_add(element_ptr(Degrees, world, vertex + 1), cutlass.Int32(1))
            position, = local_arrays(1)
            if cutlass.const_expr(local_points is not None):
                assert arg_body_prior is not None
                if corner == 0 or (corner == 1 and arg_history_keys[world, 1, slot] >= I[world, I[world, Field.contact_features] + 2]):
                    body = I[world, I[world, Field.vertex_body] + vertex]
                    marker = body + 1
                    rotation, = local_arrays(1, (3, 3))
                    # Reconstruct the same material point in the prior pose,
                    # including the full affine frame for ABD contacts.
                    pose_matrix(arg_body_prior, world, body, rotation)
                    for k in cutlass.range_constexpr(3):
                        position[k] = arg_body_prior[world, body, k]
                        for j in cutlass.range_constexpr(3):
                            position[k] += rotation[k, j] * local_points[corner, j]
            if marker == 0:
                for k in cutlass.range_constexpr(3):
                    position[k] = F[world, I[world, Field.old_q] + 3 * vertex + k]
            for k in cutlass.range_constexpr(3):
                weighted_old[k] += weight * position[k]
        if cute.size(Data, mode=[1]) > 16:
            Data[world, 16 + corner, slot] = cutlass.Float32(marker)
            if cutlass.const_expr(local_points is not None):
                for k in cutlass.range_constexpr(3):
                    Data[world, 20 + 3 * corner + k, slot] = local_points[corner, k]
    for k in cutlass.range_constexpr(3):
        Data[world, k, slot] = weighted_old[k]
        history_packet[4 + k] = normal[k]
    if cutlass.Int32(I[world, Field.contact_area_enabled]) != 0:
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                if b >= a:
                    Data[world, 6 + sym_index(a, b, 3), slot] = (normal[a] * normal[b])
    Data[world, 12, slot] = mu
    Data[world, 13, slot] = eta / cutlass.Float32(F[world, I[world, Field.dt]])
    Data[world, 14, slot] = 0.0
    Data[world, 15, slot] = rho

    copy_packet(element_ptr(State, world, slot, 0), history_packet.iterator)


@cute.jit
def _release_response(world, entry, *, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor):
    """Unique last consumer resets atomics; the next producer overwrites payload."""
    Heads, Geometry = arg_history_response_heads, arg_history_response_geometry
    cap = cute.size(Geometry, mode=[1])
    keys = view(
        Heads, (2 * cap + 1,), offset=world * cute.size(Heads, mode=[1]), dtype=cutlass.Uint64
    )
    empty = (cutlass.Int64(-1)).bitcast(cutlass.Uint64)
    keys[entry] = empty
    Heads[world, 2 * cap + entry] = -1
    cute.make_tensor(_carrier_ptr(Geometry, world, entry), cute.make_layout((1,)))[0] = empty


@cute.jit
def _opponent(w, slot, corner, Ids, Weights, I, layout):
    component = cutlass.Int32(-1)
    for j in cutlass.range_constexpr(4):
        v = cutlass.Int32(Ids[w, j, slot])
        if v >= 0 and cutlass.Float32(Weights[w, j, slot]) * cutlass.Float32(Weights[w, corner, slot]) < 0:
            component = cutlass.Int32(I[w, cutlass.Int32(layout[Field.contact_component]) + v])
    return component


@cute.jit
def _publish_contact_inputs(response, w, e, soft, *, arg_history_ids: cute.Tensor, arg_history_corner_masks: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor):
    Inputs = arg_inputs
    corner_masks = arg_history_corner_masks
    packed, = local_arrays(1, (20,), cutlass.Float32)
    for h in cutlass.range_constexpr(4):
        packed[h] = cutlass.Int32(arg_history_ids[w,h,e]).bitcast(cutlass.Float32)
        packed[4+h] = arg_history_weights[w,h,e]
    for j in cutlass.range_constexpr(9):
        packed[8+j] = response[j]
    for j in cutlass.range_constexpr(17, 20):
        packed[j] = 0.0
    for packet in cutlass.range_constexpr(5):
        for lane in cutlass.range_constexpr(4):
            Inputs[w, e, packet * 4 + lane] = packed[packet * 4 + lane]
    nonzero_curvature = cutlass.Boolean(False)
    for j in cutlass.range_constexpr(6):
        nonzero_curvature = nonzero_curvature or packed[11+j] != 0
    mask = cutlass.Int32(0)
    if response[0] != 0 or response[1] != 0 or response[2] != 0 or nonzero_curvature:
        for corner in cutlass.range_constexpr(4):
            vertex = packed[corner].bitcast(cutlass.Int32)
            if vertex >= 0 and vertex < soft and packed[4 + corner] != 0:
                mask |= cutlass.Int32(1 << corner)
    corner_masks[w, e] = mask


@cute.jit
def _point_feature_geometry(world, key, ids, weights, normal, distance, *, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor):
    Q = leading_slice(arg_integration_positions, world)
    _feature_ids(world, key[0], key[1], ids, source_integers=arg_integration_integers)
    a = ids[1]
    b = (ids[2] if ids[2] >= 0 else a)
    numerator = cutlass.Float32(0)
    denominator = cutlass.Float32(0)
    delta, direction = local_arrays(2)
    for k in cutlass.range_constexpr(3):
        direction[k] = Q[b, k] - Q[a, k]
        delta[k] = Q[ids[0], k] - Q[a, k]
        numerator += delta[k] * direction[k]
        denominator += direction[k] * direction[k]
    t = cutlass.Float32(0)
    if denominator > 0:
        t = min(1.0, max(0.0, numerator / denominator))
    norm2 = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        delta[k] -= t * direction[k]
        norm2 += delta[k] * delta[k]
    distance[0] = cute.math.sqrt(norm2)
    for k in cutlass.range_constexpr(3):
        normal[k] = delta[k] / max(distance[0], 1e-30)
    for h in cutlass.range_constexpr(4):
        weights[h] = 0.0
    weights[0], weights[1] = 1.0, -(1 - t)
    if ids[2] >= 0:
        weights[2] = -t


@cute.jit
def _resolve_mesh_pair(world, kind, x, key, ids, weights, normal, distance,
                       arg_integration_integers, arg_integration_positions):
    pair_geometry(kind, x, weights, normal, distance)
    _reduce_key(world, key, ids, weights, source_integers=arg_integration_integers)
    I = leading_slice(arg_integration_integers, world)
    meta = I[Field.contact_features]
    if key[0] < I[meta] and key[1] < I[meta + 1]:
        _point_feature_geometry(world, key, ids, weights, normal, distance, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions)
    else:
        magnitude = cute.math.sqrt(
            normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]
        )
        distance[0] = magnitude
        for k in cutlass.range_constexpr(3):
            normal[k] /= max(magnitude, 1e-30)


@cute.jit
def _evaluate_response_values(x, data, state, episode, result, form, compliance, tangent_compliance, width, predictor):
    slip, normal, lam, fc = local_arrays(4, (3,), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        slip[k] = x[k] - data[k]
        normal[k] = data[3 + k]
        lam[k] = state[k]
    depth = data[15] - dot(normal, x)
    mu = data[12]
    eta = data[13]
    hessian = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float32)
    _, ns = projected_force(
        normal, slip, lam, depth, mu, fc, form, compliance, tangent_compliance, hessian, width, predictor
    )
    active = dot(fc, normal) > 0
    for k in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(k,3):
            result[3+sym_index(k,j,3)] = episode*(hessian[k,j]+(eta*normal[k]*normal[j] if active and ns<0 else 0.0))
    for k in cutlass.range_constexpr(3):
        if active and ns < 0:
            fc[k] += -eta * ns * normal[k]
        result[k] = episode * fc[k]


@cute.jit
def _axis_compliance(world, ids, weights, axis, points, material, dofs, bulk, basis,
                     body, integers, trial, mapped, embedding, grid, layout):
    if cutlass.const_expr(mapped is not None):
        assert embedding is not None and grid is not None and layout is not None
        result = _mpm_compliance(world, ids, weights, axis, points, material, basis, dofs, mapped, embedding, grid, layout,
                                 bulk, body, integers)
    else:
        result = _normal_compliance(world, ids, weights, axis, points, material, dofs,
                                    bulk, basis, body, integers, trial)
    return result


@cute.jit
def _tangent_compliance(world, ids, weights, normal, inputs, area, diagnostic, out):
    basis, = local_arrays(1, (3, 3))
    contact_frame(normal, basis)
    for j in cutlass.range_constexpr(2):
        axis = leading_slice(basis, j + 1)
        out[j] = area * _axis_compliance(world, ids, weights, axis, *inputs)
        if not cute.math.isfinite(out[j]) or out[j] < 0:
            cute.arch.atomic_or(element_ptr(diagnostic, world, 0), cutlass.Int32(2))


@cute.jit
def _contact_stencil():
    ids, = local_arrays(1, (4,), cutlass.Int32)
    weights, = local_arrays(1, (4,))
    points, material = local_arrays(2, (4, 3))
    points.fill(0.)
    material.fill(0.)
    return ids, weights, points, material


@cute.kernel
def _evaluate_planes(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_mpm_mapped: Optional[cute.Tensor], arg_mpm_weights: Optional[cute.Tensor], arg_mpm_grid_ids: Optional[cute.Tensor], arg_mpm_layout: Optional[cute.Tensor], arg_assembly_data_bulk_diagonal: cute.Tensor, arg_assembly_data_diagnostic: cute.Tensor, arg_body_basis: Optional[cute.Tensor], arg_body_points: Optional[cute.Tensor], arg_body_trial: Optional[cute.Tensor], arg_integration_integers: cute.Tensor, arg_integration_trial: cute.Tensor, arg_plane_data_active: cute.Tensor, arg_plane_data_compliance: cute.Tensor, arg_plane_data_state: cute.Tensor, arg_plane_data_table: cute.Tensor, arg_plane_data_tangent_compliance: cute.Tensor, arg_plane_vertices: cute.Tensor):
    if cutlass.const_expr(dofs != 0):
        assert arg_body_trial is not None
    if cutlass.const_expr(dofs == 12):
        assert arg_body_points is not None and arg_body_basis is not None
    if cutlass.const_expr(arg_plane_data_compliance is None or arg_plane_data_tangent_compliance is None):
        raise ValueError("Plane response requires compliance storage")
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    v = block * 128 + cute.arch.thread_idx()[0]
    count = cute.size(arg_plane_vertices, mode=[0])
    if v < (count if count else cute.size(arg_integration_trial, mode=[1])):
        if count:
            v = arg_plane_vertices[v]
        soft = cutlass.Int32(arg_integration_integers[world, Field.soft_vertex_count]) if dofs else cute.size(arg_integration_trial, mode=[1])
        for p in cutlass.range(cute.size(arg_plane_data_table, mode=[1])):
            arg_plane_data_compliance[p, v, world] = 0.0
            for j in cutlass.range_constexpr(2):
                arg_plane_data_tangent_compliance[p,v,j,world] = 0.0
            if arg_plane_data_active[p, v, world] != 0:
                ids, weights, points, material = _contact_stencil()
                normal, = local_arrays(1)
                point, local = leading_slice(points, 0), leading_slice(material, 0)
                for c in cutlass.range_constexpr(4):
                    ids[c] = v if c == 0 else -1
                    weights[c] = cutlass.Float32(c == 0)
                for k in cutlass.range_constexpr(3):
                    normal[k] = arg_plane_data_table[world, p, k]
                plane_witness(world, v, soft, dofs, analytic, arg_integration_trial, arg_body_points,
                              arg_body_trial, arg_integration_integers, arg_plane_data_state, p, point, local)
                inputs = (points, material, dofs, arg_assembly_data_bulk_diagonal, arg_body_basis,
                          arg_body_trial, arg_integration_integers, arg_integration_trial,
                          arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout)
                compliance = _axis_compliance(world, ids, weights, normal, *inputs)
                if cute.math.isfinite(compliance) and compliance >= 0:
                    arg_plane_data_compliance[p, v, world] = compliance
                    tangent = arg_plane_data_tangent_compliance[p, v, None, world]
                    _tangent_compliance(world, ids, weights, normal, inputs, cutlass.Float32(1),
                                        arg_assembly_data_diagnostic, tangent)
                else:
                    cute.arch.atomic_or(element_ptr(arg_assembly_data_diagnostic, world, 0), cutlass.Int32(2))


@cute.jit
def _mesh_axes(world, ids, weights, normal, material, bulk, basis, integers, soft, result):
    """Use each affine Jacobian for the three axes, merging coincident DOFs first."""
    frame, = local_arrays(1, (3, 3))
    contact_frame(normal, frame)
    bases, = local_arrays(1, (4,), cutlass.Int32)
    result.fill(0.)
    for t in cutlass.range_constexpr(4):
        bases[t] = -1
        if ids[t] >= 0:
            bases[t] = 3 * ids[t]
            if ids[t] >= soft:
                body = cutlass.Int32(integers[world, integers[world, Field.vertex_body] + ids[t]])
                bases[t] = 3 * soft + 12 * body
    for t in cutlass.range_constexpr(4):
        unique = cutlass.Boolean(bases[t] >= 0)
        for k in cutlass.range_constexpr(t):
            if bases[t] == bases[k]:
                unique = False
        if unique:
            if ids[t] < soft:
                for j in cutlass.range_constexpr(3):
                    d = bulk[world, bases[t] + j]
                    if d > 0:
                        for axis in cutlass.range_constexpr(3):
                            z = cutlass.Float32(0.)
                            for c in cutlass.range_constexpr(t, 4):
                                if bases[c] == bases[t]:
                                    z += cute.math.mul(weights[c], frame[axis, j], rounding=cute.math.RoundingMode.NEAREST_EVEN)
                            result[axis] += z * z / d
            else:
                body = (bases[t] - 3 * soft) // 12
                for j in cutlass.range(12, unroll=2):
                    d = bulk[world, bases[t] + j]
                    if d > 0:
                        z, = local_arrays(1, (3,))
                        z.fill(0.)
                        for c in cutlass.range_constexpr(t, 4):
                            if bases[c] == bases[t]:
                                coeff, = local_arrays(1, (3,))
                                coeff.fill(0.)
                                for k in cutlass.range_constexpr(3):
                                    v = affine_point_jacobian(basis, world, body, leading_slice(material, c), k, j)
                                    for axis in cutlass.range_constexpr(3):
                                        coeff[axis] += frame[axis, k] * v
                                for axis in cutlass.range_constexpr(3):
                                    z[axis] += cute.math.mul(weights[c], coeff[axis], rounding=cute.math.RoundingMode.NEAREST_EVEN)
                        for axis in cutlass.range_constexpr(3):
                            result[axis] += z[axis] * z[axis] / d


@cute.kernel
def _evaluate_mesh(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_area_weight: cute.Tensor, arg_mpm_mapped: Optional[cute.Tensor], arg_mpm_weights: Optional[cute.Tensor], arg_mpm_grid_ids: Optional[cute.Tensor], arg_mpm_layout: Optional[cute.Tensor], arg_assembly_data_bulk_diagonal: cute.Tensor, arg_assembly_data_diagnostic: cute.Tensor, arg_body_basis: Optional[cute.Tensor], arg_body_points: Optional[cute.Tensor], arg_body_trial: Optional[cute.Tensor], arg_compliance: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_corner_masks: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_predictor: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_tangent_compliance: cute.Tensor, jobs_limit: cutlass.Int32):
    if cutlass.const_expr(dofs != 0):
        assert arg_body_trial is not None
    if cutlass.const_expr(dofs == 12):
        assert arg_body_points is not None and arg_body_basis is not None
    block, world = cute.arch.block_idx()[:2]
    soft = cutlass.Int32(arg_integration_integers[world, Field.soft_vertex_count]) if dofs else cute.size(arg_integration_trial, mode=[1])
    count = min(arg_integration_status[world, 1], cute.size(arg_history_rows, mode=[1]))
    for row in cutlass.range(block * 128 + cute.arch.thread_idx()[0], count, cute.arch.grid_dim()[0] * 128):
        slot = cutlass.Int32(arg_history_rows[world, row])
        if slot >= 0:
            ids, weights, points, material = _contact_stencil()
            data, = local_arrays(1, (16,), cutlass.Float32)
            state, = local_arrays(1, (4,), cutlass.Float32)
            x, normal = local_arrays(2)
            response, = local_arrays(1, (9,), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                x[k] = 0.0
                normal[k] = cutlass.Float32(arg_history_state[world, slot, 4 + k])
            for c in cutlass.range_constexpr(4):
                ids[c] = cutlass.Int32(arg_history_ids[world, c, slot])
                weights[c] = cutlass.Float32(arg_history_weights[world, c, slot])
                point, local = leading_slice(points, c), leading_slice(material, c)
                if ids[c] >= 0:
                    mesh_witness(world, ids[c], soft, dofs, analytic, arg_integration_trial,
                                 arg_body_points, arg_body_trial, arg_history_data, slot, c, point, local)
                    for k in cutlass.range_constexpr(3):
                        x[k] += weights[c] * point[k]
            for k in cutlass.range_constexpr(16):
                data[k] = cutlass.Float32(arg_history_data[world, k, slot])
            for k in cutlass.range_constexpr(3):
                data[3 + k] = normal[k]
            for k in cutlass.range_constexpr(4):
                state[k] = cutlass.Float32(arg_history_state[world, slot, k])
            area = cutlass.Float32(1.0)
            if cutlass.Int32(arg_integration_integers[world, Field.contact_area_enabled]) != 0:
                area = cutlass.Float32(arg_area_weight[world, slot])
            inputs = (points, material, dofs, arg_assembly_data_bulk_diagonal, arg_body_basis,
                      arg_body_trial, arg_integration_integers, arg_integration_trial,
                      arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout)
            if cutlass.const_expr(dofs == 12 and arg_mpm_mapped is None):
                axes, = local_arrays(1, (3,))
                _mesh_axes(world, ids, weights, normal, material, arg_assembly_data_bulk_diagonal,
                           arg_body_basis, arg_integration_integers, soft, axes)
                compliance = axes[0]
            else:
                compliance = _axis_compliance(world, ids, weights, normal, *inputs)
            arg_compliance[world, slot] = area * compliance
            response.fill(0.)
            if compliance > 0 and area > 0 and cute.math.isfinite(compliance):
                st, = local_arrays(1, (2,))
                if cutlass.const_expr(dofs == 12 and arg_mpm_mapped is None):
                    for j in cutlass.range_constexpr(2):
                        st[j] = area * axes[j+1]
                        if not cute.math.isfinite(st[j]) or st[j] < 0:
                            cute.arch.atomic_or(element_ptr(arg_assembly_data_diagnostic, world, 0), cutlass.Int32(2))
                else:
                    _tangent_compliance(world, ids, weights, normal, inputs, area, arg_assembly_data_diagnostic, st)
                for j in cutlass.range_constexpr(2):
                    arg_tangent_compliance[world, slot, j] = st[j]
                raw, = local_arrays(1, (4,))
                raw.fill(0.)
                if cute.size(arg_predictor, mode=[1]) == 8:
                    if arg_predictor[world, 7, slot] > 0:
                        raw[3] = 1.0
                        for k in cutlass.range_constexpr(4):
                            old = cutlass.Float32(arg_predictor[world, 3+k, slot]).bitcast(cutlass.Int32)
                            if ids[k] != old or ids[k] >= soft:
                                raw[3] = 0.0
                        for k in cutlass.range_constexpr(3):
                            raw[k] = arg_predictor[world, k, slot]
                _evaluate_response_values(
                    x, data, state, cutlass.Float32(arg_history_state[world, slot, 7]), response,
                    cutlass.Int32(arg_integration_integers[world, Field.contact_normal_form]), area * compliance, st,
                    mesh_soft_contact_width(arg_integration_integers, world, ids, weights), raw)
                response.store(response.load() * area)
            elif not cute.math.isfinite(compliance) or compliance < 0:
                cute.arch.atomic_or(element_ptr(arg_assembly_data_diagnostic, world, 0), cutlass.Int32(2))
            _publish_contact_inputs(response, world, slot, soft, arg_history_ids=arg_history_ids, arg_history_corner_masks=arg_history_corner_masks, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs)


def response_launchers(*, mpm):
    modes = ((0, False), (6, False), (6, True))
    modes += ((12, False), (12, True))
    omit = () if mpm else MPM_FIELDS

    @variants(*modes)
    @kernel_launcher(_evaluate_planes, omit=omit)
    @cute.jit
    def evaluate_planes(*args):
        a = evaluate_planes.arguments(*args)
        worlds, n = a.arg_integration_trial.shape[:2]
        inputs = args[:-1] if cutlass.const_expr(mpm) else (*args[:2], None, None, None, None, *args[2:-1])
        count = cute.size(a.arg_plane_vertices, mode=[0])
        _evaluate_planes(*inputs).launch(
            grid=[cute.ceil_div(count if count else n, 128), worlds, 1],
            block=[128, 1, 1], stream=a.stream)

    @variants(*modes)
    @kernel_launcher(_evaluate_mesh, omit=omit)
    @cute.jit
    def evaluate_mesh(*args):
        a = evaluate_mesh.arguments(*args)
        worlds, rows = a.arg_history_rows.shape
        jobs = min(cute.ceil_div(rows, 128), a.jobs_limit)
        inputs = args[:-1] if cutlass.const_expr(mpm) else (*args[:3], None, None, None, None, *args[3:-1])
        _evaluate_mesh(*inputs).launch(grid=[jobs, worlds, 1], block=[128, 1, 1], stream=a.stream)

    return evaluate_planes, evaluate_mesh


evaluate_planes, evaluate_mesh = response_launchers(mpm=False)


@cute.jit
def _contact_side(normal, state, w, slot, weight):
    projection = cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        projection += normal[k] * state[w, slot, 4 + k]
    return projection * weight >= 0


@cute.kernel
def _contact_area(arg_area_weight: cute.Tensor, arg_assembly_data_contact_ends: cute.Tensor, arg_assembly_data_contact_sources: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_corner_masks: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_anchor: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, area_jobs: cutlass.Int32):
    block, w = cute.arch.block_idx()[:2]
    I, Q = arg_integration_integers, arg_integration_anchor
    ids, weights, state = arg_history_ids, arg_history_weights, arg_history_state
    layout = leading_slice(I, 0)
    capacity = cute.size(arg_history_rows, mode=[1])
    sources = view(arg_assembly_data_contact_sources, (8 * capacity,), offset=w * 8 * capacity, dtype=cutlass.Int32)
    soft = layout[Field.soft_vertex_count] if layout[Field.body_count] > 0 else cute.size(arg_integration_trial, mode=[1])
    count = min(arg_integration_status[w, 1], capacity)
    for row in cutlass.range(block * 128 + cute.arch.thread_idx()[0], count, area_jobs * 128):
        slot = arg_history_rows[w, row]
        pos, neg = cutlass.Int32(0), cutlass.Int32(0)
        for c in cutlass.range_constexpr(4):
            v = ids[w, c, slot]
            if v >= 0 and v < soft:
                if weights[w, c, slot] > 0:
                    pos = 1
                if weights[w, c, slot] < 0:
                    neg = 1
        total = cutlass.Float32(0)
        if pos + neg == 0:
            total = 1.0
        else:
            for c in cutlass.range(4):
                v, weight = ids[w, c, slot], weights[w, c, slot]
                if v >= 0 and v < soft and abs(weight) > 0:
                    # Use the first incident face to distinguish the two sides of the sheet.
                    start = I[w, layout[Field.tri_offsets] + v]
                    face = I[w, layout[Field.tri_inc] + start] // 3
                    base = layout[Field.tri_indices] + 3 * face
                    a, b, d = I[w, base], I[w, base + 1], I[w, base + 2]
                    ab, ad, normal = local_arrays(3)
                    for k in cutlass.range_constexpr(3):
                        ab[k] = Q[w, b, k] - Q[w, a, k]
                        ad[k] = Q[w, d, k] - Q[w, a, k]
                    cross(ab, ad, normal)
                    side = _contact_side(normal, state, w, slot, weight)
                    group = _opponent(w, slot, c, ids, weights, I, layout)
                    denominator = cutlass.Float32(0)
                    begin = I[w, layout[Field.contact_offsets] + v]
                    for p in cutlass.range(begin, arg_assembly_data_contact_ends[w, v]):
                        other, oc = sources[p] // 4, sources[p] % 4
                        ow = weights[w, oc, other]
                        if ow != 0 and _contact_side(normal, state, w, other, ow) == side:
                            if _opponent(w, other, oc, ids, weights, I, layout) == group:
                                denominator += abs(ow)
                    area = arg_integration_scalars[w, layout[Field.contact_area] + v]
                    total += area * abs(weight) / max(denominator, 1e-30) * (0.5 if pos != 0 and neg != 0 else 1.0)
        arg_area_weight[w, slot] = total


contact_area = batched_kernel(_contact_area, "arg_integration_status", jobs="area_jobs")

@cute.kernel
def _response_geometry(analytic: cutlass.Constexpr, mesh_support: cutlass.Constexpr, extended: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_search_pages_Queue: cute.Tensor, arg_search_pages_Sizes: cute.Tensor, jobs_limit: cutlass.Int32, first: cutlass.Int32):
    block, world, _ = cute.arch.block_idx()
    capacity = cute.size(arg_search_pages_Queue, mode=[1])
    vt, ee = arg_search_pages_Sizes[world, 0], arg_search_pages_Sizes[world, 1]
    queue = leading_slice(arg_search_pages_Queue, world)
    for slot in cutlass.range(block * 128 + cute.arch.thread_idx()[0], vt + ee, cute.arch.grid_dim()[0] * 128):
        source = slot if slot < vt else capacity - 1 - (slot - vt)
        _emit_pair(cutlass.Int32(slot >= vt), queue[source, 0], queue[source, 1], world, analytic, mesh_support, extended,
                first, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)


_GEOMETRY = ((False, False, False), (True, False, False), (True, True, False),
             (True, False, True), (True, True, True))


@variants(*_GEOMETRY)
@kernel_launcher(_response_geometry)
@cute.jit
def response_geometry(*args):
    a = response_geometry.arguments(*args)
    _response_geometry(*args[:-1]).launch(
        grid=[min(cute.ceil_div(cute.size(a.arg_history_response_geometry, mode=[1]), 128), a.jobs_limit), cute.size(a.arg_search_pages_Sizes, mode=[0]), 1], block=[128, 1, 1], stream=a.stream)

@cute.kernel
def _response_publish_fused(analytic: cutlass.Constexpr, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_corner_masks: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, publish_jobs: cutlass.Int32, first: cutlass.Int32):
    _response_publish_fused_rows(analytic, arg_body_prior, arg_degrees, arg_history_births, arg_history_control, arg_history_data, arg_history_ids, arg_history_keys, arg_history_corner_masks, arg_history_response_geometry, arg_history_response_heads, arg_history_rows, arg_history_seen, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_integration_trial, arg_trial_pose, publish_jobs, first)


@cute.jit
def _response_publish_fused_rows(analytic: cutlass.Constexpr, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_corner_masks: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, publish_jobs: cutlass.Int32, first: cutlass.Int32):
    block, w, _ = cute.arch.block_idx()
    capacity = cute.size(arg_history_rows, mode=[1])
    count = min(arg_history_response_heads[w, 4 * capacity], capacity)
    if block == 0:
        arg_integration_status[w, 1] = count
    for row in cutlass.range(block * 128 + cute.arch.thread_idx()[0], count, publish_jobs * 128):
        _publish_response(w, row, analytic, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_births=arg_history_births, arg_history_control=arg_history_control, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_rows=arg_history_rows, arg_history_seen=arg_history_seen, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings)


response_publish_fused = batched_kernel(_response_publish_fused, "arg_integration_status", (False,), (True,), jobs="publish_jobs")

@cute.kernel
def _clear_reset(arg_cursor: cute.Tensor, arg_degrees: cute.Tensor, arg_history_control: cute.Tensor, arg_history_numeric_counts: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, jobs: cutlass.Int32):
    _clear_reset_rows(arg_cursor, arg_degrees, arg_history_control, arg_history_numeric_counts, arg_integration_integers, arg_integration_status, arg_integration_trial, jobs)


@cute.jit
def _clear_reset_rows(arg_cursor: cute.Tensor, arg_degrees: cute.Tensor, arg_history_control: cute.Tensor, arg_history_numeric_counts: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, jobs: cutlass.Int32):
    n = cute.size(arg_integration_trial, mode=[1])
    bx, w, _ = cute.arch.block_idx()
    for v in cutlass.range(bx * 128 + cute.arch.thread_idx()[0], n, jobs * 128):
        if v == 0:
            arg_integration_status[w, 0] = 0
            arg_integration_status[w, 1] = 0
            arg_integration_integers[w, Field.candidate_count] = 0
            arg_integration_integers[w, Field.contact_count] = 0
            if cutlass.Int32(arg_history_control[w, 0]) < 2147483647:
                arg_history_control[w, 0] = cutlass.Int32(arg_history_control[w, 0]) + 1
            else:
                cute.arch.atomic_or(element_ptr(arg_integration_status, w, 2), cutlass.Int32(2))
            arg_history_control[w, 2] = 0
            arg_history_control[w, 3] = 0
            arg_integration_integers[w, Field.dat_vertex_count] = 0
            arg_degrees[w, n] = 0
            arg_history_numeric_counts[w, n] = 0
        arg_degrees[w, v] = 0
        arg_history_numeric_counts[w, v] = 0
        arg_cursor[w, v] = 0


clear_reset = batched_kernel(_clear_reset, "arg_integration_status", jobs="jobs")

@cute.kernel
def _finish(analytic: cutlass.Constexpr, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, jobs: cutlass.Int32):
    bx, world, _ = cute.arch.block_idx()
    count = min(arg_integration_status[world, 1], cute.size(arg_history_rows, mode=[1]))
    if bx == 0:
        arg_history_control[world, 1] = count
    for row in cutlass.range(bx * 128 + cute.arch.thread_idx()[0], count, jobs * 128):
        _finish_point(world, row, world, analytic=analytic, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_previous=arg_history_previous, arg_history_rows=arg_history_rows, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)


finish = batched_kernel(_finish, "arg_integration_status", (False,), (True,), jobs="jobs")

@cute.kernel
def _response_birth(analytic: cutlass.Constexpr, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_free: cute.Tensor, arg_history_free_count: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_corner_masks: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, birth_jobs: cutlass.Int32, first: cutlass.Int32):
    _response_birth_rows(analytic, arg_body_prior, arg_degrees, arg_history_births, arg_history_control, arg_history_data, arg_history_free, arg_history_free_count, arg_history_ids, arg_history_keys, arg_history_corner_masks, arg_history_response_geometry, arg_history_response_heads, arg_history_rows, arg_history_seen, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_integration_trial, arg_trial_pose, birth_jobs, first)


@cute.jit
def _response_birth_rows(analytic: cutlass.Constexpr, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_free: cute.Tensor, arg_history_free_count: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_corner_masks: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, birth_jobs: cutlass.Int32, first: cutlass.Int32):
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    heads, Counts = arg_history_response_heads, arg_integration_status
    start = bx * 128 + cute.arch.thread_idx()[0]
    for birth in cutlass.range(start, arg_history_control[world, 2], birth_jobs * 128):
        row = arg_history_births[world, birth]
        source = -2 - arg_history_rows[world, row]
        available = cute.arch.atomic_add(element_ptr(arg_history_free_count, world), cutlass.Int32(-1))
        if available > 0:
            slot = arg_history_free[world, available - 1]
            arg_history_rows[world, row] = slot
            arg_history_seen[world, slot] = arg_history_control[world, 0]
            arg_history_state[world, slot, 7] = 1.0
            for k in cutlass.range_constexpr(2):
                arg_history_keys[world, k, slot] = heads[world, 2 * source + k]
            _publish_response(world, row, arg_body_prior is not None, first, (source, slot), arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_births=arg_history_births, arg_history_control=arg_history_control, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_rows=arg_history_rows, arg_history_seen=arg_history_seen, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings)
        else:
            cute.arch.atomic_or(element_ptr(Counts, world, 2), cutlass.Int32(1))
            _release_response(world, source, arg_history_response_geometry=arg_history_response_geometry,
                              arg_history_response_heads=heads)
    if bx == 0:
        arg_history_control[world, 1] = min(Counts[world, 1], cute.size(arg_history_keys, mode=[2]))
        heads[world, 4 * cute.size(arg_history_keys, mode=[2])] = 0


response_birth = batched_kernel(_response_birth, "arg_integration_status", (False,), (True,), jobs="birth_jobs")

@cute.kernel
def _persistent_geometry(analytic: cutlass.Constexpr, mesh_support: cutlass.Constexpr, extended: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, history_jobs: cutlass.Int32, first: cutlass.Int32):
    _persistent_geometry_rows(analytic, mesh_support, extended, arg_body_anchor, arg_history_control, arg_history_data, arg_history_ids, arg_history_keys, arg_history_previous, arg_history_response_geometry, arg_history_response_heads, arg_history_state, arg_history_weights, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, history_jobs, first)


@cute.jit
def _persistent_geometry_rows(analytic: cutlass.Constexpr, mesh_support: cutlass.Constexpr, extended: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, history_jobs: cutlass.Int32, first: cutlass.Int32):
    block, w, _ = cute.arch.block_idx()
    shape = arg_integration_integers[w, arg_integration_integers[w, Field.contact_features] + 2]
    for row in cutlass.range(block * 128 + cute.arch.thread_idx()[0], arg_history_control[w, 1], history_jobs * 128):
        if analytic and arg_history_keys[w, 0, arg_history_previous[w, row]] >= shape:
            _persistent_contact(w, row, first, True, mesh_support=mesh_support, extended=extended, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_previous=arg_history_previous, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)
        else:
            _persistent_contact(w, row, first, False, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_previous=arg_history_previous, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)


persistent_geometry = batched_kernel(_persistent_geometry, "arg_integration_integers", *_GEOMETRY, jobs="history_jobs")

@cute.kernel
def _round_history(
    analytic: cutlass.Constexpr, extended: cutlass.Constexpr,
    arg_cursor: cute.Tensor,
    arg_degrees: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_history_numeric_counts: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    arg_body_anchor: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_keys: cute.Tensor,
    arg_history_previous: cute.Tensor,
    arg_history_response_geometry: cute.Tensor,
    arg_history_response_heads: cute.Tensor,
    arg_history_state: cute.Tensor,
    arg_history_weights: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    first: cutlass.Int32,
):
    # One block owns all rows. Preserve the original stage barriers.
    _clear_reset_rows(
        arg_cursor, arg_degrees, arg_history_control, arg_history_numeric_counts, arg_integration_integers, arg_integration_status, arg_integration_trial, 1)
    cute.arch.sync_threads()
    _persistent_geometry_rows(
        analytic, False, extended, arg_body_anchor, arg_history_control, arg_history_data, arg_history_ids, arg_history_keys, arg_history_previous, arg_history_response_geometry, arg_history_response_heads, arg_history_state, arg_history_weights, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, 1, first)


round_history = batched_kernel(_round_history, "arg_integration_status", (True, False), (True, True), tile=None, threads=128)


@cute.kernel
def _round_publish(
    analytic: cutlass.Constexpr,
    arg_body_prior: cute.Tensor,
    arg_degrees: cute.Tensor,
    arg_history_births: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_keys: cute.Tensor,
    arg_history_corner_masks: cute.Tensor,
    arg_history_response_geometry: cute.Tensor,
    arg_history_response_heads: cute.Tensor,
    arg_history_rows: cute.Tensor,
    arg_history_seen: cute.Tensor,
    arg_history_state: cute.Tensor,
    arg_history_weights: cute.Tensor,
    arg_inputs: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    arg_trial_pose: cute.Tensor,
    arg_assembly_data_contact_sources: cute.Tensor,
    arg_history_order_rank: cute.Tensor,
    arg_history_previous: cute.Tensor,
    arg_history_free: cute.Tensor,
    arg_history_free_count: cute.Tensor,
    first: cutlass.Int32,
):
    from enjade.assembly.bsr.runtime import _retire_rows
    # One block owns all rows. Preserve the original stage barriers.
    _response_publish_fused_rows(
        analytic, arg_body_prior, arg_degrees, arg_history_births, arg_history_control, arg_history_data, arg_history_ids, arg_history_keys, arg_history_corner_masks, arg_history_response_geometry, arg_history_response_heads, arg_history_rows, arg_history_seen, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_integration_trial, arg_trial_pose, 1, first)
    cute.arch.sync_threads()
    _retire_rows(
        arg_assembly_data_contact_sources, arg_integration_status, arg_history_control, arg_history_order_rank, arg_history_previous, arg_history_seen, arg_history_free, arg_history_free_count, arg_history_ids)
    cute.arch.sync_threads()
    _response_birth_rows(
        analytic, arg_body_prior, arg_degrees, arg_history_births, arg_history_control, arg_history_data, arg_history_free, arg_history_free_count, arg_history_ids, arg_history_keys, arg_history_corner_masks, arg_history_response_geometry, arg_history_response_heads, arg_history_rows, arg_history_seen, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_integration_trial, arg_trial_pose, 1, first)


round_publish = batched_kernel(_round_publish, "arg_integration_status", (True,), tile=None, threads=128)


def aot_exports():
    return kernel_exports("contact_contact_area", round_publish, round_history, evaluate_planes, evaluate_mesh, contact_area, response_geometry, response_publish_fused, clear_reset, finish, response_birth, persistent_geometry)


def aot_arguments(function, choices):
    def enabled(name):
        if name in MPM_FIELDS:
            return True
        if name == "arg_body_prior":
            return choices[-1]
        if name == "arg_body_trial":
            return choices[0] != 0
        return choices[0] == 12

    def layout(name):
        return (2, "i") if name == "arg_history_order_rank" else contact_layout(name)

    return tensor_arguments(function, choices, layout, enabled)
