# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""ContactAlgo ownership, identity, geometry, slots and response publication."""
from __future__ import annotations


from typing import TYPE_CHECKING
import cutlass
from cutlass import cute
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.views import leading_slice, local_arrays, view
from vertex_lab.contact.geometry import pair_geometry, transform_point
from vertex_lab.contact.views import (
    _classify, _feature_ids, _reduce_key, _geometry_support, _primitive_distance, _prepare_mesh,
    ContactGeometryData,
    ContactPairData,
    packet4,
)
from vertex_lab.common.math import dot, sym_index
from vertex_lab.contact.response import mesh_soft_contact_width, projected_force, warmstart_force, contact_frame
from vertex_lab.model.body_math import quaternion_matrix, relative_position
from vertex_lab.contact.mpm_compliance import _mpm_compliance

if TYPE_CHECKING:
    import cutlass
    from cutlass import cute


EPISODE_DECAY = 0.9

from cutlass.runtime import make_fake_stream
from typing import Optional
import cuda.bindings.driver as cuda

@cute.jit
def _normal_compliance(world, ids, weights, normal, points, material, dofs, *, arg_assembly_data_bulk_diagonal: cute.Tensor, arg_body_basis: Optional[cute.Tensor], arg_body_trial: Optional[cute.Tensor], arg_integration_integers: cute.Tensor, arg_integration_trial: cute.Tensor):
    if cutlass.const_expr(dofs == 6):
        assert arg_body_trial is not None
    if cutlass.const_expr(dofs == 12):
        assert arg_body_basis is not None
    """Merge equal solve-DOF columns before reducing J diag(B)^-1 J^T."""
    soft = (
        cutlass.Int32(arg_integration_integers[world, Field.soft_vertex_count])
        if dofs else cute.size(arg_integration_trial, mode=[1])
    )
    bases = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    jac = cute.make_rmem_tensor(cute.make_layout((4, max(3, dofs))), cutlass.Float32)
    widths = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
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
                    for j in cutlass.range_constexpr(3):
                        a, b = (j + 1) % 3, (j + 2) % 3
                        jac[c, j] = weights[c] * normal[j]
                        jac[c, 3 + j] = weights[c] * (
                            (points[c, a] - cutlass.Float32(arg_body_trial[world, body, a])) * normal[b]
                            - (points[c, b] - cutlass.Float32(arg_body_trial[world, body, b])) * normal[a]
                        )
                else:
                    assert arg_body_basis is not None
                    for j in cutlass.range(12, unroll_full=True):
                        coefficient = cutlass.Float32(0.0)
                        for k in cutlass.range_constexpr(3):
                            value = cutlass.Float32(arg_body_basis[world, body, k, j])
                            for axis in cutlass.range_constexpr(3):
                                value += material[c, axis] * cutlass.Float32(arg_body_basis[world, body, 3 + 3 * axis + k, j])
                            coefficient += normal[k] * value
                        jac[c, j] = weights[c] * coefficient
    compliance = cutlass.Float32(0.0)
    for c in cutlass.range_constexpr(4):
        unique = cutlass.Boolean(bases[c] >= 0)
        for prior in cutlass.range_constexpr(c):
            if bases[prior] == bases[c]:
                unique = False
        if unique:
            for j in cutlass.range(max(3, dofs), unroll_full=True):
                if j < widths[c]:
                    coefficient = cutlass.Float32(0.0)
                    for other in cutlass.range_constexpr(4):
                        if bases[other] == bases[c]:
                            coefficient += jac[other, j]
                    diagonal = cutlass.Float32(arg_assembly_data_bulk_diagonal[world, bases[c] + j])
                    if diagonal > 0:
                        compliance += coefficient * coefficient / diagonal
    return compliance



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
def _stage_response(pair, key, distance, w, first: cutlass.Int32, known_slot=None, support_given=None, *, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    # Birth/step entry require physical-radius admission. Once admitted,
    # retain the row for this timestep; complementarity owns unloading.
    radius = cutlass.Float32(arg_integration_settings[w, 0])
    for corner in cutlass.range_constexpr(4):
        if pair.ids[corner] >= 0:
            radius += abs(pair.weights[corner]) * cutlass.Float32(arg_integration_scalars[
                w, cutlass.Int32(arg_integration_integers[w, Field.collision_thickness]) + pair.ids[corner]])
    admitted = distance <= radius
    if cutlass.const_expr(known_slot is not None):
        assert known_slot is not None
        admitted = admitted or first == 0
    if admitted:
        _stage_active_response(pair, key, distance, w, known_slot, support_given, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_status=arg_integration_status)



@cute.jit
def _stage_active_response(pair, key, distance, w, known_slot=None, support_given=None, *, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor):
    from vertex_lab.aot.backend import atomic_cas
    from vertex_lab.common.views import leading_slice

    Heads, Geometry = arg_history_response_heads, arg_history_response_geometry
    Count = leading_slice(arg_integration_status, w)
    support = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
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
        prior = atomic_cas(table.iterator + index * cute.get(table.stride, mode=[0]), empty, token)
        if prior == empty or prior == token:
            found = True
            inserted = prior == empty
        else:
            index = (index + 1) % cap
            attempts += 1
    if not found:
        cute.arch.atomic_or(Count.iterator + (2) * cute.get(Count.stride, mode=[0]), cutlass.Int32(1))
    else:
        if cutlass.const_expr(known_slot is not None):
            assert known_slot is not None
            own = known_slot
            current = cutlass.Int32(atomic_cas(Heads.iterator + w * cute.get(Heads.stride, mode=[0]) + (2 * cap + index) * cute.get(Heads.stride, mode=[1]), -1, own))
            done = cutlass.Boolean(current == -1 or current == own)
            while not done:
                old_same = (
                    cutlass.Int32(arg_history_keys[w, 0, current]) == key[0]
                    and cutlass.Int32(arg_history_keys[w, 1, current]) == key[1]
                )
                own_same = (
                    cutlass.Int32(arg_history_keys[w, 0, own]) == key[0]
                    and cutlass.Int32(arg_history_keys[w, 1, own]) == key[1]
                )
                oa, ob = (
                    (cutlass.Float32(arg_history_data[w, 3, current])).bitcast(cutlass.Int32),
                    (cutlass.Float32(arg_history_data[w, 4, current])).bitcast(cutlass.Int32),
                )
                ka, kb = (
                    cutlass.Int32(arg_history_keys[w, 0, current]),
                    cutlass.Int32(arg_history_keys[w, 1, current]),
                )
                sa, sb = support[0], support[1]
                before = sa < oa or (
                    sa == oa
                    and (
                        sb < ob
                        or (
                            sb == ob
                            and (
                                cutlass.Int32(arg_history_keys[w, 0, own]) < ka
                                or (
                                    cutlass.Int32(arg_history_keys[w, 0, own]) == ka
                                    and cutlass.Int32(arg_history_keys[w, 1, own]) < kb
                                )
                            )
                        )
                    )
                )
                if (own_same and not old_same) or (own_same == old_same and before):
                    observed = atomic_cas(Heads.iterator + w * cute.get(Heads.stride, mode=[0]) + (2 * cap + index) * cute.get(Heads.stride, mode=[1]), current, own)
                    done = observed == current
                    current = observed
                else:
                    done = True
        else:
            references = view(
                Geometry,
                (cap * cute.size(Geometry, mode=[2]) // 2,),
                offset=w * cap * cute.size(Geometry, mode=[2]),
                dtype=cutlass.Uint64,
            )
            support_token = (cutlass.Uint64(cutlass.Uint32(support[0])) << 32) | cutlass.Uint64(
                cutlass.Uint32(support[1])
            )
            cute.arch.atomic_min(references.iterator + (index * (cute.size(Geometry, mode=[2]) // 2) + 4) * cute.get(references.stride, mode=[0]), support_token)
        if inserted:
            output = cute.arch.atomic_add(Heads.iterator + (w) * cute.get(Heads.stride, mode=[0]) + (4 * cap) * cute.get(Heads.stride, mode=[1]), cutlass.Int32(1))
            Heads[w, 3 * cap + output] = index
            packet = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
            for h in cutlass.range_constexpr(4):
                packet[h] = pair.weights[h]
            for k in cutlass.range_constexpr(3):
                packet[4 + k] = pair.normal[k]
            packet[7] = distance
            for part in cutlass.range_constexpr(2):
                packet4(Geometry.iterator + w * cute.get(Geometry.stride, mode=[0]) + index * cute.get(Geometry.stride, mode=[1]) + 4 * part * cute.get(Geometry.stride, mode=[2]), packet.iterator + 4 * part, store=True)
            if cutlass.const_expr(pair.points is not None):
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        Geometry[w, index, 10 + 3 * h + k] = pair.points[h, k]



@cute.jit
def _emit_pair(kind, left, right, world, analytic, first: cutlass.Int32, *, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    from vertex_lab.contact.geometry import primitive_pair
    from vertex_lab.contact.geometry import vertex_shape

    I = leading_slice(arg_integration_integers, world)
    shape = cutlass.Boolean(False)
    if analytic and kind == 0:
        sa = vertex_shape(I, left)
        sb = vertex_shape(
            I,
            I[cutlass.Int32(I[Field.surface_tri_indices]) + 3 * right],
        )
        shape = sa >= 0 or sb >= 0
    if analytic and shape:
        pair = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
        primitive_pair(I, left, right, pair, canonical=True)
        _emit_pair_geometry(2, pair[0], pair[1], world, first, primitive=True, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)
    elif kind == 0 or left < right:
        _emit_pair_geometry(kind, left, right, world, first, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)



@cute.jit
def _emit_pair_geometry(kind, left, right, world, first: cutlass.Int32, primitive=False, *, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    from vertex_lab.contact.geometry import primitive_ids
    from vertex_lab.contact.views import ContactGeometryData

    I = leading_slice(arg_integration_integers, world)
    F = leading_slice(arg_integration_scalars, world)
    settings = leading_slice(arg_integration_settings, world)
    count = leading_slice(arg_integration_status, world)
    physical_key = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
    physical_ids, ids = local_arrays(2, (4,), cutlass.Int32)
    weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    distance = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    valid = cutlass.Int32(1)
    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
    if primitive:
        status = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        primitive_ids(I, left, right, ids)
        _primitive_distance(
            world,
            left,
            right,
            ContactGeometryData(
                ids, weights, normal, points, distance, status, physical_key
            ), source_integers=arg_integration_integers, source_scalars=arg_integration_scalars, source_positions=arg_integration_positions, source_pose=arg_body_anchor)
        valid = cutlass.Int32(status[0] == 1)
        if valid == 0:
            cute.arch.atomic_or(count.iterator + (2) * cute.get(count.stride, mode=[0]), cutlass.Int32(32))
    else:
        x, lo, hi = local_arrays(3, (4, 3), cutlass.Float32)
        ownership = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
        valid = cutlass.Int32(_prepare_mesh(
                world, kind, left, right, ids, x, lo, hi, ownership, canonical=True, source_integers=arg_integration_integers, source_scalars=arg_integration_scalars, source_positions=arg_integration_positions))
        for k in cutlass.range_constexpr(3):
            if kind == 0:
                if (
                    lo[0, k]
                    > max(hi[1, k], max(hi[2, k], hi[3, k])) + settings[1]
                    or hi[0, k]
                    < min(lo[1, k], min(lo[2, k], lo[3, k])) - settings[1]
                ):
                    valid = 0
            elif (
                min(lo[0, k], lo[1, k]) > max(hi[2, k], hi[3, k]) + settings[1]
                or max(hi[0, k], hi[1, k])
                < min(lo[2, k], lo[3, k]) - settings[1]
            ):
                valid = 0
        if valid != 0:
            _physical_mesh_geometry(
                world,
                kind,
                left,
                right,
                x,
                ids,
                physical_key,
                physical_ids,
                weights,
                normal,
                distance, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions)
    if valid != 0:
        if distance[0] < settings[1]:
            if distance[0] > 1e-12 * cutlass.Float32(F[cutlass.Int32(I[Field.length_scale])]) and (
                primitive or kind == 0 or left < right
            ):
                pair = ContactPairData(
                    ids if primitive else physical_ids,
                    weights,
                    normal,
                    points if primitive else None,
                    kind=kind,
                    left=left,
                    right=right,
                )
                _stage_response(pair, physical_key, distance[0], world, first, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)



@cute.jit
def _write_slot_contact(pair, row, world, matched_slot, first: cutlass.Int32, *, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor):

    I = leading_slice(arg_integration_integers, world)
    slot = matched_slot
    arg_history_rows[world, row] = slot
    rekey = (
        cutlass.Int32(arg_history_keys[world, 0, slot]) != pair.left
        or cutlass.Int32(arg_history_keys[world, 1, slot]) != pair.right
    )
    arg_history_seen[world, slot] = (-cutlass.Int32(arg_history_control[world, 0]) if rekey else cutlass.Int32(arg_history_control[world, 0]))
    if rekey:
        # Both representations refer to the same geometric carrier. Its
        # first side fixes orientation even when a closest endpoint changes.
        edge_base = cutlass.Int32(I[cutlass.Int32(I[Field.contact_features])])
        shape_base = cutlass.Int32(I[cutlass.Int32(I[Field.contact_features]) + 2])
        carrier = (cutlass.Float32(arg_history_data[world, 3, slot])).bitcast(cutlass.Int32)
        if carrier < shape_base:
            left0 = cutlass.Int32(carrier)
            left1 = cutlass.Int32(-1)
            if carrier >= edge_base:
                left0 = cutlass.Int32(I[
                    cutlass.Int32(I[Field.surface_edge_indices]) + 4 * (carrier - edge_base) + 2
                ])
                left1 = cutlass.Int32(I[
                    cutlass.Int32(I[Field.surface_edge_indices]) + 4 * (carrier - edge_base) + 3
                ])
            old_left = (
                cutlass.Int32(arg_history_ids[world, 0, slot]) == left0
                or cutlass.Int32(arg_history_ids[world, 0, slot]) == left1
            )
            new_left = pair.ids[0] == left0 or pair.ids[0] == left1
            if old_left != new_left:
                for k in cutlass.range_constexpr(3):
                    arg_history_state[world, slot, k] = -cutlass.Float32(arg_history_state[
                        world, slot, k
                    ])
                    arg_history_state[world, slot, 4 + k] = -cutlass.Float32(arg_history_state[
                        world, slot, 4 + k
                    ])
        arg_history_keys[world, 0, slot], arg_history_keys[world, 1, slot] = (
            pair.left,
            pair.right,
        )
        for h in cutlass.range_constexpr(4):
            arg_history_ids[world, h, slot] = pair.ids[h]
        cute.arch.atomic_or(arg_history_control.iterator + (world) * cute.get(arg_history_control.stride, mode=[0]) + (3) * cute.get(arg_history_control.stride, mode=[1]), cutlass.Int32(1))
    _publish_geometry(world, pair, slot, 0, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)



@cute.jit
def _publish_response(w, row, analytic, first: cutlass.Int32, *, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor):

    Geometry, Heads = arg_history_response_geometry, arg_history_response_heads
    I = leading_slice(arg_integration_integers, w)
    cap = cute.size(Geometry, mode=[1])
    source = cutlass.Int32(Heads[w, 3 * cap + row])
    a, b = cutlass.Int32(Heads[w, 2 * source]), cutlass.Int32(Heads[w, 2 * source + 1])
    matched = cutlass.Int32(Heads[w, 2 * cap + source])
    if matched < 0:
        birth = cute.arch.atomic_add(arg_history_control.iterator + (w) * cute.get(arg_history_control.stride, mode=[0]) + (2) * cute.get(arg_history_control.stride, mode=[1]), cutlass.Int32(1))
        arg_history_births[w, birth] = row
        arg_history_rows[w, row] = -2 - source
        cute.arch.atomic_or(arg_history_control.iterator + (w) * cute.get(arg_history_control.stride, mode=[0]) + (3) * cute.get(arg_history_control.stride, mode=[1]), cutlass.Int32(1))
    else:
        ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
        weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        packet = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        for part in cutlass.range_constexpr(2):
            packet4(packet.iterator + 4 * part, Geometry.iterator + w * cute.get(Geometry.stride, mode=[0]) + source * cute.get(Geometry.stride, mode=[1]) + 4 * part * cute.get(Geometry.stride, mode=[2]))
        _feature_ids(w, a, b, ids, analytic=analytic, source_integers=arg_integration_integers)
        for h in cutlass.range_constexpr(4):
            weights[h] = packet[h]
        for k in cutlass.range_constexpr(3):
            normal[k] = packet[4 + k]
        if (a >= cutlass.Int32(I[cutlass.Int32(I[Field.contact_features]) + 2]) if cutlass.const_expr(analytic) else False):
            if cutlass.const_expr(analytic):
                points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
                for h in cutlass.range_constexpr(4):
                    for k in cutlass.range_constexpr(3):
                        points[h, k] = Geometry[w, source, 10 + 3 * h + k]
                pair = ContactPairData(
                    ids, weights, normal, points, kind=2, left=a, right=b
                )
                _write_slot_contact(pair, row, w, matched, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_control=arg_history_control, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_rows=arg_history_rows, arg_history_seen=arg_history_seen, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)
        else:
            pair = ContactPairData(ids, weights, normal, kind=0, left=a, right=b)
            _write_slot_contact(pair, row, w, matched, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_control=arg_history_control, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_rows=arg_history_rows, arg_history_seen=arg_history_seen, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)

        _release_response(w, source, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads)



@cute.jit
def _finish_point(world, row, q_world, positions=None, analytic=False, *, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor):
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
        history_packet = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        for packet in cutlass.range_constexpr(2):
            packet4(history_packet.iterator + 4 * packet, State.iterator + world * cute.get(State.stride, mode=[0]) + slot * cute.get(State.stride, mode=[1]) + 4 * packet * cute.get(State.stride, mode=[2]))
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
                cute.arch.atomic_or(Counts.iterator + (world) * cute.get(Counts.stride, mode=[0]) + (2) * cute.get(Counts.stride, mode=[1]), cutlass.Int32(2))
                # MotoSim episode lifetime, independent of AVBD warmstart gamma.
        history_packet[7] = (1.0 if fn > 0 else history_packet[7] * EPISODE_DECAY)
        if not abs(history_packet[3]) < cutlass.Float32(float("inf")):
            cute.arch.atomic_or(Counts.iterator + (world) * cute.get(Counts.stride, mode=[0]) + (2) * cute.get(Counts.stride, mode=[1]), cutlass.Int32(2))

        for packet in cutlass.range_constexpr(2):
            packet4(
                State.iterator + world * cute.get(State.stride, mode=[0]) + slot * cute.get(State.stride, mode=[1]) + 4 * packet * cute.get(State.stride, mode=[2]),
                history_packet.iterator + 4 * packet,
                store=True,
            )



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
        pair_geometry(
            (0 if key[0] < edge else 1),
            x,
            weights,
            normal,
            distance,
        )
        _reduce_key(w, key, ids, weights, source_integers=arg_integration_integers)
        _finish_mesh_geometry(w, key, ids, weights, normal, distance, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions)



@cute.jit
def _persistent_contact(w, row, first: cutlass.Int32, primitive=False, *, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor):
    I = leading_slice(arg_integration_integers, w)
    slot = cutlass.Int32(arg_history_previous[w, row])
    key, support = local_arrays(2, (2,), cutlass.Int32)
    support[0], support[1] = (
        (cutlass.Float32(arg_history_data[w, 3, slot])).bitcast(cutlass.Int32),
        (cutlass.Float32(arg_history_data[w, 4, slot])).bitcast(cutlass.Int32),
    )
    key[0], key[1] = support[0], support[1]
    ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    distance = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
    status = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    status[0] = 1
    meta = cutlass.Int32(I[Field.contact_features])
    shape = cutlass.Int32(I[meta + 2])
    if primitive:
        _feature_ids(w, key[0], key[1], ids, analytic=True, source_integers=arg_integration_integers)
        _primitive_distance(
            w,
            key[0] - shape,
            (key[1] - shape if key[1] >= shape else -1),
            ContactGeometryData(
                ids, weights, normal, points, distance, status, key
            ),
            feature=ids, source_integers=arg_integration_integers, source_scalars=arg_integration_scalars, source_positions=arg_integration_positions, source_pose=arg_body_anchor)
        if status[0] == 3:
            cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(32))
    else:
        _mesh_geometry(w, key, ids, weights, normal, distance, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions)
    if status[0] != 3 and (
        first == 0 or distance[0] < cutlass.Float32(arg_integration_settings[w, 1])
    ):
        if (
            (status[0] == 2)
            if primitive
            else (
                distance[0]
                <= 1e-12
                * cutlass.Float32(arg_integration_scalars[
                    w, cutlass.Int32(arg_integration_integers[0, Field.length_scale])
                ])
            )
        ):
            key[0], key[1] = (
                cutlass.Int32(arg_history_keys[w, 0, slot]),
                cutlass.Int32(arg_history_keys[w, 1, slot]),
            )
            for h in cutlass.range_constexpr(4):
                ids[h] = cutlass.Int32(arg_history_ids[w, h, slot])
                weights[h] = cutlass.Float32(arg_history_weights[w, h, slot])
                if primitive:
                    for k in cutlass.range_constexpr(3):
                        points[h, k] = cutlass.Float32(arg_history_data[w, 20 + 3 * h + k, slot])
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(arg_history_state[w, slot, 4 + k])
        pair = ContactPairData(
            ids,
            weights,
            normal,
            points if primitive else None,
            kind=2 if primitive else 0,
            left=key[0],
            right=key[1],
        )
        _stage_response(
            pair, key, distance[0], w, first, known_slot=slot, support_given=support, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)



@cute.jit
def _publish_geometry(world, pair, slot, born, first: cutlass.Int32, *, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor):
    rho = cutlass.Float32(arg_integration_settings[world, 0])
    for corner in cutlass.range_constexpr(4):
        if pair.ids[corner] >= 0:
            rho += abs(pair.weights[corner]) * cutlass.Float32(arg_integration_scalars[
                world, cutlass.Int32(arg_integration_integers[world, Field.collision_thickness]) + pair.ids[corner]])
    prior, markers = None, None
    if cutlass.const_expr(pair.points is not None):
        if cutlass.const_expr(arg_body_prior is None):
            raise ValueError("Analytic contact requires prior body poses")
        assert arg_body_prior is not None
        ids = pair.ids
        points = pair.points
        I, F = arg_integration_integers, arg_integration_scalars
        markers = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
        prior = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        for h in cutlass.range_constexpr(4):
            markers[h] = 0
            if ids[h] >= 0:
                if h == 0 or (
                    h == 1
                    and cutlass.Int32(arg_history_keys[world, 1, slot])
                    >= cutlass.Int32(I[world, cutlass.Int32(I[world, Field.contact_features]) + 2])
                ):
                    body = cutlass.Int32(I[world, cutlass.Int32(I[world, Field.vertex_body]) + ids[h]])
                    markers[h] = body + 1
                    quat = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                    R = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                    for k in cutlass.range_constexpr(4):
                        quat[k] = arg_body_prior[world, body, 3 + k]
                    quaternion_matrix(quat, R)
                    for k in cutlass.range_constexpr(3):
                        prior[h, k] = arg_body_prior[world, body, k]
                        for j in cutlass.range_constexpr(3):
                            prior[h, k] += R[k, j] * points[h, j]
                else:
                    for k in cutlass.range_constexpr(3):
                        prior[h, k] = cutlass.Float32(F[
                            world, cutlass.Int32(I[world, Field.old_q]) + 3 * ids[h] + k
                        ])
    normal, ids, weights = pair.normal, pair.ids, pair.weights
    local_points = pair.points
    I, F, Settings = (
        arg_integration_integers,
        arg_integration_scalars,
        arg_integration_settings,
    )
    layout = view(I, (cute.size(I, mode=[1]),), dtype=cutlass.Int32)
    Ids, Weights, Data, State = (
        arg_history_ids,
        arg_history_weights,
        arg_history_data,
        arg_history_state,
    )
    Degrees = arg_degrees
    history_packet = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
    if born != 0:
        for k in cutlass.range_constexpr(8):
            history_packet[k] = 0.0
        history_packet[7] = 1.0
    else:
        for packet in cutlass.range_constexpr(2):
            packet4(history_packet.iterator + 4 * packet, State.iterator + world * cute.get(State.stride, mode=[0]) + slot * cute.get(State.stride, mode=[1]) + 4 * packet * cute.get(State.stride, mode=[2]))
    mu = cutlass.Float32(Settings[world, 2])
    eta = cutlass.Float32(Settings[world, 3])
    if cute.size(Data, mode=[1]) > 16:
        for corner in cutlass.range_constexpr(4):
            if cutlass.const_expr(local_points is None):
                Data[world, 16 + corner, slot] = 0.0
            else:
                assert markers is not None
                Data[world, 16 + corner, slot] = cutlass.Float32(markers[corner])
                for k in cutlass.range_constexpr(3):
                    Data[world, 20 + 3 * corner + k, slot] = local_points[corner, k]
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
        if vertex >= 0:
            cute.arch.atomic_add(Degrees.iterator + (world) * cute.get(Degrees.stride, mode=[0]) + (vertex + 1) * cute.get(Degrees.stride, mode=[1]), cutlass.Int32(1))
            for k in cutlass.range_constexpr(3):
                if cutlass.const_expr(prior is None):
                    coordinate = cutlass.Float32(F[world, cutlass.Int32(layout[Field.old_q]) + 3 * vertex + k])
                else:
                    assert prior is not None
                    coordinate = prior[corner, k]
                weighted_old[k] += weight * coordinate
    for k in cutlass.range_constexpr(3):
        Data[world, k, slot] = weighted_old[k]
        history_packet[4 + k] = normal[k]
    if cutlass.Int32(I[world, Field.contact_area_enabled]) != 0:
        for a in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                if b >= a:
                    Data[world, 6 + sym_index(a, b, 3), slot] = (
                        normal[a] * normal[b]
                    )
    Data[world, 12, slot] = mu
    Data[world, 13, slot] = eta / cutlass.Float32(F[world, cutlass.Int32(layout[Field.dt])])
    Data[world, 14, slot] = 0.0
    Data[world, 15, slot] = rho

    for packet in cutlass.range_constexpr(2):
        packet4(
            State.iterator + world * cute.get(State.stride, mode=[0]) + slot * cute.get(State.stride, mode=[1]) + 4 * packet * cute.get(State.stride, mode=[2]), history_packet.iterator + 4 * packet, store=True
        )



@cute.jit
def _allocate_slot(source, world, row, result, *, arg_history_control: cute.Tensor, arg_history_free: cute.Tensor, arg_history_free_count: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_integration_status: cute.Tensor):
    FreeCount, Free, Rows, Seen = (
        arg_history_free_count,
        arg_history_free,
        arg_history_rows,
        arg_history_seen,
    )
    Control, History, Keys = (
        arg_history_control,
        arg_history_state,
        arg_history_keys,
    )
    Heads, Counts = arg_history_response_heads, arg_integration_status
    result[0] = -1
    available = cute.arch.atomic_add(FreeCount.iterator + (world) * cute.get(FreeCount.stride, mode=[0]), cutlass.Int32(-1))
    if available > 0:
        slot = Free[world, available - 1]
        Rows[world, row] = slot
        Seen[world, slot] = Control[world, 0]
        History[world, slot, 7] = 1.0
        for k in cutlass.range_constexpr(2):
            Keys[world, k, slot] = cutlass.Int32(Heads[world, 2 * source + k])
        result[0] = slot
    else:
        cute.arch.atomic_or(Counts.iterator + (world) * cute.get(Counts.stride, mode=[0]) + (2) * cute.get(Counts.stride, mode=[1]), cutlass.Int32(1))



@cute.jit
def _publish_candidate_birth(source, world, slot, first: cutlass.Int32, *, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor):
    Geometry = arg_history_response_geometry
    arg_history_data[world, 3, slot] = Geometry[world, source, 9]
    arg_history_data[world, 4, slot] = Geometry[world, source, 8]
    ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
    weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    integers = view(
        arg_integration_integers,
        (cute.size(arg_integration_integers, mode=[1]),),
        offset=world * cute.size(arg_integration_integers, mode=[1]),
        dtype=cutlass.Int32,
    )
    _feature_ids(
        world,
        cutlass.Int32(arg_history_keys[world, 0, slot]),
        cutlass.Int32(arg_history_keys[world, 1, slot]),
        ids,
        analytic=cutlass.const_expr(arg_body_prior is not None), source_integers=arg_integration_integers)
    for h in cutlass.range_constexpr(4):
        weights[h] = Geometry[world, source, h]
    for k in cutlass.range_constexpr(3):
        normal[k] = Geometry[world, source, 4 + k]
    if (cutlass.Int32(arg_history_keys[world, 0, slot]) >= integers[integers[Field.contact_features] + 2] if cutlass.const_expr(arg_body_prior is not None) else False):
        if cutlass.const_expr(arg_body_prior is not None):
            assert arg_body_prior is not None
            points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
            for h in cutlass.range_constexpr(4):
                for k in cutlass.range_constexpr(3):
                    points[h, k] = Geometry[world, source, 10 + 3 * h + k]
            _publish_geometry(
                world,
                ContactGeometryData(ids, weights, normal, points),
                slot,
                1,
                first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)
    else:
        _publish_geometry(
            world,
            ContactGeometryData(ids, weights, normal),
            slot,
            1,
            first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)



@cute.jit
def _birth_slots(world, bx, birth_jobs: cutlass.Int32, first: cutlass.Int32, *, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_free: cute.Tensor, arg_history_free_count: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor):
    jobs, tile = birth_jobs, 128
    heads, Counts = arg_history_response_heads, arg_integration_status
    for step in cutlass.range(cute.ceil_div(cutlass.Int32(arg_history_control[world, 2]), jobs * tile)):
        j = cute.arch.thread_idx()[0]
        birth = (step * jobs + bx) * tile + j
        if birth < cutlass.Int32(arg_history_control[world, 2]):
            row = cutlass.Int32(arg_history_births[world, birth])
            source = cutlass.Int32(-2 - cutlass.Int32(arg_history_rows[world, row]))
            allocated = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
            _allocate_slot(source, world, row, allocated, arg_history_control=arg_history_control, arg_history_free=arg_history_free, arg_history_free_count=arg_history_free_count, arg_history_keys=arg_history_keys, arg_history_response_heads=arg_history_response_heads, arg_history_rows=arg_history_rows, arg_history_seen=arg_history_seen, arg_history_state=arg_history_state, arg_integration_status=arg_integration_status)
            if allocated[0] >= 0:
                _publish_candidate_birth(source, world, allocated[0], first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_response_geometry=arg_history_response_geometry, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)
            _release_response(world, source, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads)
    if bx == 0:
        arg_history_control[world, 1] = min(
            Counts[world, 1], cute.size(arg_history_keys, mode=[2])
        )
        heads[world, 4 * cute.size(arg_history_keys, mode=[2])] = 0



@cute.jit
def _release_response(world, entry, *, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor):
    """Unique last consumer resets atomics; the next producer overwrites payload."""
    Heads, Geometry = arg_history_response_heads, arg_history_response_geometry
    cap = cute.size(Geometry, mode=[1])
    keys = view(
        Heads, (2 * cap + 1,), offset=world * cute.size(Heads, mode=[1]), dtype=cutlass.Uint64
    )
    carriers = view(
        Geometry,
        (cap * cute.size(Geometry, mode=[2]) // 2,),
        offset=world * cap * cute.size(Geometry, mode=[2]),
        dtype=cutlass.Uint64,
    )
    empty = (cutlass.Int64(-1)).bitcast(cutlass.Uint64)
    keys[entry] = empty
    Heads[world, 2 * cap + entry] = -1
    carriers[entry * (cute.size(Geometry, mode=[2]) // 2) + 4] = empty



@cute.jit
def _opponent(w, slot, corner, *, arg_history_ids: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor):
    I = arg_integration_integers
    Ids, Weights = arg_history_ids, arg_history_weights
    layout = view(I, (cute.size(I, mode=[1]),), dtype=cutlass.Int32)
    component = cutlass.Int32(-1)
    for j in cutlass.range_constexpr(4):
        v = cutlass.Int32(Ids[w, j, slot])
        if v >= 0 and cutlass.Float32(Weights[w, j, slot]) * cutlass.Float32(Weights[w, corner, slot]) < 0:
            component = cutlass.Int32(I[w, cutlass.Int32(layout[Field.contact_component]) + v])
    return component



@cute.jit
def _publish_contact_inputs(response, w, e, soft, *, arg_history_ids: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor):
    Inputs = arg_inputs
    numeric_slots = arg_history_numeric_slots
    packed = cute.make_rmem_tensor(cute.make_layout((20,)), cutlass.Float32)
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
    if (
        response[0] != 0 or response[1] != 0 or response[2] != 0
        or nonzero_curvature
    ):
        contributes = cutlass.Boolean(False)
        for corner in cutlass.range_constexpr(4):
            vertex = (packed[corner]).bitcast(cutlass.Int32)
            if vertex >= 0 and vertex < soft and packed[4 + corner] != 0:
                contributes = True
        if contributes:
            at = cute.arch.atomic_add(numeric_slots.iterator + (w) * cute.get(numeric_slots.stride, mode=[0]) + (cute.size(Inputs, mode=[1])) * cute.get(numeric_slots.stride, mode=[1]), cutlass.Int32(1))
            numeric_slots[w, at] = e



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
def _finish_mesh_geometry(world, key, ids, weights, normal, distance, *, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor):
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
def _physical_mesh_geometry(world, kind, left, right, x, source_ids, key, ids, weights, normal, distance, *, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor):
    # Classify nearest features first; normalize only the final canonical separation.
    pair_geometry(kind, x, weights, normal, distance)
    _classify(world, kind, left, right, source_ids, weights, key, source_integers=arg_integration_integers)
    for h in cutlass.range_constexpr(4):
        ids[h] = source_ids[h]
    _finish_mesh_geometry(world, key, ids, weights, normal, distance, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions)



@cute.jit
def _evaluate_response_values(x, data, state, episode, result, form, compliance, tangent_compliance, width=0.0):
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
        normal, slip, lam, depth, mu, fc, form, compliance, tangent_compliance, hessian, width
    )
    active = dot(fc, normal) > 0
    for k in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(k,3):
            result[3+sym_index(k,j,3)] = episode*(hessian[k,j]+(eta*normal[k]*normal[j] if active and ns<0 else 0.0))
    for k in cutlass.range_constexpr(3):
        if active and ns < 0:
            fc[k] += -eta * ns * normal[k]
        result[k] = episode * fc[k]

        # SPDX-License-Identifier: Apache-2.0
        # ruff: noqa: E741




@cute.kernel
def _evaluate_planes(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_mpm_mapped: Optional[cute.Tensor], arg_mpm_weights: Optional[cute.Tensor], arg_mpm_grid_ids: Optional[cute.Tensor], arg_mpm_layout: Optional[cute.Tensor], arg_assembly_data_bulk_diagonal: cute.Tensor, arg_assembly_data_diagnostic: cute.Tensor, arg_body_basis: Optional[cute.Tensor], arg_body_points: Optional[cute.Tensor], arg_body_trial: Optional[cute.Tensor], arg_integration_integers: cute.Tensor, arg_integration_trial: cute.Tensor, arg_plane_data_active: cute.Tensor, arg_plane_data_compliance: cute.Tensor, arg_plane_data_state: cute.Tensor, arg_plane_data_table: cute.Tensor, arg_plane_data_tangent_compliance: cute.Tensor):
    if cutlass.const_expr(dofs != 0):
        assert arg_body_trial is not None
    if cutlass.const_expr(dofs == 12):
        assert arg_body_points is not None and arg_body_basis is not None
    if cutlass.const_expr(arg_plane_data_compliance is None or arg_plane_data_tangent_compliance is None):
        raise ValueError("Plane response requires compliance storage")
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    v = block * 128 + cute.arch.thread_idx()[0]
    if v < cute.size(arg_integration_trial, mode=[1]):
        soft = cutlass.Int32(arg_integration_integers[world, Field.soft_vertex_count]) if dofs else cute.size(arg_integration_trial, mode=[1])
        for p in cutlass.range(cute.size(arg_plane_data_table, mode=[1])):
            arg_plane_data_compliance[p, v, world] = 0.0
            for j in cutlass.range_constexpr(2):
                arg_plane_data_tangent_compliance[p,v,j,world] = 0.0
            if arg_plane_data_active[p, v, world] != 0:
                ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
                material = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
                point, local = local_arrays(2)
                for c in cutlass.range_constexpr(4):
                    ids[c] = v if c == 0 else -1
                    weights[c] = cutlass.Float32(c == 0)
                    for k in cutlass.range_constexpr(3):
                        points[c, k], material[c, k] = 0.0, 0.0
                for k in cutlass.range_constexpr(3):
                    normal[k] = arg_plane_data_table[world, p, k]
                    point[k] = cutlass.Float32(arg_integration_trial[world, v, k])
                    local[k] = 0.0
                if cutlass.const_expr(dofs):
                    if v >= soft:
                        if cutlass.const_expr(dofs == 12):
                            assert arg_body_points is not None
                            for k in cutlass.range_constexpr(3):
                                local[k] = cutlass.Float32(arg_body_points[v - soft, k, world])
                        if cutlass.const_expr(analytic):
                            if cutlass.Float32(arg_plane_data_state[p, v, 7, world]) > 0:
                                body = cutlass.Int32(arg_integration_integers[world, cutlass.Int32(arg_integration_integers[world, Field.vertex_body]) + v])
                                for k in cutlass.range_constexpr(3):
                                    local[k] = arg_plane_data_state[p, v, 4 + k, world]
                                transform_point(arg_body_trial, world, body, local, point, dofs == 12)
                for k in cutlass.range_constexpr(3):
                    points[0, k], material[0, k] = point[k], local[k]
                if cutlass.const_expr(arg_mpm_mapped is not None):
                    assert arg_mpm_weights is not None and arg_mpm_grid_ids is not None and arg_mpm_layout is not None
                    compliance = _mpm_compliance(world, ids, weights, normal, points, dofs, arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                else:
                    compliance = _normal_compliance(world, ids, weights, normal, points, material, dofs, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_basis=arg_body_basis, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                if cute.math.isfinite(compliance) and compliance >= 0:
                    arg_plane_data_compliance[p, v, world] = compliance
                    basis = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float32)
                    axis = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    contact_frame(normal, basis)
                    for j in cutlass.range_constexpr(2):
                        for k in cutlass.range_constexpr(3):
                            axis[k] = basis[j+1,k]
                        if cutlass.const_expr(arg_mpm_mapped is not None):
                            assert arg_mpm_weights is not None and arg_mpm_grid_ids is not None and arg_mpm_layout is not None
                            st = _mpm_compliance(world, ids, weights, axis, points, dofs, arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                        else:
                            st = _normal_compliance(world, ids, weights, axis, points, material, dofs, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_basis=arg_body_basis, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                        arg_plane_data_tangent_compliance[p,v,j,world] = st
                        if not cute.math.isfinite(st) or st < 0:
                            cute.arch.atomic_or(arg_assembly_data_diagnostic.iterator + (world) * cute.get(arg_assembly_data_diagnostic.stride, mode=[0]) + (0) * cute.get(arg_assembly_data_diagnostic.stride, mode=[1]), cutlass.Int32(2))
                else:
                    cute.arch.atomic_or(arg_assembly_data_diagnostic.iterator + (world) * cute.get(arg_assembly_data_diagnostic.stride, mode=[0]) + (0) * cute.get(arg_assembly_data_diagnostic.stride, mode=[1]), cutlass.Int32(2))



@variants((0, False), (6, False), (6, True), (12, False), (12, True))
@cute.jit
def evaluate_planes(
    dofs: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_assembly_data_bulk_diagonal: cute.Tensor,
    arg_assembly_data_diagnostic: cute.Tensor,
    arg_body_basis: Optional[cute.Tensor],
    arg_body_points: Optional[cute.Tensor],
    arg_body_trial: Optional[cute.Tensor],
    arg_integration_integers: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    arg_plane_data_active: cute.Tensor,
    arg_plane_data_compliance: cute.Tensor,
    arg_plane_data_state: cute.Tensor,
    arg_plane_data_table: cute.Tensor,
    arg_plane_data_tangent_compliance: cute.Tensor,
    stream: cuda.CUstream,
):
    _evaluate_planes(dofs, analytic, None, None, None, None, arg_assembly_data_bulk_diagonal, arg_assembly_data_diagnostic, arg_body_basis, arg_body_points, arg_body_trial, arg_integration_integers, arg_integration_trial, arg_plane_data_active, arg_plane_data_compliance, arg_plane_data_state, arg_plane_data_table, arg_plane_data_tangent_compliance).launch(grid=[cute.ceil_div(cute.size(arg_integration_trial, mode=[1]), 128), cute.size(arg_integration_trial, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _evaluate_mesh(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_area_weight: cute.Tensor, arg_mpm_mapped: Optional[cute.Tensor], arg_mpm_weights: Optional[cute.Tensor], arg_mpm_grid_ids: Optional[cute.Tensor], arg_mpm_layout: Optional[cute.Tensor], arg_assembly_data_bulk_diagonal: cute.Tensor, arg_assembly_data_diagnostic: cute.Tensor, arg_body_basis: Optional[cute.Tensor], arg_body_points: Optional[cute.Tensor], arg_body_trial: Optional[cute.Tensor], arg_compliance: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_tangent_compliance: cute.Tensor):
    if cutlass.const_expr(dofs != 0):
        assert arg_body_trial is not None
    if cutlass.const_expr(dofs == 12):
        assert arg_body_points is not None and arg_body_basis is not None
    jobs = min(cute.ceil_div(cute.size(arg_history_rows, mode=[1]), 128), max(1, 128 // cute.size(arg_integration_status, mode=[0])))
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    soft = cutlass.Int32(arg_integration_integers[world, Field.soft_vertex_count]) if dofs else cute.size(arg_integration_trial, mode=[1])
    for chunk in cutlass.range(cute.ceil_div(min(cutlass.Int32(arg_integration_status[world, 1]), cute.size(arg_history_rows, mode=[1])), jobs * 128)):
        lane = cute.arch.thread_idx()[0]
        row = (chunk * jobs + block) * 128 + lane
        if row < min(cutlass.Int32(arg_integration_status[world, 1]), cute.size(arg_history_rows, mode=[1])):
            slot = cutlass.Int32(arg_history_rows[world, row])
            if slot >= 0:
                ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
                material = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
                data = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Float32)
                state = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                x, normal = local_arrays(2)
                response = cute.make_rmem_tensor(cute.make_layout((9,)), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    x[k] = 0.0
                    normal[k] = cutlass.Float32(arg_history_state[world, slot, 4 + k])
                for c in cutlass.range_constexpr(4):
                    ids[c] = cutlass.Int32(arg_history_ids[world, c, slot])
                    weights[c] = cutlass.Float32(arg_history_weights[world, c, slot])
                    point, local = local_arrays(2)
                    for k in cutlass.range_constexpr(3):
                        point[k], local[k] = 0.0, 0.0
                    if ids[c] >= 0:
                        for k in cutlass.range_constexpr(3):
                            point[k] = arg_integration_trial[world, ids[c], k]
                        if cutlass.const_expr(dofs == 12):
                            if ids[c] >= soft:
                                assert arg_body_points is not None
                                for k in cutlass.range_constexpr(3):
                                    local[k] = arg_body_points[ids[c] - soft, k, world]
                        if cutlass.const_expr(analytic):
                            owner = cutlass.Int32(arg_history_data[world, 16 + c, slot]) - 1
                            if owner >= 0:
                                for k in cutlass.range_constexpr(3):
                                    local[k] = cutlass.Float32(arg_history_data[world, 20 + 3 * c + k, slot])
                                transform_point(arg_body_trial, world, owner, local, point, dofs == 12)
                        for k in cutlass.range_constexpr(3):
                            x[k] += weights[c] * point[k]
                    for k in cutlass.range_constexpr(3):
                        points[c, k], material[c, k] = point[k], local[k]
                for k in cutlass.range_constexpr(16):
                    data[k] = cutlass.Float32(arg_history_data[world, k, slot])
                for k in cutlass.range_constexpr(3):
                    data[3 + k] = normal[k]
                for k in cutlass.range_constexpr(4):
                    state[k] = cutlass.Float32(arg_history_state[world, slot, k])
                area = cutlass.Float32(1.0)
                if cutlass.Int32(arg_integration_integers[world, Field.contact_area_enabled]) != 0:
                    area = cutlass.Float32(arg_area_weight[world, slot])
                if cutlass.const_expr(arg_mpm_mapped is not None):
                    assert arg_mpm_weights is not None and arg_mpm_grid_ids is not None and arg_mpm_layout is not None
                    compliance = _mpm_compliance(world, ids, weights, normal, points, dofs, arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                else:
                    compliance = _normal_compliance(world, ids, weights, normal, points, material, dofs, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_basis=arg_body_basis, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                arg_compliance[world, slot] = area * compliance
                for k in cutlass.range_constexpr(9):
                    response[k] = 0.0
                if compliance > 0 and area > 0 and cute.math.isfinite(compliance):
                    basis = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float32)
                    axis = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                    contact_frame(normal, basis)
                    for j in cutlass.range_constexpr(2):
                        for k in cutlass.range_constexpr(3):
                            axis[k] = basis[j+1,k]
                        if cutlass.const_expr(arg_mpm_mapped is not None):
                            assert arg_mpm_weights is not None and arg_mpm_grid_ids is not None and arg_mpm_layout is not None
                            st[j] = area*_mpm_compliance(world, ids, weights, axis, points, dofs, arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                        else:
                            st[j] = area*_normal_compliance(world, ids, weights, axis, points, material, dofs, arg_assembly_data_bulk_diagonal=arg_assembly_data_bulk_diagonal, arg_body_basis=arg_body_basis, arg_body_trial=arg_body_trial, arg_integration_integers=arg_integration_integers, arg_integration_trial=arg_integration_trial)
                        arg_tangent_compliance[world,slot,j] = st[j]
                        if not cute.math.isfinite(st[j]) or st[j] < 0:
                            cute.arch.atomic_or(arg_assembly_data_diagnostic.iterator + (world) * cute.get(arg_assembly_data_diagnostic.stride, mode=[0]) + (0) * cute.get(arg_assembly_data_diagnostic.stride, mode=[1]), cutlass.Int32(2))
                    _evaluate_response_values(
                        x, data, state, cutlass.Float32(arg_history_state[world, slot, 7]), response,
                        cutlass.Int32(arg_integration_integers[world, Field.contact_normal_form]), area * compliance, st,
                        mesh_soft_contact_width(arg_integration_integers, world, ids, weights))
                    for k in cutlass.range_constexpr(9):
                        response[k] *= area
                elif not cute.math.isfinite(compliance) or compliance < 0:
                    cute.arch.atomic_or(arg_assembly_data_diagnostic.iterator + (world) * cute.get(arg_assembly_data_diagnostic.stride, mode=[0]) + (0) * cute.get(arg_assembly_data_diagnostic.stride, mode=[1]), cutlass.Int32(2))
                _publish_contact_inputs(response, world, slot, soft, arg_history_ids=arg_history_ids, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs)



@variants((0, False), (6, False), (6, True), (12, False), (12, True))
@cute.jit
def evaluate_mesh(
    dofs: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_area_weight: cute.Tensor,
    arg_assembly_data_bulk_diagonal: cute.Tensor,
    arg_assembly_data_diagnostic: cute.Tensor,
    arg_body_basis: Optional[cute.Tensor],
    arg_body_points: Optional[cute.Tensor],
    arg_body_trial: Optional[cute.Tensor],
    arg_compliance: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_numeric_slots: cute.Tensor,
    arg_history_rows: cute.Tensor,
    arg_history_state: cute.Tensor,
    arg_history_weights: cute.Tensor,
    arg_inputs: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    arg_tangent_compliance: cute.Tensor,
    stream: cuda.CUstream,
):
    _evaluate_mesh(dofs, analytic, arg_area_weight, None, None, None, None, arg_assembly_data_bulk_diagonal, arg_assembly_data_diagnostic, arg_body_basis, arg_body_points, arg_body_trial, arg_compliance, arg_history_data, arg_history_ids, arg_history_numeric_slots, arg_history_rows, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_status, arg_integration_trial, arg_tangent_compliance).launch(grid=[min(cute.ceil_div(cute.size(arg_history_rows, mode=[1]), 128), max(1, 128 // cute.size(arg_integration_status, mode=[0]))), cute.size(arg_integration_status, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _contact_area(arg_area_weight: cute.Tensor, arg_assembly_data_contact_ends: cute.Tensor, arg_assembly_data_contact_sources: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_anchor: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, area_jobs: cutlass.Int32):
    layout = view(arg_integration_integers, (cute.size(arg_integration_integers, mode=[1]),), dtype=cutlass.Int32)
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    sources = view(
        arg_assembly_data_contact_sources,
        (8 * cute.size(arg_history_rows, mode=[1]),),
        offset=w * 8 * cute.size(arg_history_rows, mode=[1]),
        dtype=cutlass.Int32,
    )
    soft = (cutlass.Int32(layout[Field.soft_vertex_count]) if cutlass.Int32(layout[Field.body_count]) > 0 else cute.size(arg_integration_trial, mode=[1]))
    for chunk in cutlass.range(
        cute.ceil_div(
            min(cutlass.Int32(arg_integration_status[w, 1]), cute.size(arg_history_rows, mode=[1])),
            area_jobs * 128,
        )
    ):
        for lane in cutlass.range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            row = (chunk * area_jobs + block) * 128 + lane
            if row < min(cutlass.Int32(arg_integration_status[w, 1]), cute.size(arg_history_rows, mode=[1])):
                slot = cutlass.Int32(arg_history_rows[w, row])
                pos = cutlass.Int32(0)
                neg = cutlass.Int32(0)
                for c in cutlass.range_constexpr(4):
                    v = cutlass.Int32(arg_history_ids[w, c, slot])
                    if v >= 0 and v < soft:
                        if cutlass.Float32(arg_history_weights[w, c, slot]) > 0:
                            pos = 1
                        if cutlass.Float32(arg_history_weights[w, c, slot]) < 0:
                            neg = 1
                total = cutlass.Float32(0.0)
                if pos + neg == 0:
                    total = 1.0
                else:
                    for c in cutlass.range(4):
                        v = cutlass.Int32(arg_history_ids[w, c, slot])
                        if (
                            v >= 0
                            and v < soft
                            and (abs(cutlass.Float32(arg_history_weights[w, c, slot])) > 0)
                        ):
                            inc = cutlass.Int32(arg_integration_integers[
                                w,
                                cutlass.Int32(layout[Field.tri_inc])
                                + cutlass.Int32(arg_integration_integers[
                                    w, cutlass.Int32(layout[Field.tri_offsets]) + v
                                ]),
                            ])
                            face = inc // 3
                            ia = cutlass.Int32(arg_integration_integers[
                                w, cutlass.Int32(layout[Field.tri_indices]) + 3 * face
                            ])
                            ib = cutlass.Int32(arg_integration_integers[
                                w, cutlass.Int32(layout[Field.tri_indices]) + 3 * face + 1
                            ])
                            ic = cutlass.Int32(arg_integration_integers[
                                w, cutlass.Int32(layout[Field.tri_indices]) + 3 * face + 2
                            ])
                            normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                            for k in cutlass.range_constexpr(3):
                                j = (k + 1) % 3
                                l = (k + 2) % 3
                                normal[k] = (
                                    cutlass.Float32(arg_integration_anchor[w, ib, j])
                                    - cutlass.Float32(arg_integration_anchor[w, ia, j])
                                ) * (
                                    cutlass.Float32(arg_integration_anchor[w, ic, l])
                                    - cutlass.Float32(arg_integration_anchor[w, ia, l])
                                ) - (
                                    cutlass.Float32(arg_integration_anchor[w, ib, l])
                                    - cutlass.Float32(arg_integration_anchor[w, ia, l])
                                ) * (
                                    cutlass.Float32(arg_integration_anchor[w, ic, j])
                                    - cutlass.Float32(arg_integration_anchor[w, ia, j])
                                )
                            dot = cutlass.Float32(0.0)
                            for k in cutlass.range_constexpr(3):
                                dot += (
                                    normal[k]
                                    * cutlass.Float32(arg_history_state[w, slot, 4 + k])
                                )
                            side = dot * cutlass.Float32(arg_history_weights[w, c, slot]) >= 0
                            group = _opponent(w, slot, c, arg_history_ids=arg_history_ids, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers)
                            denominator = cutlass.Float32(0.0)
                            for p in cutlass.range(
                                cutlass.Int32(arg_integration_integers[
                                    w, cutlass.Int32(layout[Field.contact_offsets]) + v
                                ]),
                                cutlass.Int32(arg_assembly_data_contact_ends[w, v]),
                                1,
                            ):
                                entry = sources[p]
                                other = entry // 4
                                oc = entry % 4
                                weight = cutlass.Float32(arg_history_weights[w, oc, other])
                                other_dot = cutlass.Float32(0.0)
                                for k in cutlass.range_constexpr(3):
                                    other_dot += (
                                        normal[k]
                                        * cutlass.Float32(arg_history_state[w, other, 4 + k])
                                    )
                                if (
                                    weight != 0
                                    and (other_dot * weight >= 0) == side
                                ):
                                    if _opponent(w, other, oc, arg_history_ids=arg_history_ids, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers) == group:
                                        denominator += abs(weight)
                            total += (
                                cutlass.Float32(arg_integration_scalars[
                                    w, cutlass.Int32(layout[Field.contact_area]) + v
                                ])
                                * abs(cutlass.Float32(arg_history_weights[w, c, slot]))
                                / max(denominator, 1e-30)
                                * (0.5 if pos != 0 and neg != 0 else 1.0)
                            )
                arg_area_weight[w, slot] = total


@variants(())
@cute.jit
def contact_area(
    arg_area_weight: cute.Tensor,
    arg_assembly_data_contact_ends: cute.Tensor,
    arg_assembly_data_contact_sources: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_numeric_slots: cute.Tensor,
    arg_history_rows: cute.Tensor,
    arg_history_state: cute.Tensor,
    arg_history_weights: cute.Tensor,
    arg_inputs: cute.Tensor,
    arg_integration_anchor: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    area_jobs: cutlass.Int32,
    stream: cuda.CUstream,
):
    _contact_area(arg_area_weight, arg_assembly_data_contact_ends, arg_assembly_data_contact_sources, arg_history_ids, arg_history_numeric_slots, arg_history_rows, arg_history_state, arg_history_weights, arg_inputs, arg_integration_anchor, arg_integration_integers, arg_integration_scalars, arg_integration_status, arg_integration_trial, area_jobs).launch(grid=[area_jobs, cute.size(arg_integration_status, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _response_geometry(analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_history_data: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_search_pages_Queue: cute.Tensor, arg_search_pages_Sizes: cute.Tensor, jobs_limit: cutlass.Int32, first: cutlass.Int32):
    tile = 128
    cap, cache_cap = (
        cute.size(arg_history_response_geometry, mode=[1]),
        cute.size(arg_search_pages_Queue, mode=[1]),
    )
    jobs = min(cute.ceil_div(cap, tile), jobs_limit)
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    total = cutlass.Int32(0)
    total = (
        cutlass.Int32(arg_search_pages_Sizes[world, 0]) + cutlass.Int32(arg_search_pages_Sizes[world, 1])
    )
    for step in cutlass.range(cute.ceil_div(total, jobs * tile)):
        j = cute.arch.thread_idx()[0]
        slot = (step * jobs + bx) * tile + j
        if slot < total:
            pair_kind = cutlass.Int32(-1)
            source = cutlass.Int32(0)
            pair_kind = cutlass.Int32(slot >= cutlass.Int32(arg_search_pages_Sizes[world, 0]))
            source = (slot if pair_kind == 0 else cache_cap - 1 - (slot - cutlass.Int32(arg_search_pages_Sizes[world, 0])))
            _emit_pair(
                pair_kind,
                cutlass.Int32(arg_search_pages_Queue[world, source, 0]),
                cutlass.Int32(arg_search_pages_Queue[world, source, 1]),
                world,
                analytic,
                first, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_keys=arg_history_keys, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)



@variants((False,), (True,))
@cute.jit
def response_geometry(
    analytic: cutlass.Constexpr,
    arg_body_anchor: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_keys: cute.Tensor,
    arg_history_response_geometry: cute.Tensor,
    arg_history_response_heads: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_search_pages_Queue: cute.Tensor,
    arg_search_pages_Sizes: cute.Tensor,
    jobs_limit: cutlass.Int32,
    first: cutlass.Int32,
    stream: cuda.CUstream,
):
    _response_geometry(analytic, arg_body_anchor, arg_history_data, arg_history_keys, arg_history_response_geometry, arg_history_response_heads, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_search_pages_Queue, arg_search_pages_Sizes, jobs_limit, first).launch(grid=[min(cute.ceil_div(cute.size(arg_history_response_geometry, mode=[1]), 128), jobs_limit), cute.size(arg_search_pages_Sizes, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _response_publish_fused(analytic: cutlass.Constexpr, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, publish_jobs: cutlass.Int32, first: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    if block == 0:
        arg_integration_status[w, 1] = min(
            cutlass.Int32(arg_history_response_heads[w, 4 * cute.size(arg_history_rows, mode=[1])]), cute.size(arg_history_rows, mode=[1])
        )
    for step in cutlass.range(
        cute.ceil_div(
            min(cutlass.Int32(arg_history_response_heads[w, 4 * cute.size(arg_history_rows, mode=[1])]), cute.size(arg_history_rows, mode=[1])),
            publish_jobs * 128,
        )
    ):
        lane = cute.arch.thread_idx()[0]
        row = (step * publish_jobs + block) * 128 + lane
        if row < min(
            cutlass.Int32(arg_history_response_heads[w, 4 * cute.size(arg_history_rows, mode=[1])]), cute.size(arg_history_rows, mode=[1])
        ):
            _publish_response(w, row, analytic, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_births=arg_history_births, arg_history_control=arg_history_control, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_rows=arg_history_rows, arg_history_seen=arg_history_seen, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)



@variants((False,), (True,))
@cute.jit
def response_publish_fused(
    analytic: cutlass.Constexpr,
    arg_body_prior: Optional[cute.Tensor],
    arg_degrees: cute.Tensor,
    arg_history_births: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_keys: cute.Tensor,
    arg_history_numeric_slots: cute.Tensor,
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
    publish_jobs: cutlass.Int32,
    first: cutlass.Int32,
    stream: cuda.CUstream,
):
    _response_publish_fused(analytic, arg_body_prior, arg_degrees, arg_history_births, arg_history_control, arg_history_data, arg_history_ids, arg_history_keys, arg_history_numeric_slots, arg_history_response_geometry, arg_history_response_heads, arg_history_rows, arg_history_seen, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_integration_trial, arg_trial_pose, publish_jobs, first).launch(grid=[publish_jobs, cute.size(arg_integration_status, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _clear_reset(arg_cursor: cute.Tensor, arg_degrees: cute.Tensor, arg_history_control: cute.Tensor, arg_history_numeric_counts: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_rows: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, jobs: cutlass.Int32):
    n = cute.size(arg_integration_trial, mode=[1])
    tile = 128
    bx = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    for step in cutlass.range(cute.ceil_div(n, jobs * tile)):
        for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
            v = (step * jobs + bx) * tile + j
            if v == 0:
                arg_integration_status[w, 0] = 0
                arg_integration_status[w, 1] = 0
                arg_integration_integers[w, Field.candidate_count] = 0
                arg_integration_integers[w, Field.contact_count] = 0
                if cutlass.Int32(arg_history_control[w, 0]) < 2147483647:
                    arg_history_control[w, 0] = cutlass.Int32(arg_history_control[w, 0]) + 1
                else:
                    cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
                arg_history_control[w, 2] = 0
                arg_history_control[w, 3] = 0
                arg_integration_integers[w, Field.dat_vertex_count] = 0
                arg_degrees[w, n] = 0
                arg_history_numeric_counts[w, n] = 0
                arg_history_numeric_slots[w, cute.size(arg_history_rows, mode=[1])] = 0
            if v < n:
                arg_degrees[w, v] = 0
                arg_history_numeric_counts[w, v] = 0
                arg_cursor[w, v] = 0



@variants(())
@cute.jit
def clear_reset(
    arg_cursor: cute.Tensor,
    arg_degrees: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_history_numeric_counts: cute.Tensor,
    arg_history_numeric_slots: cute.Tensor,
    arg_history_rows: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    jobs: cutlass.Int32,
    stream: cuda.CUstream,
):
    _clear_reset(arg_cursor, arg_degrees, arg_history_control, arg_history_numeric_counts, arg_history_numeric_slots, arg_history_rows, arg_integration_integers, arg_integration_status, arg_integration_trial, jobs).launch(grid=[jobs, cute.size(arg_integration_status, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _finish(analytic: cutlass.Constexpr, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, jobs: cutlass.Int32):
    tile = 128
    counts = arg_integration_status
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    if bx == 0:
        arg_history_control[world, 1] = min(counts[world, 1], cute.size(arg_history_rows, mode=[1]))
    for step in cutlass.range(
        cute.ceil_div(min(counts[world, 1], cute.size(arg_history_rows, mode=[1])), jobs * tile)
    ):
        for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
            row = (step * jobs + bx) * tile + j
            if row < min(counts[world, 1], cute.size(arg_history_rows, mode=[1])):
                _finish_point(world, row, world, analytic=analytic, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_previous=arg_history_previous, arg_history_rows=arg_history_rows, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)



@variants((False,), (True,))
@cute.jit
def finish(
    analytic: cutlass.Constexpr,
    arg_history_control: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_previous: cute.Tensor,
    arg_history_rows: cute.Tensor,
    arg_history_state: cute.Tensor,
    arg_history_weights: cute.Tensor,
    arg_inputs: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    arg_trial_pose: cute.Tensor,
    jobs: cutlass.Int32,
    stream: cuda.CUstream,
):
    _finish(analytic, arg_history_control, arg_history_data, arg_history_ids, arg_history_previous, arg_history_rows, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_settings, arg_integration_status, arg_integration_trial, arg_trial_pose, jobs).launch(grid=[jobs, cute.size(arg_integration_status, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _response_birth(analytic: cutlass.Constexpr, arg_body_prior: Optional[cute.Tensor], arg_degrees: cute.Tensor, arg_history_births: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_free: cute.Tensor, arg_history_free_count: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_numeric_slots: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_rows: cute.Tensor, arg_history_seen: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_inputs: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_trial: cute.Tensor, arg_trial_pose: cute.Tensor, birth_jobs: cutlass.Int32, first: cutlass.Int32):
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    _birth_slots(world, bx, birth_jobs, first, arg_body_prior=arg_body_prior, arg_degrees=arg_degrees, arg_history_births=arg_history_births, arg_history_control=arg_history_control, arg_history_data=arg_history_data, arg_history_free=arg_history_free, arg_history_free_count=arg_history_free_count, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_numeric_slots=arg_history_numeric_slots, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_rows=arg_history_rows, arg_history_seen=arg_history_seen, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_inputs=arg_inputs, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status, arg_integration_trial=arg_integration_trial, arg_trial_pose=arg_trial_pose)



@variants((False,), (True,))
@cute.jit
def response_birth(
    analytic: cutlass.Constexpr,
    arg_body_prior: Optional[cute.Tensor],
    arg_degrees: cute.Tensor,
    arg_history_births: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_free: cute.Tensor,
    arg_history_free_count: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_keys: cute.Tensor,
    arg_history_numeric_slots: cute.Tensor,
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
    birth_jobs: cutlass.Int32,
    first: cutlass.Int32,
    stream: cuda.CUstream,
):
    _response_birth(analytic, arg_body_prior, arg_degrees, arg_history_births, arg_history_control, arg_history_data, arg_history_free, arg_history_free_count, arg_history_ids, arg_history_keys, arg_history_numeric_slots, arg_history_response_geometry, arg_history_response_heads, arg_history_rows, arg_history_seen, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_integration_trial, arg_trial_pose, birth_jobs, first).launch(grid=[birth_jobs, cute.size(arg_integration_status, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _persistent_geometry(analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_history_control: cute.Tensor, arg_history_data: cute.Tensor, arg_history_ids: cute.Tensor, arg_history_keys: cute.Tensor, arg_history_previous: cute.Tensor, arg_history_response_geometry: cute.Tensor, arg_history_response_heads: cute.Tensor, arg_history_state: cute.Tensor, arg_history_weights: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, history_jobs: cutlass.Int32, first: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    I = leading_slice(arg_integration_integers, w)
    for step in cutlass.range(
        cute.ceil_div(cutlass.Int32(arg_history_control[w, 1]), history_jobs * 128)
    ):
        lane = cute.arch.thread_idx()[0]
        row = (step * history_jobs + block) * 128 + lane
        if row < cutlass.Int32(arg_history_control[w, 1]):
            if (
                analytic
                and arg_history_keys[w, 0, cutlass.Int32(arg_history_previous[w, row])]
                >= cutlass.Int32(I[cutlass.Int32(I[Field.contact_features]) + 2])
            ):
                _persistent_contact(
                    w,
                    row,
                    first,
                    primitive=True, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_previous=arg_history_previous, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)
            else:
                _persistent_contact(
                    w,
                    row,
                    first,
                    primitive=False, arg_body_anchor=arg_body_anchor, arg_history_data=arg_history_data, arg_history_ids=arg_history_ids, arg_history_keys=arg_history_keys, arg_history_previous=arg_history_previous, arg_history_response_geometry=arg_history_response_geometry, arg_history_response_heads=arg_history_response_heads, arg_history_state=arg_history_state, arg_history_weights=arg_history_weights, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status)



@variants((False,), (True,))
@cute.jit
def persistent_geometry(
    analytic: cutlass.Constexpr,
    arg_body_anchor: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_keys: cute.Tensor,
    arg_history_previous: cute.Tensor,
    arg_history_response_geometry: cute.Tensor,
    arg_history_response_heads: cute.Tensor,
    arg_history_state: cute.Tensor,
    arg_history_weights: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    history_jobs: cutlass.Int32,
    first: cutlass.Int32,
    stream: cuda.CUstream,
):
    _persistent_geometry(analytic, arg_body_anchor, arg_history_control, arg_history_data, arg_history_ids, arg_history_keys, arg_history_previous, arg_history_response_geometry, arg_history_response_heads, arg_history_state, arg_history_weights, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, history_jobs, first).launch(grid=[history_jobs, cute.size(arg_integration_integers, mode=[0]), 1], block=[128, 1, 1], stream=stream)

def aot_exports():
    for function in (evaluate_planes, evaluate_mesh, contact_area, response_geometry, response_publish_fused, clear_reset, finish, response_birth, persistent_geometry):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "contact_contact_area_" + function.__name__ + ("_" + suffix if suffix else "")


def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    layouts = {'arg_area_weight': (2, 'f'), 'arg_assembly_data_bulk_diagonal': (2, 'f'), 'arg_assembly_data_contact_ends': (2, 'i'), 'arg_assembly_data_contact_sources': (2, 'i'), 'arg_assembly_data_diagnostic': (2, 'i'), 'arg_body_anchor': (3, 'f'), 'arg_body_basis': (4, 'f'), 'arg_body_points': (3, 'f'), 'arg_body_prior': (3, 'f'), 'arg_body_trial': (3, 'f'), 'arg_compliance': (2, 'f'), 'arg_cursor': (2, 'i'), 'arg_degrees': (2, 'i'), 'arg_history_births': (2, 'i'), 'arg_history_control': (2, 'i'), 'arg_history_data': (3, 'f'), 'arg_history_free': (2, 'i'), 'arg_history_free_count': (1, 'i'), 'arg_history_ids': (3, 'i'), 'arg_history_keys': (3, 'i'), 'arg_history_numeric_counts': (2, 'i'), 'arg_history_numeric_slots': (2, 'i'), 'arg_history_previous': (2, 'i'), 'arg_history_response_geometry': (3, 'f'), 'arg_history_response_heads': (2, 'i'), 'arg_history_rows': (2, 'i'), 'arg_history_seen': (2, 'i'), 'arg_history_state': (3, 'f'), 'arg_history_weights': (3, 'f'), 'arg_inputs': (3, 'f'), 'arg_integration_anchor': (3, 'f'), 'arg_integration_integers': (2, 'i'), 'arg_integration_positions': (3, 'f'), 'arg_integration_scalars': (2, 'f'), 'arg_integration_settings': (2, 'f'), 'arg_integration_status': (2, 'i'), 'arg_integration_trial': (3, 'f'), 'arg_plane_data_active': (3, 'i'), 'arg_plane_data_compliance': (3, 'f'), 'arg_plane_data_state': (4, 'f'), 'arg_plane_data_table': (3, 'f'), 'arg_plane_data_tangent_compliance': (4, 'f'), 'arg_search_pages_Queue': (3, 'i'), 'arg_search_pages_Sizes': (2, 'i'), 'arg_tangent_compliance': (3, 'f'), 'arg_trial_pose': (3, 'f')}
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            if name == "arg_body_prior":
                needed = bool(choices[-1])
            elif name == "arg_body_trial":
                needed = bool(choices[0])
            else:
                needed = choices[0] == 12
            if not needed:
                values.append(None)
                continue
            annotation, = (member for member in members if member is not type(None))
        if annotation is cute.Tensor:
            rank, kind = layouts[name]
            values.append(cute.runtime.make_fake_tensor(
                cutlass.Int32 if kind == "i" else cutlass.Float32,
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            values.append(annotation(0))
    return tuple(values)
