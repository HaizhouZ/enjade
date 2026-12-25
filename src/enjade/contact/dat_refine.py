# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# ruff: noqa: E741
"""DAT state, acceptance and finite-pass refinement."""

from __future__ import annotations

import cutlass
from cutlass import cute
from enjade.contact.views import contact_layout, element_ptr
from enjade.common.math import cross, dot, nextafter
from cutlass.utils import SmemAllocator
from enjade.aot.declarations import batched_kernel, kernel_launcher, kernel_exports, tensor_arguments, variants
from enjade.common.fields import Field
from enjade.common.views import local_arrays, view
from enjade.contact.geometry import pair_fraction, rigid_support, shape_direction
from enjade.model.body_math import curve_fraction
from enjade.common.device import warp_increment
from enjade.common.fields import ShapeField as S
from enjade.common.views import leading_slice
from enjade.contact.geometry import (
    pair_geometry,
    interior_separation,
    edge_separation,
    separating_edge_normal,
    closest_triangle,
    edge_st,
    norm,
    robust_normal,
    unit,
)
from enjade.contact.geometry import primitive_pair
from enjade.contact.geometry import local_pair_radius, vertex_shape
from enjade.contact.views import (
    DATPairData,
    ContactGeometryData,
    _primitive_distance, _prepare_mesh,
    ShapeStateData, world_block,
)


@cute.jit
def _unknown(I, v, factors, fractions):
    n = cute.size(factors, mode=[1])
    index = v
    if I[Field.dat_group] != 0:
        index = I[I[Field.dat_group] + v]
    if cute.size(fractions, mode=[1]) > n:
        owner = I[I[Field.vertex_body] + v]
        if owner >= 0:
            index = n + owner
    return index


@cute.jit
def _pair_bounds(w, pair, bounds, integers, scalars, previous):
    gamma = scalars[w, integers[w, Field.dat_gamma]]
    kind, c, gaps, owners = pair.kind, pair.coefficients, pair.gaps, pair.owners
    for h in cutlass.range_constexpr(4):
        bounds[h] = 1.0
    for h in cutlass.range_constexpr(4):
        if kind != 0 or h < 3:
            a = (0 if kind == 0 else h // 2)
            b = (h + 1 if kind == 0 else 2 + h % 2)
            fraction = pair_fraction(c[a], c[b], gaps[h], previous[w, owners[a]], previous[w, owners[b]], gamma)
            if c[a] < 0:
                bounds[a] = min(bounds[a], fraction)
            if c[b] < 0:
                bounds[b] = min(bounds[b], fraction)


@cute.jit
def _publish_factors(w, v, *, arg_body_factor: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_factors: cute.Tensor, arg_iteration_Next: cute.Tensor):
    n = cute.size(arg_integration_factors, mode=[1])
    if v < n:
        group = arg_candidates_I[w, Field.dat_group]
        index = arg_candidates_I[w, group + v] if group != 0 else v
        arg_integration_factors[w, v] = arg_iteration_Next[w, index]
    else:
        arg_body_factor[w, v - n] = arg_iteration_Next[w, v]


@cute.jit
def _initialize_vertex(w, v, *, arg_candidates_ActiveCount: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_search_data_Sizes: cute.Tensor):
    if v < cute.size(arg_iteration_Next, mode=[1]):
        arg_iteration_Previous[w, v], arg_iteration_Next[w, v], arg_iteration_Caps[w, v] = 0.0, 1.0, 1.0
    if v < 2:
        arg_integration_status[w, v] = 0
        arg_search_data_Sizes[w, v] = 0
    if v == 0:
        arg_integration_integers[w, Field.candidate_count] = 0
        arg_integration_integers[w, Field.contact_count] = 0
        arg_candidates_ActiveCount[w] = 0


@cute.jit
def _plane_accept_point(w, v, analytic, plane_count: cutlass.Int32, bodies: cutlass.Int32, *, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_plane_data_table: cute.Tensor):
    n = cute.size(arg_integration_factors, mode=[1])
    I = leading_slice(arg_candidates_I, w)
    F = leading_slice(arg_integration_scalars, w)
    if v < n:
        enabled = I[Field.rigid_dat_disabled] == 0 or bodies == 0 or v < I[Field.soft_vertex_count]
        mask = I[Field.collision_vertex_mask]
        if mask != 0:
            enabled = enabled and I[mask + v] != 0
        if enabled:
            index = _unknown(I, v, arg_integration_factors, arg_iteration_Next)
            rigid = index >= n
            shape = cutlass.Int32(-1)
            if cutlass.const_expr(analytic):
                shape = vertex_shape(I, v)
            cap = cutlass.Float32(1)
            for plane in cutlass.range(plane_count):
                normal = leading_slice(leading_slice(arg_plane_data_table, w), plane)
                budget = -normal[7] - F[I[Field.collision_thickness] + v]
                closing, curvature = cutlass.Float32(0), cutlass.Float32(0)
                if cutlass.const_expr(analytic):
                    if shape >= 0:
                        state = ShapeStateData.from_packed(I, F, arg_body_anchor, motion=arg_body_motion)
                        negative, origin, point = local_arrays(3)
                        for k in cutlass.range_constexpr(3):
                            negative[k], origin[k] = -normal[k], 0.0
                        rigid_support(state, w, shape, negative, origin, point)
                        closing = -shape_direction(state, w, shape, normal)
                        scale = F[I[Field.length_scale]]
                        for k in cutlass.range_constexpr(3):
                            budget = cute.math.fma(normal[k], point[k], budget, rounding=cute.math.RoundingMode.DOWN)
                            scale = max(scale, abs(point[k]))
                        budget = max(0.0, cute.math.fma(-8e-7, scale, budget, rounding=cute.math.RoundingMode.DOWN))
                if shape < 0:
                    if rigid:
                        curvature = arg_body_curve[w, v, 3]
                    for k in cutlass.range_constexpr(3):
                        x = F[I[Field.reference] + 3 * v + k]
                        velocity = arg_body_curve[w, v, k] if rigid else arg_integration_displacement[w, v, k]
                        budget = cute.math.fma(normal[k], x, budget, rounding=cute.math.RoundingMode.DOWN)
                        closing = cute.math.fma(-normal[k], velocity, closing, rounding=cute.math.RoundingMode.UP)
                fraction, = local_arrays(1, (1,))
                curve_fraction(closing, curvature, budget, F[I[Field.dat_gamma]], fraction)
                cap = min(cap, fraction[0])
            cute.arch.atomic_fmin(element_ptr(arg_iteration_Caps, w, index), cap)
            cute.arch.atomic_fmin(element_ptr(arg_iteration_Next, w, index), cap)


@cute.jit
def _publish_pair(w, row, pair, integers, scalars, coefficients, active, count, previous, accepted):
    """Store the row once and index pairs that limit the initial motion."""
    I = leading_slice(integers, w)
    base = I[Field.dat_candidates] + 5 * row
    I[base] = pair.kind
    for h in cutlass.range_constexpr(4):
        I[base + 1 + h] = pair.ids[h]
        coefficients[w, row, h] = pair.gaps[h]
        coefficients[w, row, 4 + h] = pair.coefficients[h]
    owners = pair.owners
    enabled = cutlass.Boolean(True)
    if I[Field.rigid_dat_disabled] != 0:
        for h in cutlass.range_constexpr(4):
            if owners[h] >= I[Field.vertex_count]:
                enabled = False
    if enabled:
        bounds, = local_arrays(1, (4,))
        _pair_bounds(w, pair, bounds, integers, scalars, previous)
        changed = cutlass.Boolean(False)
        for h in cutlass.range_constexpr(4):
            if bounds[h] < 1.0:
                changed = True
                cute.arch.atomic_fmin(element_ptr(accepted, w, owners[h]), bounds[h])
        if changed:
            slot = cute.arch.atomic_add(element_ptr(count, w), cutlass.Int32(1))
            active[w, slot] = row


@cute.jit
def _direction(world, pair, arg_body_curve: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_iteration_Previous: cute.Tensor):
    w = world
    n = cute.size(arg_integration_displacement, mode=[1])
    bodies = cute.size(arg_iteration_Previous, mode=[1]) - n
    kind, ids, owners = pair.kind, pair.ids, pair.owners
    normal, c = pair.geometry, pair.coefficients
    D, Curve = arg_integration_displacement, arg_body_curve
    for h in cutlass.range_constexpr(4):
        sign = (1.0 if (h == 0 if kind == 0 else h < 2) else -1.0)
        value = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            velocity = cutlass.Float32(D[w, ids[h], k])
            if bodies > 0 and owners[h] >= n:
                velocity = Curve[w, ids[h], k]
            value = cute.math.fma(
                sign * normal[k], velocity, value, rounding=cute.math.RoundingMode.DOWN
            )
        if bodies > 0 and owners[h] >= n:
            if cutlass.Float32(Curve[w, ids[h], 3]) > 0:
                squared = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    squared = cute.math.fma(
                        normal[k], normal[k], squared, rounding=cute.math.RoundingMode.UP
                    )
                norm = cute.math.sqrt(squared, rounding=cute.math.RoundingMode.UP)
                remainder = cute.math.mul(
                    0.5 * norm, Curve[w, ids[h], 3], rounding=cute.math.RoundingMode.UP
                )
                value = cute.math.add(value, -remainder, rounding=cute.math.RoundingMode.DOWN)
        c[h] = value


@cute.jit
def _project_pair(I, F, ids, normal, a, b, thickness):
    u, v = ids[a], ids[b]
    distance = cutlass.Float32(0)
    if cutlass.const_expr(thickness):
        offset = I[Field.collision_thickness]
        distance = -F[offset + u] - F[offset + v]
    scale = F[I[Field.length_scale]]
    for k in cutlass.range_constexpr(3):
        x = F[I[Field.reference] + 3 * u + k]
        y = F[I[Field.reference] + 3 * v + k]
        scale = max(scale, max(abs(x), abs(y)))
        distance = cute.math.fma(normal[k], x, distance, rounding=cute.math.RoundingMode.DOWN)
        distance = cute.math.fma(-normal[k], y, distance, rounding=cute.math.RoundingMode.DOWN)
    return distance, scale


@cute.jit
def _reference_points(I, F, ids, centered: cutlass.Constexpr):
    a, b, c, d, origin = local_arrays(5)
    base = I[Field.reference]
    for k in cutlass.range_constexpr(3):
        origin[k] = F[base + 3 * ids[0] + k] if centered else 0.0
        for h in cutlass.range_constexpr(4):
            (a, b, c, d)[h][k] = F[base + 3 * ids[h] + k] - origin[k]
    return a, b, c, d, origin


@cute.jit
def _prepare_geometry(w, pair, curve, integers, displacement, scalars, status, previous):
    I, F = leading_slice(integers, w), leading_slice(scalars, w)
    kind, ids = pair.kind, pair.ids
    normal, c, gaps = pair.geometry, pair.coefficients, pair.gaps
    _direction(w, pair, curve, displacement, previous)
    projected, scales = local_arrays(2, (4,))
    length2 = dot(normal, normal)
    unrestricted, repair = length2 >= 0.5, length2 < 0.5
    gamma = F[I[Field.dat_gamma]]
    for k in cutlass.range_constexpr(3):
        unrestricted = unrestricted and cute.math.isfinite(normal[k])
    for h in cutlass.range_constexpr(4):
        a, b = (0 if kind == 0 else h // 2), (min(h + 1, 3) if kind == 0 else 2 + h % 2)
        gap, scale = _project_pair(I, F, ids, normal, a, b, True)
        projected[h], scales[h] = gap, scale
        repair = repair or gap < 0
        # Reserve the rounding margin only for publication, never for the repair test.
        if cute.math.mul(gap, 1.0 - gamma, rounding=cute.math.RoundingMode.DOWN) < 8e-7 * scale:
            gap = cute.math.add(gap, -8e-7 * scale, rounding=cute.math.RoundingMode.DOWN)
        gaps[h] = gap
        closing = cute.math.add(max(-c[a], 0.0), max(-c[b], 0.0), rounding=cute.math.RoundingMode.UP)
        budget = cute.math.mul(gamma, gap, rounding=cute.math.RoundingMode.DOWN)
        unrestricted = (unrestricted and gap >= 0 and budget >= closing
                        and cute.math.isfinite(gap) and cute.math.isfinite(c[h]))
    if not unrestricted:
        if repair:
            p0, p1, p2, p3, origin = _reference_points(I, F, ids, True)
            nearest, sep, bary, u, v, offset = local_arrays(6)
            st, = local_arrays(1, (2,))
            if kind == 0:
                closest_triangle(p1, p2, p3, p0, nearest, cutlass.Float32, bary)
                sep.store(-nearest.load())
                use_a, use_b, use_c = bary[0] > 0, bary[1] > 0, bary[2] > 0
                if use_a and use_b and use_c:
                    for k in cutlass.range_constexpr(3):
                        u[k], v[k], offset[k] = p2[k] - p1[k], p3[k] - p1[k], -p1[k]
                    interior_separation(u, v, offset, sep)
                elif (use_a and use_b) or (use_a and use_c) or (use_b and use_c):
                    for k in cutlass.range_constexpr(3):
                        start = p1[k] if use_a else p2[k]
                        u[k], offset[k] = (p3[k] if use_c else p2[k]) - start, -start
                    edge_separation(u, offset, sep)
            else:
                scale = F[I[Field.length_scale]]
                edge_st(p0, p1, p2, p3, st, 1e-24 * scale * scale, cutlass.Float32)
                nearest.store(p2.load() + (p3.load() - p2.load()) * st[1])
                sep.store(p1.load() * st[0] - nearest.load())
                if st[0] > 0 and st[0] < 1 and st[1] > 0 and st[1] < 1:
                    for k in cutlass.range_constexpr(3):
                        u[k], v[k], offset[k] = p1[k], p3[k] - p2[k], -p2[k]
                    interior_separation(u, v, offset, sep)
                elif st[0] > 0 and st[0] < 1:
                    for k in cutlass.range_constexpr(3):
                        u[k] = p1[k]
                        offset[k] = -(p2[k] if st[1] == 0 else p3[k])
                    edge_separation(u, offset, sep)
                elif st[1] > 0 and st[1] < 1:
                    for k in cutlass.range_constexpr(3):
                        u[k] = p3[k] - p2[k]
                        offset[k] = (p0[k] if st[0] == 0 else p1[k]) - p2[k]
                    edge_separation(u, offset, sep)
            length = norm(sep)
            valid_length = cutlass.Boolean(length >= 1e-14 * F[I[Field.length_scale]])
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(sep[k] / max(length, 1e-30))
            invalid = cutlass.Boolean(not valid_length)
            for h in cutlass.range_constexpr(4):
                if kind != 0 or h < 3:
                    a, b = (0 if kind == 0 else h // 2), (min(h + 1, 3) if kind == 0 else 2 + h % 2)
                    value, _ = _project_pair(I, F, ids, normal, a, b, False)
                    invalid = invalid or value < -8e-7 * scales[h]
            if invalid:
                if kind == 0:
                    face, = local_arrays(1, (3,), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        u[k] = p2[k] - p1[k]
                        v[k] = p3[k] - p1[k]
                    cross(u, v, face)
                    face_length, side_value = norm(face), -dot(face, p1)
                    scale = F[I[Field.length_scale]]
                    if face_length > 1e-14 * scale * scale and abs(side_value) > 0:
                        valid_length = True
                        for k in cutlass.range_constexpr(3):
                            normal[k] = (face[k] if side_value >= 0 else -face[k]) / face_length
                else:
                    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
                    candidate, = local_arrays(1, (3,), cutlass.Float32)
                    valid, = local_arrays(1, (1,), cutlass.Boolean)
                    for h in cutlass.range_constexpr(4):
                        for k in cutlass.range_constexpr(3):
                            points[h, k] = F[I[Field.reference] + 3 * ids[h] + k]
                    separating_edge_normal(points, candidate, valid)
                    if valid[0]:
                        valid_length = True
                        for k in cutlass.range_constexpr(3):
                            normal[k] = candidate[k]
            for k in cutlass.range_constexpr(3):
                pair.geometry[3 + k] = nearest[k] + origin[k]
                pair.geometry[6 + k] = sep[k]
            if not valid_length:
                cute.arch.atomic_or(element_ptr(status, w, 2), cutlass.Int32(32))
        for k in cutlass.range_constexpr(3):
            if not cute.math.isfinite(normal[k]):
                cute.arch.atomic_or(element_ptr(status, w, 2), cutlass.Int32(32))
        if repair:
            _direction(w, pair, curve, displacement, previous)
        for h in cutlass.range_constexpr(4):
            a = (0 if kind == 0 else h // 2)
            b = (min(h + 1, 3) if kind == 0 else 2 + h % 2)
            value = cutlass.Float32(projected[h])
            if repair:
                value, _ = _project_pair(I, F, ids, normal, a, b, True)
            if value < -8e-7 * scales[h]:
                cute.arch.atomic_or(element_ptr(status, w, 2), cutlass.Int32(32))
            if value * (1.0 - cutlass.Float32(F[I[Field.dat_gamma]])) < 8e-7 * scales[h]:
                value = max(cutlass.Float32(0), value - 8e-7 * scales[h])
            gaps[h] = cutlass.Float32(value)


@cute.jit
def _reference(I, F, kind, ids, geometry, centered: cutlass.Constexpr):
    # Rigid contacts use a local origin to retain precision near the surface.
    a, b, c, d, origin = _reference_points(I, F, ids, centered)
    first, second, sep, normal = local_arrays(4)
    st, = local_arrays(1, (2,))
    if kind == 0:
        closest_triangle(b, c, d, a, second)
        first.store(a.load())
    else:
        edge_st(a, b, c, d, st, epsilon=0.0 if centered else 1e-6)
        first.store(a.load() + (b.load() - a.load()) * st[0])
        second.store(c.load() + (d.load() - c.load()) * st[1])
    sep.store(first.load() - second.load())
    length = norm(sep)
    if cutlass.const_expr(centered):
        inverse = cutlass.Float32(1.0) / max(length, cutlass.Float32(1e-30))
        normal.store(sep.load() * inverse)
    elif length < 1e-12:
        if kind == 0:
            for k in cutlass.range_constexpr(3):
                normal[k], second[k] = 0.0, first[k]
        else:
            robust_normal(a, b, c, d, normal)
            second.store(first.load() * 0.5 + second.load() * 0.5)
    else:
        unit(sep, normal)
    for k in cutlass.range_constexpr(3):
        geometry[k], geometry[k + 3], geometry[k + 6] = normal[k], second[k] + origin[k], sep[k]
    geometry[9] = cutlass.Float32(length < 1e-12)


@cute.jit
def _emit_pair(world, kind, left, right, analytic, predict: cutlass.Int32, compact, *, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_Geometry: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_search_data_search_motion: cute.Tensor):
    """Queue filtering already checked rest distance; only current geometry lives here."""
    I = leading_slice(arg_candidates_I, world)
    F = leading_slice(arg_integration_scalars, world)
    bodies = cute.size(arg_iteration_Previous, mode=[1]) - cute.size(arg_integration_displacement, mode=[1])
    count = leading_slice(arg_integration_status, world)
    shape = cutlass.Boolean(False)
    if analytic and kind == 0:
        sa = vertex_shape(I, left)
        sb = vertex_shape(I, I[I[Field.surface_tri_indices] + 3 * right])
        shape = sa >= 0 or sb >= 0
    if analytic and shape:
        _emit_primitive(world, left, right, compact, arg_integration_settings, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_Active=arg_candidates_Active, arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_candidates_Coefficients=arg_candidates_Coefficients, arg_candidates_Geometry=arg_candidates_Geometry, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_status=arg_integration_status, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous)
    else:
        cap = cute.size(arg_candidates_Geometry, mode=[1])
        ids, = local_arrays(1, (4,), cutlass.Int32)
        x, = local_arrays(1, (4, 3))
        radius = local_pair_radius(kind, left, right, I, arg_search_data_search_motion, world,
                                   cutlass.Float32(arg_integration_settings[world, 1]))
        valid, soft_pair = _prepare_mesh(I, F, leading_slice(arg_integration_positions, world),
                                    kind, left, right, ids, x, radius, predict)
        if valid:
            weights, = local_arrays(1, (4,), cutlass.Float32)
            normal, = local_arrays(1, (3,), cutlass.Float32)
            distance, = local_arrays(1, (1,), cutlass.Float32)
            pair_geometry(kind, x, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < radius or predict != 0:
                row = warp_increment(count, 0)
                if row < cap:
                    prepared, = local_arrays(1, (10,), cutlass.Float32)
                    if bodies > 0 and soft_pair == 0:
                        _reference(I, F, kind, ids, prepared, True)
                    else:
                        _reference(I, F, kind, ids, prepared, False)
                    owners, = local_arrays(1, (4,), cutlass.Int32)
                    c, gaps = local_arrays(2, (4,))
                    for h in cutlass.range_constexpr(4):
                        owners[h] = _unknown(I, ids[h], arg_integration_factors, arg_iteration_Next)
                    # The first three entries are the normal. Repair the record before its only store.
                    pair = DATPairData(kind, c, gaps, owners, ids, prepared)
                    _prepare_geometry(world, pair, arg_body_curve, arg_candidates_I, arg_integration_displacement,
                                      arg_integration_scalars, arg_integration_status, arg_iteration_Previous)
                    for k in cutlass.range_constexpr(10):
                        arg_candidates_Geometry[world, row, k] = prepared[k]
                    _publish_pair(world, row, pair, arg_candidates_I, arg_integration_scalars,
                                  arg_candidates_Coefficients, arg_candidates_Active, arg_candidates_ActiveCount,
                                  arg_iteration_Previous, arg_iteration_Next)
                else:
                    cute.arch.atomic_or(element_ptr(count, 2), cutlass.Int32(1))


@cute.jit
def _primitive_coefficients(world, a, b, normal, ids, owners, c, gaps, valid, kind, support, *, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Next: cute.Tensor):
    w = world
    I = leading_slice(arg_candidates_I, w)
    F = leading_slice(arg_integration_scalars, w)
    Q = leading_slice(arg_integration_positions, w)
    BodyPose, BodyMotion = arg_body_anchor, arg_body_motion
    D, Curve = arg_integration_displacement, arg_body_curve
    meta = I[Field.shape_geometry]
    Pose, Motion = world_block(BodyPose, w), world_block(BodyMotion, w)
    shape_state = ShapeStateData.from_packed(I, F, Pose, motion=Motion)
    Shapes = shape_state.shapes
    origin, neg, pa, pb = local_arrays(4, (3,), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        origin[k] = Pose[0, Shapes[a, 1], k]
        neg[k] = -normal[k]
        pb[k] = cutlass.Float32(0.0)
    rigid_support(shape_state, 0, a, neg, origin, pa)
    ids[0] = I[I[meta + S.proxies] + a]
    c[0] = shape_direction(shape_state, 0, a, normal)
    kind[0] = 0
    if b >= 0:
        kind[0] = 1
        ids[1], c[1] = ids[0], c[0]
        ids[2] = I[I[meta + S.proxies] + b]
        ids[3] = ids[2]
        coefficient = shape_direction(shape_state, 0, b, neg)
        c[2], c[3] = coefficient, coefficient
        rigid_support(shape_state, 0, b, normal, origin, pb)
    else:
        for h in cutlass.range_constexpr(3):
            vertex = cutlass.Int32(-1 - b - I[meta + S.triangles])
            if -1 - b < I[meta + S.triangles]:
                vertex = I[I[Field.surface_tri_indices] + 3 * (-1 - b) + h]
            ids[1 + h] = vertex
            body = I[I[Field.vertex_body] + vertex]
            value = cutlass.Float32(0)
            norm2 = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                velocity = (Curve[w, vertex, k] if body >= 0 else D[w, vertex, k])
                value = cute.math.fma(
                    -normal[k], velocity, value, rounding=cute.math.RoundingMode.DOWN
                )
                norm2 = cute.math.fma(
                    normal[k], normal[k], norm2, rounding=cute.math.RoundingMode.UP
                )
            if body >= 0:
                normal_length = nextafter(cute.math.sqrt(norm2), cutlass.Float32(float("inf")))
                curvature = cute.math.mul(0.5, normal_length, rounding=cute.math.RoundingMode.UP)
                curvature = cute.math.mul(
                    curvature, Curve[w, vertex, 3], rounding=cute.math.RoundingMode.UP
                )
                value = cute.math.add(value, -curvature, rounding=cute.math.RoundingMode.DOWN)
            c[1 + h] = value
    # rigid_support returns offsets relative to the first body's origin.
    # Save world-space shape supports before the mesh case reuses pb below.
    for k in cutlass.range_constexpr(3):
        support[0, k] = pa[k] + origin[k]
        support[1, k] = pb[k] + origin[k] if b >= 0 else cutlass.Float32(0.0)
    for h in cutlass.range_constexpr(4):
        if b < 0:
            for k in cutlass.range_constexpr(3):
                pb[k] = Q[ids[1 + min(h, 2)], k] - origin[k]
        gap = cutlass.Float32(-F[I[Field.collision_thickness] + ids[0]])
        if b < 0:
            gap -= F[I[Field.collision_thickness] + ids[1 + min(h, 2)]]
        else:
            gap -= F[I[Field.collision_thickness] + ids[2]]
        scale = cutlass.Float32(F[I[Field.length_scale]])
        for k in cutlass.range_constexpr(3):
            gap = cute.math.fma(normal[k], pa[k], gap, rounding=cute.math.RoundingMode.DOWN)
            gap = cute.math.fma(-normal[k], pb[k], gap, rounding=cute.math.RoundingMode.DOWN)
            scale = max(
                scale,
                max(
                    nextafter(abs(pa[k] + origin[k]), cutlass.Float32(float("inf"))),
                    nextafter(abs(pb[k] + origin[k]), cutlass.Float32(float("inf"))),
                ),
            )
        valid[0] = (
            valid[0]
            and gap >= -8e-7 * scale
            and abs(gap) < cutlass.Float32(float("inf"))
            and abs(c[h]) < cutlass.Float32(float("inf"))
        )
        gaps[h] = max(0.0, cute.math.fma(-8e-7, scale, gap, rounding=cute.math.RoundingMode.DOWN))
        owners[h] = _unknown(I, ids[h], arg_integration_factors, arg_iteration_Next)


@cute.jit
def _emit_primitive(world, left, right, compact, settings, *, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_Geometry: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor):
    I = leading_slice(arg_candidates_I, world)
    count = leading_slice(arg_integration_status, world)
    pair, = local_arrays(1, (2,), cutlass.Int32)
    primitive_pair(I, left, right, pair)
    weights, = local_arrays(1, (4,), cutlass.Float32)
    normal, = local_arrays(1, (3,), cutlass.Float32)
    distance, = local_arrays(1, (1,), cutlass.Float32)
    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
    status, = local_arrays(1, (1,), cutlass.Int32)
    _primitive_distance(
        world,
        pair[0],
        pair[1],
        ContactGeometryData(None, weights, normal, points, distance, status, None), source_integers=arg_candidates_I, source_scalars=arg_integration_scalars, source_positions=arg_integration_positions, source_pose=arg_body_anchor)
    ids, owners = local_arrays(2, (4,), cutlass.Int32)
    c, gaps = local_arrays(2, (4,))
    support = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
    valid, = local_arrays(1, (1,), cutlass.Boolean)
    kind, = local_arrays(1, (1,), cutlass.Int32)
    valid[0] = status[0] == 1
    if valid[0]:
        _primitive_coefficients(
            world,
            pair[0],
            pair[1],
            normal,
            ids,
            owners,
            c,
            gaps,
            valid,
            kind, support, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_iteration_Next=arg_iteration_Next)
    keep = cutlass.Boolean(True)
    if valid[0] and compact != 0 and kind[0] == 1:
        # Both copies of each rigid support share a direction and gap.
        # Use the same conservative DAT bound as _pair_bounds, with zero
        # accepted motion. Also retain the full contact admission margin.
        F = leading_slice(arg_integration_scalars, world)
        gamma = F[I[Field.dat_gamma]]
        margin = max(settings[world, 0], settings[world, 1])
        keep = not (gaps[0] > margin and
                    pair_fraction(c[0], c[2], gaps[0] - margin, 0.0, 0.0, gamma) == 1.0)
    if not valid[0]:
        cute.arch.atomic_or(element_ptr(count, 2), cutlass.Int32(32))
    elif keep:
        row = cute.arch.atomic_add(element_ptr(count, 0), cutlass.Int32(1))
        if row < cute.size(arg_candidates_Geometry, mode=[1]):
            # The compact rigid queue clears the packed count at coverage.
            # Publish only valid rows. Readers run after the entire scan.
            if compact == 2:
                cute.arch.atomic_max(element_ptr(arg_candidates_I, world, Field.candidate_count), row + 1)
            for k in cutlass.range_constexpr(3):
                arg_candidates_Geometry[world, row, k] = normal[k]
                arg_candidates_Geometry[world, row, 3 + k] = support[0, k]
                arg_candidates_Geometry[world, row, 6 + k] = support[1, k]
            arg_candidates_Geometry[world, row, 9] = cutlass.Float32(0.0)
            _publish_pair(world, row, DATPairData(kind[0], c, gaps, owners, ids), arg_candidates_I,
                          arg_integration_scalars, arg_candidates_Coefficients, arg_candidates_Active,
                          arg_candidates_ActiveCount, arg_iteration_Previous, arg_iteration_Next)
        else:
            cute.arch.atomic_or(element_ptr(count, 2), cutlass.Int32(1))


@cute.kernel
def _publish(arg_body_factor: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_factors: cute.Tensor, arg_iteration_Next: cute.Tensor):
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    v = block * 128 + cute.arch.thread_idx()[0]
    if v < cute.size(arg_iteration_Next, mode=[1]):
        _publish_factors(w, v, arg_body_factor=arg_body_factor, arg_candidates_I=arg_candidates_I, arg_integration_factors=arg_integration_factors, arg_iteration_Next=arg_iteration_Next)


publish = batched_kernel(_publish, "arg_iteration_Next")

@cute.kernel
def _header(arg_candidates_I: cute.Tensor, arg_integration_status: cute.Tensor, capacity: cutlass.Int32):
    w = cute.arch.block_idx()[0]
    arg_candidates_I[w, Field.candidate_count] = min(
        cutlass.Int32(arg_integration_status[w, 0]), capacity
    )


header = batched_kernel(_header, "arg_candidates_I", tile=None, threads=1)

@cute.kernel
def _initialize_dat(arg_candidates_ActiveCount: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_search_data_Sizes: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    v = _block * 128 + cute.arch.thread_idx()[0]
    _initialize_vertex(w, v, arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_integration_integers=arg_integration_integers, arg_integration_status=arg_integration_status, arg_iteration_Caps=arg_iteration_Caps, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous, arg_search_data_Sizes=arg_search_data_Sizes)


initialize_dat = batched_kernel(_initialize_dat, "arg_iteration_Next")

@cute.kernel
def _initialize_refinement(
    arg_Counts: cute.Tensor, arg_Cursor: cute.Tensor, arg_Dirty: cute.Tensor,
    arg_Offsets: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_I: cute.Tensor,
    arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor,
    arg_iteration_Previous: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor,
    handle: cutlass.Int64,
):
    from enjade.aot.backend import set_conditional

    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    i = block * 128 + cute.arch.thread_idx()[0]
    if handle != 0 and w == 0 and i == 0:
        active = cutlass.Boolean(False)
        for world in cutlass.range(cute.size(arg_candidates_ActiveCount, mode=[0])):
            active = active or arg_candidates_ActiveCount[world] != 0
        set_conditional(cutlass.Uint64(handle), cutlass.Uint32(active))
    if i < cute.size(arg_iteration_Next, mode=[1]):
        # An empty reduction leaves Next at its initial cap. Match the
        # offset scan and the last gather even when the body is skipped.
        if arg_candidates_ActiveCount[w] == 0:
            arg_Offsets[w, i + 1] = 0
            arg_iteration_Previous[w, i] = arg_iteration_Next[w, i]
        arg_Counts[w, i], arg_Cursor[w, i], arg_Dirty[w, i] = (0, 0, 0)
    if i == 0:
        arg_candidates_I[w, Field.candidate_count] = min(
            cutlass.Int32(arg_integration_status[w, 0]), cute.size(arg_candidates_Active, mode=[1])
        )
        arg_Offsets[w, 0] = 0


initialize_refinement = batched_kernel(_initialize_refinement, "arg_iteration_Next")

@cute.kernel
def _index(arg_Counts: cute.Tensor, arg_Kind: cute.Tensor, arg_Owners: cute.Tensor, arg_Values: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_factors: cute.Tensor, arg_iteration_Next: cute.Tensor, jobs: cutlass.Int32):
    block, w = cute.arch.block_idx()[:2]
    integers = leading_slice(arg_candidates_I, w)
    for row in cutlass.range(block * 128 + cute.arch.thread_idx()[0], arg_candidates_ActiveCount[w], jobs * 128):
        e = cutlass.Int32(arg_candidates_Active[w, row])
        enabled = cutlass.Boolean(True)
        ids, = local_arrays(1, (4,), cutlass.Int32)
        for h in cutlass.range_constexpr(4):
            v = integers[integers[Field.dat_candidates] + 5 * e + 1 + h]
            ids[h] = _unknown(integers, v, arg_integration_factors, arg_iteration_Next)
            if (
                integers[Field.rigid_dat_disabled] != 0
                and ids[h] >= integers[Field.vertex_count]
            ):
                enabled = False
        arg_Kind[w, row] = (integers[integers[Field.dat_candidates] + 5 * e] if enabled else -1)
        for h in cutlass.range_constexpr(4):
            arg_Owners[w, row, h] = ids[h]
            if enabled and cutlass.Float32(arg_candidates_Coefficients[w, e, 4 + h]) < 0:
                cute.arch.atomic_add(element_ptr(arg_Counts, w, ids[h]), cutlass.Int32(1))
        for h in cutlass.range_constexpr(8):
            arg_Values[w, row, h] = cutlass.Float32(arg_candidates_Coefficients[w, e, h])


index = batched_kernel(_index, "arg_iteration_Next", jobs="jobs")

@cute.kernel
def _prefix(arg_Counts: cute.Tensor, arg_Offsets: cute.Tensor, arg_iteration_Next: cute.Tensor):

    w, thread = cute.arch.block_idx()[0], cute.arch.thread_idx()[0]
    count = cute.size(arg_iteration_Next, mode=[1])
    lane, warp = thread % 32, thread // 32
    # One warp scans four coalesced strips. Exchange their sums once
    # per 2048 owners, keeping the offsets in vertex order on replay.
    totals = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout((16,)))
    partial, = local_arrays(1, (4,), cutlass.Int32)
    carry = cutlass.Int32(0)
    for start in cutlass.range(0, count, 2048):
        base = start + warp * 128 + lane
        for j in cutlass.range_constexpr(4):
            value = cutlass.Int32(0)
            if base + 32 * j < count:
                value = arg_Counts[w, base + 32 * j]
            for level in cutlass.range_constexpr(5):
                prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
                if lane >= 1 << level:
                    value += prior
            partial[j] = value
        total = cutlass.Int32(0)
        for j in cutlass.range_constexpr(4):
            partial[j] += total
            total = cute.arch.shuffle_sync(partial[j], 31)
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        # Each warp scans the same sixteen totals. Reading them before
        # the next tile writes shared memory also protects the carry.
        value = cutlass.Int32(0)
        if lane < 16:
            value = totals[lane]
        cute.arch.sync_threads()
        for level in cutlass.range_constexpr(4):
            prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
            if lane >= 1 << level:
                value += prior
        offset = carry + (cute.arch.shuffle_sync(value, warp) - total)
        carry += cute.arch.shuffle_sync(value, 15)
        for j in cutlass.range_constexpr(4):
            if base + 32 * j < count:
                arg_Offsets[w, base + 32 * j + 1] = offset + partial[j]


prefix = batched_kernel(_prefix, "arg_iteration_Next", tile=None, threads=512)

@cute.kernel
def _bounds(arg_Bounds: cute.Tensor, arg_Cursor: cute.Tensor, arg_Dirty: cute.Tensor, arg_Entries: cute.Tensor, arg_Kind: cute.Tensor, arg_Offsets: cute.Tensor, arg_Owners: cute.Tensor, arg_Values: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, first: cutlass.Boolean, jobs: cutlass.Int32):
    block, w = cute.arch.block_idx()[:2]
    for row in cutlass.range(block * 128 + cute.arch.thread_idx()[0], arg_candidates_ActiveCount[w], jobs * 128):
        if cutlass.Int32(arg_Kind[w, row]) >= 0:
            ids, = local_arrays(1, (4,), cutlass.Int32)
            c, gaps = local_arrays(2, (4,))
            dirty = cutlass.Boolean(first)
            for h in cutlass.range_constexpr(4):
                ids[h] = cutlass.Int32(arg_Owners[w, row, h])
                c[h] = cutlass.Float32(arg_Values[w, row, 4 + h])
                if not first:
                    if c[h] > 0:
                        if arg_iteration_Next[w, ids[h]] != arg_iteration_Previous[w, ids[h]]:
                            dirty = True
            if dirty:
                for h in cutlass.range_constexpr(4):
                    gaps[h] = cutlass.Float32(arg_Values[w, row, h])
                bounds, = local_arrays(1, (4,), cutlass.Float32)
                pair = DATPairData(arg_Kind[w, row], c, gaps, ids)
                _pair_bounds(w, pair, bounds, arg_candidates_I, arg_integration_scalars, arg_iteration_Next)
                for h in cutlass.range_constexpr(4):
                    if c[h] < 0:
                        changed = cutlass.Boolean(first)
                        if not first:
                            changed = bounds[h] != cutlass.Float32(arg_Bounds[w, row, h])
                        if changed:
                            arg_Bounds[w, row, h] = bounds[h]
                            cute.arch.atomic_or(element_ptr(arg_Dirty, w, ids[h]), cutlass.Int32(1))
                        if first:
                            slot = cute.arch.atomic_add(element_ptr(arg_Cursor, w, ids[h]), cutlass.Int32(1))
                            arg_Entries[w, arg_Offsets[w, ids[h]] + slot] = (4 * row + h)


bounds = batched_kernel(_bounds, "arg_iteration_Next", jobs="jobs")

@cute.kernel
def _gather(arg_Bounds: cute.Tensor, arg_Counts: cute.Tensor, arg_Dirty: cute.Tensor, arg_Entries: cute.Tensor, arg_Offsets: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor):

    # One subgroup per owner. All lanes participate in the reduction
    # even for clean owners and the last partial tile.
    block, w = cute.arch.block_idx()[:2]
    thread = cute.arch.thread_idx()[0]
    owner = block * 16 + thread // 8
    lane = thread % 8
    valid = owner < cute.size(arg_iteration_Next, mode=[1])
    dirty = cutlass.Boolean(False)
    minimum = cutlass.Float32(1.0)
    if valid:
        dirty = cutlass.Int32(arg_Dirty[w, owner]) != 0
        if dirty:
            minimum = cutlass.Float32(arg_iteration_Caps[w, owner])
            count = cutlass.Int32(arg_Counts[w, owner])
            offset = cutlass.Int32(arg_Offsets[w, owner])
            for i in cutlass.range(lane, count, 8):
                entry = arg_Entries[w, offset + i]
                minimum = min(minimum, arg_Bounds[w, entry // 4, entry % 4])
    for level in cutlass.range_constexpr(3):
        minimum = min(minimum, cute.arch.shuffle_sync_down(minimum, 4 >> level, mask_and_clamp=0x181f))
    if lane == 0 and valid:
        arg_iteration_Previous[w, owner] = arg_iteration_Next[w, owner]
        if dirty:
            arg_iteration_Next[w, owner] = minimum
            arg_Dirty[w, owner] = 0


gather = batched_kernel(_gather, "arg_iteration_Next", tile=16)

@cute.jit
def _clear_contact_slot(w, v, arg_assembly_data_contact_ends: cute.Tensor, arg_history_control: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_plane_data_counts: cute.Tensor, local_n: cutlass.Int32, local_capacity: cutlass.Int32):
    layout = view(arg_integration_integers, (cute.size(arg_integration_integers, mode=[1]),), dtype=cutlass.Int32)
    if v < local_n:
        arg_assembly_data_contact_ends[w, v] = arg_integration_integers[
            w, layout[Field.contact_offsets] + v
        ]
    if v == local_n:
        arg_integration_integers[w, layout[Field.contact_offsets] + local_n] = 0
    if v == 0:
        arg_integration_integers[w, Field.candidate_count] = 0
        arg_integration_integers[w, Field.contact_count] = 0
        arg_integration_integers[w, Field.dat_vertex_count] = 0
        arg_integration_status[w, 0] = 0
        arg_integration_status[w, 1] = 0
        if cutlass.Int32(arg_plane_data_counts[w]) > local_capacity:
            cute.arch.atomic_or(element_ptr(arg_integration_status, w, 2), cutlass.Int32(1))
        if cutlass.Int32(arg_history_control[w, 0]) < 2147483647:
            arg_history_control[w, 0] = cutlass.Int32(arg_history_control[w, 0]) + 1
        else:
            cute.arch.atomic_or(element_ptr(arg_integration_status, w, 2), cutlass.Int32(2))
        arg_history_control[w, 1] = 0
        arg_history_control[w, 2] = 0
        arg_history_control[w, 3] = 0


@cute.kernel
def _empty_refresh(arg_assembly_data_contact_ends: cute.Tensor, arg_history_control: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_plane_data_counts: cute.Tensor, local_n: cutlass.Int32, local_capacity: cutlass.Int32):
    v = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    _clear_contact_slot(cute.arch.block_idx()[1], v, arg_assembly_data_contact_ends, arg_history_control, arg_integration_integers, arg_integration_status, arg_plane_data_counts, local_n, local_capacity)


@variants(())
@kernel_launcher(_empty_refresh)
@cute.jit
def empty_refresh(*args):
    a = empty_refresh.arguments(*args)
    _empty_refresh(*args[:-1]).launch(
        grid=[cute.ceil_div(a.local_n + 1, 128), cute.size(a.arg_integration_integers, mode=[0]), 1], block=[128, 1, 1], stream=a.stream)

@cute.kernel
def _planes(analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_plane_data_table: cute.Tensor, plane_count: cutlass.Int32, bodies: cutlass.Int32, first: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    v = first + block * 128 + cute.arch.thread_idx()[0]
    if v < cute.size(arg_iteration_Next, mode=[1]):
        _plane_accept_point(w, v, analytic, plane_count, bodies, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_scalars=arg_integration_scalars, arg_iteration_Caps=arg_iteration_Caps, arg_iteration_Next=arg_iteration_Next, arg_plane_data_table=arg_plane_data_table)


@variants((False,), (True,))
@kernel_launcher(_planes)
@cute.jit
def planes(*args):
    a = planes.arguments(*args)
    # Embedded samples have already been bounded through their grid stencils
    # in the mixed spatial solver. The ordinary solver passes first=0.
    remaining = cute.size(a.arg_integration_factors, mode=[1]) - a.first
    if remaining > 0:
        _planes(*args[:-1]).launch(
            grid=[cute.ceil_div(remaining, 128), cute.size(a.arg_iteration_Next, mode=[0]), 1],
            block=[128, 1, 1], stream=a.stream)


@cute.kernel
def _prepare(analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_factor: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_plane_data_table: cute.Tensor, arg_search_data_Sizes: cute.Tensor, threads: cutlass.Int32, empty_mesh: cutlass.Boolean, plane_count: cutlass.Int32, bodies: cutlass.Int32):
    w = cute.arch.block_idx()[0]
    v = cute.arch.thread_idx()[0]
    _initialize_vertex(w, v, arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_integration_integers=arg_integration_integers, arg_integration_status=arg_integration_status, arg_iteration_Caps=arg_iteration_Caps, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous, arg_search_data_Sizes=arg_search_data_Sizes)
    cute.arch.sync_threads()
    if v < cute.size(arg_integration_factors, mode=[1]):
        _plane_accept_point(w, v, analytic, plane_count, bodies, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_scalars=arg_integration_scalars, arg_iteration_Caps=arg_iteration_Caps, arg_iteration_Next=arg_iteration_Next, arg_plane_data_table=arg_plane_data_table)

    if empty_mesh:
        cute.arch.sync_threads()
        if v < cute.size(arg_iteration_Next, mode=[1]):
            _publish_factors(w, v, arg_body_factor=arg_body_factor, arg_candidates_I=arg_candidates_I, arg_integration_factors=arg_integration_factors, arg_iteration_Next=arg_iteration_Next)
        if v == 0:
            (arg_candidates_I)[w, Field.candidate_count] = 0


prepare = batched_kernel(_prepare, "arg_iteration_Next", (False,), (True,), tile=None, threads=None)

@cute.kernel
def _scan_geometry(kind: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_Geometry: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_search_data_Queue: cute.Tensor, arg_search_data_Sizes: cute.Tensor, arg_search_data_search_motion: cute.Tensor, predict: cutlass.Int32, compact: cutlass.Int32, jobs: cutlass.Int32):
    block, world, _ = cute.arch.block_idx()
    queue = leading_slice(arg_search_data_Queue, world)
    start = block * 32 + cute.arch.thread_idx()[0]
    for slot in cutlass.range(start, arg_search_data_Sizes[world, kind], cute.arch.grid_dim()[0] * 32):
        source = slot if kind == 0 else cute.size(queue, mode=[0]) - 1 - slot
        _emit_pair(world, kind, queue[source, 0], queue[source, 1], analytic, predict, compact, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_Active=arg_candidates_Active, arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_candidates_Coefficients=arg_candidates_Coefficients, arg_candidates_Geometry=arg_candidates_Geometry, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous, arg_search_data_search_motion=arg_search_data_search_motion)


@variants((0, False), (1, False), (0, True), (1, True))
@kernel_launcher(_scan_geometry)
@cute.jit
def scan_geometry(*args):
    a = scan_geometry.arguments(*args)
    _scan_geometry(*args[:-1]).launch(
        grid=[a.jobs, cute.size(a.arg_integration_status, mode=[0]), 1], block=[32, 1, 1], stream=a.stream)

def aot_exports():
    return kernel_exports("contact_dat_refine", publish, header, initialize_dat, initialize_refinement, index, prefix, bounds, gather, empty_refresh, planes, prepare, scan_geometry)


def aot_arguments(function, choices):
    return tensor_arguments(function, choices, contact_layout)
