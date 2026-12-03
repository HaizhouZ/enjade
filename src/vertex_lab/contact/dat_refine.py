# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""DAT state, acceptance and finite-pass refinement."""

from __future__ import annotations

from typing import TYPE_CHECKING
import cutlass
from cutlass import cute
from vertex_lab.common.math import nextafter
from cutlass.utils import SmemAllocator
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.views import local_arrays, view
from vertex_lab.contact.geometry import pair_fraction, rigid_support, shape_direction
from vertex_lab.model.body_math import curve_fraction
from vertex_lab.common.device import warp_increment
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.common.views import leading_slice
from vertex_lab.contact.geometry import (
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
from vertex_lab.contact.geometry import primitive_pair
from vertex_lab.contact.geometry import local_pair_radius, vertex_shape
from vertex_lab.contact.views import (
    DATPairData,
    ContactGeometryData,
    _primitive_distance, _prepare_mesh,
    ShapeStateData,
)
from vertex_lab.common.math import dot


if TYPE_CHECKING:
    pass


from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda

@cute.jit
def _unknown(w, v, out, *, arg_candidates_I: cute.Tensor, arg_integration_factors: cute.Tensor, arg_iteration_Next: cute.Tensor):
    I = view(
        arg_candidates_I,
        (cute.size(arg_candidates_I, mode=[1]),),
        offset=w * cute.size(arg_candidates_I, mode=[1]),
    )
    n = cute.size(arg_integration_factors, mode=[1])
    bodies = cute.size(arg_iteration_Next, mode=[1]) - n
    out[0] = v
    if I[Field.dat_group] != 0:
        out[0] = I[I[Field.dat_group] + v]
    if bodies > 0:
        owner = I[I[Field.vertex_body] + v]
        if owner >= 0:
            out[0] = n + owner



@cute.jit
def _pair_bounds(w, pair, bounds, updated=False, *, arg_candidates_I: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor):
    gamma = arg_integration_scalars[w, cutlass.Int32(arg_candidates_I[w, Field.dat_gamma])]
    previous = arg_iteration_Next if updated else arg_iteration_Previous
    kind, c, gaps, owners = pair.kind, pair.coefficients, pair.gaps, pair.owners
    fraction = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    for h in cutlass.range_constexpr(4):
        bounds[h] = 1.0
    for h in cutlass.range_constexpr(4):
        if kind != 0 or h < 3:
            a = (0 if kind == 0 else h // 2)
            b = (h + 1 if kind == 0 else 2 + h % 2)
            pair_fraction(
                c[a],
                c[b],
                gaps[h],
                previous[w, owners[a]],
                previous[w, owners[b]],
                gamma,
                fraction,
            )
            if c[a] < 0:
                bounds[a] = min(bounds[a], fraction[0])
            if c[b] < 0:
                bounds[b] = min(bounds[b], fraction[0])



@cute.jit
def _publish_factors(w, v, *, arg_body_factor: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_factors: cute.Tensor, arg_iteration_Next: cute.Tensor):
    n = cute.size(arg_integration_factors, mode=[1])
    if v < n:
        arg_integration_factors[w, v] = arg_iteration_Next[
            w,
            (arg_candidates_I[w, cutlass.Int32(arg_candidates_I[w, Field.dat_group]) + v] if cutlass.Int32(arg_candidates_I[w, Field.dat_group]) != 0 else v),
        ]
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
    I, F, D, Curve, Table = (
        arg_candidates_I,
        arg_integration_scalars,
        arg_integration_displacement,
        arg_body_curve,
        arg_plane_data_table,
    )
    Caps, Next, planes = arg_iteration_Caps, arg_iteration_Next, plane_count
    Pose = arg_body_anchor if analytic else None
    Motion = arg_body_motion if analytic else None
    integers = view(I, (cute.size(I, mode=[1]),), offset=w * cute.size(I, mode=[1]), dtype=cutlass.Int32)
    scalars = view(F, (cute.size(F, mode=[1]),), offset=w * cute.size(F, mode=[1]), dtype=cutlass.Float32)

    enabled = cutlass.Boolean(False)
    if v < n:
        enabled = (integers[Field.rigid_dat_disabled] == 0
                   or bodies == 0 or v < integers[Field.soft_vertex_count])
        mask = cutlass.Int32(integers[Field.collision_vertex_mask])
        if mask != 0:
            enabled = enabled and integers[mask + v] != 0
    if enabled:
        index = cutlass.Int32(v)
        if integers[Field.dat_group] != 0:
            index = integers[integers[Field.dat_group] + v]
        rigid = cutlass.Boolean(False)
        if bodies > 0:
            owner = integers[integers[Field.vertex_body] + v]
            if owner >= 0:
                index = n + owner
                rigid = True
        cap = cutlass.Float32(1)
        for plane in cutlass.range(planes):
            shape = cutlass.Int32(-1)
            if Pose is not None:
                shape = vertex_shape(integers, v)
            t = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
            if cutlass.const_expr(Pose is not None):
                if shape >= 0:
                    meta = integers[Field.shape_geometry]
                    shape_state = ShapeStateData.from_packed(
                        integers,
                        scalars,
                        meta,
                        Pose,
                        motion=Motion,
                        shapes=True,
                        data=True,
                        vertices=True,
                        radii=True,
                    )
                    normal, negative, origin, point = local_arrays(4, (3,), cutlass.Float32)
                    coefficient = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        normal[k] = Table[w, plane, k]
                        negative[k] = -normal[k]
                        origin[k] = 0.0
                    rigid_support(shape_state, w, shape, negative, origin, point)
                    shape_direction(shape_state, w, shape, normal, coefficient)
                    gap = cutlass.Float32(-cutlass.Float32(Table[w, plane, 7]) - scalars[integers[Field.collision_thickness] + v])
                    scale = cutlass.Float32(scalars[integers[Field.length_scale]])
                    for k in cutlass.range_constexpr(3):
                        gap = cute.math.fma(
                            normal[k], point[k], gap, rounding=cute.math.RoundingMode.DOWN
                        )
                        scale = max(scale, abs(cutlass.Float32(point[k])))
                    curve_fraction(
                        -coefficient[0],
                        0.0,
                        max(
                            0.0, cute.math.fma(-8e-7, scale, gap, rounding=cute.math.RoundingMode.DOWN)
                        ),
                        scalars[integers[Field.dat_gamma]],
                        t,
                    )
            if shape < 0:
                budget = cutlass.Float32(-cutlass.Float32(Table[w, plane, 7]) - scalars[integers[Field.collision_thickness] + v])
                closing = cutlass.Float32(0)
                curvature = cutlass.Float32(0)
                if bodies > 0:
                    if rigid:
                        curvature = Curve[w, v, 3]
                for k in cutlass.range_constexpr(3):
                    budget = cute.math.fma(
                        Table[w, plane, k],
                        scalars[integers[Field.reference] + 3 * v + k],
                        budget,
                        rounding=cute.math.RoundingMode.DOWN,
                    )
                    velocity = cutlass.Float32(D[w, v, k])
                    if bodies > 0:
                        if rigid:
                            velocity = Curve[w, v, k]
                    closing = cute.math.fma(
                        -cutlass.Float32(Table[w, plane, k]), velocity, closing, rounding=cute.math.RoundingMode.UP
                    )
                curve_fraction(
                    cutlass.Float32(closing),
                    curvature,
                    cutlass.Float32(budget),
                    scalars[integers[Field.dat_gamma]],
                    t,
                )
            cap = min(cap, t[0])
        cute.arch.atomic_fmin(Caps.iterator + (w) * cute.get(Caps.stride, mode=[0]) + (index) * cute.get(Caps.stride, mode=[1]), cap)
        cute.arch.atomic_fmin(Next.iterator + (w) * cute.get(Next.stride, mode=[0]) + (index) * cute.get(Next.stride, mode=[1]), cap)



@cute.jit
def _accept(world, pair, changed, *, arg_candidates_I: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor):
    w = world
    I = leading_slice(arg_candidates_I, w)
    owners = pair.owners
    enabled = cutlass.Boolean(True)
    if I[Field.rigid_dat_disabled] != 0:
        for h in cutlass.range_constexpr(4):
            if owners[h] >= I[Field.vertex_count]:
                enabled = False
    changed[0] = False
    if enabled:
        bounds = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        _pair_bounds(w, pair, bounds, arg_candidates_I=arg_candidates_I, arg_integration_scalars=arg_integration_scalars, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous)
        for h in cutlass.range_constexpr(4):
            if bounds[h] < 1.0:
                changed[0] = True
                cute.arch.atomic_fmin(arg_iteration_Next.iterator + (w) * cute.get(arg_iteration_Next.stride, mode=[0]) + (owners[h]) * cute.get(arg_iteration_Next.stride, mode=[1]), bounds[h])



@cute.jit
def _direction(world, pair, *, arg_body_curve: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_iteration_Previous: cute.Tensor):
    w = world
    n = cute.size(arg_integration_displacement, mode=[1])
    bodies = cute.size(arg_iteration_Previous, mode=[1]) - n
    kind, ids, owners = pair.kind, pair.ids, pair.owners
    normal, c = pair.normal, pair.coefficients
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
def _prepare_geometry(world, pair, e, *, arg_body_curve: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_Geometry: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Previous: cute.Tensor):
    w = world
    I = leading_slice(arg_candidates_I, w)
    F = leading_slice(arg_integration_scalars, w)
    Geometry = arg_candidates_Geometry
    kind, ids = pair.kind, pair.ids
    normal, c, gaps = pair.normal, pair.coefficients, pair.gaps
    _direction(world, pair, arg_body_curve=arg_body_curve, arg_integration_displacement=arg_integration_displacement, arg_iteration_Previous=arg_iteration_Previous)
    unrestricted = cutlass.Boolean((normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
        >= 0.5)
    for k in cutlass.range_constexpr(3):
        unrestricted = unrestricted and cute.math.isfinite(normal[k])
    for h in cutlass.range_constexpr(4):
        a = (0 if kind == 0 else h // 2)
        b = (min(h + 1, 3) if kind == 0 else 2 + h % 2)
        gaps[h] = -F[I[Field.collision_thickness] + ids[a]] - F[I[Field.collision_thickness] + ids[b]]
        publication_scale = cutlass.Float32(F[I[Field.length_scale]])
        for k in cutlass.range_constexpr(3):
            publication_scale = max(
                publication_scale,
                max(
                    abs(F[I[Field.reference] + 3 * ids[a] + k]),
                    abs(F[I[Field.reference] + 3 * ids[b] + k]),
                ),
            )
            gaps[h] = cute.math.fma(
                normal[k],
                F[I[Field.reference] + 3 * ids[a] + k],
                gaps[h],
                rounding=cute.math.RoundingMode.DOWN,
            )
            gaps[h] = cute.math.fma(
                -normal[k],
                F[I[Field.reference] + 3 * ids[b] + k],
                gaps[h],
                rounding=cute.math.RoundingMode.DOWN,
            )
            # Preserve a positive separation through FP32 anchor publication.
        if (
            cute.math.mul(gaps[h], 1.0 - F[I[Field.dat_gamma]], rounding=cute.math.RoundingMode.DOWN)
            < 8e-7 * publication_scale
        ):
            gaps[h] = cute.math.add(
                gaps[h], -(8e-7 * publication_scale), rounding=cute.math.RoundingMode.DOWN
            )
        closing = cute.math.add(
            max(-c[a], 0.0), max(-c[b], 0.0), rounding=cute.math.RoundingMode.UP
        )
        budget = cute.math.mul(F[I[Field.dat_gamma]], gaps[h], rounding=cute.math.RoundingMode.DOWN)
        unrestricted = (
            unrestricted
            and gaps[h] >= 0
            and budget >= closing
            and cute.math.isfinite(gaps[h])
            and cute.math.isfinite(c[h])
        )
    if not unrestricted:
        projected, scales = local_arrays(2, (4,))
        repair = cutlass.Boolean((
                normal[0] * normal[0]
                + normal[1] * normal[1]
                + normal[2] * normal[2]
            )
            < 0.5)
        for h in cutlass.range_constexpr(4):
            a = (0 if kind == 0 else h // 2)
            b = (min(h + 1, 3) if kind == 0 else 2 + h % 2)
            projected[h] = -F[I[Field.collision_thickness] + ids[a]] - F[I[Field.collision_thickness] + ids[b]]
            scales[h] = cutlass.Float32(F[I[Field.length_scale]])
            for k in cutlass.range_constexpr(3):
                ra = cutlass.Float32(F[I[Field.reference] + 3 * ids[a] + k])
                rb = cutlass.Float32(F[I[Field.reference] + 3 * ids[b] + k])
                projected[h] = cute.math.fma(
                    normal[k], ra, projected[h], rounding=cute.math.RoundingMode.DOWN
                )
                projected[h] = cute.math.fma(
                    -normal[k], rb, projected[h], rounding=cute.math.RoundingMode.DOWN
                )
                scales[h] = max(scales[h], max(abs(ra), abs(rb)))
            if projected[h] < 0:
                repair = True
        if repair:
            p0, p1, p2, p3, nearest, sep = local_arrays(6, (3,), cutlass.Float32)
            st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            bary = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            u, v, offset = local_arrays(3, (3,), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                origin = cutlass.Float32(F[I[Field.reference] + 3 * ids[0] + k])
                p0[k] = 0.0
                p1[k] = cutlass.Float32(F[I[Field.reference] + 3 * ids[1] + k]) - origin
                p2[k] = cutlass.Float32(F[I[Field.reference] + 3 * ids[2] + k]) - origin
                p3[k] = cutlass.Float32(F[I[Field.reference] + 3 * ids[3] + k]) - origin
            if kind == 0:
                closest_triangle(p1, p2, p3, p0, nearest, cutlass.Float32, bary)
                for k in cutlass.range_constexpr(3):
                    sep[k] = -nearest[k]
                if bary[0] > 0 and bary[1] > 0 and bary[2] > 0:
                    for k in cutlass.range_constexpr(3):
                        u[k], v[k], offset[k] = p2[k] - p1[k], p3[k] - p1[k], -p1[k]
                    interior_separation(u, v, offset, sep)
                elif bary[0] > 0 and bary[2] > 0:
                    for k in cutlass.range_constexpr(3):
                        u[k], offset[k] = p3[k] - p1[k], -p1[k]
                    edge_separation(u, offset, sep)
                elif bary[0] > 0 and bary[1] > 0:
                    for k in cutlass.range_constexpr(3):
                        u[k], offset[k] = p2[k] - p1[k], -p1[k]
                    edge_separation(u, offset, sep)
                elif bary[1] > 0 and bary[2] > 0:
                    for k in cutlass.range_constexpr(3):
                        u[k], offset[k] = p3[k] - p2[k], -p2[k]
                    edge_separation(u, offset, sep)
            else:
                edge_st(
                    p0,
                    p1,
                    p2,
                    p3,
                    st,
                    1e-24 * F[I[Field.length_scale]] * F[I[Field.length_scale]],
                    cutlass.Float32,
                )
                for k in cutlass.range_constexpr(3):
                    nearest[k] = p2[k] + st[1] * (p3[k] - p2[k])
                    sep[k] = st[0] * p1[k] - nearest[k]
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
            length = cute.math.sqrt(sep[0] * sep[0] + sep[1] * sep[1] + sep[2] * sep[2])
            valid_length = cutlass.Boolean(length >= 1e-14 * F[I[Field.length_scale]])
            for k in cutlass.range_constexpr(3):
                normal[k] = cutlass.Float32(sep[k] / max(length, 1e-30))
            if kind == 0:
                invalid = cutlass.Boolean(not valid_length)
                for h in cutlass.range_constexpr(3):
                    projection = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(3):
                        ra = F[I[Field.reference] + 3 * ids[0] + k]
                        rb = F[I[Field.reference] + 3 * ids[h + 1] + k]
                        projection = cute.math.fma(
                            normal[k], ra, projection, rounding=cute.math.RoundingMode.DOWN
                        )
                        projection = cute.math.fma(
                            -normal[k], rb, projection, rounding=cute.math.RoundingMode.DOWN
                        )
                    invalid = invalid or projection < -8e-7 * scales[h]
                if invalid:
                    face = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        u[k] = p2[k] - p1[k]
                        v[k] = p3[k] - p1[k]
                    for k in cutlass.range_constexpr(3):
                        face[k] = (
                            u[(k + 1) % 3] * v[(k + 2) % 3]
                            - u[(k + 2) % 3] * v[(k + 1) % 3]
                        )
                    face_length = cute.math.sqrt(
                        face[0] * face[0]
                        + face[1] * face[1]
                        + face[2] * face[2]
                    )
                    side_value = -(
                        face[0] * p1[0] + face[1] * p1[1] + face[2] * p1[2]
                    )
                    if (
                        face_length
                        > 1e-14 * F[I[Field.length_scale]] * F[I[Field.length_scale]]
                        and abs(side_value) > 0
                    ):
                        valid_length = True
                        for k in cutlass.range_constexpr(3):
                            normal[k] = (
                                (face[k] if side_value >= 0 else -face[k])
                                / face_length
                            )
            if kind == 1:
                invalid = cutlass.Boolean(not valid_length)
                for h in cutlass.range_constexpr(4):
                    value = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(3):
                        ra = F[I[Field.reference] + 3 * ids[h // 2] + k]
                        rb = F[I[Field.reference] + 3 * ids[2 + h % 2] + k]
                        value = cute.math.fma(normal[k], ra, value, rounding=cute.math.RoundingMode.DOWN)
                        value = cute.math.fma(-normal[k], rb, value, rounding=cute.math.RoundingMode.DOWN)
                    invalid = invalid or value < -8e-7 * scales[h]
                if invalid:
                    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
                    candidate = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Boolean)
                    for h in cutlass.range_constexpr(4):
                        for k in cutlass.range_constexpr(3):
                            points[h, k] = F[I[Field.reference] + 3 * ids[h] + k]
                    separating_edge_normal(points, candidate, valid)
                    if valid[0]:
                        valid_length = True
                        for k in cutlass.range_constexpr(3):
                            normal[k] = candidate[k]
            for k in cutlass.range_constexpr(3):
                Geometry[w, e, k] = normal[k]
                Geometry[w, e, 3 + k] = cutlass.Float32(
                    nearest[k] + cutlass.Float32(F[I[Field.reference] + 3 * ids[0] + k])
                )
                Geometry[w, e, 6 + k] = cutlass.Float32(sep[k])
            if not valid_length:
                cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(32))
        for k in cutlass.range_constexpr(3):
            if not cute.math.isfinite(normal[k]):
                cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(32))
        _direction(world, pair, arg_body_curve=arg_body_curve, arg_integration_displacement=arg_integration_displacement, arg_iteration_Previous=arg_iteration_Previous)
        for h in cutlass.range_constexpr(4):
            a = (0 if kind == 0 else h // 2)
            b = (min(h + 1, 3) if kind == 0 else 2 + h % 2)
            value = cutlass.Float32(projected[h])
            if repair:
                value = -F[I[Field.collision_thickness] + ids[a]] - F[I[Field.collision_thickness] + ids[b]]
                for k in cutlass.range_constexpr(3):
                    ra = cutlass.Float32(F[I[Field.reference] + 3 * ids[a] + k])
                    rb = cutlass.Float32(F[I[Field.reference] + 3 * ids[b] + k])
                    value = cute.math.fma(normal[k], ra, value, rounding=cute.math.RoundingMode.DOWN)
                    value = cute.math.fma(-normal[k], rb, value, rounding=cute.math.RoundingMode.DOWN)
            if value < -8e-7 * scales[h]:
                cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(32))
            if value * (1.0 - cutlass.Float32(F[I[Field.dat_gamma]])) < 8e-7 * scales[h]:
                value = max(cutlass.Float32(0), value - 8e-7 * scales[h])
            gaps[h] = cutlass.Float32(value)

    for h in cutlass.range_constexpr(4):
        arg_candidates_Coefficients[w, e, h] = gaps[h]
        arg_candidates_Coefficients[w, e, 4 + h] = c[h]



@cute.jit
def _reference(world, e, geometry, *, arg_candidates_I: cute.Tensor, arg_integration_scalars: cute.Tensor):
    I = leading_slice(arg_candidates_I, world)
    F = leading_slice(arg_integration_scalars, world)
    r = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
    a, b, c, d, close, c1, c2, sep, normal, base = local_arrays(10, (3,), cutlass.Float32)
    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    for j in cutlass.range_constexpr(4):
        v = I[I[Field.dat_candidates] + 5 * e + j + 1]
        for k in cutlass.range_constexpr(3):
            r[j, k] = F[I[Field.reference] + 3 * v + k]
    for k in cutlass.range_constexpr(3):
        a[k], b[k], c[k], d[k] = r[0, k], r[1, k], r[2, k], r[3, k]
    if I[I[Field.dat_candidates] + 5 * e] == 0:
        closest_triangle(b, c, d, a, close)
        for k in cutlass.range_constexpr(3):
            sep[k] = r[0, k] - close[k]
        if norm(sep) < 1e-12:
            for k in cutlass.range_constexpr(3):
                normal[k] = 0.0
                base[k] = r[0, k]
        else:
            unit(sep, normal)
            for k in cutlass.range_constexpr(3):
                base[k] = close[k]
    else:
        edge_st(a, b, c, d, st, epsilon=1e-6)
        for k in cutlass.range_constexpr(3):
            c1[k] = r[0, k] + (r[1, k] - r[0, k]) * st[0]
            c2[k] = r[2, k] + (r[3, k] - r[2, k]) * st[1]
            sep[k] = c1[k] - c2[k]
        if norm(sep) < 1e-12:
            robust_normal(a, b, c, d, normal)
            for k in cutlass.range_constexpr(3):
                base[k] = c1[k] * 0.5 + c2[k] * 0.5
        else:
            unit(sep, normal)
            for k in cutlass.range_constexpr(3):
                base[k] = c2[k]
    for k in cutlass.range_constexpr(3):
        geometry[k] = normal[k]
        geometry[k + 3] = base[k]
        geometry[k + 6] = sep[k]
    geometry[9] = cutlass.Float32(norm(sep) < 1e-12)



@cute.jit
def _body_reference(world, e, geometry, *, arg_candidates_I: cute.Tensor, arg_integration_scalars: cute.Tensor):
    I = leading_slice(arg_candidates_I, world)
    F = leading_slice(arg_integration_scalars, world)
    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
    a, b, c, d, first, second, sep = local_arrays(7)
    st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    origin = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        origin[k] = F[
            I[Field.reference] + 3 * I[I[Field.dat_candidates] + 5 * e + 1] + k
        ]
    for h in cutlass.range_constexpr(4):
        vertex = I[I[Field.dat_candidates] + 5 * e + h + 1]
        for k in cutlass.range_constexpr(3):
            points[h, k] = F[I[Field.reference] + 3 * vertex + k] - origin[k]
    for k in cutlass.range_constexpr(3):
        a[k], b[k], c[k], d[k] = (
            points[0, k],
            points[1, k],
            points[2, k],
            points[3, k],
        )
    if I[I[Field.dat_candidates] + 5 * e] == 0:
        closest_triangle(b, c, d, a, second, dtype=cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            first[k] = a[k]
    else:
        edge_st(a, b, c, d, st, epsilon=0.0, dtype=cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            first[k] = a[k] + st[0] * (b[k] - a[k])
            second[k] = c[k] + st[1] * (d[k] - c[k])
    for k in cutlass.range_constexpr(3):
        sep[k] = first[k] - second[k]
    length = cute.math.sqrt(dot(sep, sep))
    inverse_length = cutlass.Float32(cutlass.Float32(1.0) / max(length, cutlass.Float32(1e-30)))
    for k in cutlass.range_constexpr(3):
        geometry[k] = cutlass.Float32(sep[k] * inverse_length)
        geometry[k + 3] = second[k] + origin[k]
        geometry[k + 6] = cutlass.Float32(sep[k])
    geometry[9] = cutlass.Float32(length < 1e-12)



@cute.jit
def _emit_pair(world, kind, left, right, analytic, predict: cutlass.Int32, *, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_Geometry: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_search_data_search_motion: cute.Tensor):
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
        _emit_primitive(world, left, right, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_Active=arg_candidates_Active, arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_candidates_Coefficients=arg_candidates_Coefficients, arg_candidates_Geometry=arg_candidates_Geometry, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_status=arg_integration_status, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous)
    else:
        cap = cute.size(arg_candidates_Geometry, mode=[1])
        ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
        x, lo, hi = local_arrays(3, (4, 3), cutlass.Float32)
        radius = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        local_pair_radius(
            kind,
            left,
            right,
            I,
            arg_search_data_search_motion,
            world,
            cutlass.Float32(arg_integration_settings[world, 1]),
            radius,
        )
        ownership = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
        valid = cutlass.Int32(_prepare_mesh(
                world,
                kind,
                left,
                right,
                ids,
                x,
                lo,
                hi,
                ownership,
                predict=predict, source_integers=arg_candidates_I, source_scalars=arg_integration_scalars, source_positions=arg_integration_positions))
        for k in cutlass.range_constexpr(3):
            gap = cutlass.Float32(0.0)
            if kind == 0:
                gap = max(
                    lo[0, k] - max(hi[1, k], max(hi[2, k], hi[3, k])),
                    min(lo[1, k], min(lo[2, k], lo[3, k])) - hi[0, k],
                )
            else:
                gap = max(
                    min(lo[0, k], lo[1, k]) - max(hi[2, k], hi[3, k]),
                    min(lo[2, k], lo[3, k]) - max(hi[0, k], hi[1, k]),
                )
            if gap > radius[0]:
                valid = 0
        if valid != 0:
            weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            distance = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
            pair_geometry(kind, x, weights, normal, distance, F[I[Field.dat_eps]])
            if distance[0] < radius[0] or predict != 0:
                row = cutlass.Int32(0)
                reserved = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                warp_increment(count, 0, reserved)
                row = reserved[0]
                if row < cap:
                    I[I[Field.dat_candidates] + row * 5] = kind
                    for h in cutlass.range_constexpr(4):
                        I[I[Field.dat_candidates] + row * 5 + h + 1] = ids[h]
                    prepared = cute.make_rmem_tensor(cute.make_layout((10,)), cutlass.Float32)
                    if bodies > 0 and ownership[1] == 0:
                        _body_reference(world, row, prepared, arg_candidates_I=arg_candidates_I, arg_integration_scalars=arg_integration_scalars)
                    else:
                        _reference(world, row, prepared, arg_candidates_I=arg_candidates_I, arg_integration_scalars=arg_integration_scalars)
                    for component in cutlass.range_constexpr(10):
                        arg_candidates_Geometry[world, row, component] = prepared[
                            component
                        ]
                    owners = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
                    c, gaps = local_arrays(2, (4,))
                    normal_ref = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    for h in cutlass.range_constexpr(4):
                        idx = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                        _unknown(world, ids[h], idx, arg_candidates_I=arg_candidates_I, arg_integration_factors=arg_integration_factors, arg_iteration_Next=arg_iteration_Next)
                        owners[h] = idx[0]
                    for k in cutlass.range_constexpr(3):
                        normal_ref[k] = prepared[k]
                    pair = DATPairData(kind, c, gaps, owners, ids, normal_ref)
                    _prepare_geometry(world, pair, row, arg_body_curve=arg_body_curve, arg_candidates_Coefficients=arg_candidates_Coefficients, arg_candidates_Geometry=arg_candidates_Geometry, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_scalars=arg_integration_scalars, arg_integration_status=arg_integration_status, arg_iteration_Previous=arg_iteration_Previous)
                    changed = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Boolean)
                    _accept(world, pair, changed, arg_candidates_I=arg_candidates_I, arg_integration_scalars=arg_integration_scalars, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous)
                    if changed[0]:
                        active_row = cute.arch.atomic_add(arg_candidates_ActiveCount.iterator + (world) * cute.get(arg_candidates_ActiveCount.stride, mode=[0]), cutlass.Int32(1))
                        arg_candidates_Active[world, active_row] = row
                else:
                    cute.arch.atomic_or(count.iterator + (2) * cute.get(count.stride, mode=[0]), cutlass.Int32(1))



@cute.jit
def _primitive_coefficients(world, a, b, normal, ids, owners, c, gaps, valid, kind, support, *, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Next: cute.Tensor):
    w = world
    I = leading_slice(arg_candidates_I, w)
    F = leading_slice(arg_integration_scalars, w)
    Q = leading_slice(arg_integration_positions, w)
    BodyPose, BodyMotion = arg_body_anchor, arg_body_motion
    D, Curve = arg_integration_displacement, arg_body_curve
    meta = I[Field.shape_geometry]
    Pose = view(
        BodyPose,
        (1, cute.size(BodyPose, mode=[1]), cute.size(BodyPose, mode=[2])),
        offset=w * cute.size(BodyPose, mode=[1]) * cute.size(BodyPose, mode=[2]),
        dtype=cutlass.Float32,
    )
    Motion = view(
        BodyMotion,
        (1, cute.size(BodyMotion, mode=[1]), cute.size(BodyMotion, mode=[2])),
        offset=w * cute.size(BodyMotion, mode=[1]) * cute.size(BodyMotion, mode=[2]),
        dtype=cutlass.Float32,
    )
    shape_state = ShapeStateData.from_packed(
        I,
        F,
        meta,
        Pose,
        motion=Motion,
        shapes=True,
        data=True,
        vertices=True,
        radii=True,
    )
    Shapes = shape_state.shapes
    origin, neg, pa, pb = local_arrays(4, (3,), cutlass.Float32)
    coefficient = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        origin[k] = Pose[0, Shapes[a, 1], k]
        neg[k] = -normal[k]
        pb[k] = cutlass.Float32(0.0)
    rigid_support(shape_state, 0, a, neg, origin, pa)
    shape_direction(shape_state, 0, a, normal, coefficient)
    ids[0] = I[I[meta + S.proxies] + a]
    c[0] = coefficient[0]
    kind[0] = 0
    if b >= 0:
        kind[0] = 1
        ids[1], c[1] = ids[0], c[0]
        ids[2] = I[I[meta + S.proxies] + b]
        ids[3] = ids[2]
        shape_direction(shape_state, 0, b, neg, coefficient)
        c[2], c[3] = coefficient[0], coefficient[0]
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
        owner = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        _unknown(w, ids[h], owner, arg_candidates_I=arg_candidates_I, arg_integration_factors=arg_integration_factors, arg_iteration_Next=arg_iteration_Next)
        owners[h] = owner[0]



@cute.jit
def _emit_primitive(world, left, right, *, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_Geometry: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor):
    I = leading_slice(arg_candidates_I, world)
    count = leading_slice(arg_integration_status, world)
    pair = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
    primitive_pair(I, left, right, pair)
    weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    distance = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
    points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
    status = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    _primitive_distance(
        world,
        pair[0],
        pair[1],
        ContactGeometryData(None, weights, normal, points, distance, status, None), source_integers=arg_candidates_I, source_scalars=arg_integration_scalars, source_positions=arg_integration_positions, source_pose=arg_body_anchor)
    ids, owners = local_arrays(2, (4,), cutlass.Int32)
    c, gaps = local_arrays(2, (4,))
    support = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
    valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Boolean)
    kind = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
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
    if not valid[0]:
        cute.arch.atomic_or(count.iterator + (2) * cute.get(count.stride, mode=[0]), cutlass.Int32(32))
    else:
        row = cute.arch.atomic_add(count.iterator + (0) * cute.get(count.stride, mode=[0]), cutlass.Int32(1))
        if row < cute.size(arg_candidates_Geometry, mode=[1]):
            I[I[Field.dat_candidates] + 5 * row] = kind[0]
            for k in cutlass.range_constexpr(3):
                arg_candidates_Geometry[world, row, k] = normal[k]
                arg_candidates_Geometry[world, row, 3 + k] = support[0, k]
                arg_candidates_Geometry[world, row, 6 + k] = support[1, k]
            arg_candidates_Geometry[world, row, 9] = cutlass.Float32(0.0)
            for h in cutlass.range_constexpr(4):
                I[I[Field.dat_candidates] + 5 * row + 1 + h] = ids[h]
                arg_candidates_Coefficients[world, row, h] = gaps[h]
                arg_candidates_Coefficients[world, row, 4 + h] = c[h]
            changed = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Boolean)
            pair_kind = kind[0]
            _accept(world, DATPairData(pair_kind, c, gaps, owners), changed, arg_candidates_I=arg_candidates_I, arg_integration_scalars=arg_integration_scalars, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous)
            if changed[0]:
                active_row = cute.arch.atomic_add(arg_candidates_ActiveCount.iterator + (world) * cute.get(arg_candidates_ActiveCount.stride, mode=[0]), cutlass.Int32(1))
                arg_candidates_Active[world, active_row] = row
        else:
            cute.arch.atomic_or(count.iterator + (2) * cute.get(count.stride, mode=[0]), cutlass.Int32(1))





@cute.kernel
def _publish(arg_body_factor: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_factors: cute.Tensor, arg_iteration_Next: cute.Tensor):
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    v = block * 128 + cute.arch.thread_idx()[0]
    if v < cute.size(arg_iteration_Next, mode=[1]):
        _publish_factors(w, v, arg_body_factor=arg_body_factor, arg_candidates_I=arg_candidates_I, arg_integration_factors=arg_integration_factors, arg_iteration_Next=arg_iteration_Next)



@variants(())
@cute.jit
def publish(
    arg_body_factor: cute.Tensor,
    arg_candidates_I: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    stream: cuda.CUstream,
):
    _publish(arg_body_factor, arg_candidates_I, arg_integration_factors, arg_iteration_Next).launch(grid=[cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128), cute.size(arg_iteration_Next, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _header(arg_candidates_I: cute.Tensor, arg_integration_status: cute.Tensor, capacity: cutlass.Int32):
    w = cute.arch.block_idx()[0]
    arg_candidates_I[w, Field.candidate_count] = min(
        cutlass.Int32(arg_integration_status[w, 0]), capacity
    )



@variants(())
@cute.jit
def header(
    arg_candidates_I: cute.Tensor,
    arg_integration_status: cute.Tensor,
    capacity: cutlass.Int32,
    stream: cuda.CUstream,
):
    _header(arg_candidates_I, arg_integration_status, capacity).launch(grid=[cute.size(arg_candidates_I, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream)

@cute.kernel
def _initialize_dat(arg_candidates_ActiveCount: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_search_data_Sizes: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    v = _block * 128 + cute.arch.thread_idx()[0]
    _initialize_vertex(w, v, arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_integration_integers=arg_integration_integers, arg_integration_status=arg_integration_status, arg_iteration_Caps=arg_iteration_Caps, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous, arg_search_data_Sizes=arg_search_data_Sizes)




@variants(())
@cute.jit
def initialize_dat(
    arg_candidates_ActiveCount: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_iteration_Caps: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    arg_iteration_Previous: cute.Tensor,
    arg_search_data_Sizes: cute.Tensor,
    stream: cuda.CUstream,
):
    _initialize_dat(arg_candidates_ActiveCount, arg_integration_integers, arg_integration_status, arg_iteration_Caps, arg_iteration_Next, arg_iteration_Previous, arg_search_data_Sizes).launch(grid=[cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128), cute.size(arg_iteration_Next, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _initialize_refinement(arg_Counts: cute.Tensor, arg_Cursor: cute.Tensor, arg_Dirty: cute.Tensor, arg_Offsets: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor):

    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    i = block * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(arg_iteration_Next, mode=[1]):
        arg_Counts[w, i], arg_Cursor[w, i], arg_Dirty[w, i] = (0, 0, 0)
    if i == 0:
        arg_candidates_I[w, Field.candidate_count] = min(
            cutlass.Int32(arg_integration_status[w, 0]), cute.size(arg_candidates_Active, mode=[1])
        )
        arg_Offsets[w, 0] = 0



@variants(())
@cute.jit
def initialize_refinement(
    arg_Counts: cute.Tensor,
    arg_Cursor: cute.Tensor,
    arg_Dirty: cute.Tensor,
    arg_Offsets: cute.Tensor,
    arg_candidates_Active: cute.Tensor,
    arg_candidates_I: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    stream: cuda.CUstream,
):
    _initialize_refinement(arg_Counts, arg_Cursor, arg_Dirty, arg_Offsets, arg_candidates_Active, arg_candidates_I, arg_integration_status, arg_iteration_Next).launch(grid=[cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128), cute.size(arg_iteration_Next, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _index(arg_Counts: cute.Tensor, arg_Kind: cute.Tensor, arg_Owners: cute.Tensor, arg_Values: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_factors: cute.Tensor, arg_iteration_Next: cute.Tensor, jobs: cutlass.Int32):

    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    integers = view(
        arg_candidates_I,
        (cute.size(arg_candidates_I, mode=[1]),),
        offset=w * cute.size(arg_candidates_I, mode=[1]),
    )
    for step in cutlass.range(
        cute.ceil_div(cutlass.Int32(arg_candidates_ActiveCount[w]), jobs * 128)
    ):
        row = (step * jobs + block) * 128 + cute.arch.thread_idx()[0]
        if row < cutlass.Int32(arg_candidates_ActiveCount[w]):
            e = cutlass.Int32(arg_candidates_Active[w, row])
            enabled = cutlass.Boolean(True)
            ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
            for h in cutlass.range_constexpr(4):
                owner = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                _unknown(
                    w,
                    integers[integers[Field.dat_candidates] + 5 * e + 1 + h],
                    owner, arg_candidates_I=arg_candidates_I, arg_integration_factors=arg_integration_factors, arg_iteration_Next=arg_iteration_Next)
                ids[h] = owner[0]
                if (
                    integers[Field.rigid_dat_disabled] != 0
                    and ids[h] >= integers[Field.vertex_count]
                ):
                    enabled = False
            arg_Kind[w, row] = (integers[integers[Field.dat_candidates] + 5 * e] if enabled else -1)
            for h in cutlass.range_constexpr(4):
                arg_Owners[w, row, h] = ids[h]
                if enabled and cutlass.Float32(arg_candidates_Coefficients[w, e, 4 + h]) < 0:
                    cute.arch.atomic_add(arg_Counts.iterator + (w) * cute.get(arg_Counts.stride, mode=[0]) + (ids[h]) * cute.get(arg_Counts.stride, mode=[1]), cutlass.Int32(1))
            for h in cutlass.range_constexpr(8):
                arg_Values[w, row, h] = cutlass.Float32(arg_candidates_Coefficients[w, e, h])



@variants(())
@cute.jit
def index(
    arg_Counts: cute.Tensor,
    arg_Kind: cute.Tensor,
    arg_Owners: cute.Tensor,
    arg_Values: cute.Tensor,
    arg_candidates_Active: cute.Tensor,
    arg_candidates_ActiveCount: cute.Tensor,
    arg_candidates_Coefficients: cute.Tensor,
    arg_candidates_I: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    jobs: cutlass.Int32,
    stream: cuda.CUstream,
):
    _index(arg_Counts, arg_Kind, arg_Owners, arg_Values, arg_candidates_Active, arg_candidates_ActiveCount, arg_candidates_Coefficients, arg_candidates_I, arg_integration_factors, arg_iteration_Next, jobs).launch(grid=[jobs, cute.size(arg_iteration_Next, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _prefix(arg_Counts: cute.Tensor, arg_Offsets: cute.Tensor, arg_iteration_Next: cute.Tensor):

    w = cute.arch.block_idx()[0]
    values = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((128,), order=(0,)))
    carry = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    for once in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        carry[0] = 0
    cute.arch.sync_threads()
    for chunk in cutlass.range(cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128)):
        for lane in cutlass.range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            i = chunk * 128 + lane
            values[lane] = 0
            if i < cute.size(arg_iteration_Next, mode=[1]):
                values[lane] = cutlass.Int32(arg_Counts[w, i])
        cute.arch.sync_threads()
        lane = cute.arch.thread_idx()[0]
        for step in cutlass.range_constexpr(7):
            shift = 1 << step
            previous = cutlass.Int32(values[lane - shift] if lane >= shift else 0)
            cute.arch.sync_threads()
            values[lane] += previous
            cute.arch.sync_threads()
        for lane in cutlass.range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            i = chunk * 128 + lane
            if i < cute.size(arg_iteration_Next, mode=[1]):
                arg_Offsets[w, i + 1] = carry[0] + values[lane]
        cute.arch.sync_threads()
        for once in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
            carry[0] += values[127]
        cute.arch.sync_threads()



@variants(())
@cute.jit
def prefix(
    arg_Counts: cute.Tensor,
    arg_Offsets: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    stream: cuda.CUstream,
):
    _prefix(arg_Counts, arg_Offsets, arg_iteration_Next).launch(grid=[cute.size(arg_iteration_Next, mode=[0]), 1, 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _bounds(arg_Bounds: cute.Tensor, arg_Cursor: cute.Tensor, arg_Dirty: cute.Tensor, arg_Entries: cute.Tensor, arg_Kind: cute.Tensor, arg_Offsets: cute.Tensor, arg_Owners: cute.Tensor, arg_Values: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, first: cutlass.Boolean, jobs: cutlass.Int32):

    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    for step in cutlass.range(
        cute.ceil_div(cutlass.Int32(arg_candidates_ActiveCount[w]), jobs * 128)
    ):
        row = (step * jobs + block) * 128 + cute.arch.thread_idx()[0]
        if row < cutlass.Int32(arg_candidates_ActiveCount[w]):
            if cutlass.Int32(arg_Kind[w, row]) >= 0:
                ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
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
                    bounds = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                    _pair_bounds(
                        w,
                        DATPairData(cutlass.Int32(arg_Kind[w, row]), c, gaps, ids),
                        bounds,
                        updated=True, arg_candidates_I=arg_candidates_I, arg_integration_scalars=arg_integration_scalars, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous)
                    for h in cutlass.range_constexpr(4):
                        if c[h] < 0:
                            changed = cutlass.Boolean(first)
                            if not first:
                                changed = bounds[h] != cutlass.Float32(arg_Bounds[w, row, h])
                            if changed:
                                arg_Bounds[w, row, h] = bounds[h]
                                cute.arch.atomic_or(arg_Dirty.iterator + (w) * cute.get(arg_Dirty.stride, mode=[0]) + (ids[h]) * cute.get(arg_Dirty.stride, mode=[1]), cutlass.Int32(1))
                            if first:
                                slot = cute.arch.atomic_add(arg_Cursor.iterator + (w) * cute.get(arg_Cursor.stride, mode=[0]) + (ids[h]) * cute.get(arg_Cursor.stride, mode=[1]), cutlass.Int32(1))
                                arg_Entries[w, arg_Offsets[w, ids[h]] + slot] = (
                                    4 * row + h
                                )



@variants(())
@cute.jit
def bounds(
    arg_Bounds: cute.Tensor,
    arg_Cursor: cute.Tensor,
    arg_Dirty: cute.Tensor,
    arg_Entries: cute.Tensor,
    arg_Kind: cute.Tensor,
    arg_Offsets: cute.Tensor,
    arg_Owners: cute.Tensor,
    arg_Values: cute.Tensor,
    arg_candidates_ActiveCount: cute.Tensor,
    arg_candidates_I: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    arg_iteration_Previous: cute.Tensor,
    first: cutlass.Boolean,
    jobs: cutlass.Int32,
    stream: cuda.CUstream,
):
    _bounds(arg_Bounds, arg_Cursor, arg_Dirty, arg_Entries, arg_Kind, arg_Offsets, arg_Owners, arg_Values, arg_candidates_ActiveCount, arg_candidates_I, arg_integration_scalars, arg_iteration_Next, arg_iteration_Previous, first, jobs).launch(grid=[jobs, cute.size(arg_iteration_Next, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _gather(arg_Bounds: cute.Tensor, arg_Counts: cute.Tensor, arg_Dirty: cute.Tensor, arg_Entries: cute.Tensor, arg_Offsets: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor):

    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    thread = cute.arch.thread_idx()[0]
    warp, lane = thread // 32, thread % 32
    owner = block * 4 + warp
    minimum = cutlass.Float32(1.0)
    if owner < cute.size(arg_iteration_Next, mode=[1]):
        if cutlass.Int32(arg_Dirty[w, owner]) != 0:
            minimum = cutlass.Float32(arg_iteration_Caps[w, owner])
            count = cutlass.Int32(arg_Counts[w, owner])
            offset = cutlass.Int32(arg_Offsets[w, owner])
            for step in cutlass.range(cute.ceil_div(count, 32)):
                i = step * 32 + lane
                if i < count:
                    entry = cutlass.Int32(arg_Entries[w, offset + i])
                    minimum = min(
                        minimum,
                        cutlass.Float32(arg_Bounds[w, entry // 4, entry % 4]),
                    )
    for level in cutlass.range_constexpr(5):
        minimum = min(minimum, cute.arch.shuffle_sync_down(minimum, 16 >> level))
    if lane == 0 and owner < cute.size(arg_iteration_Next, mode=[1]):
        arg_iteration_Previous[w, owner] = arg_iteration_Next[w, owner]
        if cutlass.Int32(arg_Dirty[w, owner]) != 0:
            arg_iteration_Next[w, owner] = minimum
        arg_Dirty[w, owner] = 0




@variants(())
@cute.jit
def gather(
    arg_Bounds: cute.Tensor,
    arg_Counts: cute.Tensor,
    arg_Dirty: cute.Tensor,
    arg_Entries: cute.Tensor,
    arg_Offsets: cute.Tensor,
    arg_iteration_Caps: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    arg_iteration_Previous: cute.Tensor,
    stream: cuda.CUstream,
):
    _gather(arg_Bounds, arg_Counts, arg_Dirty, arg_Entries, arg_Offsets, arg_iteration_Caps, arg_iteration_Next, arg_iteration_Previous).launch(grid=[cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 4), cute.size(arg_iteration_Next, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _empty_refresh(arg_assembly_data_contact_ends: cute.Tensor, arg_history_control: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_status: cute.Tensor, arg_plane_data_counts: cute.Tensor, local_n: cutlass.Int32, local_capacity: cutlass.Int32):
    layout = view(arg_integration_integers, (cute.size(arg_integration_integers, mode=[1]),), dtype=cutlass.Int32)
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    for lane in cutlass.range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        v = block * 128 + lane
        if v < local_n:
            arg_assembly_data_contact_ends[w, v] = arg_integration_integers[
                w, layout[Field.contact_offsets] + v
            ]
        if v == local_n:
            arg_integration_integers[
                w, layout[Field.contact_offsets] + local_n
            ] = 0
        if v == 0:
            arg_integration_integers[w, Field.candidate_count] = 0
            arg_integration_integers[w, Field.contact_count] = 0
            arg_integration_integers[w, Field.dat_vertex_count] = 0
            arg_integration_status[w, 0] = 0
            arg_integration_status[w, 1] = 0
            if cutlass.Int32(arg_plane_data_counts[w]) > local_capacity:
                cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(1))
            if cutlass.Int32(arg_history_control[w, 0]) < 2147483647:
                arg_history_control[w, 0] = cutlass.Int32(arg_history_control[w, 0]) + 1
            else:
                cute.arch.atomic_or(arg_integration_status.iterator + (w) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
            arg_history_control[w, 1] = 0
            arg_history_control[w, 2] = 0
            arg_history_control[w, 3] = 0



@variants(())
@cute.jit
def empty_refresh(
    arg_assembly_data_contact_ends: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_plane_data_counts: cute.Tensor,
    local_n: cutlass.Int32,
    local_capacity: cutlass.Int32,
    stream: cuda.CUstream,
):
    _empty_refresh(arg_assembly_data_contact_ends, arg_history_control, arg_integration_integers, arg_integration_status, arg_plane_data_counts, local_n, local_capacity).launch(grid=[cute.ceil_div(local_n + 1, 128), cute.size(arg_integration_integers, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@cute.kernel
def _planes(analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_iteration_Caps: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_plane_data_table: cute.Tensor, plane_count: cutlass.Int32, bodies: cutlass.Int32):
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    v = block * 128 + cute.arch.thread_idx()[0]
    if v < cute.size(arg_iteration_Next, mode=[1]):
        _plane_accept_point(w, v, analytic, plane_count, bodies, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_scalars=arg_integration_scalars, arg_iteration_Caps=arg_iteration_Caps, arg_iteration_Next=arg_iteration_Next, arg_plane_data_table=arg_plane_data_table)



@variants((False,), (True,))
@cute.jit
def planes(
    analytic: cutlass.Constexpr,
    arg_body_anchor: cute.Tensor,
    arg_body_curve: cute.Tensor,
    arg_body_motion: cute.Tensor,
    arg_candidates_I: cute.Tensor,
    arg_integration_displacement: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_iteration_Caps: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    arg_plane_data_table: cute.Tensor,
    plane_count: cutlass.Int32,
    bodies: cutlass.Int32,
    stream: cuda.CUstream,
):
    _planes(analytic, arg_body_anchor, arg_body_curve, arg_body_motion, arg_candidates_I, arg_integration_displacement, arg_integration_factors, arg_integration_scalars, arg_iteration_Caps, arg_iteration_Next, arg_plane_data_table, plane_count, bodies).launch(grid=[cute.ceil_div(cute.size(arg_iteration_Next, mode=[1]), 128), cute.size(arg_iteration_Next, mode=[0]), 1], block=[128, 1, 1], stream=stream)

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



@variants((False,), (True,))
@cute.jit
def prepare(
    analytic: cutlass.Constexpr,
    arg_body_anchor: cute.Tensor,
    arg_body_curve: cute.Tensor,
    arg_body_factor: cute.Tensor,
    arg_body_motion: cute.Tensor,
    arg_candidates_ActiveCount: cute.Tensor,
    arg_candidates_I: cute.Tensor,
    arg_integration_displacement: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_iteration_Caps: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    arg_iteration_Previous: cute.Tensor,
    arg_plane_data_table: cute.Tensor,
    arg_search_data_Sizes: cute.Tensor,
    threads: cutlass.Int32,
    empty_mesh: cutlass.Boolean,
    plane_count: cutlass.Int32,
    bodies: cutlass.Int32,
    stream: cuda.CUstream,
):
    _prepare(analytic, arg_body_anchor, arg_body_curve, arg_body_factor, arg_body_motion, arg_candidates_ActiveCount, arg_candidates_I, arg_integration_displacement, arg_integration_factors, arg_integration_integers, arg_integration_scalars, arg_integration_status, arg_iteration_Caps, arg_iteration_Next, arg_iteration_Previous, arg_plane_data_table, arg_search_data_Sizes, threads, empty_mesh, plane_count, bodies).launch(grid=[cute.size(arg_iteration_Next, mode=[0]), 1, 1], block=[threads, 1, 1], stream=stream)

@cute.kernel
def _scan_geometry(kind: cutlass.Constexpr, analytic: cutlass.Constexpr, arg_body_anchor: cute.Tensor, arg_body_curve: cute.Tensor, arg_body_motion: cute.Tensor, arg_candidates_Active: cute.Tensor, arg_candidates_ActiveCount: cute.Tensor, arg_candidates_Coefficients: cute.Tensor, arg_candidates_Geometry: cute.Tensor, arg_candidates_I: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_keys: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_iteration_Next: cute.Tensor, arg_iteration_Previous: cute.Tensor, arg_search_data_Queue: cute.Tensor, arg_search_data_Sizes: cute.Tensor, arg_search_data_search_motion: cute.Tensor, predict: cutlass.Int32):
    worlds = cute.size(arg_search_data_Sizes, mode=[0])
    cap, cache_cap = cute.size(arg_integration_keys, mode=[1]), cute.size(arg_search_data_Queue, mode=[1])
    tile = 32
    jobs = min(cute.ceil_div(cap, tile), max(1, 512 // worlds))
    bx = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    total = cutlass.Int32(arg_search_data_Sizes[world, kind])
    for step in cutlass.range(cute.ceil_div(total, jobs * tile)):
        for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
            slot = (step * jobs + bx) * tile + j
            if slot < total:
                source = slot if kind == 0 else cache_cap - 1 - slot
                _emit_pair(
                    world,
                    kind,
                    cutlass.Int32(arg_search_data_Queue[world, source, 0]),
                    cutlass.Int32(arg_search_data_Queue[world, source, 1]),
                    analytic,
                    predict, arg_body_anchor=arg_body_anchor, arg_body_curve=arg_body_curve, arg_body_motion=arg_body_motion, arg_candidates_Active=arg_candidates_Active, arg_candidates_ActiveCount=arg_candidates_ActiveCount, arg_candidates_Coefficients=arg_candidates_Coefficients, arg_candidates_Geometry=arg_candidates_Geometry, arg_candidates_I=arg_candidates_I, arg_integration_displacement=arg_integration_displacement, arg_integration_factors=arg_integration_factors, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_settings=arg_integration_settings, arg_integration_status=arg_integration_status, arg_iteration_Next=arg_iteration_Next, arg_iteration_Previous=arg_iteration_Previous, arg_search_data_search_motion=arg_search_data_search_motion)



@variants((0, False), (1, False), (0, True), (1, True))
@cute.jit
def scan_geometry(
    kind: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_body_anchor: cute.Tensor,
    arg_body_curve: cute.Tensor,
    arg_body_motion: cute.Tensor,
    arg_candidates_Active: cute.Tensor,
    arg_candidates_ActiveCount: cute.Tensor,
    arg_candidates_Coefficients: cute.Tensor,
    arg_candidates_Geometry: cute.Tensor,
    arg_candidates_I: cute.Tensor,
    arg_integration_displacement: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_integration_keys: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_iteration_Next: cute.Tensor,
    arg_iteration_Previous: cute.Tensor,
    arg_search_data_Queue: cute.Tensor,
    arg_search_data_Sizes: cute.Tensor,
    arg_search_data_search_motion: cute.Tensor,
    predict: cutlass.Int32,
    stream: cuda.CUstream,
):
    _scan_geometry(kind, analytic, arg_body_anchor, arg_body_curve, arg_body_motion, arg_candidates_Active, arg_candidates_ActiveCount, arg_candidates_Coefficients, arg_candidates_Geometry, arg_candidates_I, arg_integration_displacement, arg_integration_factors, arg_integration_keys, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_iteration_Next, arg_iteration_Previous, arg_search_data_Queue, arg_search_data_Sizes, arg_search_data_search_motion, predict).launch(grid=[min(cute.ceil_div(cute.size(arg_integration_keys, mode=[1]), 32), max(1, 512 // cute.size(arg_integration_keys, mode=[0]))), cute.size(arg_integration_keys, mode=[0]), 1], block=[32, 1, 1], stream=stream)

def aot_exports():
    for function in (publish, header, initialize_dat, initialize_refinement, index, prefix, bounds, gather, empty_refresh, planes, prepare, scan_geometry):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "contact_dat_refine_" + function.__name__ + ("_" + suffix if suffix else "")


def aot_arguments(function, choices):
    import inspect
    layouts = {'arg_integration_factors': (2, 'f'), 'arg_integration_integers': (2, 'i'), 'arg_integration_scalars': (2, 'f'), 'arg_integration_status': (2, 'i'), 'arg_integration_displacement': (3, 'f'), 'arg_integration_positions': (3, 'f'), 'arg_integration_settings': (2, 'f'), 'arg_integration_keys': (3, 'i'), 'arg_iteration_Next': (2, 'f'), 'arg_iteration_Previous': (2, 'f'), 'arg_iteration_Caps': (2, 'f'), 'arg_candidates_I': (2, 'i'), 'arg_candidates_ActiveCount': (1, 'i'), 'arg_candidates_Active': (2, 'i'), 'arg_candidates_Coefficients': (3, 'f'), 'arg_candidates_Geometry': (3, 'f'), 'arg_body_anchor': (3, 'f'), 'arg_body_motion': (3, 'f'), 'arg_body_curve': (3, 'f'), 'arg_body_factor': (2, 'f'), 'arg_search_data_Sizes': (2, 'i'), 'arg_search_data_Queue': (3, 'i'), 'arg_search_data_search_motion': (2, 'f'), 'arg_plane_data_table': (3, 'f'), 'arg_plane_data_counts': (1, 'i'), 'arg_history_control': (2, 'i'), 'arg_assembly_data_contact_ends': (2, 'i'), 'arg_Bounds': (3, 'f'), 'arg_Values': (3, 'f'), 'arg_Owners': (3, 'i'), 'arg_Kind': (2, 'i'), 'arg_Entries': (2, 'i'), 'arg_Counts': (2, 'i'), 'arg_Offsets': (2, 'i'), 'arg_Cursor': (2, 'i'), 'arg_Dirty': (2, 'i')}
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        annotation = parameter.annotation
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
