"""Closest points on transformed balls, capsules and capped cylinders."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import CuteTensorLike

from enjade.backend.math.common import cross, dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import leading_slice, local_arrays
from enjade.core.geometry.features.components import ShapeStateData
from enjade.core.geometry.simplex.common import (
    CanonicalFeature,
    canonical_edge_weights,
    canonical_mesh_feature,
    closest_triangle,
    mesh_simplex,
    segment_triangle,
    segment_witness,
)
from enjade.core.layout.body_math.common import pose_matrix


@common_kernel
@cute.jit
def update_support(
    centers: CuteTensorLike,
    matrices: CuteTensorLike,
    radius: CuteTensorLike,
    half: CuteTensorLike,
    mesh: CuteTensorLike,
    b_id: int | Integer,
    normal: LocalTensor,
    best: float | Float,
    best_normal: LocalTensor,
    disks: tuple[int | Integer, int | Integer] | None = None,
) -> float | Float:
    (point,) = local_arrays(1, (3,), cutlass.Float32)
    result = cutlass.Float32(0)
    for side in cutlass.range_constexpr(2):
        if side == 0 or b_id >= 0:
            for k in cutlass.range_constexpr(3):
                point[k] = 0.0
                result += (1 - 2 * side) * normal[k] * centers[side, k]
                for i in cutlass.range_constexpr(3):
                    point[k] += matrices[side, i, k] * normal[i]
            axial = abs(point[2])
            # A cylinder is the Cartesian product of a disk and a height interval.
            if cutlass.const_expr(disks is not None):
                assert disks is not None
                disks_active = disks[side] != 0
                if disks_active:
                    point[2] = 0.0
            result -= (
                radius[side] * cute.math.sqrt(dot(point, point)) + half[side] * axial
            )
        else:
            support = cutlass.Float32(-cutlass.Float32(float("inf")))
            for h in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    value += normal[k] * mesh[h, k]
                support = max(support, value)
            result -= support
    if result > best:
        best_normal.store(normal.load())
        best = result
    return best


@common_kernel
@cute.jit
def _disk_direction(
    matrices: CuteTensorLike,
    side: int | Integer,
    direction: CuteTensorLike,
    radial: CuteTensorLike,
) -> None:
    u, v, axis = local_arrays(3)
    for k in cutlass.range_constexpr(3):
        u[k], v[k] = matrices[side, k, 0], matrices[side, k, 1]
    cross(u, v, axis)
    z = dot(axis, direction) / max(dot(axis, axis), 1.0e-30)
    for k in cutlass.range_constexpr(3):
        radial[k] = direction[k] - z * axis[k]
    length = cute.math.sqrt(dot(radial, radial))
    for k in cutlass.range_constexpr(3):
        radial[k] /= max(length, 1.0e-30)


@common_kernel
@cute.jit
def _axis_certificate(
    centers: CuteTensorLike,
    matrices: CuteTensorLike,
    radius: CuteTensorLike,
    half: CuteTensorLike,
    mesh: CuteTensorLike,
    b_id: int | Integer,
    disks: tuple[int | Integer, int | Integer],
    endpoints: CuteTensorLike,
    best_normal: LocalTensor,
    best_lower: float | Float,
    tolerance: float | Float,
    mesh_count: int | Integer | None = None,
    refine: Constexpr[bool] = False,
) -> tuple[float | Float, float | Float, bool | Boolean]:

    # Split each affine ball support into a spherical part and a correction.
    # The latter shifts the segment used for the next normal estimate.
    offsets = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
    offsets.fill(0.0)
    start, end = local_arrays(2, (2, 3))
    left, right, normal, radial, delta = local_arrays(5)
    upper = cutlass.Float32(0)
    done = cutlass.Boolean(False)
    step = cutlass.Int32(0)
    # A centered disk support is a feasible first trial. Accept it only
    # with the same full affine support certificate as any other trial.
    centered = disks[0] + disks[1] > 0 and b_id >= 0
    if cutlass.const_expr(refine):
        centered = cutlass.Boolean(False)
    while step < (1 if centered else 16) and not done:
        for side in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(3):
                center = centers[side, i] + offsets[side, i]
                span = half[side] * matrices[side, i, 2]
                start[side, i], end[side, i] = center - span, center + span
        a, b = leading_slice(start, 0), leading_slice(end, 0)
        if cutlass.const_expr(mesh_count is None):
            # The second certificate handles nearly parallel capsule axes.
            # Use the mesh cross-product solve to avoid subtracting equal Gram products.
            if centered:
                for k in cutlass.range_constexpr(3):
                    left[k], right[k] = centers[0, k], centers[1, k]
            else:
                segment_witness(
                    a,
                    b,
                    leading_slice(start, 1),
                    leading_slice(end, 1),
                    left,
                    right,
                    centered=disks[0] + disks[1] > 0,
                    separation=delta if refine else None,
                )
        else:
            # Use the original simplex for both the witness and support test.
            # Near contact the axis difference retains precision lost when
            # subtracting two almost coincident surface witnesses.
            p, q, r = (
                leading_slice(mesh, 0),
                leading_slice(mesh, 1),
                leading_slice(mesh, 2),
            )
            if mesh_count == 3:
                if half[0] > 0:
                    segment_triangle(a, b, p, q, r, left, right)
                else:
                    for k in cutlass.range_constexpr(3):
                        left[k] = a[k]
                    closest_triangle(p, q, r, a, right)
            else:
                segment_witness(a, b, p, q, left, right)
        for i in cutlass.range_constexpr(3):
            delta[i] = left[i] - right[i]
        if cutlass.const_expr(refine):
            # Split a sheared disk into a circular support in its own
            # plane and a residual offset, as for the spherical part.
            step_active = disks[0] + disks[1] == 1 and step < 8
            if step_active:
                for side in cutlass.range_constexpr(2):
                    axial = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(3):
                        axial += matrices[side, k, 2] * best_normal[k]
                    for k in cutlass.range_constexpr(3):
                        if side == 0:
                            left[k] = start[side, k] if axial >= 0 else end[side, k]
                        else:
                            right[k] = end[side, k] if axial >= 0 else start[side, k]
                delta.store(left.load() - right.load())
                for side in cutlass.range_constexpr(2):
                    if disks[side] != 0:
                        _disk_direction(matrices, side, delta, radial)
                        for i in cutlass.range_constexpr(3):
                            delta[i] -= radius[side] * radial[i]
        length = cute.math.sqrt(dot(delta, delta))
        for i in cutlass.range_constexpr(3):
            normal[i] = delta[i] / max(length, 1e-30)
        if length > 0:
            best_lower = update_support(
                centers,
                matrices,
                radius,
                half,
                mesh,
                b_id,
                normal,
                best_lower,
                best_normal,
                disks,
            )
        for side in cutlass.range_constexpr(2):
            axial, axis2 = cutlass.Float32(0), cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                a = matrices[side, k, 2]
                axial += a * (
                    (left[k] if side == 0 else right[k])
                    - centers[side, k]
                    - offsets[side, k]
                )
                axis2 += a * a
                radial[k] = 0.0
                for i in cutlass.range_constexpr(3):
                    radial[k] += matrices[side, i, k] * normal[i]
            axial = min(half[side], max(-half[side], axial / max(axis2, 1e-30)))
            if disks[side] != 0:
                radial[2] = 0.0
            signed = (2 * side - 1) * radius[side]
            factor = signed / max(cute.math.sqrt(dot(radial, radial)), 1e-30)
            for i in cutlass.range_constexpr(3):
                shift = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    shift += matrices[side, i, k] * (factor * radial[k])
                offsets[side, i] = shift - signed * normal[i]
                endpoints[side, i] = (
                    centers[side, i] + axial * matrices[side, i, 2] + shift
                )
            if cutlass.const_expr(refine):
                step_active = disks[0] + disks[1] == 1 and step < 8 and disks[side] != 0
                if step_active:
                    _disk_direction(matrices, side, normal, radial)
                    for k in cutlass.range_constexpr(3):
                        offsets[side, k] += signed * (normal[k] - radial[k])
        for i in cutlass.range_constexpr(3):
            if cutlass.const_expr(mesh_count is not None):
                endpoints[1, i] = right[i]
            delta[i] = endpoints[0, i] - endpoints[1, i]
        upper = cute.math.sqrt(dot(delta, delta))
        done = upper <= tolerance or (
            best_lower >= 0 and upper - best_lower <= tolerance
        )
        step += 1
    return upper, best_lower, done


@common_kernel
@cute.jit
def _witness_gap(
    centers: CuteTensorLike,
    matrices: CuteTensorLike,
    x: CuteTensorLike,
    endpoints: CuteTensorLike,
    delta: CuteTensorLike,
) -> float | Float:
    for i in cutlass.range_constexpr(3):
        for side in cutlass.range_constexpr(2):
            endpoints[side, i] = centers[side, i]
            for k in cutlass.range_constexpr(3):
                endpoints[side, i] += matrices[side, i, k] * x[side, k]
            endpoints[side, i] += matrices[side, i, 2] * x[side, 3]
        delta[i] = endpoints[0, i] - endpoints[1, i]
    return cute.math.sqrt(dot(delta, delta))


@common_kernel
@cute.jit
def _rim_certificate(
    centers: CuteTensorLike,
    matrices: CuteTensorLike,
    radius: CuteTensorLike,
    half: CuteTensorLike,
    mesh: CuteTensorLike,
    b_id: int | Integer,
    disks: tuple[int | Integer, int | Integer],
    x: CuteTensorLike,
    endpoints: CuteTensorLike,
    delta: CuteTensorLike,
    upper: float | Float,
    best_normal: LocalTensor,
    best_lower: float | Float,
    tolerance: float | Float,
) -> tuple[float | Float, float | Float, bool | Boolean]:
    """Newton on two rim angles or a rim angle and a segment parameter.

    The cross product supplies the common normal and the Gram determinant.
    Nonnegative curvature terms keep the step bounded for nearly parallel
    tangents. Only the full solids' support gap can certify this trial.
    """
    done = cutlass.Boolean(False)
    normal, point = local_arrays(2)
    for side in cutlass.range_constexpr(2):
        if side == 0 or b_id >= 0:
            length2 = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                length2 += x[side, k] * x[side, k]
            factor = radius[side] / max(cute.math.sqrt(length2), 1e-30)
            for k in cutlass.range_constexpr(3):
                x[side, k] *= factor
            x[side, 3] = half[side] if x[side, 3] >= 0 else -half[side]
    u, v, n, base = local_arrays(4)
    base.fill(0.0)
    v.fill(0.0)
    if b_id < 0:
        # Select the closest boundary edge to the current feasible point.
        # Keep the entire simplex for the support certificate below.
        best = cutlass.Float32(float("inf"))
        for j in cutlass.range_constexpr(3):
            for k in cutlass.range_constexpr(3):
                u[k] = mesh[(j + 1) % 3, k] - mesh[j, k]
                point[k] = x[1, k] - mesh[j, k]
            t = min(1.0, max(0.0, dot(point, u) / max(dot(u, u), 1e-30)))
            for k in cutlass.range_constexpr(3):
                point[k] -= t * u[k]
            dist = dot(point, point)
            if dist < best and dot(u, u) > 0:
                best = dist
                for k in cutlass.range_constexpr(3):
                    base[k], v[k] = mesh[j, k], u[k]
    iteration = cutlass.Int32(0)
    while iteration < 8 and not done:
        iteration += 1
        for k in cutlass.range_constexpr(3):
            u[k] = matrices[0, k, 0] * x[0, 1] - matrices[0, k, 1] * x[0, 0]
            if b_id >= 0:
                v[k] = matrices[1, k, 0] * x[1, 1] - matrices[1, k, 1] * x[1, 0]
        cross(u, v, n)
        square = max(dot(n, n), 1e-30)
        sign = 1.0 if dot(n, delta) >= 0 else -1.0
        for k in cutlass.range_constexpr(3):
            normal[k] = n[k] * sign / cute.math.sqrt(square)
        best_lower = update_support(
            centers,
            matrices,
            radius,
            half,
            mesh,
            b_id,
            normal,
            best_lower,
            best_normal,
            disks,
        )
        done = best_lower >= 0 and upper - best_lower <= tolerance
        if not done:
            for k in cutlass.range_constexpr(3):
                point[k] = matrices[0, k, 0] * x[0, 0] + matrices[0, k, 1] * x[0, 1]
            ca = max(0.0, -dot(delta, point))
            cb = cutlass.Float32(0)
            if b_id >= 0:
                for k in cutlass.range_constexpr(3):
                    point[k] = matrices[1, k, 0] * x[1, 0] + matrices[1, k, 1] * x[1, 1]
                cb = max(0.0, dot(delta, point))
            det = square + ca * dot(v, v) + cb * (dot(u, u) + ca)
            cross(n, v, point)
            da = (dot(point, delta) - cb * dot(delta, u)) / det
            cross(n, u, point)
            db = (dot(point, delta) + ca * dot(delta, v)) / det
            for side in cutlass.range_constexpr(2):
                shift = min(0.5, max(-0.5, da if side == 0 else db))
                if side == 0 or b_id >= 0:
                    x0, x1 = x[side, 0], x[side, 1]
                    factor = 1.0 / cute.math.sqrt(1.0 + shift * shift)
                    x[side, 0] = (x0 + shift * x1) * factor
                    x[side, 1] = (x1 - shift * x0) * factor
                else:
                    for k in cutlass.range_constexpr(3):
                        point[k] = x[1, k] - base[k]
                    t = min(
                        1.0, max(0.0, dot(point, v) / max(dot(v, v), 1e-30) + shift)
                    )
                    for k in cutlass.range_constexpr(3):
                        x[1, k] = base[k] + t * v[k]
            upper = _witness_gap(centers, matrices, x, endpoints, delta)
    return upper, best_lower, done


@common_kernel
@cute.jit
def pair_distance(
    state: ShapeStateData,
    Result: CuteTensorLike,
    Status: CuteTensorLike,
    w: int | Integer,
    row: int | Integer,
    a_id: int | Integer,
    b_id: int | Integer,
    Normals: CuteTensorLike | None = None,
    feature: CuteTensorLike | None = None,
    canonical: CanonicalFeature | None = None,
    mesh_support: bool = True,
    face: LocalTensor | None = None,
) -> None:

    Shapes, Data, Pose, Q = state.shapes, state.data, state.pose, state.positions
    valid = cutlass.Boolean(False)
    if a_id >= 0:
        valid = (
            Shapes.load(a_id, 0) == 0
            or Shapes.load(a_id, 0) == 2
            or Shapes.load(a_id, 0) == 3
        )
        if b_id >= 0:
            valid = valid and (
                Shapes.load(b_id, 0) == 0
                or Shapes.load(b_id, 0) == 2
                or Shapes.load(b_id, 0) == 3
            )
    if valid:
        (origin,) = local_arrays(1, (3,), cutlass.Float32)
        centers = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
        matrices = cute.make_rmem_tensor(cute.make_layout((2, 3, 3)), cutlass.Float32)
        radius, half = local_arrays(2, (2,))
        second_disk = cutlass.Int32(0)
        if b_id >= 0:
            second_disk = 1 if Shapes.load(b_id, 0) == 3 else 0
        disks = (1 if Shapes.load(a_id, 0) == 3 else 0, second_disk)
        # The second set is either a shape or the actual mesh simplex.
        mesh = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        mesh_count = cutlass.Int32(0)
        for k in cutlass.range_constexpr(3):
            origin[k] = Pose.load((w, Shapes.load(a_id, 1), k))
        if cutlass.const_expr(face is not None):
            assert face is not None
            mesh.store(face.load())
            mesh_count = 3
        elif b_id < 0:
            mesh_count = mesh_simplex(state, w, b_id, feature, origin, mesh)
        for side in cutlass.range_constexpr(2):
            shape = a_id if side == 0 else b_id
            radius[side], half[side] = 0.0, 0.0
            if shape >= 0:
                body = Shapes.load(shape, 1)
                A = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                pose_matrix(
                    Pose,
                    w,
                    body,
                    A,
                    state.pose_extent,
                )
                radius[side] = Data.load(shape, 12)
                half[side] = Data.load(shape, 13) if Shapes.load(shape, 0) >= 2 else 0.0
                for i in cutlass.range_constexpr(3):
                    centers[side, i] = Pose.load((w, body, i)) - origin[i]
                    for j in cutlass.range_constexpr(3):
                        centers[side, i] += A[i, j] * Data.load(shape, j)
                        matrices[side, i, j] = 0.0
                        for k in cutlass.range_constexpr(3):
                            matrices[side, i, j] += A[i, k] * Data.load(
                                shape, 3 + 3 * k + j
                            )
            else:
                for i in cutlass.range_constexpr(3):
                    centers[side, i] = 0.0
                    for j in cutlass.range_constexpr(3):
                        matrices[side, i, j] = cutlass.Float32(i == j)
        cylinder = disks[0] + disks[1] > 0
        # ||D||_2^2 <= ||D D^T||_infinity; local variables have length units.
        lipschitz = cutlass.Float32(0)
        scale = cutlass.Float32(0)
        for i in cutlass.range_constexpr(3):
            total = cutlass.Float32(0)
            for j in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for side in cutlass.range_constexpr(2):
                    for k in cutlass.range_constexpr(3):
                        value += matrices[side, i, k] * matrices[side, j, k]
                    if half[side] > 0:
                        value += matrices[side, i, 2] * matrices[side, j, 2]
                total += abs(value)
            lipschitz = max(lipschitz, total)
            scale = max(scale, abs(centers[0, i] - centers[1, i]))
            for side in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(3):
                    scale = max(
                        scale, (radius[side] + half[side]) * abs(matrices[side, i, j])
                    )
            if b_id < 0:
                for h in cutlass.range_constexpr(3):
                    scale = max(scale, abs(mesh[h, i] - centers[0, i]))
        tolerance = 64 * 2**-23 * max(scale, 1e-20)
        step = (1 - 16 * 2**-23) / max(lipschitz, 1e-30)
        x, y, old = local_arrays(3, (2, 4))
        endpoints = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
        delta, normal, point, bary = local_arrays(4)
        x.fill(0.0)
        best_lower = cutlass.Float32(-cutlass.Float32(float("inf")))
        (best_normal,) = local_arrays(1, (3,), cutlass.Float32)
        if b_id < 0:
            for k in cutlass.range_constexpr(3):
                x[1, k] = mesh[0, k]
            if mesh_count == 3 or (mesh_count == 2 and cylinder):
                best_upper = cutlass.Float32(float("inf"))
                # Face normals and capsule-axis/edge cross products are dual
                # candidates, never assumed closest. Their support bounds and
                # feasible witnesses certify each candidate independently.
                ab, ac, axis, base, p0, p1, left, right, radial = local_arrays(9)
                if mesh_count == 2:
                    # The edge may cross the cap interior. Seed from the
                    # closest axis point before testing the radial support.
                    for k in cutlass.range_constexpr(3):
                        axis[k] = matrices[0, k, 2]
                        p0[k] = centers[0, k] - half[0] * axis[k]
                        p1[k] = centers[0, k] + half[0] * axis[k]
                    segment_witness(
                        p0,
                        p1,
                        leading_slice(mesh, 0),
                        leading_slice(mesh, 1),
                        left,
                        right,
                        centered=True,
                    )
                    delta.store(left.load() - right.load())
                    best_upper = cute.math.sqrt(dot(delta, delta))
                    for k in cutlass.range_constexpr(3):
                        delta[k] = left[k] - centers[0, k]
                        x[1, k] = right[k]
                    x[0, 3] = min(
                        half[0],
                        max(-half[0], dot(delta, axis) / max(dot(axis, axis), 1e-30)),
                    )
                # A canonical edge retains just the axis/edge candidate.
                for candidate in cutlass.range(
                    0 if mesh_count == 3 else 1, 4 if mesh_count == 3 else 2
                ):
                    for k in cutlass.range_constexpr(3):
                        axis[k] = matrices[0, k, 2]
                        ab[k] = mesh[1, k] - mesh[0, k]
                        ac[k] = mesh[2, k] - mesh[0, k]
                    if candidate == 0:
                        cross(ab, ac, normal)
                    else:
                        for k in cutlass.range_constexpr(3):
                            ab[k] = mesh[candidate % 3, k] - mesh[candidate - 1, k]
                        cross(axis, ab, normal)
                    magnitude = cute.math.sqrt(dot(normal, normal))
                    if magnitude > 0 and (candidate == 0 or half[0] > 0):
                        side_value = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(3):
                            side_value += normal[k] * (centers[0, k] - mesh[0, k])
                        for k in cutlass.range_constexpr(3):
                            normal[k] *= (1.0 if side_value >= 0 else -1.0) / magnitude
                        best_lower = update_support(
                            centers,
                            matrices,
                            radius,
                            half,
                            mesh,
                            b_id,
                            normal,
                            best_lower,
                            best_normal,
                            disks,
                        )
                        for k in cutlass.range_constexpr(3):
                            radial[k] = 0.0
                            for i in cutlass.range_constexpr(3):
                                radial[k] -= matrices[0, i, k] * normal[i]
                        if cylinder:
                            radial[2] = 0.0
                        radial_length = cute.math.sqrt(dot(radial, radial))
                        for k in cutlass.range_constexpr(3):
                            radial[k] *= radius[0] / max(radial_length, 1e-30)
                        for i in cutlass.range_constexpr(3):
                            base[i] = centers[0, i]
                            for k in cutlass.range_constexpr(3):
                                base[i] += matrices[0, i, k] * radial[k]
                            p0[i], p1[i] = (
                                base[i] - half[0] * axis[i],
                                base[i] + half[0] * axis[i],
                            )
                        axial = cutlass.Float32(0)
                        if cylinder and candidate == 0:
                            # Try the side midpoint before endpoints on a line of minima.
                            closest_triangle(
                                leading_slice(mesh, 0),
                                leading_slice(mesh, 1),
                                leading_slice(mesh, 2),
                                base,
                                right,
                            )
                            delta.store(base.load() - right.load())
                            best_upper = cute.math.sqrt(dot(delta, delta))
                            for k in cutlass.range_constexpr(3):
                                x[0, k], x[1, k] = radial[k], right[k]
                        if half[0] > 0:
                            if mesh_count == 2:
                                segment_witness(
                                    p0,
                                    p1,
                                    leading_slice(mesh, 0),
                                    leading_slice(mesh, 1),
                                    left,
                                    right,
                                )
                            else:
                                segment_triangle(
                                    p0,
                                    p1,
                                    leading_slice(mesh, 0),
                                    leading_slice(mesh, 1),
                                    leading_slice(mesh, 2),
                                    left,
                                    right,
                                )
                            for k in cutlass.range_constexpr(3):
                                delta[k] = left[k] - base[k]
                            axial = min(
                                half[0],
                                max(
                                    -half[0],
                                    dot(delta, axis) / max(dot(axis, axis), 1e-30),
                                ),
                            )
                        else:
                            closest_triangle(
                                leading_slice(mesh, 0),
                                leading_slice(mesh, 1),
                                leading_slice(mesh, 2),
                                base,
                                right,
                            )
                        for k in cutlass.range_constexpr(3):
                            delta[k] = base[k] + axial * axis[k] - right[k]
                        witness_length = cute.math.sqrt(dot(delta, delta))
                        if (
                            witness_length + (tolerance * 0.125 if cylinder else 0.0)
                            < best_upper
                        ):
                            best_upper = witness_length
                            x[0, 3] = axial
                            for k in cutlass.range_constexpr(3):
                                x[0, k], x[1, k] = radial[k], right[k]
        y.store(x.load())
        momentum = cutlass.Float32(1)
        upper = cutlass.Float32(0)
        iteration = cutlass.Int32(0)
        done = cutlass.Boolean(False)
        if b_id >= 0:
            # Try a tighter certificate on full affine supports first. Leave
            # overlaps and ambiguous separations to the full convex solve.
            trial_upper, trial_lower, certified = _axis_certificate(
                centers,
                matrices,
                radius,
                half,
                mesh,
                b_id,
                disks,
                endpoints,
                best_normal,
                best_lower,
                0.25 * tolerance,
            )
            # A small witness distance alone does not imply overlap. Keep a
            # strictly positive support certificate above the local FP32
            # rounding scale, even when the gap is below the iteration tolerance.
            if certified and trial_lower > 0.25 * tolerance:
                upper, best_lower, done = (
                    trial_upper,
                    trial_lower,
                    cutlass.Boolean(True),
                )
        while iteration < 256 and not done:
            for i in cutlass.range_constexpr(3):
                delta[i] = centers[0, i] - centers[1, i]
                for side in cutlass.range_constexpr(2):
                    sign = 1 - 2 * side
                    for k in cutlass.range_constexpr(3):
                        delta[i] += sign * matrices[side, i, k] * y[side, k]
                    delta[i] += sign * matrices[side, i, 2] * y[side, 3]
            old.store(x.load())
            for side in cutlass.range_constexpr(2):
                shape = a_id if side == 0 else b_id
                for k in cutlass.range_constexpr(3):
                    gradient = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
                        gradient += matrices[side, i, k] * delta[i]
                    point[k] = y[side, k] - (1 - 2 * side) * step * gradient
                    if k == 2:
                        x[side, 3] = min(
                            half[side],
                            max(
                                -half[side],
                                y[side, 3] - (1 - 2 * side) * step * gradient,
                            ),
                        )
                if shape >= 0:
                    if disks[side] != 0:
                        point[2] = 0.0
                    length = cute.math.sqrt(dot(point, point))
                    ratio = min(1.0, radius[side] / max(length, 1e-30))
                    for k in cutlass.range_constexpr(3):
                        x[side, k] = point[k] * ratio
                else:
                    a, b, c = (
                        leading_slice(mesh, 0),
                        leading_slice(mesh, 1),
                        leading_slice(mesh, 2),
                    )
                    (out,) = local_arrays(1, (3,), cutlass.Float32)
                    if mesh_count == 3:
                        closest_triangle(a, b, c, point, out)
                    elif mesh_count == 2:
                        segment_witness(a, b, point, point, out, point)
                    else:
                        for k in cutlass.range_constexpr(3):
                            out[k] = a[k]
                    for k in cutlass.range_constexpr(3):
                        x[side, k] = out[k]
            upper = _witness_gap(centers, matrices, x, endpoints, delta)
            for k in cutlass.range_constexpr(3):
                normal[k] = delta[k] / max(upper, 1e-30)
            best_lower = update_support(
                centers,
                matrices,
                radius,
                half,
                mesh,
                b_id,
                normal,
                best_lower,
                best_normal,
                disks,
            )
            done = upper <= tolerance or (
                best_lower >= 0 and upper - best_lower <= tolerance
            )
            next_momentum = (1 + cute.math.sqrt(1 + 4 * momentum * momentum)) * 0.5
            y.store(
                x.load() + (x.load() - old.load()) * ((momentum - 1) / next_momentum)
            )
            momentum = next_momentum
            iteration += 1
        if not done and (
            disks[0] + disks[1] == 2 or (disks[0] == 1 and mesh_count >= 2)
        ):
            upper, best_lower, done = _rim_certificate(
                centers,
                matrices,
                radius,
                half,
                mesh,
                b_id,
                disks,
                x,
                endpoints,
                delta,
                upper,
                best_normal,
                best_lower,
                tolerance,
            )
        if not done and b_id >= 0:
            # Near contact the point difference can lose most of its significant
            # bits. Estimate the normal from the separated axes instead. Only
            # the original support gap test can certify a new witness.
            upper, best_lower, done = _axis_certificate(
                centers,
                matrices,
                radius,
                half,
                mesh,
                b_id,
                disks,
                endpoints,
                best_normal,
                best_lower,
                tolerance,
                refine=True,
            )
        if cutlass.const_expr(mesh_support):
            done_active = not done and b_id < 0
            if done_active:
                upper, best_lower, done = _axis_certificate(
                    centers,
                    matrices,
                    radius,
                    half,
                    mesh,
                    b_id,
                    disks,
                    endpoints,
                    best_normal,
                    best_lower,
                    tolerance,
                    mesh_count,
                )
        # Retain the centered witness of a converged solve. For a cap
        # parallel to an edge every edge point can attain the same gap.
        if not done and b_id < 0 and cylinder:
            # Project the extreme simplex vertex onto the cap disk in
            # its actual affine metric. The transformed axis need not be
            # normal to the disk. Keep the full support test for the rim.
            u, v, axis = local_arrays(3)
            for k in cutlass.range_constexpr(3):
                u[k], v[k], axis[k] = (
                    matrices[0, k, 0],
                    matrices[0, k, 1],
                    matrices[0, k, 2],
                )
                delta[k] = centers[0, k] - mesh[0, k]
            cross(u, v, normal)
            square = dot(normal, normal)
            if square > 0:
                sign = 1.0 if dot(delta, normal) >= 0 else -1.0
                for k in cutlass.range_constexpr(3):
                    normal[k] *= sign / cute.math.sqrt(square)
                axial = -half[0] if dot(normal, axis) > 0 else half[0]
                best_lower = update_support(
                    centers,
                    matrices,
                    radius,
                    half,
                    mesh,
                    b_id,
                    normal,
                    best_lower,
                    best_normal,
                    disks,
                )
                if best_lower > tolerance:
                    target = leading_slice(endpoints, 1)
                    target.store(leading_slice(mesh, 0).load())
                    for j in cutlass.range_constexpr(1, 3):
                        vertex = leading_slice(mesh, j)
                        if dot(vertex, normal) > dot(target, normal):
                            target.store(vertex.load())
                    for k in cutlass.range_constexpr(3):
                        delta[k] = target[k] - centers[0, k] - axial * axis[k]
                    a = (dot(v, v) * dot(delta, u) - dot(u, v) * dot(delta, v)) / square
                    b = (dot(u, u) * dot(delta, v) - dot(u, v) * dot(delta, u)) / square
                    if a * a + b * b <= radius[0] * radius[0]:
                        for k in cutlass.range_constexpr(3):
                            endpoints[0, k] = (
                                centers[0, k] + axial * axis[k] + a * u[k] + b * v[k]
                            )
                            delta[k] = endpoints[0, k] - target[k]
                        upper = cute.math.sqrt(dot(delta, delta))
                        done = upper - best_lower <= tolerance
        if done:
            separated = upper > tolerance or (
                b_id >= 0 and best_lower > 0.25 * tolerance
            )
            Result[w, row, 0] = upper if separated else 0.0
            Status[w, row, 0], Status[w, row, 1] = (1 if separated else 2), 1
            for k in cutlass.range_constexpr(3):
                Result[w, row, 1 + k] = origin[k] + endpoints[0, k]
                Result[w, row, 4 + k] = origin[k] + endpoints[1, k]
                if cutlass.const_expr(Normals is not None):
                    assert Normals is not None
                    Normals[w, row, k] = best_normal[k] if separated else 0.0
            if cutlass.const_expr(canonical is not None):
                assert canonical is not None
                ids, weights = canonical[3], canonical[4]
                for h in cutlass.range_constexpr(4):
                    weights[h] = 0.0
                weights[0], weights[1] = 1.0, -1.0
                if b_id < 0:
                    a, b, c = (
                        leading_slice(mesh, 0),
                        leading_slice(mesh, 1),
                        leading_slice(mesh, 2),
                    )
                    target = leading_slice(endpoints, 1)
                    if mesh_count == 3:
                        closest_triangle(a, b, c, target, point, bary=bary)
                        for h in cutlass.range_constexpr(3):
                            weights[1 + h] = -bary[h]
                    elif mesh_count == 2:
                        ab, ap = local_arrays(2)
                        for k in cutlass.range_constexpr(3):
                            ab[k], ap[k] = b[k] - a[k], target[k] - a[k]
                        t = min(1.0, max(0.0, dot(ab, ap) / max(dot(ab, ab), 1e-30)))
                        weights[1], weights[2] = -(1 - t), -t
                    canonical_mesh_feature(canonical)
                    assert Q is not None
                    canonical_edge_weights(Q, w, ids, weights, origin, target)
