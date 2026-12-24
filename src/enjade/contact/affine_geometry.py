"""Closest points on full affine sphere/capsule images, with support certificates."""
import cutlass
from cutlass import cute

from enjade.common.math import dot, cross
from enjade.common.views import local_arrays, leading_slice
from enjade.model.body_math import pose_matrix


@cute.jit
def update_support(centers, matrices, radius, half, mesh, b_id, normal, best, best_normal):
    point, = local_arrays(1, (3,), cutlass.Float32)
    result = cutlass.Float32(0)
    for side in cutlass.range_constexpr(2):
        if side == 0 or b_id >= 0:
            for k in cutlass.range_constexpr(3):
                point[k] = 0.0
                result += (1 - 2*side) * normal[k] * centers[side, k]
                for i in cutlass.range_constexpr(3):
                    point[k] += matrices[side, i, k] * normal[i]
            result -= radius[side] * cute.math.sqrt(dot(point, point)) + half[side] * abs(point[2])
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


@cute.jit
def _axis_certificate(centers, matrices, radius, half, mesh, b_id, endpoints,
                      best_normal, best_lower, tolerance, mesh_count=None):
    from enjade.contact.geometry import segment_witness, segment_triangle, closest_triangle

    # Split each affine ball support into a spherical part and a correction.
    # The latter shifts the segment used for the next normal estimate.
    offsets = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
    offsets.fill(0.0)
    start, end = local_arrays(2, (2, 3))
    left, right, normal, radial, delta = local_arrays(5)
    upper = cutlass.Float32(0)
    done = cutlass.Boolean(False)
    step = cutlass.Int32(0)
    while step < 16 and not done:
        for side in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(3):
                center = centers[side, i] + offsets[side, i]
                span = half[side] * matrices[side, i, 2]
                start[side, i], end[side, i] = center - span, center + span
        a, b = leading_slice(start, 0), leading_slice(end, 0)
        if cutlass.const_expr(mesh_count is None):
            segment_witness(a, b, leading_slice(start, 1), leading_slice(end, 1), left, right)
        else:
            # Use the original simplex for both the witness and support test.
            # Near contact the axis difference retains precision lost when
            # subtracting two almost coincident surface witnesses.
            p, q, r = leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2)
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
        length = cute.math.sqrt(dot(delta, delta))
        for i in cutlass.range_constexpr(3):
            normal[i] = delta[i] / max(length, 1e-30)
        if length > 0:
            best_lower = update_support(centers, matrices, radius, half, mesh, b_id,
                                        normal, best_lower, best_normal)
        for side in cutlass.range_constexpr(2):
            axial, axis2 = cutlass.Float32(0), cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                a = matrices[side, k, 2]
                axial += a * ((left[k] if side == 0 else right[k]) - centers[side, k] - offsets[side, k])
                axis2 += a * a
                radial[k] = 0.0
                for i in cutlass.range_constexpr(3):
                    radial[k] += matrices[side, i, k] * normal[i]
            axial = min(half[side], max(-half[side], axial / max(axis2, 1e-30)))
            signed = (2 * side - 1) * radius[side]
            factor = signed / max(cute.math.sqrt(dot(radial, radial)), 1e-30)
            for i in cutlass.range_constexpr(3):
                shift = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    shift += matrices[side, i, k] * (factor * radial[k])
                offsets[side, i] = shift - signed * normal[i]
                endpoints[side, i] = centers[side, i] + axial * matrices[side, i, 2] + shift
        for i in cutlass.range_constexpr(3):
            if cutlass.const_expr(mesh_count is not None):
                endpoints[1, i] = right[i]
            delta[i] = endpoints[0, i] - endpoints[1, i]
        upper = cute.math.sqrt(dot(delta, delta))
        done = upper <= tolerance or (best_lower >= 0 and upper - best_lower <= tolerance)
        step += 1
    return upper, best_lower, done


@cute.jit
def pair_distance(state, Result, Status, w, row, a_id, b_id, Normals=None,
                  feature=None, canonical=None, mesh_support=True):
    from enjade.contact.geometry import closest_triangle, segment_witness, segment_triangle, mesh_simplex, canonical_edge_weights, canonical_mesh_feature

    Shapes, Data, Pose, Q = state.shapes, state.data, state.pose, state.positions
    valid = cutlass.Boolean(False)
    if a_id >= 0:
        valid = Shapes[a_id, 0] == 0 or Shapes[a_id, 0] == 2
        if b_id >= 0:
            valid = valid and (Shapes[b_id, 0] == 0 or Shapes[b_id, 0] == 2)
    if valid:
        origin, = local_arrays(1, (3,), cutlass.Float32)
        centers = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
        matrices = cute.make_rmem_tensor(cute.make_layout((2, 3, 3)), cutlass.Float32)
        radius, half = local_arrays(2, (2,))
        # The second set is either a shape or the actual mesh simplex.
        mesh = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        mesh_count = cutlass.Int32(0)
        for k in cutlass.range_constexpr(3):
            origin[k] = Pose[w, Shapes[a_id, 1], k]
        if b_id < 0:
            mesh_count = mesh_simplex(state, w, b_id, feature, origin, mesh)
        for side in cutlass.range_constexpr(2):
            shape = a_id if side == 0 else b_id
            radius[side], half[side] = 0.0, 0.0
            if shape >= 0:
                body = Shapes[shape, 1]
                A = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
                pose_matrix(Pose, w, body, A)
                radius[side] = Data[shape, 12]
                half[side] = (Data[shape, 13] if Shapes[shape, 0] == 2 else 0.0)
                for i in cutlass.range_constexpr(3):
                    centers[side, i] = Pose[w, body, i] - origin[i]
                    for j in cutlass.range_constexpr(3):
                        centers[side, i] += A[i, j] * Data[shape, j]
                        matrices[side, i, j] = 0.0
                        for k in cutlass.range_constexpr(3):
                            matrices[side, i, j] += A[i, k] * Data[shape, 3 + 3*k + j]
            else:
                for i in cutlass.range_constexpr(3):
                    centers[side, i] = 0.0
                    for j in cutlass.range_constexpr(3):
                        matrices[side, i, j] = cutlass.Float32(i == j)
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
                    scale = max(scale, (radius[side] + half[side]) * abs(matrices[side, i, j]))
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
        best_normal, = local_arrays(1, (3,), cutlass.Float32)
        if b_id < 0:
            for k in cutlass.range_constexpr(3):
                x[1, k] = mesh[0, k]
            if mesh_count == 3:
                # Face normals and capsule-axis/edge cross products are dual
                # candidates, never assumed closest. Their support bounds and
                # feasible witnesses certify each candidate independently.
                best_upper = cutlass.Float32(cutlass.Float32(float("inf")))
                ab, ac, axis, base, p0, p1, left, right, radial = local_arrays(9)
                for candidate in cutlass.range(4):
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
                        best_lower = update_support(centers, matrices, radius, half, mesh, b_id, normal, best_lower, best_normal)
                        for k in cutlass.range_constexpr(3):
                            radial[k] = 0.0
                            for i in cutlass.range_constexpr(3):
                                radial[k] -= matrices[0, i, k] * normal[i]
                        radial_length = cute.math.sqrt(dot(radial, radial))
                        for k in cutlass.range_constexpr(3):
                            radial[k] *= radius[0] / max(radial_length, 1e-30)
                        for i in cutlass.range_constexpr(3):
                            base[i] = centers[0, i]
                            for k in cutlass.range_constexpr(3):
                                base[i] += matrices[0, i, k] * radial[k]
                            p0[i], p1[i] = base[i] - half[0] * axis[i], base[i] + half[0] * axis[i]
                        axial = cutlass.Float32(0)
                        if half[0] > 0:
                            segment_triangle(p0, p1, leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2), left, right)
                            for k in cutlass.range_constexpr(3):
                                delta[k] = left[k] - base[k]
                            axial = min(half[0], max(-half[0], dot(delta, axis) / max(dot(axis, axis), 1e-30)))
                        else:
                            closest_triangle(leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2), base, right)
                        for k in cutlass.range_constexpr(3):
                            delta[k] = base[k] + axial * axis[k] - right[k]
                        witness_length = cute.math.sqrt(dot(delta, delta))
                        if witness_length < best_upper:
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
                centers, matrices, radius, half, mesh, b_id, endpoints,
                best_normal, best_lower, 0.25 * tolerance,
            )
            # A small witness distance alone does not imply overlap. Keep a
            # strictly positive support certificate above the local FP32
            # rounding scale, even when the gap is below the iteration tolerance.
            if certified and trial_lower > 0.25 * tolerance:
                upper, best_lower, done = trial_upper, trial_lower, cutlass.Boolean(True)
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
                    point[k] = y[side, k] - (1 - 2*side) * step * gradient
                    if k == 2:
                        x[side, 3] = min(half[side], max(-half[side], y[side, 3] - (1 - 2*side) * step * gradient))
                if shape >= 0:
                    length = cute.math.sqrt(dot(point, point))
                    ratio = min(1.0, radius[side] / max(length, 1e-30))
                    for k in cutlass.range_constexpr(3):
                        x[side, k] = point[k] * ratio
                else:
                    a, b, c = (leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2))
                    out, = local_arrays(1, (3,), cutlass.Float32)
                    if mesh_count == 3:
                        closest_triangle(a, b, c, point, out)
                    elif mesh_count == 2:
                        segment_witness(a, b, point, point, out, point)
                    else:
                        for k in cutlass.range_constexpr(3):
                            out[k] = a[k]
                    for k in cutlass.range_constexpr(3):
                        x[side, k] = out[k]
            for i in cutlass.range_constexpr(3):
                for side in cutlass.range_constexpr(2):
                    endpoints[side, i] = centers[side, i]
                    for k in cutlass.range_constexpr(3):
                        endpoints[side, i] += matrices[side, i, k] * x[side, k]
                    endpoints[side, i] += matrices[side, i, 2] * x[side, 3]
                delta[i] = endpoints[0, i] - endpoints[1, i]
            upper = cute.math.sqrt(dot(delta, delta))
            for k in cutlass.range_constexpr(3):
                normal[k] = delta[k] / max(upper, 1e-30)
            best_lower = update_support(centers, matrices, radius, half, mesh, b_id, normal, best_lower, best_normal)
            done = upper <= tolerance or (best_lower >= 0 and upper - best_lower <= tolerance)
            next_momentum = (1 + cute.math.sqrt(1 + 4 * momentum * momentum)) * .5
            y.store(x.load() + (x.load() - old.load()) * ((momentum - 1) / next_momentum))
            momentum = next_momentum
            iteration += 1
        if not done and b_id >= 0:
            # Near contact the point difference can lose most of its significant
            # bits. Estimate the normal from the separated axes instead. Only
            # the original support gap test can certify a new witness.
            upper, best_lower, done = _axis_certificate(
                centers, matrices, radius, half, mesh, b_id, endpoints,
                best_normal, best_lower, tolerance,
            )
        if cutlass.const_expr(mesh_support):
            if not done and b_id < 0:
                upper, best_lower, done = _axis_certificate(
                    centers, matrices, radius, half, mesh, b_id, endpoints,
                    best_normal, best_lower, tolerance, mesh_count,
                )
        if done:
            separated = upper > tolerance or (b_id >= 0 and best_lower > 0.25 * tolerance)
            Result[w, row, 0] = (upper if separated else 0.0)
            Status[w, row, 0], Status[w, row, 1] = (1 if separated else 2), 1
            for k in cutlass.range_constexpr(3):
                Result[w, row, 1+k] = origin[k] + endpoints[0, k]
                Result[w, row, 4+k] = origin[k] + endpoints[1, k]
                if cutlass.const_expr(Normals is not None):
                    assert Normals is not None
                    Normals[w, row, k] = (best_normal[k] if separated else 0.0)
            if cutlass.const_expr(canonical is not None):
                assert canonical is not None
                ids, weights = canonical[3], canonical[4]
                for h in cutlass.range_constexpr(4):
                    weights[h] = 0.0
                weights[0], weights[1] = 1.0, -1.0
                if b_id < 0:
                    a, b, c = (leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2))
                    target = leading_slice(endpoints, 1)
                    if mesh_count == 3:
                        closest_triangle(a, b, c, target, point, bary=bary)
                        for h in cutlass.range_constexpr(3):
                            weights[1+h] = -bary[h]
                    elif mesh_count == 2:
                        ab, ap = local_arrays(2)
                        for k in cutlass.range_constexpr(3):
                            ab[k], ap[k] = b[k] - a[k], target[k] - a[k]
                        t = min(1.0, max(0.0, dot(ab, ap) / max(dot(ab, ab), 1e-30)))
                        weights[1], weights[2] = -(1-t), -t
                    canonical_mesh_feature(canonical)
                    canonical_edge_weights(Q, w, ids, weights, origin, target)
