"""Closest points on full affine sphere/capsule images, with support certificates."""
from vertex_lab.contact.views import _feature_ids, _reduce_key
import cutlass
from cutlass import cute

from vertex_lab.common.math import dot, cross
from vertex_lab.common.views import local_arrays, leading_slice
from vertex_lab.model.body_math import pose_matrix


@cute.jit
def support_lower(centers, matrices, radius, half, mesh, b_id, normal, result):
    point = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    result[0] = 0.0
    for side in cutlass.range_constexpr(2):
        if side == 0 or b_id >= 0:
            for k in cutlass.range_constexpr(3):
                point[k] = 0.0
                result[0] += (1 - 2*side) * normal[k] * centers[side, k]
                for i in cutlass.range_constexpr(3):
                    point[k] += matrices[side, i, k] * normal[i]
            result[0] -= radius[side] * cute.math.sqrt(dot(point, point)) + half[side] * abs(point[2])
        else:
            support = cutlass.Float32(-cutlass.Float32(float("inf")))
            for h in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    value += normal[k] * mesh[h, k]
                support = max(support, value)
            result[0] -= support


@cute.jit
def pair_distance(state, Result, Status, w, row, a_id, b_id, Normals=None,
                  feature=None, canonical=None):
    from vertex_lab.contact.geometry import closest_triangle, segment_witness, segment_triangle

    Shapes, Data, Pose, Q = state.shapes, state.data, state.pose, state.positions
    Triangles = state.triangles
    Status[w, row, 0], Status[w, row, 1] = 3, 0
    for k in cutlass.range_constexpr(7):
        Result[w, row, k] = 0.0
    if cutlass.const_expr(Normals is not None):
        assert Normals is not None
        for k in cutlass.range_constexpr(3):
            Normals[w, row, k] = 0.0
    valid = cutlass.Boolean(False)
    if a_id >= 0:
        valid = Shapes[a_id, 0] == 0 or Shapes[a_id, 0] == 2
        if b_id >= 0:
            valid = valid and (Shapes[b_id, 0] == 0 or Shapes[b_id, 0] == 2)
    if valid:
        origin = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        centers = cute.make_rmem_tensor(cute.make_layout((2, 3)), cutlass.Float32)
        matrices = cute.make_rmem_tensor(cute.make_layout((2, 3, 3)), cutlass.Float32)
        radius, half = local_arrays(2, (2,))
        # The second set is either a shape or the actual mesh simplex.
        mesh = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
        mesh_count = cutlass.Int32(0)
        for k in cutlass.range_constexpr(3):
            origin[k] = Pose[w, Shapes[a_id, 1], k]
        if b_id < 0:
            mesh_count = 3
            if cutlass.const_expr(feature is not None):
                assert feature is not None
                if feature[2] < 0:
                    mesh_count = 1
                elif feature[3] < 0:
                    mesh_count = 2
            elif -1 - b_id >= cute.size(Triangles, mode=[0]):
                mesh_count = 1
            for h in cutlass.range_constexpr(3):
                v = cutlass.Int32(0)
                if cutlass.const_expr(feature is not None):
                    assert feature is not None
                    v = feature[1 + min(h, mesh_count - 1)]
                elif mesh_count == 1:
                    v = -1 - b_id - cute.size(Triangles, mode=[0])
                else:
                    v = Triangles[-1 - b_id, h]
                for k in cutlass.range_constexpr(3):
                    mesh[h, k] = Q[w, v, k] - origin[k]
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
        for side in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(4):
                x[side, k], y[side, k] = 0.0, 0.0
        best_lower = cutlass.Float32(-cutlass.Float32(float("inf")))
        best_normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        bound = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        if b_id < 0:
            for k in cutlass.range_constexpr(3):
                x[1, k], y[1, k] = mesh[0, k], mesh[0, k]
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
                        support_lower(centers, matrices, radius, half, mesh, b_id, normal, bound)
                        if bound[0] > best_lower:
                            best_lower = bound[0]
                            for k in cutlass.range_constexpr(3):
                                best_normal[k] = normal[k]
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
                for side in cutlass.range_constexpr(2):
                    for k in cutlass.range_constexpr(4):
                        y[side, k] = x[side, k]
        momentum = cutlass.Float32(1)
        upper = cutlass.Float32(0)
        lower = cutlass.Float32(0)
        iteration = cutlass.Int32(0)
        done = cutlass.Boolean(False)
        while iteration < 256 and not done:
            for i in cutlass.range_constexpr(3):
                delta[i] = centers[0, i] - centers[1, i]
                for side in cutlass.range_constexpr(2):
                    sign = 1 - 2 * side
                    for k in cutlass.range_constexpr(3):
                        delta[i] += sign * matrices[side, i, k] * y[side, k]
                    delta[i] += sign * matrices[side, i, 2] * y[side, 3]
            for side in cutlass.range_constexpr(2):
                shape = a_id if side == 0 else b_id
                for k in cutlass.range_constexpr(4):
                    old[side, k] = x[side, k]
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
                    out = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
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
            support_lower(centers, matrices, radius, half, mesh, b_id, normal, bound)
            if bound[0] > best_lower:
                best_lower = bound[0]
                for k in cutlass.range_constexpr(3):
                    best_normal[k] = normal[k]
            lower = best_lower
            done = upper <= tolerance or (lower >= 0 and upper - lower <= tolerance)
            next_momentum = (1 + cute.math.sqrt(1 + 4 * momentum * momentum)) * .5
            for side in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    y[side, k] = x[side, k] + (momentum - 1) / next_momentum * (x[side, k] - old[side, k])
            momentum = next_momentum
            iteration += 1
        if done:
            separated = upper > tolerance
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
                source_integers, world, key, ids, weights = canonical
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
                    _reduce_key(world, key, ids, weights, source_integers=source_integers)
                    _feature_ids(world, key[0], key[1], ids, analytic=True, source_integers=source_integers)
                    # Canonical edge/point ordering can differ from triangle order.
                    if ids[3] < 0:
                        weights[1], weights[2], weights[3] = -1.0, 0.0, 0.0
                        if ids[2] >= 0:
                            ab, ap = local_arrays(2)
                            for k in cutlass.range_constexpr(3):
                                ab[k] = Q[w, ids[2], k] - Q[w, ids[1], k]
                                ap[k] = origin[k] + target[k] - Q[w, ids[1], k]
                            t = min(1.0, max(0.0, dot(ab, ap) / max(dot(ab, ab), 1e-30)))
                            weights[1], weights[2] = -(1-t), -t
