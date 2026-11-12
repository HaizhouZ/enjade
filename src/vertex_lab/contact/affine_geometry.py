"""Closest points on full affine sphere/capsule images, with support certificates."""
import tilelang.language as T

from vertex_lab.common.math import dot, cross
from vertex_lab.common.views import local_arrays, leading_slice
from vertex_lab.model.body_math import pose_matrix


@T.macro
def support_lower(centers, matrices, radius, half, mesh, b_id, normal, result):
    point = T.alloc_local((3,), "float32")
    result[0] = 0
    for side in T.unroll(2):
        if side == 0 or b_id >= 0:
            for k in T.unroll(3):
                point[k] = 0
                result[0] += (1 - 2*side) * normal[k] * centers[side, k]
                for i in T.unroll(3):
                    point[k] += matrices[side, i, k] * normal[i]
            result[0] -= radius[side] * T.sqrt(dot(point, point)) + half[side] * T.abs(point[2])
        else:
            support = T.alloc_var("float32", init=-T.infinity("float32"))
            for h in T.unroll(3):
                value = T.alloc_var("float32", init=0)
                for k in T.unroll(3):
                    value += normal[k] * mesh[h, k]
                support = T.max(support, value)
            result[0] -= support


@T.macro
def pair_distance(state, Result, Status, w, row, a_id, b_id, Normals=None,
                  feature=None, canonical=None):
    from vertex_lab.contact.geometry import closest_triangle, segment_witness, segment_triangle

    Shapes, Data, Pose, Q = state.shapes, state.data, state.pose, state.positions
    Triangles = state.triangles
    Status[w, row, 0], Status[w, row, 1] = 3, 0
    for k in T.unroll(7):
        Result[w, row, k] = 0
    if Normals is not None:
        for k in T.unroll(3):
            Normals[w, row, k] = 0
    valid = T.alloc_var("bool", init=False)
    if a_id >= 0:
        valid = Shapes[a_id, 0] == 0 or Shapes[a_id, 0] == 2
        if b_id >= 0:
            valid = valid and (Shapes[b_id, 0] == 0 or Shapes[b_id, 0] == 2)
    if valid:
        origin = T.alloc_local((3,), "float32")
        centers = T.alloc_local((2, 3), "float32")
        matrices = T.alloc_local((2, 3, 3), "float32")
        radius, half = local_arrays(2, (2,))
        # The second set is either a shape or the actual mesh simplex.
        mesh = T.alloc_local((3, 3), "float32")
        mesh_count = T.alloc_var("int32", init=0)
        for k in T.unroll(3):
            origin[k] = Pose[w, Shapes[a_id, 1], k]
        if b_id < 0:
            mesh_count = 3
            if feature is not None:
                if feature[2] < 0:
                    mesh_count = 1
                elif feature[3] < 0:
                    mesh_count = 2
            elif -1 - b_id >= Triangles.shape[0]:
                mesh_count = 1
            for h in T.unroll(3):
                v = T.alloc_var("int32", init=0)
                if feature is not None:
                    v = feature[1 + T.min(h, mesh_count - 1)]
                elif mesh_count == 1:
                    v = -1 - b_id - Triangles.shape[0]
                else:
                    v = Triangles[-1 - b_id, h]
                for k in T.unroll(3):
                    mesh[h, k] = Q[w, v, k] - origin[k]
        for side in T.unroll(2):
            shape = a_id if side == 0 else b_id
            radius[side], half[side] = 0, 0
            if shape >= 0:
                body = Shapes[shape, 1]
                A = T.alloc_local((3, 3), "float32")
                pose_matrix(Pose, w, body, A)
                radius[side] = Data[shape, 12]
                half[side] = T.if_then_else(Shapes[shape, 0] == 2, Data[shape, 13], 0)
                for i in T.unroll(3):
                    centers[side, i] = Pose[w, body, i] - origin[i]
                    for j in T.unroll(3):
                        centers[side, i] += A[i, j] * Data[shape, j]
                        matrices[side, i, j] = 0
                        for k in T.unroll(3):
                            matrices[side, i, j] += A[i, k] * Data[shape, 3 + 3*k + j]
            else:
                for i in T.unroll(3):
                    centers[side, i] = 0
                    for j in T.unroll(3):
                        matrices[side, i, j] = T.float32(i == j)
        # ||D||_2^2 <= ||D D^T||_infinity; local variables have length units.
        lipschitz = T.alloc_var("float32", init=0)
        scale = T.alloc_var("float32", init=0)
        for i in T.unroll(3):
            total = T.alloc_var("float32", init=0)
            for j in T.unroll(3):
                value = T.alloc_var("float32", init=0)
                for side in T.unroll(2):
                    for k in T.unroll(3):
                        value += matrices[side, i, k] * matrices[side, j, k]
                    if half[side] > 0:
                        value += matrices[side, i, 2] * matrices[side, j, 2]
                total += T.abs(value)
            lipschitz = T.max(lipschitz, total)
            scale = T.max(scale, T.abs(centers[0, i] - centers[1, i]))
            for side in T.unroll(2):
                for j in T.unroll(3):
                    scale = T.max(scale, (radius[side] + half[side]) * T.abs(matrices[side, i, j]))
            if b_id < 0:
                for h in T.unroll(3):
                    scale = T.max(scale, T.abs(mesh[h, i] - centers[0, i]))
        tolerance = 64 * 2**-23 * T.max(scale, 1e-20)
        step = (1 - 16 * 2**-23) / T.max(lipschitz, 1e-30)
        x, y, old = local_arrays(3, (2, 4))
        endpoints = T.alloc_local((2, 3), "float32")
        delta, normal, point, bary = local_arrays(4)
        for side in T.unroll(2):
            for k in T.unroll(4):
                x[side, k], y[side, k] = 0, 0
        best_lower = T.alloc_var("float32", init=-T.infinity("float32"))
        best_normal = T.alloc_local((3,), "float32")
        bound = T.alloc_local((1,), "float32")
        if b_id < 0:
            for k in T.unroll(3):
                x[1, k], y[1, k] = mesh[0, k], mesh[0, k]
            if mesh_count == 3:
                # Face normals and capsule-axis/edge cross products are dual
                # candidates, never assumed closest. Their support bounds and
                # feasible witnesses certify each candidate independently.
                best_upper = T.alloc_var("float32", init=T.infinity("float32"))
                ab, ac, axis, base, p0, p1, left, right, radial = local_arrays(9)
                for candidate in T.serial(4):
                    for k in T.unroll(3):
                        axis[k] = matrices[0, k, 2]
                        ab[k] = mesh[1, k] - mesh[0, k]
                        ac[k] = mesh[2, k] - mesh[0, k]
                    if candidate == 0:
                        cross(ab, ac, normal)
                    else:
                        for k in T.unroll(3):
                            ab[k] = mesh[candidate % 3, k] - mesh[candidate - 1, k]
                        cross(axis, ab, normal)
                    magnitude = T.sqrt(dot(normal, normal))
                    if magnitude > 0 and (candidate == 0 or half[0] > 0):
                        side_value = T.alloc_var("float32", init=0)
                        for k in T.unroll(3):
                            side_value += normal[k] * (centers[0, k] - mesh[0, k])
                        for k in T.unroll(3):
                            normal[k] *= T.if_then_else(side_value >= 0, 1.0, -1.0) / magnitude
                        support_lower(centers, matrices, radius, half, mesh, b_id, normal, bound)
                        if bound[0] > best_lower:
                            best_lower = bound[0]
                            for k in T.unroll(3):
                                best_normal[k] = normal[k]
                        for k in T.unroll(3):
                            radial[k] = 0
                            for i in T.unroll(3):
                                radial[k] -= matrices[0, i, k] * normal[i]
                        radial_length = T.sqrt(dot(radial, radial))
                        for k in T.unroll(3):
                            radial[k] *= radius[0] / T.max(radial_length, 1e-30)
                        for i in T.unroll(3):
                            base[i] = centers[0, i]
                            for k in T.unroll(3):
                                base[i] += matrices[0, i, k] * radial[k]
                            p0[i], p1[i] = base[i] - half[0] * axis[i], base[i] + half[0] * axis[i]
                        axial = T.alloc_var("float32", init=0)
                        if half[0] > 0:
                            segment_triangle(p0, p1, leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2), left, right)
                            for k in T.unroll(3):
                                delta[k] = left[k] - base[k]
                            axial = T.min(half[0], T.max(-half[0], dot(delta, axis) / T.max(dot(axis, axis), 1e-30)))
                        else:
                            closest_triangle(leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2), base, right)
                        for k in T.unroll(3):
                            delta[k] = base[k] + axial * axis[k] - right[k]
                        witness_length = T.sqrt(dot(delta, delta))
                        if witness_length < best_upper:
                            best_upper = witness_length
                            x[0, 3] = axial
                            for k in T.unroll(3):
                                x[0, k], x[1, k] = radial[k], right[k]
                for side in T.unroll(2):
                    for k in T.unroll(4):
                        y[side, k] = x[side, k]
        momentum = T.alloc_var("float32", init=1)
        upper = T.alloc_var("float32", init=0)
        lower = T.alloc_var("float32", init=0)
        iteration = T.alloc_var("int32", init=0)
        done = T.alloc_var("bool", init=False)
        while iteration < 256 and not done:
            for i in T.unroll(3):
                delta[i] = centers[0, i] - centers[1, i]
                for side in T.unroll(2):
                    sign = 1 - 2 * side
                    for k in T.unroll(3):
                        delta[i] += sign * matrices[side, i, k] * y[side, k]
                    delta[i] += sign * matrices[side, i, 2] * y[side, 3]
            for side in T.unroll(2):
                shape = a_id if side == 0 else b_id
                for k in T.unroll(4):
                    old[side, k] = x[side, k]
                for k in T.unroll(3):
                    gradient = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        gradient += matrices[side, i, k] * delta[i]
                    point[k] = y[side, k] - (1 - 2*side) * step * gradient
                    if k == 2:
                        x[side, 3] = T.min(half[side], T.max(-half[side], y[side, 3] - (1 - 2*side) * step * gradient))
                if shape >= 0:
                    length = T.sqrt(dot(point, point))
                    ratio = T.min(1.0, radius[side] / T.max(length, 1e-30))
                    for k in T.unroll(3):
                        x[side, k] = point[k] * ratio
                else:
                    a, b, c = (leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2))
                    out = T.alloc_local((3,), "float32")
                    if mesh_count == 3:
                        closest_triangle(a, b, c, point, out)
                    elif mesh_count == 2:
                        segment_witness(a, b, point, point, out, point)
                    else:
                        for k in T.unroll(3):
                            out[k] = a[k]
                    for k in T.unroll(3):
                        x[side, k] = out[k]
            for i in T.unroll(3):
                for side in T.unroll(2):
                    endpoints[side, i] = centers[side, i]
                    for k in T.unroll(3):
                        endpoints[side, i] += matrices[side, i, k] * x[side, k]
                    endpoints[side, i] += matrices[side, i, 2] * x[side, 3]
                delta[i] = endpoints[0, i] - endpoints[1, i]
            upper = T.sqrt(dot(delta, delta))
            for k in T.unroll(3):
                normal[k] = delta[k] / T.max(upper, 1e-30)
            support_lower(centers, matrices, radius, half, mesh, b_id, normal, bound)
            if bound[0] > best_lower:
                best_lower = bound[0]
                for k in T.unroll(3):
                    best_normal[k] = normal[k]
            lower = best_lower
            done = upper <= tolerance or (lower >= 0 and upper - lower <= tolerance)
            next_momentum = (1 + T.sqrt(1 + 4 * momentum * momentum)) * .5
            for side in T.unroll(2):
                for k in T.unroll(4):
                    y[side, k] = x[side, k] + (momentum - 1) / next_momentum * (x[side, k] - old[side, k])
            momentum = next_momentum
            iteration += 1
        if done:
            separated = upper > tolerance
            Result[w, row, 0] = T.if_then_else(separated, upper, 0)
            Status[w, row, 0], Status[w, row, 1] = T.if_then_else(separated, 1, 2), 1
            for k in T.unroll(3):
                Result[w, row, 1+k] = origin[k] + endpoints[0, k]
                Result[w, row, 4+k] = origin[k] + endpoints[1, k]
                if Normals is not None:
                    Normals[w, row, k] = T.if_then_else(separated, best_normal[k], 0)
            if canonical is not None:
                owner, world, key, ids, weights = canonical
                for h in T.unroll(4):
                    weights[h] = 0
                weights[0], weights[1] = 1, -1
                if b_id < 0:
                    a, b, c = (leading_slice(mesh, 0), leading_slice(mesh, 1), leading_slice(mesh, 2))
                    target = leading_slice(endpoints, 1)
                    if mesh_count == 3:
                        closest_triangle(a, b, c, target, point, bary=bary)
                        for h in T.unroll(3):
                            weights[1+h] = -bary[h]
                    elif mesh_count == 2:
                        ab, ap = local_arrays(2)
                        for k in T.unroll(3):
                            ab[k], ap[k] = b[k] - a[k], target[k] - a[k]
                        t = T.min(1.0, T.max(0.0, dot(ab, ap) / T.max(dot(ab, ab), 1e-30)))
                        weights[1], weights[2] = -(1-t), -t
                    owner.reduce_key(world, key, ids, weights)
                    owner.feature_ids(world, key[0], key[1], ids, analytic=True)
                    # Canonical edge/point ordering can differ from triangle order.
                    if ids[3] < 0:
                        weights[1], weights[2], weights[3] = -1, 0, 0
                        if ids[2] >= 0:
                            ab, ap = local_arrays(2)
                            for k in T.unroll(3):
                                ab[k] = Q[w, ids[2], k] - Q[w, ids[1], k]
                                ap[k] = origin[k] + target[k] - Q[w, ids[1], k]
                            t = T.min(1.0, T.max(0.0, dot(ab, ap) / T.max(dot(ab, ab), 1e-30)))
                            weights[1], weights[2] = -(1-t), -t
