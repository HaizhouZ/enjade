# SPDX-License-Identifier: Apache-2.0
"""Hybrid DAT joint and velocity kernels."""
from typing import NamedTuple
import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from vertex_lab.contact.views import shared_arrays, grid_stride, column
from vertex_lab.common.math import nextafter
from vertex_lab.common.views import local_arrays, view


@cute.jit
def _matrix_lane(value, row, col):
    return cute.arch.shuffle_sync(value, 3 * row + col)


@cute.jit
def decompose_body(a, t, body, bodies, modes, status):
    lane = cute.arch.thread_idx()[0] % 32
    if body < bodies:
        i = (lane % 9) // 3
        j = lane % 3
        index = 12 * body + 3 + 3 * j + i
        mid = 0.5 * cutlass.Float64(a[index]) + 0.5 * cutlass.Float64(t[index])
        delta = cutlass.Float64(t[index]) - cutlass.Float64(a[index])
        u, v = (i + 1) % 3, (i + 2) % 3
        k, l = (j + 1) % 3, (j + 2) % 3
        cof = (_matrix_lane(mid, u, k) * _matrix_lane(mid, v, l)
               - _matrix_lane(mid, u, l) * _matrix_lane(mid, v, k))
        det = cutlass.Float64(0.0)
        grad = cutlass.Float64(0.0)
        for h in cutlass.range_constexpr(3):
            det += _matrix_lane(mid, 0, h) * _matrix_lane(cof, 0, h)
        if det > 1e-12:
            for h in cutlass.range_constexpr(3):
                grad += _matrix_lane(delta, i, h) * _matrix_lane(cof, j, h) / det
            residual = delta
            for axis in cutlass.range_constexpr(3):
                u, v = (axis + 1) % 3, (axis + 2) % 3
                spin = 0.5 * (_matrix_lane(grad, v, u) - _matrix_lane(grad, u, v))
                mv, mu = _matrix_lane(mid, v, j), _matrix_lane(mid, u, j)
                entry = spin * (-mv if i == u else mu if i == v else cutlass.Float64(0.0))
                if lane < 9:
                    modes[36 * body + 9 * axis + lane] = entry
                residual -= entry
            if lane < 9:
                modes[36 * body + 27 + lane] = residual
        elif lane == 0:
            cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))


@cute.kernel
def decompose_velocity(a, t, bodies, modes, status):
    thread = grid_stride()[0]
    decompose_body(a, t, thread // 32, bodies, modes, status)


class SpatialSourceRows(NamedTuple):
    box: cute.Tensor
    owner: cute.Tensor
    joint_cols: cute.Tensor
    mesh_ids: cute.Tensor
    mesh_count: cute.Tensor
    pairs: cute.Tensor
    points: cute.Tensor
    modes: cute.Tensor
    joint_values: cute.Tensor
    joint_bounds: cute.Tensor
    caps: cute.Tensor
    anchor: cute.Tensor
    trial: cute.Tensor
    geometry: cute.Tensor
    coeff: cute.Tensor
    soft: cute.Tensor
    xyz: cute.Tensor
    thickness: cute.Tensor
    plane_mask: cute.Tensor
    status: cute.Tensor
    boxes: cutlass.Int32
    joints: cutlass.Int32
    capacity: cutlass.Int32
    ns: cutlass.Int32
    stride: cutlass.Int32
    gamma: cutlass.Float64
    allowance: cutlass.Float32
    push: cutlass.Float32
    has_plane_mask: cutlass.Boolean


# --- maximal_scalar/spatial_joints.cu ---
@cute.jit
def inverse(a, inv):
    t = cute.arch.thread_idx()[0]
    i, j = t // 3, t % 3
    cofactor = cutlass.Float64(0.0)
    if t < 9:
        u, v = (j + 1) % 3, (j + 2) % 3
        k, l = (i + 1) % 3, (i + 2) % 3
        cofactor = a[u, k] * a[v, l] - a[u, l] * a[v, k]
    c0 = cute.arch.shuffle_sync(cofactor, 0)
    c1 = cute.arch.shuffle_sync(cofactor, 3)
    c2 = cute.arch.shuffle_sync(cofactor, 6)
    det = a[0, 0] * c0 + a[0, 1] * c1 + a[0, 2] * c2
    valid = det > 0.0 and cute.math.isfinite(det)
    if valid and t < 9:
        inv[i, j] = cofactor / det
    cute.arch.sync_warp()
    return valid


@cute.jit
def attachment(qa, r, axis, point, grouped: cutlass.Constexpr = False):
    # The grouped kernel accumulates the linear part before translation.
    shift = cutlass.Float64(qa[axis]) if point else cutlass.Float64(0.0)
    x = cutlass.Float64(0) if grouped else shift
    for j in cutlass.range_constexpr(3):
        x += cutlass.Float64(qa[3 + 3 * j + axis]) * r[j]
    if cutlass.const_expr(grouped):
        if point:
            x += shift
    return x


@cute.jit
def motion(qa, qt, modes, r, axis, component, point):
    value = cutlass.Float64(0.0)
    if component < 3:
        if point and component == axis:
            value = cutlass.Float64(qt[axis]) - cutlass.Float64(qa[axis])
    else:
        for j in cutlass.range_constexpr(3):
            value += modes[9 * (component - 3) + 3 * axis + j] * r[j]
    return value


# The first warp cooperates on the inverse and the Neumann-series bound.
@cute.jit
def transverse_map(qa, modes, frame, sep, inv, local, material, gain,
                   f, radius, correction, residual):
    t = cute.arch.thread_idx()[0]
    i, j = t // 3, t % 3
    if t < 9:
        axis = view(frame, (3,), offset=3 + 3 * j)
        f[i, j] = attachment(qa, axis, i, False)
        r = cutlass.Float64(0.0)
        for m in cutlass.range_constexpr(4):
            r += abs(modes[9 * m + 3 * i + j])
        radius[i, j] = r
    cute.arch.sync_warp()
    valid = inverse(f, inv)
    if valid:
        if t < 3:
            local[t] = inv[t, 0] * sep[0] + inv[t, 1] * sep[1] + inv[t, 2] * sep[2]
        if t < 9:
            g = cutlass.Float64(0.0)
            for k in cutlass.range_constexpr(3):
                for h in cutlass.range_constexpr(3):
                    g += abs(inv[i, k]) * radius[k, h] * abs(frame[3 + 3 * j + h])
            correction[i, j] = g
            f[i, j] = cutlass.Float64(i == j) - g
        cute.arch.sync_warp()
        if t < 3:
            a, r = cutlass.Float64(0.0), cutlass.Float64(0.0)
            for k in cutlass.range_constexpr(3):
                a += frame[3 + 3 * k + t] * local[k]
                r += correction[t, k]
            material[t], residual[t] = a, r
        cute.arch.sync_warp()
        valid = residual[0] < 1.0 and residual[1] < 1.0 and residual[2] < 1.0
        if valid:
            valid = inverse(f, correction)
            if valid and t < 3:
                gain[t] = (correction[t, 0] * residual[0] + correction[t, 1] * residual[1]
                           + correction[t, 2] * residual[2])
    return valid


@cute.jit
def _joint_tolerance(point):
    # Select in FP64 before subtracting the current attachment error.
    return (cutlass.Float64(1e-4 / 1.7320508075688772) if point
            else cutlass.Float64(0.01 / 1.7320508075688772))


@cute.kernel
def joint_rows(anchor, trial, all_modes, joint, frames, status, values, bounds):
    t, j = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
    smem = SmemAllocator()
    sep = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3,)))
    inv = smem.allocate_tensor(cutlass.Float64, cute.make_ordered_layout((3, 3), order=(1, 0)))
    local, material, gain = shared_arrays(smem, 3, cutlass.Float64, cute.make_layout((3,)))
    transverse = smem.allocate_tensor(cutlass.Float64, cute.make_ordered_layout((3, 14), order=(1, 0)))
    valid = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)))
    f, radius, correction = shared_arrays(smem, 3, cutlass.Float64, cute.make_ordered_layout((3, 3), order=(1, 0)))
    residual_buffer = smem.allocate_tensor(cutlass.Float64, cute.make_layout((3,)))
    parent, child = joint[4 * j], joint[4 * j + 1]
    slide, first = joint[4 * j + 2] != 0, joint[4 * j + 3]
    pf, cf = view(frames, (12,), offset=24 * j), view(frames, (12,), offset=24 * j + 12)
    pa, ca = view(anchor, (12,), offset=12 * parent), view(anchor, (12,), offset=12 * child)
    pt, ct = view(trial, (12,), offset=12 * parent), view(trial, (12,), offset=12 * child)
    pm, cm = view(all_modes, (36,), offset=36 * parent), view(all_modes, (36,), offset=36 * child)
    if t < 32:
        if t < 3:
            sep[t] = attachment(ca, cf, t, True) - attachment(pa, pf, t, True)
        cute.arch.sync_warp()
        ok = True
        if slide:
            ok = transverse_map(pa, pm, pf, sep, inv, local, material, gain,
                                f, radius, correction, residual_buffer)
        if t == 0:
            valid[0] = cutlass.Int32(ok)
            if not ok:
                cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))
    cute.arch.sync_threads()
    if valid[0] != 0:
        if slide and t < 14:
            net, = local_arrays(1, (3,), cutlass.Float64)
            for i in cutlass.range_constexpr(3):
                if t >= 7:
                    net[i] = motion(ca, ct, cm, cf, i, t - 7, True)
                else:
                    net[i] = -motion(pa, pt, pm, pf, i, t, True) - motion(pa, pt, pm, material, i, t, False)
            for i in cutlass.range_constexpr(3):
                transverse[i, t] = inv[i, 0] * net[0] + inv[i, 1] * net[1] + inv[i, 2] * net[2]
        cute.arch.sync_threads()
        rows = 42 if slide else 12
        for entry in cutlass.range(t, rows * 14, cute.arch.block_dim()[0]):
            row, col = entry // 14, entry % 14
            a, rhs = cutlass.Float64(0.0), cutlass.Float64(0.0)
            if slide and row < 24:
                i, k = row // 12, (row % 6) // 2
                sign, other = (1 if (row // 6) % 2 else -1), (1 if row % 2 else -1)
                a = sign * transverse[i, col] + other * gain[i] * transverse[k, col]
                rhs = max(abs(local[i]), cutlass.Float64(1e-4 / 1.4142135623730951)) - sign * local[i]
            else:
                r = row - 24 if slide else row
                axis, sign = r % 3, (1 if r % 6 < 3 else -1)
                point = not slide and r < 6
                off = 0 if point else 3 + 3 * (r // 6 if slide else 2)
                pdir, cdir = view(pf, (3,), offset=off), view(cf, (3,), offset=off)
                residual = sep[axis] if point else attachment(ca, cdir, axis, False) - attachment(pa, pdir, axis, False)
                if col >= 7:
                    a = sign * motion(ca, ct, cm, cdir, axis, col - 7, point)
                else:
                    a = -sign * motion(pa, pt, pm, pdir, axis, col, point)
                rhs = max(abs(residual), _joint_tolerance(point)) - sign * residual
            values[14 * first + entry] = a
            if col == 0:
                bounds[first + row] = rhs


# Convert physical box factors to unit variables.
@cute.jit
def write_box_cost(v, soft, plane, fixed, ns, nb, caps, packed):
    n = 3 * ns + 7 * nb
    if v < ns:
        norm = cutlass.Float64(0.0)
        for k in cutlass.range_constexpr(3):
            d = cutlass.Float64(soft[3 * v + k])
            norm += d * d
        for k in cutlass.range_constexpr(3):
            j = 3 * v + k
            cap = plane[v] if k == 2 else cutlass.Float32(1.0)
            caps[j] = cap
            d = cutlass.Float64(soft[j])
            packed[n + 9 + j] = cutlass.Float32(d * d / norm * cap if norm != 0.0 else cutlass.Float64(0.0))
    elif v < ns + nb:
        b = v - ns
        cap = 0.0 if fixed[b] else 1.0
        for k in cutlass.range_constexpr(7):
            j = 3 * ns + 7 * b + k
            caps[j] = cap
            packed[n + 9 + j] = cutlass.Float32(cap / 7.0)


# Each warp owns a consecutive run of ballot words.
endpoint_threads = 128
endpoint_blocks = 128


@cute.jit
def words_per_warp(count, capacity):
    words = (min(max(0, count), capacity) + 7) // 8
    warps = cute.arch.grid_dim()[0] * (cute.arch.block_dim()[0] // 32)
    return (words + warps - 1) // warps


@cute.kernel
def endpoint_masks(pairs, geometry, coeff, chord, ns, live_count, capacity, stride, gamma,
                   masks, prefix, totals, status):
    thread = grid_stride()[0]
    warp, lane = thread // 32, thread % 32
    count = live_count[0]
    if thread == 0 and (count < 0 or count > capacity):
        cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))
    count = min(max(count, 0), capacity)
    span, total = words_per_warp(count, capacity), 0
    end = min((warp + 1) * span, (count + 7) // 8)
    for word in cutlass.range(warp * span, end):
        i, h = 8 * word + lane // 4, lane % 4
        keep = False
        if i < count:
            edge = pairs[5 * i] != 0
            if edge or h < 3:
                a = pairs[5 * i + 1 + (h // 2 if edge else 0)]
                b = pairs[5 * i + 1 + (2 + h % 2 if edge else h + 1)]
                limit = gamma * coeff[8 * i + h]
                if a >= ns or b >= ns:
                    limit = max(0.0, limit - 8e-7)
                top = cutlass.Float64(0.0)
                for k in cutlass.range_constexpr(3):
                    normal = cutlass.Float64(geometry[stride * i + k])
                    da, db = cutlass.Float64(chord[3 * a + k]), cutlass.Float64(chord[3 * b + k])
                    left = max(0.0, cute.math.mul(-normal, da, rounding=cute.math.RoundingMode.UP))
                    right = max(0.0, cute.math.mul(normal, db, rounding=cute.math.RoundingMode.UP))
                    term = cute.math.add(left, right, rounding=cute.math.RoundingMode.UP)
                    top = cute.math.add(top, term, rounding=cute.math.RoundingMode.UP)
                keep = top > limit - 1e-14
        bits = cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
        if lane == 0:
            masks[word], prefix[word] = bits, total
        total += cutlass.Int32(cute.arch.popc(bits))
    if lane == 0:
        totals[warp] = total


@cute.kernel
def scan_endpoint_segments(totals, warps, selected):
    thread = cute.arch.thread_idx()[0]
    smem = SmemAllocator()
    scan = smem.allocate_tensor(cutlass.Int32, cute.make_layout((endpoint_threads,)))
    total = cutlass.Int32(0)
    for base in cutlass.range(0, warps, endpoint_threads):
        i = base + thread
        value = cutlass.Int32(totals[i]) if i < warps else cutlass.Int32(0)
        scan[thread] = value
        cute.arch.sync_threads()
        for level in cutlass.range_constexpr(7):
            distance = 1 << level
            previous = scan[thread - distance] if thread >= distance else 0
            cute.arch.sync_threads()
            scan[thread] += previous
            cute.arch.sync_threads()
        if i < warps:
            totals[i] = total + scan[thread] - value
        total += scan[endpoint_threads - 1]
        cute.arch.sync_threads()
    if thread == 0:
        selected[0] = total


@cute.kernel
def write_endpoints(masks, prefix, totals, live_count, capacity, id_capacity, ids, status):
    thread = grid_stride()[0]
    warp, lane = thread // 32, thread % 32
    count = min(max(0, live_count[0]), capacity)
    span = words_per_warp(count, capacity)
    end = min((warp + 1) * span, (count + 7) // 8)
    for word in cutlass.range(warp * span, end):
        bits, bit = cutlass.Uint32(masks[word]), cutlass.Uint32(1) << lane
        if bits & bit:
            index = totals[warp] + prefix[word] + cutlass.Int32(cute.arch.popc(bits & (bit - cutlass.Uint32(1))))
            if index < id_capacity:
                ids[index] = 32 * word + lane
            else:
                cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))


@cute.jit
def endpoint_value(s, v, mode, normal, point_modes):
    value, col = cutlass.Float64(0.0), cutlass.Int32(0)
    if v < s.ns and mode < 3:
        col = 3 * v + mode
        value = cutlass.Float64(normal[mode]) * s.soft[col]
    elif v >= s.ns:
        body = s.owner[v]
        col = 3 * s.ns + 7 * body + mode
        for axis in cutlass.range_constexpr(3):
            component = cutlass.Float64(0.0)
            if mode >= 3:
                component = point_modes[12 * (v - s.ns) + 4 * axis + mode - 3]
            elif mode == axis:
                component = cutlass.Float64(s.trial[12 * body + axis]) - s.anchor[12 * body + axis]
            value += cutlass.Float64(normal[axis]) * component
    return value, col


# Match the native horizontal-plane gap and downward rounding.
@cute.jit
def rigid_floor_budget(s, vertex):
    budget = cutlass.Float32(float("inf"))
    if not s.has_plane_mask or s.plane_mask[vertex] != 0:
        gap = s.xyz[3 * vertex + 2] - s.thickness[vertex]
        if gap < -s.allowance:
            cute.arch.atomic_or(s.status.iterator + 2, cutlass.Int32(32))
        budget = cutlass.Float32(s.gamma) * max(cutlass.Float32(0.0), gap - s.allowance)
        budget = max(cutlass.Float32(0.0), cute.math.add(budget, -s.push, rounding=cute.math.RoundingMode.DOWN))
    return budget


@cute.jit
def write_velocity_rows(s, count, columns, values, bounds, point_modes):
    lane, warp = cute.arch.thread_idx()[0] % 32, cute.arch.thread_idx()[0] // 32
    row = 32 * cute.arch.block_idx()[0] + lane
    base = s.boxes + s.joints
    rows = base + min(s.mesh_count[0], s.capacity)
    if row == 0 and warp == 0:
        count[0] = rows
    bound = cutlass.Float64(0.0)
    body, axis, sign, vertex = 0, 0, 1, 0
    if row < s.boxes:
        vertex = s.box[2 * row]
        signed_axis = s.box[2 * row + 1]
        axis, sign = abs(signed_axis) - 1, (-1 if signed_axis < 0 else 1)
        body = s.owner[vertex]
        if warp == 0:
            chord = cutlass.Float64(s.trial[12 * body + axis]) - s.anchor[12 * body + axis]
            for k in cutlass.range_constexpr(3):
                i = 12 * body + 3 + 3 * k + axis
                chord += s.points[3 * (vertex - s.ns) + k] * (cutlass.Float64(s.trial[i]) - s.anchor[i])
            bound = max(0.0, sign * chord)
            if axis == 2 and sign < 0:
                bound = min(bound, rigid_floor_budget(s, vertex))
    elif row < base:
        bound = s.joint_bounds[row - s.boxes]
    smem = SmemAllocator()
    planes = smem.allocate_tensor(cutlass.Float64, cute.make_ordered_layout((14, 32), order=(1, 0)))
    scales = smem.allocate_tensor(cutlass.Float64, cute.make_layout((32,)))
    redundant = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)))
    if row < base:
        first, second = 3 * s.ns + 7 * body, 3 * s.ns + 7 * body
        if row >= s.boxes:
            j = row - s.boxes
            first, second = s.joint_cols[14 * j], s.joint_cols[14 * j + 7]
        left, right = min(first, second), max(first, second)
        if warp == 0:
            columns[2 * row], columns[2 * row + 1] = left, right
        for k in cutlass.range(warp, 14, 4):
            v = cutlass.Float64(0.0)
            if row < s.boxes:
                if k < 7:
                    if k >= 3:
                        v = sign * point_modes[12 * (vertex - s.ns) + 4 * axis + k - 3]
                    elif k == axis:
                        v = sign * (cutlass.Float64(s.trial[12 * body + axis]) - s.anchor[12 * body + axis])
            else:
                j = row - s.boxes
                if left != right:
                    source = k if first <= second else (k + 7 if k < 7 else k - 7)
                    v = s.joint_values[14 * j + source]
                elif k < 7:
                    v = s.joint_values[14 * j + k] + s.joint_values[14 * j + k + 7]
            planes[k, lane] = cutlass.Float64(0.0) if v == 0.0 else v * s.caps[(left if k < 7 else right) + k % 7]
    cute.arch.sync_threads()
    if warp == 0 and row < base:
        top, mag, scale = cutlass.Float64(0.0), cutlass.Float64(0.0), abs(bound)
        for k in cutlass.range_constexpr(14):
            v = planes[k, lane]
            top += max(0.0, v)
            mag += abs(v)
            scale = max(scale, abs(v))
        redundant[lane] = cutlass.Int32(top + 64.0 * 2.220446049250313e-16 * (mag + abs(bound)) <= bound)
        scales[lane] = cutlass.Float64(1.0) if scale == 0.0 else scale
        bounds[row] = (cutlass.Float64(0.0) if redundant[lane] else bound) / scales[lane]
    cute.arch.sync_threads()
    if row < base:
        scale, reciprocal = scales[lane], 1.0 / scales[lane]
        for k in cutlass.range(warp, 14, 4):
            v = cutlass.Float64(0.0) if redundant[lane] else planes[k, lane]
            values[k * rows + row] = v * reciprocal if cute.math.isfinite(reciprocal) else v / scale

# Each thread writes one endpoint row, merging repeated owner columns first.
@cute.jit
def pack_endpoint(s, left, right, normal, bound, row, rows, columns, values, bounds,
                  width: cutlass.Constexpr, point_modes):
    first = 3 * left if left < s.ns else 3 * s.ns + 7 * s.owner[left]
    second = 3 * right if right < s.ns else 3 * s.ns + 7 * s.owner[right]
    cols, used = local_arrays(2, (2 * width,), cutlass.Int32)
    coeff, = local_arrays(1, (2 * width,), cutlass.Float64)
    top, mag, scale = cutlass.Float64(0.0), cutlass.Float64(0.0), abs(bound)
    for k in cutlass.range_constexpr(2 * width):
        mode = k % width
        from_left = (k < width) == (first <= second)
        v = left if from_left else right
        if cutlass.const_expr(width == 3):
            col = 3 * v + mode
            value = cutlass.Float64(normal[mode]) * s.soft[col]
        else:
            value, col = endpoint_value(s, v, mode, normal, point_modes)
        cols[k], coeff[k] = col, (-value if from_left else value)
    for k in cutlass.range_constexpr(2 * width):
        value = coeff[k]
        present = value != 0.0
        if first == second:
            if k < width:
                other = coeff[k + width]
                if other != 0.0:
                    value += other
                    present = True
            else:
                present = False
        used[k] = cutlass.Int32(present)
        scaled = value * s.caps[cols[k]] if present else cutlass.Float64(0.0)
        coeff[k] = scaled
        top, mag, scale = top + max(0.0, scaled), mag + abs(scaled), max(scale, abs(scaled))
    if scale == 0.0:
        scale = cutlass.Float64(1.0)
    inv = 1.0 / scale
    retain = top + 64.0 * 2.220446049250313e-16 * (mag + abs(bound)) > bound
    if not retain:
        bound = cutlass.Float64(0.0)
    columns[2 * row], columns[2 * row + 1] = min(first, second), max(first, second)
    for k in cutlass.range_constexpr(14):
        mode = k % 7
        v = cutlass.Float64(0.0)
        if mode < width:
            i = (k // 7) * width + mode
            if retain and used[i] != 0:
                v = coeff[i] * inv if cute.math.isfinite(inv) else coeff[i] / scale
        values[k * rows + row] = v
    bounds[row] = bound / scale


@cute.jit
def write_velocity_endpoints(block, blocks, s, columns, values, bounds,
                             point_modes):
    base = s.boxes + s.joints
    mesh_rows = min(s.mesh_count[0], s.capacity)
    rows = base + mesh_rows
    for i in cutlass.range(block * cute.arch.block_dim()[0] + cute.arch.thread_idx()[0],
                           mesh_rows, blocks * cute.arch.block_dim()[0]):
        row = base + i
        code = s.mesh_ids[i]
        pair, h = code // 4, code % 4
        edge = s.pairs[5 * pair] != 0
        left = s.pairs[5 * pair + 1 + (h // 2 if edge else 0)]
        right = s.pairs[5 * pair + 1 + (2 + h % 2 if edge else 1 + h)]
        bound = s.gamma * s.coeff[8 * pair + h]
        normal = view(s.geometry, (3,), offset=s.stride * pair)
        if left < s.ns and right < s.ns:
            pack_endpoint(s, left, right, normal, bound, row, rows, columns, values, bounds, 3, point_modes)
        else:
            pack_endpoint(s, left, right, normal, max(0.0, bound - 8e-7), row, rows, columns, values, bounds, 7, point_modes)


@cute.kernel
def pack_all_velocity_rows(s, base_blocks, count, columns, values, bounds, point_modes):
    block = cute.arch.block_idx()[0]
    if block < base_blocks:
        write_velocity_rows(s, count, columns, values, bounds, point_modes)
    else:
        write_velocity_endpoints(block - base_blocks, cute.arch.grid_dim()[0] - base_blocks,
                                 s, columns, values, bounds, point_modes)


# Cloth publication applies its physical factors before the anchor update.
@cute.kernel
def accept_spatial_motion(unit, caps, a, t, modes, delta, ns, nb, status, soft_delta, factor, pose):
    i = grid_stride()[0]
    if status[2] == 0:
        if i < 3 * ns:
            soft_delta[i] = cutlass.Float32(cutlass.Float64(delta[i]) * (caps[i] * unit[i]))
        if i < ns:
            factor[i] = 1.0
        if i < 12 * nb:
            b, k = i // 12, i % 12
            j = 3 * ns + 7 * b
            d = cutlass.Float64(0.0)
            if k < 3:
                d = (caps[j + k] * unit[j + k]) * (cutlass.Float64(t[i]) - a[i])
            else:
                for m in cutlass.range_constexpr(4):
                    d += (caps[j + 3 + m] * unit[j + 3 + m]) * modes[36 * b + 9 * m + 3 * (k % 3) + (k - 3) // 3]
            pose[i] = cutlass.Float32(cutlass.Float64(a[i]) + d)


@cute.kernel
def prepare_point_modes(s, plane, fixed, bodies, rigid_points, caps, packed, cache, chords):
    t = grid_stride()[0]
    count = s.ns + bodies
    if t < count:
        write_box_cost(t, s.soft, plane, fixed, s.ns, bodies, caps, packed)
    if t < s.ns:
        for axis in cutlass.range_constexpr(3):
            chords[3 * t + axis] = s.soft[3 * t + axis]
    slot = t - cute.ceil_div(count, 32) * 32
    valid = slot >= 0 and slot < 12 * rigid_points
    mask = cute.arch.vote_ballot_sync(valid)
    if valid:
        axis, k, point = slot // 4 % 3, slot % 4, slot // 12
        b = s.owner[s.ns + point]
        value = cutlass.Float64(0.0)
        for j in cutlass.range_constexpr(3):
            value += s.modes[36 * b + 9 * k + 3 * axis + j] * s.points[3 * point + j]
        cache[slot] = value
        chord = cutlass.Float64(s.trial[12 * b + axis]) - s.anchor[12 * b + axis]
        for j in cutlass.range_constexpr(4):
            chord += cute.arch.shuffle_sync(value, j, mask=mask, mask_and_clamp=0x1c1f)
        if k == 0:
            chords[3 * s.ns + slot // 4] = chord


@cute.jit
def spatial_select_prepared(s, chord, live, capacity, masks, prefix, totals, ids, stream):
    words = cute.ceil_div(capacity, 8)
    blocks = min(endpoint_blocks, max(1, cute.ceil_div(words, 4)))
    endpoint_masks(s.pairs, s.geometry, s.coeff, chord, s.ns, live, capacity, s.stride, s.gamma,
                   masks, prefix, totals, s.status).launch(grid=[blocks, 1, 1], block=[endpoint_threads, 1, 1], stream=stream)
    selected = view(prefix, (1,), offset=words)
    scan_endpoint_segments(totals, blocks * (endpoint_threads // 32), selected).launch(
        grid=[1, 1, 1], block=[endpoint_threads, 1, 1], stream=stream)
    if capacity > 0:
        write_endpoints(masks, prefix, totals, live, capacity, s.capacity, ids, s.status).launch(
            grid=[blocks, 1, 1], block=[endpoint_threads, 1, 1], stream=stream)


@cute.jit
def spatial_pack_cached_velocity(source, count, columns, values, bounds, point_modes, stream):
    base = source.boxes + source.joints
    rows_per_block = 32
    base_blocks = max(1, cute.ceil_div(base, rows_per_block))
    mesh_blocks = min(256, cute.ceil_div(source.capacity, 128))
    pack_all_velocity_rows(source, base_blocks, count, columns, values, bounds, point_modes).launch(
        grid=[base_blocks + mesh_blocks, 1, 1], block=[128, 1, 1], stream=stream)


@cute.jit
def _joint_value(q, frames, body, offset, dim, point, grouped: cutlass.Constexpr):
    value = cutlass.Float64(0)
    if body < 0:
        value = frames[offset + dim]
    else:
        value = attachment(view(q, (12,), offset=12 * body), view(frames, (3,), offset=offset),
                           dim, point, grouped)
    return value


@cute.jit
def cofactor_component(a, da, k, degree, component, grouped: cutlass.Constexpr = False):
    i, j = (k + 1) % 3, (k + 2) % 3
    x, y = (component + 1) % 3, (component + 2) % 3
    value = cutlass.Float64(0.0)
    if degree == 0:
        value = a[i, x] * a[j, y] - a[i, y] * a[j, x]
    elif degree == 1:
        first = da[i, x] * a[j, y] - da[i, y] * a[j, x]
        if cutlass.const_expr(grouped):
            value = first + (a[i, x] * da[j, y] - a[i, y] * da[j, x])
        else:
            value = first + a[i, x] * da[j, y] - a[i, y] * da[j, x]
    else:
        value = da[i, x] * da[j, y] - da[i, y] * da[j, x]
    return value


@cute.jit
def slide_bound(det, pure, mixed, sign, status):
    """Bound transverse motion over both link fractions in the unit square."""
    gp, gc, bound = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
    valid = det[0] + min(0.0, det[1]) + min(0.0, det[2]) + min(0.0, det[3]) > 0.0
    if valid:
        limit = max(cutlass.Float64(1e-4 / 2**0.5), abs(pure[0] / det[0]))
        for j in cutlass.range_constexpr(4):
            pure[j] = sign * pure[j] - limit * det[j]
        gp = pure[1] + max(0.0, pure[2]) + max(0.0, pure[3])
        gc, bound = mixed[0], max(0.0, -pure[0])
        for j in cutlass.range(1, 3):
            term = max(0.0, mixed[j]) / (j + 1)
            gp += j * term
            gc += term
    else:
        cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))
    return gp, gc, bound, valid


@cute.jit
def jacobi_joint_bound(anchor, trial, frames, joint, p, c, slide, k, sign, status,
                       grouped: cutlass.Constexpr):
    """One signed row. Preserve each backend's FP64 summation order."""
    gp, gc, bound = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
    valid = cutlass.Boolean(True)
    pf, cf = 24 * joint, 24 * joint + 12
    if slide and k < 2:
        axes, da = local_arrays(2, (3, 3), cutlass.Float64)
        delta, dp, dc = local_arrays(3, (3,), cutlass.Float64)
        for i in cutlass.range_constexpr(3):
            ap = _joint_value(anchor, frames, p, pf, i, True, grouped)
            bp = _joint_value(anchor, frames, c, cf, i, True, grouped)
            delta[i] = bp - ap
            dp[i] = _joint_value(trial, frames, p, pf, i, True, grouped) - ap
            dc[i] = _joint_value(trial, frames, c, cf, i, True, grouped) - bp
            for j in cutlass.range_constexpr(3):
                offset = pf + 3 + 3 * j
                axes[j, i] = _joint_value(anchor, frames, p, offset, i, False, grouped)
                da[j, i] = _joint_value(trial, frames, p, offset, i, False, grouped) - axes[j, i]
        det, pure = local_arrays(2, (4,), cutlass.Float64)
        mixed, = local_arrays(1, (3,), cutlass.Float64)
        det[0], pure[0] = 0.0, 0.0
        for degree in cutlass.range_constexpr(3):
            zero = cutlass.Float64(0)
            dv, dd, pv, pd, cv = zero, zero, zero, zero, zero
            if cutlass.const_expr(not grouped):
                dv, pv = det[degree], pure[degree]
            for i in cutlass.range_constexpr(3):
                v = cofactor_component(axes, da, k, degree, i, grouped)
                w = cofactor_component(axes, da, 0, degree, i, grouped)
                dv += w * axes[0, i]
                dd += w * da[0, i]
                pv += v * delta[i]
                pd += v * dp[i]
                cv += v * dc[i]
            if cutlass.const_expr(grouped):
                dv, pv = det[degree] + dv, pure[degree] + pv
            det[degree], det[degree + 1] = dv, dd
            pure[degree], pure[degree + 1] = pv, -pd
            mixed[degree] = sign * cv
        gp, gc, bound, valid = slide_bound(det, pure, mixed, sign, status)
    else:
        point = not slide and k < 3
        axis = (k - 2) // 3 if slide else 2
        dim = (k - 2) % 3 if slide else k % 3
        offset = 0 if point else 3 + 3 * axis
        parent = _joint_value(anchor, frames, p, pf + offset, dim, point, grouped)
        child = _joint_value(anchor, frames, c, cf + offset, dim, point, grouped)
        gp = -sign * (_joint_value(trial, frames, p, pf + offset, dim, point, grouped) - parent)
        gc = sign * (_joint_value(trial, frames, c, cf + offset, dim, point, grouped) - child)
        r = child - parent
        bound = max(_joint_tolerance(point), abs(r)) - sign * r
        valid = cutlass.Boolean(True)
    return gp, gc, bound, valid


@cute.kernel
def add_joints(d, anchor, trial, frames, parents):
    c = cute.arch.block_idx()[0] + 1
    p = parents[c - 1]
    lane = cute.arch.thread_idx()[0]
    sign, k = (1 if lane % 2 else -1), lane // 2
    slide = c >= 8
    if k < (11 if slide else 6):
        gp, gc, bound, valid = jacobi_joint_bound(
            anchor, trial, frames, c - 1, p, c, slide, k, sign, d.status, False)
        if p == 0:
            gp = cutlass.Float64(0.0)
        if valid and max(gp, 0.0) + max(gc, 0.0) > bound:
            row = cute.arch.atomic_add(d.rows.iterator, cutlass.Int32(1))
            if row >= d.stride:
                cute.arch.atomic_or(d.status.iterator + 2, cutlass.Int32(1))
            else:
                for j in cutlass.range_constexpr(9):
                    d.raw[j * d.stride + row] = cutlass.Float32(gc if j + 1 == c else gp if j + 1 == p else cutlass.Float64(0.0))
                d.soft[2 * row], d.soft[2 * row + 1] = 0.0, 0.0
                d.ids[2 * row], d.ids[2 * row + 1] = 0, 0
                d.bound[row] = cutlass.Float32(bound)


class JacobiRows(NamedTuple):
    status: cute.Tensor
    raw: cute.Tensor
    soft: cute.Tensor
    bound: cute.Tensor
    caps: cute.Tensor
    coeff: cute.Tensor
    ids: cute.Tensor
    pairs: cute.Tensor
    active: cute.Tensor
    stride: cutlass.Int32
    points: cutlass.Int32
    rows: cute.Tensor
    active_count: cute.Tensor
    gamma: cutlass.Float32


@cute.jit
def contract_term(out, j, a, budget):
    if a > 0.0:
        cap64 = cute.math.div(max(0.0, budget), a, rounding=cute.math.RoundingMode.UP)
        cap = cutlass.Float32(cap64)
        bits = cap.bitcast(cutlass.Uint32)
        if cutlass.Float64(cap) < cap64:
            bits += cutlass.Uint32(1)
        ptr = cute.recast_ptr(out.iterator + j, dtype=cutlass.Uint32)
        cute.arch.atomic_min(ptr, bits)


@cute.kernel
def tighten_scalar(q, upper):
    mixed = q.rows[0]
    start, stride = grid_stride()
    if mixed <= q.stride:
        for i in cutlass.range(start, mixed + 4 * q.active_count[0], stride):
            active = cutlass.Boolean(True)
            j0, j1 = cutlass.Int32(0), cutlass.Int32(0)
            a0, a1, budget = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
            # Decode each pair once. Read the previous caps and publish to a
            # separate array so every row observes the same Jacobi iterate.
            if i < mixed:
                budget = cutlass.Float64(q.bound[i])
                for k in cutlass.range_constexpr(9):
                    a = cutlass.Float64(q.raw[k * q.stride + i])
                    if a < 0.0:
                        budget = cute.math.fma(-a, cutlass.Float64(1.0), budget, rounding=cute.math.RoundingMode.UP)
                j0, j1 = q.ids[2 * i], q.ids[2 * i + 1]
                a0, a1 = cutlass.Float64(q.soft[2 * i]), cutlass.Float64(q.soft[2 * i + 1])
            else:
                h = (i - mixed) % 4
                c = q.active[(i - mixed) // 4]
                edge = q.pairs[5 * c] != 0
                active = edge or h < 3
                left = h // 2 if edge else 0
                right = 2 + h % 2 if edge else min(h + 1, 3)
                j0, j1 = q.pairs[5 * c + 1 + left], q.pairs[5 * c + 1 + right]
                a0 = cutlass.Float64(-q.coeff[8 * c + 4 + left])
                a1 = cutlass.Float64(-q.coeff[8 * c + 4 + right])
                budget = cutlass.Float64(q.gamma) * q.coeff[8 * c + h]
            if active and (a0 == 0.0 or j0 < q.points) and (a1 == 0.0 or j1 < q.points):
                if a0 < 0.0:
                    budget = cute.math.fma(-a0, cutlass.Float64(q.caps[j0]), budget, rounding=cute.math.RoundingMode.UP)
                if a1 < 0.0:
                    budget = cute.math.fma(-a1, cutlass.Float64(q.caps[j1]), budget, rounding=cute.math.RoundingMode.UP)
                if i < mixed:
                    for k in cutlass.range_constexpr(9):
                        contract_term(upper, k, cutlass.Float64(q.raw[k * q.stride + i]), budget)
                contract_term(upper, 9 + j0, a0, budget)
                contract_term(upper, 9 + j1, a1, budget)


@cute.kernel
def joint_local_rows(d, original, upper, local, scale, budget):
    lane = cute.arch.thread_idx()[0]
    smem = SmemAllocator()
    info = smem.allocate_tensor(cutlass.Int32, cute.make_layout((3,)))
    if lane < 32:
        tightened = cutlass.Boolean(False)
        if lane < 9:
            tightened = upper[lane] < 1.0
        mask = cutlass.Uint32(cute.arch.vote_ballot_sync(tightened))
        if lane == 0:
            info[0], info[1] = d.rows[0], original[0]
            info[2] = d.rows[0] + cutlass.Int32(cute.arch.popc(mask))
            if info[2] > d.stride:
                cute.arch.atomic_or(d.status.iterator + 2, cutlass.Int32(1))
        cute.arch.sync_warp()
        if (mask & (cutlass.Uint32(1) << lane)) != 0 and info[2] <= d.stride and info[1] <= info[0]:
            r = info[0] + cutlass.Int32(cute.arch.popc(mask & ((cutlass.Uint32(1) << lane) - cutlass.Uint32(1))))
            d.bound[r] = upper[lane]
            for c in cutlass.range_constexpr(9):
                d.raw[c * d.stride + r] = cutlass.Float32(c == lane)
            d.soft[2 * r], d.soft[2 * r + 1] = 0.0, 0.0
            d.ids[2 * r], d.ids[2 * r + 1] = 0, 0
    cute.arch.sync_threads()
    if info[2] <= d.stride and info[1] <= info[0]:
        for r in cutlass.range(info[1] + lane, info[2], cute.arch.block_dim()[0]):
            norm, closing = cutlass.Float32(1e-30), cutlass.Float32(0.0)
            for c in cutlass.range_constexpr(9):
                a = d.raw[c * d.stride + r]
                norm, closing = max(norm, abs(a)), closing + max(0.0, a)
            for c in cutlass.range_constexpr(9):
                local[c * d.stride + r] = d.raw[c * d.stride + r] / norm
            scale[2 * r], scale[2 * r + 1], budget[r] = 1.0 / norm, closing, d.bound[r] / norm
        if lane == 0:
            d.rows[0] = info[2]


@cute.jit
def prepare_jacobi_box(q, original, upper, local, scale, budget, stream):
    tighten_scalar(q, upper).launch(grid=[32, 1, 1], block=[128, 1, 1], stream=stream)
    joint_local_rows(q, original, upper, local, scale, budget).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)


@cute.jit
def _float_up(value):
    result = cutlass.Float32(value)
    if cutlass.Float64(result) < value:
        result = nextafter(result, cutlass.Float32(float("inf")))
    return result


@cute.kernel
def tighten_final(rows: cute.Tensor, bases: cute.Tensor, matrix: cute.Tensor,
              rhs: cute.Tensor, previous: cute.Tensor, next_bound: cute.Tensor,
              leaders=None, select_leaders: cutlass.Constexpr = False):
    """Propagate bounds, using separate outward rounding for the admission screen."""
    m = rows[0]
    t, step = grid_stride()
    for i in cutlass.range(t, m, step):
        budget = rhs[i]
        positives, negatives = cutlass.Int32(0), cutlass.Int32(0)
        slot = cutlass.Int32(-1)
        for k in cutlass.range_constexpr(14):
            z = matrix[k * m + i]
            if z > 0.0:
                positives += 1
                slot = k
            if z < 0.0:
                negatives += 1
                j = column(bases, i, k)
                upper = cutlass.Float64(previous[j])
                if cutlass.const_expr(leaders is None):
                    budget = cute.math.fma(-z, upper, budget, rounding=cute.math.RoundingMode.UP)
                else:
                    term = cute.math.mul(-z, upper, rounding=cute.math.RoundingMode.UP)
                    budget = cute.math.add(budget, term, rounding=cute.math.RoundingMode.UP)
        if cutlass.const_expr(select_leaders):
            if positives == 1 and negatives <= 1 and rhs[i] >= 0.0 and cute.math.isfinite(budget):
                j = column(bases, i, slot)
                implied = _float_up(cute.math.div(budget, matrix[slot * m + i], rounding=cute.math.RoundingMode.UP))
                key = (cutlass.Uint64(implied.bitcast(cutlass.Uint32)) << 32) | cutlass.Uint64(i)
                cute.arch.atomic_min(leaders.iterator + j * leaders.stride[0], key)
        for k in cutlass.range_constexpr(14):
            z = matrix[k * m + i]
            if z > 0.0:
                j = column(bases, i, k)
                if cutlass.const_expr(leaders is None):
                    contract_term(next_bound, j, z, budget)
                elif budget >= 0.0:
                    product = cute.math.mul(z, cutlass.Float64(previous[j]), rounding=cute.math.RoundingMode.DOWN)
                    if product > budget:
                        cap = _float_up(cute.math.div(budget, z, rounding=cute.math.RoundingMode.UP))
                        if cap >= 0.0 and cap < previous[j]:
                            bits = max(cutlass.Float32(0.0), cap).bitcast(cutlass.Uint32)
                            ptr = cute.recast_ptr(next_bound.iterator + j * next_bound.stride[0], dtype=cutlass.Uint32)
                            cute.arch.atomic_min(ptr, bits)


@cute.kernel
def displacement_bounds(a, t, cache, ranges, delta, cap, ns, nb, upper, flip, packed, ratio_probe):
    # One warp per body. Reuse the point modes from endpoint selection and
    # accumulate in vertex order to preserve the original FP64 objective.
    thread = grid_stride()[0]
    n = 3 * ns + 7 * nb
    slot = thread - cute.ceil_div(3 * ns, 32) * 32
    body, mode = slot // 32, slot % 32
    if thread < 3 * ns or (slot >= 0 and body < nb and mode < 7):
        j = thread
        extent, price = cutlass.Float64(0.0), cutlass.Float64(1.0)
        if thread < 3 * ns:
            extent = abs(cutlass.Float64(delta[j]))
        else:
            j = 3 * ns + 7 * body + mode
            total = cutlass.Float64(0.0)
            for v in cutlass.range(ranges[body], ranges[body + 1]):
                squared = cutlass.Float64(0.0)
                for k in cutlass.range_constexpr(3):
                    chord = cutlass.Float64(t[12 * body + k]) - a[12 * body + k]
                    value = chord if mode == k else cutlass.Float64(0.0)
                    for m in cutlass.range_constexpr(4):
                        part = cache[12 * v + 4 * k + m]
                        chord += part
                        if mode == 3 + m:
                            value = part
                    squared += value * value
                    total += (cutlass.Int32(chord > 0.0) - cutlass.Int32(chord < 0.0)) * value
                extent = max(extent, cute.math.sqrt(squared))
            price = cutlass.Float64(0.0)
            if extent != 0.0:
                price = total / ((ranges[body + 1] - ranges[body]) * extent)
        if ratio_probe == 3:
            signed_price = price * (1000.0 * extent * cap[j])
            upper[j], packed[j], flip[j] = 1.0, 1.0, cutlass.Int32(signed_price < 0.0)
            packed[n + 9 + j] = cutlass.Float32(abs(signed_price))
        else:
            extent_cap = 1000.0 * extent * cap[j]
            upper[j] = extent_cap
            packed[j], flip[j], packed[n + 9 + j] = cutlass.Float32(extent_cap), cutlass.Int32(price < 0.0), cutlass.Float32(abs(price))


@cute.kernel
def displacement_rows(count, owner, a, b, upper, flip):
    rows = count[0]
    start, step = grid_stride()
    for r in cutlass.range(start, rows, step):
        shift = cutlass.Float64(0.0)
        for k in cutlass.range_constexpr(14):
            val = a[k * rows + r]
            if val != 0.0:
                j = column(owner, r, k)
                if flip[j] and upper[j] > 0.0:
                    shift += val
                a[k * rows + r] = val * (-1.0 if flip[j] else 1.0) / upper[j] if upper[j] > 0.0 else cutlass.Float64(0.0)
        b[r] -= shift


@cute.kernel
def restore_ratios(x, upper, flip, n):
    j = grid_stride()[0]
    if j < n:
        y = cutlass.Float64(cutlass.Float32(upper[j])) - x[j] if flip[j] else cutlass.Float64(x[j])
        x[j] = cutlass.Float32(min(1.0, max(0.0, y / upper[j])) if upper[j] > 0.0 else cutlass.Float64(0.0))


@cute.jit
def prepare_objective(a, t, cache, ranges, delta, cap, ns, nb, upper, flip, packed, count, owner, values, rhs, selection, stream):
    threads = (cute.ceil_div(3 * ns, 32) + nb) * 32
    displacement_bounds(a, t, cache, ranges, delta, cap, ns, nb, upper, flip, packed, selection).launch(
        grid=[cute.ceil_div(threads, 128), 1, 1], block=[128, 1, 1], stream=stream)
    displacement_rows(count, owner, values, rhs, upper, flip).launch(grid=[128, 1, 1], block=[128, 1, 1], stream=stream)


def bind_program(fn, *args, conditional=False, blocks=None, threads=128, cooperative=False):
    """Compile before graph capture. Keep every input view alive for replay."""
    import cuda.bindings.driver as cuda
    from vertex_lab.common import runtime as gpu

    def descriptor(x):
        if isinstance(x, gpu.Tensor):
            return x.view(-1).as_cute(0)
        if isinstance(x, tuple) and hasattr(x, '_fields'):
            return type(x)(*map(descriptor, x))
        return x

    inputs = tuple(map(descriptor, args))
    handle = (cutlass.Uint64(0),) if conditional else ()
    # A known grid can launch a kernel directly. Multi-kernel programs supply their own grid.
    entry = fn
    if blocks is not None:
        @cute.jit
        def entry(*values):
            fn(*values[:-1]).launch(grid=[blocks, 1, 1], block=[threads, 1, 1],
                                    cooperative=cooperative, stream=values[-1])

    program = cute.compile(entry, *inputs, *handle, cuda.CUstream(0), options="--opt-level 2")
    # CuTe strips compile-time parameters from the executable signature.
    import inspect
    parameters = inspect.signature(fn).parameters
    inputs = tuple(arg for name, arg in zip(parameters, inputs)
                   if parameters[name].annotation not in (cutlass.Constexpr, "cutlass.Constexpr"))

    def launch(*handles):
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        program(*inputs, *(cutlass.Uint64(h) for h in handles), stream)

    launch.buffers = args
    return launch


def bind_local_rows(j, original, upper, header, gamma):
    from vertex_lab.common.fields import Field

    c = j.candidates
    stride, ns = cutlass.Int32(j.Raw.shape[-1]), cutlass.Int32(j.soft_count)
    pairs = c.I.view(-1)[int(header[Field.dat_candidates]):]
    q = JacobiRows(j.integration.status, j.Raw, j.Soft, j.Bound, j.iteration.Caps,
                   c.Coefficients, j.SoftId, pairs, c.Active, stride, ns, j.Rows,
                   c.ActiveCount, cutlass.Float32(float(gamma)))
    return (bind_program(add_joints, q, j.rigid.anchor, j.rigid.trial, j.local_frames,
                         j.local_parents, blocks=9, threads=32),
            bind_program(prepare_jacobi_box, q, original, upper, j.Local, j.Scale, j.Budget))
