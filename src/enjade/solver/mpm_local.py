"""Hybrid DAT selection, projection and relaxation on independent MPM chords."""

import cutlass
from cutlass import cute

from enjade.aot.backend import set_conditional
from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.math import dot
from enjade.common.views import local_arrays, view


@cute.extern(name="__nv_double2float_rd", overloaded=False)
def _down(x: cutlass.Float64) -> cutlass.Float32:
    ...


@cute.jit
def _cap(a, col):
    result = cutlass.Float32(1)
    if col >= a.first:
        i = col + (a.last - a.first)
        if i < a.soft:
            result = a.caps[i]
        else:
            result = a.group_cap[i - a.soft]
    return result


@cute.jit
def _groups(a, tid, step):
    lane = tid % 32
    for group in range(tid // 32, a.groups, step // 32):
        bound, cost = cutlass.Float32(1), cutlass.Float32(0)
        for k in range(a.offsets[group], a.offsets[group + 1]):
            b = a.members[k]
            bound = min(bound, a.caps[a.vertices + b])
            if a.terminal != 0:
                begin, end = a.ranges[b], a.ranges[b + 1]
                length = cutlass.Float32(0)
                for v in range(begin + lane, end, 32):
                    length += a.coverage[5 * (a.soft + v) + 4]
                if end > begin:
                    cost += length / cutlass.Float32(end - begin)
        if a.terminal != 0:
            for level in cutlass.range_constexpr(5):
                cost += cute.arch.shuffle_sync_down(cost, 16 >> level)
        if lane == 0:
            a.group_cap[group] = bound
            if a.terminal != 0:
                i = a.n - a.groups + group
                a.packed[i] = 1.0
                a.packed[a.n + 9 + i] = 1000.0 * cost * bound


@cute.jit
def _publish(a, i, x):
    if cute.size(a.packed) == 0:
        a.factor[i] = 1.0
        if i < a.first or i >= a.last:
            for b in cutlass.range_constexpr(3):
                a.delta[3 * i + b] *= x
    else:
        v = i if i < a.first else i + a.last - a.first
        fraction = x * _cap(a, i)
        if v < a.soft:
            for b in cutlass.range_constexpr(3):
                a.delta[3 * v + b] *= fraction
            a.factor[v] = 1.0
        else:
            group = v - a.soft
            for k in range(a.offsets[group], a.offsets[group + 1]):
                a.body_factor[a.members[k]] = fraction


@cute.jit
def _cover(a, i):
    # Bound every partial chord by a single segment parameter and a box
    # of residuals. The same bound covers diagonal BVH projections.
    pos, neg, above, below, extent = local_arrays(5)
    pos.fill(0.0)
    neg.fill(0.0)
    above.fill(0.0)
    below.fill(0.0)
    chord = view(a.delta, (3,), offset=3 * (a.first + i))
    total = cutlass.Float32(0)
    for k in cutlass.range_constexpr(4):
        node = a.mapped[4 * i + k]
        if node >= 0:
            w = a.weights[4 * i + k]
            total += w
            for j in cutlass.range_constexpr(3):
                d = a.delta[3 * node + j] * w
                pos[j] += max(0.0, d)
                neg[j] += max(0.0, -d)
                r = d - w * chord[j]
                above[j] += max(0.0, r)
                below[j] += max(0.0, -r)
    extra = cutlass.Float32(0)
    for j in cutlass.range_constexpr(3):
        overshoot = max(0.0, total - 1.0) * abs(chord[j])
        extra = max(extra, max(above[j], below[j]) + overshoot)
        extent[j] = max(pos[j], neg[j])
    radius = cute.math.sqrt(dot(extent, extent))
    a.radius[i] = radius * (1.0 + 2e-6)
    bend = max(extra + 2e-6 * radius, a.slack / 8.0)
    a.coverage[5 * (a.first + i) + 3] = 8.0 * bend
    a.coverage[5 * (a.first + i) + 4] = max(a.radius[i], cute.math.sqrt(dot(chord, chord)) + 1.732051 * bend)


@cute.jit
def _insert(ids, values, size, col, x):
    # Each of two endpoints contributes at most four grid terms.
    # Merge equal columns in ascending order before screening the row.
    if x != 0.0:
        p = cutlass.Int32(0)
        while p < size and ids[p] < col:
            p += 1
        if p < size and ids[p] == col:
            values[p] += x
        else:
            j = size
            while j > p:
                ids[j] = ids[j - 1]
                values[j] = values[j - 1]
                j -= 1
            ids[p] = col
            values[p] = x
            size += 1
    return size


@cute.jit
def _endpoint(a, ids, values, size, i, normal, sign, direction):
    mixed = cute.size(a.packed) > 0
    if i >= a.first and i < a.last:
        for j in cutlass.range_constexpr(4):
            at = 4 * (i - a.first) + j
            node = a.mapped[at]
            if node >= 0:
                d = cutlass.Float64(0)
                for k in cutlass.range_constexpr(3):
                    d += cutlass.Float64(normal[k]) * cutlass.Float64(a.delta[3 * node + k])
                col = node if mixed else 3 * node
                size = _insert(ids, values, size, col, sign * cutlass.Float64(a.weights[at]) * d)
    elif mixed:
        vertex = i
        if i >= a.soft:
            vertex = a.soft + a.group_of[a.owners[i]]
        col = vertex - (a.last - a.first)
        if col < a.first or col >= a.n:
            cute.arch.atomic_or(a.status.iterator + 2, cutlass.Int32(32))
        else:
            x = -cutlass.Float64(direction) * cutlass.Float64(_cap(a, col))
            size = _insert(ids, values, size, col, x)
    else:
        scalar = cutlass.Boolean(True)
        if a.terminal != 0:
            scalar = a.cloth[i] != 0
        for k in cutlass.range_constexpr(3):
            col = 3 * i + (0 if scalar else k)
            x = sign * cutlass.Float64(normal[k]) * cutlass.Float64(a.delta[3 * i + k])
            size = _insert(ids, values, size, col, x)
    return size


@cute.jit
def _rotating(a, pair, normal, direction):
    point = pair[1]
    valid = cute.size(a.motion) > 0 and point >= a.first and point < a.last
    for i in cutlass.range_constexpr(2, 5):
        valid = valid and pair[i] >= a.soft and pair[i] < a.vertices
    body = cutlass.Int32(-1)
    if valid:
        body = a.owners[pair[2]]
        valid = body >= 0 and a.owners[pair[3]] == body and a.owners[pair[4]] == body
    relative = cutlass.Float32(0)
    if valid:
        t = view(a.motion, (3,), offset=6 * body)
        w = view(a.motion, (3,), offset=6 * body + 3)
        valid = w[0] != 0.0 or w[1] != 0.0 or w[2] != 0.0
        if valid:
            arm, h, curvature = local_arrays(3, (3,), cutlass.Float64)
            theta2, ht, kr = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
            n2, u2, t2, closing = cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0), cutlass.Float64(0)
            for j in cutlass.range_constexpr(3):
                arm[j] = cutlass.Float64(a.positions[3 * point + j]) - cutlass.Float64(a.anchor[7 * body + j])
            for j in cutlass.range_constexpr(3):
                k, l = (j + 1) % 3, (j + 2) % 3
                r = cutlass.Float64(w[k]) * arm[l] - cutlass.Float64(w[l]) * arm[k]
                h[j] = (cutlass.Float64(w[k]) * cutlass.Float64(normal[l])
                        - cutlass.Float64(w[l]) * cutlass.Float64(normal[k]))
                theta2 += cutlass.Float64(w[j]) * cutlass.Float64(w[j])
                ht += h[j] * cutlass.Float64(t[j])
                kr -= h[j] * r
                n2 += h[j] * h[j]
                u2 += r * r
                t2 += cutlass.Float64(t[j]) * cutlass.Float64(t[j])
                closing += cutlass.Float64(normal[j]) * (cutlass.Float64(t[j]) + r)
            radius = cutlass.Float64(a.radius[point - a.first])
            error = cute.math.sqrt(n2) * (0.5 * cute.math.sqrt(u2) + cute.math.sqrt(t2) + radius)
            # Transport the separating normal in the body frame. Bound
            # translation to second order and the nodal box to third.
            if theta2 < 1.0:
                for j in cutlass.range_constexpr(3):
                    k, l = (j + 1) % 3, (j + 2) % 3
                    curvature[j] = cutlass.Float64(w[k]) * h[l] - cutlass.Float64(w[l]) * h[k]
                loss = max(cutlass.Float64(0), ht - 0.5 * kr)
                for i in cutlass.range_constexpr(4):
                    at = 4 * (point - a.first) + i
                    node = a.mapped[at]
                    if node >= 0:
                        hv, kv = cutlass.Float64(0), cutlass.Float64(0)
                        for j in cutlass.range_constexpr(3):
                            hv += h[j] * cutlass.Float64(a.delta[3 * node + j])
                            kv += curvature[j] * cutlass.Float64(a.delta[3 * node + j])
                        loss += cutlass.Float64(a.weights[at]) * max(cutlass.Float64(0), max(-hv, -hv - 0.5 * kv))
                theta = cute.math.sqrt(theta2)
                loss += cute.math.sqrt(n2) * theta * (
                    (cute.math.sqrt(u2) + theta * radius) / 6.0 + 0.5 * cute.math.sqrt(t2)
                )
                error = min(error, loss)
            relative = cutlass.Float32(_down(-closing - error))
            valid = cute.math.isfinite(relative) and relative > min(direction[1], min(direction[2], direction[3]))
    return valid, relative


@cute.jit
def _row(a, i, count, code, pack: cutlass.Constexpr):
    p, h = code // 4, code % 4
    pair = view(a.pairs, (5,), offset=5 * p)
    edge = pair[0] != 0
    if edge or h != 3:
        left = h // 2 if edge else 0
        right = 2 + h % 2 if edge else 1 + h
        l, r = pair[1 + left], pair[1 + right]
        vertices = a.vertices if cute.size(a.packed) > 0 else a.n
        normal = view(a.normal, (3,), offset=a.stride * p)
        direction = view(a.coeff, (4,), offset=8 * p + 4)
        limit = cutlass.Float64(a.gamma) * cutlass.Float64(a.coeff[8 * p + h])
        right_projection = direction[right]
        valid = (l >= 0 and l < vertices and r >= 0 and r < vertices
                 and cute.math.isfinite(limit) and cute.math.isfinite(right_projection)
                 and cute.math.isfinite(direction[left]))
        if not valid:
            cute.arch.atomic_or(a.status.iterator + 2, cutlass.Int32(32))
        else:
            if not edge and a.groups != 0:
                rotate, relative = _rotating(a, pair, normal, direction)
                if rotate:
                    valid = h == 0
                    right_projection = relative
                    gap = min(a.coeff[8 * p], min(a.coeff[8 * p + 1], a.coeff[8 * p + 2]))
                    limit = cutlass.Float64(a.gamma) * cutlass.Float64(gap)
            if cutlass.const_expr(not pack):
                if valid and cute.size(a.packed) > 0 and limit > 0.0:
                    norm2 = cutlass.Float64(0)
                    for k in cutlass.range_constexpr(3):
                        norm2 += cutlass.Float64(normal[k]) * cutlass.Float64(normal[k])
                    norm, bound = cute.math.sqrt(norm2), cutlass.Float64(0)
                    for j in cutlass.range_constexpr(2):
                        v = l if cutlass.const_expr(j == 0) else r
                        proj = direction[left] if cutlass.const_expr(j == 0) else right_projection
                        if v >= a.first and v < a.last:
                            bound += norm * cutlass.Float64(a.radius[v - a.first])
                        elif proj < 0.0:
                            bound -= cutlass.Float64(proj)
                    if bound < limit - 1e-14 and cute.math.isfinite(bound) and cute.math.isfinite(limit):
                        valid = cutlass.Boolean(False)
            if valid:
                ids, = local_arrays(1, (8,), cutlass.Int32)
                values, = local_arrays(1, (8,), cutlass.Float64)
                ids.fill(0)
                values.fill(0.0)
                size = _endpoint(a, ids, values, cutlass.Int32(0), l, normal, cutlass.Float64(-1), direction[left])
                size = _endpoint(a, ids, values, size, r, normal, cutlass.Float64(1), right_projection)
                top, scale = cutlass.Float64(0), abs(limit)
                for j in range(size):
                    top += max(cutlass.Float64(0), values[j])
                    scale = max(scale, abs(values[j]))
                    if not cute.math.isfinite(values[j]):
                        cute.arch.atomic_or(a.status.iterator + 2, cutlass.Int32(32))
                if not cute.math.isfinite(limit):
                    cute.arch.atomic_or(a.status.iterator + 2, cutlass.Int32(32))
                else:
                    if cutlass.const_expr(not pack):
                        if top >= limit - 1e-14 and (top > 0.0 or limit < 0.0):
                            idx = cute.arch.atomic_add(a.count.iterator, cutlass.Int32(1))
                            a.ids[idx] = code
                    else:
                        at = 2 * count + 14 * i
                        a.cols[2 * i] = ~at
                        a.cols[2 * i + 1] = ~(at + 7)
                        inv = 1.0 / scale if scale > 0.0 else cutlass.Float64(1)
                        for j in cutlass.range_constexpr(14):
                            col, value = cutlass.Int32(1), cutlass.Float64(0)
                            if cutlass.const_expr(j < 8):
                                if j < size:
                                    col, value = ids[j], values[j] * inv
                            a.cols[at + j] = col
                            a.values[j * count + i] = value
                        a.bounds[i] = limit * inv


@cute.jit
def _expand(a, tid, step, pack: cutlass.Constexpr):
    live = a.live[0]
    if live < 0 or live > a.capacity:
        if tid == 0:
            cute.arch.atomic_or(a.status.iterator + 2, cutlass.Int32(32))
    else:
        count = a.count[0] if cutlass.const_expr(pack) else 4 * live
        for i in range(tid, count, step):
            code = a.ids[i] if cutlass.const_expr(pack) else i
            _row(a, i, count, code, pack)


@cute.jit
def _relax(a, tid, step, x, output):
    count = a.count[0]
    divisor = 1 if cute.size(a.packed) > 0 else 3
    next_bits = cute.recast_ptr(output.iterator, dtype=cutlass.Uint32)
    for i in range(tid, count, step):
        pos, budget = cutlass.Float64(0), a.bounds[i]
        for k in range(8):
            c = a.values[k * count + i]
            if c > 0.0:
                pos += c
            elif c < 0.0:
                budget -= c * cutlass.Float64(x[a.cols[2 * count + 14 * i + k] // divisor])
        if pos > budget and pos > 0.0:
            cap = cutlass.Float32(_down(max(cutlass.Float64(0), budget) / pos))
            for k in range(8):
                if a.values[k * count + i] > 0.0:
                    col = a.cols[2 * count + 14 * i + k] // divisor
                    cute.arch.atomic_min(next_bits + col, cap.bitcast(cutlass.Uint32))


@cute.jit
def _patch(a, tid, step):
    # The same two buffers ping-pong in shared memory for every sweep.
    if a.count[0] == 0:
        for i in range(tid, a.n, step):
            _publish(a, i, 1.0)
    else:
        scratch = cute.arch.get_dyn_smem(cutlass.Float32)
        layout = cute.make_layout((a.n,))
        x = cute.make_tensor(scratch, layout)
        for i in range(tid, a.n, step):
            x[i] = 0.0
        for j in range(a.passes):
            src = cute.make_tensor(scratch + (j % 2) * a.n, layout)
            dst = cute.make_tensor(scratch + ((j + 1) % 2) * a.n, layout)
            for i in range(tid, a.n, step):
                dst[i] = 1.0
            cute.arch.sync_threads()
            _relax(a, tid, step, src, dst)
            cute.arch.sync_threads()
        result = cute.make_tensor(scratch + (a.passes % 2) * a.n, layout)
        for i in range(tid, a.n, step):
            _publish(a, i, result[i])


@cute.kernel
def _local(stage: cutlass.Constexpr, workers: cutlass.Int32,
              first: cutlass.Int32, last: cutlass.Int32, n: cutlass.Int32, capacity: cutlass.Int32,
              stride: cutlass.Int32, gamma: cutlass.Float32, mapped: cute.Tensor,
              weights: cute.Tensor, coverage: cute.Tensor, delta: cute.Tensor,
              pairs: cute.Tensor, live: cute.Tensor, normal: cute.Tensor,
              coeff: cute.Tensor, cloth: cute.Tensor, status: cute.Tensor,
              ids: cute.Tensor, count: cute.Tensor, cols: cute.Tensor,
              values: cute.Tensor, bounds: cute.Tensor, unit: cute.Tensor,
              result: cute.Tensor, factor: cute.Tensor, soft: cutlass.Int32,
              vertices: cutlass.Int32, groups: cutlass.Int32, owners: cute.Tensor,
              caps: cute.Tensor, body_factor: cute.Tensor, packed: cute.Tensor,
              group_of: cute.Tensor, offsets: cute.Tensor, members: cute.Tensor,
              ranges: cute.Tensor, group_cap: cute.Tensor, positions: cute.Tensor,
              anchor: cute.Tensor, motion: cute.Tensor, radius: cute.Tensor,
              slack: cutlass.Float32, passes: cutlass.Int32, terminal: cutlass.Int32):
    a = local.arguments(
        stage, workers, first, last, n, capacity, stride, gamma, mapped, weights, coverage, delta, pairs, live,
        normal, coeff, cloth, status, ids, count, cols, values, bounds, unit, result, factor,
        soft, vertices, groups, owners, caps, body_factor, packed, group_of, offsets,
        members, ranges, group_cap, positions, anchor, motion, radius, slack, passes,
        terminal, None,
    )
    tid = cute.arch.block_idx()[0] * cute.arch.block_dim()[0] + cute.arch.thread_idx()[0]
    step = workers * cute.arch.block_dim()[0]
    if cutlass.const_expr(stage == 0):
        for v in range(soft + tid, vertices, step):
            for k in cutlass.range_constexpr(3):
                delta[3 * v + k] = coverage[5 * v + k]
        for i in range(tid, last - first, step):
            _cover(a, i)
    elif cutlass.const_expr(stage == 1):
        _groups(a, tid, step)
    elif cutlass.const_expr(stage == 2):
        for i in range(tid, n - groups, step):
            v = i if i < first else i + last - first
            cost = abs(delta[3 * v]) + abs(delta[3 * v + 1]) + abs(delta[3 * v + 2])
            packed[i] = 1.0
            packed[n + 9 + i] = 1000.0 * cost * _cap(a, i)
    elif cutlass.const_expr(stage in (3, 6)):
        if tid == 0:
            count[0] = 0
        cute.arch.sync_threads()
        _expand(a, tid, step, False)
        cute.arch.sync_threads()
        if count[0] != 0:
            _expand(a, tid, step, True)
        if cutlass.const_expr(stage == 6):
            cute.arch.sync_threads()
            _patch(a, tid, step)
    elif cutlass.const_expr(stage in (4, 5)):
        _expand(a, tid, step, stage == 5)
    elif cutlass.const_expr(stage == 7):
        _patch(a, tid, step)
    elif cutlass.const_expr(stage == 8):
        _relax(a, tid, step, unit, result)
    elif cutlass.const_expr(stage == 9):
        for i in range(tid, n, step):
            fraction = 1.0 if terminal != 0 and count[0] == 0 else unit[i]
            _publish(a, i, fraction)
    elif cutlass.const_expr(stage == 10):
        for i in range(tid, last - first, step):
            out, = local_arrays(1)
            out.fill(0.0)
            for k in cutlass.range_constexpr(4):
                at = 4 * i + k
                node = mapped[at]
                if node >= 0:
                    for j in cutlass.range_constexpr(3):
                        out[j] += weights[at] * delta[3 * node + j]
            for j in cutlass.range_constexpr(3):
                delta[3 * (first + i) + j] = out[j]
            if cute.size(packed) > 0:
                factor[first + i] = 1.0
    else:
        for i in range(tid, n, step):
            unit[i] = cutlass.Float32(terminal)


@variants(*((i,) for i in range(12)))
@kernel_launcher(_local)
@cute.jit
def local(*args):
    a = local.arguments(*args)
    threads = 256 if cutlass.const_expr(a.stage in (3, 6, 7)) else 128
    shared = 8 * a.n if cutlass.const_expr(a.stage in (6, 7)) else 0
    _local(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(threads, 1, 1), smem=shared, stream=a.stream)


@cute.kernel
def _has_rows(count: cute.Tensor, handle: cutlass.Uint64):
    set_conditional(handle, cutlass.Uint32(count[0] != 0))


@variants(())
@kernel_launcher(_has_rows)
@cute.jit
def has_rows(*args):
    _has_rows(*args[:-1]).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=args[-1])


def aot_exports():
    return kernel_exports("solver_mpm_local", local, has_rows)


def aot_arguments(function, choices):
    i = {"mapped", "pairs", "live", "cloth", "status", "ids", "count", "cols", "owners", "group_of",
         "offsets", "members", "ranges"}
    d = {"values", "bounds"}
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in i else "d" if name in d else "f",
    ))
