"""Cosserat section projection and block cyclic reduction for resident PCG."""

import cutlass
from cutlass import cute

from enjade.common.grid_sync import _grid_sync
from enjade.solver.pcg_vectors import reduce as _reduce


@cute.jit
def _normalize(v, work, base, status, lane):
    # One column per lane: diagonal, left, right, RHS, identity. Partial
    # pivoting solves for both neighbour blocks, the RHS and the inverse.
    scalar = work.element_type
    valid = cutlass.Boolean(True)
    if lane >= 19:
        for j in cutlass.range_constexpr(6):
            v[j] = scalar(cutlass.Int32(lane == 19 + j))
    for k in cutlass.range_constexpr(6):
        largest = abs(v[k])
        winner = cutlass.Int32(k)
        for j in cutlass.range_constexpr(k + 1, 6):
            if abs(v[j]) > largest:
                largest = abs(v[j])
                winner = cutlass.Int32(j)
        p = cute.arch.shuffle_sync(winner, k)
        old = v[k]
        for j in cutlass.range_constexpr(k + 1, 6):
            if p == j:
                v[k] = v[j]
                v[j] = old
        pivot = cute.arch.shuffle_sync(v[k], k)
        if pivot == 0 or not cute.math.isfinite(pivot):
            if lane == 0:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(2))
            valid = cutlass.Boolean(False)
            pivot = scalar(1)
        v[k] = v[k] / pivot
        for j in cutlass.range_constexpr(6):
            if cutlass.const_expr(j != k):
                v[j] -= cute.arch.shuffle_sync(v[j], k) * v[k]
    if valid and lane >= 6 and lane < 25:
        for j in cutlass.range_constexpr(6):
            work[base + 19 * j + lane - 6] = v[j]


@cute.jit
def _eliminate(work, status, n, i, lane, src, dst, stride):
    scalar = work.element_type
    v = cute.make_rmem_tensor(cute.make_layout((6,)), scalar)
    base = src + 114 * i
    for j in cutlass.range_constexpr(6):
        v[j] = scalar(cutlass.Int32(lane == j))
        if lane == 18:
            v[j] = work[base + 19 * j + 12]
    for side in cutlass.range_constexpr(2):
        other = i + (2 * side - 1) * stride
        if other >= 0 and other < n:
            col = cutlass.Int32(-1)
            if lane < 6:
                col = 6 * (1 - side) + lane
            elif lane // 6 == 1 + side:
                col = lane - 6
            elif lane == 18:
                col = cutlass.Int32(12)
            for k in cutlass.range_constexpr(6):
                b = scalar(0)
                if col >= 0:
                    b = work[src + 114 * other + 19 * k + col]
                for j in cutlass.range_constexpr(6):
                    v[j] -= work[base + 19 * j + 6 * side + k] * b
    _normalize(v, work, dst + 114 * i, status, lane)


@cute.jit
def factor(a, warp, warps, free: cutlass.Constexpr = False):
    lane = cute.arch.thread_idx()[0] % 32
    scalar = a.work.element_type
    for i in range(warp, a.sections, warps):
        col = cute.make_rmem_tensor(cute.make_layout((6,)), scalar)
        col.fill(0)
        if lane < 19:
            for j in cutlass.range_constexpr(6):
                col[j] = scalar(a.matrix[121 * i + 19 * j + lane])
                if cutlass.const_expr(not free):
                    if lane == 18:
                        col[j] = scalar(a.r[3 * (a.layout[0] + i * a.k) + j])
        _normalize(col, a.work, 114 * i, a.rod_status, lane)


@cute.jit
def eliminate(a, src, dst, stride):
    tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    for i in range(tid // 32, a.sections, a.workers * 4):
        _eliminate(a.work, a.rod_status, a.sections, i, tid % 32, src, dst, stride)


@cute.jit
def solve_levels(a):
    src = cutlass.Int32(0)
    dst = a.sections * 114
    stride = cutlass.Int32(1)
    # Zero neighbour blocks at strand ends remain zero at every level.
    while stride < a.longest:
        eliminate(a, src, dst, stride)
        _grid_sync()
        prev = src
        src = dst
        dst = src + a.sections * 114 if a.cached != 0 else prev
        stride *= 2
    return src


@cute.jit
def publish_chain(a, src, step, budget):
    tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    rho = cutlass.Float32(0)
    projected = cutlass.Float32(0)
    for i in range(tid, a.sections, a.workers * 128):
        base = 3 * (a.layout[0] + i * a.k)
        for j in cutlass.range_constexpr(6):
            z = cutlass.Float32(a.work[src + 114 * i + 19 * j + 12])
            if step == 0 and a.forward == 0:
                a.p[base + j] = z
            else:
                a.z[base + j] = z
            if a.forward != 0:
                projected += z * a.image[base + j]
            rho += z * a.r[base + j]
    if a.forward != 0:
        _reduce(projected, a.stats, 5 + budget + step)
    _reduce(rho, a.sum, 2 * step)


@cute.jit
def _apply_row(a, b, tid, level):
    result = a.work.element_type(0)
    row = 114 * level * a.sections + 19 * tid
    for k in cutlass.range_constexpr(6):
        result += a.work[row + 13 + k] * b[6 * (tid // 6) + k]
    return result


@cute.jit
def apply_short(a, step, budget, b):
    # Reuse the inverse blocks from the first application of this sweep.
    # Two shared banks hold 128 six-vectors each, independent of CTA size.
    thread = cute.arch.thread_idx()[0]
    for tid in range(thread, 6 * a.sections, 128):
        base = 3 * (a.layout[0] + (tid // 6) * a.k)
        b[tid] = a.work.element_type(a.r[base + tid % 6])
    cute.arch.sync_threads()
    for tid in range(thread, 6 * a.sections, 128):
        b[768 + tid] = _apply_row(a, b, tid, 0)
    level = cutlass.Int32(0)
    stride = cutlass.Int32(1)
    while stride < a.longest:
        cute.arch.sync_threads()
        for tid in range(thread, 6 * a.sections, 128):
            i = tid // 6
            row = 114 * level * a.sections + 19 * tid
            y = b[768 + tid]
            for k in cutlass.range_constexpr(6):
                if i >= stride:
                    y -= a.work[row + k] * b[768 + 6 * (i - stride) + k]
                if i + stride < a.sections:
                    y -= a.work[row + 6 + k] * b[768 + 6 * (i + stride) + k]
            b[tid] = y
        cute.arch.sync_threads()
        level += 1
        for tid in range(thread, 6 * a.sections, 128):
            b[768 + tid] = _apply_row(a, b, tid, level)
        stride *= 2
    # Preserve the original one warp reduction per 32 components.
    for first in range(0, 6 * a.sections, 128):
        rho = cutlass.Float32(0)
        projected = cutlass.Float32(0)
        tid = thread + first
        if tid < 6 * a.sections:
            idx = 3 * (a.layout[0] + (tid // 6) * a.k) + tid % 6
            z = cutlass.Float32(b[768 + tid])
            a.z[idx] = z
            if a.forward != 0:
                projected = z * a.image[idx]
            rho = z * a.r[idx]
        if a.forward != 0:
            _reduce(projected, a.stats, 5 + budget + step)
        _reduce(rho, a.sum, 2 * step)


@cute.jit
def lift(a, final: cutlass.Constexpr):
    # A warp owns a section. Read all six increments before overwriting
    # the first two marker triples with contact-space vectors.
    tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    lane = tid % 32
    vector = a.solution if cutlass.const_expr(final) else a.p
    for i in range(tid // 32, a.sections, a.workers * 4):
        base = 3 * (a.layout[0] + i * a.k)
        dx = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float64)
        for j in cutlass.range_constexpr(6):
            dx[j] = cutlass.Float64(vector[base + j])
            if cutlass.const_expr(not final):
                if lane == 0:
                    a.matrix[121 * i + 115 + j] = dx[j]
        cute.arch.sync_warp()
        for j in range(lane, a.k, 32):
            arm = 3 * (i * a.k + j)
            for k in cutlass.range_constexpr(3):
                u, v = (k + 1) % 3, (k + 2) % 3
                dw = dx[3 + u] * a.lever[arm + v] - dx[3 + v] * a.lever[arm + u]
                vector[base + 3 * j + k] = cutlass.Float32(dx[k] + dw)


@cute.jit
def _section_sum(x):
    for level in cutlass.range_constexpr(5):
        x += cute.arch.shuffle_sync_bfly(x, 16 >> level)
    return x


@cute.jit
def pull(a, step):
    # Each lane contributes one column of K and one or more markers.
    # Remove marker inertia because K already includes section inertia.
    tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    lane = tid % 32
    for i in range(tid // 32, a.sections, a.workers * 4):
        row = 121 * i
        mass = a.matrix[row + 114]
        base = 3 * (a.layout[0] + i * a.k)
        other = i
        if lane >= 6:
            other = i - 1 if lane < 12 else i + 1
        direction = cutlass.Float64(0)
        if lane < 18 and other >= 0 and other < a.sections:
            direction = a.matrix[121 * other + 115 + lane % 6]
        energy = cutlass.Float64(0)
        load = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float64)
        load.fill(0)
        for j in range(lane, a.k, 32):
            arm = 3 * (i * a.k + j)
            f = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
            for k in cutlass.range_constexpr(3):
                pos = base + 3 * j + k
                f[k] = cutlass.Float64(a.ap[pos]) - cutlass.Float64(a.p[pos]) * mass
                if j < 2:
                    a.p[pos] = cutlass.Float32(a.matrix[row + 115 + 3 * j + k])
                else:
                    a.p[pos] = 0.0
                    a.ap[pos] = 0.0
            for k in cutlass.range_constexpr(3):
                u, v = (k + 1) % 3, (k + 2) % 3
                load[k] += f[k]
                load[3 + k] += a.lever[arm + u] * f[v] - a.lever[arm + v] * f[u]
        cute.arch.sync_warp()
        for j in cutlass.range_constexpr(6):
            value = cutlass.Float64(0)
            if lane < 18:
                value = a.matrix[row + 19 * j + lane] * direction
            h = _section_sum(value)
            force = _section_sum(load[j])
            if lane == j:
                if mass != 0:
                    energy = direction * (h + force)
                    a.ap[base + j] = cutlass.Float32(h + force)
                else:
                    a.ap[base + j] = 0.0
        _reduce(cutlass.Float32(energy), a.sum, 2 * step + 1)
