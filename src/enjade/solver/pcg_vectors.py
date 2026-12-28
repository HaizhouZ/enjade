"""Vector updates and packed mesh rows for cooperative matrix-free PCG."""

import cutlass
from cutlass import cute

from enjade.common.fields import Field
from enjade.common.math import cofactor, dot, packed_read
from enjade.common.views import local_arrays


@cute.jit
def prepare_soft(a, i, width: cutlass.Constexpr):
    # The right half accumulates the tangent. Grid-only inertia overwrites
    # it each sweep, while mixed assembly expects the buffer cleared.
    vertex = i if i < a.layout[0] else a.cap + a.embedded + i - a.layout[0]
    free = (a.ints[a.ints[Field.particle_flags] + vertex] & 1) != 0
    h = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    for j in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            h[j, k] = a.inv[width * (3 * i + j) + 3 + k]
    det = (h[0, 0] * cofactor(h, 0, 0) + h[0, 1] * cofactor(h, 0, 1)
           + h[0, 2] * cofactor(h, 0, 2))
    for j in cutlass.range_constexpr(3):
        if not free:
            a.rhs[3 * i + j] = 0.0
        for k in cutlass.range_constexpr(3):
            value = cofactor(h, k, j) / det if free and det > 0.0 else 0.0
            a.inv[width * (3 * i + j) + k] = value
            if a.grid_only == 0:
                a.inv[width * (3 * i + j) + 3 + k] = 0.0
            if not cute.math.isfinite(value):
                cute.arch.atomic_or(a.diagnostic.iterator, cutlass.Int32(1))


@cute.jit
def reduce(value, out, index):
    for level in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_down(value, 16 >> level)
    if cute.arch.thread_idx()[0] % 32 == 0 and value != 0.0:
        cute.arch.atomic_add(out.iterator + index, value)


@cute.jit
def rhs(a, i, k, has_rod: cutlass.Constexpr):
    value = cutlass.Float32(0)
    if cutlass.const_expr(has_rod):
        offset = i - a.layout[0]
        if offset >= 0 and offset < a.sections * a.k:
            # Only the first two marker triples carry section coordinates.
            slot = offset % a.k
            if slot < 2:
                value = cutlass.Float32(a.matrix[121 * (offset // a.k) + 19 * (3 * slot + k) + 18])
        else:
            value = a.rhs[3 * i + k]
    else:
        value = a.rhs[3 * i + k]
    return value


@cute.jit
def seed(a, has_rod: cutlass.Constexpr):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    value = cutlass.Float32(0)
    for i in range(tid, a.layout[2], 128 * a.workers):
        for k in cutlass.range_constexpr(3):
            h = a.history[3 * i + k]
            a.p[3 * i + k] = h
            a.ap[3 * i + k] = 0.0
            value += h * rhs(a, i, k, has_rod)
    reduce(value, a.stats, 1)


@cute.jit
def update(a, iter, budget, init: cutlass.Constexpr, width: cutlass.Constexpr,
           is_mpm: cutlass.Constexpr, has_rod: cutlass.Constexpr, first_block, block_count):
    tid = (cute.arch.block_idx()[0] - first_block) * 128 + cute.arch.thread_idx()[0]
    soft, end = a.layout[1], a.layout[2]
    # Shift the whole worker group together even for unaligned grid prefixes.
    if cutlass.const_expr(has_rod):
        if a.split > 0 and first_block == 0:
            tid += a.layout[0]
            end = a.layout[0] + a.sections * a.k
    step = 0 if cutlass.const_expr(init) else iter + 1
    alpha = cutlass.Float32(0)
    if cutlass.const_expr(init):
        if a.forward != 0:
            denom = a.sum[2 * budget + 1]
            if denom > 0.0:
                alpha = a.stats[1] / denom
    else:
        denom = a.sum[2 * iter + 1]
        if denom > 0.0:
            alpha = a.sum[2 * iter] / denom

    rho, norm = cutlass.Float32(0), cutlass.Float32(0)
    initial, projected = cutlass.Float32(0), cutlass.Float32(0)
    for i in range(tid, end, 128 * block_count):
        # A single thread owns both halves of a rigid inverse block.
        owned = i < soft or (i - soft) % (width // 3) == 0
        chain = cutlass.Boolean(False)
        if cutlass.const_expr(has_rod):
            chain = i >= a.layout[0] and i < a.layout[0] + a.sections * a.k
            owned = owned and not (chain and a.split > 0 and first_block > 0)
        if owned:
            cols = width if i >= soft else 3
            if cutlass.const_expr(init and is_mpm):
                if i < soft:
                    prepare_soft(a, i, width)
            residual = cute.make_rmem_tensor(cute.make_layout((width,)), cutlass.Float32)
            for j in cutlass.range_constexpr(width):
                if j < cols:
                    idx = 3 * i + j
                    if cutlass.const_expr(init):
                        b = rhs(a, i + j // 3, j % 3, has_rod)
                        v = cutlass.Float32(0)
                        if a.record != 0:
                            initial += b * b
                        if a.forward != 0:
                            a.image[idx] = a.ap[idx]
                            b -= alpha * a.ap[idx]
                            v += alpha * a.p[idx]
                    else:
                        b = a.r[idx] - alpha * a.ap[idx]
                        v = a.solution[idx] + alpha * a.p[idx]
                    residual[j] = b
                    a.r[idx] = b
                    a.solution[idx] = v
                    if a.record != 0:
                        norm += b * b
                    a.ap[idx] = 0.0
            for j in cutlass.range_constexpr(width):
                if j < cols:
                    idx = 3 * i + j
                    z = cutlass.Float32(0)
                    if not chain:
                        for k in cutlass.range_constexpr(width):
                            if k < cols:
                                z += a.inv[width * idx + k] * residual[k]
                    if not cute.math.isfinite(z) or not cute.math.isfinite(a.solution[idx]):
                        cute.arch.atomic_or(a.diagnostic.iterator, cutlass.Int32(1))
                    if cutlass.const_expr(init):
                        if a.forward == 0:
                            a.p[idx] = z
                        else:
                            a.z[idx] = z
                    else:
                        a.z[idx] = z
                    if a.forward != 0:
                        projected += z * a.image[idx]
                    rho += z * residual[j]
    if a.forward != 0:
        reduce(projected, a.stats, 5 + budget + step)
    reduce(rho, a.sum, 2 * step)
    if a.record != 0:
        if cutlass.const_expr(init):
            reduce(initial, a.stats, 3)
        reduce(norm, a.stats, 4 + step)


@cute.jit
def finish_solution(a, iter):
    # No consumer needs z or the residual after a fixed-budget final step.
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    denom = a.sum[2 * iter + 1]
    alpha = a.sum[2 * iter] / denom if denom > 0.0 else 0.0
    for i in range(tid, a.layout[2], 128 * a.workers):
        for k in cutlass.range_constexpr(3):
            idx = 3 * i + k
            v = a.solution[idx] + alpha * a.p[idx]
            if not cute.math.isfinite(v) or not cute.math.isfinite(a.ap[idx]):
                cute.arch.atomic_or(a.diagnostic.iterator, cutlass.Int32(1))
            a.solution[idx] = v


@cute.jit
def direction(a, iter, budget, done):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    prev = cutlass.Float32(0)
    if iter > 0:
        prev = a.sum[2 * iter - 2]
    rho = a.sum[2 * iter]
    # Mask noise below (8 * FLT_EPSILON)^2 before normalizing history.
    if rho <= 9.094947017729282e-13 * a.sum[0]:
        rho = 0.0
    beta = rho / prev if prev > 0.0 else 0.0
    gamma = cutlass.Float32(0)
    if a.forward != 0:
        denom = a.sum[2 * budget + 1]
        if denom > 0.0:
            gamma = a.stats[5 + budget + iter] / denom
    for i in range(tid, a.layout[2], 128 * a.workers):
        for k in cutlass.range_constexpr(3):
            idx = 3 * i + k
            p = a.z[idx] + beta * a.p[idx]
            if a.forward != 0:
                p -= gamma * a.history[idx]
            a.p[idx] = p if rho > 0.0 else 0.0
            if a.forward != 0 and done:
                a.history[idx] = p * cute.math.rsqrt(rho) if rho > 0.0 else 0.0


@cute.jit
def bsr_block(a, ref, column, y):
    # Compact grid rows use full blocks. Mesh contact blocks may store
    # only the six upper-triangle coefficients. Both share transpose refs.
    for j in cutlass.range_constexpr(3):
        value = y[j]
        for k in cutlass.range_constexpr(3):
            if cutlass.const_expr(a.cells is None):
                entry = packed_read(a.coeff, ref, j, k)
            else:
                offset = 3 * k + j if (ref & 1) != 0 else 3 * j + k
                entry = a.coeff[(ref >> 2) + offset]
            value += entry * a.p[3 * column + k]
        y[j] = value


@cute.jit
def bsr_row(a, i, lane, width: cutlass.Constexpr, lanes: cutlass.Constexpr):
    y, = local_arrays(1)
    y.fill(0.0)
    for at in range(a.rows[4 * i] + lane, a.rows[4 * i + 1], lanes):
        if cutlass.const_expr(lanes == 32):
            q, = local_arrays(1)
            q.fill(0.0)
            bsr_block(a, a.meta[2 * at + 1], a.meta[2 * at], q)
            for j in cutlass.range_constexpr(3):
                y[j] += q[j]
        else:
            bsr_block(a, a.meta[2 * at + 1], a.meta[2 * at], y)
    if cutlass.const_expr(lanes == 32):
        for level in cutlass.range_constexpr(5):
            for j in cutlass.range_constexpr(3):
                y[j] += cute.arch.shuffle_sync_down(y[j], 16 >> level)
    energy = cutlass.Float32(0)
    if lane == 0:
        grid = a.layout[0]
        p, = local_arrays(1)
        for j in cutlass.range_constexpr(3):
            p[j] = a.p[3 * i + j]
        if cutlass.const_expr(a.cells is None):
            # Standard mesh rows keep the soft diagonal beside its inverse.
            if i < a.layout[1]:
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        y[j] += a.inv[(3 * i + j) * width + 3 + k] * p[k]
        for j in cutlass.range_constexpr(3):
            if cutlass.const_expr(a.cells is not None):
                if i < grid:
                    cute.arch.atomic_add(a.ap.iterator + 3 * i + j, y[j])
                else:
                    a.ap[3 * i + j] = y[j]
            else:
                a.ap[3 * i + j] = y[j]
        # Rod pull computes work in reduced section coordinates.
        if i < grid or i >= grid + a.sections * a.k:
            energy = dot(p, y)
    return energy


@cute.jit
def mesh_action(a, iter, width: cutlass.Constexpr, lanes: cutlass.Constexpr):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    energy = cutlass.Float32(0)
    for i in range(tid // lanes, a.layout[2], (128 // lanes) * a.workers):
        energy += bsr_row(a, i, tid % lanes, width, lanes)
    reduce(energy, a.sum, 2 * iter + 1)


@cute.jit
def publish_mesh(a, width: cutlass.Constexpr):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    soft = a.layout[1]
    for i in range(tid, a.layout[2], 128 * a.workers):
        if i < soft:
            if cutlass.const_expr(a.soft_result is not None):
                for j in cutlass.range_constexpr(3):
                    a.soft_result[3 * i + j] = a.solution[3 * i + j]
        else:
            if cutlass.const_expr(width == 12):
                base = soft + 4 * ((i - soft) // 4)
                for j in cutlass.range_constexpr(3):
                    row = 3 * (i - soft) + j
                    value = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(12):
                        value += a.basis[12 * row + k] * a.solution[3 * base + k]
                    a.body_direction[row] = value
