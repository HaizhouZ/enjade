"""Compact MPM grid, symmetric BSR support, and stable material assembly."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel
from enjade.common.fields import Field
from enjade.common.math import cofactor, dot
from enjade.common.views import local_arrays
from enjade.solver.mpm_constitutive import norm2


@cute.jit
def _support(a, row):
    base = cutlass.Int64(row) * a.words
    words = (a.layout[2] + 31) // 32
    if a.packed != 0:
        if row < a.layout[0]:
            base = cutlass.Int64(row) * a.packed
            words = a.packed
        else:
            base = cutlass.Int64(a.cap) * a.packed + cutlass.Int64(row - a.layout[0]) * a.words
    return base, words


@cute.jit
def _mark(a, row, col):
    if row >= 0 and col >= 0:
        if row >= a.layout[2] or col >= a.layout[2]:
            cute.arch.atomic_or(a.status.iterator, cutlass.Int32(2048))
        else:
            if a.packed != 0 and row < a.layout[0]:
                if col < a.layout[0]:
                    # The one-cell bands are disjoint for n >= 8.
                    diff = a.ids[col] - a.ids[row]
                    x = cutlass.Int32(diff > a.n + 1) - cutlass.Int32(diff < -a.n - 1)
                    diff -= x * a.n * a.n
                    y = cutlass.Int32(diff > 1) - cutlass.Int32(diff < -1)
                    z = diff - y * a.n
                    col = 13 + 9 * x + 3 * y + z if abs(z) <= 1 else -1
                else:
                    col = 27 + col - a.layout[0]
            if col < 0:
                cute.arch.atomic_or(a.status.iterator, cutlass.Int32(2048))
            else:
                base, _ = _support(a, row)
                cute.arch.atomic_or(a.bits.iterator + base + (col >> 5), cutlass.Uint32(1) << (col & 31))


@cute.jit
def _mark_support(a, tid, step):
    lane = tid % 32
    grid, soft, end = a.layout[0], a.layout[1], a.layout[2]
    first = a.cap + a.embedded
    rigid = first + soft - grid
    if a.planes > 0:
        for p in range(tid, a.embedded, step):
            live = cutlass.Boolean(False)
            for j in range(a.planes):
                live = live or a.active[j * a.plane_pitch + a.cap + p] != 0
            if live:
                for k in cutlass.range_constexpr(4):
                    for m in cutlass.range_constexpr(4):
                        if cutlass.const_expr(k != m):
                            _mark(a, a.mapped[4 * p + k], a.mapped[4 * p + m])
    for row in range(grid + tid // 32, end, step // 32):
        if row < soft:
            v = first + row - grid
            for k in range(a.fem_rows[v] + lane, a.fem_rows[v + 1], 32):
                _mark(a, row, grid + a.fem_cols[k] - first)
        else:
            for c in range(soft + lane, end, 32):
                _mark(a, row, c)
    # Include repeated and zero-weight endpoints before merging J^T H J.
    for j in range(tid // 32, min(a.control[1], a.contact_cap), step // 32):
        slot = a.slots[j]
        if slot >= 0:
            v = a.inputs[slot * a.stride + (lane % 16) // 4].bitcast(cutlass.Int32)
            part, idx = lane % 4, cutlass.Int32(-1)
            if v >= rigid:
                if part < a.width // 3:
                    idx = soft + (a.width // 3) * a.ints[a.ints[Field.vertex_body] + v] + part
            elif v >= first:
                if part == 0:
                    idx = grid + v - first
            elif v >= a.cap:
                idx = a.mapped[4 * (v - a.cap) + part]
            for k in cutlass.range_constexpr(8):
                col = cute.arch.shuffle_sync(idx, 8 * (lane // 16) + k)
                if idx != col and (idx < soft or col < soft):
                    _mark(a, idx, col)


@cute.jit
def _compact(a, tid, step):
    # Expand set bits in physical order for the binary-search transpose map.
    n, grid, lane = a.layout[2], a.layout[0], tid % 32
    if a.scan[n] > a.entries:
        if tid == 0:
            cute.arch.atomic_or(a.diagnostic.iterator, cutlass.Int32(1))
            cute.arch.atomic_or(a.status.iterator, cutlass.Int32(1024))
    else:
        for row in range(tid // 32, n, step // 32):
            at, end = a.scan[row], a.scan[row + 1]
            if lane == 0:
                a.rows[4 * row] = at
                a.rows[4 * row + 1] = end
                a.rows[4 * row + 2] = end - at
                a.rows[4 * row + 3] = 0
            base, words = _support(a, row)
            if a.packed != 0 and row < grid:
                for j in range(a.packed):
                    mask = a.bits[base + j]
                    bit = cutlass.Uint32(1) << lane
                    if (mask & bit) != 0:
                        k = 32 * j + lane
                        col = grid + k - 27
                        if k < 27:
                            offset = ((k // 9 - 1) * a.n + k // 3 % 3 - 1) * a.n + k % 3 - 1
                            col = a.mapping[a.ids[row] + offset]
                        idx = at + cutlass.Int32(cute.arch.popc(mask & (bit - cutlass.Uint32(1))))
                        if col < 0 or col >= n:
                            cute.arch.atomic_or(a.status.iterator, cutlass.Int32(2048))
                        else:
                            a.meta[2 * idx] = col
                            a.meta[2 * idx + 1] = 36 * idx
                    at += cutlass.Int32(cute.arch.popc(mask))
            else:
                for j in range(0, words, 32):
                    mask = cutlass.Uint32(0)
                    if j + lane < words:
                        mask = a.bits[base + j + lane]
                    count = cutlass.Int32(cute.arch.popc(mask))
                    total = count
                    for k in cutlass.range_constexpr(5):
                        u = cute.arch.shuffle_sync_up(total, 1 << k, mask_and_clamp=0)
                        if lane >= (1 << k):
                            total += u
                    idx = at + total - count
                    at += cute.arch.shuffle_sync(total, 31)
                    while mask != 0:
                        bit = cutlass.Int32(31 - cute.arch.clz(mask & (cutlass.Uint32(0) - mask)))
                        a.meta[2 * idx] = (j + lane) * 32 + bit
                        a.meta[2 * idx + 1] = 36 * idx
                        mask &= mask - cutlass.Uint32(1)
                        idx += 1


@cute.jit
def _topology(a, i):
    idx, n, m = a.ids[i], a.n, a.n - 1
    x, y, z = idx // (n * n) % n, idx // n % n, idx % n
    field = idx // (n * n * n)
    c = cutlass.Int32(-1)
    for k in cutlass.range_constexpr(8):
        a.cells[9 * i + 1 + k] = 0
    if x < m and y < m and z < m:
        cell = ((field * m + x) * m + y) * m + z
        if a.centers[cell * 23 + 1] > 0.0:
            c = cell
            for k in cutlass.range_constexpr(8):
                v = a.mapping[idx + (k // 4 * n + k // 2 % 2) * n + k % 2]
                a.cells[9 * i + 1 + k] = v
                if v < 0:
                    c = -1
                    cute.arch.atomic_or(a.status.iterator, cutlass.Int32(512))
    a.cells[9 * i] = c
    if a.grid_only != 0 and a.sparse != 0:
        end = 14 * i
        for k in range(13, 27):
            u, v, w = x + k // 9 - 1, y + k // 3 % 3 - 1, z + k % 3 - 1
            if u < n and v >= 0 and v < n and w >= 0 and w < n:
                col = a.mapping[((field * n + u) * n + v) * n + w]
                if col >= 0:
                    a.meta[2 * end] = col
                    a.meta[2 * end + 1] = 36 * end
                    end += 1
        a.rows[4 * i] = 14 * i
        a.rows[4 * i + 1] = end


@cute.jit
def _stable_tangent(a, i, cell):
    scale = 0.25 / a.h
    mu, bulk = a.param[0], a.param[0] + a.param[1]
    grad, shear, volume, stress = local_arrays(4, (3, 3))
    grad.fill(0.0)
    for k in cutlass.range_constexpr(4):
        left = 3 * a.cells[9 * i + k + 1]
        right = 3 * a.cells[9 * i + 8 - k]
        for j in cutlass.range_constexpr(3):
            diff = a.pos[left + j] - a.pos[right + j]
            for b in cutlass.range_constexpr(3):
                grad[j, b] += diff * (1.0 if cutlass.const_expr(k & (4 >> b)) else -1.0)
    for j in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            grad[j, b] *= scale
            shear[j, b] = mu * a.centers[23 * cell + 14 + 3 * min(j, b) + max(j, b)]
    for j in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            volume[j, b] = cofactor(grad, j, b)
    stiffness = bulk * a.centers[23 * cell + 20]
    pressure = stiffness * dot(grad[0, None], volume[0, None]) - (bulk + mu) * a.centers[23 * cell + 17]
    for j in cutlass.range_constexpr(3):
        for b in cutlass.range_constexpr(3):
            stress[j, b] = dot(grad[j, None], shear[None, b]) + pressure * volume[j, b]
            volume[j, b] *= cute.math.sqrt(stiffness)
    if not cute.math.isfinite(norm2(stress)):
        cute.arch.atomic_or(a.status.iterator, cutlass.Int32(64))
    else:
        for j in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                shear[j, b] *= scale * scale
                volume[j, b] *= scale
                a.tangent[18 * i + 3 * j + b] = shear[j, b]
                a.tangent[18 * i + 9 + 3 * j + b] = volume[j, b]
        # Opposite corners share a diagonal and have opposite internal forces.
        w, u, sw = local_arrays(3)
        for k in cutlass.range_constexpr(4):
            for b in cutlass.range_constexpr(3):
                w[b] = 1.0 if cutlass.const_expr(k & (4 >> b)) else -1.0
            for b in cutlass.range_constexpr(3):
                u[b] = dot(volume[b, None], w)
                sw[b] = dot(shear[b, None], w)
            diagonal = dot(w, sw)
            left = a.cells[9 * i + k + 1]
            right = a.cells[9 * i + 8 - k]
            for j in cutlass.range_constexpr(3):
                force = scale * dot(stress[j, None], w)
                cute.arch.atomic_add(a.rhs.iterator + 3 * left + j, -force)
                cute.arch.atomic_add(a.rhs.iterator + 3 * right + j, force)
                for b in cutlass.range_constexpr(3):
                    value = u[j] * u[b] + (diagonal if cutlass.const_expr(j == b) else 0.0)
                    cute.arch.atomic_add(a.inv.iterator + a.width * (3 * left + j) + 3 + b, value)
                    cute.arch.atomic_add(a.inv.iterator + a.width * (3 * right + j) + 3 + b, value)


@cute.jit
def _surface(a, tid, step):
    lane = tid % 32
    for item in range(tid // 32, min(a.control[1], a.contact_cap), step // 32):
        slot = a.slots[item]
        if slot >= 0:
            base = slot * a.stride
            v = a.inputs[base + lane // 4 % 4].bitcast(cutlass.Int32) - a.cap
            row, w = cutlass.Int32(-1), cutlass.Float32(0)
            if lane < 16 and v >= 0 and v < a.surface:
                row = a.mapped[4 * v + lane % 4]
                w = a.inputs[base + 4 + lane // 4] * a.weights[4 * v + lane % 4]
            total, first = cutlass.Float32(0), row >= 0
            for j in cutlass.range_constexpr(16):
                peer = cute.arch.shuffle_sync(row, j)
                other = cute.arch.shuffle_sync(w, j)
                if row == peer:
                    total += other
                    if j < lane:
                        first = cutlass.Boolean(False)
            if first:
                for j in cutlass.range_constexpr(3):
                    cute.arch.atomic_add(a.rhs.iterator + 3 * row + j, total * a.inputs[base + 8 + j])
                    for k in cutlass.range_constexpr(3):
                        index = (0, 1, 2, 1, 3, 4, 2, 4, 5)[3 * j + k]
                        value = total * total * a.inputs[base + 11 + index]
                        cute.arch.atomic_add(a.inv.iterator + a.width * (3 * row + j) + 3 + k, value)


@cute.jit
def _ligament(a, tid, step):
    e = tid
    while e < a.live_bonds[0] and a.status[0] == 0 and a.diagnostic[0] == 0:
        x, y = a.ends[2 * e], a.ends[2 * e + 1]
        d, n = local_arrays(2)
        for b in cutlass.range_constexpr(3):
            d[b] = a.pos[3 * (a.cap + x) + b] - a.pos[3 * (a.cap + y) + b]
        length = cute.math.sqrt(dot(d, d))
        if not (length > 0.0) or not cute.math.isfinite(length):
            cute.arch.atomic_or(a.status.iterator, cutlass.Int32(1024))
        else:
            stiffness = a.law[2 * e + 1]
            t = stiffness * max(0.0, 1.0 - a.law[2 * e] / length)
            force = stiffness * (a.law[2 * e] - length)
            for b in cutlass.range_constexpr(3):
                n[b] = d[b] * (1.0 / length)
                a.axis[4 * e + b] = n[b]
            a.axis[4 * e + 3] = t
            for j in cutlass.range_constexpr(8):
                at = 4 * (x if cutlass.const_expr(j < 4) else y) + j % 4
                row = a.mapped[at]
                if row >= 0:
                    w = (1.0 if cutlass.const_expr(j < 4) else -1.0) * a.weights[at]
                    for b in cutlass.range_constexpr(3):
                        cute.arch.atomic_add(a.rhs.iterator + 3 * row + b, n[b] * force * w)
                        for c in cutlass.range_constexpr(3):
                            h = (stiffness - t) * n[b] * n[c] + (t if cutlass.const_expr(b == c) else 0.0)
                            cute.arch.atomic_add(a.inv.iterator + a.width * (3 * row + b) + 3 + c, w * w * h)
        e += step


@cute.kernel
def _assemble(stage: cutlass.Constexpr, workers: cutlass.Int32,
              n: cutlass.Int32, cap: cutlass.Int32, total: cutlass.Int32, width: cutlass.Int32, grid_only: cutlass.Int32,
              sparse: cutlass.Int32, h: cutlass.Float32, dt: cutlass.Float32,
              ids: cute.Tensor, mapping: cute.Tensor, layout: cute.Tensor,
              ints: cute.Tensor, status: cute.Tensor, diagnostic: cute.Tensor,
              rows: cute.Tensor, meta: cute.Tensor, coeff: cute.Tensor,
              scalars: cute.Tensor, param: cute.Tensor, centers: cute.Tensor,
              pos: cute.Tensor, grid_v: cute.Tensor, loaded: cute.Tensor,
              inv: cute.Tensor, rhs: cute.Tensor, bulk: cute.Tensor,
              cells: cute.Tensor, tangent: cute.Tensor, control: cute.Tensor,
              slots: cute.Tensor, mapped: cute.Tensor, inputs: cute.Tensor,
              weights: cute.Tensor, surface: cutlass.Int32, contact_cap: cutlass.Int32,
              stride: cutlass.Int32, embedded: cutlass.Int32, planes: cutlass.Int32,
              plane_pitch: cutlass.Int32, words: cutlass.Int32, bits: cute.Tensor,
              active: cute.Tensor, fem_rows: cute.Tensor, fem_cols: cute.Tensor,
              degrees: cute.Tensor, packed: cutlass.Int32, entries: cutlass.Int32,
              scan: cute.Tensor, ends: cute.Tensor, law: cute.Tensor,
              axis: cute.Tensor, live_bonds: cute.Tensor):
    a = assemble.arguments(
        stage, workers, n, cap, total, width, grid_only, sparse, h, dt, ids, mapping, layout, ints, status, diagnostic,
        rows, meta, coeff, scalars, param, centers, pos, grid_v, loaded, inv, rhs, bulk,
        cells, tangent, control, slots, mapped, inputs, weights, surface, contact_cap,
        stride, embedded, planes, plane_pitch, words, bits, active, fem_rows, fem_cols,
        degrees, packed, entries, scan, ends, law, axis, live_bonds, None,
    )
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    step = workers * 128
    lane = tid % 32
    if cutlass.const_expr(stage == 0):
        for i in range(tid, layout[0], step):
            _topology(a, i)
    elif cutlass.const_expr(stage == 1):
        for i in range(tid, layout[0], step):
            m = scalars[ints[Field.particle_mass] + i] / (dt * dt)
            for j in cutlass.range_constexpr(3):
                rhs[3 * i + j] = m * (scalars[ints[Field.inertia] + 3 * i + j] - pos[3 * i + j])
                for k in cutlass.range_constexpr(3):
                    inv[width * (3 * i + j) + 3 + k] = m if cutlass.const_expr(j == k) else 0.0
    elif cutlass.const_expr(stage == 2):
        for i in range(tid, layout[0], step):
            cell = cells[9 * i]
            if cell >= 0:
                _stable_tangent(a, i, cell)
    elif cutlass.const_expr(stage == 3):
        _ligament(a, tid, step)
    elif cutlass.const_expr(stage == 4):
        for i in range(tid, layout[0], step):
            free = (ints[ints[Field.particle_flags] + i] & 1) != 0
            for j in cutlass.range_constexpr(3):
                value = inv[width * (3 * i + j) + j + 3]
                if free and (not (value > 0.0) or not cute.math.isfinite(value)):
                    cute.arch.atomic_or(diagnostic.iterator, cutlass.Int32(1))
                bulk[3 * i + j] = value if free else 0.0
                if not free:
                    rhs[3 * i + j] = 0.0
    elif cutlass.const_expr(stage == 5):
        _surface(a, tid, step)
    elif cutlass.const_expr(stage == 6):
        if status[0] == 0 and diagnostic[0] == 0:
            for row in range(tid // 32, layout[0], step // 32):
                for k in range(9 * rows[4 * row] + lane, 9 * rows[4 * row + 1], 32):
                    coeff[k] = 0.0
    elif cutlass.const_expr(stage == 7):
        for i in range(tid, layout[0], step):
            cell = cells[9 * i]
            if cell >= 0:
                for j in cutlass.range_constexpr(3):
                    mean = cutlass.Float32(0)
                    grad, = local_arrays(1)
                    grad.fill(0.0)
                    for k in cutlass.range_constexpr(8):
                        value = grid_v[3 * ids[cells[9 * i + k + 1]] + j]
                        mean += value * 0.125
                        for b in cutlass.range_constexpr(3):
                            sign = 1.0 if cutlass.const_expr(k & (4 >> b)) else -1.0
                            grad[b] += value * sign * (0.25 / h)
                    loaded[14 * cell + j] = mean
                    for b in cutlass.range_constexpr(3):
                        loaded[14 * cell + 3 + 3 * j + b] = grad[b]
    elif cutlass.const_expr(stage == 8):
        if tid == 0:
            degrees[0] = 0
        for k in range(layout[2] + 1 + tid, total + 1, step):
            degrees[k] = 0
        for row in range(tid // 32, layout[2], step // 32):
            base, count = _support(a, row)
            for j in range(lane, count, 32):
                bits[base + j] = cutlass.Uint32(0)
    elif cutlass.const_expr(stage == 9):
        _mark_support(a, tid, step)
    elif cutlass.const_expr(stage == 10):
        for row in range(tid // 32, layout[2], step // 32):
            base, count = _support(a, row)
            diag = 13 if packed != 0 and row < layout[0] else row
            degree = cutlass.Int32(0)
            for j in range(lane, count, 32):
                mask = bits[base + j]
                if (diag >> 5) == j:
                    mask |= cutlass.Uint32(1) << (diag & 31)
                    bits[base + j] = mask
                degree += cutlass.Int32(cute.arch.popc(mask))
            for level in cutlass.range_constexpr(5):
                degree += cute.arch.shuffle_sync_down(degree, 16 >> level)
            if lane == 0:
                degrees[row + 1] = degree
    else:
        _compact(a, tid, step)


assemble = worker_kernel(_assemble, 128, *((i,) for i in range(12)))


def aot_exports():
    return kernel_exports("solver_mpm_assembly", assemble)


def aot_arguments(function, choices):
    i = {"ids", "mapping", "layout", "ints", "status", "diagnostic", "rows", "meta", "cells",
         "control", "slots", "mapped", "active", "fem_rows", "fem_cols", "degrees", "scan",
         "ends", "live_bonds"}
    u = {"bits"}
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in i else "u" if name in u else "f",
    ))
