"""Sparse APIC transfer on a shared velocity grid."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel
from enjade.common.fields import Field
from enjade.common.math import determinant, dot
from enjade.common.views import local_arrays, view
from enjade.solver.mpm_stencil import lattice, lattice_pos, offset3, shape


@cute.jit
def _deposit(a, p, f, jac, stiffness, w, d, out, scatter: cutlass.Constexpr):
    # The same moments feed both sorted gathering and direct scatter.
    wm, wv = w * a.mass[p], w * a.vol[p]
    g = view(a.G, (3, 3), offset=9 * p)
    moment, = local_arrays(1, (23,))
    moment[1] = wv
    for j in cutlass.range_constexpr(3):
        vel = a.v[3 * p + j]
        moment[2 + j] = wm * (vel + dot(g[j, None], d))
        for k in cutlass.range_constexpr(3):
            moment[5 + 3 * j + k] = wm * g[j, k]
            if cutlass.const_expr(k >= j):
                moment[14 + 3 * j + k] = wv * stiffness[0] * dot(f[j, None], f[k, None])
    moment[17] = wv * stiffness[1] * jac
    moment[20] = wv * stiffness[2] * jac * jac
    # The packed symmetric B uses its upper triangle. J and J² occupy
    # two lower-triangle entries, leaving word 21 reserved and untouched.
    for j in cutlass.range_constexpr(1, 23):
        if cutlass.const_expr(j != 21):
            if cutlass.const_expr(scatter):
                cute.arch.atomic_add(out.iterator + j, moment[j])
            else:
                out[j] += moment[j]


@cute.jit
def _material(a, p, f, stiffness):
    jac = determinant(f)
    hardening = a.hardening
    stiffness.fill(1.0)
    if cute.size(a.coefficients) > 0:
        hardening = a.coefficients[4 * p + 3]
        for j in cutlass.range_constexpr(3):
            stiffness[j] = a.coefficients[4 * p + j]
    factor = cutlass.Float32(1.0)
    if hardening != 0.0:
        factor = cute.math.exp(hardening * (1.0 - a.jp[p]))
    for j in cutlass.range_constexpr(3):
        stiffness[j] *= factor
    valid = cute.math.isfinite(jac) and abs(jac) < 1e10 and cute.math.isfinite(factor)
    if not valid:
        cute.arch.atomic_or(a.status.iterator, cutlass.Int32(4))
    return jac, valid


@cute.jit
def _scatter(a, p, sorted_bins: cutlass.Constexpr):
    n, m = a.n, a.n - 1
    x = view(a.x, (3,), offset=3 * p)
    r, d, stiffness = local_arrays(3)
    base, valid = lattice(x, m, a.h, 0.5, r)
    if not valid:
        cute.arch.atomic_or(a.status.iterator, cutlass.Int32(1))
        if cutlass.const_expr(sorted_bins):
            a.slot[p] = -1
    else:
        f = view(a.F, (3, 3), offset=9 * p)
        jac = cutlass.Float32(0)
        if cutlass.const_expr(sorted_bins):
            b = base
            a.slot[p] = cute.arch.atomic_add(a.bins.iterator + b + 1, cutlass.Int32(1))
        else:
            jac, valid = _material(a, p, f, stiffness)
        if valid:
            for corner in cutlass.range_constexpr(8):
                w = shape(r, corner)
                if w != 0.0:
                    c = base + offset3(corner, m)
                    out = view(a.centers, (23,), offset=23 * (c))
                    if cute.arch.atomic_add(out.iterator, w * a.mass[p]) == 0.0:
                        node = (c // (m * m) * n + c // m % m) * n + c % m
                        for j in cutlass.range_constexpr(8):
                            idx = node + offset3(j, n)
                            cute.arch.atomic_or(a.mask.iterator + idx // 32, cutlass.Uint32(1) << (idx % 32))
                    if cutlass.const_expr(not sorted_bins):
                        lattice_pos(c, m, a.h, d)
                        for j in cutlass.range_constexpr(3):
                            d[j] = d[j] + 0.5 * a.h - x[j]
                        _deposit(a, p, f, jac, stiffness, w, d, out, True)


@cute.jit
def _gather_centers(a, i, lane):
    idx, n, m = a.ids[i], a.n, a.n - 1
    x, y, z = idx // (n * n), idx // n % n, idx % n
    if x < m and y < m and z < m:
        cell = (x * m + y) * m + z
        if a.centers[23 * cell] != 0.0:
            center, r, d, stiffness = local_arrays(4)
            lattice_pos(cell, m, a.h, center)
            for j in cutlass.range_constexpr(3):
                center[j] += 0.5 * a.h
            total, = local_arrays(1, (23,))
            total.fill(0.0)
            for k in range(8):
                if x >= (k >> 2) and y >= ((k >> 1) & 1) and z >= (k & 1):
                    b = cell - offset3(k, m)
                    for at in range(a.starts[b] + lane, a.starts[b + 1], 32):
                        p = a.order[at]
                        f = view(a.F, (3, 3), offset=9 * p)
                        jac, valid = _material(a, p, f, stiffness)
                        if valid:
                            for j in cutlass.range_constexpr(3):
                                pos = a.x[3 * p + j]
                                u = pos / a.h - 0.5
                                r[j] = u - cutlass.Float32(cutlass.Int32(u))
                                d[j] = center[j] - pos
                            _deposit(a, p, f, jac, stiffness, shape(r, k), d, total, False)
            for level in cutlass.range_constexpr(5):
                for j in cutlass.range_constexpr(1, 23):
                    total[j] += cute.arch.shuffle_sync_down(total[j], 16 >> level)
            if lane == 0:
                for j in cutlass.range_constexpr(1, 23):
                    a.centers[23 * cell + j] = total[j]


@cute.jit
def _nodes(a, i):
    idx, n, m = a.ids[i], a.n, a.n - 1
    mass, free = cutlass.Float32(0), cutlass.Boolean(False)
    v, q = local_arrays(2)
    v.fill(0.0)
    q.fill(0.0)
    gravity = (a.gx, a.gy, a.gz)
    if idx >= 0:
        x, y, z = idx // (n * n), idx // n % n, idx % n

        lattice_pos(idx, n, a.h, q)
        free = min(min(x, y), z) >= a.boundary and max(max(x, y), z) < n - a.boundary
        for j in cutlass.range_constexpr(8):
            b, c, d = x - (j >> 2), y - ((j >> 1) & 1), z - (j & 1)
            if b >= 0 and c >= 0 and d >= 0 and b < m and c < m and d < m:
                row = 23 * ((b * m + c) * m + d)
                mass += a.centers[row] * 0.125
                for k in cutlass.range_constexpr(3):
                    s = a.centers[row + 2 + k]
                    for axis in cutlass.range_constexpr(3):
                        scale = 0.5 if cutlass.const_expr(j & (4 >> axis)) else -0.5
                        s += a.centers[row + 5 + 3 * k + axis] * (scale * a.h)
                    v[k] += 0.125 * s
        if not (mass > 0.0):
            cute.arch.atomic_or(a.status.iterator, cutlass.Int32(512))
        a.grid_mass[idx] = mass
        for k in cutlass.range_constexpr(3):
            v[k] = v[k] / max(mass, 1e-30) + a.dt * gravity[k]
            a.target[3 * idx + k] = v[k]
    a.ints[a.ints[Field.particle_flags] + i] = cutlass.Int32(free)
    a.scalars[a.ints[Field.particle_mass] + i] = mass
    for k in cutlass.range_constexpr(3):
        a.pos[3 * i + k] = q[k]
        a.world_target[3 * i + k] = q[k]
        a.velocity[3 * i + k] = v[k] - a.dt * gravity[k] if free else 0.0


@cute.jit
def _surface(a, p, finish: cutlass.Constexpr):
    vertex = p + a.cap
    v, q = local_arrays(2)
    v.fill(0.0)
    live = cutlass.Boolean(False)
    flags = a.ints[Field.particle_flags]
    for j in cutlass.range_constexpr(4):
        at = 4 * p + j
        idx = a.embedding[at]
        w = a.weights[at]
        i = cutlass.Int32(-1)
        if w != 0.0:
            i = a.mapping[idx]
        if cutlass.const_expr(not finish):
            a.mapped[at] = i
        if i >= 0:
            if cutlass.const_expr(finish):
                lattice_pos(idx, a.n, a.h, q)
                for k in cutlass.range_constexpr(3):
                    v[k] += w * (a.pos[3 * i + k] - q[k])
            else:
                if a.ints[flags + i] != 0:
                    live = cutlass.Boolean(True)
                    for k in cutlass.range_constexpr(3):
                        v[k] += w * a.target[3 * idx + k]
    if cutlass.const_expr(finish):
        for k in cutlass.range_constexpr(3):
            initial = a.initial[3 * p + k]
            tol = max(2e-5 * a.h, (16 * 2**-23) * (abs(initial) + a.h))
            if abs(a.pos[3 * vertex + k] - initial - v[k]) > tol:
                cute.arch.atomic_or(a.status.iterator, cutlass.Int32(128))
    else:
        a.ints[flags + vertex] = (a.ints[flags + vertex] & ~1) | cutlass.Int32(live)
        for k in cutlass.range_constexpr(3):
            a.initial[3 * p + k] = a.pos[3 * vertex + k]
            a.velocity[3 * vertex + k] = v[k] - a.dt * (a.gx, a.gy, a.gz)[k]


@cute.jit
def _gather(a, p):
    n, m = a.n, a.n - 1
    r, q = local_arrays(2)
    x = view(a.x, (3,), offset=3 * p)
    base, valid = lattice(x, m, a.h, 0.5, r)
    if not valid:
        cute.arch.atomic_or(a.status.iterator, cutlass.Int32(1))
    else:
        gradient, updated = local_arrays(2, (3, 3))
        gradient.fill(0.0)
        for c in cutlass.range_constexpr(8):
            w = shape(r, c)
            if w != 0.0:
                start = 14 * (base + offset3(c, m))
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        gradient[j, k] += w * a.loaded[start + 3 + 3 * j + k]
        sample = p if a.particle != 0 else cutlass.Int32(-1)
        if cute.size(a.point_map) > 0:
            sample = a.point_map[p]
        if sample >= 0:
            for k in cutlass.range_constexpr(3):
                q[k] = a.pos[3 * (a.cap + sample) + k]
        else:
            base, valid = lattice(x, n, a.h, 0.0, r)
            if not valid:
                cute.arch.atomic_or(a.status.iterator, cutlass.Int32(2))
            else:
                q.fill(0.0)
                for c in cutlass.range_constexpr(8):
                    idx = base + offset3(c, n)
                    if a.mapping[idx] >= 0:
                        w = shape(r, c)
                        for k in cutlass.range_constexpr(3):
                            q[k] += w * a.grid_v[3 * a.ids[a.mapping[idx]] + k]
                for k in cutlass.range_constexpr(3):
                    q[k] = x[k] + a.dt * q[k]
        if valid:
            f = view(a.F, (3, 3), offset=9 * p)
            for j in cutlass.range_constexpr(3):
                for k in cutlass.range_constexpr(3):
                    updated[j, k] = f[j, k]
                    for b in cutlass.range_constexpr(3):
                        updated[j, k] += a.dt * gradient[j, b] * f[b, k]
            for k in cutlass.range_constexpr(3):
                if not (q[k] >= 0.5 * a.h and q[k] < (cutlass.Float32(m) - 0.5) * a.h):
                    cute.arch.atomic_or(a.status.iterator, cutlass.Int32(2))
                a.v[3 * p + k] = (q[k] - x[k]) / a.dt
                a.x[3 * p + k] = q[k]
                for b in cutlass.range_constexpr(3):
                    a.F[9 * p + 3 * k + b] = updated[k, b]
                    a.G[9 * p + 3 * k + b] = gradient[k, b]


@cute.kernel
def _transfer(stage: cutlass.Constexpr, workers: cutlass.Int32,
              n: cutlass.Int32, count: cutlass.Int32, surface: cutlass.Int32, cap: cutlass.Int32,
              boundary: cutlass.Int32, particle: cutlass.Int32, fem: cutlass.Int32,
              rigid_nodes: cutlass.Int32, h: cutlass.Float32, dt: cutlass.Float32,
              hardening: cutlass.Float32, gx: cutlass.Float32, gy: cutlass.Float32,
              gz: cutlass.Float32, x: cute.Tensor, v: cute.Tensor, F: cute.Tensor,
              G: cute.Tensor, mass: cute.Tensor, vol: cute.Tensor, jp: cute.Tensor,
              centers: cute.Tensor, grid_mass: cute.Tensor, target: cute.Tensor,
              grid_v: cute.Tensor, pos: cute.Tensor, world_target: cute.Tensor,
              velocity: cute.Tensor, initial: cute.Tensor, ids: cute.Tensor,
              mapping: cute.Tensor, layout: cute.Tensor, ints: cute.Tensor,
              status: cute.Tensor, solver_status: cute.Tensor, embedding: cute.Tensor,
              mapped: cute.Tensor, point_map: cute.Tensor,
              scalars: cute.Tensor, weights: cute.Tensor, loaded: cute.Tensor,
              mask: cute.Tensor, prefix: cute.Tensor, scan: cute.Tensor,
              bins: cute.Tensor,
              starts: cute.Tensor, order: cute.Tensor, slot: cute.Tensor,
              coefficients: cute.Tensor):
    a = transfer.arguments(
        stage, workers, n, count, surface, cap, boundary, particle, fem, rigid_nodes, h, dt, hardening, gx, gy, gz, x, v,
        F, G, mass, vol, jp, centers, grid_mass, target, grid_v, pos, world_target, velocity,
        initial, ids, mapping, layout, ints, status, solver_status, embedding, mapped,
        point_map, scalars, weights, loaded, mask, prefix, scan, bins, starts, order, slot,
        coefficients, None,
    )
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    step = workers * 128
    m = n - 1
    if cutlass.const_expr(stage == 0):
        for i in range(tid, cap, step):
            idx = ids[i]
            ids[i] = -1
            if idx >= 0:

                u, b, c = idx // (n * n), idx // n % n, idx % n
                mapping[idx] = -1
                grid_mass[idx] = 0.0
                if u < m and b < m and c < m:
                    cell = (u * m + b) * m + c
                    for j in cutlass.range_constexpr(23):
                        centers[23 * cell + j] = 0.0
    elif cutlass.const_expr(stage in (1, 2)):
        for p in range(tid, count, step):
            _scatter(a, p, stage == 1)
    elif cutlass.const_expr(stage == 3):
        for i in range(tid, cute.size(mask), step):
            prefix[i + 1] = cutlass.Int32(cute.arch.popc(mask[i]))
    elif cutlass.const_expr(stage == 4):
        if tid == 0:
            live = scan[cute.size(mask)]
            if live > cap:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(512))
                cute.arch.atomic_or(solver_status.iterator + 2, cutlass.Int32(64))
            layout[0] = min(live, cap)
            layout[1] = min(live, cap) + fem
            layout[2] = min(live, cap) + fem + rigid_nodes
        for i in range(tid, cute.size(mask), step):
            word, rank = mask[i], scan[i]
            while word != 0 and rank < cap:
                idx = 32 * i + cutlass.Int32(31 - cute.arch.clz(word & (cutlass.Uint32(0) - word)))
                ids[rank] = idx
                mapping[idx] = rank
                rank += 1
                word &= word - cutlass.Uint32(1)
    elif cutlass.const_expr(stage == 5):
        for p in range(tid, count, step):
            if slot[p] >= 0:
                r, = local_arrays(1)
                base, valid = lattice(view(x, (3,), offset=3 * p), m, h, 0.5, r)
                if valid:
                    order[starts[base] + slot[p]] = p
    elif cutlass.const_expr(stage == 6):
        for i in range(tid // 32, layout[0], step // 32):
            _gather_centers(a, i, tid % 32)
    elif cutlass.const_expr(stage == 7):
        for i in range(tid, cap, step):
            _nodes(a, i)
    elif cutlass.const_expr(stage in (8, 9)):
        for p in range(tid, max(cap, surface), step):
            if cutlass.const_expr(stage == 9):
                if p < layout[0]:
                    idx = ids[p]
                    q, = local_arrays(1)
                    lattice_pos(idx, n, h, q)
                    for j in cutlass.range_constexpr(3):
                        grid_v[3 * idx + j] = (pos[3 * p + j] - q[j]) / dt
                if p == 0 and solver_status[2] != 0:
                    cute.arch.atomic_or(status.iterator, cutlass.Int32(256))
            if p < surface:
                _surface(a, p, stage == 9)
    elif cutlass.const_expr(stage == 10):
        for p in range(tid, count, step):
            if status[0] == 0:
                _gather(a, p)


transfer = worker_kernel(_transfer, 128, *((i,) for i in range(11)))


def aot_exports():
    return kernel_exports("solver_mpm_transfer", transfer)


def aot_arguments(function, choices):
    i = {"ids", "mapping", "layout", "ints", "status", "solver_status", "embedding", "mapped",
         "point_map", "prefix", "scan", "bins", "starts", "order", "slot"}
    u = {"mask"}
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in i else "u" if name in u else "f",
    ))
