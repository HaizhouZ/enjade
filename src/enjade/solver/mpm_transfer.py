"""Sparse APIC transfer, fracture field contact, and on-device field cuts."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants, worker_kernel
from enjade.common.fields import Field
from enjade.common.math import determinant, dot
from enjade.common.views import local_arrays, view
from enjade.solver.mpm_stencil import bonded, field_box, lattice, lattice_pos, offset3, publish_extent, shape


@cute.extern(name="__nv_cbrtf", overloaded=False)
def _cbrt(x: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.jit
def _index(a, p):
    r, = local_arrays(1)
    key, valid = lattice(view(a.x, (3,), offset=3 * p), a.n, a.h, 0.0, r)
    if not valid:
        cute.arch.atomic_or(a.status.iterator, cutlass.Int32(1))
    else:
        # A bucket with multiple owners must always be traversed.
        label = a.labels[p]
        old = cute.arch.atomic_cas(a.owner.iterator + key, cmp=cutlass.Int32(-1), val=label)
        if old >= 0 and old != label:
            cute.arch.atomic_exch(a.owner.iterator + key, cutlass.Int32(-2))
        a.links[p] = cute.arch.atomic_exch(a.head.iterator + key, p)
        v = view(a.v, (3,), offset=3 * p)
        publish_extent(a, p, a.radius * cutlass.Float32(_cbrt(a.vol[p])) + a.dt * cute.math.sqrt(dot(v, v)))


@cute.jit
def _young(a, p):
    ratio = a.coefficients[4 * p]
    mu = ratio * a.contact_young / (2.0 * (1.0 + a.poisson))
    return mu * (3.0 - (1.0 - 2.0 * a.poisson) * ratio / a.coefficients[4 * p + 2])


@cute.jit
def _separation(a, p, q, radius, other, gap):
    r = min(radius, other)
    young = a.contact_young
    if cute.size(a.coefficients) > 0:
        young = 2.0 / (1.0 / _young(a, p) + 1.0 / _young(a, q))
    k = young * 3.141592653589793 * r * r / (radius + other)
    reduced = 1.0 / (1.0 / a.mass[p] + 1.0 / a.mass[q])
    time = a.dt + cute.math.sqrt(reduced / k)
    return (-gap / time) * (a.dt / time)


@cute.jit
def _normal_row(a, p, n, sign, relative, apply: cutlass.Constexpr, impulse):
    denom = cutlass.Float32(0)
    for j in cutlass.range_constexpr(4):
        at = 4 * p + j
        i = a.mapped[at]
        if i >= 0:
            if a.ints[a.ints[Field.particle_flags] + i] != 0:
                w = sign * a.weights[at]
                scale = w / a.grid_mass[a.ids[i]]
                if cutlass.const_expr(apply):
                    for b in cutlass.range_constexpr(3):
                        cute.arch.atomic_add(a.correction.iterator + 3 * i + b, impulse * scale * n[b])
                else:
                    relative += w * dot(n, view(a.delta, (3,), offset=3 * i))
                    denom += w * scale * cutlass.Float32(a.valence[i])
    return denom, relative


@cute.jit
def _recover(a, p, q, dist, radius, other, gap):
    now, = local_arrays(1)
    for b in cutlass.range_constexpr(3):
        now[b] = a.pos[3 * (a.cap + p) + b] - a.pos[3 * (a.cap + q) + b]
    current = cute.math.sqrt(dot(now, now))
    if gap < 0.0 and current > 0.0:
        for b in cutlass.range_constexpr(3):
            now[b] *= 1.0 / current
        left, rel = _normal_row(a, p, now, 1.0, current - dist, False, 0.0)
        right, rel = _normal_row(a, q, now, -1.0, rel, False, 0.0)
        deficit = a.dt * _separation(a, p, q, radius, other, gap) - rel
        if deficit > 0.0 and left + right > 0.0:
            impulse = deficit / (left + right)
            _normal_row(a, p, now, 1.0, rel, True, impulse)
            _normal_row(a, q, now, -1.0, rel, True, impulse)


@cute.jit
def _field_contact(a, p, project: cutlass.Constexpr, recover: cutlass.Constexpr):
    x = view(a.x, (3,), offset=3 * p)
    v = view(a.v, (3,), offset=3 * p)
    dv, d, rel = local_arrays(3)
    dv.fill(0.0)
    lo, hi = local_arrays(2, (3,), cutlass.Int32)
    field_box(a, x, p, lo, hi)
    count, overlaps = cutlass.Int32(0), cutlass.Int32(0)
    radius = a.radius * cutlass.Float32(_cbrt(a.vol[p]))
    valid = cutlass.Boolean(True)
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                key = (i * a.n + j) * a.n + k
                owner = a.owner[key]
                if owner != -1 and owner != a.labels[p]:
                    q = a.head[key]
                    while q >= 0 and valid:
                        use = a.labels[p] != a.labels[q]
                        if cutlass.const_expr(recover):
                            use = use and q > p
                        if use and not bonded(a, p, q):
                            for b in cutlass.range_constexpr(3):
                                d[b] = x[b] - a.x[3 * q + b]
                                rel[b] = v[b] - a.v[3 * q + b]
                            dist = cute.math.sqrt(dot(d, d))
                            other = a.radius * cutlass.Float32(_cbrt(a.vol[q]))
                            gap = dist - (radius + other)
                            if cutlass.const_expr(recover):
                                _recover(a, p, q, dist, radius, other, gap)
                            else:
                                if dist <= 0.0:
                                    cute.arch.atomic_or(a.status.iterator, cutlass.Int32(1024))
                                    valid = cutlass.Boolean(False)
                                else:
                                    if a.contact_young == 0.0:
                                        gap = dist - radius - other
                                    target = -max(0.0, gap) / a.dt
                                    if gap < 0.0 and a.contact_young != 0.0:
                                        overlaps += 1
                                        target = _separation(a, p, q, radius, other, gap)
                                    closing = target - dot(d, rel) / dist
                                    if closing > 0.0:
                                        count += 1
                                        if cutlass.const_expr(project):
                                            degree = cutlass.Float32(max(a.degree[p], a.degree[q]))
                                            gain = a.mass[q] / (a.mass[p] + a.mass[q]) * closing / (dist * degree)
                                            for b in cutlass.range_constexpr(3):
                                                dv[b] += d[b] * gain
                        q = a.links[q]
    if cutlass.const_expr(not recover):
        if valid:
            if cutlass.const_expr(project):
                for b in cutlass.range_constexpr(3):
                    a.impact[3 * p + b] = v[b] + dv[b]
            else:
                a.degree[p] = count
                if cute.size(a.penetrations) > 0:
                    a.penetrations[p] = overlaps


@cute.jit
def _deposit(a, p, f, jac, stiffness, w, d, out, scatter: cutlass.Constexpr):
    # The same moments feed both sorted gathering and direct scatter.
    wm, wv = w * a.mass[p], w * a.vol[p]
    g = view(a.G, (3, 3), offset=9 * p)
    moment, = local_arrays(1, (23,))
    moment[1] = wv
    for j in cutlass.range_constexpr(3):
        vel = a.v[3 * p + j]
        if cute.size(a.impact) > 0:
            vel = a.impact[3 * p + j]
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
    field = cutlass.Int32(0)
    if cute.size(a.labels) > 0:
        field = a.labels[p]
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
            b = base + field * m * m * m
            a.slot[p] = cute.arch.atomic_add(a.bins.iterator + b + 1, cutlass.Int32(1))
        else:
            jac, valid = _material(a, p, f, stiffness)
        if valid:
            for corner in cutlass.range_constexpr(8):
                w = shape(r, corner)
                if w != 0.0:
                    c = base + offset3(corner, m)
                    out = view(a.centers, (23,), offset=23 * (field * m * m * m + c))
                    if cute.arch.atomic_add(out.iterator, w * a.mass[p]) == 0.0:
                        node = field * n * n * n + (c // (m * m) * n + c // m % m) * n + c % m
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
    x, y, z = idx // (n * n) % n, idx // n % n, idx % n
    if x < m and y < m and z < m:
        c = (x * m + y) * m + z
        cell = idx // (n * n * n) * m * m * m + c
        if a.centers[23 * cell] != 0.0:
            center, r, d, stiffness = local_arrays(4)
            lattice_pos(c, m, a.h, center)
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
        x, y, z = idx // (n * n) % n, idx // n % n, idx % n
        field = idx // (n * n * n)
        lattice_pos(idx, n, a.h, q)
        free = min(min(x, y), z) >= a.boundary and max(max(x, y), z) < n - a.boundary
        for j in cutlass.range_constexpr(8):
            b, c, d = x - (j >> 2), y - ((j >> 1) & 1), z - (j & 1)
            if b >= 0 and c >= 0 and d >= 0 and b < m and c < m and d < m:
                row = 23 * (((field * m + b) * m + c) * m + d)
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
        if cutlass.const_expr(not finish):
            if cute.size(a.skin) > 0:
                idx += a.skin[p] * a.n * a.n * a.n
                a.embedding[at] = idx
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
                    if cute.size(a.penetrations) > 0:
                        if a.penetrations[p] != 0:
                            cute.arch.atomic_add(a.valence.iterator + i, a.penetrations[p])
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
        a.ints[flags + vertex] = cutlass.Int32(live)
        for k in cutlass.range_constexpr(3):
            a.initial[3 * p + k] = a.pos[3 * vertex + k]
            a.velocity[3 * vertex + k] = v[k] - a.dt * (a.gx, a.gy, a.gz)[k]


@cute.jit
def _gather(a, p):
    n, m = a.n, a.n - 1
    field = cutlass.Int32(0)
    if cute.size(a.labels) > 0:
        field = a.labels[p]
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
                start = 14 * (field * m * m * m + base + offset3(c, m))
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        gradient[j, k] += w * a.loaded[start + 3 + 3 * j + k]
        if a.particle != 0:
            for k in cutlass.range_constexpr(3):
                q[k] = a.pos[3 * (a.cap + p) + k]
        else:
            base, valid = lattice(x, n, a.h, 0.0, r)
            if not valid:
                cute.arch.atomic_or(a.status.iterator, cutlass.Int32(2))
            else:
                q.fill(0.0)
                for c in cutlass.range_constexpr(8):
                    idx = field * n * n * n + base + offset3(c, n)
                    if a.mapping[idx] >= 0:
                        w = shape(r, c)
                        for k in cutlass.range_constexpr(3):
                            q[k] += w * a.grid_v[3 * idx + k]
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
              bodies: cutlass.Int32, h: cutlass.Float32, dt: cutlass.Float32,
              hardening: cutlass.Float32, gx: cutlass.Float32, gy: cutlass.Float32,
              gz: cutlass.Float32, x: cute.Tensor, v: cute.Tensor, F: cute.Tensor,
              G: cute.Tensor, mass: cute.Tensor, vol: cute.Tensor, jp: cute.Tensor,
              centers: cute.Tensor, grid_mass: cute.Tensor, target: cute.Tensor,
              grid_v: cute.Tensor, pos: cute.Tensor, world_target: cute.Tensor,
              velocity: cute.Tensor, initial: cute.Tensor, ids: cute.Tensor,
              mapping: cute.Tensor, layout: cute.Tensor, ints: cute.Tensor,
              status: cute.Tensor, solver_status: cute.Tensor, embedding: cute.Tensor,
              mapped: cute.Tensor, labels: cute.Tensor, skin: cute.Tensor,
              scalars: cute.Tensor, weights: cute.Tensor, loaded: cute.Tensor,
              mask: cute.Tensor, prefix: cute.Tensor, scan: cute.Tensor,
              head: cute.Tensor, owner: cute.Tensor, links: cute.Tensor,
              degree: cute.Tensor, reach: cute.Tensor, extent: cute.Tensor,
              impact: cute.Tensor, radius: cutlass.Float32, bins: cute.Tensor,
              starts: cute.Tensor, order: cute.Tensor, slot: cute.Tensor,
              contact_young: cutlass.Float32, poisson: cutlass.Float32,
              delta: cute.Tensor, penetrations: cute.Tensor, valence: cute.Tensor,
              correction: cute.Tensor, adjacent: cute.Tensor,
              coefficients: cute.Tensor):
    a = transfer.arguments(
        stage, workers, n, count, surface, cap, boundary, particle, fem, bodies, h, dt, hardening, gx, gy, gz, x, v,
        F, G, mass, vol, jp, centers, grid_mass, target, grid_v, pos, world_target, velocity,
        initial, ids, mapping, layout, ints, status, solver_status, embedding, mapped,
        labels, skin, scalars, weights, loaded, mask, prefix, scan, head, owner, links,
        degree, reach, extent, impact, radius, bins, starts, order, slot, contact_young,
        poisson, delta, penetrations, valence, correction, adjacent, coefficients, None,
    )
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    step = workers * 128
    m = n - 1
    if cutlass.const_expr(stage == 0):
        for i in range(tid, cap, step):
            idx = ids[i]
            ids[i] = -1
            if idx >= 0:
                field = idx // (n * n * n)
                u, b, c = idx // (n * n) % n, idx // n % n, idx % n
                mapping[idx] = -1
                grid_mass[idx] = 0.0
                if u < m and b < m and c < m:
                    cell = ((field * m + u) * m + b) * m + c
                    for j in cutlass.range_constexpr(23):
                        centers[23 * cell + j] = 0.0
    elif cutlass.const_expr(stage == 1):
        for p in range(tid, count, step):
            _index(a, p)
    elif cutlass.const_expr(stage in (2, 3)):
        for p in range(tid, count, step):
            if status[0] == 0:
                _field_contact(a, p, stage == 3, False)
    elif cutlass.const_expr(stage in (4, 5)):
        for p in range(tid, count, step):
            _scatter(a, p, stage == 4)
    elif cutlass.const_expr(stage == 6):
        for i in range(tid, cute.size(mask), step):
            prefix[i + 1] = cutlass.Int32(cute.arch.popc(mask[i]))
    elif cutlass.const_expr(stage == 7):
        if tid == 0:
            live = scan[cute.size(mask)]
            if live > cap:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(512))
                cute.arch.atomic_or(solver_status.iterator + 2, cutlass.Int32(64))
            layout[0] = min(live, cap)
            layout[1] = min(live, cap) + fem
            layout[2] = min(live, cap) + fem + 2 * bodies
        for i in range(tid, cute.size(mask), step):
            word, rank = mask[i], scan[i]
            while word != 0 and rank < cap:
                idx = 32 * i + cutlass.Int32(31 - cute.arch.clz(word & (cutlass.Uint32(0) - word)))
                ids[rank] = idx
                mapping[idx] = rank
                rank += 1
                word &= word - cutlass.Uint32(1)
    elif cutlass.const_expr(stage == 8):
        for p in range(tid, count, step):
            if slot[p] >= 0:
                r, = local_arrays(1)
                base, valid = lattice(view(x, (3,), offset=3 * p), m, h, 0.5, r)
                if valid:
                    if cute.size(labels) > 0:
                        base += labels[p] * m * m * m
                    order[starts[base] + slot[p]] = p
    elif cutlass.const_expr(stage == 9):
        for i in range(tid // 32, layout[0], step // 32):
            _gather_centers(a, i, tid % 32)
    elif cutlass.const_expr(stage == 10):
        for i in range(tid, cap, step):
            _nodes(a, i)
    elif cutlass.const_expr(stage in (11, 12)):
        for p in range(tid, max(cap, surface), step):
            if cutlass.const_expr(stage == 12):
                if p < layout[0]:
                    idx = ids[p]
                    q, = local_arrays(1)
                    lattice_pos(idx, n, h, q)
                    for j in cutlass.range_constexpr(3):
                        grid_v[3 * idx + j] = (pos[3 * p + j] - q[j]) / dt
                if p == 0 and solver_status[2] != 0:
                    cute.arch.atomic_or(status.iterator, cutlass.Int32(256))
            if p < surface:
                _surface(a, p, stage == 12)
    elif cutlass.const_expr(stage == 13):
        for p in range(tid, count, step):
            if status[0] == 0:
                _gather(a, p)
    elif cutlass.const_expr(stage == 14):
        for p in range(tid, count, step):
            if status[0] == 0 and penetrations[p] != 0:
                _field_contact(a, p, False, True)
    else:
        for i in range(tid, cap, step):
            if valence[i] != 0:
                for j in cutlass.range_constexpr(3):
                    delta[3 * i + j] += correction[3 * i + j]


transfer = worker_kernel(_transfer, 128, *((i,) for i in range(16)))


@cute.kernel
def _cut(stage: cutlass.Constexpr, workers: cutlass.Int32, x: cute.Tensor,
         labels: cute.Tensor, side: cute.Tensor, lookup: cute.Tensor, report: cute.Tensor,
         px: cutlass.Float64, py: cutlass.Float64, pz: cutlass.Float64,
         nx: cutlass.Float64, ny: cutlass.Float64, nz: cutlass.Float64):
    # Build tentative labels first. A miss or capacity error preserves every field.
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if cutlass.const_expr(stage == 0):
        point, normal = (px, py, pz), (nx, ny, nz)
        for i in range(tid, cute.size(labels), workers * 128):
            distance = cutlass.Float64(0)
            for k in cutlass.range_constexpr(3):
                distance += (cutlass.Float64(x[3 * i + k]) - point[k]) * normal[k]
            h = cutlass.Int32(distance >= 0.0)
            side[i] = 2 * h - 1
            cute.arch.atomic_exch(lookup.iterator + 2 * labels[i] + h, cutlass.Int32(1))
    elif cutlass.const_expr(stage == 1):
        old, count = cutlass.Int32(0), cutlass.Int32(0)
        for k in range(0, cute.size(lookup), 2):
            old += cutlass.Int32(lookup[k] != 0 or lookup[k + 1] != 0)
            for b in cutlass.range_constexpr(2):
                if lookup[k + b] != 0:
                    lookup[k + b] = count
                    count += 1
        report[0] = 0 if count == old else count
    else:
        for i in range(tid, cute.size(labels), workers * 128):
            if report[0] > 0 and report[0] <= cute.size(lookup) // 2:
                labels[i] = lookup[2 * labels[i] + cutlass.Int32(side[i] > 0)]


@variants((0,), (1,), (2,))
@kernel_launcher(_cut)
@cute.jit
def cut(*args):
    a = cut.arguments(*args)
    threads = 1 if cutlass.const_expr(a.stage == 1) else 128
    _cut(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(threads, 1, 1), stream=a.stream)


def aot_exports():
    return kernel_exports("solver_mpm_transfer", transfer, cut)


def aot_arguments(function, choices):
    i = {"side", "lookup", "report", "ids", "mapping", "layout", "ints", "status", "solver_status", "embedding", "mapped",
         "labels", "skin", "prefix", "scan", "head", "owner", "links", "degree", "reach",
         "bins", "starts", "order", "slot", "penetrations", "valence", "adjacent"}
    u = {"mask"}
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in i else "u" if name in u else "f",
    ))
