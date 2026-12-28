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
def _sample_id(a, p, contact: cutlass.Constexpr = True):
    sample = p if a.particle != 0 else cutlass.Int32(-1)
    if cute.size(a.point_map) > 0:
        sample = a.point_map[p]
        if cutlass.const_expr(contact):
            if sample >= 0 and a.ints[a.ints[Field.collision_vertex_mask] + a.cap + sample] <= 0:
                sample = cutlass.Int32(-1)
    return sample


@cute.jit
def _recover(a, p, q, dist, radius, other, gap):
    now, = local_arrays(1)
    left_id, right_id = _sample_id(a, p), _sample_id(a, q)
    for b in cutlass.range_constexpr(3):
        now[b] = a.pos[3 * (a.cap + left_id) + b] - a.pos[3 * (a.cap + right_id) + b]
    current = cute.math.sqrt(dot(now, now))
    if gap < 0.0 and current > 0.0:
        for b in cutlass.range_constexpr(3):
            now[b] *= 1.0 / current
        left, rel = _normal_row(a, left_id, now, 1.0, current - dist, False, 0.0)
        right, rel = _normal_row(a, right_id, now, -1.0, rel, False, 0.0)
        deficit = a.dt * _separation(a, p, q, radius, other, gap) - rel
        if deficit > 0.0 and left + right > 0.0:
            impulse = deficit / (left + right)
            _normal_row(a, left_id, now, 1.0, rel, True, impulse)
            _normal_row(a, right_id, now, -1.0, rel, True, impulse)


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
                    a.penetrations[_sample_id(a, p)] = overlaps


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
                    if p < cute.size(a.penetrations):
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
        a.ints[flags + vertex] = (a.ints[flags + vertex] & ~1) | cutlass.Int32(live)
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
        sample = _sample_id(a, p, False)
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
              rigid_nodes: cutlass.Int32, h: cutlass.Float32, dt: cutlass.Float32,
              hardening: cutlass.Float32, gx: cutlass.Float32, gy: cutlass.Float32,
              gz: cutlass.Float32, x: cute.Tensor, v: cute.Tensor, F: cute.Tensor,
              G: cute.Tensor, mass: cute.Tensor, vol: cute.Tensor, jp: cute.Tensor,
              centers: cute.Tensor, grid_mass: cute.Tensor, target: cute.Tensor,
              grid_v: cute.Tensor, pos: cute.Tensor, world_target: cute.Tensor,
              velocity: cute.Tensor, initial: cute.Tensor, ids: cute.Tensor,
              mapping: cute.Tensor, layout: cute.Tensor, ints: cute.Tensor,
              status: cute.Tensor, solver_status: cute.Tensor, embedding: cute.Tensor,
              mapped: cute.Tensor, labels: cute.Tensor, skin: cute.Tensor, point_map: cute.Tensor,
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
        stage, workers, n, count, surface, cap, boundary, particle, fem, rigid_nodes, h, dt, hardening, gx, gy, gz, x, v,
        F, G, mass, vol, jp, centers, grid_mass, target, grid_v, pos, world_target, velocity,
        initial, ids, mapping, layout, ints, status, solver_status, embedding, mapped,
        labels, skin, point_map, scalars, weights, loaded, mask, prefix, scan, head, owner, links,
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
            if _sample_id(a, p) >= 0:
                _index(a, p)
    elif cutlass.const_expr(stage in (2, 3)):
        for p in range(tid, count, step):
            if status[0] == 0:
                if _sample_id(a, p) >= 0:
                    _field_contact(a, p, stage == 3, False)
                elif cutlass.const_expr(stage == 3):
                    for b in cutlass.range_constexpr(3):
                        impact[3 * p + b] = v[3 * p + b]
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
            layout[2] = min(live, cap) + fem + rigid_nodes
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
            sample = _sample_id(a, p)
            if status[0] == 0 and sample >= 0:
                if penetrations[sample] != 0:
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


@cute.kernel
def _project_load(stage: cutlass.Constexpr, workers: cutlass.Int32,
                  n: cutlass.Int32, h: cutlass.Float32, dt: cutlass.Float32,
                  first: cutlass.Int32, rigid: cutlass.Int32,
                  control: cute.Tensor, rows: cute.Tensor, ids: cute.Tensor,
                  coeff: cute.Tensor, state: cute.Tensor, area: cute.Tensor,
                  embedding: cute.Tensor, weights: cute.Tensor,
                  grid: cute.Tensor, grid_mass: cute.Tensor, x: cute.Tensor,
                  v: cute.Tensor, mass: cute.Tensor, labels: cute.Tensor, out: cute.Tensor):
    # Use the accepted contact rows and the exact adjoint of the embedding.
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if cutlass.const_expr(stage == 0):
        cap = cute.size(rows)
        for i in range(tid, control[1], workers * 128):
            slot = rows[i]
            if slot >= 0:
                external = cutlass.Boolean(False)
                for j in cutlass.range_constexpr(4):
                    external = external or ids[j * cap + slot] >= rigid
                if external:
                    scale = cutlass.Float32(1)
                    if cute.size(area) > 0:
                        scale = area[slot]
                    for j in cutlass.range_constexpr(4):
                        entry = j * cap + slot
                        p = ids[entry] - first
                        if p >= 0 and 4 * p < cute.size(weights) and coeff[entry] != 0.0:
                            for c in cutlass.range_constexpr(4):
                                at = 4 * p + c
                                node = embedding[at]
                                if weights[at] != 0.0 and grid_mass[node] > 0.0:
                                    w = scale * coeff[entry] * weights[at] / grid_mass[node]
                                    for k in cutlass.range_constexpr(3):
                                        cute.arch.atomic_add(grid.iterator + 3 * node + k, w * state[8 * slot + k])
    else:
        for p in range(tid, cute.size(mass), workers * 128):
            start, r, force = local_arrays(3)
            force.fill(0.0)
            for k in cutlass.range_constexpr(3):
                start[k] = x[3 * p + k] - dt * v[3 * p + k]
            m = n - 1
            base, valid = lattice(start, m, h, 0.5, r)
            field = cutlass.Int32(0)
            if cute.size(labels) > 0:
                field = labels[p]
            if valid:
                for c in range(8):
                    cell = base + offset3(c, m)
                    node = field * n * n * n + (cell // (m * m) * n + cell // m % m) * n + cell % m
                    w = shape(r, c) * (0.125 * mass[p])
                    for j in cutlass.range_constexpr(8):
                        idx = node + offset3(j, n)
                        for k in cutlass.range_constexpr(3):
                            force[k] += w * grid[3 * idx + k]
            for k in cutlass.range_constexpr(3):
                out[3 * p + k] = force[k]


project_load = worker_kernel(_project_load, 128, (0,), (1,))


@cute.jit
def _relative_work(a, p):
    # Radial differences remove translation and spin, including for bodies
    # sharing one velocity field. Only intact material neighbours contribute.
    u, d = local_arrays(2)
    u.fill(0.0)
    from enjade.assembly.local import eig3
    gram, axes = local_arrays(2, (3,3))
    gram.fill(0.0)
    for j in range(a.start[p], a.start[p + 1]):
        if a.rest[a.edge_id[j]] >= 0.0:
            q = a.neighbor[j]
            dv = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                d[k] = a.x[3*p+k] - a.x[3*q+k]
                dv += d[k] * (a.v[3*p+k] - a.v[3*q+k])
            scale = dv / max(dot(d, d), 1e-30)
            for k in cutlass.range_constexpr(3):
                u[k] += d[k] * scale
                for b in cutlass.range_constexpr(3):
                    gram[k,b] += d[k] * d[b] / max(dot(d,d), 1e-30)
    # Least-squares radial fit, including rank-deficient particle sheets.
    eig3(gram, axes)
    power = cutlass.Float32(0)
    for j in cutlass.range_constexpr(3):
        if gram[j,j] > 1e-5:
            f, speed = cutlass.Float32(0), cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                f += axes[k,j] * a.force[3*p+k]
                speed += axes[k,j] * u[k]
            power += f * speed / gram[j,j]
    return max(0.0, power) * a.dt


@cute.jit
def _witness(a, slot, fit: cutlass.Constexpr):
    # Use accepted witnesses before grid transfer smears the contact
    # footprint. The covariance includes the resolved span of a loaded edge.
    from enjade.contact.geometry import transform_point

    s = a.seed[1]-1
    q, speed, tangent, point, prior = local_arrays(5)
    prior.fill(0.0)
    q.fill(0.0)
    speed.fill(0.0)
    tangent.fill(0.0)
    count = cutlass.Int32(0)
    sign = cutlass.Float32(0)
    for j in cutlass.range_constexpr(4):
        entry = j*cute.size(a.rows)+slot
        vertex, w = a.ids[entry], a.coeff[entry]
        p = vertex-a.cap
        if vertex >= a.rigid and w != 0.0:
            for k in cutlass.range_constexpr(3):
                point[k] = a.pos[3*vertex+k]
            # Analytic IDs route the force but do not locate its witness.
            stride = cute.size(a.rows)
            if cute.size(a.data) >= 32*stride:
                owner = cutlass.Int32(a.data[(16+j)*stride+slot])-1
                if owner >= 0:
                    local, = local_arrays(1)
                    for k in cutlass.range_constexpr(3):
                        local[k] = a.data[(20+3*j+k)*stride+slot]
                    pose = view(a.pose, (1, cute.size(a.pose)//a.width, a.width))
                    if a.width == 12:
                        transform_point(pose, 0, owner, local, point, True)
                    else:
                        transform_point(pose, 0, owner, local, point)
            for k in cutlass.range_constexpr(3):
                q[k] += abs(w)*point[k]
                speed[k] += abs(w)*a.motion[3*(cute.size(a.groups)+vertex-a.rigid)+k]
                tangent[k] = point[k]-prior[k]
                prior[k] = point[k]
            count += 1
        if p >= 0 and p < cute.size(a.samples) and w != 0.0:
            same = a.owners[p] == a.owners[s]
            if p < cute.size(a.groups):
                same = a.groups[p] == a.groups[s]
            if same and a.samples[p] == a.samples[s]:
                sign += w
    if count > 0 and sign != 0.0:
        f = view(a.traction, (3,), offset=8*slot)
        load = abs(sign)*cute.math.sqrt(dot(f,f))
        if cute.size(a.area) > 0:
            load *= a.area[slot]
        d, = local_arrays(1)
        for k in cutlass.range_constexpr(3):
            d[k] = q[k]-a.x[3*s+k]
        r = dot(d,d)/(16.0*a.h*a.h)
        weight = load/(1.0+r*r)
        if cutlass.const_expr(fit):
            _profile(a, q, weight, True)
        else:
            span = cutlass.Float32(0)
            if count == 2:
                span = min(1.0, a.h*a.h/max(dot(tangent,tangent),1e-30))/12.0
            for i in cutlass.range_constexpr(3):
                cute.arch.atomic_add(a.moment.iterator+i, weight*speed[i])
                cute.arch.atomic_add(a.moment.iterator+3+i, weight*d[i])
                cute.arch.atomic_add(a.moment.iterator+16+i, weight*sign*f[i])
                for j in cutlass.range_constexpr(3):
                    value = d[i]*d[j]+span*tangent[i]*tangent[j]
                    cute.arch.atomic_add(a.moment.iterator+6+3*i+j, weight*value)
            cute.arch.atomic_add(a.moment.iterator+15, weight)


@cute.jit
def _profile(a, q, weight, fit: cutlass.Constexpr):
    u, v = cutlass.Float32(0), cutlass.Float32(0)
    for k in cutlass.range_constexpr(3):
        d = q[k]-a.frame[k]
        u += d*a.frame[3+k]
        v += d*a.frame[6+k]
    size = cute.size(a.profile)//2
    t = u/a.h + cutlass.Float32(size//2)
    j = cutlass.Int32(cute.math.floor(t))
    x, w = cutlass.Float32(0), cutlass.Float32(0)
    for k in cutlass.range_constexpr(2):
        b = j+k
        if b >= 0 and b < size:
            r = 1.0-abs(t-cutlass.Float32(b))
            if cutlass.const_expr(fit):
                cute.arch.atomic_add(a.profile.iterator+2*b, r*weight*v)
                cute.arch.atomic_add(a.profile.iterator+2*b+1, r*weight)
            else:
                x += r*a.profile[2*b]
                w += r*a.profile[2*b+1]
    return v-x/max(w,1e-30)


@cute.jit
def _patch_frame(a):
    from enjade.assembly.local import eig3
    from enjade.common.math import cross

    s = a.seed[1] - 1
    total = a.moment[15]
    if s >= 0 and total > 0.0:
        f, center, tangent, normal = local_arrays(4)
        cov, axes = local_arrays(2, (3,3))
        for k in cutlass.range_constexpr(3):
            f[k] = a.moment[k]/total - a.moment[19+k]/max(a.moment[22],1.0)
            center[k] = a.moment[3+k] / total
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                cov[i,j] = a.moment[6+3*i+j] / total - center[i]*center[j]
        eig3(cov, axes)
        best = cutlass.Int32(0)
        for k in cutlass.range_constexpr(1,3):
            if cov[k,k] > cov[best,best]:
                best = cutlass.Int32(k)
        for k in cutlass.range_constexpr(3):
            tangent[k] = axes[k,best]
        if dot(f,f) <= 1e-12:
            for k in cutlass.range_constexpr(3):
                f[k] = a.moment[16+k]/total
        cross(f, tangent, normal)
        # A point load or a collinear resultant has no resolved line of
        # action. Use the principal elastic stretch for the opening direction.
        if dot(normal, normal) <= 1e-8*dot(f,f) or cov[best,best] <= 1e-10*a.h*a.h:
            F = view(a.F, (3,3), offset=9*s)
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    cov[i,j] = 0.0
                    for k in cutlass.range_constexpr(3):
                        cov[i,j] += F[i,k]*F[j,k]
            eig3(cov, axes)
            best = cutlass.Int32(0)
            for k in cutlass.range_constexpr(1,3):
                if cov[k,k] > cov[best,best]:
                    best = cutlass.Int32(k)
            for k in cutlass.range_constexpr(3):
                normal[k] = axes[k,best]
                tangent[k] = axes[k,(best+1)%3]
        norm = cute.math.sqrt(dot(normal, normal))
        for k in cutlass.range_constexpr(3):
            a.frame[k] = a.x[3*s+k] + center[k]
            a.frame[3+k] = tangent[k]
            a.frame[6+k] = normal[k]/norm


@cute.jit
def _field_roots(a):
    # Each surviving cross-field bond connects two fields. Reduce their
    # small adjacency matrix, independent of the ordering of compacted bonds.
    n = a.used[0]
    for i in range(n):
        a.roots[i] = i
    for i in range(n):
        for j in range(i):
            if a.graph[i*cute.size(a.roots)+j] != 0:
                hi, lo = max(a.roots[i], a.roots[j]), min(a.roots[i], a.roots[j])
                if hi != lo:
                    for k in range(i+1):
                        if a.roots[k] == hi:
                            a.roots[k] = lo
    count = cutlass.Int32(0)
    for i in range(n):
        count += cutlass.Int32(a.roots[i] == i)
    a.events[2] = a.events[0]
    a.events[4] = count
    a.events[5+a.events[3]] = count
    a.events[3] += 1


@cute.kernel
def _fracture(stage: cutlass.Constexpr, workers: cutlass.Int32,
              dt: cutlass.Float32, cap: cutlass.Int32, h: cutlass.Float32,
              force: cute.Tensor, x: cute.Tensor, v: cute.Tensor, F: cute.Tensor,
              threshold: cute.Tensor, groups: cute.Tensor, start: cute.Tensor,
              neighbor: cute.Tensor, edge_id: cute.Tensor, edges: cute.Tensor,
              law0: cute.Tensor, owners: cute.Tensor, proxies: cute.Tensor,
              rows: cute.Tensor, control: cute.Tensor, ids: cute.Tensor, coeff: cute.Tensor,
              traction: cute.Tensor, area: cute.Tensor, pos: cute.Tensor, velocity: cute.Tensor,
              motion: cute.Tensor, data: cute.Tensor, pose: cute.Tensor, width: cutlass.Int32,
              rigid: cutlass.Int32, relaxation: cutlass.Float32, patch: cute.Tensor,
              moment: cute.Tensor, frame: cute.Tensor, profile: cute.Tensor,
              energy: cute.Tensor, seed: cute.Tensor, used: cute.Tensor, band: cute.Tensor,
              rest: cute.Tensor, share: cute.Tensor, degree: cute.Tensor,
              live: cute.Tensor, ends: cute.Tensor, law: cute.Tensor, adjacent: cute.Tensor,
              graph: cute.Tensor, roots: cute.Tensor, labels: cute.Tensor, samples: cute.Tensor,
              ints: cute.Tensor, totals: cute.Tensor, events: cute.Tensor, status: cute.Tensor,
              planes: cute.Tensor, vertices: cutlass.Int32):
    a = fracture.arguments(
        stage, workers, dt, cap, h, force, x, v, F, threshold, groups, start,
        neighbor, edge_id, edges, law0, owners, proxies,
        rows, control, ids, coeff, traction, area, pos, velocity, motion, data, pose, width, rigid,
        relaxation, patch, moment, frame, profile,
        energy, seed, used, band, rest, share, degree, live, ends, law, adjacent, graph,
        roots, labels, samples, ints, totals, events, status, planes, vertices, None,
    )
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    step = workers * 128
    count = cute.size(groups)
    if status[2] == 0:
        if cutlass.const_expr(stage == 0):
            for p in range(tid, cute.size(motion)//3, step):
                for k in cutlass.range_constexpr(3):
                    value = cutlass.Float32(0)
                    if p < count:
                        value = v[3*p+k]
                    else:
                        value = velocity[3*(rigid+p-count)+k]
                    motion[3*p+k] += relaxation*(value-motion[3*p+k])
            for p in range(tid, count, step):
                work = cutlass.Float32(0)
                f = view(force, (3,), offset=3*p)
                if dot(f, f) > 0.0:
                    work = _relative_work(a, p)
                patch[p] = work
                if work > 0.0:
                    energy[p] += work
                    cute.arch.atomic_add(totals.iterator, work)
                    ratio = energy[p] / threshold[p]
                    cute.arch.atomic_max(events.iterator+1, min(ratio, 1.0).bitcast(cutlass.Int32))
                    if band[p] == 0 and ratio >= 1.0:
                        cute.arch.atomic_max(seed.iterator, ratio.bitcast(cutlass.Int32))
        elif cutlass.const_expr(stage == 1):
            if seed[0] != 0 and used[0] < cute.size(roots):
                for p in range(tid, count, step):
                    if band[p] == 0 and patch[p] > 0.0:
                        if energy[p]/threshold[p] >= seed[0].bitcast(cutlass.Float32):
                            cute.arch.atomic_max(seed.iterator+1, p+1)
        elif cutlass.const_expr(stage in (2, 4)):
            s = seed[1]-1
            if s >= 0:
                for r in range(tid, control[1], step):
                    if rows[r] >= 0:
                        _witness(a, rows[r], stage == 4)
                if cutlass.const_expr(stage == 2):
                    for p in range(tid, count, step):
                        if groups[p] == groups[s] and samples[p] == samples[s]:
                            for k in cutlass.range_constexpr(3):
                                cute.arch.atomic_add(moment.iterator+19+k, motion[3*p+k])
                            cute.arch.atomic_add(moment.iterator+22, cutlass.Float32(1))
        elif cutlass.const_expr(stage == 3):
            if tid == 0:
                _patch_frame(a)
                seed[3] = live[0]+seed[1]
        elif cutlass.const_expr(stage == 5):
            s = seed[1]-1
            if s >= 0 and moment[15] > 0.0:
                for p in range(tid, count, step):
                    if groups[p] == groups[s] and samples[p] == samples[s]:
                        if _profile(a, view(x, (3,), offset=3*p), cutlass.Float32(0), False) < 0.0:
                            labels[p] = used[0]
            if tid == 0:
                live[0] = 0
        elif cutlass.const_expr(stage == 6):
            for e in range(tid, cute.size(rest) if seed[3] != 0 else 0, step):
                i, j = edges[2*e], edges[2*e+1]
                if labels[i] != labels[j] and rest[e] >= 0.0:
                    if rest[e] == 0.0:
                        d, = local_arrays(1)
                        for k in cutlass.range_constexpr(3):
                            d[k] = x[3*i+k] - x[3*j+k]
                        rest[e] = cute.math.sqrt(dot(d,d))
                    cute.arch.atomic_add(degree.iterator+i, cutlass.Int32(1))
                    cute.arch.atomic_add(degree.iterator+j, cutlass.Int32(1))
        elif cutlass.const_expr(stage == 7):
            for p in range(tid, count if seed[3] != 0 else 0, step):
                share[p] = energy[p]/cutlass.Float32(max(1, degree[p]))
                if degree[p] > 0:
                    energy[p] = 0.0
        elif cutlass.const_expr(stage == 8):
            for e in range(tid, cute.size(rest) if seed[3] != 0 else 0, step):
                if rest[e] > 0.0:
                    i, j = edges[2*e], edges[2*e+1]
                    d, = local_arrays(1)
                    for k in cutlass.range_constexpr(3):
                        d[k] = x[3*i+k] - x[3*j+k]
                    extension = max(0.0, cute.math.sqrt(dot(d,d)) - rest[e])
                    cost, stiffness = law0[2*e], law0[2*e+1]
                    elastic = 0.5 * stiffness * extension * extension
                    work = share[i] + share[j]
                    if work + elastic >= cost:
                        # Only charge the fracture cost once. Return surplus
                        # work to its original bank for the remaining front.
                        if work > 0.0:
                            refund = max(0.0, 1.0 - max(0.0, cost-elastic)/work)
                            cute.arch.atomic_add(energy.iterator+i, refund*share[i])
                            cute.arch.atomic_add(energy.iterator+j, refund*share[j])
                        rest[e] = -1.0
                        cute.arch.atomic_add(totals.iterator+1, cost)
                        cute.arch.atomic_add(events.iterator, cutlass.Int32(1))
                        if samples[i] == samples[j]:
                            cute.arch.atomic_exch(seed.iterator+2, cutlass.Int32(1))
        elif cutlass.const_expr(stage == 9):
            for e in range(tid, cute.size(rest) if seed[3] != 0 else 0, step):
                if rest[e] > 0.0:
                    i, j = edges[2*e], edges[2*e+1]
                    if samples[i] == samples[j] and seed[2] == 0:
                        rest[e] = 0.0
                    else:
                        hi, lo = max(labels[i], labels[j]), min(labels[i], labels[j])
                        if seed[2] == 0:
                            hi, lo = max(samples[i], samples[j]), min(samples[i], samples[j])
                        cute.arch.atomic_exch(graph.iterator+hi*cute.size(roots)+lo, cutlass.Int32(1))
                        slot = cute.arch.atomic_add(live.iterator, cutlass.Int32(1))
                        ends[2*slot], ends[2*slot+1] = i, j
                        law[2*slot], law[2*slot+1] = rest[e], law0[2*e+1]
                    cute.arch.atomic_add(energy.iterator+i, share[i])
                    cute.arch.atomic_add(energy.iterator+j, share[j])
        elif cutlass.const_expr(stage == 10):
            for p in range(tid, count if seed[1] != 0 or events[0] != events[2] else 0, step):
                if seed[2] == 0:
                    labels[p] = samples[p]
                else:
                    samples[p] = labels[p]
                    if owners[p] >= 0 and groups[p] == groups[seed[1]-1]:
                        cute.arch.atomic_exch(proxies.iterator+owners[p], cutlass.Int32(1))
                if events[0] != events[2]:
                    incident = cutlass.Int32(0)
                    for j in range(start[p], start[p+1]):
                        e = edge_id[j]
                        adjacent[count+1+j] = neighbor[j] if rest[e] > 0.0 else -1
                        if rest[e] != 0.0:
                            incident = 1
                    degree[p] = incident
        elif cutlass.const_expr(stage == 11):
            for p in range(tid, cute.size(owners), step):
                owner = owners[p]
                if owner >= 0:
                    active = (p < count) == (proxies[owner] != 0)
                    slot = ints[Field.collision_vertex_mask] + cap + p
                    # Hidden particles keep their radius in swept feasibility.
                    # Otherwise a compacted proxy may leave an invalid anchor
                    # for the first particle solve after it retires.
                    admission = cutlass.Int32(1) if active else cutlass.Int32(-1 if p < count else 0)
                    if ints[slot] != admission:
                        ints[slot] = admission
                        # Plane rows are indexed by vertex and bypass mesh retirement.
                        for plane in range(cute.size(planes) // vertices):
                            planes[plane * vertices + cap + p] = 0
        elif cutlass.const_expr(stage == 12):
            if tid == 0 and events[0] != events[2]:
                used[0] += seed[2]
                _field_roots(a)
        else:
            # Two incident patches sharing a transfer support feed the same
            # crack. Alternate buffers so a launch advances exactly one ring.
            if seed[2] != 0:
                src = degree if cutlass.const_expr(stage == 13) else band
                dst = band if cutlass.const_expr(stage == 13) else degree
                for p in range(tid, count, step):
                    incident = src[p]
                    for j in range(start[p], start[p+1]):
                        incident = max(incident, src[neighbor[j]])
                    dst[p] = incident


fracture = worker_kernel(_fracture, 128, *((i,) for i in range(15)))


@cute.kernel
def _publish_fields(workers: cutlass.Int32, labels: cute.Tensor, samples: cute.Tensor,
                    edges: cute.Tensor, band: cute.Tensor,
                    rest: cute.Tensor):
    # An explicit through fracture already paid for the entire section.
    # Keep the resident graph from reconnecting across that discontinuity.
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for e in range(tid, cute.size(rest), workers * 128):
        i, j = edges[2 * e], edges[2 * e + 1]
        if labels[i] != labels[j]:
            rest[e] = -1.0
            cute.arch.atomic_exch(band.iterator+i, cutlass.Int32(1))
            cute.arch.atomic_exch(band.iterator+j, cutlass.Int32(1))
    for p in range(tid, cute.size(labels), workers * 128):
        samples[p] = labels[p]


publish_fields = worker_kernel(_publish_fields, 128)


def aot_exports():
    return kernel_exports("solver_mpm_transfer", transfer, cut, project_load, fracture, publish_fields)


def aot_arguments(function, choices):
    i = {"planes", "groups", "start", "neighbor", "edge_id", "edges", "owners", "proxies", "graph", "seed", "used", "band", "live", "ends", "roots", "samples", "events", "control", "rows", "side", "lookup", "report", "ids", "mapping", "layout", "ints", "status", "solver_status", "embedding", "mapped",
         "labels", "skin", "point_map", "prefix", "scan", "head", "owner", "links", "degree", "reach",
         "bins", "starts", "order", "slot", "penetrations", "valence", "adjacent"}
    u = {"mask"}
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in i else "u" if name in u else "f",
    ))
