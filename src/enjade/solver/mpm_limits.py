"""Local grid bounds for planes, mesh rows, and inter-fragment motion."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.fields import Field
from enjade.common.math import dot
from enjade.common.views import local_arrays, view
from enjade.solver.mpm_stencil import (
    add_up, bonded, div_down, field_box, lattice, lattice_pos, offset3, publish_extent, shape,
)


@cute.extern(name="__nv_fmaf_rd", overloaded=False)
def _fma_down(x: cutlass.Float32, y: cutlass.Float32, z: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.jit
def _radius(a, i):
    return a.scalars[a.ints[Field.collision_thickness] + a.cap + i]


@cute.jit
def _support(a, i, n, direction, bound):
    closing = cutlass.Float32(0)
    for j in cutlass.range_constexpr(4):
        k = 4 * i + j
        idx = a.mapped[k]
        if idx >= 0:
            c = direction * a.w[k] * dot(n, view(a.delta, (3,), offset=3 * idx))
            if c > 0.0:
                closing += c
                if bound < 1.0:
                    cute.arch.atomic_min(a.alpha.iterator + idx, cutlass.Float32(bound).bitcast(cutlass.Uint32))
    return closing


@cute.jit
def _limit(gap, closing, gamma):
    bound = cutlass.Float32(1)
    if closing > 0.0 and gap < closing:
        f = cutlass.Float32(div_down(max(gap, 0.0), closing))
        bound = max(0.0, min(f * gamma, f - 1e-3))
    return bound


@cute.jit
def _plane(a, i):
    for j in range(a.planes):
        n = view(a.plane, (3,), offset=j * a.stride)
        gap = -a.plane[j * a.stride + 7] - _radius(a, i)
        for k in cutlass.range_constexpr(3):
            gap = cutlass.Float32(_fma_down(n[k], a.q[3 * (a.cap + i) + k], gap))
        if gap < 0.0:
            # An infeasible anchor freezes its entire interpolation stencil.
            for k in cutlass.range_constexpr(4):
                node = a.mapped[4 * i + k]
                if node >= 0:
                    cute.arch.atomic_min(a.alpha.iterator + node, cutlass.Uint32(0))
        else:
            b = _limit(gap, _support(a, i, n, -1.0, 1.0), a.gamma)
            if b < 1.0:
                _support(a, i, n, -1.0, b)


@cute.jit
def _interior(a, p):
    r, start = local_arrays(2)
    x = view(a.particles, (3,), offset=3 * p)
    base, valid = lattice(x, a.n, a.h, 0.0, r)
    if not valid:
        cute.arch.atomic_or(a.status.iterator + 2, cutlass.Int32(64))
    else:
        if cute.size(a.material) > 0:
            base += a.material[p] * a.n * a.n * a.n
        for j in range(a.planes):
            n = view(a.plane, (3,), offset=j * a.stride)
            gap, closing = dot(n, x) - a.plane[j * a.stride + 7], cutlass.Float32(0)
            nodes, = local_arrays(1, (8,), cutlass.Int32)
            weights, = local_arrays(1, (8,))
            for k in cutlass.range_constexpr(8):
                idx = base + offset3(k, a.n)
                i = a.mapping[idx]
                nodes[k] = i
                weights[k] = 0.0
                if i >= 0:
                    w = shape(r, k)
                    lattice_pos(idx, a.n, a.h, start)
                    for b in cutlass.range_constexpr(3):
                        gap += w * n[b] * (a.q[3 * i + b] - start[b])
                    weights[k] = -w * dot(n, view(a.delta, (3,), offset=3 * i))
                    closing += max(0.0, weights[k])
            f = _limit(gap, closing, a.gamma)
            if f < 1.0:
                for k in cutlass.range_constexpr(8):
                    if weights[k] > 0.0:
                        cute.arch.atomic_min(a.alpha.iterator + nodes[k], f.bitcast(cutlass.Uint32))


@cute.jit
def _mesh(a, idx):
    pair = a.ints[Field.dat_candidates] + 5 * idx
    edge = a.ints[pair] != 0
    n = view(a.normal, (3,), offset=a.normal_stride * idx)
    for h in range(4 if edge else 3):
        left = h // 2 if edge else 0
        right = 2 + h % 2 if edge else 1 + h
        p = a.ints[pair + 1 + left] - a.cap
        q = a.ints[pair + 1 + right] - a.cap
        lp, rq = p >= 0 and p < a.surface, q >= 0 and q < a.surface
        if lp or rq:
            cl = max(0.0, -a.coeff[8 * idx + 4 + left])
            cr = max(0.0, -a.coeff[8 * idx + 4 + right])
            if lp:
                cl = _support(a, p, n, -1.0, 1.0)
            if rq:
                cr = _support(a, q, n, 1.0, 1.0)
            b = _limit(a.coeff[8 * idx + h], cl + cr, a.gamma)
            if b < 1.0:
                if lp:
                    _support(a, p, n, -1.0, b)
                if rq:
                    _support(a, q, n, 1.0, b)


@cute.jit
def _index(a, i):
    key = cutlass.Int32(0)
    for k in cutlass.range_constexpr(3):
        key = key * a.n + max(0, min(a.n - 1, cutlass.Int32(a.q[3 * (a.cap + i) + k] / a.h)))
    # Only the lower field queries each pair. Field zero still publishes its extent.
    label = a.labels[i]
    if label > 0:
        cute.arch.atomic_max(a.owner.iterator + key, label)
        a.links[i] = cute.arch.atomic_exch(a.head.iterator + key, i)
    reach, = local_arrays(1)
    reach.fill(0.0)
    for j in cutlass.range_constexpr(4):
        at = 4 * i + j
        b = a.mapped[at]
        if b >= 0:
            for k in cutlass.range_constexpr(3):
                reach[k] += abs(a.w[at] * a.delta[3 * b + k])
    publish_extent(a, i, _radius(a, i) + cute.math.sqrt(dot(reach, reach)))


@cute.jit
def _pair(a, p):
    x = view(a.q, (3,), offset=3 * (a.cap + p))
    lo, hi = local_arrays(2, (3,), cutlass.Int32)
    field_box(a, x, p, lo, hi)
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                cell = (i * a.n + j) * a.n + k
                if a.owner[cell] > a.labels[p]:
                    q = a.head[cell]
                    while q >= 0:
                        if a.labels[q] > a.labels[p]:
                            d, = local_arrays(1)
                            for b in cutlass.range_constexpr(3):
                                d[b] = x[b] - a.q[3 * (a.cap + q) + b]
                            d2 = dot(d, d)
                            reach = cutlass.Float32(add_up(a.extent[p], a.extent[q]))
                            if not (d2 > reach * reach) and not bonded(a, p, q):
                                if not (d2 > 0.0):
                                    cute.arch.atomic_or(a.status.iterator + 2, cutlass.Int32(32))
                                else:
                                    dist = cute.math.sqrt(d2)
                                    for b in cutlass.range_constexpr(3):
                                        d[b] *= 1.0 / dist
                                    gap = dist - _radius(a, min(p, q)) - _radius(a, max(p, q))
                                    closing = _support(a, p, d, -1.0, 1.0) + _support(a, q, d, 1.0, 1.0)
                                    bound = _limit(gap, closing, a.gamma)
                                    if bound < 1.0:
                                        _support(a, p, d, -1.0, bound)
                                        _support(a, q, d, 1.0, bound)
                        q = a.links[q]


@cute.jit
def _external(a):
    external = cutlass.Boolean(False)
    if cute.size(a.control) != 0:
        external = a.control[1] != 0
    return external or (a.capacity != 0 and a.ints[Field.candidate_count] != 0)


@cute.jit
def _moment(out, value, coherent, emit):
    if coherent:
        for j in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> j)
    if emit:
        cute.arch.atomic_add(out, value)


@cute.jit
def _moments(a, i, d):
    mass, radius, field = a.mass[i], _radius(a, i), a.labels[i]
    row = a.residual.iterator + 10 * field
    coherent = cutlass.Boolean(False)
    if (i | 31) < a.surface:
        first = cute.arch.shuffle_sync(field, 0)
        coherent = cute.arch.vote_all_sync(first == field)
    emit = not coherent or i % 32 == 0
    _moment(row, mass, coherent, emit)
    bits = cute.recast_ptr(row, dtype=cutlass.Uint32)
    for b in cutlass.range_constexpr(3):
        x, now = a.particles[3 * i + b], a.q[3 * (a.cap + i) + b]
        pred = a.dt * (a.velocity[3 * i + b] + a.dt * (a.gx, a.gy, a.gz)[b])
        _moment(row + 1 + b, mass * (pred - ((now - x) + d[b])), coherent, emit)
        lo = min(min(x, x + pred), min(now, now + d[b])) - radius
        hi = max(max(x, x + pred), max(now, now + d[b])) + radius
        lower = max(lo, 0.0).bitcast(cutlass.Uint32)
        upper = max(hi, 0.0).bitcast(cutlass.Uint32)
        if coherent:
            lower = cute.arch.warp_redux_sync(lower, "umin")
            upper = cute.arch.warp_redux_sync(upper, "umax")
        if emit:
            cute.arch.atomic_min(bits + 4 + b, lower)
            cute.arch.atomic_max(bits + 7 + b, upper)


@cute.jit
def _islands(a):
    # All corrections are convex combinations of initial corrections.
    # Expand swept bounds by their maximum before merging adjacent fields.
    limit = cutlass.Float32(0)
    for i in range(a.fields):
        r = 10 * i
        if a.residual[r] > 0.0:
            for j in cutlass.range_constexpr(1, 4):
                limit = max(limit, abs(a.residual[r + j] / a.residual[r]))
    for i in range(a.fields):
        r = 10 * i
        if a.residual[r] != 0.0:
            for j in range(i):
                s = 10 * j
                overlap = a.residual[s] > 0.0
                for b in cutlass.range_constexpr(3):
                    lo = max(a.residual[r + 4 + b], a.residual[s + 4 + b])
                    hi = min(a.residual[r + 7 + b], a.residual[s + 7 + b])
                    overlap = overlap and lo <= hi + 2.0 * limit
                if overlap:
                    u, v = i, j
                    while a.parent[u] != u:
                        u = a.parent[u]
                    while a.parent[v] != v:
                        v = a.parent[v]
                    a.parent[max(u, v)] = min(u, v)
    for i in range(a.fields):
        k = a.parent[i]
        if k != i:
            k = a.parent[k]
            a.parent[i] = k
            for j in cutlass.range_constexpr(4):
                a.residual[10 * k + j] += a.residual[10 * i + j]


@cute.jit
def _translate(a, i, field):
    row = 10 * a.parent[field]
    if a.residual[row] > 0.0:
        for j in cutlass.range_constexpr(3):
            a.delta[3 * i + j] += a.residual[row + 1 + j] / a.residual[row]


@cute.kernel
def _limits(stage: cutlass.Constexpr, workers: cutlass.Int32,
              cap: cutlass.Int32, surface: cutlass.Int32, planes: cutlass.Int32,
              stride: cutlass.Int32, n: cutlass.Int32, fields: cutlass.Int32,
              capacity: cutlass.Int32, normal_stride: cutlass.Int32,
              h: cutlass.Float32, gamma: cutlass.Float32, mapped: cute.Tensor,
              labels: cute.Tensor, ints: cute.Tensor, head: cute.Tensor,
              owner: cute.Tensor, links: cute.Tensor, reach: cute.Tensor,
              extent: cute.Tensor, w: cute.Tensor, alpha: cute.Tensor,
              plane: cute.Tensor, scalars: cute.Tensor, normal: cute.Tensor,
              coeff: cute.Tensor, q: cute.Tensor, delta: cute.Tensor,
              status: cute.Tensor, mapping: cute.Tensor, material: cute.Tensor,
              particles: cute.Tensor, count: cutlass.Int32, ids: cute.Tensor,
              layout: cute.Tensor, parent: cute.Tensor, state: cute.Tensor,
              mass: cute.Tensor, residual: cute.Tensor, velocity: cute.Tensor,
              dt: cutlass.Float32, gx: cutlass.Float32, gy: cutlass.Float32,
              gz: cutlass.Float32, adjacent: cute.Tensor, roots: cute.Tensor,
              control: cute.Tensor):
    a = limits.arguments(
        stage, workers, cap, surface, planes, stride, n, fields, capacity, normal_stride, h, gamma, mapped, labels,
        ints, head, owner, links, reach, extent, w, alpha, plane, scalars, normal, coeff, q,
        delta, status, mapping, material, particles, count, ids, layout, parent, state, mass,
        residual, velocity, dt, gx, gy, gz, adjacent, roots, control, None,
    )
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    step = workers * 128
    if cutlass.const_expr(stage == 0):
        for i in range(tid, cap, step):
            alpha[i] = cutlass.Float32(1.0).bitcast(cutlass.Uint32)
    elif cutlass.const_expr(stage == 1):
        for i in range(tid, surface, step):
            if state[state[Field.collision_vertex_mask] + cap + i] != 0:
                _plane(a, i)
    elif cutlass.const_expr(stage == 2):
        for i in range(tid, count, step):
            _interior(a, i)
    elif cutlass.const_expr(stage == 3):
        live = ints[Field.candidate_count]
        if live < 0 or live > capacity:
            if tid == 0:
                cute.arch.atomic_or(status.iterator + 2, cutlass.Int32(32))
        else:
            for i in range(tid, live, step):
                _mesh(a, i)
    elif cutlass.const_expr(stage == 4):
        for i in range(tid, cute.size(labels), step):
            if state[state[Field.collision_vertex_mask] + cap + i] > 0:
                _index(a, i)
    elif cutlass.const_expr(stage == 5):
        for i in range(tid, cute.size(labels), step):
            if labels[i] != fields - 1 and state[state[Field.collision_vertex_mask] + cap + i] > 0:
                _pair(a, i)
    elif cutlass.const_expr(stage == 6):
        for i in range(tid, max(cap, fields), step):
            if i < cap:
                for k in cutlass.range_constexpr(3):
                    delta[3 * i + k] *= alpha[i].bitcast(cutlass.Float32)
            if cute.size(parent) > 0 and i < fields:
                if i == 0:
                    parent[fields] = cutlass.Int32(_external(a))
                if cute.size(roots) != 0:
                    parent[i] = roots[i]
                else:
                    parent[i] = i
                for j in cutlass.range_constexpr(10):
                    residual[10 * i + j] = float("inf") if cutlass.const_expr(4 <= j <= 6) else 0.0
    elif cutlass.const_expr(stage in (7, 8)):
        end = max(cap, surface) if cutlass.const_expr(stage == 7) else surface
        for i in range(tid, end, step):
            if cutlass.const_expr(stage == 7):
                if i < layout[0]:
                    if state[state[Field.particle_flags] + i] == 0:
                        cute.arch.atomic_exch(parent.iterator + fields, cutlass.Int32(1))
            if i < surface:
                d, = local_arrays(1)
                d.fill(0.0)
                for j in cutlass.range_constexpr(4):
                    at = 4 * i + j
                    k = mapped[at]
                    if k >= 0:
                        for b in cutlass.range_constexpr(3):
                            d[b] += w[at] * delta[3 * k + b]
                for b in cutlass.range_constexpr(3):
                    delta[3 * (cap + i) + b] = d[b]
                if cutlass.const_expr(stage == 7):
                    if not _external(a):
                        _moments(a, i, d)
    elif cutlass.const_expr(stage == 9):
        if tid == 0 and parent[fields] == 0:
            _islands(a)
    else:
        if parent[fields] == 0:
            for i in range(tid, max(cap, surface), step):
                if i < layout[0]:
                    _translate(a, i, ids[i] // (n * n * n))
                if i < surface:
                    _translate(a, cap + i, labels[i])


@variants(*((i,) for i in range(11)))
@kernel_launcher(_limits)
@cute.jit
def limits(*args):
    a = limits.arguments(*args)
    threads = 1 if cutlass.const_expr(a.stage == 9) else 128
    _limits(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(threads, 1, 1), stream=a.stream)


def aot_exports():
    return kernel_exports("solver_mpm_limits", limits)


def aot_arguments(function, choices):
    i = {"mapped", "labels", "ints", "head", "owner", "links", "reach", "status", "mapping",
         "material", "ids", "layout", "parent", "state", "adjacent", "roots", "control"}
    u = {"alpha"}
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in i else "u" if name in u else "f",
    ))
