"""Local grid bounds for planes and mesh rows."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel
from enjade.common.fields import Field
from enjade.common.math import dot
from enjade.common.views import local_arrays, view
from enjade.solver.mpm_stencil import (
    div_down, lattice, lattice_pos, offset3, shape,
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


@cute.kernel
def _limits(stage: cutlass.Constexpr, workers: cutlass.Int32,
              cap: cutlass.Int32, surface: cutlass.Int32, planes: cutlass.Int32,
              stride: cutlass.Int32, n: cutlass.Int32,
              capacity: cutlass.Int32, normal_stride: cutlass.Int32,
              h: cutlass.Float32, gamma: cutlass.Float32, mapped: cute.Tensor,
              ints: cute.Tensor, w: cute.Tensor, alpha: cute.Tensor,
              plane: cute.Tensor, scalars: cute.Tensor, normal: cute.Tensor,
              coeff: cute.Tensor, q: cute.Tensor, delta: cute.Tensor,
              status: cute.Tensor, mapping: cute.Tensor, particles: cute.Tensor,
              count: cutlass.Int32, state: cute.Tensor):
    a = limits.arguments(
        stage, workers, cap, surface, planes, stride, n, capacity, normal_stride, h, gamma,
        mapped, ints, w, alpha, plane, scalars, normal, coeff, q, delta, status, mapping,
        particles, count, state, None,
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
        for i in range(tid, cap, step):
            for k in cutlass.range_constexpr(3):
                delta[3 * i + k] *= alpha[i].bitcast(cutlass.Float32)
    else:
        for i in range(tid, surface, step):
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


limits = worker_kernel(_limits, 128, *((i,) for i in range(6)))


def aot_exports():
    return kernel_exports("solver_mpm_limits", limits)


def aot_arguments(function, choices):
    i = {"mapped", "ints", "status", "mapping", "state"}
    u = {"alpha"}
    return tensor_arguments(function, choices, lambda name: (
        1, "i" if name in i else "u" if name in u else "f",
    ))
