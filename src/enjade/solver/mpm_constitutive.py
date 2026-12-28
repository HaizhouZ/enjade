"""Signed deformation history repair and plastic return for MPM particles."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel
from enjade.common.math import cross, determinant, dot
from enjade.common.views import local_arrays


@cute.jit
def norm2(f):
    return dot(f[0, None], f[0, None]) + dot(f[1, None], f[1, None]) + dot(f[2, None], f[2, None])


@cute.jit
def _jacobi(f, v, stretch):
    # One-sided Jacobi. Columns of f retain the left singular vectors
    # multiplied by their respective stretches, including the signed frame.
    v.fill(0.0)
    for k in cutlass.range_constexpr(3):
        v[k, k] = 1.0
    sweep, changed = cutlass.Int32(0), cutlass.Boolean(True)
    while sweep < 8 and changed:
        changed = cutlass.Boolean(False)
        for p in cutlass.range_constexpr(2):
            for q in cutlass.range_constexpr(p + 1, 3):
                a, b, g = cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    a += f[k, p] * f[k, p]
                    b += f[k, q] * f[k, q]
                    g += f[k, p] * f[k, q]
                if abs(g) > 1e-7 * cute.math.sqrt(abs(a * b)):
                    u = (b - a) / (2.0 * g)
                    t = cute.math.copysign(1.0 / (abs(u) + cute.math.sqrt(1.0 + u * u)), u)
                    c = cute.math.rsqrt(1.0 + t * t)
                    s = t * c
                    for k in cutlass.range_constexpr(3):
                        x, y = f[k, p], f[k, q]
                        f[k, p], f[k, q] = x * c - y * s, x * s + y * c
                        x, y = v[k, p], v[k, q]
                        v[k, p], v[k, q] = x * c - y * s, x * s + y * c
                    changed = cutlass.Boolean(True)
        sweep += 1
    for j in cutlass.range_constexpr(3):
        stretch[j] = cute.math.sqrt(dot(f[None, j], f[None, j]))


@cute.jit
def _reconstruct(f, v, out):
    for i in cutlass.range_constexpr(3):
        for j in cutlass.range_constexpr(3):
            out[i, j] = dot(f[i, None], v[j, None])


@cute.jit
def _recover(f, out, mu, bulk):
    # Keep the largest two axes and recover the least stretched axis in
    # a proper frame. A rank-one state has no unique missing frame.
    v, = local_arrays(1, (3, 3))
    s, normal, axis = local_arrays(3)
    _jacobi(f, v, s)
    i = cutlass.Int32(1) if s[1] > s[0] else cutlass.Int32(0)
    if s[2] > s[i]:
        i = 2
    if s[i] < 1e-4:
        out.fill(0.0)
        for b in cutlass.range_constexpr(3):
            out[b, b] = 1.0
    else:
        j, k = (i + 1) % 3, (i + 2) % 3
        inv = 1.0 / s[i]
        for b in cutlass.range_constexpr(3):
            f[b, i] *= inv
        if s[j] < s[k]:
            j, k = k, j
        parity = 1.0 if j == (i + 1) % 3 else -1.0
        cross(f[None, i], f[None, j], normal)
        if dot(normal, normal) < 1e-14:
            s[j] = 1.0
            axis.fill(0.0)
            if abs(f[0, i]) > 0.8:
                axis[1] = 1.0
            else:
                axis[0] = 1.0
            cross(f[None, i], axis, normal)
        scale = parity * cute.math.rsqrt(dot(normal, normal))
        for b in cutlass.range_constexpr(3):
            f[b, k] = normal[b] * scale
        cross(f[None, k], f[None, i], axis)
        for b in cutlass.range_constexpr(3):
            f[b, j] = axis[b] * parity
        if s[i] * s[j] < 1e-4:
            s[j] = 1.0
        area = s[i] * s[j]
        s[k] = (bulk + mu) * area / (mu + bulk * area * area)
        for col in cutlass.range_constexpr(3):
            for b in cutlass.range_constexpr(3):
                f[b, col] *= s[col]
        _reconstruct(f, v, out)


@cute.jit
def _deviator(d):
    mean = (d[0] + d[1] + d[2]) / 3.0
    for k in cutlass.range_constexpr(3):
        d[k] -= mean
    return mean


@cute.jit
def _project(f, out, jac, param, jp, accumulated, limit, tension, slope, hardening, tensile, dilation, cap):
    mu, bulk, alpha = param[0], param[1] + param[0], param[2]
    pressure = jac * (bulk * (jac - 1.0) - mu)
    changed = cutlass.Boolean(False)
    increment = cutlass.Float32(0)
    elastic = cutlass.Boolean(False)
    if limit == 0.0 and jac < 1.0 and (cap == 0.0 or jac >= 1.0 - cap):
        # Elastic compression bypasses the sand SVD and bisection.
        gram, = local_arrays(1, (3, 3))
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                gram[i, j] = dot(f[i, None], f[j, None])
        avg = (gram[0, 0] + gram[1, 1] + gram[2, 2]) / 3.0
        for i in cutlass.range_constexpr(3):
            gram[i, i] -= avg
        elastic = mu * cute.math.sqrt(norm2(gram)) + 3.0 * alpha * (mu * avg + pressure) <= 0.0
    if not elastic:
        v, = local_arrays(1, (3, 3))
        s, d, squared = local_arrays(3)
        _jacobi(f, v, s)
        mean = cute.math.log(jac) / 3.0
        for i in cutlass.range_constexpr(3):
            d[i] = cute.math.log(s[i]) - mean
        if limit != 0.0:
            # Clay uses radial return in Hencky strain space. Snow clamps
            # the principal stretches independently.
            _deviator(d)
            norm = cute.math.sqrt(dot(d, d))
            if limit < 0.0:
                strength = -limit + slope * max(0.0, -3.0 * mean) + hardening * accumulated
                increment = max(0.0, (norm - strength) / (1.0 + hardening))
            volume = cutlass.Float32(1)
            for i in cutlass.range_constexpr(3):
                adjusted = s[i]
                if limit > 0.0:
                    adjusted = min(1.0 + tension, max(1.0 - limit, s[i]))
                else:
                    if increment > 0.0:
                        adjusted = cute.math.exp(mean + d[i] * (1.0 - increment / norm))
                    if tensile != 0.0:
                        adjusted = min(adjusted, cute.math.exp(tensile))
                changed = changed or adjusted != s[i]
                for b in cutlass.range_constexpr(3):
                    f[b, i] *= adjusted / s[i]
                volume *= adjusted
            if limit > 0.0 or tensile != 0.0:
                jp = jp * jac / volume
        else:
            trial = mean
            if cap != 0.0 and jac < 1.0 - cap:
                mean = cute.math.log(1.0 - cap) / 3.0
                pressure = (1.0 - cap) * (-bulk * cap - mu)
            apex = jac >= 1.0 or mu * cute.math.exp(2.0 * mean) + pressure >= 0.0
            lo, hi = cutlass.Float32(0), cutlass.Float32(1)
            if not apex:
                _deviator(d)
                for _ in range(24):
                    a = 0.5 * (lo + hi)
                    cm = mean - dilation * (1.0 - a) * cute.math.sqrt(dot(d, d)) / 3.0
                    cj = cute.math.exp(3.0 * cm)
                    if cap != 0.0 and cj < 1.0 - cap:
                        cj = 1.0 - cap
                        cm = cute.math.log(cj) / 3.0
                    cp = cj * (bulk * (cj - 1.0) - mu) if dilation != 0.0 else pressure
                    for k in cutlass.range_constexpr(3):
                        squared[k] = cute.math.exp(2.0 * (cm + a * d[k]))
                    avg = _deviator(squared)
                    if mu * cute.math.sqrt(dot(squared, squared)) + 3.0 * alpha * (mu * avg + cp) <= 0.0:
                        lo = a
                    else:
                        hi = a
            increment = (1.0 if apex else 1.0 - lo) * cute.math.sqrt(dot(d, d))
            if not apex and dilation > 0.0:
                mean -= dilation * increment / 3.0
            if cap != 0.0:
                mean = max(mean, cute.math.log(1.0 - cap) / 3.0)
            for i in cutlass.range_constexpr(3):
                scale = (1.0 if apex else cute.math.exp(mean + lo * d[i])) / s[i]
                for b in cutlass.range_constexpr(3):
                    f[b, i] *= scale
            jp *= jac if apex else cute.math.exp(3.0 * (trial - mean))
            changed = cutlass.Boolean(True)
        if changed:
            _reconstruct(f, v, out)
    return changed, jp, increment


@cute.kernel
def _stable_return(prepare: cutlass.Constexpr, workers: cutlass.Int32,
                   history: cute.Tensor, param: cute.Tensor, plastic: cute.Tensor,
                   status: cute.Tensor, skip: cute.Tensor, accum: cute.Tensor,
                   plasticity: cutlass.Int32, limit: cutlass.Float32,
                   tension: cutlass.Float32, slope: cutlass.Float32, hardening: cutlass.Float32,
                   tensile: cutlass.Float32, dilation: cutlass.Float32, cap: cutlass.Float32):
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for p in range(tid, cute.size(skip), workers * 128):
        if cutlass.const_expr(prepare):
            skip[p] = 0
        f, out = local_arrays(2, (3, 3))
        for i in cutlass.range_constexpr(3):
            for j in cutlass.range_constexpr(3):
                f[i, j] = history[9 * p + 3 * i + j]
        jac = determinant(f)
        write = cutlass.Boolean(False)
        if not cute.math.isfinite(norm2(f)) or not (abs(jac) < 1e10):
            cute.arch.atomic_or(status.iterator, cutlass.Int32(4))
        elif jac <= 1e-8:
            if cutlass.const_expr(prepare):
                skip[p] = 1
            _recover(f, out, param[0], param[0] + param[1])
            write = determinant(out) > 1e-8 and cute.math.isfinite(norm2(out))
            if not write:
                cute.arch.atomic_or(status.iterator, cutlass.Int32(4))
        else:
            if cutlass.const_expr(not prepare):
                if plasticity != 0 and skip[p] == 0:
                    changed, jp, increment = _project(
                        f, out, jac, param, plastic[p], accum[p], limit, tension,
                        slope, hardening, tensile, dilation, cap,
                    )
                    if changed:
                        write = (jp > 0.0 and cute.math.isfinite(jp)
                                 and determinant(out) > 0.0 and cute.math.isfinite(norm2(out)))
                        if write:
                            plastic[p] = jp
                            accum[p] += increment
                        else:
                            cute.arch.atomic_or(status.iterator, cutlass.Int32(4))
        if write:
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    history[9 * p + 3 * i + j] = out[i, j]


stable_return = worker_kernel(_stable_return, 128, (True,), (False,))


def aot_exports():
    return kernel_exports("solver_mpm_constitutive", stable_return)


def aot_arguments(function, choices):
    return tensor_arguments(function, choices, lambda name: (1, "i" if name in {"status", "skip"} else "f"))
