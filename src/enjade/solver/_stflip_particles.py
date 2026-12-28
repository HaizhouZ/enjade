"""Space-time sampling, advection and unilateral density projection."""

import cutlass
from cutlass import cute

from enjade.common.math import dot
from enjade.solver._stflip_collision import constrain, near_mesh
from enjade.solver._stflip_math import (
    at, count, index, norm, react, read, sat, unit, vec, weight, write,
)


@cute.jit
def _jitter(x):
    x ^= x >> 16
    x *= cutlass.Uint32(0x7feb352d)
    x ^= x >> 15
    x *= cutlass.Uint32(0x846ca68b)
    x ^= x >> 16
    return cutlass.Float32(x >> 8) * 5.960464477539063e-8 - 0.5


@cute.jit
def _sample(g, pos, fallback, delta, feedback: cutlass.Constexpr):
    # Renormalize within the resolved free surface band. The fallback
    # transports a particle in free flight outside the stencil.
    x = pos * (1.0 / g.h) + 0.5
    out = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    change = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    out.store(fallback)
    change.store(delta)
    for a in range(3):
        p = x + unit(a) * 0.5
        l = cutlass.Int32(cute.math.floor(p[0]))
        m = cutlass.Int32(cute.math.floor(p[1]))
        n = cutlass.Int32(cute.math.floor(p[2]))
        w, total, diff = cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0)
        for k in range(8):
            u, b, c = l + (k & 1), m + ((k >> 1) & 1), n + (k >> 2)
            if u >= 0 and b >= 0 and c >= 0 and u < g.nx and b < g.ny and c < g.nz:
                j = index(g, u, b, c)
                f = 27 * j + 9 * a
                bary = read(g.faces, 9 * j + 3 * a + 2)
                absent = g.sparse != 0 and g.face_ids[f + 5] == 0 and dot(bary, bary) == 0
                if g.faces[f] > 1e-9 or (g.faces[f + 4] == 0 and not absent):
                    t = weight(p - vec(u, b, c))
                    total += t * g.faces[f + 3]
                    w += t
                    diff += t * (g.faces[f + 3] - g.faces[f + 2])
        if w > 1e-6:
            out[a] = total / w
            if cutlass.const_expr(feedback):
                change[a] = diff / w
                if g.nt != 0:
                    for k in range(8):
                        u, b, c = l + (k & 1), m + ((k >> 1) & 1), n + (k >> 2)
                        if u >= 0 and b >= 0 and c >= 0 and u < g.nx and b < g.ny and c < g.nz:
                            j = index(g, u, b, c)
                            f = 27 * j + 9 * a
                            bary = read(g.faces, 9 * j + 3 * a + 2)
                            tri = g.face_ids[f + 5]
                            if tri >= 0 and dot(bary, bary) != 0:
                                t = weight(p - vec(u, b, c)) / w
                                dv = g.faces[f + 2] + g.dt * vec(g.gx, g.gy, g.gz)[a] - g.faces[f + 3]
                                react(g, read(g.tri, tri), bary, unit(a) * (dv * t * 1000.0 * g.dp * g.dp * g.dp))
    return out.load(), change.load()


@cute.jit
def _velocity(g, x, v):
    speed, _ = _sample(g, x, v, v, False)
    return speed


@cute.jit
def advect(g, i):
    x, v = read(g.x, i), read(g.v, i)
    dv = vec(g.gx, g.gy, g.gz) * g.dt
    pic, dv = _sample(g, x, v + dv, dv, True)
    v = pic * (1.0 - g.flip) + (v + dv) * g.flip
    cfl = sat(norm(v) * g.dt / g.h)
    gamma = g.gamma * cfl * cfl * (3.0 - 2.0 * cfl)
    if g.nt != 0:
        if near_mesh(g, x):
            gamma = 0.0
    seed = cutlass.Uint32(i) + cutlass.Uint32(g.stats[3]) * cutlass.Uint32(0x9e3779b9) + cutlass.Uint32(g.seed)
    dt = min(2.0 * g.dt, max(0.0, g.dt + g.lag[i] + g.dt * gamma * _jitter(seed)))
    lag = g.dt + g.lag[i] - dt
    time, sub = cutlass.Float32(0), cutlass.Int32(0)
    while sub == 0 or (time < dt - 1e-9 and sub <= 128):
        speed = pic
        if sub != 0:
            speed = _velocity(g, x, v)
        step = min(dt - time, 0.42 * g.h / max(norm(speed), 1e-8))
        mid = _velocity(g, x + speed * (0.5 * step), v)
        step = min(step, 0.45 * g.h / max(norm(mid), 1e-8))
        t0 = time / dt if dt > 0 else 0.0
        t1 = (time + step) / dt if dt > 0 else 1.0
        x, v = constrain(g, x, x + mid * step, v, t0, t1, True)
        time += step
        sub += 1
    if sub > 128:
        cute.arch.atomic_or(g.stats.iterator + 2, cutlass.Int32(2))
    elif not cute.math.isfinite(dot(x, x) + dot(v, v)):
        cute.arch.atomic_or(g.stats.iterator + 2, cutlass.Int32(4))
    else:
        write(g.x, i, x)
        write(g.v, i, v)
        g.lag[i] = lag


@cute.jit
def _synced(g, i):
    x = read(g.x, i)
    if g.balanced != 0:
        x = x + read(g.v, i) * g.lag[i]
    return x


@cute.jit
def bin_water(g, i):
    cell = at(g, _synced(g, i))
    g.active[count(g) + i] = cute.arch.atomic_exch(g.active.iterator + cell, i)


@cute.jit
def shift(g, i, solve: cutlass.Constexpr):
    # Normalize poly6 at support 2 dp on the reference cubic lattice.
    base = cutlass.Float32(1.0 / (1 + 6 * 0.75**3 + 12 * 0.125 + 8 * 0.015625))
    x, delta = _synced(g, i), vec(0, 0, 0)
    origin = at(g, x)
    reach = 2 if g.balanced != 0 and 2.0 * g.dp > g.h else 1
    density, den, inv = base, cutlass.Float32(0), 1.0 / (4.0 * g.dp * g.dp)
    for z in range(-reach, reach + 1):
        for y in range(-reach, reach + 1):
            for a in range(-reach, reach + 1):
                cell = origin + index(g, a, y, z)
                if cell >= 0 and cell < count(g) and abs(cell % g.nx - origin % g.nx) <= reach and abs(cell // g.nx % g.ny - origin // g.nx % g.ny) <= reach:
                    j = g.active[cell]
                    while j >= 0:
                        if j != i:
                            d = x - _synced(g, j)
                            length = dot(d, d)
                            if g.balanced == 0:
                                if length < g.dp * g.dp and length > 1e-18 and abs(g.lag[i] - g.lag[j]) <= 1e-6 * g.dt:
                                    delta = delta + d * (0.3 * (g.dp * cute.math.rsqrt(length) - 1.0))
                            else:
                                w = 1.0 - length * inv
                                if w > 0:
                                    grad = d * (-6.0 * base * w * w * inv)
                                    if cutlass.const_expr(solve):
                                        density += base * w * w * w
                                        den += dot(grad, grad)
                                        delta = delta + grad
                                    else:
                                        delta = delta + grad * (g.multiplier[i] + g.multiplier[j])
                        j = g.active[count(g) + j]
    if cutlass.const_expr(solve):
        g.multiplier[i] = -max(0.0, density - 1.0) / max(den + dot(delta, delta), 1e-6 * inv)
    else:
        write(g.render, i, delta * min(1.0, 0.22 * g.dp / max(norm(delta), 1e-10)))


@cute.jit
def move_samples(g, i):
    x, v = read(g.x, i), read(g.v, i)
    end, _ = constrain(g, x, x + read(g.render, i), v, 1.0, 1.0, False)
    write(g.x, i, end)


@cute.jit
def export_samples(g, i):
    # Undo jitter at the accepted solid pose without a second impulse.
    x, v = read(g.x, i), read(g.v, i)
    left = abs(g.lag[i])
    sign = -1.0 if g.lag[i] < 0 else 1.0
    k = cutlass.Int32(0)
    while k < 128 and left > 1e-9:
        u = _velocity(g, x, v) * sign
        step = min(left, 0.45 * g.h / max(norm(u), 1e-8))
        x, _ = constrain(g, x, x + u * step, v, 1.0, 1.0, False)
        left -= step
        k += 1
    write(g.render, i, x)
