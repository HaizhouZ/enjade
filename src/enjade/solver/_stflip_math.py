"""Three-component arithmetic shared by the ST-FLIP device stages."""

import cutlass
from cutlass import cute

from enjade.common import math
from enjade.common.math import dot


@cute.jit
def vec(x, y, z, scalar: cutlass.Constexpr = cutlass.Float32):
    v = cute.make_rmem_tensor(cute.make_layout((3,)), scalar)
    v[0], v[1], v[2] = scalar(x), scalar(y), scalar(z)
    # Build the SSA indexing layout before a vector enters divergent branches.
    result = v.load()
    _ = result[0]
    return result


@cute.jit
def read(data, i):
    return vec(data[3 * i], data[3 * i + 1], data[3 * i + 2], data.element_type)


@cute.jit
def write(data, i, x):
    for k in cutlass.range_constexpr(3):
        data[3 * i + k] = x[k]


@cute.jit
def add(data, i, x):
    for k in cutlass.range_constexpr(3):
        cute.arch.atomic_add(data.iterator + 3 * i + k, x[k])


@cute.jit
def unit(a):
    return vec(a == 0, a == 1, a == 2)


@cute.jit
def cross(a, b):
    out = cute.make_rmem_tensor(cute.make_layout((3,)), a.element_type)
    math.cross(a, b, out)
    return out.load()


@cute.jit
def norm(v):
    return cute.math.sqrt(dot(v, v))


@cute.jit
def sat(x):
    return min(1.0, max(0.0, x))


@cute.jit
def index(g, x, y, z):
    return x + g.nx * (y + g.ny * z)


@cute.jit
def count(g):
    return g.nx * g.ny * g.nz


@cute.jit
def tile_count(g):
    return ((g.nx + 7) // 8) * ((g.ny + 3) // 4) * ((g.nz + 3) // 4)


@cute.jit
def center(g, i):
    return vec(cutlass.Float32(i % g.nx) - 0.5, cutlass.Float32(i // g.nx % g.ny) - 0.5,
               cutlass.Float32(i // (g.nx * g.ny)) - 0.5) * g.h


@cute.jit
def at(g, p):
    x = min(g.nx - 1, max(0, cutlass.Int32(cute.math.floor(p[0] / g.h)) + 1))
    y = min(g.ny - 1, max(0, cutlass.Int32(cute.math.floor(p[1] / g.h)) + 1))
    z = min(g.nz - 1, max(0, cutlass.Int32(cute.math.floor(p[2] / g.h)) + 1))
    return index(g, x, y, z)


@cute.jit
def inside(g, i):
    x, y, z = i % g.nx, i // g.nx % g.ny, i // (g.nx * g.ny)
    return x > 0 and x < g.nx - 1 and y > 0 and y < g.ny - 1 and z > 0 and z < g.nz - 1


@cute.jit
def poly(x):
    p = max(1.0 - x * x, 0.0)
    return p * p * p


@cute.jit
def weight(x):
    return 1.30844116 * poly(x[0]) * poly(x[1]) * poly(x[2])


@cute.jit
def interp(x, t, b):
    return read(x, t[0]) * b[0] + read(x, t[1]) * b[1] + read(x, t[2]) * b[2]


@cute.jit
def wall_speed(g, t, b):
    return (interp(g.now, t, b) - interp(g.prev, t, b)) * (1.0 / g.dt)


@cute.jit
def react(g, t, b, impulse):
    for k in cutlass.range_constexpr(3):
        add(g.impulse, t[k], impulse * b[k])


@cute.jit
def hit(start, end, a, b, c):
    e, f, d = b - a, c - a, end - start
    n = cross(e, f)
    den = dot(d, n)
    valid = cutlass.Boolean(False)
    time, y, z = cutlass.Float32(0), cutlass.Float32(0), cutlass.Float32(0)
    if abs(den) >= 1e-18:
        u = dot(a - start, n) / den
        if u >= -1e-5 and u <= 1.00001:
            r = start - a + d * u
            inv = 1.0 / dot(n, n)
            y, z = dot(cross(r, f), n) * inv, dot(cross(e, r), n) * inv
            valid = y >= -1e-5 and z >= -1e-5 and y + z <= 1.00001
            time = sat(u)
    return valid, time, vec(1.0 - y - z, y, z)
