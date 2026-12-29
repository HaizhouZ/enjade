"""Shared trilinear stencils and conservative spatial bounds for MPM."""

import cutlass
from cutlass import cute


@cute.extern(name="__nv_fdiv_rd", overloaded=False)
def div_down(x: cutlass.Float32, y: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.jit
def offset3(c, n):
    return ((c >> 2) * n + ((c >> 1) & 1)) * n + (c & 1)


@cute.jit
def shape(r, c):
    return ((r[0] if (c & 4) != 0 else 1.0 - r[0]) *
            (r[1] if (c & 2) != 0 else 1.0 - r[1]) *
            (r[2] if (c & 1) != 0 else 1.0 - r[2]))


@cute.jit
def lattice(x, n, h, shift, r):
    base, valid = cutlass.Int32(0), cutlass.Boolean(True)
    for j in cutlass.range_constexpr(3):
        u = x[j] / h - shift
        valid = valid and u >= 0.0 and u < cutlass.Float32(n - 1)
        b = cutlass.Int32(u)
        base = base * n + b
        r[j] = u - cutlass.Float32(b)
    return base, valid


@cute.jit
def lattice_pos(idx, n, h, out):
    out[0] = h * cutlass.Float32(idx // (n * n))
    out[1] = h * cutlass.Float32(idx // n % n)
    out[2] = h * cutlass.Float32(idx % n)
