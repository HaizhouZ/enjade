"""Shared trilinear stencils and conservative spatial bounds for MPM."""

import cutlass
from cutlass import cute


@cute.extern(name="__nv_fmul_ru", overloaded=False)
def _mul_up(x: cutlass.Float32, y: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.extern(name="__nv_fadd_ru", overloaded=False)
def add_up(x: cutlass.Float32, y: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.extern(name="__nv_fsub_rd", overloaded=False)
def _sub_down(x: cutlass.Float32, y: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.extern(name="__nv_fdiv_rd", overloaded=False)
def div_down(x: cutlass.Float32, y: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.extern(name="__nv_fdiv_ru", overloaded=False)
def _div_up(x: cutlass.Float32, y: cutlass.Float32) -> cutlass.Float32:
    ...


@cute.jit
def bonded(a, p, q):
    found = cutlass.Boolean(False)
    if cute.size(a.adjacent) > 0:
        j = a.adjacent[p]
        while j < a.adjacent[p + 1] and not found:
            found = a.adjacent[j] == q
            j += 1
    return found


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
    out[0] = h * cutlass.Float32(idx // (n * n) % n)
    out[1] = h * cutlass.Float32(idx // n % n)
    out[2] = h * cutlass.Float32(idx % n)


@cute.jit
def publish_extent(a, p, r):
    bound = cutlass.Float32(_mul_up(r, cutlass.Float32(1.0 + 16 * 2**-23)))
    a.extent[p] = bound
    bits = cute.recast_ptr(a.reach.iterator, dtype=cutlass.Uint32)
    cute.arch.atomic_max(bits, bound.bitcast(cutlass.Uint32))


@cute.jit
def field_box(a, x, p, lo, hi):
    r = cutlass.Float32(add_up(a.extent[p], a.reach[0].bitcast(cutlass.Float32)))
    for b in cutlass.range_constexpr(3):
        left = cutlass.Float32(div_down(cutlass.Float32(_sub_down(x[b], r)), a.h))
        right = cutlass.Float32(_div_up(cutlass.Float32(add_up(x[b], r)), a.h))
        lo[b] = cutlass.Int32(min(cutlass.Float32(a.n - 1), max(0.0, left)))
        hi[b] = cutlass.Int32(min(cutlass.Float32(a.n - 1), max(0.0, right)))
