"""Finite-thickness conservative advancement for fluid queries."""

import cutlass as c
from cutlass import cute

from enjade.common.math import cross, dot
from enjade.common.views import local_arrays
from enjade.contact.geometry import closest_triangle


@cute.jit
def triangle_interval(prev, now, tri, face, axis):
    lo, hi = c.Float32(float("inf")), c.Float32(-float("inf"))
    for j in c.range_constexpr(3):
        k = 3 * tri[3 * face + j] + axis
        lo = min(lo, min(prev[k], now[k]))
        hi = max(hi, max(prev[k], now[k]))
    return lo, hi


@cute.jit
def advance(t, gap, closing, iteration):
    # A plane at the current witnesses is valid until the first vertex
    # reaches it. Never certify the rest of the interval on exhaustion.
    clear = gap > 0. and gap >= closing * (1. - t)
    blocked = not clear and (gap <= 1.e-7 or iteration >= 32)
    if not clear and not blocked:
        t += 0.99 * gap / closing
    else:
        t = 1.
    return t, blocked


@cute.jit
def point_triangle(p, end, a, b, d, a1, b1, d1, radius):
    # Work in the translating point frame. The swept convex hull stays on
    # the far side of a supporting plane until the first vertex reaches it.
    x, y, z = a - p, b - p, d - p
    u, v, w = a1 - end, b1 - end, d1 - end
    origin, witness, bary, normal = local_arrays(4)
    origin.fill(0.0)
    normal.fill(0.0)
    bary.fill(0.0)
    t, depth = c.Float32(0), c.Float32(0)
    # A cached cell covers a full solid step. Reject inactive particle
    # segments with a tighter bound at the two CFL substep endpoints.
    for axis in c.range_constexpr(3):
        lo = min(min(x[axis], y[axis]), min(z[axis], min(u[axis], min(v[axis], w[axis]))))
        hi = max(max(x[axis], y[axis]), max(z[axis], max(u[axis], max(v[axis], w[axis]))))
        if lo > radius or hi < -radius:
            t = 1.0
    iteration = c.Int32(0)
    while t < 1.0 and iteration < 32:
        i, j, k = x + (u - x) * t, y + (v - y) * t, z + (w - z) * t
        closest_triangle(i, j, k, origin, witness, c.Float32, bary)
        dist = cute.math.sqrt(dot(witness, witness))
        if dist > 1e-12:
            for axis in c.range_constexpr(3):
                normal[axis] = -witness[axis] / dist
        elif iteration == 0:
            # A sample initially on a face has no distance gradient. Choose
            # the face normal opposing its relative motion.
            cross(j - i, k - i, normal)
            length = cute.math.sqrt(dot(normal, normal))
            if length > 0.0:
                sign = -1.0 if dot(normal, u * bary[0] + v * bary[1] + w * bary[2]) < 0 else 1.0
                for axis in c.range_constexpr(3):
                    normal[axis] *= sign / length
        # Use the minimum projected gap, including roundoff in the witness.
        gap = -max(dot(normal, i), max(dot(normal, j), dot(normal, k))) - radius
        closing = max(dot(normal, u - x), max(dot(normal, v - y), dot(normal, w - z)))
        iteration += 1
        t, blocked = advance(t, gap, closing, iteration)
        if blocked:
            # Continue tangential motion by projecting the endpoint against
            # the translating witness. Only inward displacement is removed.
            depth = max(0.0, radius + dot(normal, u * bary[0] + v * bary[1] + w * bary[2]))
    return depth, normal.load(), bary.load()
