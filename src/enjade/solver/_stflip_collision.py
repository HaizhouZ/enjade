"""Swept point against a linearly moving triangular wall."""

import cutlass
from cutlass import cute

from enjade.common.math import dot
from enjade.contact.accd import point_triangle, triangle_interval
from enjade.solver._stflip_math import at, center, react, read, vec, wall_speed


@cute.jit
def _motion(g, k):
    return read(g.now, k) - read(g.prev, k)


@cute.jit
def _vertex(g, k, t):
    return read(g.prev, k) + _motion(g, k) * t


@cute.jit
def constrain(g, start, end, velocity, t0, t1, feedback: cutlass.Constexpr):
    if g.nt != 0:
        iteration = cutlass.Int32(0)
        first = g.head[at(g, start)]
        running = first >= 0
        while iteration < 4 and running:
            best, depth = cutlass.Int32(-1), cutlass.Float32(0)
            normal, bary, wall = vec(0, 0, 0), vec(0, 0, 0), vec(0, 0, 0)
            link = first
            while link >= 0:
                tri = g.links[2 * link]
                face = read(g.tri, tri)
                d, n, w = point_triangle(
                    start, end,
                    _vertex(g, face[0], t0), _vertex(g, face[1], t0), _vertex(g, face[2], t0),
                    _vertex(g, face[0], t1), _vertex(g, face[1], t1), _vertex(g, face[2], t1),
                    g.radius,
                )
                if d > depth:
                    depth, best = d, tri
                    normal, bary, wall = n, w, wall_speed(g, face, w)
                link = g.links[2 * link + 1]
            if best < 0:
                running = False
            else:
                end = end + normal * (depth + 1e-7)
                dv = normal * min(0.0, dot(velocity - wall, normal))
                if cutlass.const_expr(feedback):
                    react(g, read(g.tri, best), bary, dv * (1000.0 * g.dp * g.dp * g.dp))
                velocity = velocity - dv
            iteration += 1
    projected = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    result = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for a in cutlass.range_constexpr(3):
        p, speed = end[a], velocity[a]
        high = (g.bx, g.by, g.bz)[a] - g.radius
        if p < g.radius:
            p, speed = g.radius, max(speed, 0.0)
        if p > high:
            p, speed = high, min(speed, 0.0)
        projected[a], result[a] = p, speed
    return projected.load(), result.load()


@cute.jit
def near_mesh(g, p):
    cell = at(g, p)
    link = g.head[cell]
    nearby = cutlass.Boolean(False)
    while link >= 0 and not nearby:
        nearby = True
        if g.cache != 0:
            tri = g.links[2 * link]
            x = center(g, cell)
            for a in cutlass.range_constexpr(3):
                lo, hi = triangle_interval(g.prev, g.now, g.tri, tri, a)
                d = g.radius + 1.05 * g.h
                if x[a] < lo - d or x[a] > hi + d:
                    nearby = False
        link = g.links[2 * link + 1]
    return nearby
