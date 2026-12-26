"""MAC boundary data, capillarity, diffusion, pressure connectivity and projection."""

import cutlass
from cutlass import cute

from enjade.aot.backend import atomic_cas
from enjade.common.math import dot
from enjade.solver._stflip_math import (
    center, count, cross, hit, index, inside, interp, norm, react, read, sat, unit, vec, wall_speed, write,
)
from enjade.solver.pcg_vectors import reduce


@cute.jit
def system_rhs(g, i):
    if inside(g, i) and (g.air_density != 0 or g.cells[6 * i] >= 0.5 * g.eta):
        diag, r = cutlass.Float32(0), cutlass.Float32(0)
        for a in cutlass.range_constexpr(3):
            f = 27 * i + 9 * a
            high = f + 27 * (1, g.nx, g.nx * g.ny)[a]
            diag += g.faces[f + 4] + g.faces[high + 4]
            r += g.faces[f + 3] - g.faces[high + 3]
        if diag > 0:
            inv = 1.0 / diag
            g.cells[6 * i + 5] = inv
            g.cells[6 * i + 2] = r
            g.cells[6 * i + 3] = r * inv
            g.active[count(g) + i] = i
            slot = cute.arch.atomic_add(g.stats.iterator, cutlass.Int32(1))
            g.active[slot] = i


@cute.jit
def _root(parent, i):
    running = cutlass.Boolean(True)
    while i != 0 and running:
        j = cute.arch.atomic_add(parent + i, cutlass.Int32(0))
        running = j != i
        i = j
    return i


@cute.jit
def _unite(parent, i, j):
    running = cutlass.Boolean(True)
    while running:
        i, j = _root(parent, i), _root(parent, j)
        if i == j:
            running = False
        else:
            hi = max(i, j)
            running = atomic_cas(parent + hi, hi, min(i, j)) != hi


@cute.jit
def connected(g, tid, threads, op: cutlass.Constexpr):
    # Parent zero denotes air. Subtract the mean and fix the nullspace
    # of each sealed component before warm-start acceptance.
    size = count(g)
    parent = g.active.iterator + size
    total = cutlass.Float32(0)
    for k in range(tid, g.stats[0], threads):
        j = g.active[k]
        if cutlass.const_expr(op == "components"):
            for a in cutlass.range_constexpr(3):
                d = (1, g.nx, g.nx * g.ny)[a]
                f = 27 * j + 9 * a + 4
                if g.faces[f] > 0:
                    _unite(parent, j, j - d if g.cells[6 * (j - d) + 5] > 0 else 0)
                if g.faces[f + 27 * d] > 0 and g.cells[6 * (j + d) + 5] == 0:
                    _unite(parent, j, cutlass.Int32(0))
        else:
            root = _root(parent, j)
            if cutlass.const_expr(op == "sum_sealed"):
                if root != 0:
                    cute.arch.atomic_add(g.cells.iterator + 6 * root + 4, g.cells[6 * j + 2])
                    cute.arch.atomic_add(g.cells.iterator + 6 * root + 1, cutlass.Float32(1))
            else:
                c = 6 * j
                if root != 0:
                    g.cells[c + 2] -= g.cells[6 * root + 4] / g.cells[6 * root + 1]
                    if j == root:
                        g.cells[c + 5], g.cells[c + 2] = 0.0, 0.0
                    g.cells[c + 3] = g.cells[c + 5] * g.cells[c + 2]
                total += g.cells[c + 3] * g.cells[c + 2]
    if cutlass.const_expr(op == "gauge"):
        reduce(total, g.sums, 4)


@cute.jit
def _gas_sample(g, pos, axis):
    p = pos * (1.0 / g.h) + 0.5 + unit(axis) * 0.5
    l = cutlass.Int32(cute.math.floor(p[0]))
    m = cutlass.Int32(cute.math.floor(p[1]))
    n = cutlass.Int32(cute.math.floor(p[2]))
    u = cutlass.Float32(0)
    for k in range(8):
        x, y, z = l + (k & 1), m + ((k >> 1) & 1), n + (k >> 2)
        w = (1.0 - abs(p[0] - x)) * (1.0 - abs(p[1] - y)) * (1.0 - abs(p[2] - z))
        j = index(g, max(1, min(x, g.nx - 2 + cutlass.Int32(axis == 0))),
                  max(1, min(y, g.ny - 2 + cutlass.Int32(axis == 1))),
                  max(1, min(z, g.nz - 2 + cutlass.Int32(axis == 2))))
        u += w * g.air[3 * j + axis]
    return u


@cute.jit
def _gas_velocity(g, p):
    return vec(_gas_sample(g, p, 0), _gas_sample(g, p, 1), _gas_sample(g, p, 2))


@cute.jit
def normalize(g, i):
    gravity = vec(g.gx, g.gy, g.gz)
    for a in range(3):
        f = 27 * i + 9 * a
        d = 1 if a == 0 else (g.nx if a == 1 else g.nx * g.ny)
        j = i - d
        mass = g.faces[f]
        old = g.faces[f + 1] / mass if mass > 1e-9 else 0.0
        g.faces[f + 2] = old
        g.face_ids[f + 5] = -1
        if not inside(g, i) or j < 0 or not inside(g, j):
            g.faces[f + 3] = 0.0
        else:
            water = sat(mass / g.eta)
            if g.air_density > 0:
                rho = water + (1.0 - water) * g.air_density
                if water < 1:
                    p = center(g, i) - unit(a) * (0.5 * g.h)
                    mid = p - _gas_velocity(g, p) * (0.5 * g.dt)
                    gas = _gas_sample(g, p - _gas_velocity(g, mid) * g.dt, a)
                    old = (water * old + (1.0 - water) * g.air_density * gas) / rho
                    g.faces[f + 2] = old
                g.faces[f + 4] = 1.0 / rho
            else:
                g.faces[f + 4] = 1.0 / max(0.05, water)
            g.faces[f + 3] = old + g.dt * gravity[a]
            if g.nt != 0 and (g.air_density != 0 or g.cells[6 * i] != 0 or g.cells[6 * j] != 0 or mass != 0):
                x, y = center(g, i), center(g, j)
                nearest = cutlass.Float32(2)
                link = g.head[i]
                while link >= 0:
                    tri = g.links[2 * link]
                    t = read(g.tri, tri)
                    valid, u, bary = hit(x, y, read(g.prev, t[0]), read(g.prev, t[1]), read(g.prev, t[2]))
                    if valid and abs(u - 0.5) < nearest:
                        nearest = abs(u - 0.5)
                        g.face_ids[f + 5] = tri
                        write(g.faces, 9 * i + 3 * a + 2, bary)
                        g.faces[f + 4] = 0.0
                        g.faces[f + 3] = wall_speed(g, t, bary)[a]
                    link = g.links[2 * link + 1]


@cute.jit
def _face_normal(g, t):
    a = read(g.prev, t[0])
    return cross(read(g.prev, t[1]) - a, read(g.prev, t[2]) - a)


@cute.jit
def project(g, i):
    upper = g.cells[6 * i + 1] if g.cells[6 * i + 5] != 0 else 0.0
    if g.warm_start != 0:
        g.warm[i] = upper
    for a in cutlass.range_constexpr(3):
        j = i - (1, g.nx, g.nx * g.ny)[a]
        if j >= 0:
            f = 27 * i + 9 * a
            dp = (g.cells[6 * j + 1] if g.cells[6 * j + 5] != 0 else 0.0) - upper
            g.faces[f + 3] += g.faces[f + 4] * dp
            if g.air_density != 0:
                g.air[3 * i + a] = g.faces[f + 3]
            bary = read(g.faces, 9 * i + 3 * a + 2)
            if g.face_ids[f + 5] >= 0 and g.nt != 0 and dot(bary, bary) > 0:
                t = read(g.tri, g.face_ids[f + 5])
                if dp != 0:
                    react(g, t, bary, unit(a) * (1000.0 * g.h * g.h * g.h * dp))
                normal = _face_normal(g, t)
                fraction = normal[a] * normal[a] / max(dot(normal, normal), 1e-24)
                if fraction < 0.995:
                    g.faces[f + 3] = g.faces[f + 2] + g.dt * (g.gx, g.gy, g.gz)[a]


@cute.jit
def columns(g, i):
    # Each segment starts at a horizontal bed. A second wall above the
    # liquid prevents this segment from providing a free-surface height.
    dz = g.nx * g.ny
    bottom = 27 * i + 18
    if inside(g, i) and g.cells[6 * i] > 0 and g.faces[bottom + 4] <= 0:
        bed = cutlass.Float32(0)
        bary = read(g.faces, 9 * i + 8)
        valid = i < 2 * dz
        if g.face_ids[bottom + 5] >= 0 and g.nt != 0 and dot(bary, bary) > 0:
            t = read(g.tri, g.face_ids[bottom + 5])
            normal = _face_normal(g, t)
            valid = normal[2] * normal[2] >= 0.999 * dot(normal, normal)
            bed = interp(g.prev, t, bary)[2]
        k = i
        top, weight = cutlass.Float32(0), cutlass.Float32(0)
        projected = cutlass.Boolean(False)
        running = valid
        while running and k + dz < count(g):
            mass = g.cells[6 * k]
            if mass == 0 and k > i:
                running = False
            else:
                projected = projected or mass >= 0.5 * g.eta
                top += g.moments[k] + (center(g, k)[2] - bed) * mass
                weight += mass
                k += dz
                if g.faces[27 * k + 22] == 0:
                    running = False
                    valid = False
        top = bed + 2.0 * top / max(weight, 1e-8)
        if valid and top > bed:
            for j in range(i, k + 1, dz):
                g.field[4 * j] = top
                g.field[4 * j + 1] = bed
                g.field[4 * j + 2] = weight if projected else 0.0
                g.field[4 * j + 3] = 0.0


@cute.jit
def surface_height(g, i):
    height = g.field[4 * i]
    if inside(g, i) and height != 0:
        total, w = cutlass.Float32(0), cutlass.Float32(0)
        for a in range(-2, 3):
            for b in range(-2, 3):
                j = i + index(g, a, b, 0)
                if j >= 0 and j < count(g) and inside(g, j):
                    if abs(j % g.nx - i % g.nx) <= 2 and abs(j // g.nx % g.ny - i // g.nx % g.ny) <= 2:
                        if g.field[4 * j] > 0 and abs(g.field[4 * j + 1] - g.field[4 * i + 1]) < 0.5 * g.h:
                            wt = (3 - abs(a)) * (3 - abs(b)) * g.field[4 * j + 2]
                            total += (g.field[4 * j] - height) * wt
                            w += wt
        g.field[4 * i + 3] = height + total / w if w > 0 else 0.0


@cute.jit
def hydrostatic(g, i):
    # Ghost-fluid data cancels the potential of a static connected column.
    if inside(g, i):
        upper_level = g.field[4 * i + 3]
        for a in cutlass.range_constexpr(3):
            f = 27 * i + 9 * a
            if g.faces[f + 4] != 0:
                j = i - (1, g.nx, g.nx * g.ny)[a]
                lower_level = g.field[4 * j + 3]
                if lower_level > 0 or upper_level > 0:
                    lower = g.cells[6 * j] >= 0.5 * g.eta
                    upper = g.cells[6 * i] >= 0.5 * g.eta
                    dist, correction = cutlass.Float32(1), cutlass.Float32(0)
                    if cutlass.const_expr(a == 2):
                        if lower and not upper:
                            level = lower_level if lower_level != 0 else upper_level
                            dz = (level - center(g, j)[2]) / g.h
                            dist = min(1.5, max(0.5, dz))
                            correction = min(0.5, max(-1.0, dz / dist - 1.0))
                        elif not lower:
                            z = center(g, i)[2] - 0.5 * g.h
                            if z <= max(upper_level, lower_level) + g.h:
                                correction = -1.0
                    else:
                        if lower != upper:
                            air = upper_level if lower else lower_level
                            if air != 0:
                                height = (air - center(g, i)[2]) / g.h
                                correction = (1.0 if lower else -1.0) * max(-0.5, min(1.5, height))
                    g.faces[f + 3] += g.dt * g.gz * correction
                    g.faces[f + 4] += 1.0 / dist - g.faces[f + 4]


@cute.jit
def _viscous(g, f):
    return g.faces[f + 4] > 0 and g.faces[f] > 1e-9


@cute.jit
def diffuse(g, i):
    # Backward Euler with free slip or a Navier wall ghost. Block links
    # crossing a wall on either side of the staggered velocity face.
    if inside(g, i):
        r = g.nu * g.dt / (g.h * g.h)
        for a in cutlass.range_constexpr(3):
            f = 27 * i + 9 * a
            if _viscous(g, f):
                n, u = cutlass.Float32(0), g.faces[f + 3]
                for b in range(3):
                    stride = 1 if b == 0 else (g.nx if b == 1 else g.nx * g.ny)
                    for sign in cutlass.range_constexpr(-1, 2, 2):
                        j = i + sign * stride
                        edge = j if cutlass.const_expr(sign > 0) else i
                        lo = 27 * edge + 9 * b
                        hi = lo - 27 * (1, g.nx, g.nx * g.ny)[a]
                        if b != a and (g.faces[lo + 4] == 0 or g.faces[hi + 4] == 0):
                            if g.slip >= 0:
                                wall = lo if g.faces[lo + 4] == 0 else hi
                                coeff = g.h / (g.slip + 0.5 * g.h)
                                speed = cutlass.Float32(0)
                                bary = read(g.faces, wall // 3 + 2)
                                if g.nt != 0 and g.face_ids[wall + 5] >= 0 and dot(bary, bary) > 0:
                                    speed = wall_speed(g, read(g.tri, g.face_ids[wall + 5]), bary)[a]
                                u += r * coeff * speed
                                n += coeff
                        elif _viscous(g, 27 * j + 9 * a):
                            vel = g.faces[27 * j + 9 * a + 3]
                            if g.k != 0:
                                vel = g.tmp[3 * j + a] if g.k % 2 != 0 else g.normal[3 * j + a]
                            u += r * vel
                            n += 1.0
                if g.k % 2 != 0:
                    g.normal[3 * i + a] = u / (1.0 + n * r)
                else:
                    g.tmp[3 * i + a] = u / (1.0 + n * r)


@cute.jit
def apply_velocity(g, i):
    for a in cutlass.range_constexpr(3):
        f = 27 * i + 9 * a
        if _viscous(g, f):
            u = g.tmp[3 * i + a] if g.k % 2 != 0 else g.normal[3 * i + a]
            g.faces[f + 3] = u
            if g.slip >= 0 and g.nt != 0:
                for b in range(3):
                    if b != a:
                        stride = 1 if b == 0 else (g.nx if b == 1 else g.nx * g.ny)
                        for sign in range(2):
                            lo = 27 * (i + sign * stride) + 9 * b
                            hi = lo - 27 * (1, g.nx, g.nx * g.ny)[a]
                            wall = lo if g.faces[lo + 4] == 0 else hi
                            bary = read(g.faces, wall // 3 + 2)
                            if g.faces[wall + 4] == 0 and g.face_ids[wall + 5] >= 0 and dot(bary, bary) != 0:
                                t = read(g.tri, g.face_ids[wall + 5])
                                speed = wall_speed(g, t, bary)[a]
                                scale = 1000.0 * g.h * g.h * g.nu * g.dt / (g.slip + 0.5 * g.h)
                                react(g, t, bary, unit(a) * (scale * (u - speed)))


@cute.jit
def _neighbor(g, i, axis: cutlass.Constexpr, sign: cutlass.Constexpr):
    j = i + sign * (1, g.nx, g.nx * g.ny)[axis]
    edge = j if cutlass.const_expr(sign > 0) else i
    return j if g.faces[27 * edge + 9 * axis + 4] > 0 else i


@cute.jit
def _alpha(g, i):
    return sat(g.cells[6 * i] / g.eta)


@cute.jit
def smooth_phase(g, i):
    if inside(g, i):
        total = 6.0 * _alpha(g, i)
        for b in cutlass.range_constexpr(3):
            total += _alpha(g, _neighbor(g, i, b, 1)) + _alpha(g, _neighbor(g, i, b, -1))
        g.color[i] = total / 12.0


@cute.jit
def normals(g, i):
    # Choose advancing or receding angle from relative contact-line speed.
    if inside(g, i):
        wall, vw = vec(0, 0, 0), vec(0, 0, 0)
        gradient = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        velocity = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        walls = cutlass.Int32(0)
        for b in cutlass.range_constexpr(3):
            hi, lo = _neighbor(g, i, b, 1), _neighbor(g, i, b, -1)
            gradient[b] = (g.color[lo] - g.color[hi]) / (1.0 + cutlass.Float32(hi != i and lo != i))
            d = (1, g.nx, g.nx * g.ny)[b]
            f = 27 * i + 9 * b
            velocity[b] = 0.5 * (g.faces[f + 3] + g.faces[f + 27 * d + 3])
            for sign in cutlass.range_constexpr(-1, 2, 2):
                edge = f + 27 * d if cutlass.const_expr(sign > 0) else f
                if g.faces[edge + 4] <= 0:
                    inward = unit(b) * (-sign)
                    bary = read(g.faces, edge // 3 + 2)
                    if g.face_ids[edge + 5] >= 0 and g.nt != 0 and dot(bary, bary) > 0:
                        t = read(g.tri, g.face_ids[edge + 5])
                        m = _face_normal(g, t)
                        inward = m * ((-1.0 if dot(m, inward) < 0 else 1.0) / max(norm(m), 1e-12))
                        vw = vw + wall_speed(g, t, bary)
                    wall = wall + inward
                    walls += 1
        n = gradient.load() * (1.0 / max(norm(gradient.load()), 1e-5))
        if g.theta > 0 and norm(wall) > 1e-5:
            wall = wall * (1.0 / norm(wall))
            tangent = n - wall * dot(n, wall)
            if norm(tangent) > 1e-4:
                tangent = tangent * (1.0 / norm(tangent))
                speed = dot(tangent, velocity.load() - vw * (1.0 / cutlass.Float32(walls)))
                angle = g.theta
                if g.hysteresis > 0:
                    apparent = cute.math.acos(min(1.0, max(-1.0, dot(n, wall))))
                    pinned = min(g.theta + g.hysteresis, max(g.theta - g.hysteresis, apparent))
                    t = sat(abs(speed) / g.wet_speed)
                    angle = pinned + t * (g.theta + cute.math.copysign(g.hysteresis, speed) - pinned)
                n = wall * cute.math.cos(angle) + tangent * cute.math.sin(angle)
        write(g.normal, i, n)


@cute.jit
def curvature(g, i):
    if inside(g, i):
        div = cutlass.Float32(0)
        for b in cutlass.range_constexpr(3):
            hi, lo = _neighbor(g, i, b, 1), _neighbor(g, i, b, -1)
            div += (g.normal[3 * hi + b] - g.normal[3 * lo + b]) / (1.0 + cutlass.Float32(hi != i and lo != i))
        g.curvature[i] = div / g.h


@cute.jit
def tension(g, i):
    if inside(g, i):
        for a in cutlass.range_constexpr(3):
            f = 27 * i + 9 * a
            j = i - (1, g.nx, g.nx * g.ny)[a]
            if g.faces[f + 4] != 0 and (g.cells[6 * i] != 0 or g.cells[6 * j] != 0):
                k = 0.5 * (g.curvature[i] + g.curvature[j])
                if g.vertical != 0:
                    if g.field[4 * i + 2] != 0 or g.field[4 * j + 2] != 0:
                        # On a supported graph surface use height curvature,
                        # which vanishes for a constant head on a cut wall.
                        q = j if g.field[4 * j + 2] != 0 else i
                        total = cutlass.Float32(0)
                        mix = 1.0 if g.field[4 * i + 3] > 0 or g.field[4 * j + 3] > 0 else 0.0
                        for b in cutlass.range_constexpr(2):
                            for sign in cutlass.range_constexpr(-1, 2, 2):
                                u = _neighbor(g, q, b, sign)
                                slope = cutlass.Float32(0)
                                if g.field[4 * u + 2] != 0:
                                    slope = (g.field[4 * q + 3] - g.field[4 * u + 3]) / g.h
                                total += slope * cute.math.rsqrt(1.0 + slope * slope) / g.h
                                if g.theta > 0 and g.field[4 * u] == 0 and g.faces[27 * q + 22] == 0:
                                    mix = 0.0
                        k = k + (total - k) * mix
                g.faces[f + 3] += g.dt * g.sigma * 0.001 * k * g.faces[f + 4] * (_alpha(g, i) - _alpha(g, j)) / g.h
