# ruff: noqa: E741
"""DAT on current-state increments with validated relative-coordinate planes."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field


@T.macro
def prefer_geometric_axis(kind, r, normal):
    """Avoid normalizing a nearly-zero closest-point difference at contact."""
    a = T.alloc_local((3,), "float64")
    b = T.alloc_local((3,), "float64")
    axis = T.alloc_local((3,), "float64")
    for k in T.unroll(3):
        a[k] = T.if_then_else(kind == 0, r[2, k] - r[1, k], r[1, k] - r[0, k])
        b[k] = T.if_then_else(kind == 0, r[3, k] - r[1, k], r[3, k] - r[2, k])
    norm2 = T.alloc_var("float64", init=0.0)
    old_norm2 = T.alloc_var("float64", init=0.0)
    for k in T.unroll(3):
        u, v = (k + 1) % 3, (k + 2) % 3
        axis[k] = a[u] * b[v] - a[v] * b[u]
        norm2 += axis[k] * axis[k]
        old_norm2 += normal[k] * normal[k]
    alo = T.alloc_var("float64", init=T.infinity("float64"))
    ahi = T.alloc_var("float64", init=-T.infinity("float64"))
    blo = T.alloc_var("float64", init=T.infinity("float64"))
    bhi = T.alloc_var("float64", init=-T.infinity("float64"))
    old_alo = T.alloc_var("float64", init=T.infinity("float64"))
    old_bhi = T.alloc_var("float64", init=-T.infinity("float64"))
    for h in T.unroll(4):
        value = T.alloc_var("float64", init=0.0)
        old_value = T.alloc_var("float64", init=0.0)
        for k in T.unroll(3):
            value += axis[k] * r[h, k]
            old_value += normal[k] * r[h, k]
        if (kind == 0 and h == 0) or (kind != 0 and h < 2):
            alo = T.min(alo, value)
            ahi = T.max(ahi, value)
            old_alo = T.min(old_alo, old_value)
        else:
            blo = T.min(blo, value)
            bhi = T.max(bhi, value)
            old_bhi = T.max(old_bhi, old_value)
    gap = T.max(alo - bhi, blo - ahi)
    old_gap = old_alo - old_bhi
    if (
        norm2 > 0
        and gap > 0
        and (old_gap <= 0 or gap * gap * old_norm2 > old_gap * old_gap * norm2)
    ):
        for k in T.unroll(3):
            normal[k] = axis[k] * T.if_then_else(alo - bhi >= blo - ahi, 1.0, -1.0)


@T.macro
def closest_separation(kind, r, normal):
    """Convex VT/EE closest vector in FP64; r is relative to endpoint zero."""
    best = T.alloc_var("float64", init=T.infinity("float64"))
    candidate = T.alloc_local((3,), "float64")
    edge = T.alloc_local((3,), "float64")
    for k in T.unroll(3):
        normal[k] = 0.0
    if kind == 0:
        # Boundary of the triangle, including degenerate edges/triangles.
        for h in T.unroll(3):
            a = h + 1
            b = (h + 1) % 3 + 1
            length = T.alloc_var("float64", init=0.0)
            projection = T.alloc_var("float64", init=0.0)
            for k in T.unroll(3):
                edge[k] = r[b, k] - r[a, k]
                length += edge[k] * edge[k]
                projection -= r[a, k] * edge[k]
            t = T.alloc_var("float64", init=0.0)
            if length > 0:
                t = T.min(T.max(projection / length, 0.0), 1.0)
            distance = T.alloc_var("float64", init=0.0)
            for k in T.unroll(3):
                candidate[k] = -(r[a, k] + t * edge[k])
                distance += candidate[k] * candidate[k]
            if distance < best:
                best = distance
                for k in T.unroll(3):
                    normal[k] = candidate[k]
        ab = T.alloc_local((3,), "float64")
        ac = T.alloc_local((3,), "float64")
        face = T.alloc_local((3,), "float64")
        for k in T.unroll(3):
            ab[k] = r[2, k] - r[1, k]
            ac[k] = r[3, k] - r[1, k]
        area = T.alloc_var("float64", init=0.0)
        height = T.alloc_var("float64", init=0.0)
        for k in T.unroll(3):
            a, b = (k + 1) % 3, (k + 2) % 3
            face[k] = ab[a] * ac[b] - ab[b] * ac[a]
            area += face[k] * face[k]
            height += face[k] * r[1, k]
        if area > 0:
            for k in T.unroll(3):
                candidate[k] = face[k] * (height / area)
            inside = T.alloc_var("int32", init=1)
            for h in T.unroll(3):
                a, b = h + 1, (h + 1) % 3 + 1
                sign = T.alloc_var("float64", init=0.0)
                for k in T.unroll(3):
                    u, v = (k + 1) % 3, (k + 2) % 3
                    sign += face[k] * (
                        (r[b, u] - r[a, u]) * (candidate[v] - r[a, v])
                        - (r[b, v] - r[a, v]) * (candidate[u] - r[a, u])
                    )
                if sign < 0:
                    inside = 0
            if inside != 0:
                for k in T.unroll(3):
                    normal[k] = -candidate[k]
    else:
        # Minimum over the four boundary segments of the (s,t) square.
        for h in T.unroll(4):
            a = T.if_then_else(h < 2, 2, 0)
            b = a + 1
            length = T.alloc_var("float64", init=0.0)
            projection = T.alloc_var("float64", init=0.0)
            for k in T.unroll(3):
                edge[k] = r[b, k] - r[a, k]
                length += edge[k] * edge[k]
                projection += (r[h, k] - r[a, k]) * edge[k]
            t = T.alloc_var("float64", init=0.0)
            if length > 0:
                t = T.min(T.max(projection / length, 0.0), 1.0)
            distance = T.alloc_var("float64", init=0.0)
            for k in T.unroll(3):
                candidate[k] = (r[h, k] - (r[a, k] + t * edge[k])) * T.if_then_else(
                    h < 2, 1.0, -1.0
                )
                distance += candidate[k] * candidate[k]
            if distance < best:
                best = distance
                for k in T.unroll(3):
                    normal[k] = candidate[k]
        aa = T.alloc_var("float64", init=0.0)
        bb = T.alloc_var("float64", init=0.0)
        cc = T.alloc_var("float64", init=0.0)
        dd = T.alloc_var("float64", init=0.0)
        ee = T.alloc_var("float64", init=0.0)
        u = T.alloc_local((3,), "float64")
        v = T.alloc_local((3,), "float64")
        for k in T.unroll(3):
            u[k] = r[1, k] - r[0, k]
            v[k] = r[3, k] - r[2, k]
            aa += u[k] * u[k]
            bb += u[k] * v[k]
            cc += v[k] * v[k]
            dd += u[k] * (r[0, k] - r[2, k])
            ee += v[k] * (r[0, k] - r[2, k])
        den = aa * cc - bb * bb
        if den > 0:
            interior_s = (bb * ee - cc * dd) / den
            interior_t = (aa * ee - bb * dd) / den
            if (
                interior_s >= 0
                and interior_s <= 1
                and interior_t >= 0
                and interior_t <= 1
            ):
                distance = T.alloc_var("float64", init=0.0)
                for k in T.unroll(3):
                    candidate[k] = (
                        (r[0, k] - r[2, k]) + interior_s * u[k] - interior_t * v[k]
                    )
                    distance += candidate[k] * candidate[k]
                if distance < best:
                    for k in T.unroll(3):
                        normal[k] = candidate[k]


@jit
def make_motion_dat(worlds, n, ni, nf, cap, tile=128):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Boxes: T.Tensor((worlds, n, 2, 3), "float32"),
        Pairs: T.Tensor((worlds, cap, 5), "int32"),
        Active: T.Tensor((worlds, cap), "int32"),
        Planes: T.Tensor((worlds, cap, 5), "float64"),
        Failure: T.Tensor((worlds, 6, 8), "float64"),
        Control: T.Tensor((worlds, 8), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
    ):
        with T.Kernel(32, worlds) as (bx, w):
            for step in T.serial(T.ceildiv(Control[w, 4], 32 * tile)):
                for j in T.Parallel(tile):
                    active_row = (step * 32 + bx) * tile + j
                    if active_row < Control[w, 4]:
                        row = Active[w, active_row]
                        kind = Pairs[w, row, 0]
                        ids = T.alloc_local((4,), "int32")
                        moving = T.alloc_var("int32", init=0)
                        for h in T.unroll(4):
                            ids[h] = Pairs[w, row, h + 1]
                            for k in T.unroll(3):
                                if D[w, ids[h], k] != 0:
                                    moving = 1
                        overlap = T.alloc_var("int32", init=moving)
                        for k in T.unroll(3):
                            alo = T.alloc_var("float32", init=T.infinity("float32"))
                            ahi = T.alloc_var("float32", init=-T.infinity("float32"))
                            blo = T.alloc_var("float32", init=T.infinity("float32"))
                            bhi = T.alloc_var("float32", init=-T.infinity("float32"))
                            for h in T.unroll(4):
                                if (kind == 0 and h == 0) or (kind != 0 and h < 2):
                                    alo = T.min(alo, Boxes[w, ids[h], 0, k])
                                    ahi = T.max(ahi, Boxes[w, ids[h], 1, k])
                                else:
                                    blo = T.min(blo, Boxes[w, ids[h], 0, k])
                                    bhi = T.max(bhi, Boxes[w, ids[h], 1, k])
                            if alo > bhi or blo > ahi:
                                overlap = 0
                        if overlap != 0:
                            r = T.alloc_local((4, 3), "float64")
                            normal = T.alloc_local((3,), "float64")
                            projection = T.alloc_local((4,), "float64")
                            speed = T.alloc_local((4,), "float64")
                            fixed = T.alloc_local((4,), "int32")
                            coordinate_scale = T.alloc_var("float64", init=0.0)
                            for h in T.unroll(4):
                                fixed[h] = T.int32(
                                    I[w, I[w, Field.particle_flags] + ids[h]] & 1 == 0
                                    or F[w, I[w, Field.particle_mass] + ids[h]] == 0
                                )
                                for k in T.unroll(3):
                                    r[h, k] = T.float64(Q[w, ids[h], k]) - T.float64(
                                        Q[w, ids[0], k]
                                    )
                                    coordinate_scale = T.max(
                                        coordinate_scale, T.abs(r[h, k])
                                    )
                            closest_separation(kind, r, normal)
                            prefer_geometric_axis(kind, r, normal)
                            lo_a = T.alloc_var("float64", init=T.infinity("float64"))
                            hi_b = T.alloc_var("float64", init=-T.infinity("float64"))
                            approach_a = T.alloc_var("float64", init=0.0)
                            approach_b = T.alloc_var("float64", init=0.0)
                            one_norm = T.alloc_var("float64", init=0.0)
                            for k in T.unroll(3):
                                one_norm += T.abs(normal[k])
                            error = one_norm * coordinate_scale * 1e-13 + 1e-300
                            for h in T.unroll(4):
                                projection[h] = 0.0
                                speed[h] = 0.0
                                for k in T.unroll(3):
                                    projection[h] += normal[k] * r[h, k]
                                    speed[h] += normal[k] * T.float64(D[w, ids[h], k])
                                value = T.alloc_var("float64", init=projection[h])
                                if (kind == 0 and h == 0) or (kind != 0 and h < 2):
                                    lo_a = T.min(lo_a, value)
                                    approach_a = T.max(approach_a, -speed[h])
                                else:
                                    hi_b = T.max(hi_b, value)
                                    approach_b = T.max(approach_b, speed[h])
                            gap = lo_a - hi_b
                            if gap > 8 * error:
                                fraction = T.alloc_var("float64", init=0.5)
                                if approach_a + approach_b > 0:
                                    fraction = approach_b / (approach_a + approach_b)
                                plane = hi_b + T.max(
                                    3 * error, T.min(gap - 3 * error, gap * fraction)
                                )
                                for k in T.unroll(3):
                                    Planes[w, active_row, k] = normal[k]
                                Planes[w, active_row, 3] = plane
                                Planes[w, active_row, 4] = error
                                for h in T.unroll(4):
                                    side = T.if_then_else(
                                        (kind == 0 and h == 0) or (kind != 0 and h < 2),
                                        1.0,
                                        -1.0,
                                    )
                                    height = (projection[h] - plane) * side
                                    slope = speed[h] * side
                                    bound = T.alloc_var("float64", init=1.0)
                                    if slope < 0:
                                        bound = T.min(
                                            1.0,
                                            T.float64(F[w, I[w, Field.dat_gamma]])
                                            * height
                                            / (-slope),
                                        )
                                    # Round factor toward safety, not upward.
                                    factor = T.alloc_var(
                                        "float32",
                                        init=T.float32(
                                            bound * (1.0 - 1.1920928955078125e-7)
                                        ),
                                    )
                                    if bound == 1:
                                        factor = 1.0
                                    T.atomic_min(Factors[w, ids[h]], factor)
                            else:
                                T.atomic_or(Status[w, 2], 8)
                                first = T.atomic_add(Control[w, 5], 1, return_prev=True)
                                if first == 0:
                                    for h in T.unroll(4):
                                        for k in T.unroll(3):
                                            Failure[w, h, k] = T.float64(
                                                Q[w, ids[h], k]
                                            )
                                            Failure[w, h, k + 3] = T.float64(
                                                D[w, ids[h], k]
                                            )
                                        Failure[w, h, 6] = T.float64(ids[h])
                                        Failure[w, h, 7] = T.float64(fixed[h])
                                    for k in T.unroll(3):
                                        Failure[w, 4, k] = normal[k]
                                    Failure[w, 4, 3] = gap
                                    Failure[w, 4, 4] = error
                                    Failure[w, 4, 5] = lo_a
                                    Failure[w, 4, 6] = hi_b
                                    Failure[w, 4, 7] = T.float64(kind)
                                    Failure[w, 5, 0] = T.float64(Control[w, 7])

    return main


@jit
def make_motion_validate(worlds, n, ni, nf, cap, tile=128):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Pairs: T.Tensor((worlds, cap, 5), "int32"),
        Active: T.Tensor((worlds, cap), "int32"),
        Planes: T.Tensor((worlds, cap, 5), "float64"),
        Control: T.Tensor((worlds, 8), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
    ):
        with T.Kernel(16, worlds) as (bx, w):
            if Status[w, 2] == 0:
                for step in T.serial(T.ceildiv(Control[w, 4], 16 * tile)):
                    for j in T.Parallel(tile):
                        active_row = (step * 16 + bx) * tile + j
                        if active_row < Control[w, 4]:
                            row = Active[w, active_row]
                            kind = Pairs[w, row, 0]
                            origin = Pairs[w, row, 1]
                            for h in T.unroll(4):
                                vertex = Pairs[w, row, h + 1]
                                # Read once: concurrent corrections only change
                                # this value to zero, never to another nonzero t.
                                factor = T.alloc_var(
                                    "float32",
                                    init=T.atomic_add(
                                        Factors[w, vertex], 0.0, return_prev=True
                                    ),
                                )
                                projection = T.alloc_var("float64", init=0.0)
                                uncertainty = T.alloc_var(
                                    "float64", init=Planes[w, active_row, 4]
                                )
                                for k in T.unroll(3):
                                    value = T.ieee_fmaf(
                                        D[w, vertex, k], factor, Q[w, vertex, k]
                                    )
                                    projection += Planes[w, active_row, k] * (
                                        T.float64(value) - T.float64(Q[w, origin, k])
                                    )
                                    uncertainty += (
                                        1e-13
                                        * T.abs(Planes[w, active_row, k])
                                        * T.abs(
                                            T.float64(value)
                                            - T.float64(Q[w, origin, k])
                                        )
                                    )
                                side = T.if_then_else(
                                    (kind == 0 and h == 0) or (kind != 0 and h < 2),
                                    1.0,
                                    -1.0,
                                )
                                height = side * (projection - Planes[w, active_row, 3])
                                if height <= uncertainty:
                                    T.atomic_min(Factors[w, vertex], 0.0)
                                    T.atomic_add(Control[w, 6], 1)

    return main
