# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic DAT closest features and reference geometry; retain its precision rules."""

import tilelang.language.common as T
from vertex_lab.contact.tile_contact import triangle_contact_geometry
from vertex_lab.common.tile_math import dot, cross
from vertex_lab.contact.tile_contact import clamp, norm, unit, diff_product, factor
from vertex_lab.common.fields import Field


@T.macro
def closest_triangle(a, b, c, p, out, dtype="float32"):
    ab = T.alloc_local((3,), dtype)
    ac = T.alloc_local((3,), dtype)
    ap = T.alloc_local((3,), dtype)
    bp = T.alloc_local((3,), dtype)
    cp = T.alloc_local((3,), dtype)
    for k in T.unroll(3):
        ab[k] = b[k] - a[k]
        ac[k] = c[k] - a[k]
        ap[k] = p[k] - a[k]
        bp[k] = p[k] - b[k]
        cp[k] = p[k] - c[k]
    d1 = T.alloc_var(dtype, init=dot(ab, ap))
    d2 = T.alloc_var(dtype, init=dot(ac, ap))
    d3 = T.alloc_var(dtype, init=dot(ab, bp))
    d4 = T.alloc_var(dtype, init=dot(ac, bp))
    d5 = T.alloc_var(dtype, init=dot(ab, cp))
    d6 = T.alloc_var(dtype, init=dot(ac, cp))
    vc = T.alloc_var(dtype, init=d1 * d4 - d3 * d2)
    vb = T.alloc_var(dtype, init=d5 * d2 - d1 * d6)
    va = T.alloc_var(dtype, init=d3 * d6 - d5 * d4)
    if d1 <= 0 and d2 <= 0:
        for k in T.unroll(3):
            out[k] = a[k]
    elif d3 >= 0 and d4 <= d3:
        for k in T.unroll(3):
            out[k] = b[k]
    elif d6 >= 0 and d5 <= d6:
        for k in T.unroll(3):
            out[k] = c[k]
    elif vc <= 0 and d1 >= 0 and d3 <= 0:
        for k in T.unroll(3):
            out[k] = a[k] + ab[k] * (d1 / (d1 - d3))
    elif vb <= 0 and d2 >= 0 and d6 <= 0:
        for k in T.unroll(3):
            out[k] = a[k] + ac[k] * (d2 / (d2 - d6))
    elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        for k in T.unroll(3):
            out[k] = b[k] + (c[k] - b[k]) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    else:
        inv = T.alloc_var(dtype, init=1.0 / (va + vb + vc))
        for k in T.unroll(3):
            out[k] = a[k] + ab[k] * (vb * inv) + ac[k] * (vc * inv)


@T.macro
def edge_st(p1, q1, p2, q2, out, epsilon=1e-6, dtype="float32"):
    d1 = T.alloc_local((3,), dtype)
    d2 = T.alloc_local((3,), dtype)
    r = T.alloc_local((3,), dtype)
    den = T.alloc_local((1,), dtype)
    numerator = T.alloc_local((1,), dtype)
    for k in T.unroll(3):
        d1[k] = q1[k] - p1[k]
        d2[k] = q2[k] - p2[k]
        r[k] = p1[k] - p2[k]
    a = T.alloc_var(dtype, init=dot(d1, d1))
    e = T.alloc_var(dtype, init=dot(d2, d2))
    f = T.alloc_var(dtype, init=dot(d2, r))
    out[0] = 0.0
    out[1] = 0.0
    if a <= epsilon and e <= epsilon:
        pass
    elif a <= epsilon:
        out[1] = clamp(f / e, 0.0, 1.0)
    elif e <= epsilon:
        out[0] = clamp(-dot(d1, r) / a, 0.0, 1.0)
    else:
        c = T.alloc_var(dtype, init=dot(d1, r))
        b = T.alloc_var(dtype, init=dot(d1, d2))
        if dtype == "float64":
            den[0] = a * e - b * b
            numerator[0] = b * f - c * e
        else:
            diff_product(a, e, b, b, den)
            diff_product(b, f, c, e, numerator)
        si = T.alloc_var(
            dtype,
            init=T.if_then_else(
                den[0] > 0, clamp(numerator[0] / den[0], 0.0, 1.0), 0.0
            ),
        )
        ti = T.alloc_var(dtype, init=(b * si + f) / e)
        if ti < 0:
            out[0] = clamp(-c / a, 0.0, 1.0)
        elif ti > 1:
            out[0] = clamp((b - c) / a, 0.0, 1.0)
            out[1] = 1.0
        else:
            out[0] = si
            out[1] = ti


@T.macro
def robust_normal(a, b, c, d, out):
    v = T.alloc_local((3,), "float32")
    w = T.alloc_local((3,), "float32")
    ref = T.alloc_local((3,), "float32")
    bridge = T.alloc_local((3,), "float32")
    axis = T.alloc_local((3,), "float32")
    temp = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        v[k] = b[k] - a[k]
        w[k] = d[k] - c[k]
    lv = T.alloc_var("float32", init=norm(v))
    lw = T.alloc_var("float32", init=norm(w))
    for k in T.unroll(3):
        v[k] = T.if_then_else(lv > 1e-6, v[k] * (1.0 / lv), 0.0)
        w[k] = T.if_then_else(lw > 1e-6, w[k] * (1.0 / lw), 0.0)
    cross(v, w, temp)
    if norm(temp) > 1e-6:
        unit(temp, out)
    else:
        for k in T.unroll(3):
            ref[k] = T.if_then_else(norm(v) > 1e-6, v[k], w[k])
        if norm(ref) <= 1e-6:
            for k in T.unroll(3):
                out[k] = T.float32(k == 0)
        else:
            found = T.alloc_var("int32", init=0)
            for k in T.unroll(3):
                bridge[k] = 0.5 * ((c[k] + d[k]) - (a[k] + b[k]))
            if norm(bridge) > 1e-6:
                unit(bridge, axis)
                cross(ref, axis, temp)
                if norm(temp) > 1e-6:
                    unit(temp, out)
                    found = 1
            if found == 0:
                for k in T.unroll(3):
                    axis[k] = T.if_then_else(
                        T.abs(ref[0]) > 0.9, T.float32(k == 1), T.float32(k == 0)
                    )
                cross(ref, axis, temp)
                if norm(temp) > 1e-6:
                    unit(temp, out)
                else:
                    for k in T.unroll(3):
                        axis[k] = T.float32(k == 2)
                    cross(ref, axis, temp)
                    if norm(temp) > 1e-6:
                        unit(temp, out)
                    else:
                        for k in T.unroll(3):
                            out[k] = T.float32(k == 0)


@T.macro
def hit(v, delta, n, plane, far, out):
    diff = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        diff[k] = v[k] - plane[k]
    nv = T.alloc_var("float32", init=dot(n, delta))
    out[0] = 0
    if T.abs(nv) >= 1e-6:
        t = T.alloc_var("float32", init=-dot(n, diff) / nv)
        out[0] = T.int32(t >= -1e-8 and t <= 1.0 + far)


@T.macro
def pair_geometry(kind, x, weights, normal, distance, epsilon):
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    point = T.alloc_local((3,), "float32")
    bary = T.alloc_local((3,), "float32")
    st = T.alloc_local((2,), "float32")
    for k in T.unroll(3):
        a[k] = x[0, k]
        b[k] = x[1, k]
        c[k] = x[2, k]
        d[k] = x[3, k]
    if kind == 0:
        triangle_contact_geometry(b, c, d, a, point, bary)
        weights[0] = 1.0
        for j in T.unroll(3):
            weights[j + 1] = -bary[j]
    else:
        edge_st(a, b, c, d, st, epsilon)
        weights[0] = 1.0 - st[0]
        weights[1] = st[0]
        weights[2] = -(1.0 - st[1])
        weights[3] = -st[1]
    for k in T.unroll(3):
        if kind == 0:
            normal[k] = a[k] - point[k]
        else:
            normal[k] = 0.0
            for j in T.unroll(4):
                normal[k] += weights[j] * x[j, k]
    magnitude = T.alloc_var("float32", init=norm(normal))
    if kind == 0:
        distance[0] = magnitude
    else:
        for k in T.unroll(3):
            point[k] = c[k] + st[1] * (d[k] - c[k]) - (a[k] + st[0] * (b[k] - a[k]))
        distance[0] = norm(point)
    for k in T.unroll(3):
        normal[k] /= T.max(magnitude, 1e-30)


@T.macro
def reference_geometry(e, I, F, Geometry):
    r = T.alloc_local((4, 3), "float32")
    a = T.alloc_local((3,), "float32")
    b = T.alloc_local((3,), "float32")
    c = T.alloc_local((3,), "float32")
    d = T.alloc_local((3,), "float32")
    close = T.alloc_local((3,), "float32")
    c1 = T.alloc_local((3,), "float32")
    c2 = T.alloc_local((3,), "float32")
    sep = T.alloc_local((3,), "float32")
    normal = T.alloc_local((3,), "float32")
    base = T.alloc_local((3,), "float32")
    st = T.alloc_local((2,), "float32")
    for j in T.unroll(4):
        v = I[I[Field.dat_candidates] + 5 * e + j + 1]
        for k in T.unroll(3):
            r[j, k] = F[I[Field.reference] + 3 * v + k]
    for k in T.unroll(3):
        a[k], b[k], c[k], d[k] = r[0, k], r[1, k], r[2, k], r[3, k]
    if I[I[Field.dat_candidates] + 5 * e] == 0:
        closest_triangle(b, c, d, a, close)
        for k in T.unroll(3):
            sep[k] = r[0, k] - close[k]
        if norm(sep) < 1e-12:
            for k in T.unroll(3):
                normal[k] = 0.0
                base[k] = r[0, k]
        else:
            unit(sep, normal)
            for k in T.unroll(3):
                base[k] = close[k]
    else:
        edge_st(a, b, c, d, st)
        for k in T.unroll(3):
            c1[k] = r[0, k] + (r[1, k] - r[0, k]) * st[0]
            c2[k] = r[2, k] + (r[3, k] - r[2, k]) * st[1]
            sep[k] = c1[k] - c2[k]
        if norm(sep) < 1e-12:
            robust_normal(a, b, c, d, normal)
            for k in T.unroll(3):
                base[k] = c1[k] * 0.5 + c2[k] * 0.5
        else:
            unit(sep, normal)
            for k in T.unroll(3):
                base[k] = c2[k]
    for k in T.unroll(3):
        Geometry[k] = normal[k]
        Geometry[k + 3] = base[k]
        Geometry[k + 6] = sep[k]
    Geometry[9] = T.float32(norm(sep) < 1e-12)


@T.macro
def apply_geometry(e, I, F, D, Factors, Geometry):
    normal = T.alloc_local((3,), "float32")
    plane = T.alloc_local((3,), "float32")
    sep = T.alloc_local((3,), "float32")
    d0 = T.alloc_local((3,), "float32")
    d1 = T.alloc_local((3,), "float32")
    d2 = T.alloc_local((3,), "float32")
    d3 = T.alloc_local((3,), "float32")
    v = T.alloc_local((4, 3), "float32")
    rr = T.alloc_local((3,), "float32")
    dd = T.alloc_local((3,), "float32")
    h = T.alloc_local((1,), "int32")
    t = T.alloc_local((1,), "float32")
    for j in T.unroll(4):
        vertex = I[I[Field.dat_candidates] + 5 * e + j + 1]
        for k in T.unroll(3):
            v[j, k] = D[vertex, k]
    for k in T.unroll(3):
        normal[k], plane[k], sep[k] = Geometry[k], Geometry[k + 3], Geometry[k + 6]
        d0[k], d1[k], d2[k], d3[k] = v[0, k], v[1, k], v[2, k], v[3, k]
    kind = I[I[Field.dat_candidates] + 5 * e]
    a = T.alloc_var("float32", init=0.0)
    b = T.alloc_var("float32", init=0.0)
    if Geometry[9] == 0:
        if kind == 0:
            a = T.max(-dot(normal, d0), 0.0)
            b = T.max(
                T.max(dot(normal, d1), dot(normal, d2)), T.max(dot(normal, d3), 0.0)
            )
        else:
            a = T.max(T.max(-dot(normal, d0), -dot(normal, d1)), 0.0)
            b = T.max(T.max(dot(normal, d2), dot(normal, d3)), 0.0)
        for k in T.unroll(3):
            plane[k] = plane[k] + sep[k] * T.if_then_else(
                a + b == 0, 0.5, clamp(b / (a + b), 0.05, 0.95)
            )
    for j in T.unroll(4):
        vertex = I[I[Field.dat_candidates] + 5 * e + j + 1]
        for k in T.unroll(3):
            rr[k] = F[I[Field.reference] + 3 * vertex + k]
            dd[k] = v[j, k]
        dummy = T.alloc_var("int32", init=0)
        if Geometry[9] == 0:
            hit(rr, dd, normal, plane, T.if_then_else(kind == 0, 1e-8, 1e-6), h)
            dummy = T.int32(
                T.if_then_else(T.if_then_else(kind == 0, j == 0, j < 2), a == 0, b == 0)
                or h[0] == 0
            )
        if dummy == 0:
            factor(rr, dd, normal, plane, F[I[Field.dat_eps]], F[I[Field.dat_gamma]], t)
            T.atomic_min(Factors[vertex], t[0])
