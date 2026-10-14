# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Contact geometry and force laws; numerical provenance in THIRD_PARTY.md."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.tile_math import dot, cross


@T.macro
def triangle_contact_geometry(a, b, c, p, out, bary):
    ab = T.alloc_local((3,), "float32")
    ac = T.alloc_local((3,), "float32")
    ap = T.alloc_local((3,), "float32")
    bp = T.alloc_local((3,), "float32")
    cp = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        ab[k] = b[k] - a[k]
        ac[k] = c[k] - a[k]
        ap[k] = p[k] - a[k]
        bp[k] = p[k] - b[k]
        cp[k] = p[k] - c[k]
    d1 = T.alloc_var("float32", init=dot(ab, ap))
    d2 = T.alloc_var("float32", init=dot(ac, ap))
    d3 = T.alloc_var("float32", init=dot(ab, bp))
    d4 = T.alloc_var("float32", init=dot(ac, bp))
    d5 = T.alloc_var("float32", init=dot(ab, cp))
    d6 = T.alloc_var("float32", init=dot(ac, cp))
    vc = T.alloc_var("float32", init=d1 * d4 - d3 * d2)
    vb = T.alloc_var("float32", init=d5 * d2 - d1 * d6)
    va = T.alloc_var("float32", init=d3 * d6 - d5 * d4)
    if d1 <= 0 and d2 <= 0:
        bary[0], bary[1], bary[2] = 1.0, 0.0, 0.0
        for k in T.unroll(3):
            out[k] = a[k]
    elif d3 >= 0 and d4 <= d3:
        bary[0], bary[1], bary[2] = 0.0, 1.0, 0.0
        for k in T.unroll(3):
            out[k] = b[k]
    elif d6 >= 0 and d5 <= d6:
        bary[0], bary[1], bary[2] = 0.0, 0.0, 1.0
        for k in T.unroll(3):
            out[k] = c[k]
    elif vc <= 0 and d1 >= 0 and d3 <= 0:
        v = T.alloc_var("float32", init=d1 / (d1 - d3))
        bary[0], bary[1], bary[2] = 1.0 - v, v, 0.0
        for k in T.unroll(3):
            out[k] = a[k] + ab[k] * (d1 / (d1 - d3))
    elif vb <= 0 and d2 >= 0 and d6 <= 0:
        v = T.alloc_var("float32", init=d2 / (d2 - d6))
        bary[0], bary[1], bary[2] = 1.0 - v, 0.0, v
        for k in T.unroll(3):
            out[k] = a[k] + ac[k] * (d2 / (d2 - d6))
    elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        v = T.alloc_var("float32", init=(d4 - d3) / ((d4 - d3) + (d5 - d6)))
        bary[0], bary[1], bary[2] = 0.0, 1.0 - v, v
        for k in T.unroll(3):
            out[k] = b[k] + (c[k] - b[k]) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    else:
        inv = T.alloc_var("float32", init=1.0 / (va + vb + vc))
        bary[0], bary[1], bary[2] = 1.0 - vb * inv - vc * inv, vb * inv, vc * inv
        for k in T.unroll(3):
            out[k] = a[k] + ab[k] * (vb * inv) + ac[k] * (vc * inv)


def clamp(x, lo, hi):
    return T.min(T.max(x, lo), hi)


def norm(a):
    return T.sqrt(dot(a, a))


@T.macro
def unit(a, out):
    length = T.alloc_var("float32", init=norm(a))
    for k in T.unroll(3):
        out[k] = T.if_then_else(length > 0, a[k] * (1.0 / length), 0.0)


@T.macro
def closest_triangle(a, b, c, p, out):
    ab = T.alloc_local((3,), "float32")
    ac = T.alloc_local((3,), "float32")
    ap = T.alloc_local((3,), "float32")
    bp = T.alloc_local((3,), "float32")
    cp = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        ab[k] = b[k] - a[k]
        ac[k] = c[k] - a[k]
        ap[k] = p[k] - a[k]
        bp[k] = p[k] - b[k]
        cp[k] = p[k] - c[k]
    d1 = T.alloc_var("float32", init=dot(ab, ap))
    d2 = T.alloc_var("float32", init=dot(ac, ap))
    d3 = T.alloc_var("float32", init=dot(ab, bp))
    d4 = T.alloc_var("float32", init=dot(ac, bp))
    d5 = T.alloc_var("float32", init=dot(ab, cp))
    d6 = T.alloc_var("float32", init=dot(ac, cp))
    vc = T.alloc_var("float32", init=d1 * d4 - d3 * d2)
    vb = T.alloc_var("float32", init=d5 * d2 - d1 * d6)
    va = T.alloc_var("float32", init=d3 * d6 - d5 * d4)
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
        inv = T.alloc_var("float32", init=1.0 / (va + vb + vc))
        for k in T.unroll(3):
            out[k] = a[k] + ab[k] * (vb * inv) + ac[k] * (vc * inv)


@T.macro
def diff_product(a, b, c, d, out):
    # Keep the separately rounded product and both original fused operations.
    cd = T.alloc_var("float32", init=c * d)
    err = T.alloc_var("float32", init=T.ieee_fmaf(-c, d, cd))
    out[0] = T.ieee_fmaf(a, b, -cd) + err


@T.macro
def edge_st(p1, q1, p2, q2, out):
    d1 = T.alloc_local((3,), "float32")
    d2 = T.alloc_local((3,), "float32")
    r = T.alloc_local((3,), "float32")
    den = T.alloc_local((1,), "float32")
    numerator = T.alloc_local((1,), "float32")
    for k in T.unroll(3):
        d1[k] = q1[k] - p1[k]
        d2[k] = q2[k] - p2[k]
        r[k] = p1[k] - p2[k]
    a = T.alloc_var("float32", init=dot(d1, d1))
    e = T.alloc_var("float32", init=dot(d2, d2))
    f = T.alloc_var("float32", init=dot(d2, r))
    out[0] = 0.0
    out[1] = 0.0
    # A physical displacement tolerance must not collapse valid short edges.
    if a == 0.0 and e == 0.0:
        pass
    elif a == 0.0:
        out[1] = clamp(f / e, 0.0, 1.0)
    elif e == 0.0:
        out[0] = clamp(-dot(d1, r) / a, 0.0, 1.0)
    else:
        c = T.alloc_var("float32", init=dot(d1, r))
        b = T.alloc_var("float32", init=dot(d1, d2))
        # |d1 x d2|^2 avoids subtracting nearly equal rounded dot products.
        axis = T.alloc_local((3,), "float32")
        bridge = T.alloc_local((3,), "float32")
        for k in T.unroll(3):
            diff_product(
                d1[(k + 1) % 3],
                d2[(k + 2) % 3],
                d1[(k + 2) % 3],
                d2[(k + 1) % 3],
                den,
            )
            axis[k] = den[0]
            diff_product(
                d2[(k + 1) % 3],
                r[(k + 2) % 3],
                d2[(k + 2) % 3],
                r[(k + 1) % 3],
                numerator,
            )
            bridge[k] = numerator[0]
        den[0] = dot(axis, axis)
        numerator[0] = dot(bridge, axis)
        si = T.alloc_var(
            "float32",
            init=T.if_then_else(
                den[0] > 0, clamp(numerator[0] / den[0], 0.0, 1.0), 0.0
            ),
        )
        ti = T.alloc_var("float32", init=(b * si + f) / e)
        if ti < 0:
            out[0] = clamp(-c / a, 0.0, 1.0)
        elif ti > 1:
            out[0] = clamp((b - c) / a, 0.0, 1.0)
            out[1] = 1.0
        else:
            out[0] = si
            out[1] = ti


@T.macro
def robust_normal(a, b, c, d, out, length_scale=1.0):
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
        v[k] = T.if_then_else(lv > 1e-6 * length_scale, v[k] * (1.0 / lv), 0.0)
        w[k] = T.if_then_else(lw > 1e-6 * length_scale, w[k] * (1.0 / lw), 0.0)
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
            if norm(bridge) > 1e-6 * length_scale:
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
def hit(v, delta, n, plane, far, out, length_scale=1.0):
    diff = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        diff[k] = v[k] - plane[k]
    nv = T.alloc_var("float32", init=dot(n, delta))
    out[0] = 0
    if T.abs(nv) >= 1e-6 * length_scale:
        t = T.alloc_var("float32", init=-dot(n, diff) / nv)
        out[0] = T.int32(t >= -1e-8 and t <= 1.0 + far)


@T.macro
def factor(v, delta, n, plane, eps, gamma, out):
    diff = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        diff[k] = plane[k] - v[k]
    den = T.alloc_var("float32", init=dot(n, delta))
    out[0] = 1.0
    if T.abs(den) >= eps:
        t = T.alloc_var("float32", init=dot(n, diff) / den)
        if t >= 0:
            out[0] = clamp(T.min(t * gamma, t - 1e-3), 0.0, 1.0)


@T.macro
def candidate(e, I, F, D, Factors):
    r = T.alloc_local((4, 3), "float32")
    v = T.alloc_local((4, 3), "float32")
    n = T.alloc_local((3,), "float32")
    plane = T.alloc_local((3,), "float32")
    sep = T.alloc_local((3,), "float32")
    close = T.alloc_local((3,), "float32")
    c1 = T.alloc_local((3,), "float32")
    c2 = T.alloc_local((3,), "float32")
    st = T.alloc_local((2,), "float32")
    dummy = T.alloc_local((4,), "int32")
    h = T.alloc_local((1,), "int32")
    t = T.alloc_local((1,), "float32")
    current_r = T.alloc_local((3,), "float32")
    current_v = T.alloc_local((3,), "float32")
    for j in T.unroll(4):
        vertex = T.alloc_var("int32", init=I[I[Field.dat_candidates] + 5 * e + j + 1])
        dummy[j] = 0
        for k in T.unroll(3):
            r[j, k] = F[I[Field.reference] + 3 * vertex + k]
            v[j, k] = D[vertex, k]
    r0 = T.alloc_local((3,), "float32")
    v0 = T.alloc_local((3,), "float32")
    r1 = T.alloc_local((3,), "float32")
    v1 = T.alloc_local((3,), "float32")
    r2 = T.alloc_local((3,), "float32")
    v2 = T.alloc_local((3,), "float32")
    r3 = T.alloc_local((3,), "float32")
    v3 = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        r0[k] = r[0, k]
        v0[k] = v[0, k]
    for k in T.unroll(3):
        r1[k] = r[1, k]
        v1[k] = v[1, k]
    for k in T.unroll(3):
        r2[k] = r[2, k]
        v2[k] = v[2, k]
    for k in T.unroll(3):
        r3[k] = r[3, k]
        v3[k] = v[3, k]
    if I[I[Field.dat_candidates] + 5 * e] == 0:
        closest_triangle(r1, r2, r3, r0, close)
        for k in T.unroll(3):
            sep[k] = r[0, k] - close[k]
        if norm(sep) < 1e-12 * F[I[Field.length_scale]]:
            for k in T.unroll(3):
                n[k] = 0.0
                plane[k] = r[0, k]
        else:
            unit(sep, n)
            a = T.alloc_var("float32", init=T.max(-dot(n, v0), 0.0))
            b = T.alloc_var(
                "float32",
                init=T.max(T.max(dot(n, v1), dot(n, v2)), T.max(dot(n, v3), 0.0)),
            )
            for k in T.unroll(3):
                plane[k] = close[k] + sep[k] * T.if_then_else(
                    a + b == 0, 0.5, clamp(b / (a + b), 0.05, 0.95)
                )
            for j in T.unroll(4):
                for k in T.unroll(3):
                    current_r[k] = r[j, k]
                    current_v[k] = v[j, k]
                hit(current_r, current_v, n, plane, 1e-8, h, F[I[Field.length_scale]])
                dummy[j] = T.int32(T.if_then_else(j == 0, a == 0, b == 0) or h[0] == 0)
    else:
        edge_st(
            r0,
            r1,
            r2,
            r3,
            st,
        )
        for k in T.unroll(3):
            c1[k] = r[0, k] + (r[1, k] - r[0, k]) * st[0]
            c2[k] = r[2, k] + (r[3, k] - r[2, k]) * st[1]
            sep[k] = c1[k] - c2[k]
        if norm(sep) < 1e-12 * F[I[Field.length_scale]]:
            robust_normal(r0, r1, r2, r3, n, F[I[Field.length_scale]])
            for k in T.unroll(3):
                plane[k] = c1[k] * 0.5 + c2[k] * 0.5
        else:
            unit(sep, n)
            a = T.alloc_var("float32", init=T.max(T.max(-dot(n, v0), -dot(n, v1)), 0.0))
            b = T.alloc_var("float32", init=T.max(T.max(dot(n, v2), dot(n, v3)), 0.0))
            for k in T.unroll(3):
                plane[k] = c2[k] + sep[k] * T.if_then_else(
                    a + b == 0, 0.5, clamp(b / (a + b), 0.05, 0.95)
                )
            for j in T.unroll(4):
                for k in T.unroll(3):
                    current_r[k] = r[j, k]
                    current_v[k] = v[j, k]
                hit(current_r, current_v, n, plane, 1e-6, h, F[I[Field.length_scale]])
                dummy[j] = T.int32(T.if_then_else(j < 2, a == 0, b == 0) or h[0] == 0)
    for j in T.unroll(4):
        if dummy[j] == 0:
            for k in T.unroll(3):
                current_r[k] = r[j, k]
                current_v[k] = v[j, k]
            factor(
                current_r,
                current_v,
                n,
                plane,
                F[I[Field.dat_eps]],
                F[I[Field.dat_gamma]],
                t,
            )
            T.atomic_min(Factors[I[I[Field.dat_candidates] + 5 * e + j + 1]], t[0])


@T.macro
def dual(e, I, F, Q, L, K):
    x = T.alloc_local((3,), "float32")
    old = T.alloc_local((3,), "float32")
    slip = T.alloc_local((3,), "float32")
    normal = T.alloc_local((3,), "float32")
    lam = T.alloc_local((3,), "float32")
    tangent = T.alloc_local((3,), "float32")
    force = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        x[k] = 0.0
        old[k] = 0.0
    for j in T.unroll(4):
        v = T.alloc_var("int32", init=I[I[Field.contact_ids] + 4 * e + j])
        if v >= 0:
            weight = F[I[Field.contact_weights] + 4 * e + j]
            for k in T.unroll(3):
                x[k] += Q[v, k] * weight
                old[k] += F[I[Field.old_q] + 3 * v + k] * weight
    for k in T.unroll(3):
        slip[k] = x[k] - old[k] - F[I[Field.contact_slip_offset] + 3 * e + k]
        normal[k] = F[I[Field.contact_normals] + 3 * e + k]
        lam[k] = L[e, k]
    depth = T.alloc_var(
        "float32", init=F[I[Field.contact_params] + 7 * e + 5] - dot(normal, x)
    )
    kn = K[e]
    eff = T.alloc_var(
        "float32",
        init=T.if_then_else(
            depth < 0,
            depth,
            depth
            - F[I[Field.contact_params] + 7 * e + 4]
            * F[I[Field.contact_params] + 7 * e + 3],
        ),
    )
    oldn = T.alloc_var("float32", init=dot(lam, normal))
    fn = T.alloc_var("float32", init=T.max(0.0, oldn + kn * eff))
    ns = T.alloc_var("float32", init=dot(normal, slip))
    for k in T.unroll(3):
        tangent[k] = lam[k] - normal[k] * oldn - kn * (slip[k] - normal[k] * ns)
    length = T.alloc_var("float32", init=norm(tangent))
    limit = T.alloc_var("float32", init=F[I[Field.contact_params] + 7 * e + 1] * fn)
    if length > limit and length > 0:
        for k in T.unroll(3):
            tangent[k] *= limit / length
    for k in T.unroll(3):
        force[k] = normal[k] * fn + tangent[k]
        L[e, k] = force[k]
    if dot(force, normal) > 0:
        K[e] += F[I[Field.contact_params] + 7 * e + 6] * T.max(depth, 0.0)
