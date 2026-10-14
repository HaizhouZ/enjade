# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Contact geometry and force laws; numerical provenance in THIRD_PARTY.md."""

import tilelang.language.common as T

from vertex_lab.common.arguments import local_arrays
from vertex_lab.common.fields import Field
from vertex_lab.common.math import cross, dot


@T.macro
def closest_triangle(a, b, c, p, out, dtype="float32", bary=None):
    ab, ac, ap, bp, cp = local_arrays(5, (3,), dtype)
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
        if bary is not None:
            bary[0], bary[1], bary[2] = 1.0, 0.0, 0.0
        for k in T.unroll(3):
            out[k] = a[k]
    elif d3 >= 0 and d4 <= d3:
        if bary is not None:
            bary[0], bary[1], bary[2] = 0.0, 1.0, 0.0
        for k in T.unroll(3):
            out[k] = b[k]
    elif d6 >= 0 and d5 <= d6:
        if bary is not None:
            bary[0], bary[1], bary[2] = 0.0, 0.0, 1.0
        for k in T.unroll(3):
            out[k] = c[k]
    elif vc <= 0 and d1 >= 0 and d3 <= 0:
        if bary is not None:
            v = T.alloc_var(dtype, init=d1 / (d1 - d3))
            bary[0], bary[1], bary[2] = 1.0 - v, v, 0.0
        for k in T.unroll(3):
            out[k] = a[k] + ab[k] * (d1 / (d1 - d3))
    elif vb <= 0 and d2 >= 0 and d6 <= 0:
        if bary is not None:
            v = T.alloc_var(dtype, init=d2 / (d2 - d6))
            bary[0], bary[1], bary[2] = 1.0 - v, 0.0, v
        for k in T.unroll(3):
            out[k] = a[k] + ac[k] * (d2 / (d2 - d6))
    elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
        if bary is not None:
            v = T.alloc_var(dtype, init=(d4 - d3) / ((d4 - d3) + (d5 - d6)))
            bary[0], bary[1], bary[2] = 0.0, 1.0 - v, v
        for k in T.unroll(3):
            out[k] = b[k] + (c[k] - b[k]) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    else:
        inv = T.alloc_var(dtype, init=1.0 / (va + vb + vc))
        if bary is not None:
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
def diff_product(a, b, c, d, out):
    # Keep the separately rounded product and both original fused operations.
    cd = T.alloc_var("float32", init=c * d)
    err = T.alloc_var("float32", init=T.ieee_fmaf(-c, d, cd))
    out[0] = T.ieee_fmaf(a, b, -cd) + err


@T.macro
def edge_st(p1, q1, p2, q2, out, epsilon=None, dtype="float32"):
    d1, d2, r = local_arrays(3, (3,), dtype)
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
    # A physical displacement tolerance must not collapse valid short edges.
    if (a == 0.0 and e == 0.0) if epsilon is None else (a <= epsilon and e <= epsilon):
        pass
    elif (a == 0.0) if epsilon is None else (a <= epsilon):
        out[1] = clamp(f / e, 0.0, 1.0)
    elif (e == 0.0) if epsilon is None else (e <= epsilon):
        out[0] = clamp(-dot(d1, r) / a, 0.0, 1.0)
    else:
        c = T.alloc_var(dtype, init=dot(d1, r))
        b = T.alloc_var(dtype, init=dot(d1, d2))
        if epsilon is None:
            # |d1 x d2|^2 avoids subtracting nearly equal rounded dot products.
            axis = T.alloc_local((3,), dtype)
            bridge = T.alloc_local((3,), dtype)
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
        elif dtype == "float64":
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
def robust_normal(a, b, c, d, out, length_scale=1.0):
    v, w, ref, bridge, axis, temp = local_arrays(6, (3,), "float32")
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
def mesh_ids(I, kind, left, right, ids):
    if kind == 0:
        ids[0] = left
        for h in T.unroll(3):
            ids[h + 1] = I[I[Field.surface_tri_indices] + right * 3 + h]
    else:
        for h in T.unroll(2):
            ids[h] = I[I[Field.surface_edge_indices] + left * 4 + h + 2]
            ids[h + 2] = I[I[Field.surface_edge_indices] + right * 4 + h + 2]


@T.macro
def pair_geometry(kind, x, weights, normal, distance, epsilon=None):
    """Shared closest features; physical geometry stays centered and unnormalized.

    DAT supplies its own degeneracy tolerance and preserves its original
    world-coordinate projection and distance rounding.
    """
    a, b, c, d, point, bary = local_arrays(6, (3,), "float32")
    st = T.alloc_local((2,), "float32")
    for k in T.unroll(3):
        if epsilon is None:
            a[k] = 0.0
            b[k] = x[1, k] - x[0, k]
            c[k] = x[2, k] - x[0, k]
            d[k] = x[3, k] - x[0, k]
        else:
            a[k] = x[0, k]
            b[k] = x[1, k]
            c[k] = x[2, k]
            d[k] = x[3, k]
    if kind == 0:
        closest_triangle(b, c, d, a, point, bary=bary)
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
        elif epsilon is None:
            normal[k] = st[0] * b[k] - (c[k] + st[1] * (d[k] - c[k]))
        else:
            normal[k] = 0.0
            for j in T.unroll(4):
                normal[k] += weights[j] * x[j, k]
    if epsilon is not None:
        magnitude = T.alloc_var("float32", init=norm(normal))
        if kind == 0:
            distance[0] = magnitude
        else:
            for k in T.unroll(3):
                point[k] = c[k] + st[1] * (d[k] - c[k]) - (a[k] + st[0] * (b[k] - a[k]))
            distance[0] = norm(point)
        for k in T.unroll(3):
            normal[k] /= T.max(magnitude, 1e-30)
