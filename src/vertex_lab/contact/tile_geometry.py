# SPDX-License-Identifier: Apache-2.0
"""Native Newton triangle closest point and barycentrics, preserving feature branches."""

import tilelang.language.common as T
from vertex_lab.common.tile_math import dot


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
