# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Dynamic DAT closest features and reference geometry; retain its precision rules."""

import tilelang.language.common as T

from vertex_lab.common.arguments import local_arrays
from vertex_lab.common.fields import Field
from vertex_lab.contact.contact import (
    closest_triangle,
    edge_st,
    norm,
    robust_normal,
    unit,
)


@T.macro
def reference_geometry(e, I, F, Geometry):
    r = T.alloc_local((4, 3), "float32")
    a, b, c, d, close, c1, c2, sep, normal, base = local_arrays(10, (3,), "float32")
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
        edge_st(a, b, c, d, st, epsilon=1e-6)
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
