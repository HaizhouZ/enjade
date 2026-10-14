# ruff: noqa: E741
"""Accurate rigid-pair separating normals; simulation state stays FP32."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.tile_math import dot
from vertex_lab.contact.retained_dat.tile_contact import closest_triangle, edge_st


@T.macro
def body_reference_geometry(e, I, F, geometry):
    points = T.alloc_local((4, 3), "float64")
    a = T.alloc_local((3,), "float64")
    b = T.alloc_local((3,), "float64")
    c = T.alloc_local((3,), "float64")
    d = T.alloc_local((3,), "float64")
    first = T.alloc_local((3,), "float64")
    second = T.alloc_local((3,), "float64")
    sep = T.alloc_local((3,), "float64")
    st = T.alloc_local((2,), "float64")
    for h in T.unroll(4):
        vertex = I[I[Field.dat_candidates] + 5 * e + h + 1]
        for k in T.unroll(3):
            points[h, k] = T.float64(F[I[Field.reference] + 3 * vertex + k])
    for k in T.unroll(3):
        a[k], b[k], c[k], d[k] = points[0, k], points[1, k], points[2, k], points[3, k]
    if I[I[Field.dat_candidates] + 5 * e] == 0:
        closest_triangle(b, c, d, a, second, dtype="float64")
        for k in T.unroll(3):
            first[k] = a[k]
    else:
        edge_st(a, b, c, d, st, epsilon=0.0, dtype="float64")
        for k in T.unroll(3):
            first[k] = a[k] + st[0] * (b[k] - a[k])
            second[k] = c[k] + st[1] * (d[k] - c[k])
    for k in T.unroll(3):
        sep[k] = first[k] - second[k]
    length = T.sqrt(dot(sep, sep))
    inverse_length = T.alloc_var(
        "float64", init=T.float64(1.0) / T.max(length, T.float64(1e-30))
    )
    for k in T.unroll(3):
        geometry[k] = T.float32(sep[k] * inverse_length)
        geometry[k + 3] = T.float32(second[k])
        geometry[k + 6] = T.float32(sep[k])
    geometry[9] = T.float32(length < 1e-12)
