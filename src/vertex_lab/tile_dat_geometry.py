# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Reference-only DAT geometry and unchanged displacement-dependent truncation."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_contact import (
    closest_triangle,
    edge_st,
    robust_normal,
    unit,
    norm,
    dot,
    clamp,
    hit,
    factor,
)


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
        if norm(sep) < 1e-12 * F[I[Field.length_scale]]:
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
        if norm(sep) < 1e-12 * F[I[Field.length_scale]]:
            robust_normal(a, b, c, d, normal, F[I[Field.length_scale]])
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
    Geometry[9] = T.float32(norm(sep) < 1e-12 * F[I[Field.length_scale]])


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
            hit(
                rr,
                dd,
                normal,
                plane,
                T.if_then_else(kind == 0, 1e-8, 1e-6),
                h,
                F[I[Field.length_scale]],
            )
            dummy = T.int32(
                T.if_then_else(T.if_then_else(kind == 0, j == 0, j < 2), a == 0, b == 0)
                or h[0] == 0
            )
        if dummy == 0:
            factor(rr, dd, normal, plane, F[I[Field.dat_eps]], F[I[Field.dat_gamma]], t)
            T.atomic_min(Factors[vertex], t[0])


@jit
def make_geometry_dat(worlds: int, n: int, ni: int, nf: int, cap: int, tile: int = 128):
    # Stream the device-counted queue through a small logical tile set rather
    # than schedule one block for every unused capacity slot. No row limit.
    jobs = min(T.ceildiv(cap, tile), 4)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        Geometries: T.Tensor((worlds, cap, 10), "float32"),
        color: T.int32,
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * n * 3), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            for step in T.serial(T.ceildiv(I[Field.candidate_count], jobs * tile)):
                for j in T.Parallel(tile):
                    e = (step * jobs + bx) * tile + j
                    if e < I[Field.candidate_count]:
                        geometry = T.alloc_local((10,), "float32")
                        if color == 0:
                            reference_geometry(e, I, F, geometry)
                            for k in T.unroll(10):
                                Geometries[world, e, k] = geometry[k]
                        else:
                            for k in T.unroll(10):
                                geometry[k] = Geometries[world, e, k]
                        apply_geometry(e, I, F, D, Factors, geometry)

    return main
