# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Per-color VBD DAT reference geometry and truncation."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.contact.tile_contact import (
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
from vertex_lab.aot.kernel_api import (
    make_geometry_dat as make_geometry_dat,
)
from vertex_lab.aot.kernel_api import (
    make_parallel_dat as make_parallel_dat,
    make_final_dat as make_final_dat,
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


def geometry_dat_program(tile=128):
    worlds, n, ni, nf, cap = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap"))
    jobs = T.min(T.ceildiv(cap, tile), 4)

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


@T.macro
def displaced_plane(e, I, F, D, geometry, output):
    normal = T.alloc_local((3,), "float32")
    plane = T.alloc_local((3,), "float32")
    sep = T.alloc_local((3,), "float32")
    d0 = T.alloc_local((3,), "float32")
    d1 = T.alloc_local((3,), "float32")
    d2 = T.alloc_local((3,), "float32")
    d3 = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        normal[k] = geometry[k]
        plane[k] = geometry[k + 3]
        sep[k] = geometry[k + 6]
        d0[k] = D[I[I[Field.dat_candidates] + 5 * e + 1], k]
        d1[k] = D[I[I[Field.dat_candidates] + 5 * e + 2], k]
        d2[k] = D[I[I[Field.dat_candidates] + 5 * e + 3], k]
        d3[k] = D[I[I[Field.dat_candidates] + 5 * e + 4], k]
    kind = I[I[Field.dat_candidates] + 5 * e]
    a = T.alloc_var("float32", init=0.0)
    b = T.alloc_var("float32", init=0.0)
    if geometry[9] == 0:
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
    for k in T.unroll(3):
        output[k] = normal[k]
        output[k + 3] = plane[k]
    output[6] = a
    output[7] = b
    output[8] = geometry[9]
    output[9] = T.float32(kind)


def parallel_dat_program(prepare=False, pairs=32):
    worlds, n, ni, nf, cap = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap"))
    jobs = T.min(T.ceildiv(cap, pairs), 8)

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
            Planes = T.alloc_shared((pairs, 10), "float32")
            for step in T.serial(T.ceildiv(I[Field.candidate_count], jobs * pairs)):
                for p in T.Parallel(pairs):
                    e = (step * jobs + bx) * pairs + p
                    if e < I[Field.candidate_count]:
                        geometry = T.alloc_local((10,), "float32")
                        if prepare:
                            reference_geometry(e, I, F, geometry)
                            for k in T.unroll(10):
                                Geometries[world, e, k] = geometry[k]
                        else:
                            for k in T.unroll(10):
                                geometry[k] = Geometries[world, e, k]
                        output = T.alloc_local((10,), "float32")
                        displaced_plane(e, I, F, D, geometry, output)
                        for k in T.unroll(10):
                            Planes[p, k] = output[k]
                for p, endpoint in T.Parallel(pairs, 4):
                    row = (step * jobs + bx) * pairs + p
                    if row < I[Field.candidate_count]:
                        vertex = I[I[Field.dat_candidates] + 5 * row + endpoint + 1]
                        rr = T.alloc_local((3,), "float32")
                        dd = T.alloc_local((3,), "float32")
                        normal = T.alloc_local((3,), "float32")
                        plane = T.alloc_local((3,), "float32")
                        h = T.alloc_local((1,), "int32")
                        t = T.alloc_local((1,), "float32")
                        for k in T.unroll(3):
                            rr[k] = F[I[Field.reference] + 3 * vertex + k]
                            dd[k] = D[vertex, k]
                            normal[k] = Planes[p, k]
                            plane[k] = Planes[p, k + 3]
                        dummy = T.alloc_var("int32", init=0)
                        kind = T.int32(Planes[p, 9])
                        if Planes[p, 8] == 0:
                            hit(
                                rr,
                                dd,
                                normal,
                                plane,
                                T.if_then_else(kind == 0, 1e-08, 1e-06),
                                h,
                                F[I[Field.length_scale]],
                            )
                            dummy = T.int32(
                                T.if_then_else(
                                    T.if_then_else(
                                        kind == 0, endpoint == 0, endpoint < 2
                                    ),
                                    Planes[p, 6] == 0,
                                    Planes[p, 7] == 0,
                                )
                                or h[0] == 0
                            )
                        if dummy == 0:
                            factor(
                                rr,
                                dd,
                                normal,
                                plane,
                                F[I[Field.dat_eps]],
                                F[I[Field.dat_gamma]],
                                t,
                            )
                            T.atomic_min(Factors[vertex], t[0])

    return main


def final_dat_program(pairs=32):
    worlds, n, ni, nf, cap = (T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "cap"))
    jobs = T.min(T.ceildiv(cap, pairs), 8)

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        Geometries: T.Tensor((worlds, cap, 10), "float32"),
        color: T.int32,
        PlaneCounts: T.Tensor((worlds,), "int32"),
        reset_plane: T.int32,
    ):
        with T.Kernel(jobs, worlds) as (bx, world):
            if bx == 0 and reset_plane != 0:
                PlaneCounts[world] = 0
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
            Planes = T.alloc_shared((pairs, 10), "float32")
            for step in T.serial(T.ceildiv(I[Field.candidate_count], jobs * pairs)):
                for p in T.Parallel(pairs):
                    e = (step * jobs + bx) * pairs + p
                    if e < I[Field.candidate_count]:
                        geometry = T.alloc_local((10,), "float32")
                        for k in T.unroll(10):
                            geometry[k] = Geometries[world, e, k]
                        output = T.alloc_local((10,), "float32")
                        displaced_plane(e, I, F, D, geometry, output)
                        for k in T.unroll(10):
                            Planes[p, k] = output[k]
                for p, endpoint in T.Parallel(pairs, 4):
                    row = (step * jobs + bx) * pairs + p
                    if row < I[Field.candidate_count]:
                        vertex = I[I[Field.dat_candidates] + 5 * row + endpoint + 1]
                        rr = T.alloc_local((3,), "float32")
                        dd = T.alloc_local((3,), "float32")
                        normal = T.alloc_local((3,), "float32")
                        plane = T.alloc_local((3,), "float32")
                        h = T.alloc_local((1,), "int32")
                        t = T.alloc_local((1,), "float32")
                        for k in T.unroll(3):
                            rr[k] = F[I[Field.reference] + 3 * vertex + k]
                            dd[k] = D[vertex, k]
                            normal[k] = Planes[p, k]
                            plane[k] = Planes[p, k + 3]
                        dummy = T.alloc_var("int32", init=0)
                        kind = T.int32(Planes[p, 9])
                        if Planes[p, 8] == 0:
                            hit(
                                rr,
                                dd,
                                normal,
                                plane,
                                T.if_then_else(kind == 0, 1e-08, 1e-06),
                                h,
                                F[I[Field.length_scale]],
                            )
                            dummy = T.int32(
                                T.if_then_else(
                                    T.if_then_else(
                                        kind == 0, endpoint == 0, endpoint < 2
                                    ),
                                    Planes[p, 6] == 0,
                                    Planes[p, 7] == 0,
                                )
                                or h[0] == 0
                            )
                        if dummy == 0:
                            factor(
                                rr,
                                dd,
                                normal,
                                plane,
                                F[I[Field.dat_eps]],
                                F[I[Field.dat_gamma]],
                                t,
                            )
                            T.atomic_min(Factors[vertex], t[0])

    return main
