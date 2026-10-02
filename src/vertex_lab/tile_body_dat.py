# ruff: noqa: E741
"""DAT divide planes with rigid-curve bounds, accepted once per whole body."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .retained_dat.tile_dat_geometry import apply_geometry


@T.macro
def curve_fraction(c, kappa, budget, gamma, result):
    # Solve .5*kappa*a*a + c*a <= budget. The stable branch avoids
    # cancellation at small budgets; a negative initial budget is not feasible.
    result[0] = 1.0
    if budget < 0:
        result[0] = 0.0
    elif c + 0.5 * kappa > budget:
        root = T.alloc_var("float32", init=1.0)
        if kappa > 0:
            d = T.sqrt(c * c + 2 * kappa * budget)
            if c >= 0:
                root = 2 * budget / T.max(d + c, 1e-30)
            else:
                root = (d - c) / kappa
        elif c > 0:
            root = budget / c
        result[0] = T.max(0.0, T.min(1.0, T.min(gamma * root, root - 1e-3)))


@jit
def make_body_dat(worlds, n, ni, nf, bodies, cap):
    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllD: T.Tensor((worlds, n, 3), "float32"),
        AllFactors: T.Tensor((worlds, n), "float32"),
        Geometry: T.Tensor((worlds, cap, 10), "float32"),
        Curve: T.Tensor((worlds, n, 5), "float32"),
        BodyFactor: T.Tensor((worlds, bodies), "float32"),
    ):
        with T.Kernel(min(8, T.ceildiv(cap, 128)), worlds, threads=128) as (block, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=w * n * 3), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=w * n), (n,), "float32"
            )
            for step in T.serial(
                T.ceildiv(I[Field.candidate_count], min(8, T.ceildiv(cap, 128)) * 128)
            ):
                for lane in T.Parallel(128):
                    e = (step * min(8, T.ceildiv(cap, 128)) + block) * 128 + lane
                    if e < I[Field.candidate_count]:
                        geom = T.alloc_local((10,), "float32")
                        ids = T.alloc_local((4,), "int32")
                        owner = T.alloc_local((4,), "int32")
                        has_body = T.alloc_var("bool", init=False)
                        for k in T.unroll(10):
                            geom[k] = Geometry[w, e, k]
                        for h in T.unroll(4):
                            ids[h] = I[I[Field.dat_candidates] + 5 * e + 1 + h]
                            owner[h] = I[I[Field.vertex_body] + ids[h]]
                            if owner[h] >= 0:
                                has_body = True
                        if not has_body:
                            apply_geometry(e, I, F, D, Factors, geom)
                        else:
                            kind = I[I[Field.dat_candidates] + 5 * e]
                            c = T.alloc_local((4,), "float32")
                            curvature = T.alloc_local((4,), "float32")
                            closing = T.alloc_local((2,), "float32")
                            closing[0], closing[1] = 0.0, 0.0
                            for h in T.unroll(4):
                                front = T.if_then_else(kind == 0, h == 0, h < 2)
                                sign = T.if_then_else(front, -1.0, 1.0)
                                v = ids[h]
                                c[h] = 0
                                curvature[h] = T.if_then_else(
                                    owner[h] >= 0, Curve[w, v, 3], 0.0
                                )
                                for k in T.unroll(3):
                                    c[h] += (
                                        sign
                                        * geom[k]
                                        * T.if_then_else(
                                            owner[h] >= 0, Curve[w, v, k], D[v, k]
                                        )
                                    )
                                side = T.if_then_else(front, 0, 1)
                                closing[side] = T.max(
                                    closing[side], c[h] + 0.5 * curvature[h]
                                )
                            fraction = T.if_then_else(
                                closing[0] + closing[1] == 0,
                                0.5,
                                T.max(
                                    0.05,
                                    T.min(0.95, closing[1] / (closing[0] + closing[1])),
                                ),
                            )
                            projections = T.alloc_local((4,), "float64")
                            lower = T.alloc_var("float64", init=T.infinity("float64"))
                            upper = T.alloc_var("float64", init=-T.infinity("float64"))
                            for h in T.unroll(4):
                                projections[h] = 0
                                for k in T.unroll(3):
                                    projections[h] += T.float64(geom[k]) * T.float64(
                                        F[I[Field.reference] + 3 * ids[h] + k]
                                    )
                                front = T.if_then_else(kind == 0, h == 0, h < 2)
                                if front:
                                    lower = T.min(lower, projections[h])
                                else:
                                    upper = T.max(upper, projections[h])
                            offset = upper + T.float64(fraction) * (lower - upper)
                            for h in T.unroll(4):
                                front = T.if_then_else(kind == 0, h == 0, h < 2)
                                budget = T.float32(
                                    T.if_then_else(
                                        front,
                                        projections[h] - offset,
                                        offset - projections[h],
                                    )
                                )
                                accepted = T.alloc_local((1,), "float32")
                                curve_fraction(
                                    c[h],
                                    curvature[h],
                                    budget,
                                    F[I[Field.dat_gamma]],
                                    accepted,
                                )
                                if geom[9] != 0 or lower < upper:
                                    accepted[0] = 0
                                if owner[h] >= 0:
                                    T.atomic_min(BodyFactor[w, owner[h]], accepted[0])
                                else:
                                    T.atomic_min(Factors[ids[h]], accepted[0])

    return main


@jit
def make_body_plane_dat(worlds, n, soft_n, bodies, ni, nf, layout, planes):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Curve: T.Tensor((worlds, n, 5), "float32"),
        Table: T.Tensor((worlds, max(1, planes), 22), "float32"),
        Factor: T.Tensor((worlds, bodies), "float32"),
    ):
        with T.Kernel(T.ceildiv((n - soft_n) * worlds, 128), threads=128) as block:
            for lane in T.Parallel(128):
                task = block * 128 + lane
                vertex, w = soft_n + task // worlds, task % worlds
                if vertex < n:
                    body = I[w, layout[Field.vertex_body] + vertex]
                    for plane in T.serial(planes):
                        budget = T.alloc_var("float32", init=-Table[w, plane, 7])
                        c = T.alloc_var("float32", init=0)
                        for i in T.unroll(3):
                            budget += (
                                Table[w, plane, i]
                                * F[w, layout[Field.reference] + 3 * vertex + i]
                            )
                            c -= Table[w, plane, i] * Curve[w, vertex, i]
                        accepted = T.alloc_local((1,), "float32")
                        curve_fraction(
                            c,
                            Curve[w, vertex, 3],
                            budget,
                            F[w, layout[Field.dat_gamma]],
                            accepted,
                        )
                        T.atomic_min(Factor[w, body], accepted[0])

    return main
