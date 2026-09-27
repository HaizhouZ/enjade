"""Direct (plane, vertex, world) state; no contact rows or history mirrors."""

# ruff: noqa: E741
import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_math import dot
from .precompute_math import sym_index


# Table: normal 0:3, rho 3, previous normal 4:7, plane offset 7,
# mu 8, eta 9, alpha 10, beta 11, gamma 12, k_start 13,
# margin 14, frozen 15, normal Gram 16:22.
@T.macro
def plane_force(
    vertex, world, planes, F, Q, layout, State, Active, Depth, Table, force, h
):
    for plane in T.serial(planes):
        if Active[plane, vertex, world] != 0:
            normal = T.alloc_local((3,), "float32")
            x = T.alloc_local((3,), "float32")
            slip = T.alloc_local((3,), "float32")
            lam = T.alloc_local((3,), "float32")
            tangent = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                normal[k] = Table[world, plane, k]
                x[k] = Q[vertex, k]
                slip[k] = x[k] - F[layout[Field.old_q] + 3 * vertex + k]
                lam[k] = State[plane, vertex, k, world]
            depth = Table[world, plane, 3] - dot(normal, x)
            kn = State[plane, vertex, 3, world]
            mu = Table[world, plane, 8]
            eta = Table[world, plane, 9]
            eff = T.if_then_else(
                depth < 0,
                depth,
                depth - Table[world, plane, 10] * Depth[plane, vertex, world],
            )
            oldn = dot(lam, normal)
            fn = T.max(0.0, oldn + kn * eff)
            ns = dot(normal, slip)
            for k in T.unroll(3):
                tangent[k] = lam[k] - normal[k] * oldn - kn * (slip[k] - normal[k] * ns)
            length = T.sqrt(dot(tangent, tangent))
            limit = mu * fn
            if length > limit and length > 0:
                for k in T.unroll(3):
                    tangent[k] *= limit / length
            fc = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                fc[k] = normal[k] * fn + tangent[k]
            active = dot(fc, normal) > 0
            alpha = T.if_then_else(active and mu > 0, kn, 0.0)
            beta = T.if_then_else(
                active,
                T.if_then_else(mu > 0, 0.0, kn) + T.if_then_else(ns < 0, eta, 0.0),
                0.0,
            )
            for a in T.unroll(3):
                if active and ns < 0:
                    fc[a] += (-eta * ns) * normal[a]
                force[a] += fc[a]
                for b in T.unroll(3):
                    if a == b:
                        h[a, b] += alpha
                    h[a, b] += beta * Table[world, plane, 16 + sym_index(a, b, 3)]


@jit
def make_plane_table(worlds, planes, ni, nf, layout):
    @T.prim_func
    def main(
        F: T.Tensor((worlds, nf), "float32"),
        Planes: T.Tensor((worlds, planes, 4), "float32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        PreviousNormals: T.Tensor((worlds, planes, 3), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        Counts: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(worlds) as world:
            for p in T.Parallel(planes):
                for k in T.unroll(3):
                    Table[world, p, k] = Planes[world, p, k]
                    Table[world, p, 4 + k] = PreviousNormals[world, p, k]
                Table[world, p, 3] = Settings[world, 9] + Planes[world, p, 3]
                Table[world, p, 7] = Planes[world, p, 3]
                Table[world, p, 8] = Settings[world, 11]
                Table[world, p, 9] = Settings[world, 12] / F[world, layout[Field.dt]]
                Table[world, p, 10] = Settings[world, 4]
                Table[world, p, 11] = Settings[world, 5]
                Table[world, p, 12] = Settings[world, 6]
                Table[world, p, 13] = Settings[world, 7]
                Table[world, p, 14] = Settings[world, 10]
                Table[world, p, 15] = Settings[world, 13]
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        if b >= a:
                            Table[world, p, 16 + sym_index(a, b, 3)] = (
                                Planes[world, p, a] * Planes[world, p, b]
                            )
                if p == 0:
                    Counts[world] = 0

    return main


@jit
def make_plane_refresh(worlds, n, ni, nf, cap, planes, layout, tile=128):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        State: T.Tensor((planes, n, 4, worlds), "float32"),
        Active: T.Tensor((planes, n, worlds), "int32"),
        Depth: T.Tensor((planes, n, worlds), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        Counts: T.Tensor((worlds,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        predict: T.int32,
        swept: T.int32,
        first: T.int32,
    ):
        with T.Kernel(T.ceildiv(n, max(1, tile // worlds))) as bx:
            for j, world in T.Parallel(max(1, tile // worlds), worlds):
                vertex = bx * max(1, tile // worlds) + j
                if vertex < n:
                    for plane in T.serial(planes):
                        dist = T.alloc_var("float32", init=-Table[world, plane, 7])
                        future = T.alloc_var("float32", init=-Table[world, plane, 7])
                        c0 = T.alloc_var("float32", init=Table[world, plane, 3])
                        for k in T.unroll(3):
                            coord = T.if_then_else(
                                Table[world, plane, 15] != 0,
                                F[world, layout[Field.old_q] + 3 * vertex + k],
                                Q[world, vertex, k],
                            )
                            dist += Table[world, plane, k] * coord
                            future += (
                                Table[world, plane, k]
                                * F[world, layout[Field.inertia] + 3 * vertex + k]
                            )
                            c0 -= (
                                Table[world, plane, k]
                                * F[world, layout[Field.old_q] + 3 * vertex + k]
                            )
                        if Table[world, plane, 15] != 0:
                            future = dist
                        live = (
                            I[world, layout[Field.particle_flags] + vertex] & 1
                        ) != 0 and T.min(
                            dist, T.if_then_else(swept != 0, future, dist)
                        ) < Table[world, plane, 14]
                        if live:
                            previous = T.atomic_add(Counts[world], 1, return_prev=True)
                            if Status[world, 1] + previous + 1 > cap:
                                T.atomic_or(Status[world, 2], 1)
                        if predict == 0:
                            if live:
                                ln = T.alloc_var("float32", init=0.0)
                                alignment = T.alloc_var("float32", init=0.0)
                                old = T.alloc_local((3,), "float32")
                                tangent = T.alloc_local((3,), "float32")
                                normal = T.alloc_local((3,), "float32")
                                for k in T.unroll(3):
                                    old[k] = State[plane, vertex, k, world]
                                    normal[k] = Table[world, plane, k]
                                    alignment += Table[world, plane, 4 + k] * normal[k]
                                    ln += old[k] * Table[world, plane, 4 + k]
                                stiff = T.alloc_var(
                                    "float32", init=Table[world, plane, 13]
                                )
                                if (
                                    Active[plane, vertex, world] != 0
                                    and alignment > 0.5
                                ):
                                    ln = T.max(ln, 0.0)
                                    for k in T.unroll(3):
                                        tangent[k] = (
                                            old[k] - ln * Table[world, plane, 4 + k]
                                        )
                                    projection = dot(tangent, normal)
                                    for k in T.unroll(3):
                                        tangent[k] -= projection * normal[k]
                                    scale = T.min(
                                        1.0,
                                        Table[world, plane, 8]
                                        * ln
                                        / T.max(T.sqrt(dot(tangent, tangent)), 1e-30),
                                    )
                                    for k in T.unroll(3):
                                        State[plane, vertex, k, world] = T.if_then_else(
                                            first != 0,
                                            Table[world, plane, 10]
                                            * Table[world, plane, 12],
                                            1.0,
                                        ) * (ln * normal[k] + tangent[k] * scale)
                                    stiff = T.max(
                                        stiff,
                                        State[plane, vertex, 3, world]
                                        * T.if_then_else(
                                            first != 0, Table[world, plane, 12], 1.0
                                        ),
                                    )
                                else:
                                    for k in T.unroll(3):
                                        State[plane, vertex, k, world] = 0.0
                                State[plane, vertex, 3, world] = stiff
                                Depth[plane, vertex, world] = T.max(c0, 0.0)
                                Active[plane, vertex, world] = 1
                            else:
                                Active[plane, vertex, world] = 0

    return main


@jit
def make_plane_dual(worlds, n, ni, nf, planes, layout, tile=128):
    @T.prim_func
    def main(
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        State: T.Tensor((planes, n, 4, worlds), "float32"),
        Active: T.Tensor((planes, n, worlds), "int32"),
        Depth: T.Tensor((planes, n, worlds), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        PreviousNormals: T.Tensor((worlds, planes, 3), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, max(1, tile // worlds))) as bx:
            for j, world in T.Parallel(max(1, tile // worlds), worlds):
                v = bx * max(1, tile // worlds) + j
                if v < n:
                    for p in T.serial(planes):
                        if v == 0:
                            for k in T.unroll(3):
                                PreviousNormals[world, p, k] = Table[world, p, k]
                        if Active[p, v, world] != 0:
                            normal = T.alloc_local((3,), "float32")
                            lam = T.alloc_local((3,), "float32")
                            x = T.alloc_local((3,), "float32")
                            slip = T.alloc_local((3,), "float32")
                            tangent = T.alloc_local((3,), "float32")
                            force = T.alloc_local((3,), "float32")
                            for k in T.unroll(3):
                                normal[k] = Table[world, p, k]
                                lam[k] = State[p, v, k, world]
                                x[k] = Q[world, v, k]
                                slip[k] = (
                                    x[k] - F[world, layout[Field.old_q] + 3 * v + k]
                                )
                            depth = Table[world, p, 3] - dot(normal, x)
                            kn = State[p, v, 3, world]
                            eff = T.if_then_else(
                                depth < 0,
                                depth,
                                depth - Table[world, p, 10] * Depth[p, v, world],
                            )
                            oldn = dot(lam, normal)
                            fn = T.max(0.0, oldn + kn * eff)
                            ns = dot(normal, slip)
                            for k in T.unroll(3):
                                tangent[k] = (
                                    lam[k]
                                    - normal[k] * oldn
                                    - kn * (slip[k] - normal[k] * ns)
                                )
                            length = T.sqrt(dot(tangent, tangent))
                            limit = Table[world, p, 8] * fn
                            if length > limit and length > 0:
                                for k in T.unroll(3):
                                    tangent[k] *= limit / length
                            for k in T.unroll(3):
                                force[k] = normal[k] * fn + tangent[k]
                                State[p, v, k, world] = force[k]
                                if not T.abs(force[k]) < T.infinity("float32"):
                                    T.atomic_or(Status[world, 2], 2)
                            if dot(force, normal) > 0:
                                State[p, v, 3, world] += Table[world, p, 11] * T.max(
                                    depth, 0.0
                                )
                            if not T.abs(State[p, v, 3, world]) < T.infinity("float32"):
                                T.atomic_or(Status[world, 2], 2)

    return main


@jit
def make_plane_count(worlds):
    @T.prim_func
    def main(
        Counts: T.Tensor((worlds,), "int32"), Status: T.Tensor((worlds, 3), "int32")
    ):
        with T.Kernel(1):
            for w in T.Parallel(worlds):
                Status[w, 1] += Counts[w]

    return main
