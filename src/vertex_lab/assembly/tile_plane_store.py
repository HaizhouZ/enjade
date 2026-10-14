# ruff: noqa: E741
"""Direct (plane, vertex, world) state; no contact rows or history mirrors."""

import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.tile_math import dot
from vertex_lab.common.tile_math import sym_index
from vertex_lab.contact.tile_contact_area import plane_area


from vertex_lab.aot.kernel_api import (
    make_plane_table as make_plane_table,
    make_plane_count as make_plane_count,
)


@T.macro
def plane_force(
    vertex,
    world,
    planes,
    F,
    Q,
    layout,
    system,
    position=None,
    previous=None,
    plane_index=None,
):
    area = plane_area(vertex, F, layout)
    State, Active = planes.state, planes.active
    Depth, Table = planes.depth, planes.table
    force, h = system.force, system.hessian
    for index in T.serial(planes.count if plane_index is None else 1):
        plane = index if plane_index is None else plane_index
        if Active[plane, vertex, world] != 0:
            normal = T.alloc_local((3,), "float32")
            x = T.alloc_local((3,), "float32")
            slip = T.alloc_local((3,), "float32")
            lam = T.alloc_local((3,), "float32")
            tangent = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                normal[k] = Table[world, plane, k]
                x[k] = Q[vertex, k] if position is None else position[k]
                slip[k] = x[k] - (
                    F[layout[Field.old_q] + 3 * vertex + k]
                    if previous is None
                    else previous[k]
                )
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
                    fc[a] += -eta * ns * normal[a]
                force[a] += area * fc[a]
                for b in T.unroll(3):
                    if a == b:
                        h[a, b] += area * alpha
                    h[a, b] += (
                        area * beta * Table[world, plane, 16 + sym_index(a, b, 3)]
                    )


def plane_table_program():
    worlds, planes, nf = (T.dynamic(name) for name in ("worlds", "planes", "nf"))

    @T.prim_func
    def main(
        F: T.Tensor((worlds, nf), "float32"),
        Planes: T.Tensor((worlds, planes, 4), "float32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        PreviousNormals: T.Tensor((worlds, planes, 3), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        Counts: T.Tensor((worlds,), "int32"),
        dt_offset: T.int32,
    ):
        with T.Kernel(worlds, threads=32) as world:
            if T.get_thread_binding() == 0:
                for p in T.serial(planes):
                    for k in T.unroll(3):
                        Table[world, p, k] = Planes[world, p, k]
                        Table[world, p, 4 + k] = PreviousNormals[world, p, k]
                    Table[world, p, 3] = Settings[world, 9] + Planes[world, p, 3]
                    Table[world, p, 7] = Planes[world, p, 3]
                    Table[world, p, 8] = Settings[world, 11]
                    Table[world, p, 9] = Settings[world, 12] / F[world, dt_offset]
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


def plane_count_program():
    worlds = T.dynamic("worlds")

    @T.prim_func
    def main(
        Counts: T.Tensor((worlds,), "int32"), Status: T.Tensor((worlds, 3), "int32")
    ):
        with T.Kernel(1):
            for w in T.Parallel(worlds):
                Status[w, 1] += Counts[w]

    return main


@T.macro
def plane_dual_point(
    vertex,
    world,
    plane,
    position,
    st,
    F,
    Active,
    Depth,
    Table,
    PreviousNormals,
    Status,
    layout,
    previous=None,
):
    if vertex == 0:
        for k in T.unroll(3):
            PreviousNormals[world, plane, k] = Table[world, plane, k]
    if Active[plane, vertex, world] != 0:
        normal = T.alloc_local((3,), "float32")
        lam = T.alloc_local((3,), "float32")
        x = T.alloc_local((3,), "float32")
        slip = T.alloc_local((3,), "float32")
        tangent = T.alloc_local((3,), "float32")
        force = T.alloc_local((3,), "float32")
        for k in T.unroll(3):
            normal[k] = Table[world, plane, k]
            lam[k] = st[k]
            x[k] = position[k]
            slip[k] = x[k] - (
                F[world, layout[Field.old_q] + 3 * vertex + k]
                if previous is None
                else previous[k]
            )
        depth = Table[world, plane, 3] - dot(normal, x)
        kn = st[3]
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
        limit = Table[world, plane, 8] * fn
        if length > limit and length > 0:
            for k in T.unroll(3):
                tangent[k] *= limit / length
        for k in T.unroll(3):
            force[k] = normal[k] * fn + tangent[k]
            st[k] = force[k]
            if not T.abs(force[k]) < T.infinity("float32"):
                T.atomic_or(Status[world, 2], 2)
        if dot(force, normal) > 0:
            st[3] += Table[world, plane, 11] * T.max(depth, 0.0)
        if not T.abs(st[3]) < T.infinity("float32"):
            T.atomic_or(Status[world, 2], 2)


@T.macro
def plane_refresh_point(
    vertex,
    world,
    plane,
    position,
    st,
    I,
    F,
    Active,
    Depth,
    Table,
    Counts,
    layout,
    first,
    previous=None,
    eligibility=None,
):
    dist = T.alloc_var("float32", init=-Table[world, plane, 7])
    future = T.alloc_var("float32", init=-Table[world, plane, 7])
    c0 = T.alloc_var("float32", init=Table[world, plane, 3])
    for k in T.unroll(3):
        coord = T.if_then_else(
            Table[world, plane, 15] != 0,
            (
                F[world, layout[Field.old_q] + 3 * vertex + k]
                if previous is None
                else previous[k]
            ),
            position[k],
        )
        dist += Table[world, plane, k] * coord
        future += (
            Table[world, plane, k] * F[world, layout[Field.inertia] + 3 * vertex + k]
        )
        c0 -= Table[world, plane, k] * (
            F[world, layout[Field.old_q] + 3 * vertex + k]
            if previous is None
            else previous[k]
        )
    if Table[world, plane, 15] != 0:
        future = dist
    eligible = (
        layout[Field.collision_vertex_mask] == 0
        or I[world, layout[Field.collision_vertex_mask] + vertex] != 0
    )
    if eligibility is not None:
        eligible = eligibility
    live = (
        eligible
        and (
            I[world, layout[Field.particle_flags] + vertex] & 1 != 0
            or (
                layout[Field.body_count] > 0
                and vertex >= layout[Field.soft_vertex_count]
            )
        )
        and T.min(dist, T.if_then_else(0 != 0, future, dist)) < Table[world, plane, 14]
    )
    if live:
        Counts[0] += 1
    if 0 == 0:
        if live:
            ln = T.alloc_var("float32", init=0.0)
            alignment = T.alloc_var("float32", init=0.0)
            old = T.alloc_local((3,), "float32")
            tangent = T.alloc_local((3,), "float32")
            normal = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                old[k] = st[k]
                normal[k] = Table[world, plane, k]
                alignment += (
                    T.if_then_else(
                        first, Table[world, plane, 4 + k], Table[world, plane, k]
                    )
                    * normal[k]
                )
                ln += old[k] * T.if_then_else(
                    first, Table[world, plane, 4 + k], Table[world, plane, k]
                )
            stiff = T.alloc_var("float32", init=Table[world, plane, 13])
            if Active[plane, vertex, world] != 0 and alignment > 0.5:
                ln = T.max(ln, 0.0)
                for k in T.unroll(3):
                    tangent[k] = old[k] - ln * T.if_then_else(
                        first, Table[world, plane, 4 + k], Table[world, plane, k]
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
                    st[k] = T.if_then_else(
                        first != 0,
                        Table[world, plane, 10] * Table[world, plane, 12],
                        1.0,
                    ) * (ln * normal[k] + tangent[k] * scale)
                stiff = T.max(
                    stiff,
                    st[3] * T.if_then_else(first != 0, Table[world, plane, 12], 1.0),
                )
            else:
                for k in T.unroll(3):
                    st[k] = 0.0
            st[3] = stiff
            Depth[plane, vertex, world] = T.max(c0, 0.0)
            Active[plane, vertex, world] = 1
        else:
            Active[plane, vertex, world] = 0


@T.macro
def plane_prediction_point(
    vertex, world, position, I, F, Table, Counts, layout, planes, swept
):
    if (
        layout[Field.collision_vertex_mask] == 0
        or I[world, layout[Field.collision_vertex_mask] + vertex] != 0
    ):
        for plane in T.serial(planes):
            dist = T.alloc_var("float32", init=-Table[world, plane, 7])
            future = T.alloc_var("float32", init=-Table[world, plane, 7])
            c0 = T.alloc_var("float32", init=Table[world, plane, 3])
            for k in T.unroll(3):
                coord = T.if_then_else(
                    Table[world, plane, 15] != 0,
                    F[world, layout[Field.old_q] + 3 * vertex + k],
                    position[k],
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
                I[world, layout[Field.particle_flags] + vertex] & 1 != 0
                and T.min(dist, T.if_then_else(swept != 0, future, dist))
                < Table[world, plane, 14]
            )
            if live:
                T.atomic_add(Counts[world], 1, return_prev=True)
