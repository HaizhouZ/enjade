# ruff: noqa: E741
"""Direct (plane, vertex, world) state; no contact rows or history mirrors."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.assembly.data import PlaneState
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.math import dot, sym_index
from vertex_lab.contact.contact_area import plane_area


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


@variants(())
def plane_table_program():
    worlds, planes, nf = T.dynamic("worlds planes nf")

    dimensions = dict(worlds=worlds, plane_storage=planes)

    @T.prim_func
    def main():
        inputs = arguments(F=T.Tensor((worlds, nf), "float32"))
        plane_state = PlaneState.declare(
            dimensions,
            (
                "planes",
                "settings",
                "previous_normals",
                "table",
                "counts",
            ),
            names={"table": "Table"},
        )
        inputs2 = arguments(dt_offset=T.int32)
        with T.Kernel(worlds, threads=32) as world:
            if T.get_thread_binding() == 0:
                for p in T.serial(planes):
                    for k in T.unroll(3):
                        plane_state.table[world, p, k] = plane_state.planes[world, p, k]
                        plane_state.table[world, p, 4 + k] = (
                            plane_state.previous_normals[world, p, k]
                        )
                    plane_state.table[world, p, 3] = (
                        plane_state.settings[world, 9] + plane_state.planes[world, p, 3]
                    )
                    plane_state.table[world, p, 7] = plane_state.planes[world, p, 3]
                    plane_state.table[world, p, 8] = plane_state.settings[world, 11]
                    plane_state.table[world, p, 9] = (
                        plane_state.settings[world, 12]
                        / inputs.F[world, inputs2.dt_offset]
                    )
                    plane_state.table[world, p, 10] = plane_state.settings[world, 4]
                    plane_state.table[world, p, 11] = plane_state.settings[world, 5]
                    plane_state.table[world, p, 12] = plane_state.settings[world, 6]
                    plane_state.table[world, p, 13] = plane_state.settings[world, 7]
                    plane_state.table[world, p, 14] = plane_state.settings[world, 10]
                    plane_state.table[world, p, 15] = plane_state.settings[world, 13]
                    for a in T.unroll(3):
                        for b in T.unroll(3):
                            if b >= a:
                                plane_state.table[world, p, 16 + sym_index(a, b, 3)] = (
                                    plane_state.planes[world, p, a]
                                    * plane_state.planes[world, p, b]
                                )
                    if p == 0:
                        plane_state.counts[world] = 0

    return main


@variants(())
def plane_count_program():
    worlds = T.dynamic("worlds")

    dimensions = dict(worlds=worlds)

    @T.prim_func
    def main():
        plane_state = PlaneState.declare(dimensions, ("counts",))
        inputs = arguments(Status=T.Tensor((worlds, 3), "int32"))
        with T.Kernel(1):
            for w in T.Parallel(worlds):
                inputs.Status[w, 1] += plane_state.counts[w]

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
