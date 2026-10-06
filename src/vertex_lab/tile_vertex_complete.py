# ruff: noqa: E741
"""Direct TileLang kernels for vertex complete."""

import tilelang.language.common as T
from .tile_backend import jit
from .fields import Field
from .tile_plane_store import (
    plane_dual_point,
    plane_refresh_point,
    plane_prediction_point,
)


@T.macro
def complete_plane_point(
    I,
    F,
    State,
    Active,
    Depth,
    Table,
    PreviousNormals,
    Status,
    layout,
    mode,
    planes,
    position,
    vertex,
    world,
    live_planes,
):
    live_planes[0] = 0
    for plane in T.serial(planes):
        st = T.alloc_local((4,), "float32")
        was_active = Active[plane, vertex, world]
        for k in T.unroll(4):
            st[k] = State[plane, vertex, k, world]
        if mode != "prediction":
            plane_dual_point(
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
            )
        if mode != "final":
            plane_refresh_point(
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
                live_planes,
                layout,
                mode == "prediction",
            )
        if (
            mode != "prediction"
            and was_active != 0
            or (mode != "final" and Active[plane, vertex, world] != 0)
        ):
            for k in T.unroll(4):
                State[plane, vertex, k, world] = st[k]


@jit
def make_vertex_complete(
    layout,
    mode,
    n,
    nf,
    ni,
    planes,
    tile,
    worlds,
    update_search=True,
    plane_predict=False,
):
    blocks = T.ceildiv(n, tile)

    @T.prim_func
    def main(
        I: T.Tensor((worlds, ni), "int32"),
        F: T.Tensor((worlds, nf), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        Error: T.Tensor((1,), "int32"),
        Status: T.Tensor((worlds, 3), "int32"),
        Velocity: T.Tensor((worlds, n, 3), "float32"),
        State: T.Tensor((planes, n, 4, worlds), "float32"),
        Active: T.Tensor((planes, n, worlds), "int32"),
        Depth: T.Tensor((planes, n, worlds), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        PreviousNormals: T.Tensor((worlds, planes, 3), "float32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        Settings: T.Tensor((worlds * 14,), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Partial: T.Tensor((worlds, blocks, 2), "int32"),
        slack: T.float32,
        color: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            changed = T.alloc_fragment((tile, worlds), "int32")
            forced = T.alloc_fragment((worlds,), "int32")
            any_changed = T.alloc_fragment((worlds,), "int32")
            plane_totals = T.alloc_fragment((tile, worlds), "int32")
            plane_sum = T.alloc_fragment((worlds,), "int32")
            if mode != "final" and update_search:
                for j, world in T.Parallel(tile, worlds):
                    changed[j, world] = T.int32(Control[world, 2] == 0)
                    if j < 14:
                        if Settings[world * 14 + j] != Saved[world, j]:
                            changed[j, world] = 1
                T.reduce_max(changed, forced, dim=0)
            for j, world in T.Parallel(tile, worlds):
                vertex = bx * tile + j
                changed[j, world] = 0
                plane_totals[j, world] = 0
                if vertex < n:
                    if vertex == 0 and Error[0] != 0:
                        T.atomic_or(Status[world, 2], 2)
                    position = T.alloc_local((3,), "float32")
                    encoded = T.alloc_local((4,), "float32")
                    if (
                        mode != "dual"
                        and Status[world, 2] == 0
                        and (
                            mode == "prediction"
                            or I[world, layout[Field.particle_colors] + vertex] == color
                            or I[world, layout[Field.dat_mask] + vertex] != 0
                            or I[world, layout[Field.particle_flags] + vertex] & 1 == 0
                            or F[world, layout[Field.particle_mass] + vertex] == 0
                        )
                    ):
                        scale = Factors[world, vertex]
                        for k in T.unroll(3):
                            delta = D[world, vertex, k] * scale
                            position[k] = T.ieee_fmaf(
                                D[world, vertex, k],
                                scale,
                                F[world, layout[Field.reference] + vertex * 3 + k],
                            )
                            if mode == "final":
                                D[world, vertex, k] = delta
                        if plane_predict and mode == "prediction":
                            if (
                                I[world, layout[Field.particle_flags] + vertex] & 1 != 0
                                and F[world, layout[Field.particle_mass] + vertex] > 0
                                and (
                                    layout[Field.body_count] == 0
                                    or vertex < layout[Field.soft_vertex_count]
                                )
                            ):
                                mass_dt2 = F[
                                    world, layout[Field.particle_mass] + vertex
                                ] / (
                                    F[world, layout[Field.dt]]
                                    * F[world, layout[Field.dt]]
                                )
                                for plane in T.serial(planes):
                                    depth = T.alloc_var(
                                        "float32", init=Table[world, plane, 3]
                                    )
                                    for axis in T.unroll(3):
                                        depth -= (
                                            Table[world, plane, axis] * position[axis]
                                        )
                                    shift = (
                                        T.max(depth, 0.0)
                                        * Table[world, plane, 13]
                                        / (mass_dt2 + Table[world, plane, 13])
                                    )
                                    for axis in T.unroll(3):
                                        position[axis] += (
                                            shift * Table[world, plane, axis]
                                        )
                        for k in T.unroll(3):
                            Q[world, vertex, k] = position[k]
                            encoded[k] = T.Cast("float32", position[k])
                            if T.reinterpret(encoded[k], "uint32") & T.uint32(
                                2139095040
                            ) == T.uint32(2139095040):
                                T.atomic_max(Error[0], 1)
                                T.atomic_or(Status[world, 2], 2)
                        encoded[3] = T.float32(0)
                        for k in T.vectorized(4):
                            Q32[vertex, world, k] = encoded[k]
                    else:
                        for k in T.unroll(3):
                            position[k] = Q[world, vertex, k]
                    Factors[world, vertex] = 1.0
                    live_planes = T.alloc_local((1,), "int32")
                    complete_plane_point(
                        I,
                        F,
                        State,
                        Active,
                        Depth,
                        Table,
                        PreviousNormals,
                        Status,
                        layout,
                        mode,
                        planes,
                        position,
                        vertex,
                        world,
                        live_planes,
                    )
                    if mode != "final":
                        plane_totals[j, world] = live_planes[0]
                        if update_search:
                            changed[j, world] = forced[world]
                        for k in T.unroll(3):
                            F[world, layout[Field.reference] + vertex * 3 + k] = (
                                position[k]
                            )
                            D[world, vertex, k] = 0.0
                            if (
                                update_search
                                and T.abs(position[k] - Anchor[world, vertex, k])
                                > slack
                            ):
                                changed[j, world] = 1
                        if update_search and changed[j, world] != 0:
                            for k in T.unroll(3):
                                Anchor[world, vertex, k] = position[k]
                        if update_search:
                            Dirty[world, vertex] = changed[j, world]
                        Degrees[world, vertex] = 0
                        Cursor[world, vertex] = 0
                        I[world, layout[Field.dat_mask] + vertex] = 0
                        for k in T.unroll(6):
                            H[0, vertex, k, world] = 0.0
                        if vertex == 0:
                            Degrees[world, n] = 0
                    else:
                        for k in T.unroll(3):
                            vel = (
                                position[k]
                                - F[world, layout[Field.old_q] + 3 * vertex + k]
                            ) / F[world, layout[Field.dt]]
                            Velocity[world, vertex, k] = vel
                            if not T.abs(vel) < T.infinity("float32") or not T.abs(
                                position[k]
                            ) < T.infinity("float32"):
                                T.atomic_or(Status[world, 2], 2)
            if mode != "final":
                T.reduce_sum(plane_totals, plane_sum, dim=0)
                T.reduce_max(changed, any_changed, dim=0)
                for world in T.Parallel(worlds):
                    if plane_sum[world] != 0:
                        T.atomic_add(PlaneCounts[world], plane_sum[world])
                    if update_search:
                        Partial[world, bx, 0] = any_changed[world]
                        Partial[world, bx, 1] = forced[world]

    return main


@jit
def make_predict_planes(layout, n, nf, ni, planes, swept, tile, worlds):

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds * ni,), "int32"),
        AllF: T.Tensor((worlds * nf,), "float32"),
        AllQ: T.Tensor((worlds * n, 3), "float32"),
        AllD: T.Tensor((worlds * n, 3), "float32"),
        AllV: T.Tensor((worlds * n, 3), "float32"),
        AllForce: T.Tensor((worlds * n, 3), "float32"),
        AllTarget: T.Tensor((worlds * n, 3), "float32"),
        AllFactors: T.Tensor((worlds * n,), "float32"),
        Allgravity: T.Tensor((worlds * 3,), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, tile), worlds) as (bx, world):
            BI = T.make_tensor(AllI.access_ptr("rw"), (worlds, ni), "int32")
            BF = T.make_tensor(AllF.access_ptr("rw"), (worlds, nf), "float32")
            I = T.make_tensor(AllI.access_ptr("rw", offset=world * ni), (ni,), "int32")
            F = T.make_tensor(
                AllF.access_ptr("rw", offset=world * nf), (nf,), "float32"
            )
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            D = T.make_tensor(
                AllD.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            V = T.make_tensor(
                AllV.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Force = T.make_tensor(
                AllForce.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Target = T.make_tensor(
                AllTarget.access_ptr("rw", offset=world * (n * 3)), (n, 3), "float32"
            )
            Factors = T.make_tensor(
                AllFactors.access_ptr("rw", offset=world * n), (n,), "float32"
            )
            gravity = T.make_tensor(
                Allgravity.access_ptr("rw", offset=world * 3), (3,), "float32"
            )
            for j in T.Parallel(tile):
                v = bx * tile + j
                if v < n:
                    Factors[v] = 1.0
                    for k in T.unroll(3):
                        dt = F[I[Field.dt]]
                        F[I[Field.old_q] + v * 3 + k] = Q[v, k]
                        F[I[Field.reference] + v * 3 + k] = Q[v, k]
                        value = T.alloc_var("float32", init=Target[v, k])
                        mass = F[I[Field.particle_mass] + v]
                        if I[I[Field.particle_flags] + v] & 1 != 0 and mass > 0:
                            value = (
                                Q[v, k]
                                + dt * V[v, k]
                                + dt * dt * (gravity[k] + Force[v, k] / mass)
                            )
                        F[I[Field.inertia] + v * 3 + k] = value
                        D[v, k] = value - Q[v, k]
                    point = T.alloc_local((3,), "float32")
                    for axis in T.unroll(3):
                        point[axis] = Q[v, axis]
                    plane_prediction_point(
                        v,
                        world,
                        point,
                        BI,
                        BF,
                        Table,
                        PlaneCounts,
                        layout,
                        planes,
                        swept,
                    )

    return main
