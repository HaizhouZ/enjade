# ruff: noqa: E741
"""Direct TileLang kernels for vertex complete."""

from vertex_lab.aot.declarations import variants
import tilelang.language.common as T
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.shape_bounds import plane_sample, transform_point
from vertex_lab.assembly.plane_store import (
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
    Pose=None,
    Prior=None,
):
    live_planes[0] = 0
    eligible = T.alloc_var(
        "bool",
        init=layout[Field.collision_vertex_mask] == 0
        or I[world, layout[Field.collision_vertex_mask] + vertex] != 0,
    )
    shape = T.alloc_var("int32", init=-1)
    if Pose is not None:
        meta = I[world, Field.shape_geometry]
        shape = I[world, I[world, meta + S.plane_map] + 2 * vertex]
        eligible = T.if_then_else(shape == -1, eligible, shape >= 0)
    if eligible:
        for plane in T.serial(planes):
            st = T.alloc_local((4,), "float32")
            was_active = Active[plane, vertex, world]
            for k in T.unroll(4):
                st[k] = State[plane, vertex, k, world]
            body = T.alloc_var("int32", init=-1)
            point = T.alloc_local((3,), "float32")
            previous = T.alloc_local((3,), "float32")
            local = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                point[k] = position[k]
                previous[k] = F[world, layout[Field.old_q] + 3 * vertex + k]
            if Pose is not None and shape >= 0:
                body = I[world, layout[Field.vertex_body] + vertex]
                if State[plane, vertex, 7, world] > 0:
                    for k in T.unroll(3):
                        local[k] = State[plane, vertex, 4 + k, world]
                    transform_point(Pose, world, body, local, point)
                    transform_point(Prior, world, body, local, previous)
            if mode != "prediction":
                plane_dual_point(
                    vertex,
                    world,
                    plane,
                    point if Pose is not None else position,
                    st,
                    F,
                    Active,
                    Depth,
                    Table,
                    PreviousNormals,
                    Status,
                    layout,
                    previous=previous if Pose is not None else None,
                )
            sample_live = T.alloc_var("bool", init=eligible)
            if Pose is not None and shape >= 0 and mode != "final":
                ii = T.make_tensor(
                    I.access_ptr("rw", offset=world * I.shape[1]),
                    (I.shape[1],),
                    "int32",
                )
                ff = T.make_tensor(
                    F.access_ptr("rw", offset=world * F.shape[1]),
                    (F.shape[1],),
                    "float32",
                )
                normal = T.alloc_local((3,), "float32")
                available = T.alloc_local((1,), "int32")
                for k in T.unroll(3):
                    normal[k] = Table[world, plane, k]
                plane_sample(ii, ff, Pose, world, vertex, normal, local, available)
                sample_live = available[0] > 0
                State[plane, vertex, 7, world] = available[0]
                if sample_live:
                    for k in T.unroll(3):
                        State[plane, vertex, 4 + k, world] = local[k]
                    transform_point(Pose, world, body, local, point)
                    transform_point(Prior, world, body, local, previous)
            if mode != "final":
                plane_refresh_point(
                    vertex,
                    world,
                    plane,
                    point if Pose is not None else position,
                    st,
                    I,
                    F,
                    Active,
                    Depth,
                    Table,
                    live_planes,
                    layout,
                    mode == "prediction",
                    previous=previous if Pose is not None else None,
                    eligibility=sample_live if Pose is not None else None,
                )
            if (
                mode != "prediction"
                and was_active != 0
                or (mode != "final" and Active[plane, vertex, world] != 0)
            ):
                for k in T.unroll(4):
                    State[plane, vertex, k, world] = st[k]


@variants(
    ("prediction", 128, True, False, False),
    ("continue", 128, True, False, False),
    ("final", 128, True, False, False),
    ("prediction", 128, False, True, False),
    ("dual", 128, False, False, False),
    ("dual_anchor", 128, False, False, False),
    ("prediction", 128, True, False, True),
    ("continue", 128, True, False, True),
    ("final", 128, True, False, True),
    ("prediction", 128, False, True, True),
    ("dual", 128, False, False, True),
    ("dual_anchor", 128, False, False, True),
)
def vertex_complete_program(
    mode, tile=128, update_search=True, plane_predict=False, analytic=False
):
    n, nf, ni, planes, worlds, blocks = (
        T.dynamic(name) for name in ("n", "nf", "ni", "planes", "worlds", "blocks")
    )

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
        State: T.Tensor((planes, n, 8 if analytic else 4, worlds), "float32"),
        Active: T.Tensor((planes, n, worlds), "int32"),
        Depth: T.Tensor((planes, n, worlds), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        PreviousNormals: T.Tensor((worlds, planes, 3), "float32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
        H: T.Tensor((1, n, 6, worlds), "float32"),
        Degrees: T.Tensor((worlds, n + 1), "int32"),
        Cursor: T.Tensor((worlds, n), "int32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        Settings: T.Tensor((worlds, 14), "float32"),
        Saved: T.Tensor((worlds, 14), "float32"),
        Dirty: T.Tensor((worlds, n), "int32"),
        Control: T.Tensor((worlds, 6), "int32"),
        Partial: T.Tensor((worlds, blocks, 2), "int32"),
        slack: T.float32,
        BodyPose: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        BodyPrior: T.Tensor(
            (
                T.dynamic("pose_worlds"),
                T.dynamic("pose_bodies"),
                T.dynamic("pose_fields"),
            ),
            "float32",
        ),
        color: T.int32,
    ):
        layout = T.make_tensor(I.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(blocks, worlds, threads=128) as (bx, world):
            changed = T.alloc_fragment((tile, 1), "int32")
            forced = T.alloc_fragment((1,), "int32")
            any_changed = T.alloc_fragment((1,), "int32")
            plane_totals = T.alloc_fragment((tile, 1), "int32")
            plane_sum = T.alloc_fragment((1,), "int32")
            if mode != "final" and update_search:
                for j in T.Parallel(tile):
                    changed[j, 0] = T.int32(Control[world, 2] == 0)
                    if j < 14:
                        if Settings[world, j] != Saved[world, j]:
                            changed[j, 0] = 1
                T.reduce_max(changed, forced, dim=0)
            for j in T.Parallel(tile):
                vertex = bx * tile + j
                changed[j, 0] = 0
                plane_totals[j, 0] = 0
                if vertex < n:
                    if vertex == 0 and Error[0] != 0:
                        T.atomic_or(Status[world, 2], 2)
                    position = T.alloc_local((3,), "float32")
                    encoded = T.alloc_local((4,), "float32")
                    if (
                        mode not in ("dual", "dual_anchor")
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
                                    layout[Field.collision_vertex_mask] == 0
                                    or I[
                                        world,
                                        layout[Field.collision_vertex_mask] + vertex,
                                    ]
                                    != 0
                                )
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
                        "dual" if mode == "dual_anchor" else mode,
                        planes,
                        position,
                        vertex,
                        world,
                        live_planes,
                        BodyPose if analytic else None,
                        BodyPrior if analytic else None,
                    )
                    if mode != "final":
                        plane_totals[j, 0] = live_planes[0]
                        if update_search:
                            changed[j, 0] = forced[0]
                        for k in T.unroll(3):
                            if mode == "dual_anchor":
                                accepted = Anchor[world, vertex, k]
                                Q[world, vertex, k] = accepted
                                F[world, layout[Field.reference] + vertex * 3 + k] = (
                                    accepted
                                )
                                D[world, vertex, k] = position[k] - accepted
                                if T.reinterpret(accepted, "uint32") & T.uint32(
                                    0x7F800000
                                ) == T.uint32(0x7F800000):
                                    T.atomic_or(Status[world, 2], 2)
                            else:
                                F[world, layout[Field.reference] + vertex * 3 + k] = (
                                    position[k]
                                )
                                D[world, vertex, k] = 0.0
                            if (
                                update_search
                                and T.abs(position[k] - Anchor[world, vertex, k])
                                > slack
                            ):
                                changed[j, 0] = 1
                        if (
                            update_search
                            and layout[Field.collision_vertex_mask] != 0
                            and I[world, layout[Field.collision_vertex_mask] + vertex]
                            == 0
                        ):
                            changed[j, 0] = 0
                        if update_search and changed[j, 0] != 0:
                            for k in T.unroll(3):
                                Anchor[world, vertex, k] = position[k]
                        if update_search:
                            Dirty[world, vertex] = changed[j, 0]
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
                for once in T.Parallel(1):
                    if plane_sum[0] != 0:
                        T.atomic_add(PlaneCounts[world], plane_sum[0])
                    if update_search:
                        Partial[world, bx, 0] = any_changed[0]
                        Partial[world, bx, 1] = forced[0]

    return main


@variants((1, 256), (0, 256))
def predict_planes_program(swept=False, tile=128):
    worlds, n, ni, nf, planes = (
        T.dynamic(x) for x in ("worlds", "n", "ni", "nf", "planes")
    )

    @T.prim_func
    def main(
        ArgAllI: T.Tensor((worlds, ni), "int32"),
        ArgAllF: T.Tensor((worlds, nf), "float32"),
        ArgAllQ: T.Tensor((worlds, n, 3), "float32"),
        ArgAllD: T.Tensor((worlds, n, 3), "float32"),
        ArgAllV: T.Tensor((worlds, n, 3), "float32"),
        ArgAllForce: T.Tensor((worlds, n, 3), "float32"),
        ArgAllTarget: T.Tensor((worlds, n, 3), "float32"),
        ArgAllFactors: T.Tensor((worlds, n), "float32"),
        ArgAllgravity: T.Tensor((worlds, 3), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        PlaneCounts: T.Tensor((worlds,), "int32"),
    ):
        AllI = T.make_tensor(ArgAllI.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(ArgAllF.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(ArgAllQ.access_ptr("rw"), (worlds * n, 3), "float32")
        AllD = T.make_tensor(ArgAllD.access_ptr("rw"), (worlds * n, 3), "float32")
        AllV = T.make_tensor(ArgAllV.access_ptr("rw"), (worlds * n, 3), "float32")
        AllForce = T.make_tensor(
            ArgAllForce.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllTarget = T.make_tensor(
            ArgAllTarget.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllFactors = T.make_tensor(
            ArgAllFactors.access_ptr("rw"), (worlds * n,), "float32"
        )
        Allgravity = T.make_tensor(
            ArgAllgravity.access_ptr("rw"), (worlds * 3,), "float32"
        )
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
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
