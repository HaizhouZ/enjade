# ruff: noqa: E741
"""Direct TileLang kernels for vertex complete."""

import tilelang.language.common as T

from vertex_lab.aot.declarations import variants
from vertex_lab.assembly.data import PlaneState
from vertex_lab.assembly.plane_store import (
    plane_dual_point,
    plane_prediction_point,
    plane_refresh_point,
)
from vertex_lab.common.arguments import arguments
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.contact.shape_bounds import plane_sample, transform_point
from vertex_lab.solver.data import IntegrationState, SoftState
from vertex_lab.model.body_state import declare_update, update_block


@T.macro
def complete_plane_point(
    I,
    F,
    planes_state,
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
            was_active = planes_state.active[plane, vertex, world]
            for k in T.unroll(4):
                st[k] = planes_state.state[plane, vertex, k, world]
            body = T.alloc_var("int32", init=-1)
            point = T.alloc_local((3,), "float32")
            previous = T.alloc_local((3,), "float32")
            local = T.alloc_local((3,), "float32")
            for k in T.unroll(3):
                point[k] = position[k]
                previous[k] = F[world, layout[Field.old_q] + 3 * vertex + k]
            if Pose is not None and shape >= 0:
                body = I[world, layout[Field.vertex_body] + vertex]
                if planes_state.state[plane, vertex, 7, world] > 0:
                    for k in T.unroll(3):
                        local[k] = planes_state.state[plane, vertex, 4 + k, world]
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
                    planes_state.active,
                    planes_state.depth,
                    planes_state.table,
                    planes_state.previous_normals,
                    Status,
                    layout,
                    previous=previous if Pose is not None else None,
                )
            sample_live = T.alloc_var("bool", init=eligible)
            if Pose is not None and shape >= 0:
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
                    normal[k] = planes_state.table[world, plane, k]
                plane_sample(ii, ff, Pose, world, vertex, normal, local, available)
                sample_live = available[0] > 0
                planes_state.state[plane, vertex, 7, world] = available[0]
                if sample_live:
                    for k in T.unroll(3):
                        planes_state.state[plane, vertex, 4 + k, world] = local[k]
                    transform_point(Pose, world, body, local, point)
                    transform_point(Prior, world, body, local, previous)
            plane_refresh_point(
                vertex,
                world,
                plane,
                point if Pose is not None else position,
                st,
                I,
                F,
                planes_state.active,
                planes_state.depth,
                planes_state.table,
                live_planes,
                layout,
                mode == "prediction",
                previous=previous if Pose is not None else None,
                eligibility=sample_live if Pose is not None else None,
            )
            if (
                mode != "prediction"
                and was_active != 0
                or (planes_state.active[plane, vertex, world] != 0)
            ):
                for k in T.unroll(4):
                    planes_state.state[plane, vertex, k, world] = st[k]


@variants(
    ("prediction", 128, False),
    ("dual_anchor", 128, False),
    ("prediction", 128, True),
    ("dual_anchor", 128, True),
    ("dual_anchor", 128, False, 1),
    ("dual_anchor", 128, True, 1),
)
def vertex_complete_program(mode, tile=128, analytic=False, with_bodies=0):
    n, nf, ni, planes, worlds, blocks = T.dynamic("n nf ni planes worlds blocks")

    dimensions = dict(
        worlds=worlds, n=n, ni=ni, nf=nf, plane_storage=planes, analytic=analytic
    )

    @T.prim_func
    def main():
        state = SoftState.declare(
            dimensions,
            (
                "integers",
                "scalars",
                "positions",
                "displacement",
                "factors",
                "aligned",
            ),
        )
        inputs = arguments(Error=T.Tensor((1,), "int32"))
        state2 = SoftState.declare(dimensions, ("status",))
        plane_state = PlaneState.declare(
            dimensions,
            (
                "state",
                "active",
                "depth",
                "table",
                "previous_normals",
                "counts",
            ),
            names={
                "state": "State",
                "active": "Active",
                "depth": "Depth",
                "table": "Table",
                "counts": "PlaneCounts",
            },
        )
        inputs2 = arguments(
            Degrees=T.Tensor((worlds, n + 1), "int32"),
            Cursor=T.Tensor((worlds, n), "int32"),
        )
        state3 = SoftState.declare(dimensions, ("anchor",))
        inputs3 = arguments(
            BodyPose=T.Tensor(
                (
                    T.dynamic("pose_worlds"),
                    T.dynamic("pose_bodies"),
                    T.dynamic("pose_fields"),
                ),
                "float32",
            ),
            BodyPrior=T.Tensor(
                (
                    T.dynamic("pose_worlds"),
                    T.dynamic("pose_bodies"),
                    T.dynamic("pose_fields"),
                ),
                "float32",
            ),
        )
        update = (
            declare_update(
                dimensions, "motion", state.scalars, state2.status
            )
            if with_bodies
            else None
        )
        jobs = update.jobs if with_bodies else 0
        layout = T.make_tensor(state.integers.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs + T.ceildiv(n, tile), worlds, threads=128) as (task, world):
            if with_bodies and task < jobs:
                update_block(
                    update,
                    layout,
                    "motion",
                    layout[Field.soft_vertex_count],
                    world,
                    task,
                )
            else:
                bx = task - jobs
                plane_totals = T.alloc_fragment((tile, 1), "int32")
                plane_sum = T.alloc_fragment((1,), "int32")
                for j in T.Parallel(tile):
                    vertex = bx * tile + j
                    plane_totals[j, 0] = 0
                    if vertex < n:
                        if vertex == 0 and inputs.Error[0] != 0:
                            T.atomic_or(state2.status[world, 2], 2)
                        position = T.alloc_local((3,), "float32")
                        encoded = T.alloc_local((4,), "float32")
                        if (
                            mode != "dual_anchor"
                            and state2.status[world, 2] == 0
                            and (mode == "prediction")
                        ):
                            scale = state.factors[world, vertex]
                            for k in T.unroll(3):
                                delta = state.displacement[world, vertex, k] * scale  # noqa: F841 - preserve IR
                                position[k] = T.ieee_fmaf(
                                    state.displacement[world, vertex, k],
                                    scale,
                                    state.scalars[
                                        world, layout[Field.reference] + vertex * 3 + k
                                    ],
                                )
                            if mode == "prediction":
                                if (
                                    state.integers[
                                        world, layout[Field.particle_flags] + vertex
                                    ]
                                    & 1
                                    != 0
                                    and state.scalars[
                                        world, layout[Field.particle_mass] + vertex
                                    ]
                                    > 0
                                    and (
                                        layout[Field.collision_vertex_mask] == 0
                                        or state.integers[
                                            world,
                                            layout[Field.collision_vertex_mask]
                                            + vertex,
                                        ]
                                        != 0
                                    )
                                    and (
                                        layout[Field.body_count] == 0
                                        or vertex < layout[Field.soft_vertex_count]
                                    )
                                ):
                                    mass_dt2 = state.scalars[
                                        world, layout[Field.particle_mass] + vertex
                                    ] / (
                                        state.scalars[world, layout[Field.dt]]
                                        * state.scalars[world, layout[Field.dt]]
                                    )
                                    for plane in T.serial(planes):
                                        depth = T.alloc_var(
                                            "float32",
                                            init=plane_state.table[world, plane, 3],
                                        )
                                        for axis in T.unroll(3):
                                            depth -= (
                                                plane_state.table[world, plane, axis]
                                                * position[axis]
                                            )
                                        shift = (
                                            T.max(depth, 0.0)
                                            * plane_state.table[world, plane, 13]
                                            / (
                                                mass_dt2
                                                + plane_state.table[world, plane, 13]
                                            )
                                        )
                                        for axis in T.unroll(3):
                                            position[axis] += (
                                                shift
                                                * plane_state.table[world, plane, axis]
                                            )
                            for k in T.unroll(3):
                                state.positions[world, vertex, k] = position[k]
                                encoded[k] = T.Cast("float32", position[k])
                                if T.reinterpret(encoded[k], "uint32") & T.uint32(
                                    2139095040
                                ) == T.uint32(2139095040):
                                    T.atomic_max(inputs.Error[0], 1)
                                    T.atomic_or(state2.status[world, 2], 2)
                            encoded[3] = T.float32(0)
                            for k in T.vectorized(4):
                                state.aligned[vertex, world, k] = encoded[k]
                        else:
                            for k in T.unroll(3):
                                position[k] = state.positions[world, vertex, k]
                        state.factors[world, vertex] = 1.0
                        live_planes = T.alloc_local((1,), "int32")
                        complete_plane_point(
                            state.integers,
                            state.scalars,
                            plane_state,
                            state2.status,
                            layout,
                            mode,
                            planes,
                            position,
                            vertex,
                            world,
                            live_planes,
                            inputs3.BodyPose if analytic else None,
                            inputs3.BodyPrior if analytic else None,
                        )
                        plane_totals[j, 0] = live_planes[0]
                        for k in T.unroll(3):
                            if mode == "dual_anchor":
                                accepted = state3.anchor[world, vertex, k]
                                state.positions[world, vertex, k] = accepted
                                state.scalars[
                                    world, layout[Field.reference] + vertex * 3 + k
                                ] = accepted
                                state.displacement[world, vertex, k] = (
                                    position[k] - accepted
                                )
                                if T.reinterpret(accepted, "uint32") & T.uint32(
                                    0x7F800000
                                ) == T.uint32(0x7F800000):
                                    T.atomic_or(state2.status[world, 2], 2)
                            else:
                                state.scalars[
                                    world, layout[Field.reference] + vertex * 3 + k
                                ] = position[k]
                                state.displacement[world, vertex, k] = 0.0
                        inputs2.Degrees[world, vertex] = 0
                        inputs2.Cursor[world, vertex] = 0
                        state.integers[world, layout[Field.dat_mask] + vertex] = 0
                        if vertex == 0:
                            inputs2.Degrees[world, n] = 0
                T.reduce_sum(plane_totals, plane_sum, dim=0)
                for once in T.Parallel(1):
                    if plane_sum[0] != 0:
                        T.atomic_add(plane_state.counts[world], plane_sum[0])

    return main


@variants((1, 256), (0, 256), (1, 256, 1), (0, 256, 1))
def predict_planes_program(swept=False, tile=128, with_bodies=0):
    worlds, n, ni, nf, planes = T.dynamic("worlds n ni nf planes")

    dimensions = dict(worlds=worlds, n=n, ni=ni, nf=nf, plane_storage=planes)

    @T.prim_func
    def main():
        state = IntegrationState.declare(
            dimensions,
        )
        plane_state = PlaneState.declare(
            dimensions,
            (
                "table",
                "counts",
            ),
            names={"table": "Table", "counts": "PlaneCounts"},
        )
        AllI = T.make_tensor(state.integers.access_ptr("rw"), (worlds * ni,), "int32")
        AllF = T.make_tensor(state.scalars.access_ptr("rw"), (worlds * nf,), "float32")
        AllQ = T.make_tensor(
            state.positions.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllD = T.make_tensor(
            state.displacement.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllV = T.make_tensor(
            state.velocity.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllForce = T.make_tensor(
            state.force.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllTarget = T.make_tensor(
            state.target.access_ptr("rw"), (worlds * n, 3), "float32"
        )
        AllFactors = T.make_tensor(
            state.factors.access_ptr("rw"), (worlds * n,), "float32"
        )
        Allgravity = T.make_tensor(
            state.gravity.access_ptr("rw"), (worlds * 3,), "float32"
        )
        update = (
            declare_update(dimensions, "begin", state.scalars)
            if with_bodies
            else None
        )
        jobs = update.jobs if with_bodies else 0
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(jobs + T.ceildiv(n, tile), worlds, threads=128) as (task, world):
            if with_bodies and task < jobs:
                update_block(
                    update,
                    layout,
                    "begin",
                    layout[Field.soft_vertex_count],
                    world,
                    task,
                )
            else:
                bx = task - jobs
                BI = T.make_tensor(AllI.access_ptr("rw"), (worlds, ni), "int32")
                BF = T.make_tensor(AllF.access_ptr("rw"), (worlds, nf), "float32")
                I = T.make_tensor(
                    AllI.access_ptr("rw", offset=world * ni), (ni,), "int32"
                )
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
                    AllTarget.access_ptr("rw", offset=world * (n * 3)),
                    (n, 3),
                    "float32",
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
                            plane_state.table,
                            plane_state.counts,
                            layout,
                            planes,
                            swept,
                        )

    return main
