"""Direct TileLang kernels for vertex complete."""
from __future__ import annotations


from functools import partialmethod

# ruff: noqa: E741
import tilelang.language.common as T

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.common.math import dot
from vertex_lab.common.views import local_arrays, view
from vertex_lab.contact.response import projected_force, warmstart_force
from vertex_lab.contact.geometry import plane_sample, transform_point
from vertex_lab.model.body import (
    RigidBodyNativeAlgo,
    bodies,
    surface_n as n,
    surface_ni as ni,
    surface_nf as nf,
    worlds,
)
from vertex_lab.model.data import BodyPhase
from vertex_lab.solver.data import IntegrationData


planes = T.dynamic("planes")




class VertexCompleteAlgo:


    def _health_native(self, tile=256):
        worlds, vertices = T.dynamic("worlds n")
        self.integration = IntegrationData(
            positions=T.Tensor((worlds, vertices, 3), "float32"),
            velocity=T.Tensor((worlds, vertices, 3), "float32"),
            status=T.Tensor((worlds, 3), "int32"),
        )

    @variants((256,), state=_health_native, bind=True)
    def health(self, tile=256):
        state = self.integration
        worlds, vertices = state.positions.shape[:2]
        with T.Kernel(T.ceildiv(vertices, tile), worlds) as (block, world):
            for lane in T.Parallel(tile):
                vertex = block * tile + lane
                if vertex < vertices:
                    for axis in T.unroll(3):
                        if not T.abs(state.positions[world, vertex, axis]) < T.infinity(
                            "float32"
                        ) or not T.abs(
                            state.velocity[world, vertex, axis]
                        ) < T.infinity("float32"):
                            T.atomic_or(state.status[world, 2], 2)


    @partialmethod
    @T.macro
    def predict_axis(self, world, vertex, axis):
        state = self.integration
        I, F = state.integers, state.scalars
        dt = F[world, I[world, Field.dt]]
        position = state.positions[world, vertex, axis]
        F[world, I[world, Field.old_q] + vertex * 3 + axis] = position
        F[world, I[world, Field.reference] + vertex * 3 + axis] = position
        value = T.alloc_var("float32", init=state.target[world, vertex, axis])
        mass = F[world, I[world, Field.particle_mass] + vertex]
        if I[world, I[world, Field.particle_flags] + vertex] & 1 != 0 and mass > 0:
            value = (
                position
                + dt * state.velocity[world, vertex, axis]
                + dt
                * dt
                * (state.gravity[world, axis] + state.force[world, vertex, axis] / mass)
            )
        F[world, I[world, Field.inertia] + vertex * 3 + axis] = value
        state.displacement[world, vertex, axis] = value - position

    @partialmethod
    @T.macro
    def complete_plane(
        self,
        layout,
        prediction,
        position,
        vertex,
        world,
        live_planes,
        pose,
        prior,
    ):
        state = self.integration
        plane_data = self.plane
        I, F = (state.integers, state.scalars)
        Pose = pose
        Prior = prior
        planes = plane_data.table.shape[1]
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
                was_active = plane_data.active[plane, vertex, world]
                for k in T.unroll(4):
                    st[k] = plane_data.state[plane, vertex, k, world]
                body = T.alloc_var("int32", init=-1)
                point, previous, local = local_arrays(3)
                for k in T.unroll(3):
                    point[k] = position[k]
                    previous[k] = F[world, layout[Field.old_q] + 3 * vertex + k]
                if Pose is not None and shape >= 0:
                    body = I[world, layout[Field.vertex_body] + vertex]
                    if plane_data.state[plane, vertex, 7, world] > 0:
                        for k in T.unroll(3):
                            local[k] = plane_data.state[plane, vertex, 4 + k, world]
                        transform_point(Pose, world, body, local, point)
                        transform_point(Prior, world, body, local, previous)
                if not prediction:
                    table, active, depth_history = (
                        plane_data.table,
                        plane_data.active,
                        plane_data.depth,
                    )
                    if vertex == 0:
                        for k in T.unroll(3):
                            plane_data.previous_normals[world, plane, k] = table[
                                world, plane, k
                            ]
                    if active[plane, vertex, world] != 0:
                        dual_normal, lam, x, slip, force = local_arrays(5)
                        for k in T.unroll(3):
                            dual_normal[k] = table[world, plane, k]
                            lam[k] = st[k]
                            x[k] = point[k] if Pose is not None else position[k]
                            slip[k] = x[k] - (
                                previous[k]
                                if Pose is not None
                                else F[world, layout[Field.old_q] + 3 * vertex + k]
                            )
                        penetration = table[world, plane, 3] - dot(dual_normal, x)
                        kn = st[3]
                        projected_force(
                            dual_normal,
                            slip,
                            lam,
                            penetration,
                            table[world, plane, 10]
                            * depth_history[plane, vertex, world],
                            kn,
                            table[world, plane, 8],
                            force,
                        )
                        if dot(force, dual_normal) > 0:
                            st[3] += table[world, plane, 11] * T.max(penetration, 0.0)
                        for k in T.unroll(3):
                            force[k] = plane_data.recovered[plane, vertex, k, world]
                            st[k] = force[k]
                            if not T.abs(force[k]) < T.infinity("float32"):
                                T.atomic_or(state.status[world, 2], 2)
                        if not T.abs(st[3]) < T.infinity("float32"):
                            T.atomic_or(state.status[world, 2], 2)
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
                        normal[k] = plane_data.table[world, plane, k]
                    plane_sample(ii, ff, Pose, world, vertex, normal, local, available)
                    sample_live = available[0] > 0
                    plane_data.state[plane, vertex, 7, world] = available[0]
                    if sample_live:
                        for k in T.unroll(3):
                            plane_data.state[plane, vertex, 4 + k, world] = local[k]
                        transform_point(Pose, world, body, local, point)
                        transform_point(Prior, world, body, local, previous)
                table, active, depth_history = (
                    plane_data.table,
                    plane_data.active,
                    plane_data.depth,
                )
                dist = T.alloc_var("float32", init=-table[world, plane, 7])
                c0 = T.alloc_var("float32", init=table[world, plane, 3])
                for k in T.unroll(3):
                    old_position = (
                        previous[k]
                        if Pose is not None
                        else F[world, layout[Field.old_q] + 3 * vertex + k]
                    )
                    current_position = point[k] if Pose is not None else position[k]
                    coord = T.if_then_else(
                        table[world, plane, 15] != 0, old_position, current_position
                    )
                    dist += table[world, plane, k] * coord
                    c0 -= table[world, plane, k] * old_position
                contact_eligible = (
                    layout[Field.collision_vertex_mask] == 0
                    or I[world, layout[Field.collision_vertex_mask] + vertex] != 0
                )
                if Pose is not None:
                    contact_eligible = sample_live
                live = (
                    contact_eligible
                    and (
                        I[world, layout[Field.particle_flags] + vertex] & 1 != 0
                        or (
                            layout[Field.body_count] > 0
                            and vertex >= layout[Field.soft_vertex_count]
                        )
                    )
                    and dist < table[world, plane, 14]
                )
                if live:
                    live_planes[0] += 1
                    old, refresh_normal = local_arrays(2)
                    for k in T.unroll(3):
                        old[k] = T.if_then_else(
                            prediction != 0,
                            table[world, plane, 4 + k],
                            table[world, plane, k],
                        )
                        refresh_normal[k] = table[world, plane, k]
                    stiff = warmstart_force(
                        st,
                        old,
                        refresh_normal,
                        active[plane, vertex, world] != 0,
                        prediction == 1,
                        (
                            table[world, plane, 8],
                            table[world, plane, 10],
                            table[world, plane, 12],
                            table[world, plane, 13],
                        ),
                        st,
                    )
                    st[3] = stiff
                    depth_history[plane, vertex, world] = T.max(c0, 0.0)
                    active[plane, vertex, world] = 1
                else:
                    active[plane, vertex, world] = 0
                if (
                    not prediction
                    and was_active != 0
                    or plane_data.active[plane, vertex, world] != 0
                ):
                    for k in T.unroll(4):
                        plane_data.state[plane, vertex, k, world] = st[k]

    def _vertex_native(
        self, prediction_kernel, prediction=False, analytic=False, with_bodies=0
    ):
        if not prediction_kernel:
            self.degrees = T.Tensor((worlds, n + 1), "int32")
            self.cursor = T.Tensor((worlds, n), "int32")
        state = self.integration = IntegrationData.native(
            worlds,
            n,
            nf,
            ni=ni,
            status=not prediction_kernel or bool(with_bodies),
            scalars=True,
            positions=True,
            displacement=True,
            factors=True,
            anchor=not prediction_kernel and not prediction,
        )
        if prediction_kernel:
            state.velocity = T.Tensor((worlds, n, 3), "float32")
            state.force = T.Tensor((worlds, n, 3), "float32")
            state.target = T.Tensor((worlds, n, 3), "float32")
            state.gravity = T.Tensor((worlds, 3), "float32")
        else:
            state.aligned = T.Tensor((n, worlds, 4), "float32")
            from vertex_lab.assembly.local_step import CompactLocalData

            self.local = CompactLocalData()
            self.local.error = T.Tensor((1,), "int32")
        if prediction_kernel:
            self.plane = PlaneStateData(
                table=T.Tensor((worlds, planes, 22), "float32"),
                counts=T.Tensor((worlds,), "int32"),
            )
        else:
            self.plane = PlaneStateData.native(
                worlds, n, planes, analytic, previous=True
            )
            self.plane.counts = T.Tensor((worlds,), "int32")
        self.body = (
            RigidBodyNativeAlgo(with_bodies) if with_bodies else None
        )

    @variants(
        (True, 128, False),
        (False, 128, False),
        (True, 128, True),
        (False, 128, True),
        (True, 128, False, 1),
        (True, 128, True, 1),
        (True, 128, False, 12),
        (True, 128, True, 12),
        (False, 128, False, 1),
        (False, 128, True, 1),
        (False, 128, False, 12),
        (False, 128, True, 12),
        (2, 128, False),
        (2, 128, True),
        (2, 128, False, 1),
        (2, 128, True, 1),
        (2, 128, False, 12),
        (2, 128, True, 12),
        state=lambda owner, prediction, tile, analytic, with_bodies=0: (
            owner._vertex_native(False, prediction, analytic, with_bodies)
        ),
        bind=True,
        selected=True,
    )
    def vertex_complete(self, prediction, tile=128, analytic=False, with_bodies=0):
        jobs = (bodies + 128 - 1) // 128 if with_bodies and not prediction else 0
        layout = T.make_tensor(
            self.integration.integers.access_ptr("rw"), (ni,), "int32"
        )
        with T.Kernel(jobs + T.ceildiv(n, tile), worlds, threads=128) as (task, world):
            if with_bodies and task < jobs:
                self.body.update_block(
                    BodyPhase.MOTION.value,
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
                        if vertex == 0 and self.local.error[0] != 0:
                            T.atomic_or(self.integration.status[world, 2], 2)
                        position = T.alloc_local((3,), "float32")
                        encoded = T.alloc_local((4,), "float32")
                        if prediction and self.integration.status[world, 2] == 0:
                            scale = self.integration.factors[world, vertex]
                            for k in T.unroll(3):
                                position[k] = T.ieee_fmaf(
                                    self.integration.displacement[
                                        world, vertex, k
                                    ],
                                    scale,
                                    self.integration.scalars[
                                        world, layout[Field.reference] + vertex * 3 + k
                                    ],
                                )
                            for k in T.unroll(3):
                                self.integration.positions[world, vertex, k] = (
                                    position[k]
                                )
                                encoded[k] = T.Cast("float32", position[k])
                                if T.reinterpret(encoded[k], "uint32") & T.uint32(
                                    2139095040
                                ) == T.uint32(2139095040):
                                    T.atomic_max(self.local.error[0], 1)
                                    T.atomic_or(
                                        self.integration.status[world, 2], 2
                                    )
                            encoded[3] = T.float32(0)
                            for k in T.vectorized(4):
                                self.integration.aligned[vertex, world, k] = (
                                    encoded[k]
                                )
                        else:
                            for k in T.unroll(3):
                                position[k] = self.integration.positions[
                                    world, vertex, k
                                ]
                        self.integration.factors[world, vertex] = 1.0
                        live_planes = T.alloc_local((1,), "int32")
                        self.complete_plane(
                            layout,
                            prediction,
                            position,
                            vertex,
                            world,
                            live_planes,
                            self.body.data.trial
                            if analytic and with_bodies
                            else None,
                            self.body.data.prior
                            if analytic and with_bodies
                            else None,
                        )
                        plane_totals[j, 0] = live_planes[0]
                        for k in T.unroll(3):
                            if not prediction:
                                accepted = self.integration.anchor[
                                    world, vertex, k
                                ]
                                self.integration.positions[world, vertex, k] = (
                                    accepted
                                )
                                self.integration.scalars[
                                    world, layout[Field.reference] + vertex * 3 + k
                                ] = accepted
                                self.integration.displacement[
                                    world, vertex, k
                                ] = position[k] - accepted
                                if T.reinterpret(accepted, "uint32") & T.uint32(
                                    2139095040
                                ) == T.uint32(2139095040):
                                    T.atomic_or(
                                        self.integration.status[world, 2], 2
                                    )
                            else:
                                self.integration.scalars[
                                    world, layout[Field.reference] + vertex * 3 + k
                                ] = position[k]
                                self.integration.displacement[
                                    world, vertex, k
                                ] = 0.0
                        self.degrees[world, vertex] = 0
                        self.cursor[world, vertex] = 0
                        if vertex == 0:
                            self.degrees[world, n] = 0
                T.reduce_sum(plane_totals, plane_sum, dim=0)
                for once in T.Parallel(1):
                    if plane_sum[0] != 0:
                        T.atomic_add(
                            self.plane.counts[world], plane_sum[0]
                        )

    @variants(
        (1, 256),
        (0, 256),
        (1, 256, 1),
        (0, 256, 1),
        (1, 256, 12),
        (0, 256, 12),
        (1, 256, 0, True),
        (0, 256, 0, True),
        (1, 256, 1, True),
        (0, 256, 1, True),
        (1, 256, 12, True),
        (0, 256, 12, True),
        state=lambda owner, swept, tile, with_bodies=0, retain_trial=False: owner._vertex_native(
            True, with_bodies=with_bodies
        ),
        bind=True,
        selected=True,
    )
    def predict_planes(self, swept=False, tile=128, with_bodies=0, retain_trial=False):
        state = self.integration
        jobs = (bodies + 128 - 1) // 128 if with_bodies else 0
        layout = view(self.integration.integers, (ni,), dtype="int32")
        with T.Kernel(jobs + T.ceildiv(n, tile), worlds, threads=128) as (task, world):
            if with_bodies and task < jobs:
                self.body.update_block(
                    BodyPhase.BEGIN.value,
                    world,
                    task,
                    retain_trial,
                )
            else:
                bx = task - jobs
                for j in T.Parallel(tile):
                    v = bx * tile + j
                    if v < n:
                        state.factors[world, v] = 1.0
                        for k in T.unroll(3):
                            self.predict_axis(world, v, k)
                        point = T.alloc_local((3,), "float32")
                        for axis in T.unroll(3):
                            point[axis] = state.positions[world, v, axis]
                        I, F = state.integers, state.scalars
                        Table, Counts = (
                            self.plane.table,
                            self.plane.counts,
                        )
                        planes = Table.shape[1]
                        if (
                            layout[Field.collision_vertex_mask] == 0
                            or I[world, layout[Field.collision_vertex_mask] + v] != 0
                        ):
                            for plane in T.serial(planes):
                                dist = T.alloc_var(
                                    "float32", init=-Table[world, plane, 7]
                                )
                                future = T.alloc_var(
                                    "float32", init=-Table[world, plane, 7]
                                )
                                c0 = T.alloc_var("float32", init=Table[world, plane, 3])
                                for k in T.unroll(3):
                                    coord = T.if_then_else(
                                        Table[world, plane, 15] != 0,
                                        F[world, layout[Field.old_q] + 3 * v + k],
                                        point[k],
                                    )
                                    dist += Table[world, plane, k] * coord
                                    future += (
                                        Table[world, plane, k]
                                        * F[world, layout[Field.inertia] + 3 * v + k]
                                    )
                                    c0 -= (
                                        Table[world, plane, k]
                                        * F[world, layout[Field.old_q] + 3 * v + k]
                                    )
                                if Table[world, plane, 15] != 0:
                                    future = dist
                                live = (
                                    I[world, layout[Field.particle_flags] + v] & 1 != 0
                                    and T.min(
                                        dist, T.if_then_else(swept != 0, future, dist)
                                    )
                                    < Table[world, plane, 14]
                                )
                                if live:
                                    T.atomic_add(Counts[world], 1, return_prev=True)


globals().update(export_methods(VertexCompleteAlgo))
