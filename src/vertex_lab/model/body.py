"""Rigid state and force/inverse assembly shared by BSR and dual-state transitions."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache, partialmethod

import tilelang.language as T
from tvm.tirx import Buffer
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.math import sym_index
from vertex_lab.common.views import local_arrays
from vertex_lab.model.body_math import (
    corner_position,
    inverse6,
    point_jacobian,
    quaternion_matrix,
)
from vertex_lab.common.math import dot
from vertex_lab.contact.geometry import plane_positions
from vertex_lab.contact.response import projected_force
from typing import TYPE_CHECKING


from vertex_lab.common import runtime as gpu
from vertex_lab.model.data import BodyPhase, SurfacePhase

if TYPE_CHECKING:
    from vertex_lab.model.joint import JointData
    from vertex_lab.solver.data import AssemblyData, IntegrationData
    from vertex_lab.contact.data import ContactHistoryData
    from vertex_lab.assembly.data import PlaneStateData
    from vertex_lab.solver.runtime import World


from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.model.rigid import RigidBodySystemAlgo as RigidBodySystemRuntime
from vertex_lab.model.rigid import RigidBody6DAlgo as RigidBody6DRuntime


class RigidBodySystemAlgo(RigidBodySystemRuntime):
    data: RigidBodyStateData
    joint_data: JointData | None
    integration: IntegrationData
    history: ContactHistoryData
    contact_inputs: gpu.Tensor | Buffer
    plane_data: PlaneStateData
    world_models: list[World]
    analytic: bool
    assembly: AssemblyData | None

    @staticmethod
    @lru_cache(maxsize=1)
    def symbols():
        import tilelang.language.common as T

        return T.dynamic("worlds bodies size nf ni")

    def __init__(
        self,
        count=12,
        points=None,
        curve=None,
    ):
        import tilelang.language.common as T

        self.data = RigidBodyStateData()
        worlds, bodies, _, _, _ = self.symbols()
        self.data.points = (
            T.Tensor((points, 3, worlds), "float32") if points is not None else None
        )
        self.data.curve = (
            T.Tensor((worlds, curve, 5), "float32") if curve is not None else None
        )
        affine = count == 12
        pose_width = 12 if affine else 7
        self.data.committed = T.Tensor((worlds, bodies, pose_width), "float32")
        self.data.prior = T.Tensor((worlds, bodies, pose_width), "float32")
        self.data.trial = T.Tensor((worlds, bodies, pose_width), "float32")
        self.data.anchor = T.Tensor((worlds, bodies, pose_width), "float32")
        self.data.target = T.Tensor((worlds, bodies, pose_width), "float32")
        self.data.velocity = T.Tensor((worlds, bodies, 12 if affine else 3), "float32")
        self.data.inertia = T.Tensor((worlds, bodies, 12), "float32")
        self.data.factor = T.Tensor((worlds, bodies), "float32")
        self.data.motion = T.Tensor((worlds, bodies, 12 if affine else 6), "float32")
        self.data.basis = (
            T.Tensor((worlds, bodies, 12, 12), "float32") if affine else None
        )

    worlds: int
    count: int
    soft_n: int
    geometry_n: int
    planes: int
    body_dofs: int
    states: dict[int, Callable[[], object]]
    assemble_contact: Callable[[], object]
    reduce: Callable[[], object]
    trial_calls: tuple[Callable[[], object], ...]
    anchor_calls: tuple[Callable[[], object], ...]
    curve_calls: tuple[Callable[[], object], ...]





    def _chunks_native(self, analytic, body_dofs):
        from vertex_lab.assembly.data import PlaneStateData
        from vertex_lab.contact.data import ContactHistoryData
        from vertex_lab.solver.data import AssemblyData, IntegrationData
        from tvm.tirx import Var

        self._aot_prune_unused = True
        self.integration = IntegrationData.native(
            chunk_worlds, n, chunk_nf, ni=chunk_ni, scalars=True, positions=True
        )
        self.history = ContactHistoryData.allocate(
            chunk_worlds, cap, 32 if analytic else 16
        )
        self.contact_inputs = T.Tensor((chunk_worlds, cap, 20), "float32")
        self.plane_data = PlaneStateData.native(
            chunk_worlds, n, plane_storage, analytic, previous=False
        )
        self.assembly = AssemblyData(
            contact_ends=T.Tensor((chunk_worlds, n), "int32"),
            contact_sources=T.Tensor((chunk_worlds, 8 * cap), "int32"),
        )
        self.data.chunks = T.Tensor((chunk_count, 3), "int32")
        pose_width = 12 if body_dofs == 12 else 7
        channels = body_dofs * (body_dofs + 3) // 2
        self.data.trial = T.Tensor((chunk_worlds, chunk_bodies, pose_width), "float32")
        self.data.prior = T.Tensor((chunk_worlds, chunk_bodies, pose_width), "float32")
        self.data.partial = T.Tensor((chunk_worlds, chunk_count, channels), "float32")
        self.data.points = (
            T.Tensor((proxies, 3, chunk_worlds), "float32") if body_dofs == 12 else None
        )
        self.data.plane_tangent = T.Tensor(
            (chunk_worlds, plane_vertices, plane_channels), "float32"
        )
        self.planes = Var("planes", "int32")
        self.soft_n = Var("soft_n", "int32")

    @partialmethod
    @T.macro
    def project_contact(self, accum, jacobian, force, stiffness):
        """Accumulate Jᵀf and the packed upper triangle of JᵀKJ."""
        for a in T.unroll(6):
            for i in T.unroll(3):
                accum[a] += jacobian[i, a] * force[i]
            for b in T.unroll(a, 6):
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        accum[6 + sym_index(a, b, 6)] += (
                            jacobian[i, a] * stiffness[i, j] * jacobian[j, b]
                        )

    @partialmethod
    @T.macro
    def contact(self, body, w, pos, accum, analytic):
        from vertex_lab.assembly.bsr.affine import contact_diagonal

        contacts = self.history
        inputs = self.contact_inputs
        sources = T.make_tensor(
            self.assembly.contact_sources.access_ptr("rw", offset=w * 8 * cap),
            (8 * cap,),
            "int32",
        )
        I = T.make_tensor(
            self.integration.integers.access_ptr("rw", offset=w * chunk_ni),
            (chunk_ni,),
            "int32",
        )
        Q = T.make_tensor(
            self.integration.positions.access_ptr("rw", offset=w * 3 * n),
            (n, 3),
            "float32",
        )
        layout = T.make_tensor(
            self.integration.integers.access_ptr("rw"), (chunk_ni,), "int32"
        )
        BodyPose = self.data.trial
        points = self.data.points
        entry = sources[pos]
        slot, corner = (entry // 4, entry % 4)
        first = T.alloc_var("int32", init=4)
        weight = T.alloc_var("float32", init=0)
        lever = T.alloc_local((3,), "float32")
        for i in T.unroll(3):
            lever[i] = 0
        for h in T.unroll(4):
            v = contacts.ids[w, h, slot]
            if v >= 0 and I[layout[Field.vertex_body] + v] == body:
                first = T.min(first, h)
                weight += contacts.weights[w, h, slot]
                if points is not None:
                    soft = Q.shape[0] - points.shape[0]
                    for i in T.unroll(3):
                        material = T.alloc_var("float32", init=points[v - soft, i, w])
                        if analytic:
                            if contacts.data[w, 16 + h, slot] > 0:
                                material = contacts.data[w, 20 + 3 * h + i, slot]
                        lever[i] += contacts.weights[w, h, slot] * material
                elif analytic:
                    point = T.alloc_local((3,), "float32")
                    corner_position(contacts.data, BodyPose, Q, w, slot, h, v, point)
                    for i in T.unroll(3):
                        lever[i] += contacts.weights[w, h, slot] * (
                            point[i] - BodyPose[w, body, i]
                        )
                else:
                    for i in T.unroll(3):
                        lever[i] += contacts.weights[w, h, slot] * (
                            Q[v, i] - BodyPose[w, body, i]
                        )
        if corner == first:
            K = T.alloc_local((3, 3), "float32")
            for i in T.unroll(3):
                for j in T.unroll(3):
                    K[i, j] = inputs[w, slot, 11 + sym_index(i, j, 3)]
            force = T.alloc_local((3,), "float32")
            for i in T.unroll(3):
                force[i] = inputs[w, slot, 8 + i]
            if points is None:
                J = T.alloc_local((3, 6), "float32")
                point_jacobian(lever, J)
                for i in T.unroll(3):
                    J[i, i] = weight
                self.project_contact(accum, J, force, K)
            else:
                contact_diagonal(accum, weight, lever, force, K)

    @partialmethod
    @T.macro
    def plane(self, vertex, body, w, accum, analytic):
        from vertex_lab.assembly.bsr.affine import contact_diagonal

        planes_view = self.plane_data
        F = T.make_tensor(
            self.integration.scalars.access_ptr("rw", offset=w * chunk_nf),
            (chunk_nf,),
            "float32",
        )
        Q = T.make_tensor(
            self.integration.positions.access_ptr("rw", offset=w * 3 * n),
            (n, 3),
            "float32",
        )
        I = T.make_tensor(
            self.integration.integers.access_ptr("rw", offset=w * chunk_ni),
            (chunk_ni,),
            "int32",
        )
        layout = T.make_tensor(
            self.integration.integers.access_ptr("rw"), (chunk_ni,), "int32"
        )
        publish_tangent = T.make_tensor(
            self.data.plane_tangent.access_ptr(
                "rw", offset=w * plane_vertices * plane_channels
            ),
            (plane_vertices, plane_channels),
            "float32",
        )
        BodyPose = self.data.trial
        Prior = self.data.prior if analytic else None
        points = self.data.points
        soft_n = self.soft_n
        for index in T.serial(self.planes if Prior is not None else 1):
            if Prior is None or planes_view.active[index, vertex, w] != 0:
                cf = T.alloc_local((3,), "float32")
                ch = T.alloc_local((3, 3), "float32")
                point, previous, lever = local_arrays(3)
                if Prior is not None:
                    plane_positions(
                        I,
                        F,
                        Q,
                        BodyPose,
                        Prior,
                        planes_view.state,
                        w,
                        index,
                        vertex,
                        point,
                        previous,
                        affine=points is not None,
                    )
                for i in T.unroll(3):
                    cf[i] = 0
                    lever[i] = (
                        point[i] if Prior is not None else Q[vertex, i]
                    ) - BodyPose[w, body, i]
                    for j in T.unroll(3):
                        ch[i, j] = 0
                area = T.alloc_var("float32", init=1.0)
                if layout[Field.contact_area_enabled] != 0:
                    area = F[layout[Field.contact_area] + vertex]
                for slot in T.serial(self.planes if Prior is None else 1):
                    plane = slot if Prior is None else index
                    if planes_view.active[plane, vertex, w] != 0:
                        normal, x, slip, lam = local_arrays(4)
                        for k in T.unroll(3):
                            normal[k] = planes_view.table[w, plane, k]
                            x[k] = Q[vertex, k] if Prior is None else point[k]
                            slip[k] = x[k] - (
                                F[layout[Field.old_q] + 3 * vertex + k]
                                if Prior is None
                                else previous[k]
                            )
                            lam[k] = planes_view.state[plane, vertex, k, w]
                        depth = (planes_view.table[w, plane, 3] + self.integration.scalars[w, self.integration.integers[w, Field.collision_thickness] + vertex]) - dot(normal, x)
                        kn = planes_view.state[plane, vertex, 3, w]
                        mu = planes_view.table[w, plane, 8]
                        eta = planes_view.table[w, plane, 9]
                        fc = T.alloc_local((3,), "float32")
                        st = T.alloc_local((2,), "float32")
                        hessian = T.alloc_local((3,3), "float32")
                        for j in T.unroll(2):
                            st[j] = area*planes_view.tangent_compliance[plane,vertex,j,w] if planes_view.tangent_compliance is not None else 0.0
                        _, ns, tangent, normal_k = projected_force(
                            normal,
                            slip,
                            lam,
                            depth,
                            planes_view.table[w, plane, 10]
                            * planes_view.depth[plane, vertex, w],
                            kn,
                            mu,
                            fc,
                            layout[Field.contact_normal_form],
                            area * planes_view.compliance[plane, vertex, w] if planes_view.compliance is not None else 0.0,
                            st, hessian,
                        )
                        active = dot(fc, normal) > 0
                        alpha = tangent
                        beta = T.if_then_else(
                            layout[Field.contact_normal_form] != 0 or active, normal_k, 0.0
                        ) - tangent + T.if_then_else(active and ns < 0, eta, 0.0)
                        for a in T.unroll(3):
                            if active and ns < 0:
                                fc[a] += -eta * ns * normal[a]
                            cf[a] += area * fc[a]
                            for b in T.unroll(3):
                                ch[a,b] += area*(hessian[a,b]+T.if_then_else(active and ns<0,eta*normal[a]*normal[b],0.0))
                for i in T.unroll(3):
                    for j in T.unroll(i, 3):
                        publish_tangent[
                            vertex - soft_n,
                            (6 * index if Prior is not None else 0)
                            + sym_index(i, j, 3),
                        ] = ch[i, j]
                if points is None:
                    J = T.alloc_local((3, 6), "float32")
                    point_jacobian(lever, J)
                    self.project_contact(accum, J, cf, ch)
                else:
                    for i in T.unroll(3):
                        lever[i] = points[vertex - soft_n, i, w]
                        if (
                            Prior is not None
                            and planes_view.state[index, vertex, 7, w] > 0
                        ):
                            lever[i] = planes_view.state[index, vertex, 4 + i, w]
                    contact_diagonal(accum, 1.0, lever, cf, ch)

    @variants(
        (False, 6),
        (True, 6),
        (False, 12),
        (True, 12),
        state=lambda owner, analytic, dofs: owner._chunks_native(analytic, dofs),
        bind=True,
        selected=True,
        group=False,
    )
    def body_chunks(self, analytic=False, body_dofs=6):
        threads = 32
        worlds, ni, chunks = chunk_worlds, chunk_ni, chunk_count
        channels = body_dofs * (body_dofs + 3) // 2
        reduction_channels = 96 if body_dofs == 12 else channels
        layout = T.make_tensor(
            self.integration.integers.access_ptr("rw"), (ni,), "int32"
        )
        with T.Kernel(chunks, worlds, threads=threads) as (chunk, w):
            T.annotate_min_blocks_per_sm(16)
            I = T.make_tensor(
                self.integration.integers.access_ptr("rw", offset=w * ni),
                (ni,),
                "int32",
            )
            values = T.alloc_fragment((threads, reduction_channels), "float32")
            sums = T.alloc_fragment((reduction_channels,), "float32")
            for lane in T.Parallel(threads):
                body, start, end = (
                    (self.data.chunks)[chunk, 0],
                    (self.data.chunks)[chunk, 1],
                    (self.data.chunks)[chunk, 2],
                )
                vertex = start
                accum = T.alloc_local((72 if body_dofs == 12 else channels,), "float32")
                for i in T.unroll(accum.shape[0]):
                    accum[i] = 0
                if vertex < end:
                    lo = I[layout[Field.contact_offsets] + vertex]
                    hi = (self.assembly.contact_ends)[w, vertex]
                    for idx in T.serial(T.ceildiv(hi - lo, threads)):
                        pos = lo + idx * threads + lane
                        if pos < hi:
                            self.contact(body, w, pos, accum, analytic)
                    if self.planes > 0 and lane == 0:
                        self.plane(vertex, body, w, accum, analytic)
                for i in T.unroll(reduction_channels):
                    values[lane, i] = T.if_then_else(
                        i < accum.shape[0], accum[T.min(i, accum.shape[0] - 1)], 0.0
                    )
            T.reduce_sum(values, sums, dim=0)
            if body_dofs == 12:
                reduced = T.alloc_shared((reduction_channels,), "float32")
                T.copy(sums, reduced)
                T.sync_threads()
                for i in T.Parallel(12):
                    (self.data.partial)[w, chunk, i] = reduced[i]
                for a, b in T.Parallel(12, 12):
                    if a <= b:
                        (self.data.partial)[w, chunk, 12 + sym_index(a, b, 12)] = (
                            reduced[
                                12
                                + 6 * sym_index(a // 3, b // 3, 4)
                                + sym_index(a % 3, b % 3, 3)
                            ]
                        )
            else:
                for i in T.Parallel(channels):
                    (self.data.partial)[w, chunk, i] = sums[i]





class RigidBody6DAlgo(RigidBody6DRuntime, RigidBodySystemAlgo):


    _aot_prune_unused: bool

    def _reduce_native(self, has_joints):
        from vertex_lab.model.joint import JointData
        from vertex_lab.solver.data import AssemblyData, IntegrationData

        self._aot_prune_unused = True
        self.integration = IntegrationData.native(worlds, 0, nf, ni=ni, scalars=True)
        self.assembly = AssemblyData(
            diagnostic=T.Tensor((worlds, 3), "int32"),
            displacement=T.Tensor((size, 3, worlds), "float32"),
            residual=T.Tensor((size, 3, worlds), "float32"),
        )
        self.joint_data = JointData() if has_joints else None
        if has_joints:
            self.joint_data.partial = T.Tensor((worlds, joint_rows, 27), "float32")
            self.joint_data.offsets = T.Tensor((bodies + 1,), "int32")
            self.joint_data.entries = T.Tensor((joint_entries,), "int32")
        self.data.trial = T.Tensor((worlds, bodies, 7), "float32")
        self.data.params = T.Tensor((worlds, bodies, 10), "float32")
        self.data.mass_matrix = T.Tensor((bodies, 10, worlds), "float32")
        self.data.mode = T.Tensor((bodies,), "int32")
        self.data.ranges = T.Tensor((bodies + 1,), "int32")
        self.data.partial = T.Tensor((worlds, chunks, 27), "float32")
        self.data.inertia = T.Tensor((worlds, bodies, 12), "float32")
        self.data.inverse = T.Tensor((bodies, 6, 6, worlds), "float32")

    def _bulk_native(self, has_joints):
        self._reduce_native(has_joints)
        self.assembly.bulk_diagonal = T.Tensor((worlds, 3 * size), "float32")

    @variants((False,), (True,), state=_bulk_native, bind=True, selected=True)
    def body_bulk(self, has_joints):
        with T.Kernel(T.ceildiv(bodies, 32), worlds, threads=32) as (block, w):
            body = block * 32 + T.get_thread_binding()
            if body < bodies:
                h = T.alloc_local((6, 6), "float32")
                f = T.alloc_local((6,), "float32")
                self.assemble_inertia(body, w, h, f)
                for a in T.unroll(6):
                    value = T.alloc_var("float32", init=0.0)
                    if self.data.mode[body] == 0:
                        value = h[a, a]
                        if has_joints:
                            for at in T.serial(self.joint_data.offsets[body], self.joint_data.offsets[body + 1]):
                                value += self.joint_data.partial[
                                    w, self.joint_data.entries[at], 6 + sym_index(a, a, 6)
                                ]
                        if value <= 0 or not T.isfinite(value):
                            T.atomic_or(self.assembly.diagnostic[w, 0], 1)
                    self.assembly.bulk_diagonal[w, 3 * (size - 2 * bodies) + 6 * body + a] = value

    @partialmethod
    @T.macro
    def assemble_inertia(self, body, w, h, f):
        AllF = self.integration.scalars
        layout = T.make_tensor(
            self.integration.integers.access_ptr("rw"), (ni,), "int32"
        )
        q = T.alloc_local((4,), "float32")
        R, S = local_arrays(2, (3, 3))
        for i in T.unroll(4):
            q[i] = self.data.trial[w, body, 3 + i]
        quaternion_matrix(q, R)
        dt = AllF[w, layout[Field.dt]]
        invdt2 = 1 / (dt * dt)
        mass = self.data.params[w, body, 0]
        tr = (
            self.data.params[w, body, 1]
            + self.data.params[w, body, 5]
            + self.data.params[w, body, 9]
        )
        for i in T.unroll(3):
            for j in T.unroll(3):
                S[i, j] = (
                    T.float32(i == j) * tr * 0.5
                    - self.data.params[w, body, 1 + 3 * i + j]
                )
        for a in T.unroll(6):
            f[a] = 0
            for b in T.unroll(6):
                h[a, b] = T.float32(a == b and a < 3) * mass * invdt2
        for i in T.unroll(3):
            for j in T.unroll(3):
                for a in T.unroll(3):
                    for b in T.unroll(3):
                        h[i + 3, j + 3] += (
                            R[i, a]
                            * self.data.params[w, body, 1 + 3 * a + b]
                            * R[j, b]
                            * invdt2
                        )
        self.data.mass_matrix[body, 0, w] = h[0, 0]
        for i in T.unroll(3):
            for j in T.unroll(3):
                self.data.mass_matrix[body, 1 + 3 * i + j, w] = h[i + 3, j + 3]
        for i in T.unroll(3):
            f[i] = (
                mass
                * invdt2
                * (self.data.inertia[w, body, i] - self.data.trial[w, body, i])
            )
            j, k = ((i + 1) % 3, (i + 2) % 3)
            for a in T.unroll(3):
                for b in T.unroll(3):
                    f[3 + i] += (
                        (R[j, a] - self.data.inertia[w, body, 3 + 3 * j + a])
                        * S[a, b]
                        * R[k, b]
                        - (R[k, a] - self.data.inertia[w, body, 3 + 3 * k + a])
                        * S[a, b]
                        * R[j, b]
                    ) * invdt2

    @partialmethod
    @T.macro
    def publish(self, body, w, h, f):
        soft_n = size - 2 * bodies
        inv = T.alloc_local((6, 6), "float32")
        valid = T.alloc_local((1,), "int32")
        inverse6(h, inv, valid)
        if self.data.mode[body] == 0 and valid[0] == 0:
            T.atomic_add(self.assembly.diagnostic[w, 0], 1)
        for a in T.unroll(6):
            row, col = (soft_n + 2 * body + a // 3, a % 3)
            for b in T.unroll(6):
                value = T.if_then_else(
                    self.data.mode[body] == 0 and valid[0] != 0, inv[a, b], 0.0
                )
                self.data.inverse[body, a, b, w] = value
            self.assembly.residual[row, col, w] = T.if_then_else(
                self.data.mode[body] == 0, f[a], 0.0
            )
            self.assembly.displacement[row, col, w] = 0

    @variants(
        (False,),
        (True,),
        state=lambda owner, has_joints: owner._reduce_native(has_joints),
        bind=True,
        selected=True,
        group=False,
    )
    def body_reduce(self, has_joints):
        channels = 42
        with T.Kernel(bodies, worlds, threads=64) as (body, w):
            shared = T.alloc_shared((channels,), "float32")
            lane = T.get_thread_binding()
            h = T.alloc_local((6, 6), "float32")
            f = T.alloc_local((6,), "float32")
            if lane == 0:
                self.assemble_inertia(body, w, h, f)
                for a in T.unroll(6):
                    shared[a] = f[a]
                    for b in T.unroll(6):
                        shared[6 + 6 * a + b] = h[a, b]
            T.sync_threads()
            if lane < channels:
                channel = T.if_then_else(
                    lane < 6, lane, 6 + sym_index((lane - 6) // 6, (lane - 6) % 6, 6)
                )
                value = T.alloc_var("float32", init=shared[lane])
                for idx in T.serial(
                    (self.data.ranges)[body + 1] - (self.data.ranges)[body]
                ):
                    value += (self.data.partial)[
                        w, (self.data.ranges)[body] + idx, channel
                    ]
                if has_joints:
                    for idx in T.serial(
                        (self.joint_data.offsets)[body + 1]
                        - (self.joint_data.offsets)[body]
                    ):
                        value += (self.joint_data.partial)[
                            w,
                            (self.joint_data.entries)[
                                (self.joint_data.offsets)[body] + idx
                            ],
                            channel,
                        ]
                shared[lane] = value
            T.sync_threads()
            if lane == 0:
                for a in T.unroll(6):
                    f[a] = shared[a]
                    for b in T.unroll(6):
                        h[a, b] = shared[6 + 6 * a + b]
                self.publish(body, w, h, f)



worlds, bodies, size, chunks, ni, nf, joint_rows, joint_entries = T.dynamic(
    "worlds bodies size chunks ni nf joint_rows joint_entries"
)


(
    chunk_worlds,
    n,
    chunk_ni,
    chunk_nf,
    cap,
    chunk_bodies,
    chunk_count,
    plane_storage,
    proxies,
    plane_vertices,
    plane_channels,
) = T.dynamic(
    "chunk_worlds n chunk_ni chunk_nf cap chunk_bodies chunk_count plane_storage proxies plane_vertices plane_channels"
)


from tvm.tirx import Var
from vertex_lab.aot.declarations import export_methods
from vertex_lab.model.body_math import (
    quaternion_log,
    quaternion_multiply,
    rotation_increment,
)
from vertex_lab.solver.data import AssemblyData, IntegrationData


worlds, bodies, size, nf, ni = RigidBodySystemAlgo.symbols()


class RigidBodyNativeAlgo(RigidBodySystemAlgo):
    """Shared rigid storage for prediction and completion."""

    integration: IntegrationData = IntegrationData(
        integers=T.Tensor((worlds, ni), "int32"),
        scalars=T.Tensor((worlds, nf), "float32"),
        status=T.Tensor((worlds, 3), "int32"),
        gravity=T.Tensor((worlds, 3), "float32"),
    )
    assembly: AssemblyData = AssemblyData(
        diagnostic=T.Tensor((worlds, 3), "int32"),
        displacement=T.Tensor((size, 3, worlds), "float32"),
    )

    def __init__(self, count=1, *, points=None, curve=None):
        super().__init__(count, points=points, curve=curve)
        self.data.mode = T.Tensor((bodies,), "int32")
        self.data.force = T.Tensor((worlds, bodies, 3), "float32")
        affine = count == 12
        self.data.rdot = None if affine else T.Tensor((worlds, bodies, 3, 3), "float32")
        self.data.params = None if affine else T.Tensor((worlds, bodies, 10), "float32")
        self.data.parameters = (
            T.Tensor((worlds, bodies, 11), "float32") if affine else None
        )

    @partialmethod
    @T.macro
    def surface_point(self, phase, p, w):
        state = self.integration
        output = state.trial if phase == SurfacePhase.TRIAL else state.anchor
        layout = T.make_tensor(
            state.integers.access_ptr("rw"), (state.integers.shape[1],), "int32"
        )
        soft_n = state.positions.shape[1] - self.data.points.shape[0]
        pose = self.data.trial if phase == SurfacePhase.TRIAL else self.data.anchor
        curve = phase == SurfacePhase.CURVE
        v = soft_n + p
        b = state.integers[w, layout[Field.vertex_body] + v]
        if pose.shape[2] == 12:
            square = T.alloc_var("float32", init=0.0)
            for i in T.unroll(3):
                value = T.alloc_var(
                    "float32",
                    init=self.data.motion[w, b, i] if curve else pose[w, b, i],
                )
                for j in T.unroll(3):
                    value = T.ieee_fmaf(
                        self.data.motion[w, b, 3 + 3 * j + i]
                        if curve
                        else pose[w, b, 3 + 3 * j + i],
                        self.data.points[p, j, w],
                        value,
                    )
                if curve:
                    self.data.curve[w, v, i] = value
                    square += value * value
                else:
                    state.displacement[w, v, i] = 0.0
                    output[w, v, i] = value
                    state.positions[w, v, i] = value
                    state.aligned[v, w, i] = value
                    state.scalars[w, layout[Field.reference] + 3 * v + i] = value
            if curve:
                self.data.curve[w, v, 3] = 0.0
                self.data.curve[w, v, 4] = T.sqrt(square)
        else:
            q = T.alloc_local((4,), "float32")
            R = T.alloc_local((3, 3), "float32")
            rho = T.alloc_local((3,), "float32")
            for i in T.unroll(4):
                q[i] = pose[w, b, 3 + i]
            quaternion_matrix(q, R)
            for i in T.unroll(3):
                rho[i] = 0
                for j in T.unroll(3):
                    rho[i] += R[i, j] * self.data.points[p, j, w]
            if curve:
                angle2 = T.alloc_var("float32", init=0)
                perp2 = T.alloc_var("float32", init=0)
                trans2 = T.alloc_var("float32", init=0)
                for i in T.unroll(3):
                    j, k = (i + 1) % 3, (i + 2) % 3
                    tang = (
                        self.data.motion[w, b, 3 + j] * rho[k]
                        - self.data.motion[w, b, 3 + k] * rho[j]
                    )
                    perp2 += tang * tang
                    angle2 += (
                        self.data.motion[w, b, 3 + i] * self.data.motion[w, b, 3 + i]
                    )
                    trans2 += self.data.motion[w, b, i] * self.data.motion[w, b, i]
                    self.data.curve[w, v, i] = self.data.motion[w, b, i] + tang
                angle = T.sqrt(angle2)
                self.data.curve[w, v, 3] = angle * T.sqrt(perp2)
                self.data.curve[w, v, 4] = T.sqrt(trans2) + T.if_then_else(
                    angle2 > 1e-20,
                    2 * T.sqrt(perp2) / T.max(angle, 1e-20) * T.sin(angle * 0.5),
                    0.0,
                )
            else:
                for i in T.unroll(3):
                    value = pose[w, b, i] + rho[i]
                    state.displacement[w, v, i] = 0
                    output[w, v, i] = value
                    state.positions[w, v, i] = value
                    state.aligned[v, w, i] = value
                    state.scalars[w, layout[Field.reference] + 3 * v + i] = value

    def _configure_points(self, phase, body_dofs=6):
        self._aot_prune_unused = True
        self.integration = IntegrationData(
            integers=T.Tensor((worlds, surface_ni), "int32"),
            scalars=T.Tensor((worlds, surface_nf), "float32"),
            positions=T.Tensor((worlds, surface_n, 3), "float32"),
            displacement=T.Tensor((worlds, surface_n, 3), "float32"),
            trial=T.Tensor((worlds, surface_n, 3), "float32"),
            aligned=T.Tensor((surface_n, worlds, 4), "float32"),
        )
        self.data.points = T.Tensor((proxies, 3, worlds), "float32")
        state = self.integration
        state.anchor = T.Tensor((worlds, surface_n, 3), "float32")
        pose = T.Tensor((worlds, bodies, 7 if body_dofs == 6 else 12), "float32")
        if phase == SurfacePhase.TRIAL:
            self.data.trial = pose
            self.data.anchor = None
            state.anchor = None
        else:
            self.data.anchor = pose
            self.data.trial = None
            state.trial = None
        if phase == SurfacePhase.CURVE:
            self.data.motion = T.Tensor((worlds, bodies, body_dofs), "float32")
            self.data.curve = T.Tensor((worlds, surface_n, 5), "float32")
            state.anchor = None
        else:
            self.data.motion = None
            self.data.curve = None

    @variants(
        (SurfacePhase.TRIAL.value, 6),
        (SurfacePhase.ANCHOR.value, 6),
        (SurfacePhase.CURVE.value, 6),
        (SurfacePhase.TRIAL.value, 12),
        (SurfacePhase.ANCHOR.value, 12),
        (SurfacePhase.CURVE.value, 12),
        state=_configure_points,
        bind=True,
        selected=True,
        group=False,
    )
    def body_points(self, phase, body_dofs=6):
        with T.Kernel(T.ceildiv(proxies * worlds, 128), threads=128) as block:
            for lane in T.Parallel(128):
                task = block * 128 + lane
                point, world = task // worlds, task % worlds
                if point < proxies:
                    self.surface_point(phase, point, world)

    @partialmethod
    @T.macro
    def advance_rotation(self, mode, theta, w, body):
        pose = self.data.trial if mode == BodyPhase.TRIAL else self.data.anchor
        q, inc, out = local_arrays(3, (4,))
        for i in T.unroll(4):
            q[i] = pose[w, body, 3 + i]
        rotation_increment(theta, inc)
        quaternion_multiply(inc, q, out)
        norm = T.alloc_var("float32", init=0)
        for i in T.unroll(4):
            norm += out[i] * out[i]
        for i in T.unroll(4):
            pose[w, body, 3 + i] = out[i] * T.rsqrt(norm)

    @partialmethod
    @T.macro
    def update_point(
        self,
        mode,
        body,
        w,
        retain_trial=False,
    ):
        state = self.integration
        soft_n = state.integers[0, Field.soft_vertex_count]
        displacement = self.assembly.displacement
        diagnostic = self.assembly.diagnostic
        dt = state.scalars[w, state.integers[0, Field.dt]]
        q, qr, inc, out = local_arrays(4, (4,))
        theta = T.alloc_local((3,), "float32")
        R = T.alloc_local((3, 3), "float32")
        valid = (
            state.status[w, 2] == 0
            and diagnostic[w, 0] == 0
            and diagnostic[w, 1] == 0
            and diagnostic[w, 2] == 0
        )
        if mode == BodyPhase.BEGIN:
            for i in T.unroll(7):
                self.data.prior[w, body, i] = self.data.committed[w, body, i]
                self.data.anchor[w, body, i] = self.data.committed[w, body, i]
                if not retain_trial:
                    self.data.trial[w, body, i] = self.data.committed[w, body, i]
            for i in T.unroll(4):
                q[i] = self.data.committed[w, body, 3 + i]
            quaternion_matrix(q, R)
            for i in T.unroll(3):
                self.data.inertia[w, body, i] = (
                    self.data.committed[w, body, i]
                    + dt * self.data.velocity[w, body, i]
                    + dt
                    * dt
                    * (
                        state.gravity[w, i]
                        + self.data.force[w, body, i] / self.data.params[w, body, 0]
                    )
                )
                for a in T.unroll(3):
                    self.data.inertia[w, body, 3 + 3 * i + a] = (
                        R[i, a] + dt * self.data.rdot[w, body, i, a]
                    )
            if self.data.mode[body] == 1:
                for i in T.unroll(7):
                    self.data.trial[w, body, i] = self.data.target[w, body, i]
        elif mode == BodyPhase.TRIAL:
            if valid and self.data.mode[body] == 0:
                for i in T.unroll(3):
                    self.data.trial[w, body, i] += displacement[soft_n + 2 * body, i, w]
                    theta[i] = displacement[soft_n + 2 * body + 1, i, w]
                self.advance_rotation(mode, theta, w, body)
        elif mode == BodyPhase.MOTION:
            self.data.factor[w, body] = 1
            for i in T.unroll(4):
                q[i] = self.data.trial[w, body, 3 + i]
                qr[i] = self.data.anchor[w, body, 3 + i] * T.if_then_else(
                    i == 0, 1.0, -1.0
                )
            quaternion_multiply(q, qr, out)
            quaternion_log(out, theta)
            for i in T.unroll(3):
                self.data.motion[w, body, i] = (
                    self.data.trial[w, body, i] - self.data.anchor[w, body, i]
                )
                self.data.motion[w, body, 3 + i] = theta[i]
        elif mode == BodyPhase.ANCHOR:
            if state.status[w, 2] == 0:
                for i in T.unroll(3):
                    self.data.anchor[w, body, i] += (
                        self.data.factor[w, body] * self.data.motion[w, body, i]
                    )
                    theta[i] = (
                        self.data.factor[w, body] * self.data.motion[w, body, 3 + i]
                    )
                self.advance_rotation(mode, theta, w, body)
        elif mode == BodyPhase.COMMIT:
            if state.status[w, 2] == 0:
                for i in T.unroll(4):
                    q[i] = self.data.anchor[w, body, 3 + i]
                    qr[i] = self.data.prior[w, body, 3 + i]
                quaternion_matrix(q, R)
                Rn = T.alloc_local((3, 3), "float32")
                quaternion_matrix(qr, Rn)
                for i in T.unroll(3):
                    self.data.velocity[w, body, i] = (
                        self.data.anchor[w, body, i] - self.data.prior[w, body, i]
                    ) / dt
                    for j in T.unroll(3):
                        self.data.rdot[w, body, i, j] = (R[i, j] - Rn[i, j]) / dt
                for i in T.unroll(7):
                    self.data.committed[w, body, i] = self.data.anchor[w, body, i]

    @partialmethod
    @T.macro
    def update_affine(self, mode, w, body, retain_trial=False):
        integration = self.integration
        displacement = self.assembly.displacement
        status = integration.status
        diagnostic = self.assembly.diagnostic
        soft = integration.integers[0, Field.soft_vertex_count]
        dt = integration.scalars[w, integration.integers[0, Field.dt]]
        valid = (
            status[w, 2] == 0
            and diagnostic[w, 0] == 0
            and diagnostic[w, 1] == 0
            and diagnostic[w, 2] == 0
        )
        if mode == BodyPhase.BEGIN:
            for a in T.unroll(12):
                current = self.data.committed[w, body, a]
                self.data.prior[w, body, a], self.data.anchor[w, body, a] = (
                    current,
                    current,
                )
                prediction = T.alloc_var(
                    "float32", init=current + dt * self.data.velocity[w, body, a]
                )
                if a < 3:
                    prediction += (
                        dt
                        * dt
                        * (
                            self.integration.gravity[w, a]
                            + self.data.force[w, body, a]
                            / self.data.parameters[w, body, 0]
                        )
                    )
                self.data.inertia[w, body, a] = prediction
                if not retain_trial:
                    self.data.trial[w, body, a] = T.if_then_else(
                        self.data.mode[body] == 1,
                        self.data.target[w, body, a],
                        T.if_then_else(self.data.mode[body] == 0, prediction, current),
                    )
                elif self.data.mode[body] == 1:
                    self.data.trial[w, body, a] = self.data.target[w, body, a]
        elif mode == BodyPhase.TRIAL:
            if valid and self.data.mode[body] == 0:
                for a in T.unroll(12):
                    value = T.alloc_var("float32", init=0.0)
                    for b in T.unroll(12):
                        value += (
                            self.data.basis[w, body, a, b]
                            * displacement[soft + 4 * body + b // 3, b % 3, w]
                        )
                    self.data.trial[w, body, a] += value
        elif mode == BodyPhase.MOTION:
            self.data.factor[w, body] = 1.0
            for a in T.unroll(12):
                self.data.motion[w, body, a] = (
                    self.data.trial[w, body, a] - self.data.anchor[w, body, a]
                )
        elif mode == BodyPhase.ANCHOR:
            if status[w, 2] == 0:
                for a in T.unroll(12):
                    self.data.anchor[w, body, a] += (
                        self.data.factor[w, body] * self.data.motion[w, body, a]
                    )
        elif mode == BodyPhase.COMMIT:
            if status[w, 2] == 0:
                for a in T.unroll(12):
                    self.data.velocity[w, body, a] = (
                        self.data.anchor[w, body, a] - self.data.prior[w, body, a]
                    ) / dt
                    self.data.committed[w, body, a] = self.data.anchor[w, body, a]

    @partialmethod
    @T.macro
    def update_block(self, mode, world, job, retain_trial=False):
        for lane in T.Parallel(128):
            body = job * 128 + lane
            if body < self.data.mode.shape[0]:
                if self.data.trial.shape[2] == 12:
                    self.update_affine(mode, world, body, retain_trial)
                else:
                    self.update_point(
                        mode,
                        body,
                        world,
                        retain_trial,
                    )

    soft_n: Var

    def _configure(self, mode=None):
        self._aot_prune_unused = True
        if mode is None:
            self.data.mode = None
            self.data.force = None
            self.integration = None
            self.assembly = None
            self.data.rdot = T.Tensor((worlds, bodies, 3, 3), "float32")
            self.data.ranges = T.Tensor((bodies + 1,), "int32")
            self.data.chunks = T.Tensor((T.dynamic("body_chunk_count"), 3), "int32")
            self.soft_n = Var("soft_n", "int32")
        else:
            RigidBodyNativeAlgo.__init__(self)

    @variants((), bind=True, group=False)
    def initialize_6d(
        self,
        Pose: T.Tensor((worlds, bodies, 7), "float32") = None,
        Angular: T.Tensor((worlds, bodies, 3), "float32") = None,
    ):
        with T.Kernel(bodies, worlds, threads=32) as (body, world):
            for lane in T.Parallel(32):
                if lane == 0:
                    q = T.alloc_local((4,), "float32")
                    r = T.alloc_local((3, 3), "float32")
                    for k in T.unroll(4):
                        q[k] = Pose[world, body, k + 3]
                    quaternion_matrix(q, r)
                    for i, j in T.grid(3, 3):
                        # The source skew matrix is formed in FP32, then matmul
                        # promotes to FP64. Preserve that operand boundary.
                        k, h = (i + 1) % 3, (i + 2) % 3
                        self.data.rdot[world, body, i, j] = T.float32(
                            -T.float32(Angular[world, body, h]) * r[k, j]
                            + T.float32(Angular[world, body, k]) * r[h, j]
                        )
                for index in T.serial(
                    self.data.ranges[body] + lane, self.data.ranges[body + 1], 32
                ):
                    self.data.chunks[index, 0] = body
                    self.data.chunks[index, 1] = self.soft_n + index
                    self.data.chunks[index, 2] = self.soft_n + index + 1

    @variants(
        (BodyPhase.BEGIN.value,),
        (BodyPhase.TRIAL.value,),
        (BodyPhase.MOTION.value,),
        (BodyPhase.ANCHOR.value,),
        (BodyPhase.COMMIT.value,),
        bind=True,
        selected=True,
        group=False,
    )
    def body_state(self, mode):
        with T.Kernel(T.ceildiv(bodies * worlds, 32), threads=32) as block:
            for lane in T.Parallel(32):
                task = block * 32 + lane
                body, world = task // worlds, task % worlds
                if body < bodies:
                    self.update_point(
                        mode,
                        body,
                        world,
                    )


surface_n, surface_ni, surface_nf, proxies = T.dynamic("n ni nf proxies")


globals().update(export_methods(RigidBodyNativeAlgo))
