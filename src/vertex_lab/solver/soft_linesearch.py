# ruff: noqa: E741
"Soft trial search with shared contact coefficients and PCGAlgo residual reuse."
from __future__ import annotations


from functools import partialmethod

from vertex_lab.model.body_math import quaternion_matrix

import tilelang.language as T

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.common.math import sym_index
from vertex_lab.common.views import local_arrays, view
from vertex_lab.contact.response import projected_force, normal_complementarity, project_recovered_force
from vertex_lab.contact.geometry import transform_point
from vertex_lab.model.affine import joint_work_correction, orthogonality_correction



# Gauss 4 + Gauss 8, mapped to [0, 1]; initialization constants only.




class TrialLineSearchAlgo:
    """One world-owned search; Simulation schedules independent worlds on GPU streams."""







    @partialmethod
    @T.macro
    def accepts_work(self, work, slope, amount, error=0.0):
        """Armijo with the available quadrature error estimate, not an exact certificate."""
        return (
            slope < 0
            and T.isfinite(slope)
            and T.isfinite(work)
            and error >= 0
            and T.isfinite(T.cast(error, work.dtype))
            and work + error <= 1e-4 * amount * slope
            and error <= 0.01 * T.max(-work, T.cast(1e-14, work.dtype))
        )

    @partialmethod
    @T.macro
    def unit_interval(self, value):
        return T.max(T.float32(0), T.min(T.float32(1), value))

    @partialmethod
    @T.macro
    def interval_work(self, c, start, width):
        # Normal projection and normal damping are affine on each split interval.
        middle = T.float32(start + 0.5 * width)
        depth = c[0] - c[1] * middle
        normal = T.max(
            T.float32(0),
            c[2] + c[3] * (depth - T.if_then_else(depth >= 0, c[4], T.float32(0))),
        )
        slip = c[5] + c[1] * middle
        value = T.alloc_var("float32", init=-T.float32(normal * c[1]))
        if normal > 0:
            if slip < 0:
                value += T.float32(c[6] * slip * c[1])
            if c[7] > 0:
                maximum = (
                    c[8]
                    + middle * (2 * c[9] + middle * c[10])
                    - c[7] * c[7] * normal * normal
                )
                if maximum <= 0:
                    value -= c[11] + c[12] * middle
                else:
                    first, last = T.float32(start), T.float32(start + width)
                    r0 = T.sqrt(
                        T.max(T.float32(0), c[8] + first * (2 * c[9] + first * c[10]))
                    )
                    r1 = T.sqrt(
                        T.max(T.float32(0), c[8] + last * (2 * c[9] + last * c[10]))
                    )
                    if c[10] > 0 and c[3] > 0 and r0 + r1 > 0:
                        speed = T.sqrt(c[10])
                        u0, u1 = (
                            (c[9] + c[10] * first) / speed,
                            (c[9] + c[10] * last) / speed,
                        )
                        perpendicular = T.max(T.float32(0), c[8] - c[9] * c[9] / c[10])
                        norm_integral = T.alloc_var("float32", init=0)
                        sign = T.alloc_var("float32", init=1)
                        ratio = T.alloc_var("float32", init=0)
                        if u0 * u1 >= 0:
                            sign = T.if_then_else(
                                u0 + u1 >= 0, T.float32(1), T.float32(-1)
                            )
                            ratio = (T.abs(u1) + r1) / T.max(
                                T.abs(u0) + r0, T.float32(1e-30)
                            )
                        else:
                            ratio = (
                                (T.abs(u0) + r0)
                                * (T.abs(u1) + r1)
                                / T.max(perpendicular, T.float32(1e-30))
                            )
                        logarithm = sign * T.log(T.max(ratio, T.float32(1e-30)))
                        norm_integral = (
                            (u1 * r1 - u0 * r0) + perpendicular * logarithm
                        ) / (2 * speed)
                        difference = (
                            T.float32(width)
                            * (2 * c[9] + c[10] * (first + last))
                            / (r0 + r1)
                        )
                        friction_work = (
                            c[7]
                            / c[3]
                            * (
                                normal * difference
                                - c[3]
                                * c[1]
                                * (T.float32(width) * (r0 + r1) * 0.5 - norm_integral)
                            )
                        )
                        value += friction_work / T.float32(width)
                    elif c[8] > 0:
                        value -= c[7] * normal * (c[11] + c[12] * middle) / T.sqrt(c[8])
        return width * value

    @partialmethod
    @T.macro
    def prepare_contact(
        self,
        x,
        d,
        prior,
        normal,
        state,
        stiffness,
        friction,
        damping,
        depth_bias,
        prior_depth,
        initial,
        hessian,
        episode,
        output,
        form=0,
        compliance=0.0,
        tangent_compliance=None,
    ):
        c = output
        linear = T.alloc_var("float32", init=0)
        quadratic = T.alloc_var("float32", init=0)
        needed = T.alloc_var("int32", init=0)
        output[13], output[22] = 0, 1
        for k in T.unroll(1, 9):
            output[13 + k] = 1
        for i in T.unroll(13):
            c[i] = 0
        c[0], c[3], c[4] = depth_bias, stiffness, prior_depth
        c[6], c[7] = damping, friction
        for k in T.unroll(3):
            c[0] -= normal[k] * x[k]
            c[1] += normal[k] * d[k]
            c[2] += normal[k] * state[k]
            c[5] += normal[k] * (x[k] - prior[k])
            linear += T.float32(initial[k]) * d[k]
            for j in T.unroll(3):
                quadratic += T.float32(d[k]) * hessian[k, j] * d[j]
                # Test the whole segment: zero force now must not suppress later activation.
        needed = T.int32(
            c[2] + c[3] * (T.max(c[0], c[0] - c[1]) + T.max(T.float32(0), -c[4])) > 0
        )
        if form != 0:
            needed = T.int32(compliance > 0)
        if needed != 0:
            for k in T.unroll(3):
                a = (
                    state[k]
                    - normal[k] * c[2]
                    - stiffness * (x[k] - prior[k] - normal[k] * c[5])
                )
                b = -stiffness * (d[k] - normal[k] * c[1])
                c[8] += a * a
                c[9] += a * b
                c[10] += b * b
                c[11] += a * d[k]
                c[12] += b * d[k]
            if form == 0:
                normal0 = c[2] + c[3] * (
                    c[0] - T.if_then_else(c[0] >= 0, c[4], T.float32(0))
                )
                normal1 = c[2] + c[3] * (
                    c[0] - c[1] - T.if_then_else(c[0] - c[1] >= 0, c[4], T.float32(0))
                )
                same_depth = (c[0] >= 0 and c[0] - c[1] >= 0) or (
                    c[0] < 0 and c[0] - c[1] < 0
                )
                same_damping = (
                    c[6] == 0
                    or (c[5] >= 0 and c[5] + c[1] >= 0)
                    or (c[5] < 0 and c[5] + c[1] < 0)
                )
                qa = c[10] - c[7] * c[7] * (normal1 - normal0) * (normal1 - normal0)
                qb = 2 * (c[9] - c[7] * c[7] * normal0 * (normal1 - normal0))
                qc = c[8] - c[7] * c[7] * normal0 * normal0
                maximum = T.alloc_var("float32", init=T.max(qc, qc + qb + qa))
                if qa < 0:
                    top = self.unit_interval(-qb / (2 * qa))
                    maximum = T.max(maximum, qc + top * (qb + top * qa))
                if (
                    normal0 > 0
                    and normal1 > 0
                    and same_depth
                    and same_damping
                    and (c[7] == 0 or maximum < -1e-6 * T.max(c[8], T.float32(1e-30)))
                ):
                    # The force is affine and its published Gram is exact on the whole segment.
                    needed, linear, quadratic = 0, 0, 0
                if needed != 0:
                    if T.abs(c[1]) > 1e-30:
                        shift = T.float32(c[2]) / T.max(T.float32(c[3]), T.float32(1e-30))
                        output[14] = self.unit_interval(T.float32(c[0]) / c[1])
                        output[15] = self.unit_interval((T.float32(c[0]) + shift) / c[1])
                        output[16] = self.unit_interval(
                            (T.float32(c[0]) - c[4] + shift) / c[1]
                        )
                        output[17] = self.unit_interval(-T.float32(c[5]) / c[1])
                        # Split both normal affine branches at the Coulomb cone intersections.
                    slope = -c[3] * c[1]
                    cone_a = c[10] - c[7] * c[7] * slope * slope
                    for branch in T.unroll(2):
                        origin = c[2] + c[3] * (c[0] - T.float32(branch) * c[4])
                        cone_b = 2 * (c[9] - c[7] * c[7] * origin * slope)
                        cone_c = c[8] - c[7] * c[7] * origin * origin
                        discriminant = cone_b * cone_b - 4 * cone_a * cone_c
                        if cone_a != 0 and discriminant >= 0:
                            root = -0.5 * (
                                cone_b
                                + T.if_then_else(cone_b >= 0, T.float32(1), T.float32(-1))
                                * T.sqrt(discriminant)
                            )
                            output[18 + 2 * branch] = self.unit_interval(root / cone_a)
                            if root != 0:
                                output[19 + 2 * branch] = self.unit_interval(cone_c / root)
                        elif cone_a == 0 and cone_b != 0:
                            output[18 + 2 * branch] = self.unit_interval(-cone_c / cone_b)
                    for sweep in T.unroll(8):
                        for j in T.unroll(1, 8):
                            low = T.min(output[13 + j], output[14 + j])
                            high = T.max(output[13 + j], output[14 + j])
                            output[13 + j], output[14 + j] = low, high
        if output.shape[0] > 26:
            output[26], output[27] = T.float32(form), compliance
        if output.shape[0] >= 42:
            for k in T.unroll(3):
                output[28+k],output[31+k] = normal[k],state[k]
                output[34+k],output[37+k] = x[k]-prior[k],d[k]
            for j in T.unroll(2):
                output[40+j] = tangent_compliance[j] if tangent_compliance is not None else 0.0
        output[23], output[24], output[25] = linear, quadratic, episode
        return needed != 0 or linear != 0 or quadratic != 0

    @partialmethod
    @T.macro
    def score_contact(self, coefficients, amount):
        c = coefficients
        value = T.alloc_var("float32", init=0)
        for interval in T.serial(9):
            first, last = coefficients[13 + interval], coefficients[14 + interval]
            width = T.min(amount, last) - T.min(amount, first)
            if width > 0:
                value += self.interval_work(c, first, width)
        return (
            coefficients[25] * value
            + amount * coefficients[23]
            - 0.5 * amount * amount * coefficients[24]
        )

    @partialmethod
    @T.macro
    def complementarity_work(self, c, amount, result):
        # Keep the current force-work merit; only its selected normal law changes.
        # Split the depth-offset and damping kinks before existing Gauss 4/8.
        cuts = T.alloc_local((4,), "float32")
        cuts[0], cuts[3] = 0.0, amount
        cuts[1], cuts[2] = amount, amount
        if T.abs(c[1]) > 1e-30:
            cuts[1] = T.max(T.float32(0), T.min(amount, c[0] / c[1]))
            cuts[2] = T.max(T.float32(0), T.min(amount, -c[5] / c[1]))
        lo, hi = T.min(cuts[1], cuts[2]), T.max(cuts[1], cuts[2])
        cuts[1], cuts[2] = lo, hi
        coarse = T.alloc_var("float32", init=0)
        fine = T.alloc_var("float32", init=0)
        row = T.alloc_local((6,), "float32")
        for interval in T.serial(3):
            width = cuts[interval + 1] - cuts[interval]
            if width > 0 and c[27] > 0:
                for sample in T.serial(12):
                    t = cuts[interval] + width * self.quadrature[sample, 0]
                    depth = c[0] - c[1] * t
                    gap = -T.if_then_else(depth < 0, depth, depth - c[4])
                    normal_complementarity(gap, T.max(c[2], T.float32(0)), c[27], c[26] == 2, row)
                    normal = T.max(row[0], T.float32(0))
                    slip = c[5] + c[1] * t
                    value = T.alloc_var("float32", init=-normal * c[1])
                    if normal > 0:
                        if slip < 0:
                            value += c[6] * slip * c[1]
                        norm = T.sqrt(T.max(T.float32(0), c[8] + t * (2 * c[9] + t * c[10])))
                        scale = T.min(T.float32(1), c[7] * normal / T.max(norm, T.float32(1e-30)))
                        value -= scale * (c[11] + t * c[12])
                    if c[26] == 2:
                        normal_vector = T.alloc_local((3,), "float32")
                        physical_history = T.alloc_local((3,), "float32")
                        sample_slip = T.alloc_local((3,), "float32")
                        sample_force = T.alloc_local((3,), "float32")
                        st = T.alloc_local((2,), "float32")
                        for k in T.unroll(3):
                            normal_vector[k],physical_history[k] = c[28+k],c[31+k]
                            sample_slip[k] = c[34+k]+t*c[37+k]
                        st[0],st[1] = c[40],c[41]
                        projected_force(normal_vector,sample_slip,physical_history,depth,c[4],c[3],c[7],sample_force,2,c[27],st)
                        physical_normal = project_recovered_force(normal_vector,c[7],sample_force)
                        value = 0.0
                        for k in T.unroll(3):
                            value -= sample_force[k]*c[37+k]
                        if physical_normal > 0 and slip < 0:
                            value += c[6]*slip*c[1]
                    weighted = width * self.quadrature[sample, 1] * value
                    if sample < 4:
                        coarse += weighted
                    else:
                        fine += weighted
        result[0] = c[25] * fine + amount * c[23] - 0.5 * amount * amount * c[24]
        result[1] = c[25] * T.abs(fine - coarse)

    @partialmethod
    @T.macro
    def score_chunk(self, payload, needed, parameters, count, accumulator):
        tid = T.get_thread_binding()
        if tid == 0:
            count[0] = 0
        T.sync_threads()
        mask = T.ballot_sync(needed)
        base = T.alloc_var("int32", init=0)
        if tid % 32 == 0:
            base = T.atomic_add(count[0], T.popcount(mask), return_prev=True)
        base = T.shfl_sync(base, 0)
        rank = T.popcount(mask & ((T.uint32(1) << (tid % 32)) - T.uint32(1)))
        if needed:
            for k in T.unroll(42):
                parameters[k, base + rank] = payload[k]
        T.sync_threads()
        for chunk in T.serial(T.ceildiv(count[0], 8)):
            row = 8 * chunk + tid // 16
            if row < count[0] and tid % 16 < 9:
                coefficients = T.alloc_local((42,), "float32")
                for k in T.unroll(42):
                    coefficients[k] = parameters[k, row]
                amount = T.float32(1) / T.float32(1 << (tid % 16))
                if coefficients[26] == 0:
                    accumulator[0] += T.cast(self.score_contact(coefficients, amount), accumulator.dtype)
                else:
                    integral = T.alloc_local((2,), "float32")
                    self.complementarity_work(coefficients, amount, integral)
                    accumulator[0] += T.cast(integral[0], accumulator.dtype)
                    accumulator[1] += T.cast(integral[1], accumulator.dtype)
        T.sync_threads()

    def _terms_native(self, mixed, body_dofs, has_joints, pure_rigid):
        self._aot_prune_unused = True
        from tvm.tirx import Var
        from vertex_lab.assembly.data import PlaneStateData
        from vertex_lab.contact.data import ContactHistoryData
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.model.joint import JointData
        from vertex_lab.solver.data import AssemblyData, IntegrationData

        n, cap, fields, planes, pf = T.dynamic("n cap fields planes pf")
        nodes, bodies, ni, channels = T.dynamic("nodes bodies ni channels")
        joints, plane_vertices, proxies = T.dynamic("joints plane_vertices proxies")
        nf = T.dynamic("nf")
        blocks = T.dynamic("blocks")
        if mixed:
            self.integration = IntegrationData(
                integers=T.Tensor((1, ni), "int32"),
                scalars=T.Tensor((1, nf), "float32"),
                trial=T.Tensor((1, n, 3), "float32"),
                status=T.Tensor((1, 3), "int32"),
            )
        else:
            self.integration = IntegrationData(
                integers=T.Tensor((1, ni), "int32"),
                scalars=T.Tensor((1, nf), "float32"),
                trial=T.Tensor((1, n, 3), "float32"),
                status=T.Tensor((1, 3), "int32"),
            )
        self.assembly = AssemblyData(rhs=T.Tensor((3 * nodes if mixed else 3 * n,), "float32"))
        self.direction = T.Tensor((n, 3), "float32")
        self.assembly.residual = T.Tensor((nodes if mixed else n, 3, 1), "float32")
        self.plane = PlaneStateData.native(1, n, planes, fields=pf, previous=False)
        self.history = ContactHistoryData.__new__(ContactHistoryData)
        self.history.data = T.Tensor((1, fields, cap), "float32")
        self.history.state = T.Tensor((1, cap, 8), "float32")
        self.history.rows = T.Tensor((1, cap), "int32")
        self.inputs = T.Tensor((1, cap, 20), "float32")
        self.contact_compliance = T.Tensor((1, cap), "float32")
        self.contact_tangent_compliance = T.Tensor((1,cap,2), "float32")
        self.contact_area_weight = T.Tensor((T.dynamic("area_worlds"), T.dynamic("area_capacity")), "float32")
        self.quadrature = T.Tensor((12, 2), "float32")
        self.old_q_offset = Var("old_q_offset", "int32")
        self.work = T.Tensor(
            (blocks, 19), "float32" if body_dofs == 12 or pure_rigid else "float64"
        )
        if mixed:
            body = RigidBodyStateData.native_motion(1, bodies, body_dofs)
            self.body = body
            body.plane_tangent = T.Tensor((1, plane_vertices, channels), "float32")
            self.assembly.displacement = T.Tensor((nodes, 3, 1), "float32")
        if body_dofs == 12:
            body.direction = T.Tensor((1, bodies, 12), "float32")
            body.points = T.Tensor((proxies, 3, 1), "float32")
            body.parameters = T.Tensor((1, bodies, 11), "float32")
        if has_joints:
            self.joint_data = JointData.__new__(JointData)
            self.joint_data.ids = T.Tensor((joints, 3), "int32")
            self.joint_data.frames = T.Tensor((1, joints, 2, 7), "float32")
            self.joint_data.params = T.Tensor((1, joints, 3), "float32")
            self.joint_data.control = T.Tensor((1, joints, 5), "float32")
            self.joint_data.response = T.Tensor((1, joints, 13), "float32")
            self.dt = Var("dt", "float32")

    @partialmethod
    @T.macro
    def load_material_point(self, vertex, result):
        body = self.body
        nodes = self.assembly.displacement.shape[0]
        for k in T.unroll(3):
            result[k] = body.points[vertex - (nodes - 4 * body.trial.shape[1]), k, 0]

    @partialmethod
    @T.macro
    def point_direction(self, owner, vertex, point, result, material):
        body = self.body
        direction, displacement = self.direction, self.assembly.displacement
        for k in T.unroll(3):
            result[k] = 0
            if owner < 0:
                result[k] = direction[vertex, k]
            elif body.trial.shape[2] == 12:
                result[k] = body.direction[0, owner, k]
                for j in T.unroll(3):
                    result[k] += body.direction[0, owner, 3 + 3 * j + k] * material[j]
            else:
                a, b = (k + 1) % 3, (k + 2) % 3
                node = displacement.shape[0] - 2 * body.trial.shape[1] + 2 * owner
                result[k] = (
                    displacement[node, k, 0]
                    + displacement[node + 1, a, 0]
                    * (point[b] - body.trial[0, owner, b])
                    - displacement[node + 1, b, 0]
                    * (point[a] - body.trial[0, owner, a])
                )

    @variants(
        (False, 6, False, False),
        (True, 6, False, False),
        (True, 6, False, True),
        (True, 12, False, False),
        (True, 12, True, False),
        policy="grouped_jit",
        state=_terms_native,
        bind=True,
        selected=True,
    )
    def terms(self, mixed, body_dofs, has_joints, pure_rigid):
        affine = body_dofs == 12
        dtype = "float32" if affine or pure_rigid else "float64"
        scalar = T.float32 if affine or pure_rigid else T.float64
        n = self.integration.trial.shape[1]
        history = self.history
        cap = history.rows.shape[1]
        plane = self.plane
        planes = plane.state.shape[0]
        pf = plane.state.shape[2]
        fields = history.data.shape[1]
        contact_blocks = 128
        rigid_body = self.body if mixed else None
        nodes = self.assembly.displacement.shape[0] if mixed else n
        bodies = rigid_body.trial.shape[1] if mixed else 0
        joints = self.joint_data.ids.shape[0] if has_joints else 0
        vector_blocks = (
            (T.max(nodes, bodies + joints) + 127) // 128
            if affine
            else (nodes + 127) // 128
        )
        plane_blocks = (planes * n + 31) // 32
        blocks = self.work.shape[0]
        integration = self.integration
        Q = view(integration.trial, (n, 3))
        D = self.direction
        Rhs = self.assembly.rhs
        Residual = view(self.assembly.residual, (3 * nodes,))
        PlaneValues = view(plane.state, (planes, n, pf))
        Active = view(plane.active, (planes, n))
        Depth = view(plane.depth, (planes, n))
        Table = view(plane.table, (planes, 22))
        Rows = view(history.rows, (cap,))
        Data = view(history.data, (fields, cap))
        State = view(history.state, (cap, 8))
        Inputs = view(self.inputs, (cap, 20))
        Count = view(integration.status, (3,))
        Prior = view(integration.scalars, (n, 3), offset=self.old_q_offset)
        if mixed:
            I = view(integration.integers, integration.integers.shape[1:])
            Pose = view(rigid_body.trial, rigid_body.trial.shape[1:])
            SolverD = view(self.assembly.displacement, (nodes, 3))
            PlaneTangent = view(
                rigid_body.plane_tangent, rigid_body.plane_tangent.shape[1:]
            )

        if affine:
            BodyDirection = view(rigid_body.direction, (bodies, 12))
            BodyParameters = view(rigid_body.parameters, (bodies, 11))
            if has_joints:
                joint_data = self.joint_data
                Ids = joint_data.ids
                Frames = view(joint_data.frames, (joints, 2, 7))
                JointParameters = view(joint_data.params, (joints, 3))
                Control = view(joint_data.control, (joints, 5))
                Response = view(joint_data.response, (joints, 13))

        with T.Kernel(blocks, threads=128) as block:
            tid = T.get_thread_binding()
            values = T.alloc_local((10,), dtype)
            for k in T.unroll(10):
                values[k] = 0
            payload = T.alloc_local((42,), "float32")
            parameters = T.alloc_shared((42, 128), "float32")
            count = T.alloc_shared((1,), "int32")
            scratch = T.alloc_shared((128,), dtype)
            accumulator = T.alloc_local((2,), dtype)
            accumulator[0], accumulator[1] = 0, 0
            needed = T.alloc_var("bool", init=False)
            if block < vector_blocks:
                vertex = block * 128 + tid
                if vertex < nodes:
                    linear = T.alloc_var(dtype, init=0)
                    quadratic = T.alloc_var(dtype, init=0)
                    for k in T.unroll(3):
                        row = 3 * vertex + k
                        direction = SolverD[vertex, k] if mixed else (D)[vertex, k]
                        linear -= scalar(Rhs[row]) * direction
                        quadratic += (
                            0.5 * scalar(direction) * (scalar(Rhs[row]) - Residual[row])
                        )
                    for choice in T.unroll(9):
                        amount = scalar(1.0 / (1 << choice))
                        values[choice] = amount * linear + amount * amount * quadratic
                    values[9] = linear
                if affine:
                    task = vertex
                    if task < bodies:
                        polynomial = T.alloc_local((3,), "float32")
                        pose, direction = local_arrays(2, (12,))
                        for a in T.unroll(12):
                            pose[a] = Pose[task, a]
                            direction[a] = BodyDirection[task, a]
                        orthogonality_correction(
                            pose,
                            direction,
                            BodyParameters[task, 10],
                            polynomial,
                        )
                        for choice in T.unroll(9):
                            alpha = T.float32(1.0 / (1 << choice))
                            values[choice] += (
                                alpha
                                * alpha
                                * (
                                    polynomial[0]
                                    + alpha * (polynomial[1] + alpha * polynomial[2])
                                )
                            )
                    if has_joints:
                        if task >= bodies and task < bodies + joints:
                            joint = task - bodies
                            states, directions = local_arrays(2, (2, 12))
                            frames = T.alloc_local((2, 7), "float32")
                            for side in T.unroll(2):
                                owner = Ids[joint, side]
                                for a in T.unroll(12):
                                    states[side, a] = T.if_then_else(
                                        owner >= 0,
                                        Pose[T.max(owner, 0), a],
                                        T.float32(a >= 3 and (a - 3) // 3 == a % 3),
                                    )
                                    directions[side, a] = T.if_then_else(
                                        owner >= 0,
                                        BodyDirection[T.max(owner, 0), a],
                                        0.0,
                                    )
                                for a in T.unroll(7):
                                    frames[side, a] = Frames[joint, side, a]
                            correction = T.alloc_local((9,), "float32")
                            response = T.alloc_local((13,), "float32")
                            for r in T.unroll(13):
                                response[r] = Response[joint, r]
                            joint_work_correction(
                                states,
                                directions,
                                frames,
                                Ids[joint, 2],
                                JointParameters[joint, 1],
                                Control[joint, 3] + Control[joint, 4] / self.dt,
                                response,
                                correction,
                            )
                            for choice in T.unroll(9):
                                values[choice] += correction[choice]
            else:
                x, d, prior, normal, state, initial = local_arrays(6)
                hessian = T.alloc_local((3, 3), "float32")
                if block < vector_blocks + plane_blocks:
                    at = (block - vector_blocks) * 32 + tid
                    if tid < 32 and at < planes * n:
                        p, v = at // n, at % n
                        if (Active)[p, v] != 0:
                            depth = T.alloc_var("float32", init=((Table)[p, 3] + integration.scalars[0, integration.integers[0, Field.collision_thickness] + v]))
                            for k in T.unroll(3):
                                x[k], d[k], prior[k] = (
                                    (Q)[v, k],
                                    (D)[v, k],
                                    (Prior)[v, k],
                                )
                                normal[k], state[k] = (
                                    (Table)[p, k],
                                    (PlaneValues)[p, v, k],
                                )
                            if mixed:
                                body = I[I[Field.vertex_body] + v]
                                local = T.alloc_local((3,), "float32")
                                if affine and body >= 0:
                                    self.load_material_point(v, local)
                                if body >= 0 and pf == 8:
                                    for k in T.unroll(3):
                                        local[k] = (PlaneValues)[p, v, 4 + k]
                                    transform_point(rigid_body.trial, 0, body, local, x)
                                    transform_point(
                                        rigid_body.prior, 0, body, local, prior
                                    )
                                self.point_direction(
                                    body,
                                    v,
                                    x,
                                    d,
                                    local if affine else None,
                                )
                            slip = T.alloc_local((3,), "float32")
                            for k in T.unroll(3):
                                depth -= normal[k] * x[k]
                                slip[k] = x[k] - prior[k]
                            kn = (PlaneValues)[p, v, 3]
                            area = T.alloc_var("float32", init=1.0)
                            if integration.integers[0,Field.contact_area_enabled] != 0:
                                area = integration.scalars[0,integration.integers[0,Field.contact_area]+v]
                            st = T.alloc_local((2,), "float32")
                            for j in T.unroll(2):
                                st[j] = area*self.plane.tangent_compliance[p,v,j,0]
                            fn, slipn, tangent, normal_k = projected_force(
                                normal,
                                slip,
                                state,
                                depth,
                                (Table)[p, 10] * (Depth)[p, v],
                                kn,
                                (Table)[p, 8],
                                initial,
                                integration.integers[0, Field.contact_normal_form],
                                area*self.plane.compliance[p, v, 0],
                                st, hessian,
                            )
                            for k in T.unroll(3):
                                initial[k] -= normal[k] * T.if_then_else(
                                    fn > 0 and slipn < 0,
                                    (Table)[p, 9] * slipn,
                                    T.float32(0),
                                )
                                for j in T.unroll(3):
                                    hessian[k,j] = area*(hessian[k,j]+T.if_then_else(fn>0 and slipn<0,(Table)[p,9]*normal[k]*normal[j],T.float32(0)))
                                initial[k] *= area
                            if mixed:
                                if body >= 0:
                                    soft = nodes - (body_dofs // 3) * bodies
                                    for k in T.unroll(3):
                                        for j in T.unroll(3):
                                            if pf == 8:
                                                hessian[k, j] = PlaneTangent[
                                                    v - soft, 6 * p + sym_index(k, j, 3)
                                                ]
                            needed = self.prepare_contact(
                                x,
                                d,
                                prior,
                                normal,
                                state,
                                kn,
                                (Table)[p, 8],
                                (Table)[p, 9],
                                ((Table)[p, 3] + integration.scalars[0, integration.integers[0, Field.collision_thickness] + v]),
                                (Table)[p, 10] * (Depth)[p, v],
                                initial,
                                hessian,
                                area,
                                payload,
                                integration.integers[0, Field.contact_normal_form],
                                area*self.plane.compliance[p, v, 0],
                                st,
                            )
                    self.score_chunk(payload, needed, parameters, count, accumulator)
                else:
                    batch = 128
                    for step in T.serial(T.ceildiv((Count)[1], contact_blocks * batch)):
                        at = (
                            step * contact_blocks + block - vector_blocks - plane_blocks
                        ) * batch + tid
                        needed = False
                        if tid < batch and at < (Count)[1]:
                            slot = (Rows)[at]
                            for k in T.unroll(3):
                                x[k], d[k] = 0, 0
                                prior[k], normal[k], state[k] = (
                                    (Data)[k, slot],
                                    (State)[slot, k + 4],
                                    (State)[slot, k],
                                )
                                initial[k] = (Inputs)[slot, 8 + k]
                            rigid_direction = T.alloc_local((3,), "float32")
                            for k in T.unroll(3):
                                rigid_direction[k] = 0
                            for corner in T.unroll(4):
                                vertex = T.reinterpret((Inputs)[slot, corner], "int32")
                                weight = (Inputs)[slot, 4 + corner]
                                if vertex >= 0 and weight != 0:
                                    point, velocity = local_arrays(2)
                                    for k in T.unroll(3):
                                        point[k] = (Q)[vertex, k]
                                        velocity[k] = (D)[vertex, k]
                                    if mixed:
                                        body = I[I[Field.vertex_body] + vertex]
                                        local = T.alloc_local((3,), "float32")
                                        if affine and body >= 0:
                                            self.load_material_point(vertex, local)
                                        if fields > 16:
                                            shape_body = (
                                                T.int32((Data)[16 + corner, slot]) - 1
                                            )
                                            if shape_body >= 0:
                                                for k in T.unroll(3):
                                                    local[k] = (Data)[
                                                        20 + 3 * corner + k, slot
                                                    ]
                                                transform_point(
                                                    rigid_body.trial,
                                                    0,
                                                    shape_body,
                                                    local,
                                                    point,
                                                )
                                        self.point_direction(
                                            body,
                                            vertex,
                                            point,
                                            velocity,
                                            local if affine else None,
                                        )
                                        if body >= 0:
                                            for k in T.unroll(3):
                                                rigid_direction[k] += (
                                                    weight * velocity[k]
                                                )
                                    for k in T.unroll(3):
                                        x[k] += weight * point[k]
                                        d[k] += weight * velocity[k]
                            inactive = (
                                integration.integers[0, Field.contact_normal_form] == 0
                                and initial[0] == 0 and initial[1] == 0 and initial[2] == 0
                            )
                            for k in T.unroll(3):
                                for j in T.unroll(3):
                                    hessian[k, j] = T.if_then_else(
                                        inactive,
                                        0,
                                        Inputs[slot, 11 + sym_index(k, j, 3)],
                                    )
                            st = T.alloc_local((2,), "float32")
                            area = T.alloc_var("float32", init=1.0)
                            if integration.integers[0,Field.contact_area_enabled] != 0:
                                area = self.contact_area_weight[0,slot]
                            for j in T.unroll(2):
                                st[j] = self.contact_tangent_compliance[0,slot,j]
                            needed = self.prepare_contact(
                                x,
                                d,
                                prior,
                                normal,
                                state,
                                (State)[slot, 3],
                                (Data)[12, slot],
                                (Data)[13, slot],
                                (Data)[15, slot],
                                (Data)[14, slot],
                                initial,
                                hessian,
                                area*(State)[slot, 7],
                                payload,
                                integration.integers[0, Field.contact_normal_form],
                                self.contact_compliance[0, slot],
                                st,
                            )
                            if mixed:
                                if inactive:
                                    quadratic = T.alloc_var("float32", init=0)
                                    for k in T.unroll(3):
                                        for j in T.unroll(3):
                                            quadratic += (
                                                rigid_direction[k]
                                                * (Inputs)[
                                                    slot, 11 + sym_index(k, j, 3)
                                                ]
                                                * rigid_direction[j]
                                            )
                                    payload[24] = quadratic
                                    needed = needed or quadratic != 0
                        self.score_chunk(
                            payload,
                            needed,
                            parameters,
                            count,
                            accumulator,
                        )
            if block < vector_blocks:
                shared = T.alloc_shared((10, 4), dtype)
                for choice in T.unroll(10):
                    value = T.alloc_var(dtype, init=values[choice])
                    for level in T.unroll(5):
                        value += T.shfl_down(value, 16 >> level)
                    if tid % 32 == 0:
                        shared[choice, tid // 32] = value
                T.sync_threads()
                if tid < 10:
                    self.work[block, tid] = (
                        shared[tid, 0]
                        + shared[tid, 1]
                        + shared[tid, 2]
                        + shared[tid, 3]
                    )
            else:
                scratch[tid] = accumulator[0]
                T.sync_threads()
                if tid < 10:
                    value = T.alloc_var(dtype, init=0)
                    if tid < 9:
                        for group in T.unroll(8):
                            value += scratch[16 * group + tid]
                    self.work[block, tid] = value
            T.sync_threads()
            scratch[tid] = accumulator[1]
            T.sync_threads()
            if tid < 9:
                error = T.alloc_var(dtype, init=0)
                for group in T.unroll(8):
                    error += scratch[16 * group + tid]
                self.work[block, 10 + tid] = error

    def _finish_native(self, mixed, body_dofs, pure_rigid):
        from tvm.tirx import Var
        from vertex_lab.solver.data import AssemblyData

        geometry, nodes, blocks = T.dynamic("geometry nodes blocks")
        dtype = "float32" if body_dofs == 12 or pure_rigid else "float64"
        self.assembly = AssemblyData(solver_soft=Var("soft", "int32") if mixed else 0)
        self.direction = T.Tensor((geometry, 3), "float32")
        if mixed:
            self.assembly.displacement = T.Tensor((nodes, 3, 1), "float32")
        self.work = T.Tensor((blocks, 19), dtype)
        self.stats = T.Tensor((1, 8), dtype)

    @variants(
        (False, 6, False),
        (True, 6, False),
        (True, 6, True),
        (True, 12, False),
        policy="grouped_jit",
        state=_finish_native,
        bind=True,
        selected=True,
    )
    def finish(self, mixed, body_dofs, pure_rigid):
        dtype = "float32" if body_dofs == 12 or pure_rigid else "float64"
        scalar = T.float32 if body_dofs == 12 or pure_rigid else T.float64
        soft_direction = self.direction
        if mixed:
            nodes = self.assembly.displacement.shape[0]
            direction = view(self.assembly.displacement, (nodes, 3))
        else:
            nodes = soft_direction.shape[0]
            direction = soft_direction
        blocks = self.work.shape[0]
        with T.Kernel(1, threads=320):
            tid = T.get_thread_binding()
            choice, lane = tid // 32, tid % 32
            totals = T.alloc_shared((10,), dtype)
            errors = T.alloc_shared((10,), dtype)
            amount = T.alloc_shared((1,), "float32")
            value = T.alloc_var(dtype, init=0)
            error = T.alloc_var(dtype, init=0)
            for index in T.serial(T.ceildiv(blocks, 32)):
                block = 32 * index + lane
                if block < blocks:
                    value += self.work[block, choice]
                    if choice < 9:
                        error += self.work[block, 10 + choice]
            for level in T.unroll(5):
                value += T.shfl_down(value, 16 >> level)
                error += T.shfl_down(error, 16 >> level)
            if lane == 0:
                totals[choice], errors[choice] = value, error
            T.sync_threads()
            if tid == 0:
                best = T.alloc_var(dtype, init=0)
                selected_error = T.alloc_var(dtype, init=0)
                amount[0] = 0
                for c in T.unroll(9):
                    alpha = scalar(1.0 / (1 << c))
                    accepted = self.accepts_work(totals[c], totals[9], alpha, errors[c])
                    if totals[c] < best and accepted:
                        best, amount[0] = totals[c], T.float32(alpha)
                        selected_error = errors[c]
                (
                    self.stats[0, 0],
                    self.stats[0, 1],
                    self.stats[0, 2],
                    self.stats[0, 3],
                    self.stats[0, 4],
                ) = amount[0], totals[9], best, selected_error, 9
                self.stats[0, 5] += 1
                self.stats[0, 6] += scalar(amount[0] < 1)
                self.stats[0, 7] += scalar(amount[0] == 0 and totals[9] != 0)
            T.sync_threads()
            for chunk in T.serial(T.ceildiv(nodes, 320)):
                vertex = chunk * 320 + tid
                if vertex < nodes:
                    for k in T.unroll(3):
                        direction[vertex, k] *= amount[0]
                        if mixed:
                            if vertex < self.assembly.solver_soft:
                                soft_direction[vertex, k] = direction[vertex, k]

    @partialmethod
    @T.macro
    def rotate_increment(
        self, v, omega, amount, result, velocity, dtype="float64", difference=False
    ):
        square = T.alloc_var(dtype, init=0)
        cross, twice = local_arrays(2, (3,), dtype)
        for k in T.unroll(3):
            square += omega[k] * omega[k]
            cross[k] = (
                omega[(k + 1) % 3] * v[(k + 2) % 3]
                - omega[(k + 2) % 3] * v[(k + 1) % 3]
            )
        for k in T.unroll(3):
            twice[k] = (
                omega[(k + 1) % 3] * cross[(k + 2) % 3]
                - omega[(k + 2) % 3] * cross[(k + 1) % 3]
            )
        angle = T.sqrt(square)
        s = T.if_then_else(
            square < 1e-12, amount, T.sin(angle * amount) / T.max(angle, 1e-30)
        )
        c = T.if_then_else(
            square < 1e-12,
            0.5 * amount * amount,
            2
            * T.sin(0.5 * angle * amount)
            * T.sin(0.5 * angle * amount)
            / T.max(square, 1e-30),
        )
        for k in T.unroll(3):
            result[k] = (0 if difference else v[k]) + s * cross[k] + c * twice[k]
            velocity[k] = T.cos(angle * amount) * cross[k] + s * twice[k]

    @partialmethod
    @T.macro
    def sum_terms(self, terms, tid):
        for level in T.unroll(8):
            if tid < T.shift_right(128, level):
                terms[tid, 0] += terms[tid + T.shift_right(128, level), 0]
                terms[tid, 1] += terms[tid + T.shift_right(128, level), 1]
            T.sync_threads()

    def _rigid_native(self):
        from vertex_lab.assembly.data import PlaneStateData
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.model.joint import JointData
        from vertex_lab.solver.data import AssemblyData, IntegrationData

        worlds, bodies, joints, n, ni, nf = T.dynamic("worlds bodies joints n ni nf")
        self.body = RigidBodyStateData.native_motion(worlds, bodies, 6)
        body = self.body
        body.params = T.Tensor((worlds, bodies, 10), "float32")
        body.inertia = T.Tensor((worlds, bodies, 12), "float32")
        self.joint_data = JointData.__new__(JointData)
        self.joint_data.ids = T.Tensor((joints, 3), "int32")
        self.joint_data.frames = T.Tensor((worlds, joints, 2, 7), "float32")
        self.joint_data.params = T.Tensor((worlds, joints, 3), "float32")
        self.joint_data.control = T.Tensor((worlds, joints, 5), "float32")
        self.joint_data.response = T.Tensor((worlds, joints, 13), "float32")
        self.assembly = AssemblyData(
            diagnostic=T.Tensor((worlds, 3), "int32"),
            rhs=T.Tensor((6 * bodies * worlds,), "float32"),
        )
        self.assembly.displacement = T.Tensor((2 * bodies, 3, worlds), "float32")
        self.integration = IntegrationData.native(worlds, n, nf, ni=ni, scalars=True)
        self.plane = PlaneStateData.native(worlds, n, 1, analytic=True, previous=False)
        self.quadrature = T.Tensor((12, 2), "float32")
        self.stats = T.Tensor((worlds, 8), "float32")

    @variants((), policy="grouped_jit", state=_rigid_native, bind=True, selected=True)
    def rigid_linesearch(self):
        worlds, bodies = self.body.trial.shape[:2]
        joints = self.joint_data.ids.shape[0]
        n = self.plane.state.shape[1]
        with T.Kernel(worlds, threads=256) as w:
            tid = T.get_thread_binding()
            R0 = T.alloc_shared((32, 3, 3), "float32")
            R = T.alloc_shared((32, 3, 3), "float32")
            terms = T.alloc_shared((256, 3), "float32")
            control = T.alloc_shared((4,), "float32")
            contact_work = T.alloc_shared((64, 3), "float32")
            omega, v, out, vel = local_arrays(4)
            value = T.alloc_var("float32")
            error = T.alloc_var("float32")
            amount = T.alloc_var("float32")
            attempts = T.alloc_var("int32", init=0)
            q = T.alloc_local((4,), "float32")
            rotation = T.alloc_local((3, 3), "float32")
            if tid < bodies:
                for k in T.unroll(4):
                    q[k] = (self.body.trial)[w, tid, k + 3]
                quaternion_matrix(q, rotation)
                for i in T.unroll(3):
                    for j in T.unroll(3):
                        R0[tid, i, j] = rotation[i, j]
            value = 0
            if tid < bodies:
                for k in T.unroll(6):
                    value -= T.cast(
                        self.assembly.rhs[
                            (tid * 6 + k) * worlds + w
                        ],
                        "float32",
                    ) * T.cast(
                        self.assembly.displacement[
                            2 * tid + k // 3, k % 3, w
                        ],
                        "float32",
                    )
            terms[tid, 0] = value
            terms[tid, 1] = 0
            T.sync_threads()
            self.sum_terms(terms, tid)
            if tid == 0:
                control[0] = 1
                control[1] = 0
                control[2] = terms[0, 0]
            T.sync_threads()
            while (
                attempts < 16 and control[1] == 0 and control[2] < 0
            ):
                amount = control[0]
                # Each body computes its candidate rotation once for all joint lanes.
                if tid < bodies:
                    for k in T.unroll(3):
                        omega[k] = (
                            self.assembly.displacement[
                                2 * tid + 1, k, w
                            ]
                        )
                    for j in T.unroll(3):
                        for k in T.unroll(3):
                            v[k] = R0[tid, k, j]
                        self.rotate_increment(
                            v,
                            omega,
                            T.cast(amount, "float32"),
                            out,
                            vel,
                            dtype="float32",
                            difference=True,
                        )
                        for k in T.unroll(3):
                            R[tid, k, j] = out[k]
                T.sync_threads()
                value = 0
                error = 0
                if tid < bodies:
                    # Stable difference, not subtraction of two large energies.
                    for k in T.unroll(3):
                        delta = T.cast(amount, "float32") * T.cast(
                            self.assembly.displacement[
                                2 * tid, k, w
                            ],
                            "float32",
                        )
                        value += (
                            T.cast(
                                (self.body.params)[w, tid, 0],
                                "float32",
                            )
                            * delta
                            * (
                                T.cast(
                                    (self.body.trial)[w, tid, k],
                                    "float32",
                                )
                                - T.cast(
                                    (self.body.inertia)[w, tid, k],
                                    "float32",
                                )
                                + 0.5 * delta
                            )
                        )
                    trace = T.cast(
                        (self.body.params)[w, tid, 1]
                        + (self.body.params)[w, tid, 5]
                        + (self.body.params)[w, tid, 9],
                        "float32",
                    )
                    for i in T.unroll(3):
                        for j in T.unroll(3):
                            for k in T.unroll(3):
                                shape = T.if_then_else(
                                    j == k, 0.5 * trace, 0.0
                                ) - T.cast(
                                    (self.body.params)[
                                        w, tid, 1 + 3 * j + k
                                    ],
                                    "float32",
                                )
                                value += (
                                    R[tid, i, j]
                                    * shape
                                    * (
                                        R0[tid, i, k]
                                        - T.cast(
                                            (self.body.inertia)[
                                                w, tid, 3 + 3 * i + k
                                            ],
                                            "float32",
                                        )
                                        + 0.5 * R[tid, i, k]
                                    )
                                )
                    value /= (
                        self.integration.scalars[
                            w, self.integration.integers[w, Field.dt]
                        ]
                        * self.integration.scalars[
                            w, self.integration.integers[w, Field.dt]
                        ]
                    )
                elif tid < bodies + joints:
                    j = tid - bodies
                    a, b = (
                        (self.joint_data.ids)[j, 0],
                        (self.joint_data.ids)[j, 1],
                    )
                    ell = T.cast(
                        (self.joint_data.params)[w, j, 0],
                        "float32",
                    )
                    stiffness = T.cast(
                        (self.joint_data.params)[w, j, 1],
                        "float32",
                    )
                    change = T.alloc_local((6,), "float32")
                    for k in T.unroll(3):
                        change[k] = T.cast(amount, "float32") * (
                            T.cast(
                                self.assembly.displacement[
                                    2 * b, k, w
                                ],
                                "float32",
                            )
                            - T.cast(
                                self.assembly.displacement[
                                    2 * a, k, w
                                ],
                                "float32",
                            )
                        )
                        change[k + 3] = 0
                    for side in T.unroll(2):
                        owner = T.if_then_else(side == 0, a, b)
                        sign = T.if_then_else(side == 0, -1.0, 1.0)
                        for k in T.unroll(4):
                            q[k] = T.cast(
                                (self.joint_data.frames)[
                                    w, j, side, 3 + k
                                ],
                                "float32",
                            )
                        quaternion_matrix(q, rotation)
                        for i in T.unroll(3):
                            for k in T.unroll(3):
                                change[i] += (
                                    sign
                                    * R[owner, i, k]
                                    * T.cast(
                                        (self.joint_data.frames)[
                                            w, j, side, k
                                        ],
                                        "float32",
                                    )
                                )
                                change[i + 3] += (
                                    sign * ell * R[owner, i, k] * rotation[k, 2]
                                )
                    for k in T.unroll(6):
                        index = T.if_then_else(k < 3, k, k + 6)
                        value += change[k] * (
                            -(self.joint_data.response)[
                                w, j, index
                            ]
                            + 0.5 * stiffness * change[k]
                        )
                    axes = T.alloc_local((2, 3, 2), "float32")
                    axes0 = T.alloc_local((2, 3, 2), "float32")
                    for side in T.unroll(2):
                        owner = T.if_then_else(side == 0, a, b)
                        for k in T.unroll(4):
                            q[k] = (self.joint_data.frames)[w, j, side, 3 + k]
                        quaternion_matrix(q, rotation)
                        for i in T.unroll(3):
                            for axis in T.unroll(2):
                                initial = T.alloc_var("float32", init=0)
                                delta = T.alloc_var("float32", init=0)
                                for k in T.unroll(3):
                                    initial += R0[owner, i, k] * rotation[k, axis]
                                    delta += R[owner, i, k] * rotation[k, axis]
                                axes0[side, i, axis] = initial
                                axes[side, i, axis] = delta
                    x0 = T.alloc_var("float32", init=0)
                    y0 = T.alloc_var("float32", init=0)
                    x1 = T.alloc_var("float32", init=0)
                    y1 = T.alloc_var("float32", init=0)
                    for i in T.unroll(3):
                        x0 += axes0[0, i, 0] * axes0[1, i, 0]
                        y0 += axes0[0, i, 1] * axes0[1, i, 0]
                        x1 += (
                            axes[0, i, 0] * axes0[1, i, 0]
                            + axes0[0, i, 0] * axes[1, i, 0]
                            + axes[0, i, 0] * axes[1, i, 0]
                        )
                        y1 += (
                            axes[0, i, 1] * axes0[1, i, 0]
                            + axes0[0, i, 1] * axes[1, i, 0]
                            + axes[0, i, 1] * axes[1, i, 0]
                        )
                    angle_change = T.atan2(
                        y1 * x0 - x1 * y0,
                        x0 * x0 + y0 * y0 + x1 * x0 + y1 * y0,
                    )
                    x1 += x0
                    y1 += y0
                    dt = self.integration.scalars[
                        w, self.integration.integers[w, Field.dt]
                    ]
                    drive_stiffness = (
                        (self.joint_data.control)[w, j, 3]
                        + (self.joint_data.control)[w, j, 4] / dt
                    )
                    value += angle_change * (
                        -(self.joint_data.response)[w, j, 12]
                        + 0.5 * drive_stiffness * angle_change
                    )
                    if x0 * x0 + y0 * y0 < 1e-10 or x1 * x1 + y1 * y1 < 1e-10:
                        value = T.infinity("float32")
                elif tid < bodies + joints + 3 * n:
                    vertex = (tid - bodies - joints) % n
                    cohort = (tid - bodies - joints) // n
                    contact_work[vertex, cohort] = 0
                    if (self.plane.active)[0, vertex, w] != 0:
                        owner = self.integration.integers[
                            w,
                            self.integration.integers[w, Field.vertex_body]
                            + vertex,
                        ]
                        normal, local, previous, lever, slip, tangent = local_arrays(6)
                        oldn = T.alloc_var("float32", init=0)
                        contact_omega = T.alloc_local((3,), "float32")
                        contact_q = T.alloc_local((4,), "float32")
                        contact_rotation = T.alloc_local((3, 3), "float32")
                        point, tangent_velocity = local_arrays(2)
                        for k in T.unroll(3):
                            normal[k] = T.cast(
                                (self.plane.table)[w, 0, k],
                                "float32",
                            )
                            local[k] = T.cast(
                                (self.plane.state)[
                                    0, vertex, 4 + k, w
                                ],
                                "float32",
                            )
                            contact_omega[k] = T.cast(
                                self.assembly.displacement[
                                    2 * owner + 1, k, w
                                ],
                                "float32",
                            )
                            oldn += normal[k] * T.cast(
                                (self.plane.state)[
                                    0, vertex, k, w
                                ],
                                "float32",
                            )
                        for k in T.unroll(4):
                            contact_q[k] = T.cast(
                                (self.body.prior)[w, owner, 3 + k],
                                "float32",
                            )
                        quaternion_matrix(contact_q, contact_rotation)
                        for i in T.unroll(3):
                            lever[i] = 0
                            previous[i] = T.cast(
                                (self.body.prior)[w, owner, i],
                                "float32",
                            )
                            for k in T.unroll(3):
                                lever[i] += R0[owner, i, k] * local[k]
                                previous[i] += contact_rotation[i, k] * local[k]
                        kn = T.cast(
                            (self.plane.state)[0, vertex, 3, w],
                            "float32",
                        )
                        mu = T.cast(
                            (self.plane.table)[w, 0, 8],
                            "float32",
                        )
                        coarse_work = T.alloc_var("float32", init=0)
                        fine_work = T.alloc_var("float32", init=0)
                        for offset in T.serial(4):
                            sample = cohort * 4 + offset
                            t = T.cast(amount * self.quadrature[sample, 0], "float32")
                            self.rotate_increment(
                                lever,
                                contact_omega,
                                t,
                                point,
                                tangent_velocity,
                                dtype="float32",
                            )
                            depth = T.alloc_var(
                                "float32",
                                init=T.cast(
                                    (self.plane.table)[w, 0, 3] + self.integration.scalars[w, self.integration.integers[w, Field.collision_thickness] + vertex],
                                    "float32",
                                ),
                            )
                            ns = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                point[k] += T.cast(
                                    (self.body.trial)[w, owner, k],
                                    "float32",
                                ) + t * T.cast(
                                    self.assembly.displacement[
                                        2 * owner, k, w
                                    ],
                                    "float32",
                                )
                                tangent_velocity[k] += T.cast(
                                    self.assembly.displacement[
                                        2 * owner, k, w
                                    ],
                                    "float32",
                                )
                                depth -= normal[k] * point[k]
                                slip[k] = point[k] - previous[k]
                                ns += normal[k] * slip[k]
                            eff = T.if_then_else(
                                depth < 0,
                                depth,
                                depth
                                - T.cast(
                                    (self.plane.table)[w, 0, 10]
                                    * (self.plane.depth)[
                                        0, vertex, w
                                    ],
                                    "float32",
                                ),
                            )
                            fn = T.alloc_var("float32", init=T.max(T.float32(0), oldn + kn * eff))
                            form = self.integration.integers[w, Field.contact_normal_form]
                            if form != 0:
                                row = T.alloc_local((6,), "float32")
                                compliance = self.plane.compliance[0, vertex, w]
                                fn = 0.0
                                if compliance > 0:
                                    normal_complementarity(-eff, T.max(oldn, T.float32(0)), compliance, form == 2, row)
                                    fn = T.max(row[0], T.float32(0))
                            length = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                tangent[k] = (
                                    T.cast(
                                        (self.plane.state)[
                                            0, vertex, k, w
                                        ],
                                        "float32",
                                    )
                                    - normal[k] * oldn
                                    - kn * (slip[k] - normal[k] * ns)
                                )
                                length += tangent[k] * tangent[k]
                            scale = T.min(
                                T.float32(1),
                                mu * fn / T.max(T.sqrt(length), T.float32(1e-30)),
                            )
                            damping = T.if_then_else(
                                fn > 0 and ns < 0,
                                -T.cast(
                                    (self.plane.table)[w, 0, 9],
                                    "float32",
                                )
                                * ns,
                                T.float32(0),
                            )
                            work = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                work -= (
                                    normal[k] * (fn + damping) + tangent[k] * scale
                                ) * tangent_velocity[k]
                            if form == 2:
                                history_force = T.alloc_local((3,), "float32")
                                fb_force = T.alloc_local((3,), "float32")
                                st = T.alloc_local((2,), "float32")
                                for k in T.unroll(3):
                                    history_force[k] = self.plane.state[0,vertex,k,w]
                                for j in T.unroll(2):
                                    st[j] = self.plane.tangent_compliance[0,vertex,j,w]
                                projected_force(normal,slip,history_force,depth,self.plane.table[w,0,10]*self.plane.depth[0,vertex,w],kn,mu,fb_force,2,self.plane.compliance[0,vertex,w],st)
                                recovered = project_recovered_force(normal,mu,fb_force)
                                work = 0.0
                                for k in T.unroll(3):
                                    work -= (fb_force[k]+T.if_then_else(recovered>0 and ns<0,-self.plane.table[w,0,9]*ns*normal[k],T.float32(0)))*tangent_velocity[k]
                            if sample < 4:
                                coarse_work += (
                                    amount * self.quadrature[sample, 1] * work
                                )
                            else:
                                fine_work += amount * self.quadrature[sample, 1] * work
                        contact_work[vertex, cohort] = coarse_work + fine_work
                T.sync_threads()
                if tid >= bodies + joints and tid < bodies + joints + n:
                    vertex = tid - bodies - joints
                    value = contact_work[vertex, 1] + contact_work[vertex, 2]
                    error = T.abs(value - contact_work[vertex, 0])
                terms[tid, 0] = value
                terms[tid, 1] = error
                T.sync_threads()
                self.sum_terms(terms, tid)
                if tid == 0:
                    if self.accepts_work(terms[0, 0], control[2], amount, terms[0, 1]):
                        control[1] = 1
                    else:
                        control[0] *= 0.5
                T.sync_threads()
                attempts += 1
            amount = T.if_then_else(control[1] > 0, control[0], T.float32(0))
            if tid < bodies:
                for k in T.unroll(6):
                    self.assembly.displacement[
                        2 * tid + k // 3, k % 3, w
                    ] *= T.cast(amount, "float32")
            if tid == 0:
                self.stats[w, 0] = amount
                self.stats[w, 1] = control[2]
                self.stats[w, 2] = terms[0, 0]
                self.stats[w, 3] = terms[0, 1]
                self.stats[w, 4] = attempts
                self.stats[w, 5] += 1
                self.stats[w, 6] += T.cast(amount < 1, "float32")
                self.stats[w, 7] += T.cast(amount == 0 and control[2] != 0, "float32")


globals().update(export_methods(TrialLineSearchAlgo))
