"""Joint GPU constraint operators."""
from __future__ import annotations

import tilelang.language as T
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.common.math import sym_index
from vertex_lab.common.views import leading_slice, local_arrays
from vertex_lab.model.body_math import inverse_frame, quaternion_matrix
from vertex_lab.model.data import JointPhase
from vertex_lab.model.joint_state import JointData, JointAlgo as JointRuntime

worlds, bodies, _, nf, ni = T.dynamic("worlds bodies size nf ni")
joints = T.dynamic("joints")

@T.macro
def affine_joint_geometry(
    states,
    frames,
    kind,
    length,
    residual,
    jacobian,
    coordinate,
    drive,
    valid,
    derivatives=True,
):
    """Affine joint residuals and their exact 24-column derivatives.

    Frame rotations are model inputs. All current axes and points come from A.
    Slider coordinates use the inverse parent frame, not rigid dot products.
    """
    point = T.alloc_local((2, 3), "float32")
    axes, local_axes = local_arrays(2, (2, 3, 3))
    inverse = T.alloc_local((3, 3), "float32")
    d, relative = local_arrays(2)
    for side in T.unroll(2):
        q = T.alloc_local((4,), "float32")
        U = T.alloc_local((3, 3), "float32")
        for i in T.unroll(4):
            q[i] = frames[side, 3 + i]
        quaternion_matrix(q, U)
        for i in T.unroll(3):
            point[side, i] = states[side, i]
            for j in T.unroll(3):
                point[side, i] += states[side, 3 + 3 * j + i] * frames[side, j]
                axes[side, i, j] = 0.0
                local_axes[side, i, j] = U[i, j]
                for k in T.unroll(3):
                    axes[side, i, j] += states[side, 3 + 3 * k + i] * U[k, j]
    inverse_frame(leading_slice(axes, 0), inverse, valid)
    for i in T.unroll(3):
        d[i] = point[1, i] - point[0, i]
    for i in T.unroll(3):
        relative[i] = 0.0
        for j in T.unroll(3):
            relative[i] += inverse[i, j] * T.if_then_else(
                kind == 1, axes[1, j, 0], d[j]
            )
    for row in T.unroll(12):
        residual[row] = 0.0
    for i in T.unroll(3):
        if kind != 2:
            residual[i] = d[i]
        elif i < 2:
            residual[i] = relative[i]
        for j in T.unroll(3):
            if kind == 0 or kind == 2 or (kind == 1 and j == 2):
                residual[3 + 3 * j + i] = length * (axes[1, i, j] - axes[0, i, j])
    square = relative[0] * relative[0] + relative[1] * relative[1]
    coordinate[0] = T.if_then_else(
        kind == 1,
        T.atan2(relative[1], relative[0]),
        T.if_then_else(kind == 2, relative[2], 0.0),
    )
    if kind == 1 and square < 1e-12:
        valid[0] = 0
    if derivatives:
        for a in T.serial(24):
            side, component = a // 12, a % 12
            part, axis = component // 3, component % 3
            weight = T.if_then_else(part == 0, 1.0, frames[side, T.max(0, part - 1)])
            sign = T.if_then_else(side == 0, -1.0, 1.0)
            change = T.alloc_local((3,), "float32")
            for i in T.unroll(3):
                rhs = T.alloc_var("float32", init=0.0)
                if kind == 1:
                    if side == 1 and part > 0:
                        rhs = local_axes[side, part - 1, 0]
                else:
                    rhs = sign * weight
                if side == 0 and part > 0:
                    for j in T.unroll(3):
                        rhs -= local_axes[0, part - 1, j] * relative[j]
                change[i] = inverse[i, axis] * rhs
            for row in T.unroll(12):
                jacobian[row, a] = 0.0
            for i in T.unroll(3):
                if kind != 2:
                    jacobian[i, a] = sign * weight * T.float32(i == axis)
                elif i < 2:
                    jacobian[i, a] = change[i]
                for j in T.unroll(3):
                    if (kind == 0 or kind == 2 or (kind == 1 and j == 2)) and part > 0:
                        jacobian[3 + 3 * j + i, a] = (
                            length
                            * sign
                            * T.float32(i == axis)
                            * local_axes[side, part - 1, j]
                        )
            drive[a] = T.if_then_else(
                kind == 1,
                (relative[0] * change[1] - relative[1] * change[0])
                / T.max(square, 1e-12),
                T.if_then_else(kind == 2, change[2], 0.0),
            )


class JointAlgo(JointRuntime):
    def _configure(self, mode=None, body_dofs=6):
        from vertex_lab.solver.data import AssemblyData, IntegrationData
        from vertex_lab.model.body import RigidBodyStateData

        if mode is None:
            self.data.ids = T.Tensor((joints, 3), "int32")
            self.data.values = T.Tensor((worlds, joints, 3), "float32")
            return
        prepare = mode == JointPhase.PREPARE.value
        self.rigid = RigidBodyStateData()
        shape = (worlds, bodies, 12 if body_dofs == 12 else 7)
        if mode in (JointPhase.INITIALIZE.value, JointPhase.BEGIN.value, JointPhase.BEGIN_CONTINUE.value):
            self.rigid.committed = T.Tensor(shape, "float32")
        elif mode in (JointPhase.PREPARE.value, JointPhase.DUAL.value):
            self.rigid.trial = T.Tensor(shape, "float32")
        else:
            self.rigid.anchor = T.Tensor(shape, "float32")
        self.integration = IntegrationData.native(
            worlds, 0, nf, ni=ni, status=True, scalars=True
        )
        if mode != JointPhase.INITIALIZE.value:
            self.assembly = AssemblyData(diagnostic=T.Tensor((worlds, 3), "int32"))
        self.data.ids = T.Tensor((joints, 3), "int32")
        self.data.frames = T.Tensor((worlds, joints, 2, 7), "float32")
        self.data.params = T.Tensor((worlds, joints, 3), "float32")
        self.data.values = T.Tensor((worlds, joints, 3), "float32")
        self.data.control = (
            T.Tensor((worlds, joints, 5), "float32") if prepare else None
        )
        self.data.error = (
            T.Tensor((worlds, joints, 12), "float32")
            if mode in (JointPhase.COMMIT.value, JointPhase.INITIALIZE.value)
            else None
        )
        self.data.multiplier = (
            T.Tensor((worlds, joints, 12), "float32")
            if mode
            in (JointPhase.BEGIN.value, JointPhase.BEGIN_CONTINUE.value, JointPhase.DUAL.value, JointPhase.PREPARE.value)
            else None
        )
        self.data.response = (
            T.Tensor((worlds, joints, 13), "float32") if prepare else None
        )
        self.data.partial = (
            T.Tensor((worlds, 2 * joints, 90 if body_dofs == 12 else 27), "float32")
            if prepare
            else None
        )
        self.data.cross = (
            T.Tensor((worlds, joints, body_dofs, body_dofs), "float32")
            if prepare
            else None
        )
        self.diagnostic = (
            T.Tensor((worlds, 3), "int32")
            if mode == JointPhase.INITIALIZE.value
            else None
        )

    @variants((), bind=True, group=False)
    def initialize_6d(
        self,
        Pose: T.Tensor((worlds, bodies, 7), "float32") = None,
        Frames: T.Tensor((worlds, joints, 2, 7), "float32") = None,
        Error: T.Tensor((1,), "int32") = None,
    ):
        with T.Kernel(T.max(T.ceildiv(joints, 32), 1), worlds, threads=32) as (
            _block,
            world,
        ):
            for _lane in T.Parallel(32):
                joint = _block * 32 + _lane
                if joint < joints:
                    axes = T.alloc_local((2, 3, 3), "float32")
                    points = T.alloc_local((2, 3), "float32")
                    for side in T.unroll(2):
                        body = self.data.ids[joint, side]
                        q = T.alloc_local((4,), "float32")
                        r, u = local_arrays(2, (3, 3), "float32")
                        for k in T.unroll(4):
                            q[k] = T.if_then_else(
                                body >= 0,
                                Pose[world, T.max(body, 0), k + 3],
                                T.float32(k == 0),
                            )
                        quaternion_matrix(q, r)
                        for k in T.unroll(4):
                            q[k] = Frames[world, joint, side, k + 3]
                        quaternion_matrix(q, u)
                        for i in T.unroll(3):
                            value = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                value += r[i, k] * Frames[world, joint, side, k]
                            points[side, i] = value + T.if_then_else(
                                body >= 0,
                                Pose[world, T.max(body, 0), i],
                                T.float32(0),
                            )
                            for k in T.unroll(3):
                                axes[side, i, k] = 0
                                for h in T.unroll(3):
                                    axes[side, i, k] += r[i, h] * u[h, k]
                    coordinate = T.alloc_var("float32", init=0)
                    if self.data.ids[joint, 2] == 1:
                        x = T.alloc_var("float32", init=0)
                        y = T.alloc_var("float32", init=0)
                        for i in T.unroll(3):
                            x += axes[0, i, 0] * axes[1, i, 0]
                            y += axes[0, i, 1] * axes[1, i, 0]
                        if x * x + y * y < 1e-10:
                            T.atomic_or(Error[0], 1)
                        coordinate = T.atan2(y, x)
                    elif self.data.ids[joint, 2] == 2:
                        for i in T.unroll(3):
                            coordinate += axes[0, i, 2] * (points[1, i] - points[0, i])
                    self.data.values[world, joint, 0] = T.float32(coordinate)
                    self.data.values[world, joint, 1] = T.float32(coordinate)
                    self.data.values[world, joint, 2] = 0

    @variants(
        *(
            (mode, dofs)
            for mode in (
                JointPhase.INITIALIZE.value,
                JointPhase.BEGIN.value,
                JointPhase.BEGIN_CONTINUE.value,
                JointPhase.PREPARE.value,
                JointPhase.DUAL.value,
                JointPhase.COMMIT.value,
            )
            for dofs in (6, 12)
        ),
        policy="grouped_jit",
        bind=True,
        selected=True,
        group=False,
    )
    def joint_state(self, mode, body_dofs=6):
        pose = (
            self.rigid.committed
            if mode in (JointPhase.INITIALIZE.value, JointPhase.BEGIN.value, JointPhase.BEGIN_CONTINUE.value)
            else self.rigid.trial
            if mode in (JointPhase.PREPARE.value, JointPhase.DUAL.value)
            else self.rigid.anchor
        )
        diagnostic = (
            self.diagnostic
            if mode == JointPhase.INITIALIZE.value
            else self.assembly.diagnostic
        )
        columns = 2 * body_dofs
        sine = T.__sin if body_dofs == 12 else T.sin
        cosine = T.__cos if body_dofs == 12 else T.cos
        with T.Kernel(
            joints, worlds, threads=128 if mode == JointPhase.PREPARE.value else 32
        ) as (
            joint,
            w,
        ):
            thread = T.get_thread_binding()
            if mode == JointPhase.PREPARE.value:
                rows = T.alloc_shared((13, columns), "float32")
                weights = T.alloc_shared((13,), "float32")
                forces = T.alloc_shared((13,), "float32")
            if thread == 0:
                C = T.alloc_local((12,), "float32")
                J = (
                    rows
                    if mode == JointPhase.PREPARE.value
                    else T.alloc_local((12, columns), "float32")
                )
                q = T.alloc_local((1,), "float32")
                g = T.alloc_local((columns,), "float32")
                valid = T.alloc_local((1,), "int32")
                if body_dofs == 12:
                    poses = T.alloc_local((2, 12), "float32")
                    frames = T.alloc_local((2, 7), "float32")
                    for side in T.unroll(2):
                        body = (self.data.ids)[joint, side]
                        for a in T.unroll(12):
                            poses[side, a] = T.if_then_else(
                                body >= 0,
                                pose[w, T.max(0, body), a],
                                T.float32(a >= 3 and (a - 3) // 3 == a % 3),
                            )
                        for a in T.unroll(7):
                            frames[side, a] = (self.data.frames)[w, joint, side, a]
                    affine_joint_geometry(
                        poses,
                        frames,
                        (self.data.ids)[joint, 2],
                        (self.data.params)[w, joint, 0],
                        C,
                        J,
                        q,
                        g,
                        valid,
                    )
                else:
                    point, lever = local_arrays(2, (2, 3))
                    axes = T.alloc_local((2, 3, 3), "float32")
                    for side in T.unroll(2):
                        body = self.data.ids[joint, side]
                        quat = T.alloc_local((4,), "float32")
                        R, U = local_arrays(2, (3, 3))
                        for i in T.unroll(4):
                            quat[i] = T.if_then_else(
                                body >= 0,
                                pose[w, T.max(body, 0), 3 + i],
                                T.float32(i == 0),
                            )
                        quaternion_matrix(quat, R)
                        for i in T.unroll(4):
                            quat[i] = self.data.frames[w, joint, side, 3 + i]
                        quaternion_matrix(quat, U)
                        for i in T.unroll(3):
                            lever[side, i] = 0
                            for k in T.unroll(3):
                                lever[side, i] += (
                                    R[i, k] * self.data.frames[w, joint, side, k]
                                )
                            point[side, i] = lever[side, i] + T.if_then_else(
                                body >= 0, pose[w, T.max(body, 0), i], 0.0
                            )
                            for k in T.unroll(3):
                                axes[side, i, k] = 0
                                for h in T.unroll(3):
                                    axes[side, i, k] += R[i, h] * U[h, k]
                    d = T.alloc_local((3,), "float32")
                    for i in T.unroll(3):
                        d[i] = point[1, i] - point[0, i]
                    for row in T.unroll(12):
                        C[row], g[row] = 0, 0
                        for a in T.unroll(12):
                            J[row, a] = 0
                    kind = self.data.ids[joint, 2]
                    for i in T.unroll(3):
                        j, k = (i + 1) % 3, (i + 2) % 3
                        if kind != 2:
                            C[i] = d[i]
                            J[i, i], J[i, 6 + i] = -1, 1
                            J[i, 3 + j], J[i, 3 + k] = -lever[0, k], lever[0, j]
                            J[i, 9 + j], J[i, 9 + k] = lever[1, k], -lever[1, j]
                        if kind == 0 or kind == 2 or (kind == 1 and i == 2):
                            for a in T.unroll(3):
                                b, c = (a + 1) % 3, (a + 2) % 3
                                row = 3 + 3 * i + a
                                ell = self.data.params[w, joint, 0]
                                C[row] = ell * (axes[1, a, i] - axes[0, a, i])
                                J[row, 3 + b], J[row, 3 + c] = (
                                    -ell * axes[0, c, i],
                                    ell * axes[0, b, i],
                                )
                                J[row, 9 + b], J[row, 9 + c] = (
                                    ell * axes[1, c, i],
                                    -ell * axes[1, b, i],
                                )
                    q[0] = 0
                    valid[0] = 1
                    if kind == 2:
                        for axis in T.unroll(3):
                            value = T.alloc_var("float32", init=0)
                            for i in T.unroll(3):
                                value += axes[0, i, axis] * d[i]
                                j, k = (i + 1) % 3, (i + 2) % 3
                                parent_rot = (
                                    axes[0, j, axis] * d[k]
                                    - axes[0, k, axis] * d[j]
                                    - (
                                        lever[0, j] * axes[0, k, axis]
                                        - lever[0, k] * axes[0, j, axis]
                                    )
                                )
                                child_rot = (
                                    lever[1, j] * axes[0, k, axis]
                                    - lever[1, k] * axes[0, j, axis]
                                )
                                if axis < 2:
                                    J[axis, i], J[axis, 6 + i] = (
                                        -axes[0, i, axis],
                                        axes[0, i, axis],
                                    )
                                    J[axis, 3 + i], J[axis, 9 + i] = (
                                        parent_rot,
                                        child_rot,
                                    )
                                else:
                                    g[i], g[6 + i] = -axes[0, i, axis], axes[0, i, axis]
                                    g[3 + i], g[9 + i] = parent_rot, child_rot
                            if axis < 2:
                                C[axis] = value
                            else:
                                q[0] = value
                    elif kind == 1:
                        x = T.alloc_var("float32", init=0)
                        y = T.alloc_var("float32", init=0)
                        for i in T.unroll(3):
                            x += axes[0, i, 0] * axes[1, i, 0]
                            y += axes[0, i, 1] * axes[1, i, 0]
                        square = x * x + y * y
                        if square < 1e-10:
                            valid[0] = 0
                        q[0] = T.atan2(y, x)
                        for i in T.unroll(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            gradient = (
                                x
                                * (
                                    axes[1, j, 0] * axes[0, k, 1]
                                    - axes[1, k, 0] * axes[0, j, 1]
                                )
                                - y
                                * (
                                    axes[1, j, 0] * axes[0, k, 0]
                                    - axes[1, k, 0] * axes[0, j, 0]
                                )
                            ) / T.max(square, 1e-10)
                            g[3 + i], g[9 + i] = -gradient, gradient
                dt = self.integration.scalars[w, self.integration.integers[0, Field.dt]]
                angle = T.alloc_var("float32", init=q[0])
                if (
                    mode != JointPhase.INITIALIZE.value
                    and (self.data.ids)[joint, 2] == 1
                ):
                    reference = (self.data.values)[
                        w, joint, 0 if mode in (JointPhase.BEGIN.value, JointPhase.BEGIN_CONTINUE.value) else 1
                    ]
                    delta = angle - reference
                    angle = reference + T.atan2(sine(delta), cosine(delta))
                if valid[0] == 0:
                    T.atomic_add(diagnostic[w, 0], 1)
                if mode == JointPhase.INITIALIZE.value:
                    (self.data.values)[w, joint, 0] = angle
                    (self.data.values)[w, joint, 1] = angle
                    (self.data.values)[w, joint, 2] = 0.0
                    for r in T.unroll(12):
                        (self.data.error)[w, joint, r] = C[r]
                elif mode in (JointPhase.BEGIN.value, JointPhase.BEGIN_CONTINUE.value):
                    (self.data.values)[w, joint, 1] = (self.data.values)[w, joint, 0]
                    if mode == JointPhase.BEGIN.value:
                        for r in T.unroll(12):
                            (self.data.multiplier)[w, joint, r] *= (self.data.params)[
                                w, joint, 2
                            ]
                elif mode == JointPhase.PREPARE.value:
                    for r in T.unroll(12):
                        weights[r] = (self.data.params)[w, joint, 1]
                        forces[r] = (
                            -(self.data.multiplier)[w, joint, r]
                            - (self.data.params)[w, joint, 1] * C[r]
                        )
                    kp, kd = (
                        (self.data.control)[w, joint, 3],
                        (self.data.control)[w, joint, 4],
                    )
                    weights[12] = kp + kd / dt
                    forces[12] = (
                        (self.data.control)[w, joint, 2]
                        - kp * (angle - (self.data.control)[w, joint, 0])
                        - kd
                        * (
                            (angle - (self.data.values)[w, joint, 1]) / dt
                            - (self.data.control)[w, joint, 1]
                        )
                    )
                    for a in T.unroll(columns):
                        rows[12, a] = g[a]
                    for r in T.unroll(13):
                        (self.data.response)[w, joint, r] = forces[r]
                elif mode == JointPhase.DUAL.value:
                    if (
                        self.integration.status[w, 2] == 0
                        and diagnostic[w, 0] == 0
                        and diagnostic[w, 1] == 0
                        and diagnostic[w, 2] == 0
                    ):
                        for r in T.unroll(12):
                            (self.data.multiplier)[w, joint, r] += (self.data.params)[
                                w, joint, 1
                            ] * C[r]
                elif mode == JointPhase.COMMIT.value:
                    if self.integration.status[w, 2] == 0:
                        (self.data.values)[w, joint, 0] = angle
                        (self.data.values)[w, joint, 2] = (
                            angle - (self.data.values)[w, joint, 1]
                        ) / dt
                        for r in T.unroll(12):
                            (self.data.error)[w, joint, r] = C[r]
            if mode == JointPhase.PREPARE.value:
                T.sync_threads()
                for work in T.Parallel(3 * body_dofs * body_dofs + columns):
                    value = T.alloc_var("float32", init=0)
                    if work < 2 * body_dofs * body_dofs:
                        side = work // (body_dofs * body_dofs)
                        a, b = (
                            work % (body_dofs * body_dofs) // body_dofs,
                            work % body_dofs,
                        )
                        if a <= b:
                            for r in T.serial(13):
                                value += (
                                    weights[r]
                                    * rows[r, body_dofs * side + a]
                                    * rows[r, body_dofs * side + b]
                                )
                            (self.data.partial)[
                                w,
                                2 * joint + side,
                                body_dofs + sym_index(a, b, body_dofs),
                            ] = value
                    elif work < 3 * body_dofs * body_dofs:
                        at = work - 2 * body_dofs * body_dofs
                        a, b = at // body_dofs, at % body_dofs
                        side = T.int32(
                            (self.data.ids)[joint, 0] > (self.data.ids)[joint, 1]
                        )
                        for r in T.serial(13):
                            value += (
                                rows[r, body_dofs * side + a]
                                * weights[r]
                                * rows[r, body_dofs * (1 - side) + b]
                            )
                        (self.data.cross)[w, joint, a, b] = value
                    else:
                        dof = work - 3 * body_dofs * body_dofs
                        for r in T.serial(13):
                            value += rows[r, dof] * forces[r]
                        (self.data.partial)[
                            w, 2 * joint + dof // body_dofs, dof % body_dofs
                        ] = value


globals().update(export_methods(JointAlgo))
