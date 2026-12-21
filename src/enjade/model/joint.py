"""Joint GPU constraint operators."""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import cuda.bindings.driver as cuda

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from enjade.aot.declarations import kernel_exports, tensor_arguments, variants
from enjade.common.fields import Field
from enjade.common.math import sym_index
from enjade.common.views import leading_slice, local_arrays
from enjade.model.body_math import inverse_frame, quaternion_matrix
from enjade.model.data import JointPhase

if TYPE_CHECKING:
    from enjade.model.joint_state import JointData as JointData


# Preserve the runtime re-export without pulling host state into AOT dependencies.
def __getattr__(name):
    if name != "JointData":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from enjade.model.joint_state import JointData

    globals()[name] = JointData
    return JointData


@cute.jit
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
    point = cute.make_rmem_tensor(cute.make_ordered_layout((2, 3), order=(1, 0)), cutlass.Float32)
    axes, local_axes = local_arrays(2, (2, 3, 3))
    inverse = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
    d, relative = local_arrays(2)
    for side in cutlass.range_constexpr(2):
        q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        U = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
        for i in cutlass.range_constexpr(4):
            q[i] = frames[side, 3 + i]
        quaternion_matrix(q, U)
        for i in cutlass.range_constexpr(3):
            point[side, i] = states[side, i]
            for j in cutlass.range_constexpr(3):
                point[side, i] += states[side, 3 + 3 * j + i] * frames[side, j]
                axes[side, i, j] = 0.0
                local_axes[side, i, j] = U[i, j]
                for k in cutlass.range_constexpr(3):
                    axes[side, i, j] += states[side, 3 + 3 * k + i] * U[k, j]
    inverse_frame(leading_slice(axes, 0), inverse, valid)
    for i in cutlass.range_constexpr(3):
        d[i] = point[1, i] - point[0, i]
    for i in cutlass.range_constexpr(3):
        relative[i] = 0.0
        for j in cutlass.range_constexpr(3):
            source = d[j]
            if kind == 1:
                source = axes[1, j, 0]
            relative[i] += inverse[i, j] * source
    for row in cutlass.range_constexpr(12):
        residual[row] = 0.0
    for i in cutlass.range_constexpr(3):
        if kind != 2:
            residual[i] = d[i]
        elif i < 2:
            residual[i] = relative[i]
        for j in cutlass.range_constexpr(3):
            if kind == 0 or kind == 2 or (kind == 1 and j == 2):
                residual[3 + 3 * j + i] = length * (axes[1, i, j] - axes[0, i, j])
    square = relative[0] * relative[0] + relative[1] * relative[1]
    coordinate[0] = 0.0
    if kind == 1:
        coordinate[0] = cute.math.atan2(relative[1], relative[0])
    elif kind == 2:
        coordinate[0] = relative[2]
    if kind == 1 and square < 1e-12:
        valid[0] = 0
    if derivatives:
        for a in cutlass.range(24):
            side, component = a // 12, a % 12
            part, axis = component // 3, component % 3
            weight = cutlass.Float32(1.0)
            if part != 0:
                weight = frames[side, max(0, part - 1)]
            sign = cutlass.Float32(1.0)
            if side == 0:
                sign = -1.0
            change = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for i in cutlass.range_constexpr(3):
                rhs = cutlass.Float32(0.0)
                if kind == 1:
                    if side == 1 and part > 0:
                        rhs = local_axes[side, part - 1, 0]
                else:
                    rhs = sign * weight
                if side == 0 and part > 0:
                    for j in cutlass.range_constexpr(3):
                        rhs -= local_axes[0, part - 1, j] * relative[j]
                change[i] = inverse[i, axis] * rhs
            for row in cutlass.range_constexpr(12):
                jacobian[row, a] = 0.0
            for i in cutlass.range_constexpr(3):
                if kind != 2:
                    jacobian[i, a] = sign * weight * cutlass.Float32(i == axis)
                elif i < 2:
                    jacobian[i, a] = change[i]
                for j in cutlass.range_constexpr(3):
                    if (kind == 0 or kind == 2 or (kind == 1 and j == 2)) and part > 0:
                        jacobian[3 + 3 * j + i, a] = (
                            length
                            * sign
                            * cutlass.Float32(i == axis)
                            * local_axes[side, part - 1, j]
                        )
            drive[a] = 0.0
            if kind == 1:
                drive[a] = (relative[0] * change[1] - relative[1] * change[0]) / max(square, 1e-12)
            elif kind == 2:
                drive[a] = change[2]


@cute.kernel
def _initialize_6d(pose: cute.Tensor, frames: cute.Tensor, error: cute.Tensor, ids: cute.Tensor, values: cute.Tensor):
    _block, world = cute.arch.block_idx()[0:2]
    for _lane in cutlass.range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        joint = _block * 32 + _lane
        if joint < cute.size(ids, mode=[0]):
            axes = cute.make_rmem_tensor(cute.make_ordered_layout((2, 3, 3), order=(2, 1, 0)), cutlass.Float32)
            points = cute.make_rmem_tensor(cute.make_ordered_layout((2, 3), order=(1, 0)), cutlass.Float32)
            for side in cutlass.range_constexpr(2):
                body = cutlass.Int32(cutlass.Int32(ids[joint, side]))
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                r, u = local_arrays(2, (3, 3), cutlass.Float32)
                for k in cutlass.range_constexpr(4):
                    q[k] = (pose[world, max(body, 0), k + 3] if body >= 0
                            else cutlass.Float32(k == 0))
                quaternion_matrix(q, r)
                for k in cutlass.range_constexpr(4):
                    q[k] = frames[world, joint, side, k + 3]
                quaternion_matrix(q, u)
                for i in cutlass.range_constexpr(3):
                    value = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(3):
                        value += r[i, k] * frames[world, joint, side, k]
                    points[side, i] = value + (pose[world, max(body, 0), i]
                                               if body >= 0 else cutlass.Float32(0))
                    for k in cutlass.range_constexpr(3):
                        axes[side, i, k] = 0.0
                        for h in cutlass.range_constexpr(3):
                            axes[side, i, k] += r[i, h] * u[h, k]
            coordinate = cutlass.Float32(0)
            if cutlass.Int32(cutlass.Int32(ids[joint, 2])) == 1:
                x = cutlass.Float32(0)
                y = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    x += axes[0, i, 0] * axes[1, i, 0]
                    y += axes[0, i, 1] * axes[1, i, 0]
                if x * x + y * y < 1e-10:
                    cute.arch.atomic_or(error.iterator, cutlass.Int32(1))
                coordinate = cute.math.atan2(y, x)
            elif cutlass.Int32(cutlass.Int32(ids[joint, 2])) == 2:
                for i in cutlass.range_constexpr(3):
                    coordinate += axes[0, i, 2] * (points[1, i] - points[0, i])
            values[world, joint, 0] = cutlass.Float32(coordinate)
            values[world, joint, 1] = cutlass.Float32(coordinate)
            values[world, joint, 2] = 0.0


@variants(())
@cute.jit
def initialize_6d(
    pose: cute.Tensor,
    frames: cute.Tensor,
    error: cute.Tensor,
    ids: cute.Tensor,
    values: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(ids, mode=[0]) > 0 and cute.size(pose, mode=[0]) > 0:
        _initialize_6d(pose, frames, error, ids, values).launch(grid=[cute.ceil_div(cute.size(ids, mode=[0]), 32), cute.size(pose, mode=[0]), 1], block=[32, 1, 1], stream=stream)

@cute.kernel
def _joint_state(column: cutlass.Constexpr, public: Optional[cute.Tensor], mode: cutlass.Constexpr, body_dofs: cutlass.Constexpr, pose: cute.Tensor, diagnostic: cute.Tensor, ids: cute.Tensor, joint_frames: cute.Tensor, params: cute.Tensor, values: cute.Tensor, integers: cute.Tensor, scalars: cute.Tensor, status: cute.Tensor, error: cute.Tensor, multiplier: cute.Tensor, control: cute.Tensor, response: cute.Tensor, partial: cute.Tensor, cross: cute.Tensor):
    columns = 2 * body_dofs
    joint, w = cute.arch.block_idx()[0:2]
    thread = cute.arch.thread_idx()[0]
    smem = SmemAllocator()
    rows = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((13, columns), order=(1, 0)))
    weights = smem.allocate_tensor(cutlass.Float32, cute.make_layout((13,)))
    forces = smem.allocate_tensor(cutlass.Float32, cute.make_layout((13,)))
    if thread == 0:
        C = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
        if cutlass.const_expr(mode == JointPhase.PREPARE.value):
            J = rows
        else:
            J = cute.make_rmem_tensor(cute.make_ordered_layout((12, columns), order=(1, 0)), cutlass.Float32)
        q = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        g = cute.make_rmem_tensor(cute.make_layout((columns,)), cutlass.Float32)
        valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        if cutlass.const_expr(body_dofs == 12):
            poses = cute.make_rmem_tensor(cute.make_ordered_layout((2, 12), order=(1, 0)), cutlass.Float32)
            frames = cute.make_rmem_tensor(cute.make_ordered_layout((2, 7), order=(1, 0)), cutlass.Float32)
            for side in cutlass.range_constexpr(2):
                body = cutlass.Int32(ids[joint, side])
                for a in cutlass.range_constexpr(12):
                    poses[side, a] = (cutlass.Float32(pose[w, max(0, body), a]) if body >= 0
                                      else cutlass.Float32(a >= 3 and (a - 3) // 3 == a % 3))
                for a in cutlass.range_constexpr(7):
                    frames[side, a] = joint_frames[w, joint, side, a]
            affine_joint_geometry(
                poses,
                frames,
                cutlass.Int32(ids[joint, 2]),
                cutlass.Float32(params[w, joint, 0]),
                C,
                J,
                q,
                g,
                valid,
            )
        else:
            point, lever = local_arrays(2, (2, 3))
            axes = cute.make_rmem_tensor(cute.make_ordered_layout((2, 3, 3), order=(2, 1, 0)), cutlass.Float32)
            for side in cutlass.range_constexpr(2):
                body = cutlass.Int32(cutlass.Int32(ids[joint, side]))
                quat = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                R, U = local_arrays(2, (3, 3))
                for i in cutlass.range_constexpr(4):
                    quat[i] = (cutlass.Float32(pose[w, max(body, 0), 3 + i]) if body >= 0
                               else cutlass.Float32(i == 0))
                quaternion_matrix(quat, R)
                for i in cutlass.range_constexpr(4):
                    quat[i] = cutlass.Float32(joint_frames[w, joint, side, 3 + i])
                quaternion_matrix(quat, U)
                for i in cutlass.range_constexpr(3):
                    lever[side, i] = 0.0
                    for k in cutlass.range_constexpr(3):
                        lever[side, i] += (
                            R[i, k] * cutlass.Float32(joint_frames[w, joint, side, k])
                        )
                    point[side, i] = lever[side, i]
                    if body >= 0:
                        point[side, i] += cutlass.Float32(pose[w, body, i])
                    for k in cutlass.range_constexpr(3):
                        axes[side, i, k] = 0.0
                        for h in cutlass.range_constexpr(3):
                            axes[side, i, k] += R[i, h] * U[h, k]
            d = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            for i in cutlass.range_constexpr(3):
                d[i] = point[1, i] - point[0, i]
            for row in cutlass.range_constexpr(12):
                C[row], g[row] = 0.0, 0.0
                for a in cutlass.range_constexpr(12):
                    J[row, a] = 0.0
            kind = cutlass.Int32(cutlass.Int32(ids[joint, 2]))
            for i in cutlass.range_constexpr(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                if kind != 2:
                    C[i] = d[i]
                    J[i, i], J[i, 6 + i] = -1.0, 1.0
                    J[i, 3 + j], J[i, 3 + k] = -lever[0, k], lever[0, j]
                    J[i, 9 + j], J[i, 9 + k] = lever[1, k], -lever[1, j]
                if kind == 0 or kind == 2 or (kind == 1 and i == 2):
                    for a in cutlass.range_constexpr(3):
                        b, c = (a + 1) % 3, (a + 2) % 3
                        row = 3 + 3 * i + a
                        ell = cutlass.Float32(cutlass.Float32(params[w, joint, 0]))
                        C[row] = ell * (axes[1, a, i] - axes[0, a, i])
                        J[row, 3 + b], J[row, 3 + c] = (
                            -ell * axes[0, c, i],
                            ell * axes[0, b, i],
                        )
                        J[row, 9 + b], J[row, 9 + c] = (
                            ell * axes[1, c, i],
                            -ell * axes[1, b, i],
                        )
            q[0] = 0.0
            valid[0] = 1
            if kind == 2:
                for axis in cutlass.range_constexpr(3):
                    value = cutlass.Float32(0)
                    for i in cutlass.range_constexpr(3):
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
                x = cutlass.Float32(0)
                y = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    x += axes[0, i, 0] * axes[1, i, 0]
                    y += axes[0, i, 1] * axes[1, i, 0]
                square = x * x + y * y
                if square < 1e-10:
                    valid[0] = 0
                q[0] = cute.math.atan2(y, x)
                for i in cutlass.range_constexpr(3):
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
                    ) / max(square, 1e-10)
                    g[3 + i], g[9 + i] = -gradient, gradient
        dt = cutlass.Float32(scalars[w, cutlass.Int32(integers[0, Field.dt])])
        angle = cutlass.Float32(q[0])
        if (
            mode != JointPhase.INITIALIZE.value
            and cutlass.Int32(ids[joint, 2]) == 1
        ):
            reference_index = 1
            if cutlass.const_expr(mode == JointPhase.BEGIN.value):
                reference_index = 0
            reference = values[w, joint, reference_index]
            delta = angle - reference
            angle = reference + cute.math.atan2(cute.math.sin(delta), cute.math.cos(delta))
        if valid[0] == 0:
            cute.arch.atomic_add(diagnostic.iterator + w * cute.get(diagnostic.stride, mode=[0]), 1)
        if cutlass.const_expr(mode == JointPhase.INITIALIZE.value):
            values[w, joint, 0] = angle
            values[w, joint, 1] = angle
            values[w, joint, 2] = 0.0
            for r in cutlass.range_constexpr(12):
                error[w, joint, r] = C[r]
        elif cutlass.const_expr(mode == JointPhase.BEGIN.value):
            values[w, joint, 1] = cutlass.Float32(values[w, joint, 0])
            for r in cutlass.range_constexpr(12):
                multiplier[w, joint, r] = cutlass.Float32(multiplier[w, joint, r]) * cutlass.Float32(params[w, joint, 2])
        elif cutlass.const_expr(mode == JointPhase.PREPARE.value):
            for r in cutlass.range_constexpr(12):
                weights[r] = cutlass.Float32(params[w, joint, 1])
                forces[r] = (
                    -cutlass.Float32(multiplier[w, joint, r])
                    - cutlass.Float32(params[w, joint, 1]) * C[r]
                )
            kp, kd = (
                cutlass.Float32(control[w, joint, 3]),
                cutlass.Float32(control[w, joint, 4]),
            )
            weights[12] = kp + kd / dt
            target = cutlass.Float32(control[w, joint, 0])
            effort = cutlass.Float32(control[w, joint, 2])
            if cutlass.const_expr(column == 0):
                target = cutlass.Float32(public[2, w, joint])
            if cutlass.const_expr(column == 2):
                effort = cutlass.Float32(public[2, w, joint])
            forces[12] = (
                effort
                - kp * (angle - target)
                - kd
                * (
                    (angle - cutlass.Float32(values[w, joint, 1])) / dt
                    - cutlass.Float32(control[w, joint, 1])
                )
            )
            for a in cutlass.range_constexpr(columns):
                rows[12, a] = g[a]
            for r in cutlass.range_constexpr(13):
                response[w, joint, r] = forces[r]
        elif cutlass.const_expr(mode == JointPhase.DUAL.value):
            if (
                cutlass.Int32(status[w, 2]) == 0
                and diagnostic[w, 0] == 0
                and diagnostic[w, 1] == 0
                and diagnostic[w, 2] == 0
            ):
                for r in cutlass.range_constexpr(12):
                    multiplier[w, joint, r] += params[
                        w, joint, 1
                    ] * C[r]
        elif cutlass.const_expr(mode == JointPhase.COMMIT.value):
            if cutlass.Int32(status[w, 2]) == 0:
                values[w, joint, 0] = angle
                speed = (
                    angle - cutlass.Float32(values[w, joint, 1])
                ) / dt
                values[w, joint, 2] = speed
                if cutlass.const_expr(column >= 0):
                    public[0, w, joint] = angle
                    public[1, w, joint] = speed
                    control[w, joint, column] = public[2, w, joint]
                for r in cutlass.range_constexpr(12):
                    error[w, joint, r] = C[r]
    if cutlass.const_expr(mode == JointPhase.PREPARE.value):
        cute.arch.sync_threads()
        for work in cutlass.range(cute.arch.thread_idx()[0], 3 * body_dofs * body_dofs + columns, cute.arch.block_dim()[0]):
            value = cutlass.Float32(0)
            if work < 2 * body_dofs * body_dofs:
                side = work // (body_dofs * body_dofs)
                a, b = (
                    work % (body_dofs * body_dofs) // body_dofs,
                    work % body_dofs,
                )
                if a <= b:
                    for r in cutlass.range(13):
                        value += (
                            weights[r]
                            * rows[r, body_dofs * side + a]
                            * rows[r, body_dofs * side + b]
                        )
                    partial[
                        w,
                        2 * joint + side,
                        body_dofs + sym_index(a, b, body_dofs),
                    ] = value
            elif work < 3 * body_dofs * body_dofs:
                at = work - 2 * body_dofs * body_dofs
                a, b = at // body_dofs, at % body_dofs
                side = cutlass.Int32(
                    cutlass.Int32(ids[joint, 0]) > cutlass.Int32(ids[joint, 1])
                )
                for r in cutlass.range(13):
                    value += (
                        rows[r, body_dofs * side + a]
                        * weights[r]
                        * rows[r, body_dofs * (1 - side) + b]
                    )
                cross[w, joint, a, b] = value
            else:
                dof = work - 3 * body_dofs * body_dofs
                for r in cutlass.range(13):
                    value += rows[r, dof] * forces[r]
                partial[
                    w, 2 * joint + dof // body_dofs, dof % body_dofs
                ] = value


@variants((0, 12), (1, 6), (1, 12), (2, 6), (2, 12), (3, 6), (3, 12), (4, 6), (4, 12))
@cute.jit
def joint_state(
    mode: cutlass.Constexpr,
    body_dofs: cutlass.Constexpr,
    pose: cute.Tensor,
    diagnostic: cute.Tensor,
    ids: cute.Tensor,
    joint_frames: cute.Tensor,
    params: cute.Tensor,
    values: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    status: cute.Tensor,
    error: cute.Tensor,
    multiplier: cute.Tensor,
    control: cute.Tensor,
    response: cute.Tensor,
    partial: cute.Tensor,
    cross: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(ids, mode=[0]) > 0 and cute.size(pose, mode=[0]) > 0:
        _joint_state(-1, None, mode, body_dofs, pose, diagnostic, ids, joint_frames, params, values, integers, scalars, status, error, multiplier, control, response, partial, cross).launch(grid=[cute.size(ids, mode=[0]), cute.size(pose, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@variants(*[(col, phase, dofs) for col in (0, 2) for phase in (2, 4) for dofs in (6, 12)])
@cute.jit
def joint_state_io(
    column: cutlass.Constexpr,
    mode: cutlass.Constexpr,
    body_dofs: cutlass.Constexpr,
    pose: cute.Tensor,
    diagnostic: cute.Tensor,
    ids: cute.Tensor,
    joint_frames: cute.Tensor,
    params: cute.Tensor,
    values: cute.Tensor,
    integers: cute.Tensor,
    scalars: cute.Tensor,
    status: cute.Tensor,
    error: cute.Tensor,
    multiplier: cute.Tensor,
    control: cute.Tensor,
    response: cute.Tensor,
    partial: cute.Tensor,
    cross: cute.Tensor,
    public: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(ids, mode=[0]) > 0 and cute.size(pose, mode=[0]) > 0:
        _joint_state(column, public, mode, body_dofs, pose, diagnostic, ids, joint_frames, params, values, integers, scalars, status, error, multiplier, control, response, partial, cross).launch(grid=[cute.size(ids, mode=[0]), cute.size(pose, mode=[0]), 1], block=[128, 1, 1], stream=stream)

def aot_exports():
    return kernel_exports("model_joint", initialize_6d, joint_state, joint_state_io)


def aot_arguments(function, choices):
    integers = {"diagnostic", "ids", "integers", "status"}
    ranks = {
        "initialize_6d": {'pose': 3, 'frames': 4, 'error': 1, 'ids': 2, 'values': 3},
        "joint_state": {'pose': 3, 'diagnostic': 2, 'ids': 2, 'joint_frames': 4, 'params': 3, 'values': 3, 'integers': 2, 'scalars': 2, 'status': 2, 'error': 3, 'multiplier': 3, 'control': 3, 'response': 3, 'partial': 3, 'cross': 4},
    }

    ranks["joint_state_io"] = dict(ranks["joint_state"], public=3)

    def layout(name):
        return ranks[function.__name__][name], "i" if name in integers or (function is initialize_6d and name == "error") else "f"

    return tensor_arguments(function, choices, layout)
