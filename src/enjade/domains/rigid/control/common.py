"""Joint interpolation and kinematic frame composition."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.views.common import local_arrays
from enjade.core.layout.body_math.common import (
    inverse_frame,
    quaternion_matrix,
    quaternion_multiply,
)


@common_kernel
@cute.jit
def position(
    keys: GMemRead[F32],
    targets: GMemRead[F32],
    joint: int | Integer,
    time: float | Float,
    result: CuteTensorLike,
    keys_extent0: int | Integer,
) -> None:
    dtype = cutlass.Float32
    scalar = cutlass.Float32
    result[0] = targets.load((keys_extent0 - 1, joint))
    found = cutlass.Boolean(False)
    for key in cutlass.range(keys_extent0 - 1):
        if not found and time <= cutlass.Float32(keys.load(key + 1)):
            duration = cutlass.Float32(keys.load(key + 1)) - cutlass.Float32(
                keys.load(key)
            )
            a = dtype(
                min(
                    scalar(1),
                    max(scalar(0), (time - cutlass.Float32(keys.load(key))) / duration),
                )
            )
            a = a * a * (3 - 2 * a)
            result[0] = (1 - a) * targets.load((key, joint)) + a * targets.load(
                (key + 1, joint)
            )
            found = True


@common_kernel
@cute.jit
def joint_transform(
    target: GMemReadWrite[F32],
    joint_frames: GMemRead[F32],
    w: int | Integer,
    joint: int | Integer,
    parent: int | Integer,
    child: int | Integer,
    kind: int | Integer,
    angle: float | Float,
    parent_r: CuteTensorLike,
    frame_r: CuteTensorLike,
    child_r: CuteTensorLike,
    target_extent2: int | Integer,
) -> None:
    parent_q, frame_q, turn, inverse, child_q, temporary = local_arrays(
        6, (4,), cutlass.Float32
    )
    for k in cutlass.range_constexpr(4):
        parent_q[k] = cutlass.Float32(k == 0)
        if parent >= 0 and target_extent2 == 7:
            parent_q[k] = target.load((w, parent, 3 + k))
        temporary[k] = cutlass.Float32(joint_frames.load((w, joint, 0, 3 + k)))
        inverse[k] = cutlass.Float32(joint_frames.load((w, joint, 1, 3 + k))) * (
            1 if k == 0 else -1
        )
        turn[k] = cutlass.Float32(k == 0)
    quaternion_matrix(parent_q, parent_r)
    quaternion_multiply(parent_q, temporary, frame_q)
    quaternion_matrix(frame_q, frame_r)
    if kind == 1:
        turn[0], turn[3] = (cute.math.cos(angle / 2), cute.math.sin(angle / 2))
    quaternion_multiply(frame_q, turn, temporary)
    quaternion_multiply(temporary, inverse, child_q)
    norm = cute.math.sqrt(
        child_q[0] * child_q[0]
        + child_q[1] * child_q[1]
        + child_q[2] * child_q[2]
        + child_q[3] * child_q[3]
    )
    for k in cutlass.range_constexpr(4):
        child_q[k] /= norm
    quaternion_matrix(child_q, child_r)
    if target_extent2 == 12:
        if parent >= 0:
            for j in cutlass.range_constexpr(3):
                for k in cutlass.range_constexpr(3):
                    parent_r[k, j] = target.load((w, parent, 3 + 3 * j + k))
            for j in cutlass.range_constexpr(3):
                for k in cutlass.range_constexpr(3):
                    temporary[k] = frame_r[k, j]
                    inverse[k] = child_r[k, j]
                for k in cutlass.range_constexpr(3):
                    frame_r[k, j] = 0.0
                    child_r[k, j] = 0.0
                    for a in cutlass.range_constexpr(3):
                        frame_r[k, j] += parent_r[k, a] * temporary[a]
                        child_r[k, j] += parent_r[k, a] * inverse[a]
        for j in cutlass.range_constexpr(3):
            for k in cutlass.range_constexpr(3):
                target.store(child_r[k, j], (w, child, 3 + 3 * j + k))
    else:
        for k in cutlass.range_constexpr(4):
            target.store(cutlass.Float32(child_q[k]), (w, child, 3 + k))
    for k in cutlass.range_constexpr(3):
        value = cutlass.Float32(0)
        if parent >= 0:
            value = target.load((w, parent, k))
        for axis in cutlass.range_constexpr(3):
            value += parent_r[k, axis] * cutlass.Float32(
                joint_frames.load((w, joint, 0, axis))
            ) - child_r[k, axis] * cutlass.Float32(
                joint_frames.load((w, joint, 1, axis))
            )
        if kind == 2:
            value += frame_r[k, 2] * angle
        target.store(cutlass.Float32(value), (w, child, k))


@common_kernel
@cute.jit
def joint_drive(
    action_views: tuple[GMemWrite[F32], ...],
    gravity_compensation: Constexpr[bool],
    sampled: Constexpr[bool],
    body_dofs: Constexpr[int],
    committed: GMemRead[F32],
    joint_ids: GMemRead[I32],
    joint_frames: GMemRead[F32],
    joint_control: GMemWrite[F32],
    status: GMemWrite[I32],
    clock: GMemRead[I32],
    keys_views: tuple[GMemRead[F32], ...],
    targets: GMemRead[F32],
    descendants_views: tuple[GMemRead[I32], ...],
    masses_views: tuple[GMemRead[F32], ...],
    gravity_views: tuple[GMemRead[F32], ...],
    update_velocity: Boolean,
    dt: Float32,
    targets_extent0: int | Integer,
    committed_extent1: int | Integer,
    keys_extent0: int | Integer,
    recorded: Constexpr[bool],
) -> None:
    affine = body_dofs == 12
    scalar = cutlass.Float32
    joint = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    key_count = targets_extent0
    for _ in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        valid = cutlass.Boolean(True)
        if cutlass.const_expr(sampled):
            valid = cutlass.Int32(clock.load(1)) + 1 < key_count
        else:
            for key in cutlass.range(key_count):
                if not cute.math.isfinite(
                    cutlass.Float32(keys_views[0].load(key))
                ) or not cute.math.isfinite(targets.load((key, joint))):
                    valid = False
                if key > 0:
                    keys_active = cutlass.Float32(
                        keys_views[0].load(key)
                    ) <= cutlass.Float32(keys_views[0].load(key - 1))
                    if keys_active:
                        valid = False
        if cutlass.const_expr(gravity_compensation):
            valid = (
                valid
                and cutlass.Int32(descendants_views[0].load((joint, committed_extent1)))
                >= 0
            )
        if not valid:
            status.store(cutlass.Int32(2), w)
        else:
            time = scalar(cutlass.Int32(clock.load(1)) + 1) * dt
            previous = scalar(cutlass.Int32(clock.load(1))) * dt
            target, old_target = local_arrays(2, (1,), cutlass.Float32)
            if cutlass.const_expr(sampled):
                target[0] = targets.load((cutlass.Int32(clock.load(1)) + 1, joint))
                old_target[0] = targets.load((cutlass.Int32(clock.load(1)), joint))
            else:
                position(keys_views[0], targets, joint, time, target, keys_extent0)
                position(
                    keys_views[0], targets, joint, previous, old_target, keys_extent0
                )
            joint_control.store(cutlass.Float32(target[0]), (w, joint, 0))
            if cutlass.const_expr(recorded):
                action_views[0].store(cutlass.Float32(target[0]), (w, joint))
            if update_velocity:
                joint_control.store(
                    cutlass.Float32((target[0] - old_target[0]) / dt), (w, joint, 1)
                )
            if cutlass.const_expr(gravity_compensation):
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                R, U = local_arrays(2, (3, 3), cutlass.Float32)
                parent = cutlass.Int32(joint_ids.load((joint, 0)))
                if affine:
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            R[i, j] = (
                                committed.load((w, max(parent, 0), 3 + 3 * j + i))
                                if parent >= 0
                                else cutlass.Float32(i == j)
                            )
                else:
                    for k in cutlass.range_constexpr(4):
                        q[k] = (
                            scalar(committed.load((w, max(parent, 0), 3 + k)))
                            if parent >= 0
                            else scalar(k == 0)
                        )
                    quaternion_matrix(q, R)
                for k in cutlass.range_constexpr(4):
                    q[k] = scalar(joint_frames.load((w, joint, 0, 3 + k)))
                quaternion_matrix(q, U)
                axis, origin, force, torque = local_arrays(4, (3,), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    axis[k] = scalar(0)
                    origin[k] = (
                        scalar(committed.load((w, max(parent, 0), k)))
                        if parent >= 0
                        else scalar(0)
                    )
                    force[k], torque[k] = (scalar(0), scalar(0))
                    for a in cutlass.range_constexpr(3):
                        axis[k] += R[k, a] * U[a, 2]
                        origin[k] += R[k, a] * scalar(
                            joint_frames.load((w, joint, 0, a))
                        )
                affine_work = cutlass.Float32(0.0)
                frame, inverse = local_arrays(2, (3, 3))
                if affine:
                    frame_valid = cute.make_rmem_tensor(
                        cute.make_layout((1,)), cutlass.Int32
                    )
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            frame[i, j] = 0.0
                            for k in cutlass.range_constexpr(3):
                                frame[i, j] += R[i, k] * U[k, j]
                    inverse_frame(frame, inverse, frame_valid)
                    if frame_valid[0] == 0:
                        status.store(cutlass.Int32(32), w)
                for row in cutlass.range(
                    cutlass.Int32(descendants_views[0].load((joint, committed_extent1)))
                ):
                    body = cutlass.Int32(descendants_views[0].load((joint, row)))
                    f, r = local_arrays(2, (3,), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        f[k] = cutlass.Float32(
                            masses_views[0].load((w, body))
                        ) * cutlass.Float32(gravity_views[0].load((w, k)))
                        r[k] = scalar(committed.load((w, body, k))) - origin[k]
                        force[k] += f[k]
                    for k in cutlass.range_constexpr(3):
                        torque[k] += (
                            r[(k + 1) % 3] * f[(k + 2) % 3]
                            - r[(k + 2) % 3] * f[(k + 1) % 3]
                        )
                    if affine:
                        material = cute.make_rmem_tensor(
                            cute.make_layout((3,)), cutlass.Float32
                        )
                        for i in cutlass.range_constexpr(3):
                            material[i] = 0.0
                            for k in cutlass.range_constexpr(3):
                                material[i] += inverse[i, k] * r[k]
                        for i in cutlass.range_constexpr(3):
                            speed = (
                                frame[i, 2]
                                if joint_ids.load((joint, 2)) == 2
                                else frame[i, 1] * material[0]
                                - frame[i, 0] * material[1]
                            )
                            affine_work -= f[i] * speed
                effort = scalar(0)
                for k in cutlass.range_constexpr(3):
                    effort -= axis[k] * (
                        force[k]
                        if cutlass.Int32(joint_ids.load((joint, 2))) == 2
                        else torque[k]
                    )
                joint_control.store(
                    affine_work if affine else cutlass.Float32(effort), (w, joint, 2)
                )
