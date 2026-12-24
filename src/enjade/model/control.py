"""Joint keyframe inputs and bindings for device-owned control."""

from __future__ import annotations

from typing import Optional

import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda

from enjade.aot.declarations import batched_kernel, variants
from enjade.common.views import local_arrays
from enjade.model.body_math import inverse_frame, pose_matrix, quaternion_matrix, quaternion_multiply


@cute.jit
def _position(keys: cute.Tensor, targets: cute.Tensor, joint, time, result):
    dtype = result.element_type
    scalar = cutlass.Float32
    result[0] = targets[cute.size(keys, mode=[0]) - 1, joint]
    found = cutlass.Boolean(False)
    for key in range(cute.size(keys, mode=[0]) - 1):
        if not found and time <= cutlass.Float32(keys[key + 1]):
            duration = cutlass.Float32(keys[key + 1]) - cutlass.Float32(keys[key])
            a = dtype(min(
                    scalar(1),
                    max(scalar(0), (time - cutlass.Float32(keys[key])) / duration),
                ),
            )
            a = a * a * (3 - 2 * a)
            result[0] = (1 - a) * targets[key, joint] + a * targets[
                key + 1, joint
            ]
            found = True


@cute.kernel
def _build_descendants(joint_ids: cute.Tensor, scratch: cute.Tensor, descendants: cute.Tensor):
    joint = cute.arch.block_idx()[0]
    bodies = cute.size(scratch, mode=[1])
    joints = cute.size(joint_ids, mode=[0])
    for lane in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        scratch[joint, 0] = joint_ids[joint, 1]
        pending = cutlass.Int32(1)
        visited = cutlass.Int32(0)
        valid = cutlass.Boolean(True)
        while pending > 0 and visited < bodies and valid:
            pending -= 1
            body = cutlass.Int32(scratch[joint, pending])
            descendants[joint, visited] = body
            visited += 1
            for child in range(joints):
                if joint_ids[child, 0] == body:
                    if pending < bodies:
                        scratch[joint, pending] = joint_ids[child, 1]
                        pending += 1
                    else:
                        valid = False
        descendants[joint, bodies] = visited if valid and pending == 0 else -1


@cute.kernel
def _joint_drive(action: Optional[cute.Tensor], gravity_compensation: cutlass.Constexpr, sampled: cutlass.Constexpr, body_dofs: cutlass.Constexpr, committed: cute.Tensor, joint_ids: cute.Tensor, joint_frames: cute.Tensor, joint_control: cute.Tensor, status: cute.Tensor, clock: cute.Tensor, keys: Optional[cute.Tensor], targets: cute.Tensor, descendants: Optional[cute.Tensor], masses: Optional[cute.Tensor], gravity: Optional[cute.Tensor], update_velocity: cutlass.Boolean, dt: cutlass.Float32):
    affine = body_dofs == 12
    scalar = cutlass.Float32
    joint = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    key_count = cute.size(targets, mode=[0])
    for lane in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        valid = cutlass.Boolean(True)
        if cutlass.const_expr(sampled):
            valid = cutlass.Int32(clock[1]) + 1 < key_count
        else:
            assert keys is not None
            for key in range(key_count):
                if not cute.math.isfinite(cutlass.Float32(keys[key])) or not cute.math.isfinite(
                    targets[key, joint]
                ):
                    valid = False
                if key > 0:
                    if cutlass.Float32(keys[key]) <= cutlass.Float32(keys[key - 1]):
                        valid = False
        if cutlass.const_expr(gravity_compensation):
            assert descendants is not None and masses is not None and gravity is not None
            if cutlass.Int32(descendants[joint, cute.size(committed, mode=[1])]) < 0:
                valid = False
        if not valid:
            cute.arch.atomic_or(status.iterator + w * cute.get(status.stride, mode=[0]) + 2 * cute.get(status.stride, mode=[1]), cutlass.Int32(2))
        else:
            time = scalar(cutlass.Int32(clock[1]) + 1) * dt
            previous = scalar(cutlass.Int32(clock[1])) * dt
            target, old_target = local_arrays(2, (1,), cutlass.Float32)
            if cutlass.const_expr(sampled):
                target[0] = targets[cutlass.Int32(clock[1]) + 1, joint]
                old_target[0] = targets[cutlass.Int32(clock[1]), joint]
            else:
                assert keys is not None
                _position(keys, targets, joint, time, target)
                _position(keys, targets, joint, previous, old_target)
            (joint_control)[w, joint, 0] = cutlass.Float32(target[0])
            if cutlass.const_expr(action is not None):
                action[w, joint] = cutlass.Float32(target[0])
            if update_velocity:
                (joint_control)[w, joint, 1] = cutlass.Float32(
                    (target[0] - old_target[0]) / dt
                )
            if cutlass.const_expr(gravity_compensation):
                assert descendants is not None and masses is not None and gravity is not None
                q = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                R, U = local_arrays(2, (3, 3), cutlass.Float32)
                parent = cutlass.Int32((joint_ids)[joint, 0])
                if affine:
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            R[i, j] = (committed[w, max(parent, 0), 3 + 3 * j + i]
                                       if parent >= 0 else cutlass.Float32(i == j))
                else:
                    for k in cutlass.range_constexpr(4):
                        q[k] = (scalar(committed[w, max(parent, 0), 3 + k])
                                if parent >= 0 else scalar(k == 0))
                    quaternion_matrix(q, R)
                for k in cutlass.range_constexpr(4):
                    q[k] = scalar((joint_frames)[w, joint, 0, 3 + k])
                quaternion_matrix(q, U)
                axis, origin, force, torque = local_arrays(4, (3,), cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    axis[k] = scalar(0)
                    origin[k] = (scalar(committed[w, max(parent, 0), k])
                                 if parent >= 0 else scalar(0))
                    force[k], torque[k] = scalar(0), scalar(0)
                    for a in cutlass.range_constexpr(3):
                        axis[k] += R[k, a] * U[a, 2]
                        origin[k] += R[k, a] * scalar(
                            (joint_frames)[w, joint, 0, a]
                        )
                affine_work = cutlass.Float32(0.0)
                frame, inverse = local_arrays(2, (3, 3))
                if affine:
                    frame_valid = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            frame[i, j] = 0.0
                            for k in cutlass.range_constexpr(3):
                                frame[i, j] += R[i, k] * U[k, j]
                    inverse_frame(frame, inverse, frame_valid)
                    if frame_valid[0] == 0:
                        cute.arch.atomic_or(status.iterator + w * cute.get(status.stride, mode=[0]) + 2 * cute.get(status.stride, mode=[1]), cutlass.Int32(32))
                for row in range(cutlass.Int32(descendants[joint, cute.size(committed, mode=[1])])):
                    body = cutlass.Int32(descendants[joint, row])
                    f, r = local_arrays(2, (3,), cutlass.Float32)
                    for k in cutlass.range_constexpr(3):
                        f[k] = cutlass.Float32(masses[w, body]) * cutlass.Float32(gravity[w, k])
                        r[k] = scalar(committed[w, body, k]) - origin[k]
                        force[k] += f[k]
                    for k in cutlass.range_constexpr(3):
                        torque[k] += (
                            r[(k + 1) % 3] * f[(k + 2) % 3]
                            - r[(k + 2) % 3] * f[(k + 1) % 3]
                        )
                    if affine:
                        material = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                        for i in cutlass.range_constexpr(3):
                            material[i] = 0.0
                            for k in cutlass.range_constexpr(3):
                                material[i] += inverse[i, k] * r[k]
                        for i in cutlass.range_constexpr(3):
                            speed = (frame[i, 2] if joint_ids[joint, 2] == 2
                                     else frame[i, 1] * material[0] - frame[i, 0] * material[1])
                            affine_work -= f[i] * speed
                effort = scalar(0)
                for k in cutlass.range_constexpr(3):
                    effort -= axis[k] * (
                        force[k]
                        if cutlass.Int32((joint_ids)[joint, 2]) == 2
                        else torque[k]
                    )
                (joint_control)[w, joint, 2] = (
                    affine_work if affine else cutlass.Float32(effort)
                )


@cute.jit
def _joint_transform(target, joint_frames, w, joint, parent, child, kind, angle,
                     parent_r, frame_r, child_r):
    # The world anchor is the identity for a joint with no rigid parent.
    parent_q, frame_q, turn, inverse, child_q, temporary = local_arrays(
        6, (4,), cutlass.Float32
    )
    for k in cutlass.range_constexpr(4):
        parent_q[k] = cutlass.Float32(k == 0)
        if parent >= 0 and cute.size(target, mode=[2]) == 7:
            parent_q[k] = target[w, parent, 3 + k]
        temporary[k] = cutlass.Float32(
            (joint_frames)[w, joint, 0, 3 + k]
        )
        inverse[k] = cutlass.Float32(
            (joint_frames)[w, joint, 1, 3 + k]
        ) * (1 if k == 0 else -1)
        turn[k] = cutlass.Float32(k == 0)
    quaternion_matrix(parent_q, parent_r)
    quaternion_multiply(parent_q, temporary, frame_q)
    quaternion_matrix(frame_q, frame_r)
    if kind == 1:
        turn[0], turn[3] = cute.math.cos(angle / 2), cute.math.sin(angle / 2)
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
    if cute.size(target, mode=[2]) == 12:
        # The joint frames above are parent-local for ABD. Compose with
        # the full parent map, preserving shear and stretch along the chain.
        if parent >= 0:
            pose_matrix(target, w, parent, parent_r)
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
                target[w, child, 3 + 3 * j + k] = child_r[k, j]
    else:
        for k in cutlass.range_constexpr(4):
            target[w, child, 3 + k] = cutlass.Float32(child_q[k])
    for k in cutlass.range_constexpr(3):
        value = cutlass.Float32(0)
        if parent >= 0:
            value = target[w, parent, k]
        for axis in cutlass.range_constexpr(3):
            value += parent_r[k, axis] * cutlass.Float32(
                (joint_frames)[w, joint, 0, axis]
            ) - child_r[k, axis] * cutlass.Float32(
                (joint_frames)[w, joint, 1, axis]
            )
        if kind == 2:
            value += frame_r[k, 2] * angle
        target[w, child, k] = cutlass.Float32(value)


@cute.kernel
def _kinematic_drive(target: cute.Tensor, joint_ids: cute.Tensor, joint_frames: cute.Tensor, joint_control: cute.Tensor, status: cute.Tensor, targets: cute.Tensor, clock: cute.Tensor, dt: cutlass.Float32, steps_per_key: cutlass.Int32):
    w = cute.arch.block_idx()[0]
    keys = cute.size(targets, mode=[0])
    if cute.arch.thread_idx()[0] == 0:
        key = cutlass.Int32(clock[1]) // steps_per_key
        alpha = (
            cutlass.Float32(cutlass.Int32(clock[1]) % steps_per_key + 1)
            / steps_per_key
        )
        if key + 1 >= keys:
            cute.arch.atomic_or(status.iterator + w * cute.get(status.stride, mode=[0]) + 2 * cute.get(status.stride, mode=[1]), cutlass.Int32(2))
        else:
            column = cutlass.Int32(0)
            parent_r, frame_r, child_r = local_arrays(3, (3, 3), cutlass.Float32)
            for joint in range(cute.size(joint_ids, mode=[0])):
                parent, child, kind = (
                    cutlass.Int32((joint_ids)[joint, 0]),
                    cutlass.Int32((joint_ids)[joint, 1]),
                    cutlass.Int32((joint_ids)[joint, 2]),
                )
                angle = cutlass.Float32(0)
                if kind != 0:
                    old, following = (
                        cutlass.Float32(targets[key, column]),
                        cutlass.Float32(targets[key + 1, column]),
                    )
                    angle = old + alpha * (following - old)
                    (joint_control)[w, joint, 0] = cutlass.Float32(angle)
                    (joint_control)[w, joint, 1] = cutlass.Float32(
                        (following - old)
                        / (steps_per_key * dt)
                    )
                    column += 1
                _joint_transform(target, joint_frames, w, joint, parent, child, kind, angle,
                                 parent_r, frame_r, child_r)


@cute.kernel
def _reset_joints(target: cute.Tensor, joint_ids: cute.Tensor, joint_frames: cute.Tensor,
                  order: cute.Tensor, qpos: cute.Tensor, qvel: cute.Tensor,
                  velocity: cute.Tensor, angular: cute.Tensor, rdot: cute.Tensor):
    w = cute.arch.block_idx()[0]
    parent_r, frame_r, child_r = local_arrays(3, (3, 3))
    # Differentiate the same transform used by kinematic_drive. Root COM
    # position, orientation and world twist are supplied in maximal coordinates.
    for index in range(cute.size(order, mode=[0])):
        joint = order[index]
        parent, child, kind = joint_ids[joint, 0], joint_ids[joint, 1], joint_ids[joint, 2]
        angle, speed = qpos[w, joint], qvel[w, joint]
        _joint_transform(target, joint_frames, w, joint, parent, child, kind, angle,
                         parent_r, frame_r, child_r)
        for i in cutlass.range_constexpr(3):
            angular[w, child, i] = 0.0
            velocity[w, child, i] = 0.0
            if parent >= 0:
                angular[w, child, i] = angular[w, parent, i]
                velocity[w, child, i] = velocity[w, parent, i]
            if kind == 1:
                angular[w, child, i] += frame_r[i, 2] * speed
            if kind == 2:
                velocity[w, child, i] += frame_r[i, 2] * speed
        # v_child = v_parent + omega_parent x (x_child - x_parent)
        #           - (omega_child - omega_parent) x R_child r_child + slide rate.
        for i in cutlass.range_constexpr(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            if parent >= 0:
                velocity[w, child, i] += (
                    angular[w, parent, j] * (target[w, child, k] - target[w, parent, k])
                    - angular[w, parent, k] * (target[w, child, j] - target[w, parent, j]))
            if kind == 1:
                for a in cutlass.range_constexpr(3):
                    velocity[w, child, i] -= speed * joint_frames[w, joint, 1, a] * (
                        frame_r[j, 2] * child_r[k, a] - frame_r[k, 2] * child_r[j, a])
    for body in range(cute.size(target, mode=[1])):
        pose_matrix(target, w, body, child_r)
        for i in cutlass.range_constexpr(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            for a in cutlass.range_constexpr(3):
                rdot[w, body, i, a] = (angular[w, body, j] * child_r[k, a]
                                       - angular[w, body, k] * child_r[j, a])


@cute.kernel
def _reset_surface(target: cute.Tensor, velocity: cute.Tensor, rdot: cute.Tensor,
                   points: cute.Tensor, owners: cute.Tensor, positions: cute.Tensor,
                   speeds: cute.Tensor):
    w = cute.arch.block_idx()[1]
    p = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if p < cute.size(positions, mode=[1]):
        body = owners[p]
        rotation, = local_arrays(1, (3, 3))
        pose_matrix(target, w, body, rotation)
        for i in cutlass.range_constexpr(3):
            x, v = target[w, body, i], velocity[w, body, i]
            for a in cutlass.range_constexpr(3):
                x += rotation[i, a] * points[p, a, w]
                v += rdot[w, body, i, a] * points[p, a, w]
            positions[w, p, i] = x
            speeds[w, p, i] = v


reset_joints = batched_kernel(_reset_joints, "target", tile=None, threads=1)
reset_surface = batched_kernel(_reset_surface, "positions", guard=True)


@variants(())
@cute.jit
def build_descendants(
    joint_ids: cute.Tensor,
    scratch: cute.Tensor,
    descendants: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(joint_ids, mode=[0]) > 0:
        _build_descendants(joint_ids, scratch, descendants).launch(
            grid=[cute.size(joint_ids, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream,
        )


@variants((False, False, 6), (False, True, 6), (True, False, 6), (True, True, 6),
          (False, False, 12), (False, True, 12), (True, False, 12), (True, True, 12))
@cute.jit
def joint_drive(
    gravity_compensation: cutlass.Constexpr,
    sampled: cutlass.Constexpr,
    body_dofs: cutlass.Constexpr,
    committed: cute.Tensor,
    joint_ids: cute.Tensor,
    joint_frames: cute.Tensor,
    joint_control: cute.Tensor,
    status: cute.Tensor,
    clock: cute.Pointer,
    clock_d0: cutlass.Int32,
    clock_s0: cutlass.Int64,
    keys: Optional[cute.Pointer],
    keys_d0: Optional[cutlass.Int32],
    keys_s0: Optional[cutlass.Int64],
    targets: cute.Pointer,
    targets_d0: cutlass.Int32,
    targets_d1: cutlass.Int32,
    targets_s0: cutlass.Int64,
    targets_s1: cutlass.Int64,
    descendants: Optional[cute.Tensor],
    masses: Optional[cute.Tensor],
    gravity: Optional[cute.Tensor],
    update_velocity: cutlass.Boolean,
    dt: cutlass.Float32,
    stream: cuda.CUstream,
):
    keys_tensor = None
    if cutlass.const_expr(not sampled):
        assert keys is not None and keys_d0 is not None and keys_s0 is not None
        keys_tensor = cute.make_tensor(keys, cute.make_layout((keys_d0,), stride=(keys_s0,)))
    clock_tensor = cute.make_tensor(clock, cute.make_layout((clock_d0,), stride=(clock_s0,)))
    targets_tensor = cute.make_tensor(targets, cute.make_layout((targets_d0, targets_d1), stride=(targets_s0, targets_s1)))
    if cute.size(joint_ids, mode=[0]) > 0 and cute.size(committed, mode=[0]) > 0:
        _joint_drive(None, gravity_compensation, sampled, body_dofs, committed, joint_ids, joint_frames, joint_control, status, clock_tensor, keys_tensor, targets_tensor, descendants, masses, gravity, update_velocity, dt).launch(
            grid=[cute.size(joint_ids, mode=[0]), cute.size(committed, mode=[0]), 1], block=[1, 1, 1], stream=stream,
        )


@variants((False, 6), (False, 12), (True, 6), (True, 12))
@cute.jit
def recorded_drive_io(
    gravity_compensation: cutlass.Constexpr,
    body_dofs: cutlass.Constexpr,
    committed: cute.Tensor, joint_ids: cute.Tensor, joint_frames: cute.Tensor,
    joint_control: cute.Tensor, status: cute.Tensor, clock: cute.Tensor, targets: cute.Tensor,
    descendants: Optional[cute.Tensor], masses: Optional[cute.Tensor], gravity: Optional[cute.Tensor],
    action: cute.Tensor, update_velocity: cutlass.Boolean, dt: cutlass.Float32,
    stream: cuda.CUstream,
):
    _joint_drive(action, gravity_compensation, True, body_dofs, committed, joint_ids, joint_frames,
                 joint_control, status, clock, None, targets, descendants, masses, gravity,
                 update_velocity, dt).launch(
        grid=[cute.size(joint_ids, mode=[0]), cute.size(committed, mode=[0]), 1],
        block=[1, 1, 1], stream=stream,
    )


@variants(())
@cute.jit
def kinematic_drive(
    target: cute.Tensor,
    joint_ids: cute.Tensor,
    joint_frames: cute.Tensor,
    joint_control: cute.Tensor,
    status: cute.Tensor,
    targets: cute.Pointer,
    targets_d0: cutlass.Int32,
    targets_d1: cutlass.Int32,
    targets_s0: cutlass.Int64,
    targets_s1: cutlass.Int64,
    clock: cute.Pointer,
    clock_d0: cutlass.Int32,
    clock_s0: cutlass.Int64,
    dt: cutlass.Float32,
    steps_per_key: cutlass.Int32,
    stream: cuda.CUstream,
):
    clock_tensor = cute.make_tensor(clock, cute.make_layout((clock_d0,), stride=(clock_s0,)))
    targets_tensor = cute.make_tensor(targets, cute.make_layout((targets_d0, targets_d1), stride=(targets_s0, targets_s1)))
    if cute.size(target, mode=[0]) > 0:
        _kinematic_drive(target, joint_ids, joint_frames, joint_control, status, targets_tensor, clock_tensor, dt, steps_per_key).launch(
            grid=[cute.size(target, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream,
        )


@cute.kernel
def _joint_preload(control: cute.Tensor, joints: cute.Tensor, ramps: cute.Tensor, shared_opening: cutlass.Boolean):
    i = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
    world = cute.arch.block_idx()[1]
    if i < cute.size(joints, mode=[0]):
        j = joints[i]
        start, end, effort = ramps[i, 0], ramps[i, 1], ramps[i, 2]
        opening = control[world, j, 0]
        if shared_opening:
            for other in cutlass.range(cute.size(joints, mode=[0])):
                opening = max(opening, control[world, joints[other], 0])
        fraction = (opening - start) / (end - start)
        control[world, j, 2] += effort * min(1.0, max(0.0, fraction))


@variants(())
@cute.jit
def joint_preload(control: cute.Tensor, joints: cute.Tensor, ramps: cute.Tensor, shared_opening: cutlass.Boolean, stream: cuda.CUstream):
    _joint_preload(control, joints, ramps, shared_opening).launch(
        grid=[(cute.size(joints, mode=[0]) + 31) // 32, cute.size(control, mode=[0]), 1],
        block=[32, 1, 1], stream=stream)


def aot_exports():
    yield joint_preload, (), "model_control_joint_preload"
    yield build_descendants, (), "model_control_build_descendants"
    for gravity_compensation, sampled, body_dofs in joint_drive.aot_choices:
        yield joint_drive, (gravity_compensation, sampled, body_dofs), (
            f"model_control_joint_drive_{str(gravity_compensation).lower()}_"
            f"{str(sampled).lower()}_{body_dofs}"
        )
    for compensate, dofs in recorded_drive_io.aot_choices:
        yield recorded_drive_io, (compensate, dofs), f"model_control_recorded_drive_io_{int(compensate)}_{dofs}"
    yield reset_joints, (), "model_control_reset_joints"
    yield reset_surface, (), "model_control_reset_surface"
    yield kinematic_drive, (), "model_control_kinematic_drive"


def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    integers = {"order", "owners", "joints", "joint_ids", "scratch", "descendants", "status", "clock"}
    ranks = {
        "reset_joints": dict(target=3, joint_ids=2, joint_frames=4, order=1, qpos=2,
                             qvel=2, velocity=3, angular=3, rdot=4),
        "reset_surface": dict(target=3, velocity=3, rdot=4, points=3, owners=1,
                              positions=3, speeds=3),
        "joint_preload": {"control": 3, "joints": 1, "ramps": 2},
        "build_descendants": {'joint_ids': 2, 'scratch': 2, 'descendants': 2},
        "joint_drive": {'keys': 1, 'descendants': 2, 'masses': 2, 'gravity': 2, 'committed': 3, 'joint_ids': 2, 'joint_frames': 4, 'joint_control': 3, 'status': 2, 'clock': 1, 'targets': 2},
        "kinematic_drive": {'target': 3, 'joint_ids': 2, 'joint_frames': 4, 'joint_control': 3, 'status': 2, 'targets': 2, 'clock': 1},
    }
    ranks["recorded_drive_io"] = dict(ranks["joint_drive"], action=2)
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            needed = not choices[1] if name.startswith("keys") else choices[0]
            if not needed:
                values.append(None)
                continue
            annotation, = (member for member in members if member is not type(None))
        if annotation is cute.Pointer:
            dtype = cutlass.Int32 if name == "clock" else cutlass.Float32
            values.append(cute.runtime.make_ptr(dtype, 0, cute.AddressSpace.gmem))
        elif annotation is cute.Tensor:
            rank = ranks[function.__name__][name]
            dtype = cutlass.Int32 if name in integers else cutlass.Float32
            values.append(cute.runtime.make_fake_tensor(
                dtype, tuple(cute.sym_int32() for _ in range(rank)),
                tuple(cute.sym_int64() if i < rank - 1 else 1 for i in range(rank)),
            ))
        elif annotation is cutlass.Boolean:
            values.append(cutlass.Boolean(False))
        elif annotation is cutlass.Int32:
            values.append(cutlass.Int32(0))
        elif annotation is cutlass.Int64:
            values.append(cutlass.Int64(0))
        elif annotation is cutlass.Float32:
            values.append(cutlass.Float32(0))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            raise TypeError(f"Unsupported AOT argument: {function.__name__}.{name}")
    return tuple(values)
