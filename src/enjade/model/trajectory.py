"""Joint trajectory data and runtime control dispatch."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import cuda.bindings.driver as cuda
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu


class JointTrajectory:
    sampled: bool = False
    keys: gpu.Tensor
    targets: gpu.Tensor
    gravity_compensation: bool
    update_velocity: bool
    stages: list[JointControlAlgo]

    def __init__(
        self,
        times=None,
        targets=None,
        *,
        gravity_compensation=False,
        update_velocity=True,
    ):
        if self.sampled:
            if targets is None:
                targets = times
            elif times is not None:
                raise TypeError("Recorded trajectories accept only targets")
            if targets is None:
                raise TypeError("Recorded trajectories require targets")
        elif times is None or targets is None:
            raise TypeError("Joint trajectories require times and targets")
        else:
            self.keys = self._upload(times)
        self.targets = self._upload(targets)
        if self.sampled:
            if self.targets.ndim != 2 or self.targets.shape[0] < 2:
                raise ValueError("Recorded targets require (frames + 1, joints)")
            from enjade.model.mesh import validate_array

            validate_array(self.targets)
        else:
            if self.keys.ndim != 1 or self.keys.shape[0] < 2:
                raise ValueError("At least two keyframe times are required")
            if self.targets.ndim != 2 or self.targets.shape[0] != self.keys.shape[0]:
                raise ValueError("Targets must have shape (keys, joints)")
        self.gravity_compensation = bool(gravity_compensation)
        self.update_velocity = bool(update_velocity)
        self.stages = []

    @staticmethod
    def _upload(value):
        if isinstance(value, gpu.Tensor):
            if value.dtype != "float32":
                raise ValueError("Keyframe tensors require float32 storage")
            return value
        return gpu.tensor(value, dtype="float32")

    def bind(self, simulation, clock):
        return self._bind_batches(simulation, clock, simulation.runtime_batches)

    def _bind_batches(self, simulation, clock, batches):
        self.stages = []
        for batch in batches:
            body = batch.rigid_data
            if body is None:
                raise ValueError("Joint trajectories require articulated bodies")
            joints = batch.joint_data
            if joints is None or self.targets.shape[1] != joints.count:
                raise ValueError("Joint keyframes must match every controlled world")
            if any(
                joint.kind not in ("revolute", "prismatic")
                for world in batch.worlds
                for joint in world.model.joints
            ):
                raise ValueError("Joint trajectories require scalar movable joints")
            masses = gravity = None
            if self.gravity_compensation:
                dtype = "float32"
                masses = gpu.tensor(
                    [[b.mass for b in world.model.bodies] for world in batch.worlds],
                    dtype=dtype,
                )
                gravity = gpu.tensor([simulation.gravity] * batch.size, dtype=dtype)
            self.stages.append(
                JointControlAlgo(
                    self,
                    batch.integration.status,
                    joints.ids,
                    joints.frames,
                    joints.control,
                    body.committed,
                    len(batch.worlds[0].model.bodies),
                    batch.worlds[0].body_dofs,
                    simulation.dt,
                    clock,
                    masses,
                    gravity,
                )
            )

        return tuple(stage.call for stage in self.stages)

class RecordedJointTrajectory(JointTrajectory):
    """A stored target for each physical frame, including initial frame zero."""

    sampled: bool = True

    def set_joint_preload(self, joints, start, end, effort, *, shared_opening=False):
        """Ramp signed feedforward effort linearly from zero to effort over the target interval."""
        indices = np.asarray(joints)
        if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
                or len(np.unique(indices)) != indices.size or np.any(indices < 0)
                or np.any(indices >= self.targets.shape[1])):
            raise ValueError("Expected distinct joint indices within the trajectory")
        ramps = np.stack([np.broadcast_to(np.asarray(v, dtype=np.float32), indices.shape)
                          for v in (start, end, effort)], axis=1)
        if not np.isfinite(ramps).all() or np.any(ramps[:, 0] == ramps[:, 1]):
            raise ValueError("Preload requires finite parameters and distinct start and end targets")
        self._preload = (gpu.tensor(indices.astype(np.int32)), gpu.tensor(ramps), bool(shared_opening))

    def _bind_batches(self, simulation, clock, batches):
        stages = super()._bind_batches(simulation, clock, batches)
        preload = getattr(self, "_preload", None)
        if preload is None:
            return stages
        joints, ramps, shared_opening = preload
        launch = programs().model.control.joint_preload
        return (*stages, *(gpu.BoundLaunch(launch, batch.joint_data.control.as_cute(2),
                                           joints.as_cute(0), ramps.as_cute(1), shared_opening)
                           for batch in batches))


class IndependentJointTrajectories:
    """One independently writable target sequence per world."""

    def __init__(self, trajectories):
        self.trajectories = tuple(trajectories)

    def bind_world(self, simulation, index, clock):
        batches = simulation.runtime_batches
        if len(batches) != len(self.trajectories) or batches[index].size != 1:
            raise ValueError("Expected one joint trajectory per independent world")
        return self.trajectories[index]._bind_batches(simulation, clock, (batches[index],))

    def bind(self, simulation, clock):
        batches = simulation.runtime_batches
        if len(batches) != len(self.trajectories) or any(b.size != 1 for b in batches):
            raise ValueError("Expected one joint trajectory per independent world")
        return tuple(call for traj, batch in zip(self.trajectories, batches)
                     for call in traj._bind_batches(simulation, clock, (batch,)))


class KinematicJointTrajectory:
    """Linearly sampled scalar joint targets and GPU tree forward kinematics."""

    targets: gpu.Tensor
    steps_per_key: int
    stages: list[KinematicControlAlgo]

    def __init__(self, targets, *, steps_per_key=1):
        from enjade.model.mesh import validate_array

        if not isinstance(steps_per_key, int) or steps_per_key < 1:
            raise ValueError("steps_per_key must be a positive integer")
        self.targets = JointTrajectory._upload(targets)
        if self.targets.ndim != 2 or self.targets.shape[0] < 2:
            raise ValueError("Require at least two joint reference rows")
        validate_array(self.targets)
        self.steps_per_key = steps_per_key
        self.stages = []

    def bind(self, simulation, clock):
        return self._bind_batches(simulation, clock, simulation.runtime_batches)

    def _bind_batches(self, simulation, clock, batches):
        self.stages = []
        for batch in batches:
            body = batch.rigid_data
            if body is None or batch.joint_data is None:
                raise ValueError("Kinematic trajectory requires articulated bodies")
            for world in batch.worlds:
                children = {joint.child for joint in world.model.joints}
                available = set(range(len(world.model.bodies))) - children
                movable = 0
                for joint in world.model.joints:
                    if joint.parent not in available or joint.child in available:
                        raise ValueError("Require a parent-first joint tree")
                    if joint.kind not in ("fixed", "revolute", "prismatic"):
                        raise ValueError(
                            "Kinematic trajectory requires scalar or fixed joints"
                        )
                    if world.model.bodies[joint.child].mode != "kinematic":
                        raise ValueError("Controlled child bodies must be kinematic")
                    movable += joint.kind != "fixed"
                    available.add(joint.child)
                if movable != self.targets.shape[1]:
                    raise ValueError("Reference columns must match movable joints")
            self.stages.append(
                KinematicControlAlgo(
                    self,
                    batch.integration.status,
                    batch.joint_data.ids,
                    batch.joint_data.frames,
                    batch.joint_data.control,
                    body.target,
                    simulation.dt,
                    clock,
                )
            )

        return tuple(stage.call for stage in self.stages)

class ControlAlgo:
    joint_ids: gpu.Tensor
    joint_frames: gpu.Tensor
    joint_control: gpu.Tensor
    status: gpu.Tensor
    clock: gpu.Tensor
    dt: float
    call: Callable[[], object]

    def __init__(self, status, joint_ids, joint_frames, joint_control, dt, clock):
        self.status = status
        self.joint_ids, self.joint_frames, self.joint_control = (
            joint_ids,
            joint_frames,
            joint_control,
        )
        self.clock = clock
        self.dt = dt


class JointControlAlgo(ControlAlgo):
    keys: gpu.Tensor
    targets: gpu.Tensor
    descendants: gpu.Tensor
    scratch: gpu.Tensor
    masses: gpu.Tensor
    gravity: gpu.Tensor
    committed: gpu.Tensor

    def __init__(
        self,
        trajectory=None,
        status=None,
        joint_ids=None,
        joint_frames=None,
        joint_control=None,
        committed=None,
        body_count=0,
        body_dofs=6,
        dt=0.0,
        clock=None,
        masses=None,
        gravity=None,
    ):
        if trajectory is None:
            return
        if committed is None or joint_ids is None:
            raise ValueError("Joint control requires committed body state and joint IDs")
        from enjade.model.mesh import tensor

        super().__init__(status, joint_ids, joint_frames, joint_control, dt, clock)
        self.committed = committed
        if body_dofs not in (6, 12):
            raise ValueError("Joint control requires 6 or 12 body degrees of freedom")
        joint_count = joint_ids.shape[0]
        dtype = "float32"
        self.targets = tensor(trajectory.targets, dtype)
        if not trajectory.sampled:
            self.keys = tensor(trajectory.keys, dtype)
        native = programs().model.control
        if trajectory.gravity_compensation:
            if masses is None or gravity is None:
                raise ValueError("Gravity compensation requires masses and gravity")
            self.descendants = gpu.empty((joint_count, body_count + 1), dtype=gpu.int32)
            self.scratch = gpu.empty((joint_count, body_count), dtype=gpu.int32)
            self.masses = masses
            self.gravity = gravity
            native.build_descendants(
                self.joint_ids.as_cute(1),
                self.scratch.as_cute(1),
                self.descendants.as_cute(1),
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )
        if body_dofs == 6:
            if trajectory.gravity_compensation:
                if trajectory.sampled:
                    self.call = lambda: native.joint_drive(True, True, 6)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        None, None, None,
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        self.descendants.as_cute(1),
                        self.masses.as_cute(1),
                        self.gravity.as_cute(1),
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
                else:
                    self.call = lambda: native.joint_drive(True, False, 6)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        self.keys.cute_pointer, self.keys.shape[0], self.keys.strides[0],
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        self.descendants.as_cute(1),
                        self.masses.as_cute(1),
                        self.gravity.as_cute(1),
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
            else:
                if trajectory.sampled:
                    self.call = lambda: native.joint_drive(False, True, 6)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        None, None, None,
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        None, None, None,
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
                else:
                    self.call = lambda: native.joint_drive(False, False, 6)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        self.keys.cute_pointer, self.keys.shape[0], self.keys.strides[0],
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        None, None, None,
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
        else:
            if trajectory.gravity_compensation:
                if trajectory.sampled:
                    self.call = lambda: native.joint_drive(True, True, 12)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        None, None, None,
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        self.descendants.as_cute(1),
                        self.masses.as_cute(1),
                        self.gravity.as_cute(1),
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
                else:
                    self.call = lambda: native.joint_drive(True, False, 12)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        self.keys.cute_pointer, self.keys.shape[0], self.keys.strides[0],
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        self.descendants.as_cute(1),
                        self.masses.as_cute(1),
                        self.gravity.as_cute(1),
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
            else:
                if trajectory.sampled:
                    self.call = lambda: native.joint_drive(False, True, 12)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        None, None, None,
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        None, None, None,
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
                else:
                    self.call = lambda: native.joint_drive(False, False, 12)(
                        self.committed.as_cute(2),
                        self.joint_ids.as_cute(1),
                        self.joint_frames.as_cute(3),
                        self.joint_control.as_cute(2),
                        self.status.as_cute(1),
                        self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
                        self.keys.cute_pointer, self.keys.shape[0], self.keys.strides[0],
                        self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
                        None, None, None,
                        trajectory.update_velocity, dt, cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
        if trajectory.gravity_compensation:
            del self.scratch


class KinematicControlAlgo(ControlAlgo):
    targets: gpu.Tensor
    steps_per_key: int
    target: gpu.Tensor

    def __init__(
        self,
        trajectory=None,
        status=None,
        joint_ids=None,
        joint_frames=None,
        joint_control=None,
        target=None,
        dt=0.0,
        clock=None,
    ):
        if trajectory is None:
            return
        if target is None:
            raise ValueError("Kinematic control requires target body state")
        super().__init__(status, joint_ids, joint_frames, joint_control, dt, clock)
        self.target = target
        self.targets = trajectory.targets
        self.steps_per_key = trajectory.steps_per_key
        kernel = programs().model.control.kinematic_drive
        self.call = lambda: kernel(
            self.target.as_cute(2),
            self.joint_ids.as_cute(1),
            self.joint_frames.as_cute(3),
            self.joint_control.as_cute(2),
            self.status.as_cute(1),
            self.targets.cute_pointer, self.targets.shape[0], self.targets.shape[1], self.targets.strides[0], self.targets.strides[1],
            self.clock.cute_pointer, self.clock.shape[0], self.clock.strides[0],
            dt, self.steps_per_key, cuda.CUstream(gpu.current_stream().cuda_stream),
        )
