"""Joint trajectory data and runtime control dispatch."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu

if TYPE_CHECKING:
    from tvm.tirx import Buffer, Var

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
            from vertex_lab.model.mesh import validate_array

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
        self.stages = []
        for batch in simulation.runtime_batches:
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
                    simulation.dt * simulation.substeps,
                    clock,
                    masses,
                    gravity,
                )
            )

        return tuple(stage.call for stage in self.stages)

class RecordedJointTrajectory(JointTrajectory):
    """A stored target for each physical frame, including initial frame zero."""

    sampled: bool = True

class KinematicJointTrajectory:
    """Linearly sampled scalar joint targets and GPU tree forward kinematics."""

    targets: gpu.Tensor
    steps_per_key: int
    stages: list[KinematicControlAlgo]

    def __init__(self, targets, *, steps_per_key=1):
        from vertex_lab.model.mesh import validate_array

        if not isinstance(steps_per_key, int) or steps_per_key < 1:
            raise ValueError("steps_per_key must be a positive integer")
        self.targets = JointTrajectory._upload(targets)
        if self.targets.ndim != 2 or self.targets.shape[0] < 2:
            raise ValueError("Require at least two joint reference rows")
        validate_array(self.targets)
        self.steps_per_key = steps_per_key
        self.stages = []

    def bind(self, simulation, clock):
        self.stages = []
        for batch in simulation.runtime_batches:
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
                    simulation.dt * simulation.substeps,
                    clock,
                )
            )

        return tuple(stage.call for stage in self.stages)

class ControlAlgo:
    joint_ids: gpu.Tensor | Buffer
    joint_frames: gpu.Tensor | Buffer
    joint_control: gpu.Tensor | Buffer
    status: gpu.Tensor | Buffer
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
    descendants: gpu.Tensor | Buffer
    scratch: gpu.Tensor | Buffer
    masses: gpu.Tensor
    gravity: gpu.Tensor
    committed: gpu.Tensor | Buffer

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
        from vertex_lab.model.mesh import tensor

        super().__init__(status, joint_ids, joint_frames, joint_control, dt, clock)
        self.committed = committed
        joint_count = joint_ids.shape[0]
        dtype = "float32"
        self.targets = tensor(trajectory.targets, dtype)
        if not trajectory.sampled:
            self.keys = tensor(trajectory.keys, dtype)
        native = programs().model.control
        if trajectory.gravity_compensation:
            self.descendants = gpu.empty((joint_count, body_count + 1), dtype=gpu.int32)
            self.scratch = gpu.empty((joint_count, body_count), dtype=gpu.int32)
            self.masses = masses
            self.gravity = gravity
            native.bind_kernel_build_descendants(self)()
        self.call = native.bind_kernel_joint_drive(
            self,
            trajectory.gravity_compensation,
            trajectory.sampled,
            trajectory.update_velocity,
            body_dofs,
        )
        if trajectory.gravity_compensation:
            del self.scratch


class KinematicControlAlgo(ControlAlgo):
    targets: gpu.Tensor | Buffer
    steps_per_key: int | Var
    target: gpu.Tensor | Buffer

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
        super().__init__(status, joint_ids, joint_frames, joint_control, dt, clock)
        self.target = target
        self.targets = trajectory.targets
        self.steps_per_key = trajectory.steps_per_key
        self.call = programs().model.control.bind_kernel_kinematic_drive(self)

