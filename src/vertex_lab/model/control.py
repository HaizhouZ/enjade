"""Joint keyframe inputs and bindings for device-owned control."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common.launch import arguments_for
from vertex_lab.model.data import JointDrive, JointState


class JointTrajectory:
    sampled = False

    def __init__(
        self, times, targets, *, gravity_compensation=False, update_velocity=True
    ):
        self.keys = self._upload(times)
        self.targets = self._upload(targets)
        if self.keys.ndim != 1 or self.keys.shape[0] < 2:
            raise ValueError("At least two keyframe times are required")
        if self.targets.ndim != 2 or self.targets.shape[0] != self.keys.shape[0]:
            raise ValueError("Targets must have shape (keys, joints)")
        self.gravity_compensation = bool(gravity_compensation)
        self.update_velocity = bool(update_velocity)

    @staticmethod
    def _upload(value):
        if isinstance(value, gpu.Tensor):
            if value.dtype != "float64":
                raise ValueError("Keyframe tensors require float64 storage")
            return value
        return gpu.tensor(value, dtype="float64")

    def bind(self, simulation, clock):
        return BoundTrajectory(self, simulation, clock)


class RecordedJointTrajectory(JointTrajectory):
    """A stored target for each physical frame, including initial frame zero."""

    sampled = True

    def __init__(self, targets, *, gravity_compensation=False, update_velocity=True):
        from vertex_lab.model.preparation import validate_array

        self.targets = self._upload(targets)
        if self.targets.ndim != 2 or self.targets.shape[0] < 2:
            raise ValueError("Recorded targets require (frames + 1, joints)")
        validate_array(self.targets)
        self.gravity_compensation = bool(gravity_compensation)
        self.update_velocity = bool(update_velocity)


class BoundTrajectory:
    def __init__(self, trajectory, simulation, clock):
        prepare = kernel("model.control_kernels.joint_descendants_program")
        self.kernel = kernel(
            "model.control_kernels.joint_drive_program",
            trajectory.gravity_compensation,
            trajectory.sampled,
            trajectory.update_velocity,
        )
        self.inputs = []
        for batch in simulation.runtime_batches:
            body = batch.rigid_bodies
            if body is None:
                raise ValueError("Joint trajectories require articulated bodies")
            joints = body.joints
            if joints is None or trajectory.targets.shape[1] != joints.count:
                raise ValueError("Joint keyframes must match every controlled world")
            if any(
                joint.kind not in ("revolute", "prismatic")
                for world in batch.worlds
                for joint in world.model.joints
            ):
                raise ValueError("Joint trajectories require scalar movable joints")
            descendants = gpu.empty((joints.count, body.count + 1), dtype=gpu.int32)
            scratch = gpu.empty((joints.count, body.count), dtype=gpu.int32)
            prepare(joints.ids, scratch, descendants)
            values = dict(
                clock=clock,
                targets=trajectory.targets,
                descendants=descendants,
                masses=gpu.tensor(
                    [[b.mass for b in w.model.bodies] for w in batch.worlds],
                    dtype="float64",
                ),
                gravity=gpu.tensor([simulation.gravity] * batch.size, dtype="float64"),
                pose=body.committed,
            )
            if not trajectory.sampled:
                values["keys"] = trajectory.keys
            drive = JointDrive(**values)
            state = JointState.from_owner(joints, ("ids", "frames", "control"))
            self.inputs.append(
                arguments_for(
                    self.kernel,
                    drive,
                    state,
                    dict(
                        Status=batch.storage["count"],
                        dt=simulation.dt * simulation.substeps,
                    ),
                )
            )

    def apply(self):
        for args in self.inputs:
            self.kernel(*args)


class KinematicJointTrajectory:
    """Linearly sampled scalar joint targets and GPU tree forward kinematics."""

    def __init__(self, targets, *, steps_per_key=1):
        from vertex_lab.model.preparation import validate_array

        if not isinstance(steps_per_key, int) or steps_per_key < 1:
            raise ValueError("steps_per_key must be a positive integer")
        self.targets = JointTrajectory._upload(targets)
        if self.targets.ndim != 2 or self.targets.shape[0] < 2:
            raise ValueError("Require at least two joint reference rows")
        validate_array(self.targets)
        self.steps_per_key = steps_per_key

    def bind(self, simulation, clock):
        return BoundKinematicTrajectory(self, simulation, clock)


class BoundKinematicTrajectory:
    def __init__(self, trajectory, simulation, clock):
        self.program = kernel("model.control_kernels.kinematic_drive_program")
        self.inputs = []
        for batch in simulation.runtime_batches:
            body = batch.rigid_bodies
            if body is None or body.joints is None:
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
                if movable != trajectory.targets.shape[1]:
                    raise ValueError("Reference columns must match movable joints")
            state = JointState.from_owner(body.joints, ("ids", "frames", "control"))
            self.inputs.append(
                arguments_for(
                    self.program,
                    state,
                    dict(
                        Clock=clock,
                        References=trajectory.targets,
                        Target=body.target,
                        Status=batch.storage["count"],
                        steps_per_key=trajectory.steps_per_key,
                        dt=simulation.dt * simulation.substeps,
                    ),
                )
            )

    def apply(self):
        for args in self.inputs:
            self.program(*args)
