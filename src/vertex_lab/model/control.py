"""Joint keyframe inputs and bindings for device-owned control."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common.launch import arguments_for
from vertex_lab.model.data import JointDrive, JointState


class JointTrajectory:
    def __init__(self, times, targets, *, gravity_compensation=False):
        self.keys = self._upload(times)
        self.targets = self._upload(targets)
        if self.keys.ndim != 1 or self.keys.shape[0] < 2:
            raise ValueError("At least two keyframe times are required")
        if self.targets.ndim != 2 or self.targets.shape[0] != self.keys.shape[0]:
            raise ValueError("Targets must have shape (keys, joints)")
        self.gravity_compensation = bool(gravity_compensation)

    @staticmethod
    def _upload(value):
        if isinstance(value, gpu.Tensor):
            if value.dtype != "float64":
                raise ValueError("Keyframe tensors require float64 storage")
            return value
        return gpu.tensor(value, dtype="float64")

    def bind(self, simulation, clock):
        return BoundTrajectory(self, simulation, clock)


class BoundTrajectory:
    def __init__(self, trajectory, simulation, clock):
        prepare = kernel("model.control_kernels.joint_descendants_program")
        self.kernel = kernel(
            "model.control_kernels.joint_drive_program", trajectory.gravity_compensation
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
            drive = JointDrive(
                keys=trajectory.keys,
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
