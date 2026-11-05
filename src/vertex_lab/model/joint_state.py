"""Joint runtime state and constraint dispatch."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
import numpy as np
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.data import JointPhase
from vertex_lab.model.joints import KINDS
from vertex_lab.model.mesh import incidence, tensor

if TYPE_CHECKING:
    from tvm.tirx import Buffer
    from vertex_lab.solver.data import AssemblyData, IntegrationData
    from vertex_lab.model.rigid_data import RigidBodyStateData

class JointData:
    count: int
    ids: gpu.Tensor | Buffer
    frames: gpu.Tensor | Buffer
    params: gpu.Tensor | Buffer
    control: gpu.Tensor | Buffer
    values: gpu.Tensor | Buffer
    multiplier: gpu.Tensor | Buffer
    cross: gpu.Tensor | Buffer | None
    response: gpu.Tensor | Buffer
    error: gpu.Tensor | Buffer
    partial: gpu.Tensor | Buffer | None
    offsets: gpu.Tensor | Buffer
    entries: gpu.Tensor | Buffer

    @classmethod
    def native_monitor(cls, worlds, joints, *, recording=False):
        import tilelang.language as T

        result = cls.__new__(cls)
        if recording:
            result.control = T.Tensor((worlds, joints, 5), "float32")
            result.values = T.Tensor((worlds, joints, 3), "float32")
            result.error = T.Tensor((worlds, joints, 12), "float32")
        else:
            result.response = T.Tensor((worlds, joints, 13), "float32")
            result.multiplier = T.Tensor((worlds, joints, 12), "float32")
            result.params = T.Tensor((worlds, joints, 3), "float32")
        return result

    @classmethod
    def empty_topology(cls, bodies, rows, empty_offsets):
        joints = cls.__new__(cls)
        joints.cross = joints.partial = None
        if bodies == 0:
            joints.entries = gpu.empty((0,), dtype=gpu.int32)
            joints.ids = joints.entries.view(0, 3)
            joints.offsets = empty_offsets[:1]
        else:
            joints.ids = gpu.zeros((rows, 3), dtype=gpu.int32)
            joints.offsets = gpu.zeros((bodies + 1,), dtype=gpu.int32)
            joints.entries = gpu.zeros((rows,), dtype=gpu.int32)
        return joints

    @classmethod
    def native_topology(cls, bodies, joints, entries, *, rows=None, dofs=6):
        import tilelang.language as T

        result = cls.__new__(cls)
        result.ids = T.Tensor((joints, 3), "int32")
        result.offsets = T.Tensor((bodies + 1,), "int32")
        result.entries = T.Tensor((entries,), "int32")
        if rows is not None:
            result.cross = T.Tensor((1, joints, dofs, dofs), "float32")
            result.partial = T.Tensor((1, rows, 27), "float32") if dofs == 6 else None
        return result


class JointAlgo:
    data: JointData
    rigid: RigidBodyStateData
    integration: IntegrationData
    assembly: AssemblyData
    body_count: int
    body_dofs: int
    diagnostic: gpu.Tensor | None

    begin: Callable[[], object]
    begin_continue: Callable[[], object]
    prepare: Callable[[], object]
    dual: Callable[[], object]
    commit: Callable[[], object]

    def __init__(
        self,
        model_worlds=None,
        *,
        integration=None,
        body_count=0,
        body_dofs=6,
        rigid=None,
    ):
        self.data = JointData()
        if model_worlds is None:
            return
        self.rigid = rigid
        self.integration = integration
        self.body_count, self.body_dofs = body_count, body_dofs
        dofs = body_dofs
        affine = dofs == 12
        self.data.count = count = len(model_worlds[0].model.joints)
        W = len(model_worlds)

        model = model_worlds[0].model
        self.data.ids = gpu.tensor(
            [[j.parent, j.child, KINDS[j.kind]] for j in model.joints], dtype=gpu.int32
        )
        raw_frames = gpu.tensor(
            [
                [
                    [
                        np.r_[j.parent_position, j.parent_quaternion],
                        np.r_[j.child_position, j.child_quaternion],
                    ]
                    for j in world.model.joints
                ]
                for world in model_worlds
            ],
            dtype="float32",
        )
        self.data.frames = tensor(raw_frames, gpu.float32)
        self.data.params = gpu.tensor(
            [
                [[j.length_scale, j.stiffness, j.warmstart] for j in world.model.joints]
                for world in model_worlds
            ],
            dtype=gpu.float32,
        )
        self.data.control = gpu.tensor(
            [
                [
                    [j.target, j.target_velocity, j.effort, j.kp, j.kd]
                    for j in world.model.joints
                ]
                for world in model_worlds
            ],
            dtype=gpu.float32,
        )
        self.data.values = gpu.empty((W, count, 3))
        if affine:
            self.data.offsets, self.data.entries = incidence(
                self.data.ids[:, :2].contiguous(), body_count
            )
        else:
            self.initialize(raw_frames)
        self.data.multiplier = gpu.zeros((W, count, 12), device="cuda")
        self.data.cross = gpu.empty((W, count, dofs, dofs))
        self.data.response = gpu.zeros((W, count, 13))
        self.data.error = gpu.zeros_like(self.data.multiplier)
        self.data.partial = gpu.zeros(
            (W, 2 * count, dofs * (dofs + 3) // 2), device="cuda"
        )
        if affine:
            self.diagnostic = diagnostic = gpu.zeros((W, 3), dtype="int32")
            programs().model.joint.bind_kernel_joint_state(
                self, JointPhase.INITIALIZE.value, 12
            )()
            if diagnostic.numpy().any():
                raise ValueError("Singular affine joint frame")
            self.diagnostic = None
        for wi, w in enumerate(model_worlds):
            w.joint_control = self.data.control[wi]
            w.joint_state = self.data.values[wi]
            w.joint_multiplier = self.data.multiplier[wi]
            w.joint_error = self.data.error[wi]
            w.joints_attached = True

    def initialize(self, raw_frames):
        metadata = gpu.zeros(1, dtype=gpu.int32)
        programs().model.joint.bind_kernel_initialize_6d(self)(
            tensor(self.rigid.committed, "float32"), raw_frames, metadata
        )
        if int(metadata.numpy()[0]):
            raise ValueError("Singular revolute joint frame")
        self.data.offsets, self.data.entries = incidence(
            self.data.ids[:, :2].contiguous(), self.body_count
        )

    def bind_assembly(self, assembly):
        self.assembly = assembly
        kernels = programs().model.joint
        stages = []
        for phase in (
            JointPhase.BEGIN,
            JointPhase.PREPARE,
            JointPhase.DUAL,
            JointPhase.COMMIT,
        ):
            stages.append(
                kernels.bind_kernel_joint_state(self, phase.value, self.body_dofs)
            )
        self.begin, self.prepare, self.dual, self.commit = stages
        self.begin_continue = kernels.bind_kernel_joint_state(
            self, JointPhase.BEGIN_CONTINUE.value, self.body_dofs
        )
