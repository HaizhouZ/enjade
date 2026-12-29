"""Joint runtime state and constraint dispatch."""
from __future__ import annotations

from typing import TYPE_CHECKING, Generic, TypeVar
import numpy as np
import cuda.bindings.driver as cuda
from enjade.common.state import Lifetime, StateRecord
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.model.data import JointPhase
from enjade.model.joints import KINDS
from enjade.model.mesh import incidence, tensor

if TYPE_CHECKING:
    from enjade.solver.data import AssemblyData, IntegrationData
    from enjade.model.rigid_data import RigidBodyStateData

JointTensor = TypeVar("JointTensor")

class JointData(StateRecord, Generic[JointTensor], lifetime=Lifetime.SOLVER):
    count: int
    ids: JointTensor
    frames: JointTensor
    params: JointTensor
    control: JointTensor
    values: JointTensor
    multiplier: JointTensor
    cross: JointTensor
    response: JointTensor
    error: JointTensor
    partial: JointTensor
    offsets: JointTensor
    entries: JointTensor

    @classmethod
    def empty_topology(cls, bodies, rows, empty_offsets) -> JointData[gpu.Tensor]:
        joints = JointData[gpu.Tensor]()
        if bodies == 0:
            joints.entries = gpu.empty((0,), dtype=gpu.int32)
            joints.ids = joints.entries.view(0, 3)
            joints.offsets = empty_offsets[:1]
        else:
            joints.ids = gpu.zeros((rows, 3), dtype=gpu.int32)
            joints.offsets = gpu.zeros((bodies + 1,), dtype=gpu.int32)
            joints.entries = gpu.zeros((rows,), dtype=gpu.int32)
        return joints


class JointAlgo:
    # Set only while capturing a run. The captured graph owns the argument addresses.
    public_io: tuple[int, gpu.Tensor] | None = None
    data: JointData[gpu.Tensor]
    rigid: RigidBodyStateData[gpu.Tensor]
    integration: IntegrationData[gpu.Tensor]
    assembly: AssemblyData[gpu.Tensor]
    body_count: int
    body_dofs: int


    def __init__(
        self,
        model_worlds=None,
        *,
        integration: IntegrationData[gpu.Tensor] | None = None,
        body_count=0,
        body_dofs=6,
        rigid: RigidBodyStateData[gpu.Tensor] | None = None,
    ):
        self.data = JointData()
        if model_worlds is None:
            return
        if integration is None or rigid is None:
            raise ValueError("Joint state requires integration and rigid state")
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
        self.data.control = (model_worlds[0].joint_control.view(1, count, 5)
                             if W == 1 else gpu.stack([w.joint_control for w in model_worlds]))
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
            diagnostic = gpu.zeros((W, 3), dtype="int32")
            self._call_state(JointPhase.INITIALIZE, diagnostic)
            if diagnostic.numpy().any():
                raise ValueError("Singular affine joint frame")
        if W == 1 and model_worlds[0].joints_attached:
            world = model_worlds[0]
            self.data.values = world.joint_state.view(1, count, 3)
            self.data.multiplier = world.joint_multiplier.view(1, count, 12)
            self.data.error = world.joint_error.view(1, count, 12)
            return
        self._restore_initial_turns(model_worlds)
        for wi, w in enumerate(model_worlds):
            w.joint_control = self.data.control[wi]
            w.joint_state = self.data.values[wi]
            w.joint_multiplier = self.data.multiplier[wi]
            w.joint_error = self.data.error[wi]
            w.joints_attached = True

    def _restore_initial_turns(self, worlds):
        # Both pose kernels return atan2 in [-pi, pi]. Choose the equivalent
        # angle nearest the URDF coordinate before capturing the reset state.
        # Old snapshots without a reference retain their principal angle.
        references = [
            (wi, ji, j.initial_angle)
            for wi, world in enumerate(worlds)
            for ji, j in enumerate(world.model.joints)
            if j.initial_angle is not None and j.initial_angle != 0
        ]
        if not references:
            return
        values = self.data.values.numpy()
        changed = False
        for wi, ji, reference in references:
            angle = float(values[wi, ji, 0])
            turns = round((reference - angle) / (2 * np.pi))
            if turns:
                values[wi, ji, :2] = angle + turns * (2 * np.pi)
                changed = True
        if changed:
            self.data.values.copy_(values)

    def initialize(self, raw_frames):
        metadata = gpu.zeros(1, dtype=gpu.int32)
        pose = tensor(self.rigid.committed, "float32")
        ids, values = self.data.ids, self.data.values
        programs().model.joint.initialize_6d(
            pose.as_cute(2),
            raw_frames.as_cute(3),
            metadata.as_cute(0),
            ids.as_cute(1),
            values.as_cute(2),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        if int(metadata.numpy()[0]):
            raise ValueError("Singular revolute joint frame")
        self.data.offsets, self.data.entries = incidence(
            self.data.ids[:, :2].contiguous(), self.body_count
        )

    def _call_state(self, phase, diagnostic):

        if phase in (JointPhase.INITIALIZE, JointPhase.BEGIN):
            pose = self.rigid.committed
        elif phase in (JointPhase.PREPARE, JointPhase.DUAL):
            pose = self.rigid.trial
        else:
            pose = self.rigid.anchor
        data, state = self.data, self.integration
        kernels = programs().model.joint
        extra = ()
        if self.public_io is not None and phase in (JointPhase.PREPARE, JointPhase.COMMIT):
            column, row = self.public_io
            launch = kernels.joint_state_io(column, phase.value, self.body_dofs)
            extra = (row.as_cute(2),)
        else:
            launch = kernels.joint_state(phase.value, self.body_dofs)
        launch(
            pose.as_cute(2), diagnostic.as_cute(1), data.ids.as_cute(1), data.frames.as_cute(3),
            data.params.as_cute(2), data.values.as_cute(2), state.integers.as_cute(1),
            state.scalars.as_cute(1), state.status.as_cute(1), data.error.as_cute(2),
            data.multiplier.as_cute(2), data.control.as_cute(2), data.response.as_cute(2),
            data.partial.as_cute(2), data.cross.as_cute(3), *extra,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def bind_assembly(self, assembly):
        self.assembly = assembly

    def begin(self):
        self._call_state(JointPhase.BEGIN, self.assembly.diagnostic)

    def prepare(self):
        self._call_state(JointPhase.PREPARE, self.assembly.diagnostic)

    def dual(self):
        self._call_state(JointPhase.DUAL, self.assembly.diagnostic)

    def commit(self):
        self._call_state(JointPhase.COMMIT, self.assembly.diagnostic)
