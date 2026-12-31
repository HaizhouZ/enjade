"""Joint runtime state and constraint dispatch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from kCuteDSL.core import allow_host_comm

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import joint_kernels
from enjade.core.layout.data import JointPhase
from enjade.core.layout.joints import KINDS, JointKind
from enjade.core.layout.mesh import incidence, tensor

if TYPE_CHECKING:
    from enjade.core.capabilities import JointWorld
    from enjade.core.data import AssemblyData, IntegrationData
    from enjade.core.layout.joints import JointModel
    from enjade.core.layout.rigid_data import RigidBodyStateData

from enjade.core.contracts import Interaction
from enjade.core.layout.joint_data import JointData


class JointAlgo(Interaction):
    channels = frozenset(("body",))

    @property
    def history(self):
        return self.data.multiplier

    # Set only while capturing a run. The captured graph owns the argument addresses.
    public_io: tuple[int, gpu.Tensor] | None = None
    data: JointData[gpu.Tensor]
    rigid: RigidBodyStateData[gpu.Tensor]
    integration: IntegrationData[gpu.Tensor]
    assembly: AssemblyData[gpu.Tensor]
    body_dofs: int

    def __init__(
        self,
        world: JointWorld,
        *,
        integration: IntegrationData[gpu.Tensor] | None = None,
        body_count: int = 0,
        body_dofs: int = 6,
        rigid: RigidBodyStateData[gpu.Tensor] | None = None,
    ):
        super().__init__(self.channels)
        self.data = JointData()
        if integration is None or rigid is None:
            raise ValueError("Joint state requires integration and rigid state")
        self.rigid = rigid
        self.integration = integration
        self.body_dofs = body_dofs
        dofs = body_dofs
        affine = dofs == 12
        joints = world.model.joints
        self.data.count = count = len(joints)
        self.data.ids = gpu.tensor(
            [[j.parent, j.child, KINDS[JointKind(j.kind)]] for j in joints],
            dtype=gpu.int32,
        )
        self.data.frames = gpu.tensor(
            [
                [
                    [
                        np.r_[j.parent_position, j.parent_quaternion],
                        np.r_[j.child_position, j.child_quaternion],
                    ]
                    for j in joints
                ]
            ],
            dtype=gpu.float32,
        )
        self.data.params = gpu.tensor(
            [[[j.length_scale, j.stiffness, j.warmstart] for j in joints]],
            dtype=gpu.float32,
        )
        self.data.control = world.joint_control.view(1, count, 5)
        self.data.values = gpu.empty((1, count, 3))
        self.data.offsets, self.data.entries = incidence(
            self.data.ids[:, :2].contiguous(), body_count
        )
        if not affine:
            self.initialize()
        self.data.multiplier = gpu.zeros((1, count, 12), device="cuda")
        self.data.cross = gpu.empty((1, count, dofs, dofs))
        self.data.response = gpu.zeros((1, count, 13))
        self.data.error = gpu.zeros_like(self.data.multiplier)
        self.data.partial = gpu.zeros(
            (1, 2 * count, dofs * (dofs + 3) // 2), device="cuda"
        )
        if affine:
            diagnostic = gpu.zeros((1, 3), dtype="int32")
            self._call_state(JointPhase.INITIALIZE, diagnostic)
            with allow_host_comm(
                reason="Validate initial joint coordinates before capturing the solve"
            ):
                invalid = diagnostic.numpy().any()
            if invalid:
                raise ValueError("Singular affine joint frame")
        if world.joints_attached:
            self.data.values = world.joint_state.view(1, count, 3)
            self.data.multiplier = world.joint_multiplier.view(1, count, 12)
            self.data.error = world.joint_error.view(1, count, 12)
            return
        self._restore_initial_turns(joints)
        world.joint_state = self.data.values[0]
        world.joint_multiplier = self.data.multiplier[0]
        world.joint_error = self.data.error[0]
        world.joints_attached = True

    def _restore_initial_turns(self, joints: Sequence[JointModel]) -> None:
        # Select the atan2 branch nearest the initial URDF coordinate.
        references = [
            (i, j.initial_angle) for i, j in enumerate(joints) if j.initial_angle
        ]
        if not references:
            return
        with allow_host_comm(
            reason="Validate initial joint coordinates before capturing the solve"
        ):
            values = self.data.values.numpy()
        changed = False
        for ji, reference in references:
            angle = float(values[0, ji, 0])
            turns = round((reference - angle) / (2 * np.pi))
            if turns:
                values[0, ji, :2] = angle + turns * (2 * np.pi)
                changed = True
        if changed:
            self.data.values.copy_(values)

    def initialize(self):
        metadata = gpu.zeros(1, dtype=gpu.int32)
        pose = tensor(self.rigid.committed, "float32")
        ids, values = self.data.ids, self.data.values
        joint_kernels().joint_ops.kernel.initialize_6d(
            pose.as_cute(2),
            self.data.frames.as_cute(3),
            metadata.as_cute(0),
            ids.as_cute(1),
            values.as_cute(2),
            gpu.current_stream().native_handle,
        )
        with allow_host_comm(
            reason="Validate initial joint coordinates before capturing the solve"
        ):
            invalid = int(metadata.numpy()[0])
        if invalid:
            raise ValueError("Singular revolute joint frame")

    def _call_state(self, phase: JointPhase, diagnostic: gpu.Tensor) -> None:

        if phase in (JointPhase.INITIALIZE, JointPhase.BEGIN):
            pose = self.rigid.committed
        elif phase in (JointPhase.PREPARE, JointPhase.DUAL):
            pose = self.rigid.trial
        else:
            pose = self.rigid.anchor
        data, state = self.data, self.integration
        kernels = joint_kernels().joint_ops.kernel
        args = (
            pose.as_cute(2),
            diagnostic.as_cute(1),
            data.ids.as_cute(1),
            data.frames.as_cute(3),
            data.params.as_cute(2),
            data.values.as_cute(2),
            state.integers.as_cute(1),
            state.scalars.as_cute(1),
            state.status.as_cute(1),
            data.error.as_cute(2),
            data.multiplier.as_cute(2),
            data.control.as_cute(2),
            data.response.as_cute(2),
            data.partial.as_cute(2),
            data.cross.as_cute(3),
        )
        stream = gpu.current_stream().native_handle
        if self.public_io is not None and phase in (
            JointPhase.PREPARE,
            JointPhase.COMMIT,
        ):
            column, row = self.public_io
            kernels.joint_state_io(column, phase.value, self.body_dofs)(
                *args, row.as_cute(2), stream
            )
        else:
            kernels.joint_state(phase.value, self.body_dofs)(*args, stream)

    def bind_assembly(self, assembly: AssemblyData[gpu.Tensor]) -> None:
        self.assembly = assembly

    def begin(self):
        self._call_state(JointPhase.BEGIN, self.assembly.diagnostic)

    def prepare(self):
        self._call_state(JointPhase.PREPARE, self.assembly.diagnostic)

    def dual(self):
        self._call_state(JointPhase.DUAL, self.assembly.diagnostic)

    def commit(self):
        self._call_state(JointPhase.COMMIT, self.assembly.diagnostic)
