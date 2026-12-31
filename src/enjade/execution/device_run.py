"""GPU frame clocks, graph capture, replay, and optional trajectory recording."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import execution_kernels
from enjade.core.state import Lifetime, StateRecord

if TYPE_CHECKING:
    from enjade.core.data import IntegrationData
    from enjade.core.layout.assembly_data import PlaneStateData
    from enjade.core.layout.contact_data import ContactHistoryData
    from enjade.core.layout.joint_data import JointData
    from enjade.execution.episode import EpisodeBatch, EpisodeWorld


class FrameLoop(StateRecord, lifetime=Lifetime.CAPTURE):
    """One device clock, error latch, controller and set of recorded worlds."""

    advance: Callable[[], object]
    statuses: tuple[gpu.Tensor, ...]
    state: gpu.Tensor
    request: gpu.Tensor
    controller: tuple[Callable[[], object], ...]
    capacity: int
    call_begin: Callable[..., object]
    call_finish: Callable[..., object]
    call_latch: Callable[..., object]
    records: list[RunRecordingAlgo]
    stream: gpu.Stream | None

    def __init__(
        self,
        *,
        state: gpu.Tensor,
        request: gpu.Tensor,
        capacity: int,
        batches: Sequence[EpisodeBatch],
        worlds: Sequence[EpisodeWorld],
        advance: Callable[[], object],
        controller: tuple[Callable[[], object], ...],
    ):
        self.state = state
        self.request = request
        self.capacity = capacity
        self.statuses = tuple(w.count.view(1, 3) for w in worlds)
        self.advance = advance
        self.controller = controller
        kernels = execution_kernels().loop_control.kernel
        self.call_begin = kernels.run_begin
        self.call_finish = kernels.run_finish
        self.call_latch = kernels.run_latch
        self.records = []
        if self.capacity:
            for i, world in enumerate(worlds):
                batch = batches[i] if batches else None
                if batch is not None and batch.size != 1:
                    raise ValueError(
                        "Device recording requires independent PCGAlgo worlds"
                    )
                self.records.append(RunRecordingAlgo(world, batch, self))
        self.stream = gpu.conditional_stream()

    def _begin(self, handle: int):
        self.call_begin(
            self.state.cute_pointer,
            self.request.cute_pointer,
            self.state.strides[0],
            self.request.strides[0],
            handle,
            self.capacity,
            gpu.current_stream().native_handle,
        )

    def capture_loop(self):
        with gpu.conditional(
            gpu.ConditionalMode.WHILE, self.stream, self._begin
        ) as handle:
            self._frame()
            self.call_finish(
                self.state.cute_pointer,
                self.state.strides[0],
                handle,
                gpu.current_stream().native_handle,
            )

    def _frame(self):
        for status in self.statuses:
            status[:, 2:].zero_()
        for control in self.controller:
            control()
        self.advance()
        for status in self.statuses:
            self.call_latch(
                self.state.cute_pointer,
                status.cute_pointer,
                *status.shape,
                self.state.strides[0],
                *status.strides,
                gpu.current_stream().native_handle,
            )
        for record in self.records:
            record.record_frame(0)


class JointBuffers:
    """One captured generation. All three planes have contiguous [world, joint] layout."""

    def __init__(self, worlds: Sequence[EpisodeWorld], mode: str):
        if mode not in ("position", "effort"):
            raise ValueError("joint_io must be position or effort")
        self.column = 0 if mode == "position" else 2
        names = worlds[0].model.joint_names
        if not names or any(
            w.model.joint_names != names or len(w.model.joints) != len(names)
            for w in worlds
        ):
            raise ValueError("joint_io requires matching named joints in all worlds")
        self.planes = gpu.empty((3, len(worlds), len(names)))
        self.qpos, self.qvel, self.action = (self.planes[i] for i in range(3))
        self.controls: list[gpu.Tensor] = []
        for i, world in enumerate(worlds):
            self.qpos[i].copy_(world.joint_state[:, 0])
            self.qvel[i].copy_(world.joint_state[:, 2])
            self.action[i].copy_(world.joint_control[:, self.column])
            self.controls.append(world.joint_control.clone())
        self.initial = self.planes.clone()


class RunRecordingAlgo(StateRecord, lifetime=Lifetime.CAPTURE):
    integration: IntegrationData[gpu.Tensor] | None
    history: ContactHistoryData[gpu.Tensor] | None
    plane: PlaneStateData[gpu.Tensor] | None
    pose: gpu.Tensor | None
    joint: JointData[gpu.Tensor] | None
    run_state: gpu.Tensor
    call_record: Callable[..., object]
    call_summary: Callable[..., object]
    positions: gpu.Tensor
    poses: gpu.Tensor
    controls: gpu.Tensor
    joint_states: gpu.Tensor
    joint_errors: gpu.Tensor
    body_loads: gpu.Tensor
    body_forces: gpu.Tensor
    body_contacts: gpu.Tensor
    reactions: gpu.Tensor
    plane_load: gpu.Tensor

    samples: dict[str, gpu.Tensor]

    sources: list[gpu.BoundLaunch]
    origins: dict[str, tuple[gpu.Tensor, gpu.Tensor]]

    def __init__(self, world: EpisodeWorld, batch: EpisodeBatch | None, run: FrameLoop):
        self.integration = batch.integration if batch else None
        self.history = batch.contact_history if batch else None
        self.plane = batch.plane_data if batch else None
        self.run_state = run.state
        self.pose = (
            batch.rigid_data.committed
            if batch and batch.rigid_data is not None
            else None
        )
        self.joint = batch.joint_data if batch else None
        bodies = len(world.model.bodies)
        joints = len(world.model.joints)
        frames = run.capacity + 1
        from enjade.core.layout.mesh import tensor

        self.samples, self.sources, self.origins = {}, [], {}
        self.positions = gpu.empty(
            (
                frames,
                world.n if batch else len(world.motion_field("fluid").positions),
                3,
            )
        )
        records = execution_kernels().recording.kernel
        for domain in world.domains:
            for kind, view in domain.fields.items():
                if kind == "body":
                    continue
                if kind == "fem":
                    target = self.positions[:, world.model.material_slice("fem")]
                else:
                    src = view.positions
                    target = (
                        gpu.empty((frames, len(src), 3)) if batch else self.positions
                    )
                    self.origins[kind] = (
                        target[0],
                        tensor(view.origin.contiguous(), gpu.float32),
                    )
                    target[0].copy_(tensor(src.contiguous(), gpu.float32))
                    launch = (
                        records.record_float64
                        if src.dtype == "float64"
                        else records.record_float32
                    )
                    self.sources.append(
                        gpu.BoundLaunch(
                            launch,
                            src.as_cute(),
                            self.run_state.as_cute(),
                            target.as_cute(),
                        )
                    )
                for entity in domain.entities:
                    if entity.field == kind:
                        self.samples[entity.name] = target[:, entity.span]
        self.poses = gpu.empty(
            (frames, bodies, world.body_pose.shape[-1] if bodies else 7)
        )
        self.controls = gpu.empty((frames, joints, 5))
        self.joint_states = gpu.empty((frames, joints, 3))
        self.joint_errors = gpu.empty((frames, joints, 12))
        self.body_loads = gpu.empty((frames, bodies))
        self.body_forces = gpu.empty((frames, bodies, 3))
        self.body_contacts = gpu.empty((frames, bodies), dtype=gpu.int32)
        self.reactions = gpu.empty((frames, bodies, 5))
        self.plane_load = gpu.empty((frames, 1))
        kernels = execution_kernels().frame_capture.kernel
        self.call_record = kernels.run_record(bool(bodies), bool(joints))
        self.call_summary = kernels.run_summary

    def record_frame(self, initial: int):
        stream = gpu.current_stream().native_handle
        joint = self.joint
        if not initial:
            for record in self.sources:
                record()
        if self.integration is None:
            return
        motion = (
            self.integration.positions,
            self.positions,
            self.pose if self.pose is not None else self.poses,
            self.poses,
            joint.control if joint is not None else self.controls,
            self.controls,
            joint.values if joint is not None else self.joint_states,
            self.joint_states,
            joint.error if joint is not None else self.joint_errors,
            self.joint_errors,
            self.run_state,
        )
        self.call_record(*(t.as_cute() for t in motion), initial, stream)
        assert self.history is not None and self.plane is not None
        summary = (
            self.integration.integers,
            self.history.ids,
            self.history.weights,
            self.history.state,
            self.history.rows,
            self.history.control,
            self.plane.state,
            self.plane.active,
            self.plane.table,
            self.run_state,
            self.body_loads,
            self.body_forces,
            self.body_contacts,
            self.plane_load,
            self.reactions,
        )
        self.call_summary(*(t.as_cute() for t in summary), initial, stream)
