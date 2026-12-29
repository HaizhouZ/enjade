"""GPU frame clocks, graph capture, replay, and optional trajectory recording."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.state import (
    BindingOwner,
    Lifetime,
    StateRecord,
    binding_change,
    validate_layout,
)

from .episode import EpisodeReset, selection
from .lifecycle import CaptureKey, OwnedGraph, ordered
from .settings import iteration_count

if TYPE_CHECKING:
    from enjade.assembly.data import PlaneStateData
    from enjade.contact.data import ContactHistoryData
    from enjade.model.joint_state import JointData

    from .data import IntegrationData
    from .rod import CudaRod
    from .runtime import Simulation


class _FrameLoop(StateRecord, lifetime=Lifetime.CAPTURE):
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

    def __init__(self, *, state, request, capacity, batches, worlds, advance, controller):
        self.state = state
        self.request = request
        self.capacity = capacity
        self.statuses = tuple(w.count.view(1, 3) for w in worlds)
        self.advance = advance
        self.controller = controller
        kernels = programs().solver.run
        self.call_begin = kernels.begin
        self.call_finish = kernels.finish
        self.call_latch = kernels.latch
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

    def _begin(self, handle):
        self.call_begin(
            self.state.cute_pointer, self.request.cute_pointer,
            self.state.strides[0], self.request.strides[0], handle, self.capacity,
            gpu.current_stream().native_handle,
        )

    def _capture_loop(self):
        with gpu.conditional(gpu.ConditionalMode.WHILE, self.stream, self._begin) as handle:
            self._frame()
            self.call_finish(
                self.state.cute_pointer, self.state.strides[0], handle, gpu.current_stream().native_handle,
            )

    def _frame(self):
        for status in self.statuses:
            status[:, 2:].zero_()
        for control in self.controller:
            control()
        self.advance()
        for status in self.statuses:
            self.call_latch(
                self.state.cute_pointer, status.cute_pointer, *status.shape,
                self.state.strides[0], *status.strides, gpu.current_stream().native_handle,
            )
        for record in self.records:
            record._record(0)


class JointBuffers:
    """One captured generation. All three planes have contiguous [world, joint] layout."""

    def __init__(self, worlds, mode):
        if mode not in ("position", "effort"):
            raise ValueError("joint_io must be position or effort")
        self.column = 0 if mode == "position" else 2
        names = worlds[0].model.joint_names
        if not names or any(w.model.joint_names != names or len(w.model.joints) != len(names)
                            for w in worlds):
            raise ValueError("joint_io requires matching named joints in all worlds")
        self.planes = gpu.empty((3, len(worlds), len(names)))
        self.qpos, self.qvel, self.action = (self.planes[i] for i in range(3))
        self.controls = []
        for i, world in enumerate(worlds):
            self.qpos[i].copy_(world.joint_state[:, 0])
            self.qvel[i].copy_(world.joint_state[:, 2])
            self.action[i].copy_(world.joint_control[:, self.column])
            self.controls.append(world.joint_control.clone())
        self.initial = self.planes.clone()


class _RunGraph(OwnedGraph):
    def _acquire(self, run):
        run._check_current()
        run.simulation._access.acquire()
        run._clocks_aligned = None


class DeviceRunAlgo(BindingOwner):
    simulation: Simulation
    key: CaptureKey
    graph: gpu.Graph

    @property
    def _access(self):
        return self.simulation._access

    @property
    def previous_stream(self):
        return self.simulation._access.stream

    def validate_bindings(self) -> None:
        self._check_current()
        if len(self.loops) != len(self.state) or len(self.request) != len(self.loops):
            raise RuntimeError("Capture clocks and request buffers disagree")

    def __init__(self, simulation, *, controller=None, record=0, joint_io=None):
        if simulation.failed or simulation.time != 0:
            raise ValueError("Prepare device execution before advancing the simulation")
        if simulation.device_run is not None:
            raise ValueError("A device run already owns this simulation; reset first")
        if isinstance(record, bool) or not isinstance(record, int) or not 0 <= record < 2**31 - 1:
            raise ValueError("Record capacity must be a nonnegative int32")
        bind_world = getattr(controller, "bind_world", None)
        bind = getattr(controller, "bind", None)
        if controller is not None and not callable(bind_world) and not callable(bind):
            raise TypeError("A controller must implement bind_world or bind")
        simulation._check_ready()
        simulation._access.acquire()
        if joint_io is not None and controller is not None:
            from enjade.model.trajectory import IndependentJointTrajectories
            if joint_io != "position" or not isinstance(controller, IndependentJointTrajectories):
                raise ValueError("joint_io controllers require independent position trajectories")
        self.joint_io = JointBuffers(simulation.worlds, joint_io) if joint_io is not None else None
        self.simulation = simulation
        self.step_graph = simulation.graph
        # None means the last window has not yet been read back.
        self._clocks_aligned: bool | None = True
        self.batches = tuple(simulation.runtime_batches)
        self.capacity = record
        self._episode_reset: EpisodeReset | None = None
        self._articulation_reset = None
        self.controller = controller
        # A bind-only controller consumes one common clock. Never separate
        # worlds behind a cross-world dependency or an explicit serial request.
        self.independent = (simulation.num_envs > 1 and simulation.batch_execution == "concurrent"
                            and (controller is None or callable(bind_world)))
        count = simulation.num_envs if self.independent else 1
        self.state = gpu.zeros((count, 4), dtype=gpu.int32)
        self.request = gpu.ones(count, dtype=gpu.int32)
        self.loops, self.records = [], []
        for index in range(count):
            clock = self.state[index]
            if self.independent:
                batches = self.batches[index:index+1]

                advance = simulation._execution.frames[index]

            else:
                batches = self.batches
                advance = simulation._advance
            if controller is None:
                controls = ()
            elif callable(bind_world):
                indices = (index,) if self.independent else range(simulation.num_envs)
                if self.joint_io is None:
                    controls = tuple(call for i in indices for call in bind_world(simulation, i, clock))
                else:
                    controls = tuple(call for i in indices for call in bind_world(
                        simulation, i, clock, action=self.joint_io.action[i:i + 1]))
            else:
                assert callable(bind)
                controls = tuple(bind(simulation, clock))
            loop = _FrameLoop(
                state=clock, request=self.request[index:index + 1], capacity=record,
                batches=batches, advance=advance, controller=controls,
                worlds=(simulation.worlds[index],) if self.independent else simulation.worlds,
            )
            validate_layout(loop, Lifetime.CAPTURE)
            for recording in loop.records:
                validate_layout(recording, Lifetime.CAPTURE)
            self.loops.append(loop)
            self.records.extend(loop.records)
        simulation._execution.prepare()
        self._initial_pending = bool(self.records)
        if self._initial_pending:
            self._initial_graph = gpu.Graph()
            with self._initial_graph.capture():
                for recording in self.records:
                    recording._record(1)
        self._capture_frames()
        with binding_change(simulation, self):
            simulation._capture = self

    def _capture_frames(self):
        graph = _RunGraph(self)
        io = self.joint_io
        bound_joints = []
        try:
            if io is not None:
                for i, solver in enumerate(self.simulation._solvers):
                    joint = solver.joint
                    if joint is None:
                        raise ValueError("joint_io requires a joint solver in every world")
                    joint.public_io = (io.column, io.planes[:, i:i + 1, :])
                    bound_joints.append(joint)
            with graph.capture():
                self.simulation._dispatch(tuple(loop._capture_loop for loop in self.loops))
        finally:
            for joint in bound_joints:
                joint.public_io = None
        self.key = CaptureKey.record(self.simulation)
        self.graph = graph
        self.simulation._access.stream = gpu.current_stream()

    def _check_owner(self):
        if self.simulation.device_run is not self or self.key.generation is not self.simulation._generation:
            raise RuntimeError("Device graph invalidated; reset and capture again")

    def _check_current(self):
        self._check_owner()
        self._access.check()
        if not self.key.current(self.simulation):
            raise RuntimeError("Device graph invalidated; reset and capture again")

    def _settle(self):
        """Publish outstanding results only at a host reconfiguration boundary."""
        if self._clocks_aligned is None:
            self.result()
        else:
            self.simulation._access.wait()

    def set_global_ccd(self, enabled: bool):
        """Switch anchor acceptance between frames without rebuilding world state."""
        self._check_current()
        sim = self.simulation
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError("Global CCD requires a boolean")
        enabled = bool(enabled)
        if enabled == sim._using_ccd:
            return
        if (sim._bound_options.outer_speed or sim._bound_options.inner_rtol or sim._bound_options.audit_contact_queues):
            raise ValueError("Live global CCD switching requires fixed budgets and no mesh queue audit")
        if sim._bound_options.refinement:
            raise ValueError("Live truncation requires a healthy, non-refinement solver")
        with sim._edit_bindings(*sim._solvers, *sim.worlds):
            sim._using_ccd = enabled
            for owner in sim._solvers:
                owner.select_ccd(enabled)
            for world in sim.worlds:
                world._using_ccd = enabled

    def set_iteration_budget(self, *, outer: int, inner: int):
        """Change solver budgets between launches while retaining simulation state."""
        self._check_current()
        outer = iteration_count("outer", outer)
        inner = iteration_count("inner", inner)
        sim = self.simulation
        old_inner = sim._bound_options.inner
        if (outer, inner) == (sim.sweeps, old_inner):
            return
        if any(owner.refinement is not None for owner in sim._solvers):
            raise ValueError("Live budget edits require a non-refinement solver")
        options = replace(sim._bound_options, inner=inner)
        sim._set_iteration_budget(outer, options)
        object.__setattr__(sim.solver_options, "inner", inner)

    def bind_contact_wrench(self, assignment):
        """Bind the latest mesh and plane contact resultant per assigned rigid body."""
        from .contact_wrench import ContactWrench
        self._check_current()
        return ContactWrench(self, assignment)

    def bind_articulation_reset(self):
        """Bind writable DLPack staging buffers for a homogeneous 6D robot batch."""
        from .episode import ArticulationReset
        self._check_current()
        if self._articulation_reset is None:
            self._articulation_reset = ArticulationReset(self)
        return self._articulation_reset

    def _reset_plan(self) -> EpisodeReset:
        if self._episode_reset is None:
            self._episode_reset = EpisodeReset(self.simulation, self)
        return self._episode_reset

    @property
    @ordered
    def reset_mask(self) -> gpu.Tensor:
        """Writable CUDA boolean vector for reset(mask=...). Supports DLPack."""
        self._check_current()
        if not self.independent and self.simulation.num_envs > 1:
            raise ValueError("A shared clock requires resetting all worlds together")
        return self._reset_plan().done

    @ordered
    def reset(self, env_ids=None, *, mask=None):
        """Restart selected episodes without discarding the captured solver.

        Omitting both selectors resets all environments in place. CUDA masks
        use one entry per independent world. Read clocks with result().
        """
        self._check_owner()
        sim = self.simulation
        if self.key != CaptureKey.record(sim):
            raise RuntimeError("Device graph invalidated; reset and capture again")
        selected = selection(sim, env_ids, mask)
        if not isinstance(selected, gpu.Tensor) and not selected.any():
            return self
        if not self.independent and sim.num_envs > 1:
            if isinstance(selected, gpu.Tensor) or not selected.all():
                raise ValueError("A shared clock requires resetting all worlds together")
        if sim._materials_changed():
            self._settle()
            if sim._refresh_materials(sim._material_edits(selected)):
                self._capture_frames()
            else:
                if self.step_graph is not None and self.step_graph.key == self.key:
                    self.step_graph.key = CaptureKey.record(sim)
                self.key = CaptureKey.record(sim)
        self._reset_plan().launch(selected, self)
        sim._last_warning_check = 0
        self._clocks_aligned = None
        return self

    def launch(self, steps):
        """Enqueue one common window or one nonnegative length per world."""
        self._check_current()
        if isinstance(steps, (int, np.integer)) and not isinstance(steps, (bool, np.bool_)):
            if not 0 < steps < 2**31:
                raise ValueError("Steps must be a positive int32")
            return self._enqueue(int(steps))
        if not self.independent:
            raise ValueError("A shared clock requires one positive int32 step count")
        if isinstance(steps, gpu.Tensor):
            # The device begin kernel rejects a negative count for just that world.
            if (steps.shape != self.request.shape or steps.device != self.request.device
                    or steps.dtype != gpu.int32 or not steps.is_contiguous()):
                raise ValueError("Expected a contiguous CUDA int32 window vector")
            return self._enqueue(steps)
        if not isinstance(steps, (tuple, list, np.ndarray)) or (
            isinstance(steps, np.ndarray) and steps.ndim != 1
        ) or len(steps) != len(self.loops) or any(
            isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
            or not 0 <= int(n) < 2**31 for n in steps
        ):
            raise ValueError("Expected one nonnegative int32 step count per world")
        return self._enqueue(tuple(map(int, steps)))

    @ordered
    def _enqueue(self, steps):
        if self._initial_pending:
            self._initial_graph.replay()
            self._initial_pending = False
        if isinstance(steps, gpu.Tensor):
            self.request.copy_(steps)
        elif isinstance(steps, int):
            self.request.fill_(steps)
        else:
            for index, count in enumerate(steps):
                self.request[index:index + 1].fill_(count)
        self.graph.replay()
        return self

    def result(self):
        """Return each world's clock and first error. Time is the common prefix."""
        # A settings edit can forbid the next launch without erasing the last one.
        self._check_owner()
        try:
            self._access.wait()
            states = self.state.numpy()
        except gpu.CudaExecutionError as exc:
            self._access.record_failure("DeviceRunAlgo.result", exc)
            raise
        completed = int(states[:, 1].min())
        error = int(np.bitwise_or.reduce(states[:, 2]))
        sim = self.simulation
        sim._set_frame(completed, states[:, 1] if self.independent else None)
        sim.failed = bool(error)
        self._clocks_aligned = not self.independent or bool(np.all(states[:, 1] == completed))
        if not error and sim._warning_interval and self._clocks_aligned:
            sim._check_confinement(completed)
        fields = ("remaining", "completed", "error", "failed_frame")
        clocks = [dict(zip(fields, row.tolist(), strict=True)) for row in states]
        if not self.independent:
            return clocks[0]
        return {"completed": completed, "error": error, "worlds": clocks}


class RunRecordingAlgo(StateRecord, lifetime=Lifetime.CAPTURE):
    integration: IntegrationData[gpu.Tensor] | None
    history: ContactHistoryData[gpu.Tensor] | None
    plane: PlaneStateData[gpu.Tensor] | None
    pose: gpu.Tensor | None
    joint: JointData | None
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

    _samples: dict
    _fem: dict

    sources: dict
    origins: dict
    record_sample: Callable[..., object]
    rod: CudaRod | None

    @property
    def samples(self):
        if not self._fem:
            return self._samples
        from enjade.model.fem_topology import fem_samples

        result = self._samples.copy()
        for name, (access, span, first, events, budget) in self._fem.items():
            access.acquire()
            result[name] = fem_samples(self.positions, span, first, events, budget)
        return result

    def __init__(self, world, batch, run):
        self.integration = batch.integration if batch else None
        self.history = batch.contact_history if batch else None
        self.plane = batch.plane_data if batch else None
        self.run_state = run.state
        self.pose = batch.rigid_data.committed if batch and batch.rigid_data is not None else None
        self.joint = batch.joint_data if batch else None
        bodies = len(world.model.bodies)
        joints = len(world.model.joints)
        frames = run.capacity + 1
        self._samples, self._fem, self.sources, self.origins = {}, {}, {}, {}
        self.rod = world.rod
        if batch is not None:
            self.positions = gpu.empty((frames, world.n, 3))
        for name in world.model.assets or world.model.shell_names:
            kind, span = world.model.sample_layout(name)
            if kind == "fem":
                topology = world.fem_topology
                if topology is None:
                    self._samples[name] = self.positions[:, span]
                else:
                    self._fem[name] = (world._access, span, topology.span.start, topology.events, world.mesh_budget)
                continue
            if kind not in self.sources:
                if kind == "rod":
                    source = world.rod.nodes
                    origin = gpu.empty((len(source), 3))
                    world.rod.record(world.rod.initial, origin)
                elif kind == "mpm":
                    source, origin = world.mpm.x, world.mpm.initial_x
                else:
                    flow = world.flow
                    source = flow.x
                    origin = flow.initial[0]
                target = gpu.empty((frames, len(source), 3))
                self.sources[kind] = source, target
                self.origins[kind] = target[0], origin
                if batch is None:
                    self.positions = target
            self._samples[name] = self.sources[kind][1][:, span]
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
        kernels = programs().solver.run
        self.call_record = kernels.record(bool(bodies), bool(joints))
        self.call_summary = kernels.summary
        self.record_sample = kernels.record(False, False)

    def _record(self, initial):
        stream = gpu.current_stream().native_handle
        joint = self.joint
        for kind, (src, dst) in self.sources.items():
            if kind == "rod":
                assert self.rod is not None
                self.rod.record(src, dst, self.run_state, initial)
            else:
                motion = (src.view(1, len(src), 3), dst, self.poses, self.poses,
                          self.controls, self.controls, self.joint_states, self.joint_states,
                          self.joint_errors, self.joint_errors, self.run_state)
                self.record_sample(*(t.as_cute() for t in motion), initial, stream)
        if self.integration is None:
            return
        motion = (
            self.integration.positions, self.positions,
            self.pose if self.pose is not None else self.poses, self.poses,
            joint.control if joint is not None else self.controls, self.controls,
            joint.values if joint is not None else self.joint_states, self.joint_states,
            joint.error if joint is not None else self.joint_errors, self.joint_errors,
            self.run_state,
        )
        self.call_record(*(t.as_cute() for t in motion), initial, stream)
        assert self.history is not None and self.plane is not None
        summary = (
            self.integration.integers, self.history.ids, self.history.weights,
            self.history.state, self.history.rows, self.history.control,
            self.plane.state, self.plane.active, self.plane.table, self.run_state,
            self.body_loads, self.body_forces, self.body_contacts, self.plane_load, self.reactions,
        )
        self.call_summary(*(t.as_cute() for t in summary), initial, stream)
