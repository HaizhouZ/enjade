"""GPU frame clocks, graph capture, replay, and optional trajectory recording."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, Self, TypedDict, TypeGuard

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike, NDArray

from enjade.api import bindings
from enjade.backend import runtime as gpu
from enjade.core.contracts import matches, setting_value
from enjade.core.lifecycle import CaptureKey, OwnedGraph, ordered
from enjade.core.state import BindingOwner, Lifetime, validate_layout
from enjade.execution.device_run import FrameLoop, JointBuffers, RunRecordingAlgo
from enjade.execution.episode import EpisodeReset, selection
from enjade.execution.settings import iteration_count

if TYPE_CHECKING:
    from enjade.api.simulation import Simulation
    from enjade.core.capabilities import JointStages
    from enjade.execution.episode import ArticulationReset


class ClockResult(TypedDict):
    remaining: int
    completed: int
    error: int
    failed_frame: int


class IndependentResult(TypedDict):
    completed: int
    error: int
    worlds: list[ClockResult]


class _SharedController(Protocol):
    def bind(
        self, simulation: Simulation, clock: gpu.Tensor, /
    ) -> Iterable[Callable[[], object]]: ...


class _WorldController(Protocol):
    def bind_world(
        self, simulation: Simulation, index: int, clock: gpu.Tensor, /
    ) -> Iterable[Callable[[], object]]: ...


type Controller = _SharedController | _WorldController


def _world_controller(value: object) -> TypeGuard[_WorldController]:
    return callable(getattr(value, "bind_world", None))


def _shared_controller(value: object) -> TypeGuard[_SharedController]:
    return callable(getattr(value, "bind", None))


class _RunGraph(OwnedGraph["DeviceRunAlgo"]):
    def _acquire(self, run: DeviceRunAlgo) -> None:
        run.check_current()
        run.simulation.stream_order.acquire()
        run.invalidate_clock_alignment()


class DeviceRunAlgo(BindingOwner):
    simulation: Simulation
    key: CaptureKey
    graph: gpu.Graph

    @property
    def stream_order(self):
        return self.simulation.stream_order

    @property
    def previous_stream(self):
        return self.simulation.stream_order.stream

    def validate_bindings(self) -> None:
        self.check_current()
        if len(self.loops) != len(self.state) or len(self.request) != len(self.loops):
            raise RuntimeError("Capture clocks and request buffers disagree")

    def __init__(
        self,
        simulation: Simulation,
        *,
        controller: Controller | None = None,
        record: int = 0,
        joint_io: str | None = None,
    ) -> None:
        if simulation.failed or simulation.time != 0:
            raise ValueError("Prepare device execution before advancing the simulation")
        if simulation.device_run is not None:
            raise ValueError("A device run already owns this simulation; reset first")
        if (
            isinstance(record, bool)
            or not matches(record, int)
            or not 0 <= record < 2**31 - 1
        ):
            raise ValueError("Record capacity must be a nonnegative int32")
        bind_world = controller.bind_world if _world_controller(controller) else None
        bind = controller.bind if _shared_controller(controller) else None
        if controller is not None and not callable(bind_world) and not callable(bind):
            raise TypeError("A controller must implement bind_world or bind")
        simulation.check_ready()
        simulation.stream_order.acquire()
        from enjade.execution.trajectory import IndependentJointTrajectories

        if (
            joint_io is not None
            and controller is not None
            and (
                joint_io != "position"
                or not isinstance(controller, IndependentJointTrajectories)
            )
        ):
            raise ValueError(
                "joint_io controllers require independent position trajectories"
            )
        self.joint_io = (
            JointBuffers(simulation.worlds, joint_io) if joint_io is not None else None
        )
        self.simulation = simulation
        self.step_graph = simulation.graph
        # None means the last window has not yet been read back.
        self._clocks_aligned: bool | None = True
        self.batches = tuple(simulation.runtime_batches)
        self.capacity = record
        self._episode_reset: EpisodeReset | None = None
        self.articulation_reset: ArticulationReset | None = None
        self.controller = controller
        # A bind-only controller consumes one common clock. Never separate
        # worlds behind a cross-world dependency or an explicit serial request.
        self.independent = (
            simulation.num_envs > 1
            and simulation.batch_execution == "concurrent"
            and (controller is None or callable(bind_world))
        )
        count = simulation.num_envs if self.independent else 1
        self.state = gpu.zeros((count, 4), dtype=gpu.int32)
        self.request = gpu.ones(count, dtype=gpu.int32)
        self.loops: list[FrameLoop] = []
        self.records: list[RunRecordingAlgo] = []
        for index in range(count):
            clock = self.state[index]
            if self.independent:
                batches = self.batches[index : index + 1]

                advance = simulation.execution.frames[index]

            else:
                batches = self.batches

                def advance() -> None:
                    simulation.execution.dispatch(
                        simulation.execution.frames,
                        concurrent=simulation.batch_execution == "concurrent",
                    )

            controls: tuple[Callable[[], object], ...]
            if controller is None:
                controls = ()
            elif callable(bind_world):
                indices = (index,) if self.independent else range(simulation.num_envs)
                if self.joint_io is None:
                    controls = tuple(
                        call
                        for i in indices
                        for call in bind_world(simulation, i, clock)
                    )
                else:
                    assert isinstance(controller, IndependentJointTrajectories)
                    controls = tuple(
                        call
                        for i in indices
                        for call in controller.bind_world(
                            simulation, i, clock, action=self.joint_io.action[i : i + 1]
                        )
                    )
            else:
                assert callable(bind)
                controls = tuple(bind(simulation, clock))
            loop = FrameLoop(
                state=clock,
                request=self.request[index : index + 1],
                capacity=record,
                batches=batches,
                advance=advance,
                controller=controls,
                worlds=(simulation.worlds[index],)
                if self.independent
                else simulation.worlds,
            )
            validate_layout(loop, Lifetime.CAPTURE)
            for recording in loop.records:
                validate_layout(recording, Lifetime.CAPTURE)
            self.loops.append(loop)
            self.records.extend(loop.records)
        simulation.execution.prepare()
        for recording in self.records:
            recording.record_frame(1)
        self.capture_frames()

    def capture_frames(self):
        graph = _RunGraph(self)
        io = self.joint_io
        bound_joints: list[JointStages] = []
        try:
            if io is not None:
                for i, solver in enumerate(self.simulation.execution.solvers):
                    joint = solver.joint
                    if joint is None:
                        raise ValueError(
                            "joint_io requires a joint solver in every world"
                        )
                    joint.public_io = (io.column, io.planes[:, i : i + 1, :])
                    bound_joints.append(joint)
            graph.capture(
                lambda: self.simulation.execution.dispatch(
                    tuple(loop.capture_loop for loop in self.loops),
                    concurrent=self.simulation.batch_execution == "concurrent",
                )
            )
        finally:
            for joint in bound_joints:
                joint.public_io = None
        self.key = CaptureKey.record(self.simulation)
        self.graph = graph
        self.simulation.stream_order.stream = gpu.current_stream()

    def _check_owner(self):
        if (
            self.simulation.device_run is not self
            or self.key.generation is not self.simulation.capture_generation
        ):
            raise RuntimeError("Device graph invalidated; reset and capture again")

    def invalidate_clock_alignment(self):
        self._clocks_aligned = None

    def check_current(self):
        self._check_owner()
        self.stream_order.check()
        if not self.key.current(self.simulation):
            raise RuntimeError("Device graph invalidated; reset and capture again")

    def settle(self):
        """Publish outstanding results only at a host reconfiguration boundary."""
        if self._clocks_aligned is None:
            self.result()
        else:
            self.simulation.stream_order.wait()

    def set_global_ccd(self, enabled: bool):
        """Switch anchor acceptance between frames without rebuilding world state."""
        self.check_current()
        sim = self.simulation
        setting_value(enabled, (bool, np.bool_), "Global CCD requires a boolean")
        enabled = bool(enabled)
        if enabled == sim.using_ccd:
            return
        if (
            sim.bound_options.outer_speed
            or sim.bound_options.inner_rtol
            or sim.bound_options.audit_contact_queues
        ):
            raise ValueError(
                "Live global CCD switching requires fixed budgets and no mesh queue audit"
            )
        if sim.bound_options.refinement:
            raise ValueError(
                "Live truncation requires a healthy, non-refinement solver"
            )
        with bindings.edit_bindings(sim, *sim.execution.solvers, *sim.worlds):
            sim.using_ccd = enabled
            for owner in sim.execution.solvers:
                owner.select_ccd(enabled)
            for world in sim.worlds:
                world.using_ccd = enabled

    def set_iteration_budget(self, *, outer: int, inner: int):
        """Change solver budgets between launches while retaining simulation state."""
        self.check_current()
        outer = iteration_count("outer", outer)
        inner = iteration_count("inner", inner)
        sim = self.simulation
        old_inner = sim.bound_options.inner
        if (outer, inner) == (sim.sweeps, old_inner):
            return
        if any(owner.refinement is not None for owner in sim.execution.solvers):
            raise ValueError("Live budget edits require a non-refinement solver")
        options = replace(sim.bound_options, inner=inner)
        bindings.set_iteration_budget(sim, outer, options)
        object.__setattr__(sim.solver_options, "inner", inner)

    def bind_contact_wrench(self, assignment: ArrayLike):
        """Bind the latest mesh and plane contact resultant per assigned rigid body."""
        from enjade.execution.contact_wrench import ContactWrench

        self.check_current()
        worlds = self.simulation.worlds
        bodies = len(worlds[0].model.bodies)
        if not bodies:
            raise ValueError("Contact reduction requires rigid bodies")
        inputs: list[tuple[dict[str, gpu.Tensor], gpu.Tensor, gpu.Tensor]] = []
        for w in worlds:
            if (
                len(w.model.bodies) != bodies
                or w.model.contact.reference_area
                or w.model.analytic_collision
                or w.contact_sites is not None
            ):
                raise ValueError(
                    "Contact reduction requires matching uncompressed mesh bodies"
                )
            owners = w.model.data.vertex_body
            assert isinstance(owners, gpu.Tensor)
            inputs.append(
                (
                    w.contact_snapshot(device="cuda", forces_only=True),
                    owners,
                    w.position_data,
                )
            )
        return ContactWrench(self.check_current, bodies, inputs, assignment)

    def bind_articulation_reset(self) -> ArticulationReset:
        """Bind writable DLPack staging buffers for a homogeneous 6D robot batch."""
        from enjade.execution.episode import ArticulationReset

        self.check_current()
        if self.articulation_reset is None:
            self.articulation_reset = ArticulationReset(self)
        return self.articulation_reset

    def reset_plan(self) -> EpisodeReset:
        if self._episode_reset is None:
            self._episode_reset = EpisodeReset(self.simulation, self)
        return self._episode_reset

    @property
    @ordered
    def reset_mask(self) -> gpu.Tensor:
        """Writable CUDA boolean vector for reset(mask=...). Supports DLPack."""
        self.check_current()
        if not self.independent and self.simulation.num_envs > 1:
            raise ValueError("A shared clock requires resetting all worlds together")
        return self.reset_plan().done

    @ordered
    def reset(
        self,
        env_ids: ArrayLike | gpu.Tensor | None = None,
        *,
        mask: ArrayLike | gpu.Tensor | None = None,
    ) -> Self:
        """Restart selected episodes without discarding the captured solver.

        Omitting both selectors resets all environments in place. CUDA masks
        use one entry per independent world. Read clocks with result().
        """
        self._check_owner()
        sim = self.simulation
        if self.key != CaptureKey.record(sim):
            raise RuntimeError("Device graph invalidated; reset and capture again")
        selected = selection(
            sim.num_envs, sim.worlds[0].position_data.device, env_ids, mask
        )
        if not isinstance(selected, gpu.Tensor) and not selected.any():
            return self
        if (
            not self.independent
            and sim.num_envs > 1
            and (isinstance(selected, gpu.Tensor) or not selected.all())
        ):
            raise ValueError("A shared clock requires resetting all worlds together")
        if sim.materials_changed():
            self.settle()
            if bindings.refresh_materials(sim, bindings.material_edits(sim, selected)):
                self.capture_frames()
            else:
                if self.step_graph is not None and self.step_graph.key == self.key:
                    self.step_graph.key = CaptureKey.record(sim)
                self.key = CaptureKey.record(sim)
        self.reset_plan().launch(selected, self)
        sim.reset_warning_clock()
        self._clocks_aligned = None
        return self

    def launch(
        self,
        steps: int
        | np.int8
        | np.int16
        | np.int32
        | np.uint8
        | np.uint16
        | np.uint32
        | np.uint64
        | np.int64
        | gpu.Tensor
        | tuple[int, ...]
        | list[int]
        | NDArray[np.generic],
    ) -> Self:
        """Enqueue one common window or one nonnegative length per world."""
        self.check_current()
        if isinstance(steps, (int, np.integer)) and not isinstance(
            steps, (bool, np.bool_)
        ):
            if not 0 < steps < 2**31:
                raise ValueError("Steps must be a positive int32")
            return self._enqueue(int(steps))
        if not self.independent:
            raise ValueError("A shared clock requires one positive int32 step count")
        if isinstance(steps, gpu.Tensor):
            # The device begin kernel rejects a negative count for just that world.
            if (
                steps.shape != self.request.shape
                or steps.device != self.request.device
                or steps.dtype != gpu.int32
                or not steps.is_contiguous()
            ):
                raise ValueError("Expected a contiguous CUDA int32 window vector")
            return self._enqueue(steps)
        if (
            not isinstance(steps, (tuple, list, np.ndarray))
            or (isinstance(steps, np.ndarray) and steps.ndim != 1)
            or len(steps) != len(self.loops)
            or any(
                isinstance(n, (bool, np.bool_))
                or not isinstance(n, (int, np.integer))
                or not 0 <= n < 2**31
                for n in steps
            )
        ):
            raise ValueError("Expected one nonnegative int32 step count per world")
        return self._enqueue(tuple(map(int, steps)))

    @ordered
    def _enqueue(self, steps: int | gpu.Tensor | tuple[int, ...]) -> Self:
        if isinstance(steps, gpu.Tensor):
            self.request.copy_(steps)
        elif isinstance(steps, int):
            self.request.fill_(steps)
        else:
            for index, count in enumerate(steps):
                self.request[index : index + 1].fill_(count)
        self.graph.replay()
        return self

    def result(self) -> ClockResult | IndependentResult:
        """Return each world's clock and first error. Time is the common prefix."""
        # A settings edit can forbid the next launch without erasing the last one.
        self._check_owner()
        try:
            self.stream_order.wait()
            with allow_host_comm(
                reason="Collect accepted clocks and device errors on result request"
            ):
                states = self.state.numpy(expected=np.int32)
        except gpu.CudaExecutionError as exc:
            self.stream_order.record_failure("DeviceRunAlgo.result", exc)
            raise
        completed = int(states[:, 1].min())
        error = int(np.bitwise_or.reduce(states[:, 2]))
        sim = self.simulation
        sim.publish_frame(completed, states[:, 1] if self.independent else None)
        sim.failed = bool(error)
        self._clocks_aligned = not self.independent or bool(
            np.all(states[:, 1] == completed)
        )
        if not error and self._clocks_aligned:
            sim.check_confinement(completed)
        with allow_host_comm(
            reason="Collect accepted clocks and device errors on result request"
        ):
            clocks: list[ClockResult] = [
                {
                    "remaining": int(row[0]),
                    "completed": int(row[1]),
                    "error": int(row[2]),
                    "failed_frame": int(row[3]),
                }
                for row in states
            ]
        if not self.independent:
            return clocks[0]
        return {"completed": completed, "error": error, "worlds": clocks}
