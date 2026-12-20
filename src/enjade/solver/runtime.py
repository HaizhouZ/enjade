# ruff: noqa: E741
"""Continuous deformable simulation using native CuTe kernels.

CUDA owns storage and transfers; the execution owner manages CUDA graphs.
"""

from __future__ import annotations

import logging
import time
import warnings
import weakref
from dataclasses import dataclass, field as dataclass_field, replace
from collections.abc import Callable
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

import numpy as np
import numpy.typing as npt
from cutlass import cute

from enjade.solver.data import IntegrationData

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.contact.data import ContactSites
from enjade.model.mesh import (
    equal,
    tensor,
    validate_array,
)


class RuntimeBatch:
    worlds: list[World]
    size: int
    local_data: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
    plane_data: PlaneStateData[gpu.Tensor]
    contact_history: ContactHistoryData[gpu.Tensor]
    contact_inputs: gpu.Tensor
    rigid_data: RigidBodyStateData | None
    joint_data: JointData | None
    integration: IntegrationData[gpu.Tensor]
    planes: gpu.Tensor
    degrees: gpu.Tensor
    cursor: gpu.Tensor
    rigid_geometry_cache: dict

    def __init__(self, worlds):
        self.worlds = worlds
        self.rigid_data = None
        self.joint_data = None
        self.size = len(worlds)
        w = worlds[0]
        n = w.n
        self.planes = w.planes.view(1, *w.planes.shape)
        self.degrees = w.degrees.view(1, n + 1)
        self.cursor = w.cursor.view(1, n)
        self.integration = IntegrationData()
        self.integration.integers = w.integers.view(self.size, w.ni)
        self.integration.scalars = w.scalars.view(self.size, w.nf)
        self.integration.positions = w.position_data.view(self.size, n, 3)
        self.integration.displacement = w.displacement.view(self.size, n, 3)
        self.integration.factors = w.factors.view(self.size, n)
        self.integration.velocity = w.velocity.view(1, n, 3)
        self.integration.force = w.force.view(1, n, 3)
        self.integration.target = w.target.view(1, n, 3)
        self.integration.gravity = w.gravity.view(1, 3)
        self.integration.status = w.count.view(1, 3)
        self.integration.keys = w.keys.view(1, w.cap, 2)
        self.integration.settings = w.settings.view(1, *w.settings.shape)




if TYPE_CHECKING:
    from ._schedule.search import MeshSearch
    from enjade.common.viewer import Viewer
    from enjade.model.modeling import SceneCfg
    from enjade.assembly.plan import CompactMaterialData
    from enjade.assembly.data import PlaneHistoryData, PlaneStateData
    from enjade.assembly.local_step import CompactLocalData
    from enjade.common.prepare import InitializationAlgo
    from enjade.contact.data import ContactHistoryData
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.model.joint_state import JointData
    from enjade.model.scene import Model
    from enjade.solver.dual_state_step import DualStateSolve


class _FrameLoop:
    """One device clock, error latch, controller and set of recorded worlds."""

    advance: Callable[[], object]
    batches: tuple[RuntimeBatch, ...]
    state: gpu.Tensor
    request: gpu.Tensor
    controller: tuple[Callable[[], object], ...]
    capacity: int
    call_begin: Callable[..., object]
    call_finish: Callable[..., object]
    call_latch: Callable[..., object]
    records: list[RunRecordingAlgo]
    stream: gpu.Stream

    def __init__(self, *, state, request, capacity, batches, advance, controller):
        self.state = state
        self.request = request
        self.capacity = capacity
        self.batches = batches
        self.advance = advance
        self.controller = controller
        kernels = programs().solver.run
        self.call_begin = kernels.begin
        self.call_finish = kernels.finish
        self.call_latch = kernels.latch
        self.records = []
        if self.capacity:
            for batch in self.batches:
                if batch.size != 1:
                    raise ValueError(
                        "Device recording requires independent PCGAlgo worlds"
                    )
                self.records.append(RunRecordingAlgo(batch, self))
        self.stream = gpu.Stream()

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
        for batch in self.batches:
            status = batch.integration.status
            status[:, 2:].zero_()
        for control in self.controller:
            control()
        self.advance()
        for batch in self.batches:
            status = batch.integration.status
            self.call_latch(
                self.state.cute_pointer, status.cute_pointer, *status.shape,
                self.state.strides[0], *status.strides, gpu.current_stream().native_handle,
            )
        for record in self.records:
            record._record(0)


class DeviceRunAlgo:
    simulation: Simulation
    revisions: tuple[int, ...]
    settings: tuple[float, int, str]
    graph: gpu.Graph
    previous_stream: gpu.Stream

    def __init__(self, simulation, *, controller=None, record=0):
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
        self.simulation = simulation
        self.batches = tuple(simulation.runtime_batches)
        self.revisions = tuple(w.material_revision for w in simulation.worlds)
        self.settings = self._settings()
        self.capacity = record
        self.controller = controller
        # A bind-only controller consumes one common clock. Never separate
        # worlds behind a cross-world dependency or an explicit serial request.
        self.independent = (len(self.batches) > 1 and simulation.batch_execution == "concurrent"
                            and (controller is None or callable(bind_world)))
        count = len(self.batches) if self.independent else 1
        self.state = gpu.zeros((count, 4), dtype=gpu.int32)
        self.request = gpu.ones(count, dtype=gpu.int32)
        self.loops, self.records = [], []
        for index in range(count):
            clock = self.state[index]
            if self.independent:
                batches = (self.batches[index],)

                def advance(owner=simulation._solvers[index]):
                    owner.advance(simulation.sweeps)

            else:
                batches = self.batches
                advance = simulation._advance
            if controller is None:
                controls = ()
            elif callable(bind_world):
                indices = (index,) if self.independent else range(len(self.batches))
                controls = tuple(call for i in indices for call in bind_world(simulation, i, clock))
            else:
                controls = tuple(bind(simulation, clock))
            loop = _FrameLoop(
                state=clock, request=self.request[index:index + 1], capacity=record,
                batches=batches, advance=advance, controller=controls,
            )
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
        self.previous_stream = gpu.current_stream()
        simulation.device_run = self

    def _capture_frames(self):
        graph = gpu.Graph()
        with graph.capture():
            self.simulation._dispatch(tuple(loop._capture_loop for loop in self.loops))
        self.graph = graph

    def _settings(self):
        sim = self.simulation
        return sim.dt, sim.sweeps, sim.batch_execution

    def _check_current(self):
        if (
            self.simulation.device_run is not self
            or tuple(self.simulation.runtime_batches) != self.batches
            or tuple(w.material_revision for w in self.simulation.worlds)
            != self.revisions
            or self._settings() != self.settings
        ):
            raise RuntimeError("Device graph invalidated; reset and capture again")

    def set_global_ccd(self, enabled: bool):
        """Switch anchor acceptance between frames without rebuilding world state."""
        self._check_current()
        sim = self.simulation
        if enabled == sim._using_ccd:
            return
        if (sim.pcg_options.outer_speed or sim.pcg_options.inner_rtol or sim.pcg_options.audit_contact_queues):
            raise ValueError("Live global CCD switching requires fixed budgets and no mesh queue audit")
        if sim.failed or sim.pcg_options.refinement:
            raise ValueError("Live truncation requires a healthy, non-refinement solver")
        self.previous_stream.synchronize()
        previous = [(owner.accept, owner.final_accept) for owner in sim._solvers]
        reports = []
        try:
            if enabled:
                from enjade.contact.global_ccd import bind
                for owner, batch in zip(sim._solvers, self.batches, strict=True):
                    reports.append(bind(owner, batch.worlds[0].model, sim.pcg_options.record_dat_stats))
            else:
                callbacks, reports = sim._saved_dat
                for owner, pair in zip(sim._solvers, callbacks, strict=True):
                    owner.accept, owner.final_accept = pair
            self._capture_frames()
        except Exception:
            for owner, pair in zip(sim._solvers, previous, strict=True):
                owner.accept, owner.final_accept = pair
            raise
        if enabled:
            sim._saved_dat = previous, sim._dat_reports
        sim._dat_reports = reports
        sim._using_ccd = enabled

    def set_iteration_budget(self, *, outer: int, inner: int):
        """Change solver budgets between launches while retaining simulation state."""
        self._check_current()
        for name, value in (("outer", outer), ("inner", inner)):
            if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                    or not 1 <= value <= np.iinfo(np.int32).max):
                raise ValueError(f"{name} must be a positive int32 integer")
        sim = self.simulation
        old_inner = sim.pcg_options.inner
        if (outer, inner) == (sim.sweeps, old_inner):
            return
        if sim.failed:
            raise ValueError("Reset the failed simulation before changing its budget")
        if any(owner.refinement is not None or owner.assembly.data.is_mpm
               for owner in sim._solvers):
            raise ValueError("Live budget edits require the standard mesh solver")
        self.previous_stream.synchronize()
        outer_before = sim.sweeps
        pcgs = [owner.pcg for owner in sim._solvers]
        previous_calls = [pcg._submit_solve for pcg in pcgs]
        sim.sweeps = int(outer)
        try:
            for pcg in pcgs:
                pcg.inner = int(inner)
                pcg._submit_solve = None
            self._capture_frames()
        except Exception:
            sim.sweeps = outer_before
            for pcg, submit in zip(pcgs, previous_calls, strict=True):
                pcg.inner = old_inner
                pcg._submit_solve = submit
            raise
        sim.pcg_options = replace(sim.pcg_options, inner=int(inner))
        object.__setattr__(sim.solver_options, "inner", int(inner))
        self.settings = self._settings()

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

    def _enqueue(self, steps):
        current = gpu.current_stream()
        current.wait_stream(self.previous_stream)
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
        self.previous_stream = current
        return self

    def result(self):
        """Return each world's clock and first error. Time is the common prefix."""
        self._check_current()
        self.simulation._wait_for_device_run()
        states = self.state.numpy()
        completed = int(states[:, 1].min())
        error = int(np.bitwise_or.reduce(states[:, 2]))
        sim = self.simulation
        sim.time = completed * sim.dt
        sim.failed = bool(error)
        for i, world in enumerate(sim.worlds):
            if world.model.mpm is not None:
                world.model.mpm.steps = int(states[i, 1]) if self.independent else completed
        if not error and sim._warning_interval and np.all(states[:, 1] == completed):
            sim._check_confinement(completed)
        fields = ("remaining", "completed", "error", "failed_frame")
        clocks = [dict(zip(fields, row.tolist())) for row in states]
        if not self.independent:
            return clocks[0]
        return dict(completed=completed, error=error, worlds=clocks)


class RunRecordingAlgo:
    integration: IntegrationData[gpu.Tensor]
    history: ContactHistoryData[gpu.Tensor]
    plane: PlaneStateData[gpu.Tensor]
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

    def __init__(self, batch, run):
        self.integration = batch.integration
        self.history = batch.contact_history
        self.plane = batch.plane_data
        self.run_state = run.state
        self.pose = batch.rigid_data.committed if batch.rigid_data is not None else None
        self.joint = batch.joint_data
        world = batch.worlds[0]
        bodies = len(world.model.bodies)
        joints = len(world.model.joints)
        frames = run.capacity + 1
        self.positions = gpu.empty((frames, world.n, 3))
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

    def _record(self, initial):
        stream = gpu.current_stream().native_handle
        joint = self.joint
        motion = (
            self.integration.positions, self.positions,
            self.pose if self.pose is not None else self.poses, self.poses,
            joint.control if joint is not None else self.controls, self.controls,
            joint.values if joint is not None else self.joint_states, self.joint_states,
            joint.error if joint is not None else self.joint_errors, self.joint_errors,
            self.run_state,
        )
        self.call_record(*(t.as_cute() for t in motion), initial, stream)
        summary = (
            self.integration.integers, self.history.ids, self.history.weights,
            self.history.state, self.history.rows, self.history.control,
            self.plane.state, self.plane.active, self.plane.table, self.run_state,
            self.body_loads, self.body_forces, self.body_contacts, self.plane_load, self.reactions,
        )
        self.call_summary(*(t.as_cute() for t in summary), initial, stream)


@dataclass(frozen=True, slots=True)
class SolverComparison:
    """Explicit ablation controls. Defaults retain the production algorithm."""
    hybrid_ubt_jacobi_sweeps: int = 0
    hybrid_final_ubt: bool = False

    global_ccd: bool = False
    analytic_scalar_final: bool = False
    hybrid_joint_solver: Literal["maximal_jacobi", "primal_simplex_jacobi"] = "maximal_jacobi"

    analytic_motion_bounds: bool = False

    def validate(self, settings):
        hybrid = settings.hybrid_dat_coordinates in ("unit", "mm")
        if type(self.analytic_scalar_final) is not bool or (self.analytic_scalar_final and not hybrid):
            raise ValueError("Scalar final LP requires analytic Hybrid DAT")
        if type(self.analytic_motion_bounds) is not bool or (
            self.analytic_motion_bounds and (not hybrid or self.analytic_scalar_final)
        ):
            raise ValueError("Primitive motion bounds require the analytic spatial Hybrid DAT solve")
        if self.hybrid_joint_solver not in ("maximal_jacobi", "primal_simplex_jacobi"):
            raise ValueError("Unknown hybrid joint solver")
        if self.hybrid_joint_solver == "primal_simplex_jacobi" and (
            not hybrid or not settings.point_dat or self.hybrid_ubt_jacobi_sweeps
        ):
            raise ValueError("Primal joint baseline requires Hybrid DAT with point DAT and no Jacobi UBT override")
        if type(self.global_ccd) is not bool:
            raise ValueError("global_ccd must be a boolean")
        if self.global_ccd and (hybrid or settings.point_dat or settings.joint_dat or settings.refinement):
            raise ValueError("Select one geometric acceptance method")
        if type(self.hybrid_final_ubt) is not bool:
            raise ValueError("hybrid_final_ubt must be a boolean")
        if type(self.hybrid_ubt_jacobi_sweeps) is not int or self.hybrid_ubt_jacobi_sweeps not in (0, 1, 2, 4):
            raise ValueError("Experimental UBT accepts 1, 2 or 4 Jacobi sweeps")
        if (self.hybrid_ubt_jacobi_sweeps or self.hybrid_final_ubt) and not hybrid:
            raise ValueError("Explicit UBT requires hybrid DAT")


class _SettingsBinding:
    # Keep the owner out of dataclass copies, comparisons and serialization.
    __slots__ = ("_owner",)


@dataclass(slots=True)
class SolverSettings(_SettingsBinding):
    """Solver configuration. Inner sets the PCG budget per outer iteration."""

    #: Maximum PCG iterations per outer iteration.
    inner: int = 5
    #: Forward residuals between iterations where supported.
    residual_forwarding: bool = True
    #: Include joint constraints in displacement truncation.
    joint_dat: bool = False
    #: Enable trial step length selection.
    linesearch: bool = False
    #: Maximum number of local DAT passes.
    dat_max_passes: int = 8
    #: Represent each rigid body with twelve affine coordinates.
    affine_bodies: bool = False
    #: Restore common tangent motion after local scalar truncation.
    point_dat: bool = False
    #: Number of low-frequency correction modes. Zero disables correction.
    coarse_modes: int = 0
    #: Predict sliding from the previous outer iteration's unprojected friction.
    pdas: bool = False
    pd_cloth: bool = False
    #: Automatic Hybrid DAT for cloth, explicit unit or mm objectives, or None for local DAT.
    hybrid_dat_coordinates: Literal["auto", "unit", "mm"] | None = "auto"
    #: Share one final LP fraction across XYZ per cloth vertex, or truncate each axis independently.
    cloth_final_lp: Literal["scalar", "component"] = "scalar"
    #: Collect device counters for dat_report.
    record_dat_stats: bool = False
    cloth_only_fb_offset: bool = False

    #: Refresh geometry every fourth outer iteration and restart the trial at each accepted anchor.
    refinement: bool = False
    comparison: SolverComparison = SolverComparison()
    #: Mesh contact work evaluation when line search is enabled.
    linesearch_method: Literal["endpoint", "integral"] = "endpoint"

    #: Optional mesh and analytic rigid Hybrid DAT exits. None preserves each configured iteration budget.
    outer_speed: float | None = None
    inner_rtol: float | None = None
    #: Check forced and incremental VT/EE queues against on-device reference results.
    audit_contact_queues: bool = False
    #: Search radius for a single sparse inverse factor on mesh PCG.
    #: Zero selects block Jacobi, one uses direct neighbors, two and three expand along strong paths.
    pcg_radius: int = 0
    #: Maximum off-diagonal blocks per row of the optional sparse inverse.
    #: Radius three with six neighbors ranks edges by trace and diagonal strength.
    pcg_neighbors: int = 6

    def __setattr__(self, name, value):
        # During construction __post_init__ validates all fields together.
        if hasattr(self, name):
            updated = replace(self, **{name: value})
            if hasattr(self, "_owner") and (sim := self._owner()) is not None:
                sim.solver_options = updated
                return
        object.__setattr__(self, name, value)

    def __getstate__(self):
        # Copies and serialized configurations contain only user settings.
        return {name: getattr(self, name) for name in SolverSettings.__slots__}

    def __setstate__(self, state):
        for name, value in state.items():
            object.__setattr__(self, name, value)

    @classmethod
    def mesh_hybrid(cls, *, inner=10, coordinates="unit", passes=8, **options):
        """Production articulated mesh protocol. Set sweeps=5 on Simulation."""
        if coordinates not in ("unit", "mm"):
            raise ValueError("Mesh Hybrid DAT requires unit or mm coordinates")
        return cls(inner=inner, affine_bodies=True, joint_dat=True, point_dat=True,
                   linesearch=True, dat_max_passes=passes, hybrid_dat_coordinates=coordinates,
                   **options)

    def __post_init__(self):
        if type(self.pcg_radius) is not int or not 0 <= self.pcg_radius <= 3:
            raise ValueError("pcg_radius must be an integer from 0 to 3")
        if type(self.pcg_neighbors) is not int or self.pcg_neighbors not in (6, 9):
            raise ValueError("pcg_neighbors must be 6 or 9")
        if not self.pcg_radius and self.pcg_neighbors != 6:
            raise ValueError("Set a positive pcg_radius to enable the wider sparse inverse")
        if self.pcg_radius and self.coarse_modes:
            raise ValueError("Multihop cannot be combined with coarse correction")
        if not isinstance(self.comparison, SolverComparison):
            raise TypeError("comparison must be SolverComparison")
        for name in ("residual_forwarding", "joint_dat", "linesearch", "affine_bodies",
                     "point_dat", "pd_cloth", "pdas", "record_dat_stats", "cloth_only_fb_offset",
                     "refinement", "audit_contact_queues"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        for name in ("outer_speed", "inner_rtol"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
                                  or not np.isrealobj(v) or not np.isfinite(v) or v <= 0):
                raise ValueError(f"{name} must be a positive finite tolerance")
        if self.inner_rtol is not None and self.inner_rtol >= 1:
            raise ValueError("inner_rtol must be below one")
        if self.linesearch_method not in ("endpoint", "integral"):
            raise ValueError("linesearch_method must be endpoint or integral")
        self.comparison.validate(self)
        if self.cloth_final_lp not in ("scalar", "component"):
            raise ValueError("cloth_final_lp must be scalar or component")
        if self.hybrid_dat_coordinates not in (None, "auto", "unit", "mm"):
            raise ValueError("hybrid_dat_coordinates must be auto, unit, mm or None")
        if self.hybrid_dat_coordinates in ("unit", "mm") and self.affine_bodies != self.joint_dat:
            raise ValueError("Hybrid DAT requires affine_bodies and joint_dat to be enabled together")
        if (self.record_dat_stats or self.cloth_only_fb_offset) and not (self.hybrid_dat_coordinates or self.comparison.global_ccd):
            raise ValueError("These options require hybrid DAT or global CCD")
        if isinstance(self.coarse_modes, bool) or not isinstance(self.coarse_modes, (int, np.integer)) or self.coarse_modes < 0:
            raise ValueError("coarse_modes must be a nonnegative integer")
        if (isinstance(self.inner, bool) or not isinstance(self.inner, (int, np.integer))
                or not 1 <= self.inner <= np.iinfo(np.int32).max):
            raise ValueError("inner must be a positive int32 integer")
        if (
            isinstance(self.dat_max_passes, bool)
            or not isinstance(self.dat_max_passes, (int, np.integer))
            or not 1 <= self.dat_max_passes <= np.iinfo(np.int32).max
        ):
            raise ValueError("dat_max_passes must be a positive int32 integer")
        if self.joint_dat and not self.affine_bodies:
            raise ValueError(
                "joint_dat requires affine_bodies=True; the 6D rigid LP was removed"
            )


WorldTensor = TypeVar("WorldTensor", gpu.Tensor, cute.Tensor)


class World(Generic[WorldTensor]):
    #: Independent model owned by this environment.
    model: Model
    cap: int
    #: Total number of vertices, including rigid surface vertices.
    n: int
    ni: int
    nf: int
    initial_dt: float
    material_revision: int
    preparation: InitializationAlgo
    input_key: int
    contact_sites: ContactSites | None
    header: np.ndarray
    integers: WorldTensor
    scalars: WorldTensor
    position_data: WorldTensor
    displacement: WorldTensor
    factors: gpu.Tensor
    initial: tuple[gpu.Tensor, gpu.Tensor]
    target: WorldTensor
    velocity: WorldTensor
    force: gpu.Tensor
    gravity: gpu.Tensor
    rest: gpu.Tensor
    planes: gpu.Tensor
    collision_padding: float
    settings: gpu.Tensor
    count: gpu.Tensor
    keys: gpu.Tensor
    degrees: gpu.Tensor
    cursor: gpu.Tensor
    trees: list[tuple]
    tree_specs: list[tuple]
    contact_grid: int | None = None
    contact_schedule: MeshSearch | None = None
    contact_history: ContactHistoryData[gpu.Tensor] | None
    plane_history: PlaneHistoryData | None
    plane_table: gpu.Tensor
    contact_slot_area_weight: gpu.Tensor
    body_dofs: int
    body_attached: bool
    joints_attached: bool
    body_pose: gpu.Tensor
    body_target: WorldTensor
    body_trial: gpu.Tensor
    body_anchor: gpu.Tensor
    body_force: gpu.Tensor
    body_velocity: WorldTensor
    body_rotation_rate: gpu.Tensor
    joint_control: gpu.Tensor
    joint_state: gpu.Tensor
    joint_multiplier: gpu.Tensor
    joint_error: gpu.Tensor
    contact_dofs: int | None

    def contact_topology(self: World[gpu.Tensor], triangles, edges):
        n = self.n
        from enjade.common import prepare as device

        if n + len(edges) + len(triangles) >= 2**31:
            raise ValueError("ContactAlgo feature IDs exceed int32")
        if not len(edges) and not len(triangles):
            return gpu.full(3, n, dtype=gpu.int32)
        keys = gpu.empty((len(edges), 2), dtype=gpu.uint32)
        features = gpu.empty(3 + 3 * len(triangles), dtype=gpu.int32)
        error = gpu.zeros(1, dtype=gpu.int32)
        if len(edges):
            programs().model.preparation.topology_keys(edges.as_cute(1), keys.as_cute(1), gpu.current_stream().native_handle)
        ordering = device.order(keys)
        programs().model.preparation.topology_features(
            triangles.as_cute(1), keys.as_cute(1), ordering.as_cute(0), features.as_cute(0), error.as_cute(0), n,
            gpu.current_stream().native_handle,
        )
        status = int(error.numpy()[0])
        if status & 1:
            raise ValueError("Collision edge features must be unique")
        if status & 2:
            raise ValueError("Triangle edge is missing from collision topology")
        return features

    def prepare_inputs(self: World[gpu.Tensor]):
        from enjade.common import prepare as device
        from enjade.common.fields import ShapeField as S
        from enjade.model.mesh import concatenate

        model = self.model
        data = model.data
        n = self.n
        triangles, edges = model.collision_surfaces()
        tri = tensor(triangles, gpu.int32)
        edge = tensor(edges, gpu.int32)
        mask = model.collision_vertex_mask
        vertices = gpu.zeros(n, dtype=gpu.int32)
        metadata = None
        if n:
            metadata = gpu.empty(4, dtype=gpu.int32)
            kernels = programs().model.preparation
            prefix = device.scan(mask)
            kernels.pack_vertices(mask.as_cute(0), prefix.as_cute(0), vertices.as_cute(0), metadata.as_cute(0), 0, gpu.current_stream().native_handle)
        if model.contact.reference_area > 0:
            area, component, tri_offsets, tri_inc = model.contact_areas()
        else:
            area, component = gpu.ones(1), gpu.empty(0, dtype=gpu.int32)
            tri_offsets = tri_inc = component
        header = np.zeros(65, dtype=np.int32)
        header[Field.contact_area_enabled] = int(model.contact.reference_area > 0)
        header[Field.preserve_contact_force] = int(not model.contact.force_decay)
        from enjade.model.scene import CONTACT_FORMS
        # Signed law code travels with each line-search payload. Negative freezes the friction radius.
        law = CONTACT_FORMS[model.contact.normal_form]
        freeze = model.contact.freeze_friction_limit
        header[Field.contact_normal_form] = -law if freeze in ("assembly", "both") else law
        header[Field.freeze_friction_recovery] = int(freeze in ("recovery", "both"))
        header[:4] = [n, int(not model.contact.rigid_dat), 0, 0]
        header[Field.body_count] = len(model.bodies)
        header[Field.soft_vertex_count] = model.soft_vertex_count
        header[Field.mesh_width:Field.plane_width + 1] = np.asarray(model.contact.widths(), np.float32).view(np.int32)
        integers, floats = [], []
        ni, nf = len(header), 0
        for field, values in (
            (Field.particle_flags, data.particle_flags),
            (Field.tri_indices, data.tri_indices),
            (Field.tet_indices, data.tet_indices),
            (Field.edge_indices, data.edge_indices),
            (Field.tri_offsets, tri_offsets),
            (Field.tri_inc, tri_inc),
            (Field.contact_offsets, gpu.zeros(n + 1, dtype=gpu.int32)),
            (Field.contact_inc, gpu.zeros(4 * self.cap, dtype=gpu.int32)),
            (Field.contact_component, component),
            (Field.surface_tri_indices, tri),
            (Field.surface_edge_indices, edge),
        ):
            values = tensor(values, gpu.int32).view(-1)
            header[field] = ni
            integers.append(values)
            ni += len(values)
        if data.vertex_body is not None:
            header[Field.vertex_body] = ni
            values = tensor(data.vertex_body, gpu.int32).view(-1)
            integers.append(values)
            ni += len(values)
        widths = np.asarray([body.soft_contact_width for body in model.bodies], dtype=np.float32)
        if np.any(widths):
            if np.any(widths > np.float32(model.contact.radius)):
                raise ValueError("soft_contact_width exceeds the contact radius")
            header[Field.body_soft_contact_width] = ni
            integers.append(tensor(widths.view(np.int32), gpu.int32))
            ni += len(widths)
        exclusions = data.excluded_body_pairs
        if model.joints or (exclusions is not None and len(exclusions)):
            body_filter = gpu.zeros(
                (len(model.bodies), len(model.bodies)), dtype=gpu.int32
            )
            if model.joints:
                ids = tensor(
                    [
                        [j.parent, j.child, int(j.collide_connected)]
                        for j in model.joints
                    ],
                    gpu.int32,
                )
                programs().model.preparation.collision_filter(ids.as_cute(1), body_filter.as_cute(1), gpu.current_stream().native_handle)
            if exclusions is not None and len(exclusions):
                pairs = tensor(exclusions, gpu.int32)
                disabled = gpu.zeros((len(pairs), 3), dtype=gpu.int32)
                disabled[:, :2].copy_(pairs)
                programs().model.preparation.collision_filter(disabled.as_cute(1), body_filter.as_cute(1), gpu.current_stream().native_handle)
            header[Field.body_collision_filter] = ni
            integers.append(body_filter.view(-1))
            ni += body_filter.numel()
        for field, values in (
            (Field.collision_vertex_mask, mask),
            (Field.dat_group, data.dat_group),
        ):
            if values is not None:
                values = tensor(values, gpu.int32).view(-1)
                header[field] = ni
                integers.append(values)
                ni += len(values)
        header[Field.collision_vertices] = ni
        integers.append(vertices)
        ni += n
        header[Field.contact_features] = ni
        features = self.contact_topology(tri, edge)
        integers.append(features)
        ni += len(features)
        for field, values in (
            (Field.particle_mass, data.particle_mass),
            (Field.collision_thickness, data.collision_thickness),
            (Field.old_q, self.target),
            (Field.inertia, self.target),
            (Field.reference, self.target),
            (Field.tri_poses, data.tri_poses),
            (Field.tri_materials, data.tri_materials),
            (Field.tri_areas, data.tri_areas),
            (Field.tet_poses, data.tet_poses),
            (Field.tet_materials, data.tet_materials),
            (Field.edge_bending_properties, data.edge_bending_properties),
            (Field.edge_rest_angle, data.edge_rest_angle),
            (Field.edge_rest_length, data.edge_rest_length),
            (Field.dt, np.float32(self.initial_dt)),
            (Field.dat_eps, np.float32(model.contact.dat_epsilon)),
            (Field.dat_gamma, np.float32(model.contact.dat_gamma)),
            (
                Field.dat_bound_push,
                np.float32(model.contact.dat_bound_push * model.units_per_meter),
            ),
            (Field.prior_tri_metric, gpu.zeros((len(data.tri_indices), 3))),
            (Field.prior_edge_angle, gpu.zeros((len(data.edge_indices), 2))),
            (Field.length_scale, np.float32(model.units_per_meter)),
            (Field.contact_area, area),
        ):
            values = tensor(values, gpu.float32).view(-1)
            header[field] = nf
            floats.append(values)
            nf += len(values)
        contact_sites = None
        if model.analytic_collision:
            geometry_offset = ni
            ni += S.size
            meta = np.zeros(S.size, np.int32)
            shapes, shape_data, vertices = model.pack_shapes()
            shapes = tensor(shapes, gpu.int32)
            shape_data = tensor(shape_data, gpu.float32)
            vertices = tensor(vertices, gpu.float32)
            ranges, faces, corners, points, normals = model.pack_polygon_faces(
                shape_data
            )
            proxies, plane = model.geometry_routes()
            contact_sites = ContactSites.build(model, plane, mask)
            meta[S.count], meta[S.vertices] = len(shapes), len(vertices)
            collision_triangles = model.collision_surfaces()[0]
            meta[S.triangles] = len(collision_triangles) - len(shapes)
            meta[S.face_count], meta[S.corner_count], meta[S.polygon_count] = (
                len(faces),
                len(corners),
                len(points),
            )
            metadata_index = len(integers)
            integers.append(None)
            for field, value in (
                (S.shapes, shapes),
                (S.proxies, proxies),
                (S.ranges, ranges),
                (S.faces, faces),
                (S.corners, corners),
                (S.plane_map, plane),
            ):
                value = tensor(value, gpu.int32).view(-1)
                meta[field] = ni
                integers.append(value)
                ni += len(value)
            radii = gpu.empty(len(shapes))
            programs().model.preparation.shape_radii(
                shapes.as_cute(1), shape_data.as_cute(1), vertices.as_cute(1), radii.as_cute(0), gpu.current_stream().native_handle,
            )
            for field, value in (
                (S.data, shape_data),
                (S.points, vertices),
                (S.polygon_points, points),
                (S.normals, normals),
                (S.radii, radii),
                (S.contacts, gpu.zeros((self.cap, 12))),
            ):
                value = tensor(value, gpu.float32).view(-1)
                meta[field] = nf
                floats.append(value)
                nf += len(value)
            tags = gpu.zeros((len(model.rest), 2), dtype=gpu.int32)
            surface_triangles = tensor(
                collision_triangles[: meta[S.triangles]], gpu.int32
            )
            origins = tensor([body.translation for body in model.bodies], gpu.float32)
            if len(surface_triangles):
                programs().model.preparation.shape_tags_native(
                    surface_triangles.as_cute(1), tags.as_cute(1), gpu.current_stream().native_handle,
                )
            rest_tensor = tensor(model.rest, gpu.float32)
            programs().model.preparation.shape_tags_proxy(
                shapes.as_cute(1), proxies.as_cute(0), radii.as_cute(0), origins.as_cute(1), rest_tensor.as_cute(1), tags.as_cute(1), gpu.current_stream().native_handle,
            )
            header[Field.shape_geometry] = geometry_offset
            header[Field.vertex_shape] = ni
            integers[metadata_index] = tensor(meta)
            integers.append(tags.view(-1))
            feature_base = len(model.rest) + len(edges) + len(triangles)
            shape_count = sum(
                len(body.primitives) + len(body.convex_parts) for body in model.bodies
            )
            if feature_base + shape_count >= 2**31:
                raise ValueError("ContactAlgo feature IDs exceed int32")
        ints = concatenate([tensor(header, gpu.int32), *integers])
        if metadata is not None:
            ints[Field.collision_vertex_count : Field.collision_vertex_count + 1].copy_(
                metadata[:1]
            )
        floats = concatenate(floats)
        return ints, floats, header, contact_sites

    def __init__(
        self: World[gpu.Tensor],
        model: Model,
        positions=None,
        velocities=None,
        dt=1 / 240,
        gravity=None,
        preparation=None,
        *,
        replicate_mpm=False,
    ):
        self.body_dofs = 6
        self.body_attached = False
        self.joints_attached = False
        self.contact_history = None
        self.plane_history = None
        from enjade.common.prepare import InitializationAlgo

        self.preparation = (
            preparation if preparation is not None else InitializationAlgo()
        )
        self.initial_dt = dt
        self.material_revision = 0
        self.model = model.clone()
        if replicate_mpm and model.mpm is not None:
            self.model.mpm = model.mpm._replica()
        self.model.validate()
        model = self.model
        self.n = len(model.rest)
        model.collision_geometry = model.collision_surfaces()
        self.contact_dofs = None
        if model.contact.capacity:
            self.cap = model.contact.capacity
        else:
            from enjade.model.scene import contact_capacity

            self.contact_dofs = model.contact_dofs
            self.cap = contact_capacity(self.contact_dofs, 1024, 8)
        q_public = tensor(
            self.model.rest if positions is None else positions, gpu.float32
        )
        v_public = (
            gpu.zeros_like(q_public)
            if velocities is None
            else tensor(velocities, gpu.float32)
        )
        if q_public.shape != (self.n, 3) or v_public.shape != q_public.shape:
            raise ValueError("Invalid initial state")
        # Model.validate already checked the rest pose. Only caller-provided
        # initial conditions can introduce nonfinite values here.
        if positions is not None:
            validate_array(q_public)
        if velocities is not None:
            validate_array(v_public)
        if model.bodies and (
            (
                positions is not None
                and not equal(q_public, tensor(model.rest, gpu.float32))
            )
            or (
                velocities is not None and not equal(v_public, gpu.zeros_like(v_public))
            )
        ):
            raise ValueError(
                "Set rigid initial poses/velocities in BodyModel, not proxy arrays"
            )
        self.target = q_public.clone()
        self.input_key = self.preparation.identify(model, q_public, dt, self.cap)
        templates = self.preparation.input_templates
        if self.input_key not in templates:
            templates[self.input_key] = self.prepare_inputs()
            self.preparation.statistics["inputs"] += 1
        template_i, template_f, header, self.contact_sites = templates[self.input_key]
        ints, floats = template_i.clone(), template_f.clone()
        self.header = header.copy()
        self.ni, self.nf = (len(ints), len(floats))
        self.integers = ints
        self.scalars = floats
        self.position_data = q_public.clone()
        self.displacement = gpu.zeros((self.n, 3), device="cuda")
        self.factors = gpu.ones(self.n, device="cuda")
        self.velocity = v_public.clone()
        self.force = gpu.zeros_like(self.velocity)
        self.gravity = tensor(
            (0, 0, -9.81 * model.units_per_meter) if gravity is None else gravity,
            dtype=gpu.float32,
        )
        if self.gravity is gravity:
            self.gravity = self.gravity.clone()
        self.rest = gpu.tensor(model.rest)
        self.planes = gpu.tensor(
            model.planes if len(model.planes) else np.zeros((1, 4), np.float32)
        )
        c = model.contact
        self.collision_padding = 2 * self.model.max_collision_thickness
        settings = c.packed(self.collision_padding, model.units_per_meter)
        self.settings = tensor(settings, dtype=gpu.float32)
        self.count = gpu.zeros(3, dtype=gpu.int32, device="cuda")
        self.keys = gpu.full((self.cap, 2), -1, dtype=gpu.int32, device="cuda")
        self.degrees = gpu.zeros(self.n + 1, dtype=gpu.int32, device="cuda")
        self.cursor = gpu.zeros(self.n, dtype=gpu.int32, device="cuda")
        self.trees = []
        self.tree_specs = []
        if c.self_contact:
            triangles, edges = model.collision_surfaces()
            for kind, primitives in enumerate((triangles, edges[:, 2:])):
                if not len(primitives):
                    continue
                tree, levels = self.preparation.tree(
                    self.rest,
                    primitives,
                    kind,
                )
                nn = len(tree)
                self.trees.append((tree, levels))
                self.tree_specs.append((kind, nn, tuple((len(ids) for ids in levels))))
        self.initial = (
            q_public.clone(),
            v_public if velocities is None else v_public.clone(),
        )

    def set_body_target(self: World[gpu.Tensor], body, translation, quaternion):
        """Set a kinematic goal by body name or ID. Quaternion order is w, x, y, z."""
        if isinstance(body, str):
            body = self.model.body_id(body)
        if (
            not 0 <= body < len(self.model.bodies)
            or self.model.bodies[body].mode != "kinematic"
        ):
            raise ValueError("Body target requires a kinematic body ID")
        if not self.body_attached:
            raise RuntimeError(
                "Body targets require a simulation with active rigid bodies"
            )
        pose = np.r_[
            np.asarray(translation).reshape(3), np.asarray(quaternion).reshape(4)
        ].astype(np.float32)
        if not np.isfinite(pose).all() or not np.isclose(
            np.linalg.norm(pose[3:]), 1.0, rtol=0, atol=1e-6
        ):
            raise ValueError(
                "Body target requires a finite position and unit quaternion (w,x,y,z)"
            )
        if self.body_dofs == 12:
            from enjade.model.body_model import rotation

            pose = np.r_[pose[:3], rotation(pose[3:]).T.ravel()].astype(np.float32)
        self.body_target[body].copy_(tensor(pose))

    def set_joint_control(
        self, joint, *, target=None, velocity=None, effort=None, kp=None, kd=None
    ):
        """Set drive inputs by joint name or ID. Unspecified fields keep their values.

        Targets use radians for revolute joints and model length units for
        prismatic joints. No limits or effort saturation are applied.
        """
        joint = self._driven_joint_id(joint)
        values = (target, velocity, effort, kp, kd)
        for col, value in enumerate(values):
            if value is not None:
                if (not np.isfinite(value) or abs(value) > np.finfo(np.float32).max
                        or (col >= 3 and value < 0)):
                    raise ValueError("Control values must be finite float32 and gains nonnegative")
        for col, value in enumerate(values):
            if value is not None:
                self.joint_control[joint, col] = float(value)

    def _driven_joint_id(self, joint):
        if isinstance(joint, str):
            joint = self.model.joint_id(joint)
        if not 0 <= joint < len(self.model.joints) or self.model.joints[
            joint
        ].kind not in ("revolute", "prismatic"):
            raise ValueError("Control requires a revolute/prismatic joint ID")
        if not self.joints_attached:
            raise RuntimeError(
                "Joint controls require a simulation with active joints"
            )
        return joint

    def joint_snapshot(self: World[gpu.Tensor]):
        """Accepted coordinates plus separate trial/anchor constraint diagnostics."""
        if not self.model.joints:
            return {}
        if not self.joints_attached:
            raise RuntimeError("Joint state requires a simulation with active joints")
        if not self.body_attached:
            raise RuntimeError("Body state requires a simulation with active rigid bodies")
        affine = self.body_dofs == 12
        result = dict(
            state=self.joint_state.numpy(),
            control=self.joint_control.numpy(),
            multiplier=self.joint_multiplier.numpy(),
            error=self.joint_error.numpy(),
        )
        for state, pose_data in (("trial", self.body_trial), ("anchor", self.body_anchor)):
            poses = pose_data.numpy()
            result[state + "_residual"] = np.array(
                [
                    j.affine_joint_residual(poses)
                    if affine
                    else j.joint_geometry(poses)[0]
                    for j in self.model.joints
                ]
            )
        return result

    def body_snapshot(self: World[gpu.Tensor]):
        """Explicit host export; no synchronization in the solver path."""
        if not self.model.bodies:
            return {}
        if not self.body_attached:
            raise RuntimeError(
                "Body state requires a simulation with active rigid bodies"
            )
        affine = self.body_dofs == 12
        result: dict[str, npt.NDArray[np.float32]] = dict(
            pose=self.body_pose.numpy(),
            trial=self.body_trial.numpy(),
            anchor=self.body_anchor.numpy(),
            velocity=self.body_velocity.numpy(),
        )
        if affine:
            result["rotation_rate"] = (
                result["velocity"][:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1).copy()
            )
        else:
            result["rotation_rate"] = self.body_rotation_rate.numpy()
        return result

    def contact_snapshot(self: World[gpu.Tensor], *, forces_only=False):
        """Export live rows. Forces-only snapshots omit params and slip."""
        out: dict[str, npt.NDArray[np.number]] = {
            name: np.empty((0, width), dtype=dtype)
            for name, width, dtype in (
                ("keys", 2, np.int32),
                ("ids", 4, np.int32),
                ("weights", 4, np.float32),
                ("normals", 3, np.float32),
                ("params", 7, np.float32),
                ("slip", 3, np.float32),
                ("lam", 3, np.float32),
            )
        }
        out["stiffness"] = np.empty(0, np.float32)
        if self.contact_history is not None:
            history = self.contact_history
            count = int(history.control[1].item())
            if count:
                slots = history.rows[:count].numpy().astype(np.int64)
                slots = slots[slots >= 0]
                count = len(slots)
                state = history.state.numpy()[slots]
                contact_ids = history.ids.numpy()[:, slots].T.astype(np.int32, copy=True)
                out.update(
                    keys=history.keys.numpy()[:, slots].T.copy(),
                    ids=contact_ids,
                    weights=history.weights.numpy()[:, slots].T.copy(),
                    normals=state[:, 4:7],
                    lam=state[:, :3],
                    stiffness=state[:, 3],
                    params=np.empty((count, 7), np.float32),
                    slip=np.zeros((count, 3), np.float32),
                )
                if not forces_only:
                    data = history.data.numpy()[:, slots].T.copy()
                    settings = self.settings.numpy()
                    params = out["params"]
                    params[:, 0] = settings[7]
                    params[:, 1] = settings[2]
                    params[:, 2] = settings[3]
                    params[:, 4] = settings[4]
                    params[:, 5] = data[:, 15]
                    params[:, 6] = settings[5]
                    start = self.header[Field.old_q]
                    prior = self.scalars[start : start + self.n * 3].numpy().reshape(self.n, 3)
                    depth = data[:, 15].copy()
                    for corner in range(4):
                        ids = contact_ids[:, corner]
                        valid = ids >= 0
                        for k in range(3):
                            depth[valid] -= (
                                out["normals"][valid, k]
                                * out["weights"][valid, corner]
                                * prior[ids[valid], k]
                            )
                    analytic = (
                        out["keys"][:, 0] >= self.integers[self.header[Field.contact_features] + 2].item()
                    )
                    depth[analytic] = data[analytic, 15] - np.einsum(
                        "ij,ij->i", out["normals"][analytic], data[analytic, :3]
                    )
                    params[:, 3] = np.maximum(depth, 0)
                if self.model.contact.reference_area > 0:
                    area = self.contact_slot_area_weight.numpy()[slots]
                    out["lam"] *= area[:, None]
                    out["stiffness"] *= area
                    if not forces_only:
                        params[:, [0, 2, 6]] *= area[:, None]
        if self.plane_history is not None:
            active = self.plane_history.active.numpy()
            planes, vertices = np.nonzero(active)
            total = len(vertices)
            if total:
                table = self.plane_table.numpy()
                state = self.plane_history.state.numpy()
                ids = np.full((total, 4), -1, np.int32)
                ids[:, 0] = vertices
                weights = np.zeros((total, 4), np.float32)
                weights[:, 0] = 1.0
                params = np.zeros((total, 7), np.float32)
                if not forces_only:
                    depth = self.plane_history.depth.numpy()
                    params[:, 0] = table[planes, 13]
                    params[:, 1] = table[planes, 8]
                    params[:, 2] = table[planes, 9] * float(
                        self.scalars[self.header[Field.dt]]
                    )
                    params[:, 3] = depth[planes, vertices]
                    params[:, 4] = table[planes, 10]
                    start = self.header[Field.collision_thickness]
                    params[:, 5] = table[planes, 3] + self.scalars[start:start + self.n].numpy()[vertices]
                    params[:, 6] = table[planes, 11]
                added = dict(
                    keys=np.column_stack((-1 - planes, vertices)).astype(np.int32),
                    ids=ids,
                    weights=weights,
                    normals=table[planes, :3],
                    params=params,
                    slip=np.zeros((total, 3), np.float32),
                    lam=state[planes, vertices, :3],
                    stiffness=state[planes, vertices, 3],
                )
                if self.model.contact.reference_area > 0:
                    start = self.header[Field.contact_area]
                    area = self.scalars[start:start + self.n].numpy()[vertices]
                    added["lam"] *= area[:, None]
                    added["stiffness"] *= area
                    added["params"][:, [0, 2, 6]] *= area[:, None]
                out = {
                    key: np.concatenate((value, added[key]), axis=0)
                    for key, value in out.items()
                }
                # Export logical identities, not the scheduling-dependent slot order.
                # This also fixes the accumulation order of diagnostic force totals.
        if forces_only:
            del out["params"], out["slip"]
        order = np.lexsort(out["keys"].T[::-1])
        return {key: value[order] for key, value in out.items()}

    def positions(self: World[gpu.Tensor], name=None):
        """Export all vertex positions or one named shell as an (N, 3) host array."""
        data = self.position_data
        return (data if name is None else data[self.model.vertex_slice(name)]).numpy()

    def joint_position(self, name: str) -> float:
        """Read the accepted scalar coordinate of a revolute or prismatic joint."""
        index = self.model.joint_id(name)
        if self.model.joints[index].kind not in ("revolute", "prismatic"):
            raise ValueError(f"Joint {name!r} has no scalar coordinate")
        return float(self.joint_state[index, 0])

    def body_pose_by_name(self, name: str):
        """Read the owning body's pose, including for a merged URDF link.

        See Simulation.body_poses for the rigid and affine layouts.
        """
        return self.body_pose[self.model.body_id(name)].numpy()

    def velocities(self: World[gpu.Tensor], name=None):
        """Export vertex velocities in model units per second, optionally for one shell."""
        data = self.velocity
        return (data if name is None else data[self.model.vertex_slice(name)]).numpy()

    def _vertex_array(self: World[gpu.Tensor], values, error):
        values = tensor(values, gpu.float32)
        if values.shape != (self.n, 3):
            raise ValueError(error)
        validate_array(values)
        return values

    def set_kinematics(self: World[gpu.Tensor], positions, velocities):
        """Set public-ID state before stepping; internal device arrays use storage IDs."""
        q = self._vertex_array(positions, "Invalid kinematics")
        v = self._vertex_array(velocities, "Invalid kinematics")
        self.position_data.copy_(q)
        self.velocity.copy_(v)

    def set_forces(self: World[gpu.Tensor], forces):
        """Replace external forces with an array of shape (n, 3)."""
        self.force.copy_(self._vertex_array(forces, "Invalid external force"))

    def set_targets(self: World[gpu.Tensor], positions):
        """Replace all vertex targets with an array of shape (n, 3)."""
        self.target.copy_(self._vertex_array(positions, "Invalid targets"))

    def update_contact(
        self,
        *,
        radius=None,
        margin=None,
        friction=None,
        damping=None,
        alpha=None,
        beta=None,
        gamma=None,
        stiffness=None,
        rest_exclusion=None,
        soft_contact_width=None,
    ):
        """Update coefficients in place; capacity/topology changes require replacement."""
        contact = replace(self.model.contact)
        if soft_contact_width is not None:
            contact.soft_contact_width = float(soft_contact_width)
        if radius is not None:
            contact.radius = float(radius)
        if margin is not None:
            contact.margin = float(margin)
        if friction is not None:
            contact.friction = float(friction)
        if damping is not None:
            contact.damping = float(damping)
        if alpha is not None:
            contact.alpha = float(alpha)
        if beta is not None:
            contact.beta = float(beta)
        if gamma is not None:
            contact.gamma = float(gamma)
        if stiffness is not None:
            contact.stiffness = float(stiffness)
        if rest_exclusion is not None:
            contact.rest_exclusion = float(rest_exclusion)
        contact.validate()
        settings = contact.packed(self.collision_padding, self.model.units_per_meter)
        widths = np.asarray(contact.widths(), np.float32).view(np.int32)
        region = slice(Field.mesh_width, Field.plane_width + 1)
        self.header[region] = widths
        self.integers[region].copy_(widths)
        self.settings.copy_(tensor(settings, dtype=gpu.float32))
        self.model.contact = contact

    def update_material(
        self: World[gpu.Tensor],
        *,
        tri_materials=None,
        tet_materials=None,
        edge_bending_properties=None,
        tri_poses=None,
        tet_poses=None,
        edge_rest_angle=None,
        edge_rest_length=None,
        tri_areas=None,
        stiffness_scale=1.0,
    ):
        data = self.model.data
        updates = (
            (data.tri_materials, tri_materials, Field.tri_materials, False, False),
            (data.tet_materials, tet_materials, Field.tet_materials, False, False),
            (
                data.edge_bending_properties,
                edge_bending_properties,
                Field.edge_bending_properties,
                False,
                False,
            ),
            (data.tri_poses, tri_poses, Field.tri_poses, True, True),
            (data.tet_poses, tet_poses, Field.tet_poses, True, True),
            (
                data.edge_rest_angle,
                edge_rest_angle,
                Field.edge_rest_angle,
                True,
                False,
            ),
            (
                data.edge_rest_length,
                edge_rest_length,
                Field.edge_rest_length,
                False,
                False,
            ),
            (data.tri_areas, tri_areas, Field.tri_areas, False, False),
        )
        if not any(values is not None for _, values, _, _, _ in updates):
            return
        result = []
        for current, values, field, signed, matrix in updates:
            if values is None:
                result.append(current)
                continue
            x = tensor(values, gpu.float32)
            if x.shape != current.shape:
                raise ValueError("Invalid material field shape/value")
            x = x.clone()
            if stiffness_scale != 1.0 and len(x):
                if field in (Field.tri_materials, Field.tet_materials):
                    programs().model.preparation.scale_columns(
                        x.as_cute(1), 2,
                        stiffness_scale,
                        gpu.current_stream().native_handle,
                    )
                elif field == Field.edge_bending_properties:
                    programs().model.preparation.scale_columns(
                        x.as_cute(1), 1,
                        stiffness_scale,
                        gpu.current_stream().native_handle,
                    )
            validate_array(x, lower=float("-inf") if signed else 0.0)
            if matrix and len(x):
                error = gpu.zeros(1, dtype=gpu.int32)
                programs().model.preparation.validate_matrices(
                    x.as_cute(2), error.as_cute(0), gpu.current_stream().native_handle,
                )
                if int(error.numpy()[0]):
                    raise ValueError(
                        "Reference matrices must have positive determinant"
                    )
            result.append(x)
        for (_, values, field, _, _), x in zip(updates, result, strict=True):
            if values is not None:
                start = int(self.header[field])
                self.scalars[start : start + x.numel()].copy_(x.view(-1))
        (
            data.tri_materials,
            data.tet_materials,
            data.edge_bending_properties,
            data.tri_poses,
            data.tet_poses,
            data.edge_rest_angle,
            data.edge_rest_length,
            data.tri_areas,
        ) = result
        self.material_revision += 1
        self.input_key = self.preparation.identify(
            self.model, self.position_data, self.initial_dt, self.cap
        )

    def has_mesh_contact_pairs(self: World[gpu.Tensor]):
        """Conservative proof: soft vertices or any unfiltered body pair need search."""
        model = self.model
        if not model.contact.self_contact or not any(
            len(rows) for rows in model.collision_surfaces()
        ):
            return False
        if model.soft_vertex_count:
            return True
        excluded = {
            tuple(sorted((joint.parent, joint.child)))
            for joint in model.joints
            if joint.parent >= 0 and not joint.collide_connected
        }
        pairs = model.data.excluded_body_pairs
        if pairs is not None and len(pairs):
            # Input topology metadata, never read during graph execution.
            excluded.update(tuple(sorted(map(int, pair))) for pair in gpu.host_array(pairs))
        return any(
            (a, b) not in excluded
            for a in range(len(model.bodies))
            for b in range(a + 1, len(model.bodies))
        )


@dataclass(slots=True, kw_only=True)
class SimulationCfg:
    """Reusable inputs for one simulation. Each simulation copies its settings."""

    #: Seconds advanced by one call to step.
    dt: float = 1 / 240
    #: Outer dynamics iterations per step.
    sweeps: int = 10
    #: Gravity in model length units per second squared. None uses Earth gravity.
    gravity: tuple[float, float, float] | None = None
    #: Solver settings shared by all environments in this simulation.
    solver: SolverSettings = dataclass_field(default_factory=SolverSettings)
    #: Emit a startup summary through the "enjade" Python logger.
    log_startup: bool = False
    #: Start a local Viser server when creating the simulation.
    viewer: bool = False
    #: TCP port used when viewer is enabled.
    viewer_port: int = 8080
    #: Check linearized contact feasibility every N steps. Zero disables host diagnostics.
    contact_warning_interval: int = 0


class Simulation:
    """Build independent environments from one scene configuration or compiled model.

    Set num_envs to the number of copies. Multiple environments run
    concurrently by default.
    """

    #: Execution mode for independent batches, serial or concurrent.
    batch_execution: str
    length_unit: str
    cache_slack: float
    cache_capacity: int
    #: Number of outer iterations per step.
    sweeps: int
    preparation: InitializationAlgo
    rigid_geometry_cache: dict
    #: World handles in environment order. Reacquire after reset.
    worlds: list[World]
    #: Elapsed simulation time in seconds at the last synchronization.
    time: float
    #: Viser server enabled through SimulationCfg, or None.
    viewer: Viewer | None
    #: Whether a failed step requires reset.
    failed: bool
    graph: gpu.Graph | None
    device_run: DeviceRunAlgo | None
    pcg_options: SolverSettings | None
    runtime_batches: list[RuntimeBatch]
    _batch_streams: list[gpu.Stream]

    def __init__(
        self,
        model: SceneCfg | Model,
        *,
        cfg: SimulationCfg | None = None,
        cache_slack=None,
        cache_capacity=0,
        batch_execution=None,
        num_envs: int = 1,
    ):
        from enjade.model.modeling import SceneCfg
        from enjade.model.scene import Model

        cfg = SimulationCfg() if cfg is None else cfg
        if not isinstance(cfg, SimulationCfg):
            raise TypeError("cfg must be a SimulationCfg")
        dt, sweeps, gravity = cfg.dt, cfg.sweeps, cfg.gravity
        if not isinstance(cfg.solver, SolverSettings):
            raise TypeError("cfg.solver must be a SolverSettings")
        if dt is None or sweeps is None:
            raise ValueError("Expected dt and sweeps in cfg")
        solver_options = cfg.solver
        self._log_startup = cfg.log_startup
        interval = cfg.contact_warning_interval
        if isinstance(interval, bool) or not isinstance(interval, (int, np.integer)) or interval < 0:
            raise ValueError("contact_warning_interval must be a nonnegative integer")
        self._warning_interval = int(interval)
        self._last_warning_check = 0
        self._confinement = None
        self.viewer = None
        self._step_seconds = 0.0
        viewer_enabled, viewer_port = cfg.viewer, cfg.viewer_port
        if isinstance(model, SceneCfg):
            model = model.to_model()
        if not isinstance(model, Model):
            raise TypeError("Simulation requires one SceneCfg or Model. Use num_envs to create copies.")
        if (isinstance(num_envs, bool) or not isinstance(num_envs, (int, np.integer))
                or num_envs < 1):
            raise ValueError("num_envs must be a positive integer")
        if batch_execution is None:
            batch_execution = "concurrent" if num_envs > 1 else "serial"
        if batch_execution not in ("serial", "concurrent"):
            raise ValueError("batch_execution must be serial or concurrent")
        self.batch_execution = batch_execution
        self.length_unit = model.length_unit
        scale = model.units_per_meter
        gravity = np.asarray((0, 0, -9.81 * scale) if gravity is None else gravity,
                             dtype=float)
        if gravity.shape != (3,) or not np.isfinite(gravity).all():
            raise ValueError("Gravity must contain three finite components")
        gravity = tuple(gravity)
        if model.mpm is not None:
            cfg = model.mpm.settings
            if dt != cfg.dt or not np.allclose(gravity, cfg.gravity, rtol=0, atol=1e-9):
                raise ValueError("Simulation and MPM must use the same dt and gravity")
        cache_slack = 0.001 * scale if cache_slack is None else cache_slack
        if (not np.isfinite(dt) or dt <= 0
                or isinstance(sweeps, bool) or not isinstance(sweeps, (int, np.integer))
                or not 1 <= sweeps <= np.iinfo(np.int32).max):
            raise ValueError("Invalid step budget")
        if not np.isfinite(cache_slack) or cache_slack < 0 or cache_capacity < 0:
            raise ValueError("Invalid search cache settings")
        self.cache_slack, self.cache_capacity = (
            float(cache_slack),
            int(cache_capacity),
        )
        self._dt, self.sweeps = float(dt), int(sweeps)
        self._gravity = gravity
        from enjade.common.prepare import InitializationAlgo

        self.preparation = InitializationAlgo()
        self.rigid_geometry_cache = {}
        self.worlds = [
            World(model, dt=self.dt, gravity=gravity, preparation=self.preparation,
                  replicate_mpm=num_envs > 1)
            for _ in range(num_envs)
        ]
        self.time, self.failed = (0.0, False)
        self.graph = None
        self.device_run = None
        self.pcg_options = None
        self.runtime_batches = []
        self.solver_options = solver_options
        if viewer_enabled:
            from enjade.common.viewer import Viewer

            self.viewer = Viewer(self, port=viewer_port)
        if self._log_startup:
            logger = logging.getLogger("enjade")
            logger.info(
                "Simulation started | %d environments | dt=%g s | outer=%d | PCG=%d | %s",
                self.num_envs, self.dt, self.sweeps, self.solver_options.inner, self.batch_execution,
            )
            if self.viewer is not None:
                logger.info("Viser: %s", self.viewer.url)

    @property
    def fps(self) -> float:
        """Batch steps per second from the last successful synchronous step.

        Zero before stepping or after reset. Reading adds no GPU work or
        synchronization. The rate excludes viewer publication and pacing.
        """
        return 1.0 / self._step_seconds if self._step_seconds > 0 else 0.0


    @property
    def dt(self) -> float:
        """Duration of one step in seconds. Set this when creating the simulation."""
        return self._dt

    @property
    def gravity(self) -> tuple[float, float, float]:
        """Acceleration in model length units per second squared, set at construction."""
        return self._gravity

    @property
    def world(self):
        """The only world in a single-environment simulation."""
        if len(self.worlds) != 1:
            raise ValueError("Select an environment with sim.worlds[index]")
        return self.worlds[0]

    @property
    def num_envs(self) -> int:
        """Number of independent environments."""
        return len(self.worlds)

    def set_joint_control(self, name: str, *, target=None, velocity=None, effort=None,
                          kp=None, kd=None):
        """Set a named drive in every environment using scalars or per-world values."""
        if self.device_run is not None:
            raise RuntimeError("Use step() for host control or reset the captured run")
        fields = {}
        for col, value in enumerate((target, velocity, effort, kp, kd)):
            if value is None:
                continue
            values = np.broadcast_to(np.asarray(value, dtype=float), (self.num_envs,))
            if (not np.isfinite(values).all() or (np.abs(values) > np.finfo(np.float32).max).any()
                    or (col >= 3 and (values < 0).any())):
                raise ValueError("Control values must be finite float32 and gains nonnegative")
            fields[col] = values
        # Resolve every name before touching any control, including after a world replacement.
        joints = [world._driven_joint_id(name) for world in self.worlds]
        for i, (world, joint) in enumerate(zip(self.worlds, joints, strict=True)):
            for col, values in fields.items():
                world.joint_control[joint, col] = float(values[i])

    def _read_batch(self, arrays, device):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        shape = arrays[0].shape
        if any(array.shape != shape for array in arrays):
            raise ValueError("Batch readings require matching shapes. Read each world separately.")
        self._wait_for_device_run()
        if device == "cpu" and len(arrays) == 1:
            return arrays[0].numpy()[None]
        data = gpu.stack(arrays)
        return data.numpy() if device == "cpu" else data

    def positions(self, name: str | None = None, *, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy positions as (environments, vertices, 3), optionally for a named shell."""
        return self._read_batch([
            w.position_data if name is None else w.position_data[w.model.vertex_slice(name)]
            for w in self.worlds
        ], device)

    def velocities(self, name: str | None = None, *, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy velocities in model units per second, with the same layout as positions."""
        return self._read_batch([
            w.velocity if name is None else w.velocity[w.model.vertex_slice(name)]
            for w in self.worlds
        ], device)

    def joint_positions(self, name: str, *, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy one named joint coordinate per environment in environment order."""
        return self._read_batch([
            w.joint_state[w._driven_joint_id(name), 0] for w in self.worlds
        ], device)

    def body_poses(self, name: str, *, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy named body poses in environment order.

        The last axis holds xyz and a wxyz quaternion for rigid coordinates,
        or xyz and a column-major 3-by-3 matrix for affine coordinates.
        """
        return self._read_batch([
            w.body_pose[w.model.body_id(name)] for w in self.worlds
        ], device)

    @property
    def solver_options(self) -> SolverSettings:
        """Edit solver settings before the first step or graph capture."""
        return self.requested_pcg_options

    @solver_options.setter
    def solver_options(self, options: SolverSettings):
        if not isinstance(options, SolverSettings):
            raise TypeError("Expected SolverSettings")
        requested = replace(options)
        effective = self._effective_settings(requested)
        self._validate_solver_configuration((w.model for w in self.worlds), effective)
        if self.graph is not None or self.device_run is not None or self.time != 0:
            raise ValueError("Change solver settings before stepping or capturing a graph")
        if self.pcg_options != effective or any(
            batch.local_data.material_revisions
            != tuple(w.material_revision for w in batch.worlds)
            for batch in self.runtime_batches
        ):
            self._apply_solver_options(effective)
        # Keep references held by callers live across successive edits.
        if not hasattr(self, "requested_pcg_options"):
            self.requested_pcg_options = replace(requested)
            self.requested_pcg_options._owner = weakref.ref(self)
        else:
            for name in SolverSettings.__slots__:
                object.__setattr__(self.requested_pcg_options, name, getattr(requested, name))

    def _apply_solver_options(self, effective):
        # Assembly rebinds world buffers during setup. Keep the old bindings
        # alive until setup succeeds, since callers may still hold each world.
        old_sim = vars(self).copy()
        old_worlds = [vars(world).copy() for world in self.worlds]
        try:
            self.pcg_options = effective
            self._rebuild_solver()
            for world, old in zip(self.worlds, old_worlds, strict=True):
                if old.get("joints_attached"):
                    world.joint_control.copy_(old["joint_control"])
                if old.get("body_attached") and world.body_dofs == old["body_dofs"]:
                    world.body_target.copy_(old["body_target"])
        except Exception:
            for world, old in zip(self.worlds, old_worlds, strict=True):
                vars(world).clear()
                vars(world).update(old)
            vars(self).clear()
            vars(self).update(old_sim)
            raise

    def _effective_settings(self, requested):
        model = self.worlds[0].model
        if requested.hybrid_dat_coordinates == "auto":
            cloth = (not requested.comparison.global_ccd and not requested.refinement
                     and model.mpm is None and not model.analytic_collision and not model.joints
                     and model.soft_vertex_count and model.contact.self_contact and len(model.data.tri_indices)
                     and model.data.dat_group is None and all(b.mode == "static" for b in model.bodies)
                     and (not len(model.planes) or model.planes.tolist() == [[0., 0., 1., 0.]]))
            requested = replace(requested, hybrid_dat_coordinates="unit" if cloth else None)

        if not requested.residual_forwarding or not any(w.model.mpm is not None for w in self.worlds):
            return requested
        warnings.warn("MPM disables residual forwarding. See effective_pcg_options for per-batch settings.",
                      RuntimeWarning, stacklevel=3)
        if all(w.model.mpm is not None for w in self.worlds):
            return replace(requested, residual_forwarding=False)
        return requested

    @property
    def effective_pcg_options(self):
        """Effective settings in runtime_batches order, including MPM overrides."""
        return tuple(replace(self.pcg_options, residual_forwarding=solver.pcg.residual_forwarding)
                     for solver in self._solvers)

    @staticmethod
    def _validate_solver_configuration(models, options):
        models = tuple(models)
        if options.cloth_only_fb_offset:
            for model in models:
                if model.contact.normal_form == "minmap":
                    raise ValueError("Cloth-only FB offset requires FB contact")
                if abs(model.contact.radius - 0.0005) >= 1e-10:
                    raise ValueError("Cloth-only FB offset requires a 0.5 mm contact radius")
        if options.refinement:
            for model in models:
                if (model.mpm is not None or model.analytic_collision or model.joints or options.joint_dat
                        or options.point_dat or (model.bodies and not options.affine_bodies)):
                    raise ValueError("refinement supports mesh FEM and joint-free ABD with scalar DAT")
        if options.pdas and any(model.mpm is not None or model.analytic_collision for model in models):
            raise ValueError("PDAS requires mesh FEM contacts")
        if options.pd_cloth or options.coarse_modes:
            for model in models:
                if model.mpm is not None or len(model.data.tet_indices) or not len(model.data.tri_indices):
                    raise ValueError("Cloth PD and coarse modes require a triangle shell")
                if options.coarse_modes > model.soft_vertex_count:
                    raise ValueError("coarse_modes exceeds the cloth vertex count")
        if options.affine_bodies and any(model.mpm is not None for model in models):
            raise ValueError("MPM currently requires 6D rigid bodies")

    def _rebuild_solver(self):
        from enjade.solver.dual_state_step import DualStateSolve, TrialLineSearchAlgo
        from enjade.solver.pcg_step import PCGAlgo
        from enjade.assembly.bsr.step import AssemblyAlgo

        options = self.pcg_options
        if options is None:
            raise RuntimeError("Missing solver settings")
        self._validate_solver_configuration((w.model for w in self.worlds), options)
        self.device_run = None
        from ._schedule.execution import Execution
        self._execution = Execution(self, options)
        local_algorithms, plane_algorithms, contact_algorithms = self._group()
        self._solvers: list[DualStateSolve] = []
        self._dat_reports = []
        self._using_ccd = options.comparison.global_ccd
        self._saved_dat = ([], [])
        # The compiled programs depend on layout, not the world buffers.
        # Rebind to the new buffers on reset and reuse matching programs.
        from enjade.model.rigid import AffineBodiesAlgo
        from enjade.model.rigid import RigidBody6DAlgo

        fb_kernels = None
        if options.cloth_only_fb_offset:
            from enjade.solver._hybrid_dat.force_gap import cloth_fb_kernels

            fb_kernels = cloth_fb_kernels()

        body_type = AffineBodiesAlgo if options.affine_bodies else RigidBody6DAlgo
        for batch, local, plane, contact in zip(
            self.runtime_batches, local_algorithms, plane_algorithms, contact_algorithms
        ):
            mpm = batch.worlds[0].model.mpm
            joint = None
            body = None
            if batch.worlds[0].model.bodies:
                body = body_type(batch)
                batch.rigid_data = body.data
                if batch.worlds[0].model.joints:
                    from enjade.model.joint_state import JointAlgo

                    joint = JointAlgo(
                        batch.worlds,
                        integration=batch.integration,
                        body_count=body.count,
                        body_dofs=body.body_dofs,
                        rigid=body.data,
                    )
                    body.joint_data = batch.joint_data = joint.data
            if options.pd_cloth:
                from enjade.solver.galerkin_step import prepare_pd
                prepare_pd(local.data, batch.worlds[0])
            if mpm is not None:
                from enjade.model.mpm_step import MPMAssemblyAlgo

                assembly = MPMAssemblyAlgo.__new__(MPMAssemblyAlgo)
            else:
                assembly = AssemblyAlgo.__new__(AssemblyAlgo)
            AssemblyAlgo.__init__(
                assembly,
                batch.integration,
                contact_history=batch.contact_history,
                contact_inputs=batch.contact_inputs,
                local=local.data,
                plane=batch.plane_data,
                cursor=batch.cursor,
                degrees=batch.degrees,
                world=batch.worlds[0],
                body=batch.rigid_data,
                joints=batch.joint_data,
                body_dofs=body.body_dofs if body is not None else 6,
            )
            if mpm is not None:
                assembly.world = batch.worlds[0]
                assembly.__init__(mpm)
            concurrent_batches = len(self.runtime_batches) if self.batch_execution == "concurrent" else 1
            pcg = PCGAlgo(
                assembly.data,
                options.inner,
                pcg_radius=options.pcg_radius,
                pcg_neighbors=options.pcg_neighbors,
                concurrent_batches=concurrent_batches,
                residual_forwarding=options.residual_forwarding
                if mpm is None
                else False,
            )
            if options.coarse_modes:
                from enjade.solver.galerkin_step import ClothGalerkin
                pcg.coarse = ClothGalerkin(pcg, batch.worlds[0], options.coarse_modes, local.data, options.pd_cloth)
                pcg.solve = pcg.coarse.solve
            if joint is not None:
                joint.bind_assembly(assembly.data)
            if body is not None:
                body.bind_assembly(assembly.data)
            if mpm is None:
                assembly.bind(dynamic_pattern=contact.mesh_contacts)
            w = batch.worlds[0]
            contact.search_pages.query_plans = [
                w.preparation.query_plan(batch, i, contact.search_pages)
                for i in range(len(w.tree_specs))
            ]
            contact.search_pages.wide_trees = [
                w.preparation.wide_tree(
                    batch, i, w.trees[i][0].view(batch.size, nodes, 4)
                )
                for i, (_, nodes, _) in enumerate(w.tree_specs)
            ]
            owner = DualStateSolve(
                batch.integration, pcg, assembly, joint, local, plane, contact, body,
                dat_max_passes=options.dat_max_passes,
                joint_dat=options.joint_dat, point_dat=options.point_dat,
                hybrid_dat=options.hybrid_dat_coordinates is not None,
                fb_kernels=fb_kernels,
            )
            if options.refinement:
                from enjade.solver.refinement import Refinement
                owner.refinement = Refinement(owner)
            if options.linesearch:
                owner.linesearch = TrialLineSearchAlgo(
                    w.model, assembly.data, pcg.soft_result, contact.mesh_contacts,
                    batch.integration, batch.contact_history, batch.contact_inputs,
                    batch.plane_data, batch.rigid_data, batch.joint_data, local.data, w.initial_dt,
                    contact_compliance=contact.compliance,
                    contact_tangent_compliance=contact.tangent_compliance,
                    contact_area_weight=contact.area_weight,
                    integral=options.linesearch_method == "integral",
                    concurrent_batches=concurrent_batches,
                )
            if options.hybrid_dat_coordinates or options.comparison.global_ccd:
                if options.comparison.global_ccd:
                    from enjade.contact.global_ccd import bind as bind_ccd
                    self._saved_dat[0].append((owner.accept, owner.final_accept))
                    self._dat_reports.append(bind_ccd(owner, w.model, options.record_dat_stats))
                else:
                    from enjade.solver._hybrid_dat import bind
                    self._dat_reports.append(bind(
                        owner, w.model, options.hybrid_dat_coordinates, options.record_dat_stats,
                        jacobi_sweeps=options.comparison.hybrid_ubt_jacobi_sweeps,
                        final_ubt=options.comparison.hybrid_final_ubt, joint_solver=options.comparison.hybrid_joint_solver,
                        scalar_final=options.comparison.analytic_scalar_final,
                        motion_bounds=options.comparison.analytic_motion_bounds,
                        cloth_final_lp=options.cloth_final_lp,
                    ))
            self._execution.bind(owner, w)
            self._solvers.append(owner)
        self.preparation.finish()
        return self

    def set_coarse_correction(self, enabled):
        """Toggle the configured coarse correction while preserving recorded frames."""
        if self.graph is not None:
            raise ValueError("Change coarse correction before enable_graph or use capture_run")
        if self.pcg_options is None or not self.pcg_options.coarse_modes:
            raise ValueError("Set coarse_modes before toggling coarse correction")
        self._wait_for_device_run()
        for owner in self._solvers:
            pcg = owner.pcg
            pcg.solve = pcg.coarse.solve if enabled else pcg._solve
        if self.device_run is not None:
            self.device_run._capture_frames()

    @property
    def solvers(self):
        """Legacy inspection for non-hybrid solvers."""
        if self.pcg_options is not None and self.pcg_options.hybrid_dat_coordinates is not None:
            raise AttributeError("Hybrid DAT is managed by Simulation; use dat_report() for diagnostics")
        return self._solvers

    def dat_report(self, world=0):
        """Return a snapshot of the hybrid DAT configuration and requested counters."""
        if not self._dat_reports:
            raise ValueError("DAT reporting requires hybrid DAT")
        return self._dat_reports[world]()

    def _group(self):

        from enjade.assembly.local_step import CompactLocalAlgo, PlaneStoreAlgo
        from enjade.contact.runtime import ContactAlgo

        self.graph = None
        self._graph_settings = None
        self.runtime_batches = []
        local_algorithms = []
        plane_algorithms = []
        contact_algorithms = []
        # All solvers retain their own status row. A synchronous step reads
        # the whole batch once, including after replacing just one world.
        self._status = (gpu.stack([w.count for w in self.worlds]) if len(self.worlds) > 1
                        else self.worlds[0].count.view(1, 3))
        for index, world in enumerate(self.worlds):
            world.count = self._status[index]
            group = [world]
            batch = RuntimeBatch(group)
            batch.rigid_geometry_cache = self.rigid_geometry_cache
            plane = PlaneStoreAlgo(batch, pdas=self.pcg_options.pdas)
            batch.plane_data = plane.data
            plane_algorithms.append(plane)
            contact = ContactAlgo(
                group,
                batch.integration,
                plane.data,
                pdas=self.pcg_options.pdas,
                cache_slack=self.cache_slack,
                cache_capacity=self.cache_capacity,
            )
            batch.contact_history = contact.history
            batch.contact_inputs = contact.inputs
            contact_algorithms.append(contact)
            local = CompactLocalAlgo(batch)
            batch.local_data = local.data
            local_algorithms.append(local)
            self.runtime_batches.append(batch)
        self._batch_streams = (
            [gpu.Stream() for _ in self.runtime_batches[:-1]]
            if len(self.runtime_batches) > 1
            else []
        )
        return local_algorithms, plane_algorithms, contact_algorithms

    def _advance(self):
        self._dispatch(tuple(lambda s=solver: s.advance(self.sweeps) for solver in self._solvers))

    def _dispatch(self, jobs):
        """Fork independent jobs once. The caller owns the last job and the join."""
        if self.batch_execution == "serial" or len(jobs) == 1:
            for job in jobs:
                job()
            return
        with gpu.concurrent_worlds():
            caller = gpu.current_stream()
            for job, stream in zip(jobs[:-1], self._batch_streams, strict=True):
                stream.wait_stream(caller)
                with gpu.stream(stream):
                    job()
            jobs[-1]()
            for stream in self._batch_streams:
                caller.wait_stream(stream)

    def view(self, *, port=None, graph=True):
        """Run the local viewer until Ctrl+C, reusing an existing server if enabled."""
        from enjade.common.viewer import Viewer, serve

        viewer = self.viewer
        if viewer is None:
            viewer = Viewer(self, port=8080 if port is None else port, graph=graph)
            if self._log_startup:
                logging.getLogger("enjade").info("Viser: %s", viewer.url)
        elif port is not None and port != viewer.server.get_port():
            raise ValueError("Close the existing viewer before changing its port")
        serve(viewer)

    def close_viewer(self):
        """Stop the Viser server started through SimulationCfg."""
        if self.viewer is not None:
            self.viewer.close()

    def _check_confinement(self, frame):
        if not self._warning_interval or frame - self._last_warning_check < self._warning_interval:
            return
        from enjade.contact.confinement import ConfinementMonitor

        self._last_warning_check = frame
        if self._confinement is None:
            self._confinement = ConfinementMonitor()
        for index, world in enumerate(self.worlds):
            self._confinement.check(index, world, self.solver_options.cloth_only_fb_offset)

    def step(self):
        """Advance all worlds by dt seconds and wait for completion."""
        if self.device_run is not None:
            raise RuntimeError("Device graph owns this simulation; reset before step")
        if self.failed:
            raise RuntimeError("Simulation invalid after failed step; reset required")
        if any(
            (
                batch.local_data.material_revisions
                != tuple((w.material_revision for w in batch.worlds))
                for batch in self.runtime_batches
            )
        ):
            raise RuntimeError("Reset the simulation after material changes")
        if self.graph is None and self.pcg_options.outer_speed is not None:
            self.enable_graph()
        captured = getattr(self, "_graph_settings", None)
        if (captured is not None and captured[0] is self.graph
                and captured[1:] != (self.sweeps, self.batch_execution)):
            raise RuntimeError("Call enable_graph() again after changing the step budget or batch execution")
        begin = time.perf_counter()
        self._status[:, 2:].zero_()
        if self.graph is None:
            self._advance()
        else:
            self.graph.replay()
        statuses = self._status.numpy()[:, 2]
        elapsed = time.perf_counter() - begin
        for status in statuses:
            if status:
                for mask, error, message in (
                    (64, RuntimeError, "MPM state or domain failure; step rejected"),
                    (
                        32,
                        RuntimeError,
                        "DAT acceptance failed (invalid geometry or joint solve); anchor step rejected",
                    ),
                    (
                        4,
                        RuntimeError,
                        "Search cache capacity overflow; result invalid. Increase cache_capacity and reset.",
                    ),
                    (
                        1,
                        RuntimeError,
                        "Contact/candidate capacity overflow; result invalid. Increase capacity and reset.",
                    ),
                    (
                        16,
                        RuntimeError,
                        "Local PCG diagnostic failure; dual-state step rejected",
                    ),
                    (2, FloatingPointError, "Nonfinite dynamic state; result invalid"),
                ):
                    if status & mask:
                        self.failed = True
                        raise error(message)
        self.time += self.dt
        if self._warning_interval:
            self._check_confinement(round(self.time / self.dt))
        for world in self.worlds:
            mpm = world.model.mpm
            if mpm is not None:
                mpm.steps += 1
        self._step_seconds = time.perf_counter() - begin
        if self.viewer is not None:
            self.viewer.publish_if_due()
        return {
            "advance_seconds": elapsed,
            "complete_seconds": self._step_seconds,
            "world_steps": len(self.worlds),
            "physical_time": self.time,
        }

    def capture_run(self, *, controller=None, record=0):
        """Capture the device loop with the clock required by the controller.

        Concurrent worlds with no controller or bind_world use independent
        clocks. launch accepts a common count or a vector of window lengths.
        Serial execution and bind-only controllers share one frame clock.
        """
        return DeviceRunAlgo(self, controller=controller, record=record)

    def execution_report(self):
        """Read optional scheduling counters after a completed launch."""
        self._wait_for_device_run()
        return self._execution.report()

    def enable_graph(self):
        """Capture complete fixed steps without changing persistent state."""
        if self.device_run is not None:
            raise RuntimeError("Device graph already owns this simulation")
        self._execution.prepare()
        graph = gpu.Graph()
        with graph.capture():
            self._advance()
        self.graph = graph
        self._graph_settings = (graph, self.sweeps, self.batch_execution)

    def _wait_for_device_run(self):
        # A queued graph can still write particle state shared with the next solver.
        if self.device_run is not None:
            gpu.current_stream().wait_stream(self.device_run.previous_stream)

    def replace_world(self, index, model, positions, velocities):
        """Explicit topology/material replacement; history cold-starts in that world."""
        if model.length_unit != self.length_unit:
            raise ValueError("Replacement model must preserve Simulation length unit")
        models = [world.model for world in self.worlds]
        models[index] = model
        self._validate_solver_configuration(models, self.pcg_options)
        mpm = model.mpm
        if mpm is not None:
            if any(
                i != index and w.model.mpm is mpm for i, w in enumerate(self.worlds)
            ):
                raise ValueError("Each world must own an independent MPM state")
            if self.dt != mpm.settings.dt or not np.allclose(
                self.gravity, mpm.settings.gravity, rtol=0, atol=1e-9
            ):
                raise ValueError("Simulation and MPM must use the same dt and gravity")
        self._wait_for_device_run()
        self.worlds[index] = World(
            model,
            positions,
            velocities,
            self.dt,
            self.gravity,
            preparation=self.preparation,
        )
        self.pcg_options = self._effective_settings(replace(self.requested_pcg_options))
        self._rebuild_solver()

    def reset(self):
        from enjade.common.prepare import InitializationAlgo

        self._wait_for_device_run()
        old = self.worlds
        for world in old:
            if world.model.mpm is not None:
                world.model.mpm.reset()
        cloth_bases = self.preparation.cloth_bases
        self.preparation = InitializationAlgo()
        self.preparation.cloth_bases = cloth_bases
        self.rigid_geometry_cache = {}
        self.worlds = [
            World(
                w.model,
                *w.initial,
                self.dt,
                self.gravity,
                preparation=self.preparation,
            )
            for w in old
        ]
        self._rebuild_solver()
        self.failed = False
        self.time = 0.0
        self._last_warning_check = 0
        self._confinement = None
        self._step_seconds = 0.0
