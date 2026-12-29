"""Simulation lifecycle, public state access and multi-world dispatch."""
from __future__ import annotations

import logging
import time
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Literal

import numpy as np
from typing_extensions import disjoint_base

from enjade.common import runtime as gpu
from enjade.common.state import BindingOwner, Bindings, ManagedState, binding_change

from .device_run import DeviceRunAlgo
from .device_run import RunRecordingAlgo as RunRecordingAlgo
from .episode import EpisodeReset, selection
from .lifecycle import CaptureKey, StepGraph, StreamOrder, device_edit, ordered
from .settings import (
    SimulationCfg,
    SolverSettings,
    effective_settings,
    iteration_count,
    validate_solver_configuration,
    world_settings,
)
from .settings import (
    SolverComparison as SolverComparison,
)
from .world import RuntimeBatch, World
from .world import WorldTensor as WorldTensor

if TYPE_CHECKING:
    from enjade.common.prepare import InitializationAlgo
    from enjade.common.viewer import Viewer
    from enjade.contact.confinement import ConfinementMonitor
    from enjade.model.cohesion import BondedSheets
    from enjade.model.modeling import SceneCfg
    from enjade.model.particles import MPMAlgo
    from enjade.model.scene import Model

    from ._schedule.execution import Execution
    from .dual_state_step import DualStateSolve
    from .rod import RodState
    from .stflip import FlowState


@disjoint_base
class Simulation(BindingOwner):
    """Build independent environments from one scene configuration or compiled model.

    Set num_envs to the number of copies. Multiple environments run
    concurrently by default.
    """

    length_unit: str
    cache_slack: float
    cache_capacity: int
    preparation: InitializationAlgo
    rigid_geometry_cache: dict
    #: World handles in environment order. Reacquire only after a full rebuild.
    worlds: list[World]
    #: Time after step() or the minimum episode time at the last run.result().
    time: float
    #: Viser server enabled through SimulationCfg, or None.
    viewer: Viewer | None
    _failed: bool
    _capture: gpu.Graph | DeviceRunAlgo | None = None
    pcg_options: SolverSettings | None
    runtime_batches: list[RuntimeBatch]
    _batch_streams: list[gpu.Stream]
    _status: gpu.Tensor
    _using_ccd: bool
    _episode_reset: EpisodeReset | None
    _generation: object
    _assembled_revisions: tuple[int, ...]
    _solvers: list[DualStateSolve]
    _execution: Execution
    _confinement: ConfinementMonitor | None

    @property
    def failed(self) -> bool:
        """A rejected frame needs reset. A CUDA execution fault needs a fresh worker."""
        return self._failed or self._access.failure is not None

    @failed.setter
    def failed(self, failed: bool):
        self._failed = failed

    @property
    def _bound_options(self) -> SolverSettings:
        if self.pcg_options is None:
            raise RuntimeError("No solver configuration is bound")
        return self.pcg_options

    def validate_bindings(self) -> None:
        if self._execution.worlds != tuple(self.worlds):
            raise RuntimeError("Execution refers to a different generation of worlds")
        for world in self.worlds:
            if world._access is not self._access or world._using_ccd != self._using_ccd:
                raise RuntimeError("World has a different runtime owner")
            if not world.has_solid and world.flow is None:
                raise RuntimeError("Missing MAC domain")
        solids = [w for w in self.worlds if w.has_solid]
        if len(self.runtime_batches) != len(solids) or len(self._solvers) != len(solids):
            raise RuntimeError("Each solid system needs exactly one batch and solver")
        for world, batch, solver in zip(solids, self.runtime_batches, self._solvers, strict=True):
            if batch.worlds[0] is not world or solver.integration is not batch.integration:
                raise RuntimeError("Solver and world must share integration state")
            if solver.pcg.inner != self._bound_options.inner:
                raise RuntimeError("Inconsistent iteration budget")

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

        if (isinstance(num_envs, bool) or not isinstance(num_envs, (int, np.integer))
                or num_envs < 1):
            raise ValueError("num_envs must be a positive integer")
        if cfg is not None and not isinstance(cfg, SimulationCfg):
            raise TypeError("cfg must be a SimulationCfg")
        compiled = isinstance(model, Model) and model.assets is not None
        if isinstance(model, SceneCfg):
            model = model.to_model(cfg)
        if not isinstance(model, Model):
            raise TypeError("Simulation requires one SceneCfg or Model. Use num_envs to create copies.")
        defaults = model.mpm.settings if model.mpm is not None else (
            model.fluid.settings if model.fluid is not None else None
        )
        if cfg is None:
            cfg = SimulationCfg()
            if model.assets is not None and defaults is not None:
                cfg = replace(cfg, dt=defaults.dt, sweeps=getattr(defaults, "sweeps", cfg.sweeps))
        if model.assets is not None and defaults is not None and cfg.gravity is None:
            cfg = replace(cfg, gravity=defaults.gravity)
        dt, sweeps = cfg.dt, cfg.sweeps
        if not isinstance(cfg.solver, SolverSettings):
            raise TypeError("cfg.solver must be a SolverSettings")
        if dt is None or sweeps is None:
            raise ValueError("Expected dt and sweeps in cfg")
        self.sweeps = sweeps
        model._require_model_inputs()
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
        if batch_execution is None:
            batch_execution = "concurrent" if num_envs > 1 else "serial"
        self.batch_execution = batch_execution
        self.length_unit = model.length_unit
        scale = model.units_per_meter
        gravity_array = np.asarray((0, 0, -9.81 * scale) if cfg.gravity is None else cfg.gravity,
                             dtype=float)
        if gravity_array.shape != (3,) or not np.isfinite(gravity_array).all():
            raise ValueError("Gravity must contain three finite components")
        gravity = (float(gravity_array[0]), float(gravity_array[1]), float(gravity_array[2]))
        if model.mpm is not None:
            mpm = model.mpm.settings
            if dt != mpm.dt or not np.allclose(gravity, mpm.gravity, rtol=0, atol=1e-9):
                raise ValueError("Simulation and MPM must use the same dt and gravity")
        if model.fluid is not None:
            f = model.fluid.settings
            if abs(dt - f.dt) > 1e-8 or not np.allclose(gravity, f.gravity, rtol=0, atol=1e-9):
                raise ValueError("Fluid and scene must use the same time step and gravity")
        cache_slack = 0.001 * scale if cache_slack is None else cache_slack
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid step budget")
        if not np.isfinite(cache_slack) or cache_slack < 0 or cache_capacity < 0:
            raise ValueError("Invalid search cache settings")
        self.cache_slack, self.cache_capacity = (
            float(cache_slack),
            int(cache_capacity),
        )
        self._dt = float(dt)
        self._gravity = gravity
        gpu.acquire_gpu_process_lock()
        from enjade.common.prepare import InitializationAlgo

        self._access = StreamOrder()
        self._warning_reset = gpu.zeros(num_envs, dtype=gpu.int32) if interval else None
        self.preparation = InitializationAlgo()
        self.rigid_geometry_cache = {}
        self.worlds = [
            World(model, dt=self.dt, gravity=gravity, preparation=self.preparation, cache_capacity=self.cache_capacity,
                  replicate_materials=compiled or num_envs > 1)
            for _ in range(num_envs)
        ]
        self.time, self.failed = (0.0, False)
        self.pcg_options = None
        self.runtime_batches = []
        self.solver_options = solver_options
        if model.assets is not None or model.fluid is not None:
            self.enable_graph()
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
    def topology(self):
        from enjade.model.topology import Topology

        return Topology(self)

    @property
    def rod(self) -> RodState | None:
        return self.world.rod

    @property
    def flow(self) -> FlowState | None:
        return self.world.flow

    @property
    def bonds(self) -> BondedSheets | None:
        return self.world.bonds

    @property
    def mpm(self) -> MPMAlgo | None:
        return self.world.mpm

    @property
    def graph(self) -> gpu.Graph | None:
        return self._capture if isinstance(self._capture, gpu.Graph) else None

    @graph.setter
    def graph(self, graph):
        if graph is not None and not isinstance(graph, StepGraph):
            raise TypeError("Use a step graph produced by enable_graph()")
        if graph is not None and self.device_run is not None:
            raise RuntimeError("Device graph already owns this simulation")
        if graph is not None or self.graph is not None:
            self._capture = graph

    @property
    def device_run(self) -> DeviceRunAlgo | None:
        return None if isinstance(self._capture, gpu.Graph) else self._capture

    @property
    def fps(self) -> float:
        """Batch steps per second from the last successful synchronous step.

        Zero before stepping or after a full rebuild. Reading adds no GPU work or
        synchronization. The rate excludes viewer publication and pacing.
        """
        return 1.0 / self._step_seconds if self._step_seconds > 0 else 0.0

    @property
    def sweeps(self) -> int:
        """Number of outer iterations per step."""
        return self._sweeps

    @sweeps.setter
    def sweeps(self, value):
        self._sweeps = iteration_count("sweeps", value)

    @property
    def batch_execution(self) -> str:
        """Execution mode for independent batches."""
        return self._batch_execution

    @batch_execution.setter
    def batch_execution(self, value):
        if value not in ("serial", "concurrent"):
            raise ValueError("batch_execution must be serial or concurrent")
        self._batch_execution = value

    @property
    def dt(self) -> float:
        """Duration of one step in seconds. Set this when creating the simulation."""
        return self._dt

    @property
    def gravity(self) -> tuple[float, float, float]:
        """Acceleration in model length units per second squared, set at construction."""
        return self._gravity

    @property
    def world(self) -> World[gpu.Tensor]:
        """The only world in a single-environment simulation."""
        if not self.worlds:
            raise ValueError("Standalone ST-FLIP has no solid world")
        if len(self.worlds) != 1:
            raise ValueError("Select an environment with sim.worlds[index]")
        return self.worlds[0]

    @property
    def num_envs(self) -> int:
        """Number of independent environments."""
        return len(self.worlds)

    @ordered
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
        # Resolve every name before touching any control.
        joints = [world._driven_joint_id(name) for world in self.worlds]
        for i, (world, joint) in enumerate(zip(self.worlds, joints, strict=True)):
            for col, values in fields.items():
                world.joint_control[joint, col] = float(values[i])

    @ordered
    def _read_batch(self, arrays, device, packed=False):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        if packed:
            offsets = np.cumsum([0, *(len(a) for a in arrays)], dtype=np.int64)
            values = gpu.cat(arrays)
            if device == "cuda":
                return values, gpu.tensor(offsets)
            return values.numpy(), offsets
        shape = arrays[0].shape
        if any(array.shape != shape for array in arrays):
            raise ValueError("Batch readings require matching shapes. Read each world separately.")
        if device == "cpu" and len(arrays) == 1:
            return arrays[0].numpy()[None]
        data = gpu.stack(arrays)
        return data.numpy() if device == "cpu" else data

    @ordered
    def positions(self, name: str | None = None, *, packed=False, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy a dense batch, or return (concatenated samples, environment offsets)."""
        return self._read_batch([w._samples(name, False) for w in self.worlds], device, packed)

    @ordered
    def velocities(self, name: str | None = None, *, packed=False, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy velocities in the same layout as positions."""
        return self._read_batch([w._samples(name, True) for w in self.worlds], device, packed)

    @ordered
    def set_forces(self, forces, *, material, env_ids=None, packed=False):
        """Broadcast, batch, or concatenate forces in selected environment order."""
        if material not in ("rod", "fem"):
            raise ValueError("Point loads require independent FEM nodes or rod sections")
        mask = selection(self, env_ids, None)
        ids = np.flatnonzero(mask.numpy() if isinstance(mask, gpu.Tensor) else mask)
        values = forces if isinstance(forces, gpu.Tensor) else np.asarray(forces)
        if packed:
            sizes = [sum(self.worlds[i].model.strand_sizes) if material == "rod"
                     else self.worlds[i].topology.get("fem", 0) for i in ids]
            offsets = np.cumsum([0, *sizes]).tolist()
            if values.shape != (offsets[-1], 3):
                raise ValueError("Packed forces must match the current selected topology")
            rows = (values[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True))
        else:
            if values.ndim == 3 and len(values) != len(ids):
                raise ValueError("Expected one force array per selected environment")
            rows = (values[i] if values.ndim == 3 else values for i in range(len(ids)))
        # Validate every world before changing loads in any world.
        loads = [self.worlds[i]._prepare_forces(f, material) for i, f in zip(ids, rows, strict=True)]
        for i, load in zip(ids, loads, strict=True):
            self.worlds[i]._apply_forces(*load)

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
        if self.graph is not None or self.device_run is not None or self.time != 0:
            raise ValueError("Change solver settings before stepping or capturing a graph")
        if self.pcg_options is not None and replace(self.pcg_options, inner=effective.inner) == effective:
            if effective.inner != self.pcg_options.inner:
                self._set_iteration_budget(self.sweeps, effective)
        else:
            with self._solver_update():
                if self.pcg_options is None or effective.coarse_modes != self.pcg_options.coarse_modes:
                    self._coarse_enabled = bool(effective.coarse_modes)
                self.pcg_options = effective
        # Keep references held by callers live across successive edits.
        if not hasattr(self, "requested_pcg_options"):
            self.requested_pcg_options = replace(requested)
            self.requested_pcg_options._owner = weakref.ref(self)
        else:
            for name in SolverSettings.__slots__:
                object.__setattr__(self.requested_pcg_options, name, getattr(requested, name))

    def _set_iteration_budget(self, outer, options):
        settings = {w: world_settings(w, options) for w in self.worlds}
        pcgs = [owner.pcg for owner in self._solvers]
        grids = [o._mpm.solid_grid for o in self._solvers if o._mpm is not None]
        with self._edit_bindings(self._execution, *pcgs, *grids):
            self.sweeps = outer
            self.pcg_options = options
            self._execution.settings = settings
            for pcg in pcgs:
                pcg.set_inner(options.inner)

    @contextmanager
    def _binding_transaction(self):
        self._access.acquire()
        existing = self.worlds
        embeddings = [w.mpm.embedding_state for w in existing if w.mpm is not None]
        with device_edit() as undo, binding_change(self, *existing, *embeddings):
            self.preparation = self.preparation.fork()
            self.rigid_geometry_cache = {k: v.copy() for k, v in self.rigid_geometry_cache.items()}
            for world in existing:
                world.preparation = self.preparation
            yield undo

    @contextmanager
    def _solver_update(self, index=None, *, migrate=None, recapture=False, undo=None):
        """Keep existing world handles and graph bindings usable on a failed build."""
        if self.pcg_options is None:
            yield
            self._rebuild_solver()
            return
        existing = self.worlds
        previous = self.graph if recapture and len(existing) > 1 else None
        if not isinstance(previous, StepGraph) or not previous.key.current(self):
            previous = None
        with self._binding_transaction() if undo is None else nullcontext(undo) as undo:
            # Buffers written during assembly construction journal their
            # overlapping live ranges at the point of reservation.
            edited = range(len(existing)) if index is None else (index,)
            for i in edited:
                w = existing[i]
                w.scratch_storage = w.scratch_storage.copy()
                w._binding_undo = undo
                if index is not None:
                    for live in (w.count, self._execution.counters[i]):
                        undo.append((live, live.clone()))
                if w.has_solid:
                    rigid = self.runtime_batches[i].rigid_data
                    if rigid is not None:
                        undo.append((rigid.curve, rigid.curve.clone()))
                        if migrate is not None:
                            undo.append((rigid.motion, rigid.motion.clone()))
            yield undo
            if index is None:
                self._rebuild_solver()
            else:
                self._rebuild_solver(index)
                # A failed edit must leave the previous graph and bindings usable.
                if migrate is not None:
                    migrate(self.worlds[index])
                if recapture and self.graph is None:
                    if previous is None:
                        self.enable_graph()
                    else:
                        self._check_ready()
                        self.graph = self._capture_step(previous=previous, edited=index)
            for i in edited:
                existing[i]._binding_undo = None

    @contextmanager
    def _edit_bindings(self, *owners: ManagedState[Bindings]):
        """Settle previous frames before beginning an atomic live rebind."""
        run = self.device_run
        if run is not None:
            run._check_current()
            run._settle()
            if self.failed:
                raise ValueError("Reset the failed simulation before changing the solver")
        else:
            self._check_ready()
        # A failed capture must keep the completed frame clock and old graph.
        participants = () if run is None else (run,)
        with binding_change(self, *participants, *owners):
            yield
            if run is not None:
                run._capture_frames()

    def _effective_settings(self, requested):
        return effective_settings(self.worlds, requested)

    @property
    def effective_pcg_options(self):
        """Effective settings in runtime_batches order, including MPM overrides."""
        return tuple(replace(world_settings(w, self.pcg_options)) for w in self.worlds)

    _validate_solver_configuration = staticmethod(validate_solver_configuration)

    def _rebuild_solver(self, index=None):
        from ._schedule.build import rebuild_solver

        return rebuild_solver(self, index)

    def _material_revisions(self):
        return tuple(w.material_revision for w in self.worlds)

    def _materials_changed(self):
        return self._assembled_revisions != self._material_revisions()

    def _check_ready(self, *, sections=False):
        self._access.check()
        if self.failed:
            raise RuntimeError("Simulation invalid after failed step; reset required")
        if self._materials_changed():
            raise RuntimeError("Reset the simulation after material changes")
        if not sections and self.worlds[0].model.rod_sections is not None and not self.worlds[0].model.strands:
            raise RuntimeError("Advance the coupled world through CudaRod")

    def set_coarse_correction(self, enabled):
        """Toggle the configured coarse correction while preserving recorded frames."""
        if self.graph is not None:
            raise ValueError("Change coarse correction before enable_graph or use capture_run")
        if self.pcg_options is None or not self.pcg_options.coarse_modes:
            raise ValueError("Set coarse_modes before toggling coarse correction")
        if not isinstance(enabled, (bool, np.bool_)):
            raise ValueError("Coarse correction requires a boolean")
        enabled = bool(enabled)
        if enabled == self._coarse_enabled:
            return
        pcgs = [owner.pcg for owner in self._solvers]
        with self._edit_bindings(*pcgs):
            self._coarse_enabled = enabled
            for pcg in pcgs:
                pcg.correction = pcg.coarse if enabled else None

    @property
    def solvers(self):
        """Legacy inspection for non-hybrid solvers."""
        if self.pcg_options is not None and self.pcg_options.hybrid_dat_coordinates is not None:
            raise AttributeError("Hybrid DAT is managed by Simulation; use dat_report() for diagnostics")
        return self._solvers

    @ordered
    def dat_report(self, world=0):
        """Return a snapshot of the hybrid DAT configuration and requested counters."""
        report = self._solvers[world].report
        if report is None:
            raise ValueError("DAT reporting requires hybrid DAT")
        return report()

    def _set_frame(self, frame, clocks=None):
        """Publish a captured step count, including independently clocked particles."""
        self.time = frame * self.dt
        for i, world in enumerate(self.worlds):
            world._publish_frame(frame if clocks is None else int(clocks[i]))

    def _advance(self):
        self._dispatch(self._execution.frames)

    def _dispatch(self, jobs):
        """Fork independent jobs once. The caller owns the last job and the join."""
        if self.batch_execution == "serial" or len(jobs) == 1:
            for job in jobs:
                job()
            return
        with gpu.concurrent_worlds():
            caller = gpu.current_stream()
            streams = self._batch_streams[:len(jobs)-1]
            for job, stream in zip(jobs[:-1], streams, strict=True):
                stream.wait_stream(caller)
                with gpu.stream(stream):
                    job()
            jobs[-1]()
            for stream in streams:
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
        # Consume device-mask resets only at an existing diagnostic readback.
        assert self._warning_reset is not None
        if self._confinement is not None:
            for i in np.flatnonzero(self._warning_reset.numpy()):
                self._confinement.previous.pop(int(i), None)
        self._warning_reset.zero_()
        if self._confinement is None:
            self._confinement = ConfinementMonitor()
        for index, world in enumerate(self.worlds):
            self._confinement.check(index, world, self.solver_options.cloth_only_fb_offset)

    def _raise_status(self, status):
        for mask, error, message in (
            (128, RuntimeError, "Rod solve failed"),
            (256, RuntimeError, "ST-FLIP transport or capacity failure"),
            (512, RuntimeError, "Invalid cohesive triangle or load"),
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
        raise RuntimeError(f"Unknown solver status {status}")


    @ordered
    def step(self):
        """Advance the entire scene once, including coupled materials."""
        if self.device_run is not None:
            raise RuntimeError("Device graph owns this simulation; reset before step")
        self._check_ready()
        if self.graph is None and self._bound_options.outer_speed is not None:
            self.enable_graph()
        if isinstance(self.graph, StepGraph) and not self.graph.key.current(self):
            raise RuntimeError("Call enable_graph() again after changing the solver or step settings")
        begin = time.perf_counter()
        self._status[:, 2:].zero_()
        graph = self.graph
        if graph is None:
            self._advance()
        else:
            graph.replay()
        for status in self._status.numpy()[:, 2]:
            if status:
                self._raise_status(status)
        elapsed = time.perf_counter() - begin
        self.time += self.dt
        if self._warning_interval:
            self._check_confinement(round(self.time / self.dt))
        for world in self.worlds:
            world._publish_frame(world.frames + 1)
        self._step_seconds = time.perf_counter() - begin
        if self.viewer is not None:
            self.viewer.publish_if_due()
        return {
            "advance_seconds": elapsed,
            "complete_seconds": self._step_seconds,
            "world_steps": len(self.worlds),
            "physical_time": self.time,
        }

    def capture_run(self, *, controller=None, record=0, joint_io=None):
        """Capture the device loop with the clock required by the controller.

        Concurrent worlds with no controller or bind_world use independent
        clocks. launch accepts a common count or a vector of window lengths.
        Serial execution and bind-only controllers share one frame clock.
        For homogeneous robots, joint_io="position" or "effort" exposes contiguous
        run.joint_io.qpos, qvel and writable action via DLPack. Configure gains
        before capture. Reset restores captured controls. Rebind after rebuilding.
        """
        return DeviceRunAlgo(self, controller=controller, record=record, joint_io=joint_io)

    @ordered
    def execution_report(self):
        """Read optional scheduling counters after a completed launch."""
        return self._execution.report(self._solvers)

    @ordered
    def enable_graph(self):
        """Capture complete fixed steps without changing persistent state."""
        if self.device_run is not None:
            raise RuntimeError("Device graph already owns this simulation")
        self._check_ready()
        self.graph = self._capture_step()

    def _capture_step(self, *, sections=False, previous=None, edited=None):
        self._execution.prepare()
        graph = StepGraph(self, sections=sections)
        if len(self.worlds) > 1:
            frames = self._execution.frames
            concurrent = self.batch_execution == "concurrent"
            span = self._execution.capture_span if concurrent else 1
            if span > 1:
                frames = tuple(partial(self._dispatch, frames[i:i+span]) for i in range(0, len(frames), span))
            if previous is not None and previous.span != span:
                previous = None
            graph.span = span
            graph.capture_frames(frames, concurrent, previous, edited // span if edited is not None else None)
        else:
            with graph.capture():
                if sections:
                    self._status[:, 2:].zero_()
                self._advance()
        return graph

    @ordered
    def reset(self, env_ids=None, *, mask=None):
        """Reset all worlds or selected episodes in place.

        With no arguments, reset every environment and release device-run control.
        Material edits must be included in the selection. Unchanged bindings and
        compatible step graphs survive both full and selected resets.
        Synchronous stepping keeps the global clock. Captured runs reset the
        selected device clocks and publish time and errors on run.result().
        """
        full = env_ids is None and mask is None
        run = self.device_run
        if run is not None:
            if not full:
                run.reset(env_ids, mask=mask)
                return
            run._settle()
        selected = selection(self, env_ids, mask)
        # Preserve the original CUDA mask for the kernel. Only synchronous
        # worlds publish their Python frame counters here.
        mask = selected
        if isinstance(selected, gpu.Tensor):
            selected = selected.numpy() != 0
        if not selected.any():
            return
        if not full and self.failed and np.any(self._status.numpy()[~selected, 2]):
            raise RuntimeError("Include all failed worlds in the reset")
        graph = self.graph if run is None else run.step_graph
        stale = isinstance(graph, StepGraph) and graph.key != CaptureKey.record(self)
        ids = np.flatnonzero(selected).tolist()
        changes = self._material_edits(selected) if self._materials_changed() else []
        if not isinstance(self.cache_capacity, (int, np.integer)) or self.cache_capacity < 0:
            raise ValueError("Invalid search cache capacity")
        resized = [i for i in ids if self._capacity_changed(self.worlds[i])]
        # A reset publishes all changed worlds together. Keep their previous
        # bindings and overlapping device rows until capture and reset succeed.
        with self._binding_transaction() if resized else nullcontext() as undo:
            if resized:
                from enjade.model.topology import rebind_geometry

                for i in resized:
                    self.worlds[i].model.contact.validate()
                for i in resized:
                    rebind_geometry(self, i, undo=undo)
            edited = self._refresh_materials(changes) if changes else []
            edited.extend(resized)
            if self._episode_reset is None:
                self._episode_reset = EpisodeReset(self, None)
            if isinstance(graph, StepGraph) and (stale or edited):
                reuse = not stale and len(edited) == 1
                graph = self._capture_step(sections=graph.sections, previous=graph if reuse else None,
                                           edited=edited[0] if reuse else None)
            self._episode_reset.launch(mask, run if not resized else None)
        self._capture = graph
        if full:
            self.time = self._step_seconds = 0.
            self._last_warning_check = 0
            self._confinement = None
        for i in ids:
            world = self.worlds[i]
            world.cache_capacity = self.cache_capacity
            world._body_goals.clear()
            world._publish_frame(0)
        self.failed = False
        if isinstance(graph, StepGraph) and graph.key.revisions != self._assembled_revisions:
            graph.key = CaptureKey.record(self)

    def _capacity_changed(self, world):
        if not world.has_solid:
            return False
        from enjade.model.scene import contact_capacity

        limit = world.model.contact.capacity or contact_capacity(world.contact_dofs, 1024, 8)
        if limit != world.cap:
            return True
        if self.cache_capacity == world.cache_capacity:
            return False
        return ((self.cache_capacity or world._default_candidates) != world.candidate_capacity
                or world.search_capacity(self.cache_capacity) != world.search_capacity(world.cache_capacity))

    def _material_edits(self, selected):
        changed = [i for i, w in enumerate(self.worlds)
                   if w.material_revision != self._assembled_revisions[i]]
        if isinstance(selected, gpu.Tensor):
            selected = selected.numpy() != 0
        if not selected[changed].all():
            raise RuntimeError("Include all worlds with material changes in the reset")
        return changed

    def _refresh_materials(self, changed):
        from ._schedule.build import refresh_materials

        # A resized world has already packed its new materials.
        return refresh_materials(self, [i for i in changed
                                        if self.worlds[i].material_revision != self._assembled_revisions[i]])
