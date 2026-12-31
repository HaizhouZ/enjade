"""Simulation lifecycle, public state access and multi-world dispatch."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike, NDArray
from typing_extensions import disjoint_base

from enjade.api import bindings
from enjade.api.device_run import Controller, DeviceRunAlgo
from enjade.api.world import RigidGeometryCache, RuntimeBatch, World, WorldTensor
from enjade.backend import runtime as gpu
from enjade.core.contracts import matches, setting_value
from enjade.core.lifecycle import (
    CaptureKey,
    StepGraph,
    StreamOrder,
    ordered,
)
from enjade.core.state import BindingOwner, binding_change
from enjade.execution.device_run import RunRecordingAlgo
from enjade.execution.episode import EpisodeReset, selection
from enjade.execution.settings import (
    SimulationCfg,
    SolverComparison,
    SolverSettings,
    effective_settings,
    iteration_count,
    world_settings,
)

__all__ = [
    "RunRecordingAlgo",
    "Simulation",
    "SimulationCfg",
    "SolverComparison",
    "SolverSettings",
    "WorldTensor",
]

if TYPE_CHECKING:
    from enjade.api.initialization import InitializationAlgo
    from enjade.api.model import Model
    from enjade.api.scene import SceneCfg
    from enjade.api.viewer import Viewer
    from enjade.domains.fem.rod import RodState
    from enjade.domains.fluid.stflip import FlowState
    from enjade.domains.mpm.particles import MPMAlgo
    from enjade.execution.scheduler.execution import Execution
    from enjade.interactions.contact.confinement import ConfinementMonitor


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
    rigid_geometry_cache: RigidGeometryCache
    #: World handles in environment order. Reacquire only after a full rebuild.
    worlds: list[World[gpu.Tensor]]
    #: Time after step() or the minimum episode time at the last run.result().
    time: float
    #: Viser server enabled through SimulationCfg, or None.
    viewer: Viewer | None
    _failed: bool
    _capture: StepGraph | DeviceRunAlgo | None = None
    pcg_options: SolverSettings | None
    runtime_batches: list[RuntimeBatch]
    using_ccd: bool
    _episode_reset: EpisodeReset | None
    capture_generation: object
    assembled_revisions: tuple[int, ...]
    execution: Execution
    _confinement: ConfinementMonitor | None

    @property
    def failed(self) -> bool:
        """A rejected frame needs reset. A CUDA execution fault needs a fresh worker."""
        return self._failed or self.stream_order.failure is not None

    @failed.setter
    def failed(self, failed: bool):
        self._failed = failed

    @property
    def bound_options(self) -> SolverSettings:
        if self.pcg_options is None:
            raise RuntimeError("No solver configuration is bound")
        return self.pcg_options

    def validate_bindings(self) -> None:
        if self.execution.worlds != tuple(self.worlds):
            raise RuntimeError("Execution refers to a different generation of worlds")
        for world in self.worlds:
            if (
                world.stream_order is not self.stream_order
                or world.using_ccd != self.using_ccd
            ):
                raise RuntimeError("World has a different runtime owner")
            if not world.has_solid and world.flow is None:
                raise RuntimeError("Missing MAC domain")
        solids = [w for w in self.worlds if w.has_solid]
        if len(self.runtime_batches) != len(solids) or len(
            self.execution.solvers
        ) != len(solids):
            raise RuntimeError("Each solid system needs exactly one batch and solver")
        for world, batch, solver in zip(
            solids, self.runtime_batches, self.execution.solvers, strict=True
        ):
            if (
                batch.worlds[0] is not world
                or solver.integration is not batch.integration
            ):
                raise RuntimeError("Solver and world must share integration state")
            if solver.pcg.inner != self.bound_options.inner:
                raise RuntimeError("Inconsistent iteration budget")

    def __init__(
        self,
        model: SceneCfg | Model,
        *,
        cfg: SimulationCfg | None = None,
        cache_slack: float | None = None,
        cache_capacity: int = 0,
        batch_execution: str | None = None,
        num_envs: int = 1,
    ):
        from enjade.api.model import Model
        from enjade.api.scene import SceneCfg

        if (
            isinstance(num_envs, bool)
            or not matches(num_envs, (int, np.integer))
            or num_envs < 1
        ):
            raise ValueError("num_envs must be a positive integer")
        if cfg is not None and not matches(cfg, SimulationCfg):
            raise TypeError("cfg must be a SimulationCfg")
        explicit_cfg = cfg is not None
        if cfg is not None and not matches(cfg.sweeps, type(None)):
            self.sweeps = cfg.sweeps
        scene = model if isinstance(model, SceneCfg) else None
        if scene is not None:
            model = scene.to_model(cfg)
        if not isinstance(model, Model):
            raise TypeError(
                "Simulation requires one SceneCfg or Model. Use num_envs to create copies."
            )
        defaults = (
            model.mpm.settings
            if model.mpm is not None
            else (model.fluid.settings if model.fluid is not None else None)
        )
        if cfg is None:
            cfg = SimulationCfg()
            if model.assets is not None and defaults is not None:
                cfg = replace(
                    cfg, dt=defaults.dt, sweeps=getattr(defaults, "sweeps", cfg.sweeps)
                )
        if model.assets is not None and defaults is not None and cfg.gravity is None:
            cfg = replace(cfg, gravity=defaults.gravity)
        dt, sweeps = cfg.dt, cfg.sweeps
        if not matches(cfg.solver, SolverSettings):
            raise TypeError("cfg.solver must be a SolverSettings")
        if matches(dt, type(None)) or matches(sweeps, type(None)):
            raise ValueError("Expected dt and sweeps in cfg")
        if not explicit_cfg:
            self.sweeps = sweeps
        solver_options = cfg.solver
        self._log_startup = cfg.log_startup
        interval = cfg.contact_warning_interval
        if (
            isinstance(interval, bool)
            or not matches(interval, (int, np.integer))
            or interval < 0
        ):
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
        gravity_array = np.asarray(
            (0, 0, -9.81 * scale) if cfg.gravity is None else cfg.gravity, dtype=float
        )
        if gravity_array.shape != (3,) or not np.isfinite(gravity_array).all():
            raise ValueError("Gravity must contain three finite components")
        gravity = (
            float(gravity_array[0]),
            float(gravity_array[1]),
            float(gravity_array[2]),
        )
        if model.mpm is not None:
            mpm = model.mpm.settings
            if dt != mpm.dt or not np.allclose(gravity, mpm.gravity, rtol=0, atol=1e-9):
                raise ValueError("Simulation and MPM must use the same dt and gravity")
        if model.fluid is not None:
            f = model.fluid.settings
            if abs(dt - f.dt) > 1e-8 or not np.allclose(
                gravity, f.gravity, rtol=0, atol=1e-9
            ):
                raise ValueError(
                    "Fluid and scene must use the same time step and gravity"
                )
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
        from enjade.api.initialization import InitializationAlgo

        self.stream_order = StreamOrder()
        self.warning_reset = gpu.zeros(num_envs, dtype=gpu.int32) if interval else None
        self.preparation = InitializationAlgo()
        self.rigid_geometry_cache = {}
        # Transfer a fresh compilation only after cloning it for the other worlds.
        self.worlds = [
            World(
                _owned_model=model
                if scene is not None and i == num_envs - 1
                else model.clone(),
                dt=self.dt,
                gravity=gravity,
                preparation=self.preparation,
                cache_capacity=self.cache_capacity,
            )
            for i in range(num_envs)
        ]
        self.time, self.failed = (0.0, False)
        self.pcg_options = None
        self.solver_options = solver_options
        # Naming a FEM mesh does not require capturing a material step.
        if (
            model.fluid is not None
            or model.strands
            or (model.mpm is not None and model.assets is not None)
        ):
            self.enable_graph()
        if viewer_enabled:
            from enjade.api.viewer import Viewer

            self.viewer = Viewer(self, port=viewer_port)
        if self._log_startup:
            logger = logging.getLogger("enjade")
            logger.info(
                "Simulation started | %d environments | dt=%g s | outer=%d | PCG=%d | %s",
                self.num_envs,
                self.dt,
                self.sweeps,
                self.solver_options.inner,
                self.batch_execution,
            )
            if self.viewer is not None:
                logger.info("Viser: %s", self.viewer.url)

    @property
    def topology(self):
        from enjade.api.topology import Topology

        return Topology(self)

    @property
    def rod(self) -> RodState | None:
        return self.world.rod

    @property
    def flow(self) -> FlowState | None:
        return self.world.flow

    @property
    def mpm(self) -> MPMAlgo | None:
        return self.world.mpm

    @property
    def graph(self) -> StepGraph | None:
        return self._capture if isinstance(self._capture, StepGraph) else None

    @graph.setter
    def graph(self, graph: StepGraph | None) -> None:
        if graph is not None and not matches(graph, StepGraph):
            raise TypeError("Use a step graph produced by enable_graph()")
        if graph is not None and self.device_run is not None:
            raise RuntimeError("Device graph already owns this simulation")
        if graph is not None or self.graph is not None:
            self._capture = graph

    @property
    def device_run(self) -> DeviceRunAlgo | None:
        return None if isinstance(self._capture, StepGraph) else self._capture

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
    def sweeps(self, value: int):
        self._sweeps = iteration_count("sweeps", value)

    @property
    def batch_execution(self) -> str:
        """Execution mode for independent batches."""
        return self._batch_execution

    @batch_execution.setter
    def batch_execution(self, value: str):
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
    def set_joint_control(
        self,
        name: str,
        *,
        target: ArrayLike | None = None,
        velocity: ArrayLike | None = None,
        effort: ArrayLike | None = None,
        kp: float | None = None,
        kd: float | None = None,
    ):
        """Set a named drive in every environment using scalars or per-world values."""
        if self.device_run is not None:
            raise RuntimeError("Use step() for host control or reset the captured run")
        fields: dict[int, NDArray[np.float64]] = {}
        for col, value in enumerate((target, velocity, effort, kp, kd)):
            if value is None:
                continue
            values = np.broadcast_to(np.asarray(value, dtype=float), (self.num_envs,))
            if (
                not np.isfinite(values).all()
                or (np.abs(values) > np.finfo(np.float32).max).any()
                or (col >= 3 and (values < 0).any())
            ):
                raise ValueError(
                    "Control values must be finite float32 and gains nonnegative"
                )
            fields[col] = values
        # Resolve every name before touching any control.
        joints = [world.driven_joint_id(name) for world in self.worlds]
        for i, (world, joint) in enumerate(zip(self.worlds, joints, strict=True)):
            for col, values in fields.items():
                world.joint_control[joint, col] = float(values[i])

    @ordered
    def _read_batch(
        self,
        arrays: list[gpu.Tensor],
        device: Literal["cpu", "cuda"],
        packed: bool = False,
    ) -> (
        NDArray[np.float32 | np.float64]
        | gpu.Tensor
        | tuple[NDArray[np.float32 | np.float64], NDArray[np.int64]]
        | tuple[gpu.Tensor, gpu.Tensor]
    ):
        def export(values: gpu.Tensor):
            if values.dtype == "float64":
                return values.numpy(expected=np.float64)
            return values.numpy(expected=np.float32)

        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        if packed:
            offsets = np.cumsum([0, *(len(a) for a in arrays)], dtype=np.int64)
            values = gpu.cat(arrays)
            if device == "cuda":
                return values, gpu.tensor(offsets)
            with allow_host_comm(
                reason="Export requested batched samples to CPU memory"
            ):
                return export(values), offsets
        shape = arrays[0].shape
        if any(array.shape != shape for array in arrays):
            raise ValueError(
                "Batch readings require matching shapes. Read each world separately."
            )
        if device == "cpu" and len(arrays) == 1:
            with allow_host_comm(
                reason="Export requested batched samples to CPU memory"
            ):
                return export(arrays[0])[None]
        data = gpu.stack(arrays)
        with allow_host_comm(reason="Export requested batched samples to CPU memory"):
            return export(data) if device == "cpu" else data

    @overload
    def positions(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[False] = False,
        device: Literal["cpu"] = "cpu",
    ) -> NDArray[np.float32 | np.float64]: ...

    @overload
    def positions(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[False] = False,
        device: Literal["cuda"],
    ) -> gpu.Tensor: ...

    @overload
    def positions(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[True],
        device: Literal["cpu"] = "cpu",
    ) -> tuple[NDArray[np.float32 | np.float64], NDArray[np.int64]]: ...

    @overload
    def positions(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[True],
        device: Literal["cuda"],
    ) -> tuple[gpu.Tensor, gpu.Tensor]: ...

    @ordered
    def positions(
        self,
        /,
        name: str | None = None,
        *,
        packed: bool = False,
        device: Literal["cpu", "cuda"] = "cpu",
    ):
        """Copy a dense batch, or return (concatenated samples, environment offsets)."""
        return self._read_batch(
            [w.sample_tensor(name, False) for w in self.worlds], device, packed
        )

    @overload
    def velocities(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[False] = False,
        device: Literal["cpu"] = "cpu",
    ) -> NDArray[np.float32 | np.float64]: ...

    @overload
    def velocities(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[False] = False,
        device: Literal["cuda"],
    ) -> gpu.Tensor: ...

    @overload
    def velocities(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[True],
        device: Literal["cpu"] = "cpu",
    ) -> tuple[NDArray[np.float32 | np.float64], NDArray[np.int64]]: ...

    @overload
    def velocities(
        self,
        /,
        name: str | None = None,
        *,
        packed: Literal[True],
        device: Literal["cuda"],
    ) -> tuple[gpu.Tensor, gpu.Tensor]: ...

    @ordered
    def velocities(
        self,
        /,
        name: str | None = None,
        *,
        packed: bool = False,
        device: Literal["cpu", "cuda"] = "cpu",
    ):
        """Copy velocities in the same layout as positions."""
        return self._read_batch(
            [w.sample_tensor(name, True) for w in self.worlds], device, packed
        )

    @ordered
    def set_forces(
        self,
        forces: ArrayLike | gpu.Tensor,
        *,
        material: str,
        env_ids: ArrayLike | gpu.Tensor | None = None,
        packed: bool = False,
    ) -> None:
        """Broadcast, batch, or concatenate forces in selected environment order."""
        if material not in ("rod", "fem"):
            raise ValueError(
                "Point loads require independent FEM nodes or rod sections"
            )
        mask = selection(
            self.num_envs, self.execution.batch_status.device, env_ids, None
        )
        with allow_host_comm(
            reason="Select target Worlds for an explicit host force update"
        ):
            ids = np.flatnonzero(mask.numpy() if isinstance(mask, gpu.Tensor) else mask)
        values = forces if isinstance(forces, gpu.Tensor) else np.asarray(forces)
        if packed:
            selected = [self.worlds[i] for i in ids]
            sizes = (
                [w.rod.n if w.rod is not None else 0 for w in selected]
                if material == "rod"
                else [w.topology.get("fem", 0) for w in selected]
            )
            with allow_host_comm(
                reason="Select target Worlds for an explicit host force update"
            ):
                offsets = np.cumsum([0, *sizes]).tolist()
            if values.shape != (offsets[-1], 3):
                raise ValueError(
                    "Packed forces must match the current selected topology"
                )
            rows = (values[a:b] for a, b in pairwise(offsets))
        else:
            if values.ndim == 3 and len(values) != len(ids):
                raise ValueError("Expected one force array per selected environment")
            rows = (values[i] if values.ndim == 3 else values for i in range(len(ids)))
        # Validate every world before changing loads in any world.
        loads = [
            self.worlds[i].prepare_forces(f, material)
            for i, f in zip(ids, rows, strict=True)
        ]
        for i, load in zip(ids, loads, strict=True):
            self.worlds[i].apply_forces(*load)

    @overload
    def joint_positions(
        self, name: str, *, device: Literal["cpu"] = "cpu"
    ) -> NDArray[np.float32 | np.float64]: ...

    @overload
    def joint_positions(self, name: str, *, device: Literal["cuda"]) -> gpu.Tensor: ...

    def joint_positions(self, name: str, *, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy one named joint coordinate per environment in environment order."""
        return self._read_batch(
            [w.joint_state[w.driven_joint_id(name), 0] for w in self.worlds], device
        )

    @overload
    def body_poses(
        self, name: str, *, device: Literal["cpu"] = "cpu"
    ) -> NDArray[np.float32 | np.float64]: ...

    @overload
    def body_poses(self, name: str, *, device: Literal["cuda"]) -> gpu.Tensor: ...

    def body_poses(self, name: str, *, device: Literal["cpu", "cuda"] = "cpu"):
        """Copy named body poses in environment order.

        The last axis holds xyz and a wxyz quaternion for rigid coordinates,
        or xyz and a column-major 3-by-3 matrix for affine coordinates.
        """
        return self._read_batch(
            [w.body_pose[w.model.body_id(name)] for w in self.worlds], device
        )

    @property
    def solver_options(self) -> SolverSettings:
        """Edit solver settings before the first step or graph capture."""
        return self.requested_pcg_options

    @solver_options.setter
    def solver_options(self, options: SolverSettings):
        if not matches(options, SolverSettings):
            raise TypeError("Expected SolverSettings")
        requested = replace(options)
        effective = self._effective_settings(requested)
        if self.graph is not None or self.device_run is not None or self.time != 0:
            raise ValueError(
                "Change solver settings before stepping or capturing a graph"
            )
        if self.pcg_options is not None and all(
            replace(bound, inner=effective.inner) == world_settings(w, effective)
            for w, bound in self.execution.settings.items()
        ):
            if effective.inner != self.pcg_options.inner:
                bindings.set_iteration_budget(self, self.sweeps, effective)
            else:
                self.pcg_options = effective
        else:
            with bindings.solver_update(self):
                if (
                    self.pcg_options is None
                    or effective.coarse_modes != self.pcg_options.coarse_modes
                ):
                    self._coarse_enabled = bool(effective.coarse_modes)
                self.pcg_options = effective
        # Keep references held by callers live across successive edits.
        if not hasattr(self, "requested_pcg_options"):
            self.requested_pcg_options = replace(requested)
            self.requested_pcg_options.bind_owner(self)
        else:
            for name in SolverSettings.__slots__:
                object.__setattr__(
                    self.requested_pcg_options, name, getattr(requested, name)
                )

    def _effective_settings(self, requested: SolverSettings):
        return effective_settings(self.worlds, requested)

    @property
    def effective_pcg_options(self):
        """Effective settings in runtime_batches order, including MPM overrides."""
        return tuple(replace(bound) for bound in self.execution.settings.values())

    @property
    def coarse_enabled(self) -> bool:
        return self._coarse_enabled

    def invalidate_capture(self) -> None:
        self.capture_generation = object()
        self._episode_reset = None
        self._capture = None

    @property
    def capture_settings(self) -> tuple[int, int, str, bool, bool]:
        return (
            self.sweeps,
            self.bound_options.inner,
            self.batch_execution,
            self.using_ccd,
            self._coarse_enabled,
        )

    def material_revisions(self) -> tuple[int, ...]:
        return tuple(w.material_revision for w in self.worlds)

    def materials_changed(self):
        return self.assembled_revisions != self.material_revisions()

    def check_ready(self, *, sections: bool = False) -> None:
        self.stream_order.check()
        if self.failed:
            raise RuntimeError("Simulation invalid after failed step; reset required")
        if self.materials_changed():
            raise RuntimeError("Reset the simulation after material changes")
        if (
            not sections
            and self.worlds[0].model.rod_sections is not None
            and not self.worlds[0].model.strands
        ):
            raise RuntimeError("Advance the coupled world through CudaRod")

    def set_coarse_correction(self, enabled: bool | str):
        """Toggle the configured coarse correction while preserving recorded frames."""
        if self.graph is not None:
            raise ValueError(
                "Change coarse correction before enable_graph or use capture_run"
            )
        if self.pcg_options is None or not self.pcg_options.coarse_modes:
            raise ValueError("Set coarse_modes before toggling coarse correction")
        setting_value(enabled, (bool, np.bool_), "Coarse correction requires a boolean")
        enabled = bool(enabled)
        if enabled == self._coarse_enabled:
            return
        pcgs = [owner.pcg for owner in self.execution.solvers]
        with bindings.edit_bindings(self, *pcgs):
            self._coarse_enabled = enabled
            for pcg in pcgs:
                pcg.correction = pcg.coarse if enabled else None

    @ordered
    def dat_report(self, world: int = 0):
        """Return a snapshot of the hybrid DAT configuration and requested counters."""
        report = self.execution.solvers[world].report
        if report is None:
            raise ValueError("DAT reporting requires hybrid DAT")
        return report()

    def publish_frame(
        self, frame: int, clocks: Sequence[int] | NDArray[np.integer] | None = None
    ):
        """Publish a captured step count, including independently clocked particles."""
        self.time = frame * self.dt
        for i, world in enumerate(self.worlds):
            world.publish_frame(frame if clocks is None else int(clocks[i]))

    def _advance(self) -> None:
        self.execution.dispatch(
            self.execution.frames, concurrent=self.batch_execution == "concurrent"
        )

    def view(self, *, port: int | None = None, graph: bool = True):
        """Run the local viewer until Ctrl+C, reusing an existing server if enabled."""
        from enjade.api.viewer import Viewer, serve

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

    def reset_warning_clock(self):
        self._last_warning_check = 0

    def check_confinement(self, frame: int):
        if (
            not self._warning_interval
            or frame - self._last_warning_check < self._warning_interval
        ):
            return
        from enjade.interactions.contact.confinement import ConfinementMonitor

        self._last_warning_check = frame
        # Consume device-mask resets only at an existing diagnostic readback.
        assert self.warning_reset is not None
        if self._confinement is not None:
            with allow_host_comm(
                reason="Report confinement for flagged worlds on synchronous return"
            ):
                warned = np.flatnonzero(self.warning_reset.numpy())
            for i in warned:
                self._confinement.previous.pop(int(i), None)
        self.warning_reset.zero_()
        if self._confinement is None:
            self._confinement = ConfinementMonitor()
        for index, world in enumerate(self.worlds):
            self._confinement.check(
                index, world, self.solver_options.cloth_only_fb_offset
            )

    def raise_status(self, status: np.int32):
        for mask, error, message in (
            (128, RuntimeError, "Rod solve failed"),
            (256, RuntimeError, "ST-FLIP transport or capacity failure"),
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
        if self.graph is None and self.bound_options.outer_speed is not None:
            self.enable_graph()
        graph = self.graph
        if graph is None or graph.sections:
            self.check_ready()
        begin = time.perf_counter()
        caller = gpu.current_stream()
        single = graph is not None and len(self.worlds) == 1
        if not single:
            self.execution.batch_status[:, 2:].zero_()
        # StepGraph acquires the caller's writes before replay. For one world
        # the synchronous status copy can join directly on the capture stream.
        with (
            gpu.stream(graph.stream) if graph is not None and single else nullcontext()
        ):
            if graph is None:
                self._advance()
            else:
                graph.replay()
            with allow_host_comm(
                reason="Report step failure on synchronous host return"
            ):
                statuses = self.execution.batch_status.numpy()[:, 2]
        self.stream_order.stream = caller
        for status in statuses:
            if status:
                self.raise_status(status)
        elapsed = time.perf_counter() - begin
        self.time += self.dt
        if self._warning_interval:
            self.check_confinement(round(self.time / self.dt))
        for world in self.worlds:
            world.publish_frame(world.frames + 1)
        self._step_seconds = time.perf_counter() - begin
        if self.viewer is not None:
            self.viewer.publish_if_due()
        return {
            "advance_seconds": elapsed,
            "complete_seconds": self._step_seconds,
            "world_steps": len(self.worlds),
            "physical_time": self.time,
        }

    def capture_run(
        self,
        *,
        controller: Controller | None = None,
        record: int = 0,
        joint_io: str | None = None,
    ) -> DeviceRunAlgo:
        """Capture the device loop with the clock required by the controller.

        Concurrent worlds with no controller or bind_world use independent
        clocks. launch accepts a common count or a vector of window lengths.
        Serial execution and bind-only controllers share one frame clock.
        For homogeneous robots, joint_io="position" or "effort" exposes contiguous
        run.joint_io.qpos, qvel and writable action via DLPack. Configure gains
        before capture. Reset restores captured controls. Rebind after rebuilding.
        """
        run = DeviceRunAlgo(
            self, controller=controller, record=record, joint_io=joint_io
        )
        with binding_change(self, run):
            self._capture = run
        return run

    @ordered
    def execution_report(self):
        """Read optional scheduling counters after a completed launch."""
        return self.execution.report()

    @ordered
    def enable_graph(self):
        """Capture complete fixed steps without changing persistent state."""
        if self.device_run is not None:
            raise RuntimeError("Device graph already owns this simulation")
        self.check_ready()
        self.graph = self.capture_step()

    def capture_step(
        self,
        *,
        sections: bool = False,
        previous: StepGraph | None = None,
        edited: int | None = None,
    ):
        self.execution.prepare()
        graph = StepGraph(self, sections=sections)
        if len(self.worlds) > 1:
            frames = self.execution.frames
            concurrent = self.batch_execution == "concurrent"
            span = self.execution.capture_span if concurrent else 1
            if span > 1:
                frames = tuple(
                    partial(
                        self.execution.dispatch,
                        frames[i : i + span],
                        concurrent=concurrent,
                    )
                    for i in range(0, len(frames), span)
                )
            if previous is not None and previous.span != span:
                previous = None
            graph.span = span
            graph.capture_frames(
                frames,
                concurrent,
                previous,
                edited // span if edited is not None else None,
            )
        else:

            def record_commands():
                self.execution.batch_status[:, 2:].zero_()
                self._advance()

            graph.capture(record_commands)
        return graph

    @ordered
    def reset(
        self,
        env_ids: ArrayLike | gpu.Tensor | None = None,
        *,
        mask: ArrayLike | gpu.Tensor | None = None,
    ) -> None:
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
            run.settle()
        selected = selection(
            self.num_envs, self.execution.batch_status.device, env_ids, mask
        )
        # Preserve the original CUDA mask for the kernel. Only synchronous
        # worlds publish their Python frame counters here.
        mask = selected
        if isinstance(selected, gpu.Tensor):
            with allow_host_comm(
                reason="Validate selected worlds for host reset and error recovery"
            ):
                selected = selected.numpy() != 0
        if not selected.any():
            return
        with allow_host_comm(
            reason="Validate selected worlds for host reset and error recovery"
        ):
            unresolved_failure = (
                not full
                and self.failed
                and np.any(self.execution.batch_status.numpy()[~selected, 2])
            )
        if unresolved_failure:
            raise RuntimeError("Include all failed worlds in the reset")
        graph = self.graph if run is None else run.step_graph
        stale = isinstance(graph, StepGraph) and graph.key != CaptureKey.record(self)
        with allow_host_comm(
            reason="Validate selected worlds for host reset and error recovery"
        ):
            ids = np.flatnonzero(selected).tolist()
        changes = (
            bindings.material_edits(self, selected) if self.materials_changed() else []
        )
        if (
            not matches(self.cache_capacity, (int, np.integer))
            or self.cache_capacity < 0
        ):
            raise ValueError("Invalid search cache capacity")
        resized = [i for i in ids if self._capacity_changed(i)]
        # A reset publishes all changed worlds together. Keep their previous
        # bindings and overlapping device rows until capture and reset succeed.
        with bindings.binding_transaction(self) if resized else nullcontext() as undo:
            if resized:
                for i in resized:
                    self.worlds[i].model.contact.validate()
                for i in resized:
                    w = self.worlds[i]
                    with bindings.solver_update(self, i, undo=undo):
                        w.cache_capacity = self.cache_capacity
                        if self._contact_limit(w) != w.cap:
                            w.bind_contact_inputs(w.initial[0])
                        elif (
                            self.cache_capacity or w.default_candidates
                        ) != w.candidate_capacity:
                            w.bind_candidates(w.integers)
            edited = bindings.refresh_materials(self, changes) if changes else []
            edited.extend(resized)
            if self._episode_reset is None:
                self._episode_reset = EpisodeReset(self, None)
            if isinstance(graph, StepGraph) and (stale or edited):
                reuse = not stale and len(edited) == 1
                graph = self.capture_step(
                    sections=graph.sections,
                    previous=graph if reuse else None,
                    edited=edited[0] if reuse else None,
                )
            self._episode_reset.launch(mask, run if not resized else None)
        self._capture = graph
        if full:
            self.time = self._step_seconds = 0.0
            self._last_warning_check = 0
            self._confinement = None
        for i in ids:
            world = self.worlds[i]
            world.cache_capacity = self.cache_capacity
            world.reset_frame()
        self.failed = False
        if (
            isinstance(graph, StepGraph)
            and graph.key.revisions != self.assembled_revisions
        ):
            graph.key = CaptureKey.record(self)

    @staticmethod
    def _contact_limit(world: World[gpu.Tensor]):
        from enjade.api.model import contact_capacity

        assert world.contact_dofs is not None
        return world.model.contact.capacity or contact_capacity(
            world.contact_dofs, 1024, 8
        )

    def _capacity_changed(self, index: int):
        world = self.worlds[index]
        if not world.has_solid:
            return False
        if self._contact_limit(world) != world.cap:
            return True
        # Automatic mesh and MPM pair capacities have different limits.
        if world.model.mpm_point_pairs:
            mpm_assembly = self.execution.solvers[index].mpm_assembly
            assert mpm_assembly is not None and world.mesh_budget is not None
            assert world.mpm is not None
            grid = mpm_assembly.solid_grid
            if len(grid.pairs) != world.mesh_budget.grid_pairs(
                len(world.mpm.x), world.model.contact.capacity
            ):
                return True
        if self.cache_capacity == world.cache_capacity:
            return False
        return (
            self.cache_capacity or world.default_candidates
        ) != world.candidate_capacity or world.search_capacity(
            self.cache_capacity
        ) != world.search_capacity(world.cache_capacity)
