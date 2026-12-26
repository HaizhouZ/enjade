"""GPU ST-FLIP with optional gas transport and iterative mesh coupling."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np
from typing_extensions import disjoint_base

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.particle_diagnostics import ENERGY_STAGES, components

from .lifecycle import StreamOrder

if TYPE_CHECKING:
    from enjade.solver.rod import CudaRod, RodState
    from enjade.solver.runtime import Simulation
    from enjade.solver.world import World


@dataclass(frozen=True)
@disjoint_base
class STFLIPSettings:
    box: tuple[float, float, float]
    dt: float
    spacing: float
    particle_spacing: float
    radius: float
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    pressure_iterations: int = 40
    flip: float = 0.95
    jitter: float = 1.0
    seed: int = 2026
    phase_scale: float = 0.5
    shifts: int = 0
    link_capacity: int = 2097152
    viscosity: float = 0.0  # dynamic viscosity, Pa s
    viscosity_iterations: int = 8
    surface_tension: float = 0.0  # N/m
    contact_angle: float | None = None  # degrees through water
    hysteresis: float = 0.0  # half width in degrees
    wetting_speed: float = 0.01
    air_density: float = 0.0  # kg/m^3, zero selects atmospheric pressure
    coupling_iterations: int = 1
    relaxation: float = 0.5
    dynamic_topology: bool = False
    sparse: bool = True
    balanced: bool = True
    wall_slip: float | None = None  # Navier slip length, m. None = free slip.
    diagnostics: bool = False
    warm_start: bool = True
    cache_bins: bool = True
    sort_particles: bool = True
    pressure_tolerance: float = 1.0e-5
    polynomial_pcg: bool | None = None  # defaults on for gas
    coupling_tolerance: float = 0.0
    conservative: bool = False  # isolated fluid + mesh, no domain-wall impulse

    def validate(self, simulation, controller):
        if (
            min(self.dt, self.spacing, self.particle_spacing, self.radius, self.phase_scale) <= 0
            or not 0 <= self.flip <= 1
            or not 0 <= self.jitter <= 1
            or not 0 <= self.shifts <= 8
            or (self.shifts and self.particle_spacing > self.spacing)
            or self.link_capacity < 1
            or len(self.box) != 3
            or len(self.gravity) != 3
            or min(self.box) <= 2 * self.radius
            or not np.isfinite(
                [
                    *self.box,
                    *self.gravity,
                    self.dt,
                    self.spacing,
                    self.particle_spacing,
                    self.radius,
                    self.phase_scale,
                ]
            ).all()
        ):
            raise ValueError("Invalid ST-FLIP settings")
        theta = self.contact_angle
        if (
            not all(
                type(i) is int and i > 0
                for i in (
                    self.viscosity_iterations,
                    self.coupling_iterations,
                    self.pressure_iterations,
                )
            )
            or not np.isfinite(
                [
                    self.viscosity,
                    self.surface_tension,
                    self.air_density,
                    self.hysteresis,
                    self.wetting_speed,
                ]
            ).all()
            or min(self.viscosity, self.surface_tension, self.air_density, self.hysteresis) < 0
            or self.wetting_speed <= 0
            or self.air_density > 1000
            or (
                self.wall_slip is not None
                and (not np.isfinite(self.wall_slip) or self.wall_slip < 0)
            )
            or not 0 <= self.pressure_tolerance < 1
            or not 0 <= self.coupling_tolerance < 1
            or (self.conservative and (simulation is None or self.air_density))
            or not 0 < self.relaxation <= 1
            or (theta is not None and not self.hysteresis < theta < 180 - self.hysteresis)
            or (self.hysteresis and theta is None)
            or (theta is not None and not self.surface_tension)
            or (self.dynamic_topology and controller is not None)
            or (
                simulation is None and (self.dynamic_topology or self.coupling_iterations > 1)
            )
        ):
            raise ValueError("Invalid ST-FLIP transport, wetting or coupling options")


Rod = TypeVar("Rod", bound="RodState | CudaRod")


class _FlowKernels(ABC, Generic[Rod]):
    """Shared MAC grid storage and bound device operations."""

    _bound: bool
    world: World[gpu.Tensor] | None

    @abstractmethod
    def _current(self) -> bool: ...

    @abstractmethod
    def _rebind(self, owner): ...

    def __init__(self, x, v, settings, world: World[gpu.Tensor] | None, rod: Rod | None, controller=None):
        self.settings = s = settings
        self._iterations = 0
        self.rod: Rod | None = rod
        self.material_ids = None
        if rod is not None:
            self._rod_frame = rod.frames
        x, v = np.asarray(x, np.float32), np.asarray(v, np.float32)
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or not len(x)
            or x.shape != v.shape
            or not np.isfinite(x).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("Expected finite, matching (N,3) initial states")
        s.validate(world if world is not None and world.has_solid else None, controller)
        if (x < 0).any() or (x > s.box).any():
            raise ValueError("Initial particles outside grid")
        if world is None:
            gpu.acquire_gpu_process_lock("cuda")
        self.x = gpu.tensor(x)
        self.v = gpu.tensor(v)
        self.render = self.x.clone()
        self.lag = gpu.zeros(len(x))
        self.initial = (self.x.clone(), self.v.clone())
        self._access = world._access if world is not None else StreamOrder()
        self._access.acquire()
        self._bind_solid(world)
        self._allocate_grid(world)
        self.checkpoint = None
        self.initial_flow: tuple[gpu.Tensor, ...] | None = None

    def _bind_solid(self, w: World[gpu.Tensor] | None):
        s, rod = self.settings, self.rod
        self.solid = None
        self.world = None
        self.affine = None
        self.now = self.prev = self.impulse = self.tri = None
        if w is None or (self._bound and not w.has_solid):
            return
        model = w.model
        if model.analytic_collision:
            raise ValueError("Expected a triangulated solid")
        m = model.mpm
        if m is not None:
            if (
                m.particle_contacts
                or (not self._bound and s.coupling_iterations != 1)
            ):
                raise ValueError(
                    "Provide a closed solid MPM skin for staggered coupling"
                )
            from enjade.model.mpm_skin import material_neighbors

            skin = w.position_data[m.nodes : m.fem_offset].numpy()
            self.material_ids = gpu.tensor(material_neighbors(m, skin))
        if any(b.mode == "dynamic" for b in model.bodies):
            if w.body_dofs != 12:
                raise ValueError("Dynamic bodies require affine Hybrid DAT")
            self.owner = model.data.vertex_body
            assert isinstance(self.owner, gpu.Tensor)
            owners = self.owner.numpy()
            weights = np.zeros((len(owners), 4), np.float32)
            for i, body in enumerate(model.bodies):
                if body.mode != "dynamic":
                    continue
                moment = np.eye(3) * np.trace(body.inertia) * 0.5 - body.inertia
                weights[owners == i, 0] = 1 / body.mass
                weights[owners == i, 1:] = np.asarray(
                    body.solver_coordinates
                ) @ np.linalg.inv(moment)
            self.affine = gpu.tensor(weights)
        self.world = w
        self.now = w.position_data
        self.prev = self.now.clone()
        self.tri = model.surface_triangles
        nv = len(self.now)
        if not len(self.tri):
            raise ValueError("No surface triangles")
        self.impulse = gpu.zeros((nv, 3))
        assert isinstance(model.data.particle_mass, gpu.Tensor)
        assert isinstance(model.data.particle_flags, gpu.Tensor)
        mass = model.data.particle_mass.numpy()
        free = model.data.particle_flags.numpy() != 0
        inv = np.zeros(nv, np.float32)
        np.divide(1, mass, out=inv, where=free & (mass > 0))
        inv[model.soft_vertex_count :] = 0
        if m is not None:
            inv[: m.fem_offset] = 0
        if rod is not None:
            inv[rod.offset : rod.offset + rod.n * rod.k] = 0
        self.inv = gpu.tensor(inv)

    def _allocate_grid(self, world):
        from ._schedule.policy import MeshBudget

        s = self.settings
        n = len(self.x)
        nv = len(self.now) if self.now is not None else 0
        nt = len(self.tri) if self.tri is not None else 0

        budget = world.mesh_budget if world is not None else MeshBudget.device(gpu.device_properties(), 1)
        grid, count, links, tiles, order = budget.fluid_storage(s, n, nt)
        self.stats = gpu.zeros(9, dtype="int32")
        self.storage = [
            gpu.zeros((count, 27)),
            gpu.zeros((count, 6)),
            self.stats,
            gpu.empty(count + max(count, n), dtype="int32"),
            gpu.empty(count if nt else 1, dtype="int32"),
            gpu.empty((links, 2), dtype="int32"),
        ]
        self.air = gpu.zeros((count, 3)) if s.air_density else None
        self.tmp = gpu.empty((count, 3)) if s.viscosity else None
        self.normal = (
            gpu.zeros((count, 3)) if s.surface_tension or s.viscosity else None
        )
        self.color = gpu.zeros(count) if s.surface_tension else None
        self.curvature = gpu.zeros(count) if s.surface_tension else None
        self.guess = gpu.zeros((nv, 3)) if s.coupling_iterations > 1 else None
        self.residual = gpu.zeros((nv, 3)) if self.guess is not None else None
        self.tiles = gpu.zeros(tiles, dtype="int32") if tiles else None
        self.ledger = gpu.zeros((len(ENERGY_STAGES), 8)) if s.diagnostics or s.conservative else None
        vertical = (
            s.balanced
            and not s.air_density
            and s.gravity[2] < 0
            and not any(s.gravity[:2])
        )
        self.moments = gpu.zeros(count) if vertical else None
        self.head_field = gpu.zeros((count, 4)) if vertical else None
        self.warm = gpu.zeros(count) if s.warm_start else None
        self.cached = gpu.zeros((nv, 3)) if nt and s.cache_bins else None
        self.dirty = gpu.ones(2, dtype="int32") if self.cached is not None else None
        self.order = gpu.zeros(order, dtype="int32") if order else None
        self.multiplier = gpu.zeros(n) if s.shifts and s.balanced else None
        self.centroid = gpu.empty(3, dtype="float64") if s.conservative else None
        self.iteration = None
        if s.coupling_tolerance and self.guess is not None:
            self.iteration = gpu.zeros(3, dtype="float64")
            self.previous = gpu.empty((nv, 3))
            self.iter_stream = gpu.conditional_stream()
        work, pressure = budget.fluid_grids(count, n, s.air_density)
        self.args = SimpleNamespace(
            n=n, nx=grid[0], ny=grid[1], nz=grid[2], nt=nt, nv=nv, cap=links,
            grid_workers=work, pressure_workers=pressure,
            poly_pcg=bool(s.air_density) if s.polynomial_pcg is None else bool(s.polynomial_pcg),
        )
        self._stages = tuple(self._bind_stages(world, budget))
        self.handle = None

    def _bind_stages(self, world, budget):
        """Bind once, including any mesh coupling inside a conditional graph."""
        import cutlass

        s, a = self.settings, self.args
        kernels = programs().solver
        coupling = kernels.stflip_coupling
        transport = kernels.stflip_transport.transport
        faces, cells, counts, active, head, links = self.storage
        sums = counts.view("float32")
        work, pressure = a.grid_workers, a.pressure_workers
        particles, vertices = budget.workers(a.n), budget.workers(a.nv)

        # Only live stages read their optional buffers. Inactive fields borrow
        # existing descriptors of the same scalar type without allocating.
        def floats(buf):
            return (self.x if buf is None else buf).cute_flat

        def integers(buf):
            return (counts if buf is None else buf).cute_flat

        fields = (
            *(floats(buf) for buf in (self.x, self.v, self.render, self.lag, self.prev, self.now, self.impulse)),
            integers(self.tri), faces.cute_flat, faces.view("int32").cute_flat, cells.cute_flat,
            counts.cute_flat, sums.cute_flat, active.cute_flat, head.cute_flat, links.cute_flat,
            *(floats(buf) for buf in (self.air, self.tmp, self.normal, self.color, self.curvature)),
            integers(self.tiles), floats(self.ledger), floats(self.moments), floats(self.head_field),
            floats(self.warm), floats(self.cached), integers(self.dirty), integers(self.order),
            floats(self.multiplier), integers(world.count if self._bound else None),
            a.n, a.nx, a.ny, a.nz, a.nt, a.nv, s.seed,
            int(self.tiles is not None), int(self.order is not None), int(self.moments is not None),
            int(s.balanced), int(self.cached is not None), int(self.warm is not None),
            s.dt, s.spacing, s.particle_spacing, s.radius, s.flip, s.jitter, s.phase_scale,
            *s.box, *s.gravity, s.viscosity / 1000, s.surface_tension, float(np.deg2rad(s.contact_angle or 0)),
            float(np.deg2rad(s.hysteresis)), s.wetting_speed, s.air_density / 1000,
            -1.0 if s.wall_slip is None else s.wall_slip,
        )

        def stage(kernel, workers=work, k=0):
            return gpu.BoundLaunch(kernel, *fields, k, workers)

        yield stage(transport.begin, 1)
        if self.centroid is not None:
            yield gpu.BoundLaunch(coupling.centroid, self.x.cute_flat, self.centroid.cute_flat, a.n)
        if self.tiles is not None:
            yield stage(transport.clear)
            yield self.tiles[:(len(self.tiles) + 1) // 2].zero_
        if self.ledger is not None:
            yield self.ledger.zero_
            yield stage(transport.particles_state, particles, 0)
        if self.tiles is None:
            if self.moments is not None:
                yield self.moments.zero_
                assert self.head_field is not None
                yield self.head_field.zero_
            yield faces.zero_
            yield cells.zero_
        if self.order is not None:
            yield self.order[:1024].zero_
            yield stage(transport.histogram, particles)
            yield stage(transport.prefix, 1)
            yield stage(transport.permute, particles)
        if a.nt:
            if self.cached is not None:
                yield stage(transport.changed, vertices)
                yield stage(transport.invalidate, max(work, vertices))
            else:
                yield partial(head.fill_, -1)
            assert self.impulse is not None
            yield self.impulse.zero_
            from ._schedule.search import cell_queries

            # Cover a particle substep, MAC half-face, and the cache displacement budget.
            margin = s.radius + s.spacing * (0.751 if self.cached is not None else 0.55)
            yield from cell_queries(
                self.world, budget, self.tri, self.prev, self.now, self.dirty, head, links,
                counts, (a.nx, a.ny, a.nz), s.spacing, margin,
            )
            if self.cached is not None:
                yield stage(transport.remember, 1)
        if self.tiles is not None:
            yield stage(transport.mark, particles)
        yield stage(transport.deposit, budget.warp_grid(a.n))
        yield stage(transport.normalize)
        if self.moments is not None:
            yield stage(transport.columns)
            yield stage(transport.surface_height)
            yield stage(transport.hydrostatic)
        if self.ledger is not None:
            yield stage(transport.grid_state, work, 1)
            yield stage(transport.grid_state, work, 2)
        if s.viscosity:
            for k in range(s.viscosity_iterations):
                yield stage(transport.diffuse, work, k)
            yield stage(transport.apply_velocity, work, s.viscosity_iterations)
        if self.ledger is not None:
            yield stage(transport.grid_state, work, 3)
        if s.surface_tension:
            yield stage(transport.smooth_phase)
            yield stage(transport.normals)
            yield stage(transport.curvature)
            yield stage(transport.tension)
        if self.ledger is not None:
            yield stage(transport.grid_state, work, 4)
        yield stage(transport.system_rhs)
        yield stage(transport.components, pressure)
        yield stage(transport.sum_sealed, pressure)
        yield stage(transport.gauge, pressure)
        yield gpu.BoundLaunch(
            kernels.pressure.pressure(a.poly_pcg, self.warm is not None),
            faces.cute_flat, cells.cute_flat, self.warm.cute_flat if self.warm is not None else None,
            active.cute_flat, counts.cute_flat, sums.cute_flat, a.nx, a.ny, s.pressure_iterations,
            s.pressure_tolerance, pressure,
        )
        yield stage(transport.project)
        if self.ledger is not None:
            yield stage(transport.grid_state, work, 5)
        yield stage(transport.advect, particles)
        if self.ledger is not None:
            yield stage(transport.particles_state, particles, 6)
        if self.guess is not None:
            assert self.impulse is not None and self.residual is not None
            yield gpu.BoundLaunch(coupling.relax, self.impulse.cute_flat, self.guess.cute_flat,
                                  self.residual.cute_flat, s.relaxation, a.nv, vertices)
        for _ in range(s.shifts):
            yield partial(active[:len(cells)].fill_, -1)
            yield stage(transport.bin_water, particles)
            if self.multiplier is not None:
                yield stage(transport.solve, particles)
            yield stage(transport.shift, particles)
            yield stage(transport.move_samples, particles)
        if self.ledger is not None:
            yield stage(transport.particles_state, particles, 7)
            if a.nt:
                yield stage(transport.particles_state, vertices, 8)
        if self.centroid is not None:
            assert self.impulse is not None and self.now is not None and self.ledger is not None
            yield gpu.BoundLaunch(
                coupling.balance, self.impulse.cute_flat, self.now.cute_flat, self.centroid.cute_flat,
                self.ledger.cute_flat, floats(self.guess), floats(self.residual), int(self.guess is not None),
                s.relaxation, a.n, a.nv, s.particle_spacing, s.dt, *s.gravity,
            )
        yield stage(transport.export_samples, particles)
        if self._bound:
            yield stage(transport.latch, 1)
        if self.iteration is not None:
            assert self.residual is not None and self.impulse is not None and self.guess is not None
            self._residual = gpu.BoundLaunch(
                coupling.control, self.residual.cute_flat, self.impulse.cute_flat, self.guess.cute_flat,
                self.previous.cute_flat, self.iteration.cute_flat, a.nv, s.relaxation, s.coupling_iterations,
                cutlass.Float64(s.coupling_tolerance), cutlass.Int64(0),
            ).with_handle
        if self.world is not None:
            self._responses = {
                force: tuple(self._bind_feedback(coupling, budget, force))
                for force in (self.impulse, self.guess, self.residual) if force is not None
            }

    def _bind_feedback(self, kernels, budget, force):
        assert self.world is not None and self.now is not None
        nv = self.args.nv
        workers = budget.workers(nv)
        if self.material_ids is not None:
            m = self.world.model.mpm
            yield gpu.BoundLaunch(
                kernels.material, force.cute_flat, self.now.cute_flat, self.material_ids.cute_flat,
                m.x.cute_flat, m.v.cute_flat, m.mass.cute_flat, m.nodes, m.surface,
                self.material_ids.shape[1], m.settings.spacing, budget.workers(m.surface),
            )
        if self.world.model.soft_vertex_count:
            yield gpu.BoundLaunch(kernels.feedback, force.cute_flat, self.world.velocity.cute_flat,
                                  self.inv.cute_flat, nv, workers)
        if self.affine is not None:
            assert isinstance(self.owner, gpu.Tensor)
            yield gpu.BoundLaunch(kernels.affine, force.cute_flat, self.world.body_velocity.cute_flat,
                                  self.owner.cute_flat, self.affine.cute_flat, nv, workers)

    def _acquire(self, *, resetting=False):
        if self.world is not None:
            if not self._current():
                raise RuntimeError("Solid world replaced. Rebind ST-FLIP before use.")
            if self.rod is not None:
                self.rod._check_bindings()
                if not resetting and self.rod.frames != self._rod_frame:
                    raise RuntimeError("Rod advanced independently. Reset or rebind ST-FLIP.")
            elif self.solid is not None:
                self.solid._check_current()
        return self._access.acquire()

    def _reset_buffers(self):
        """Use the same accepted initial state for direct and masked resets."""
        if self.initial_flow is None:
            x, v = self.initial
            yield self.x, x
            yield self.render, x
            yield self.v, v
            yield self.lag, None
            if self.air is not None:
                yield self.air, None
        else:
            for dst, src in zip(self._flow(), self.initial_flow, strict=True):
                if dst is not self.stats:
                    yield dst, src
        for buf in (self.stats, self.warm, self.ledger, self.impulse, self.guess, self.residual, self.iteration):
            if buf is not None:
                yield buf, None

    def _reset_plan(self, plan):
        for dst, src in self._reset_buffers():
            plan.write(dst, src)
        if self.dirty is not None:
            plan.write(self.dirty, first=1)

    def _reset_fields(self):
        self._iterations = 0
        for dst, src in self._reset_buffers():
            if src is None:
                dst.zero_()
            else:
                dst.copy_(src)
        if self.dirty is not None:
            self.dirty.fill_(1)

    def _restore_flow(self):
        assert self.initial_flow is not None
        for dst, src in zip(self._flow(), self.initial_flow, strict=True):
            dst.copy_(src)

    def _flow(self):
        return [self.x, self.v, self.lag, self.render, self.stats] + (
            [self.air] if self.air is not None else []
        )

    def _stage_topology(self, owner):
        replacement = self._rebind(owner)
        replacement.initial_flow = tuple(x.clone() for x in self._flow())
        replacement._restore_flow()
        return replacement

    @property
    def last_iterations(self):
        if self.iteration is not None:
            return int(self.iteration.numpy()[0])
        return self._iterations

    @property
    def last_relative_residual(self):
        if self.iteration is None:
            return None
        step, residual, _ = self.iteration.numpy()
        return float(residual) if step else None

    def _record(self):
        for launch in self._stages:
            launch()

    def _feedback(self, force):
        if self.rod is not None:
            self.rod.feedback(force[self.rod.offset :])
        for launch in self._responses[force]:
            launch()

    def droplets(self):
        """Resolved connected components at a common sample time.

        Two particles are neighbours when the supports of radius dp
        overlap. Use labels (stable particle IDs) across frames to track
        break-up and coalescence. No new mass is emitted by this query.
        """
        self._acquire()
        dp = self.settings.particle_spacing
        labels, counts = components(self.render.numpy(), 2 * dp)
        return labels, counts * dp**3

    def energy(self):
        """One accepted step. Particle K, gravitational U, linear/angular momenta in SI.

        Grid rows are face quadrature diagnostics. Their mass weights include
        temporal ST weights and should only be compared with other grid rows.
        """
        if self.ledger is None:
            raise RuntimeError("Enable diagnostics to sample energy")
        self._acquire()
        return dict(zip(ENERGY_STAGES, self.ledger.numpy(), strict=True))

    def check(self):
        self._acquire()
        if self.rod is not None:
            self.rod.check()
        data = self.stats.numpy()
        if self.solid:
            state = self.solid.result()
            if state["error"] or state["completed"] != data[3]:
                raise RuntimeError(f"Solid step failed {state}")
        if data[2] or not np.isfinite(data[4:].view(np.float32)).all():
            raise RuntimeError(
                f"ST-FLIP step {data[3]} failed, code {data[2]} (1 bins, 2 substeps, 4 nonfinite)"
            )
        return data


@disjoint_base
class FlowState(_FlowKernels["RodState"]):
    """A managed grid binds only to the current world and its material data."""

    _bound = True
    solid: None = None

    def __init__(self, x, v, settings, world: World[gpu.Tensor]):
        super().__init__(x, v, settings, world, world.rod)

    def _current(self):
        return self.world is not None and self.world.flow is self

    def _rebind(self, world):
        return FlowState(self.x.numpy(), self.v.numpy(), self.settings, world)


@disjoint_base
class STFLIP(_FlowKernels["CudaRod"]):
    """Independent MAC pressure grid. SI units, equal particle volumes, water density 1000.

    The default staggered solve returns impulses to the next predictor.
    For multiple iterations replay one step from a common checkpoint and
    inject the relaxed impulse into the current predictor instead.
    Use dynamic_topology for synchronous, editable deformable walls.
    """

    _bound = False

    def __init__(self, x, v, settings: STFLIPSettings, *,
                 simulation: Simulation | None = None, controller=None, rod: CudaRod | None = None):
        from ._schedule.materials import bind_checkpoint, bind_solid

        if rod is not None:
            if (simulation is not None or rod.simulation is None
                    or controller is not None or settings.coupling_iterations != 1):
                raise ValueError("Bind a CudaRod with its contact world for staggered coupling")
            rod._check_bindings()
            simulation = rod.simulation
        if simulation is None and controller is not None:
            raise ValueError("A controller requires a simulation")
        if simulation is not None and (len(simulation.worlds) != 1 or abs(simulation.dt - settings.dt) > 1e-8):
            raise ValueError("Use one world with the same time step")
        self.simulation = simulation
        super().__init__(x, v, settings, simulation.world if simulation is not None else None, rod, controller)
        if simulation is not None:
            self.solid = bind_solid(simulation, rod, settings.dynamic_topology, controller)
            self._generation = simulation._generation
        self.handle = gpu.Graph()
        with self.handle.capture():
            self._record()
        bind_checkpoint(simulation, 0, self)

    def _current(self):
        return self.simulation is not None and self.simulation._generation is self._generation and (
            self.rod is None or self.rod.simulation is self.simulation
        )

    def _rebind(self, owner):
        binding = {"rod": owner} if self.rod is not None else {"simulation": owner}
        return STFLIP(self.x.numpy(), self.v.numpy(), self.settings, **binding)

    def reset(self):
        from ._schedule.materials import reset

        reset(self.simulation, rod=self.rod, flow=self)

    def step(self):
        from ._schedule.materials import advance

        advance(self.simulation, rod=self.rod, flow=self)

    def cut(self, point, normal, **kwargs):
        """Cut the current wall at a step boundary and rebuild all device bindings."""
        return self._editor().cut(point, normal, recapture=self.rod is not None, **kwargs)

    def fracture(self, critical_strain, *, directional=False, **kwargs):
        """Initiate a wall crack using tensile strain in the accepted state."""
        editor = self._editor()
        operation = editor.tear if directional else editor.fracture
        return operation(critical_strain, recapture=self.rod is not None, **kwargs)

    def _editor(self):
        from enjade.model.topology import Topology

        if not self.settings.dynamic_topology:
            raise RuntimeError("Enable dynamic_topology when binding the wall")
        self.check()
        return Topology(self.rod or self.simulation, _dependent=self)
