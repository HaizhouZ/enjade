"""GPU ST-FLIP with optional gas transport and iterative mesh coupling."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from weakref import finalize

import numpy as np

from enjade.aot.dispatch import native_fields, native_pointers, solver_library
from enjade.common import runtime as gpu
from enjade.common.particle_diagnostics import ENERGY_STAGES, components

from .lifecycle import StreamOrder


@dataclass(frozen=True)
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
    fused_pressure: bool = True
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


class _Args(ct.Structure):
    _fields_ = native_fields(
        (ct.c_int, "n nx ny nz nt nv cap iters seed shifts"),
        (ct.c_float, "dt h dp radius flip gamma eta"),
        (ct.c_float * 3, "box gravity"),
        (
            ct.c_void_p,
            "x v render prev now impulse lag tri faces cells stats active head links",
        ),
        (ct.c_int, "visc_iters"),
        (ct.c_float, "nu sigma theta hysteresis wet_speed air_density"),
        (ct.c_void_p, "air tmp normal color curvature guess residual"),
        (ct.c_float, "relaxation"),
        (ct.c_void_p, "tiles ledger moments head_field"),
        (ct.c_float, "slip"),
        (ct.c_int, "balanced"),
        (ct.c_void_p, "warm cached dirty order"),
        (ct.c_float, "tolerance"),
        (ct.c_int, "poly_pcg"),
        (ct.c_void_p, "multiplier"),
        (ct.c_int, "fused"),
    )


@lru_cache
def _lib():
    ptr, i, args = ct.c_void_p, ct.c_int, ct.POINTER(_Args)
    lib = solver_library(
        "stflip",
        st_create=(args, ct.c_size_t, ct.POINTER(ptr)),
        st_step=(ptr, ptr),
        st_feedback=(args, ptr, ptr, ptr),
        st_affine=(args, ptr, ptr, ptr, ptr),
        st_material=(args, i, i, i, ptr, ptr, ptr, ptr, ct.c_float, ptr),
    )
    lib.st_free.argtypes = [ptr]
    lib.st_free.restype = None
    return lib


class STFLIP:
    """Independent MAC pressure grid. SI units, equal particle volumes, water density 1000.

    The default staggered solve returns impulses to the next predictor.
    For multiple iterations replay one step from a common checkpoint and
    inject the relaxed impulse into the current predictor instead.
    Use dynamic_topology for synchronous, editable deformable walls.
    """

    def __init__(
        self,
        x,
        v,
        settings: STFLIPSettings,
        *,
        simulation=None,
        controller=None,
        rod=None,
    ):
        self.settings = s = settings
        self.last_iterations = 0
        self.last_relative_residual = None
        self.rod = rod
        self.material_ids = None
        if rod is not None:
            if (
                simulation is not None
                or rod.simulation is None
                or controller is not None
                or s.dynamic_topology
                or s.coupling_iterations != 1
            ):
                raise ValueError(
                    "Bind a CudaRod with its contact world for staggered coupling"
                )
            simulation = rod.simulation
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
        s.validate(simulation, controller)
        if (x < 0).any() or (x > s.box).any():
            raise ValueError("Initial particles outside grid")
        if simulation is None:
            gpu.acquire_gpu_process_lock("cuda")
        self.x = gpu.tensor(x)
        self.v = gpu.tensor(v)
        self.render = self.x.clone()
        self.lag = gpu.zeros(len(x))
        self.initial = (self.x.clone(), self.v.clone())
        self.simulation = simulation
        self._access = simulation._access if simulation is not None else StreamOrder()
        self._access.acquire()
        self._bind_solid(controller)
        self._allocate_grid()

        self.checkpoint = None
        if self.guess is not None:
            from .episode import StepCheckpoint

            self.checkpoint = StepCheckpoint(
                self.simulation, self.x, self.v, self.lag, self.stats,
                self.solid.state if self.solid is not None else None, self.warm, self.air,
            )
        self.initial_flow = None

    def _bind_solid(self, controller):
        simulation, s, rod = self.simulation, self.settings, self.rod
        self.solid = None
        self.world = None
        self.affine = None
        self.now = self.prev = self.impulse = self.tri = None
        if simulation is None:
            if controller is not None:
                raise ValueError("A controller requires a simulation")
            return
        if len(simulation.worlds) != 1 or abs(simulation.dt - s.dt) > 1e-8:
            raise ValueError("Use one world with the same time step")
        w = simulation.worlds[0]
        model = w.model
        if model.analytic_collision:
            raise ValueError("Expected a triangulated solid")
        m = model.mpm
        if m is not None:
            if (
                m.particle_contacts
                or s.coupling_iterations != 1
                or s.dynamic_topology
            ):
                raise ValueError(
                    "Provide a fixed closed solid MPM skin for staggered coupling"
                )
            from scipy.spatial import cKDTree

            skin = w.position_data[m.nodes : m.fem_offset].numpy()
            width = min(len(m.x), 16)
            ids = cKDTree(m.x.numpy()).query(skin, k=width)[1]
            self.material_ids = gpu.tensor(
                np.asarray(ids, np.int32).reshape(len(skin), width)
            )
        if any(b.mode == "dynamic" for b in model.bodies):
            if w.body_dofs != 12:
                raise ValueError("Dynamic bodies require affine Hybrid DAT")
            self.owner = model.data.vertex_body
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
        if s.dynamic_topology:
            simulation.enable_graph()
        else:
            self.solid = simulation.capture_run(controller=controller)
        self._execution = simulation._execution
        self.world = w
        self.now = w.position_data
        self.prev = self.now.clone()
        self.tri = model.surface_triangles
        nv = len(self.now)
        if not len(self.tri):
            raise ValueError("No surface triangles")
        self.impulse = gpu.zeros((nv, 3))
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

    def _allocate_grid(self):
        s = self.settings
        n = len(self.x)
        nv = len(self.now) if self.now is not None else 0
        nt = len(self.tri) if self.tri is not None else 0
        grid = np.ceil(np.array(s.box) / s.spacing - 1e-7).astype(int) + 2
        count = int(grid.prod())
        self.stats = gpu.zeros(9, dtype="int32")
        self.storage = [
            gpu.zeros((count, 27)),
            gpu.zeros((count, 6)),
            self.stats,
            gpu.empty(count + max(count, n), dtype="int32"),
            gpu.empty(count if nt else 1, dtype="int32"),
            gpu.empty((s.link_capacity if nt else 1, 2), dtype="int32"),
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
        # One slot for the count, one for the mask and one for each packed tile.
        tiles = int(np.prod((grid + np.array([7, 3, 3])) // [8, 4, 4]))
        self.tiles = (
            gpu.zeros(1 + 2 * tiles, dtype="int32")
            if s.sparse and not s.air_density
            else None
        )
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
        self.order = (
            gpu.zeros(n + 1024, dtype="int32")
            if s.sort_particles and n >= 8192
            else None
        )
        self.multiplier = gpu.zeros(n) if s.shifts and s.balanced else None
        self.args = _Args(
            n,
            *grid,
            nt,
            nv,
            s.link_capacity,
            s.pressure_iterations,
            s.seed,
            s.shifts,
            s.dt,
            s.spacing,
            s.particle_spacing,
            s.radius,
            s.flip,
            s.jitter,
            s.phase_scale,
            tuple(s.box),
            tuple(s.gravity),
            *native_pointers(
                self.x, self.v, self.render, self.prev, self.now, self.impulse,
                self.lag, self.tri, *self.storage,
            ),
            s.viscosity_iterations,
            s.viscosity / 1000,
            s.surface_tension,
            np.deg2rad(s.contact_angle or 0),
            np.deg2rad(s.hysteresis),
            s.wetting_speed,
            s.air_density / 1000,
            *native_pointers(
                self.air, self.tmp, self.normal, self.color, self.curvature,
                self.guess, self.residual,
            ),
            s.relaxation,
            *native_pointers(self.tiles, self.ledger, self.moments, self.head_field),
            -1 if s.wall_slip is None else s.wall_slip,
            int(s.balanced),
            *native_pointers(self.warm, self.cached, self.dirty, self.order),
            s.pressure_tolerance,
            int(bool(s.air_density) if s.polynomial_pcg is None else s.polynomial_pcg),
            self.multiplier.data_ptr() if self.multiplier is not None else None,
            int(s.fused_pressure),
        )
        self.handle = ct.c_void_p()
        self.lib = _lib()
        self.lib.st_create(
            ct.byref(self.args), ct.sizeof(_Args), ct.byref(self.handle)
        )
        # Tie native lifetime to the binding, which can move to another owner.
        finalize(self.handle, self.lib.st_free, self.handle.value)

    def _acquire(self):
        if self.world is not None:
            # A cut adopts a fresh Simulation on the same CudaRod object.
            # The abandoned world's execution may still be valid on its own.
            if (
                self.simulation._execution is not self._execution
                or self.rod is not None
                and self.rod.simulation is not self.simulation
            ):
                raise RuntimeError("Solid world replaced. Rebind ST-FLIP before use.")
            if self.solid is not None:
                self.solid._check_current()
        return self._access.acquire()

    def reset(self):
        self._acquire()
        self.last_iterations = 0
        self.last_relative_residual = None
        if self.rod is not None:
            self.rod._reset_state()
        if self.solid:
            self.solid.reset()
        elif self.simulation is not None:
            self.simulation.reset([0])
        if self.dirty is not None:
            self.dirty.copy_(gpu.ones(2, dtype="int32"))
        self.x.copy_(self.initial[0])
        self.render.copy_(self.x)
        self.v.copy_(self.initial[1])
        for buf in (self.air, self.stats, self.warm, self.ledger, self.lag,
                    self.impulse, self.guess, self.residual):
            if buf is not None:
                buf.zero_()

        if self.initial_flow is not None:
            self._restore_flow()

    def _restore_flow(self):
        for dst, src in zip(self._flow(), self.initial_flow, strict=True):
            dst.copy_(src)

    def _flow(self):
        return [self.x, self.v, self.lag, self.render, self.stats] + (
            [self.air] if self.air is not None else []
        )

    def cut(self, point, normal, **kwargs):
        """Cut the current wall at a step boundary and rebuild all device bindings."""
        return self._editor().cut(point, normal, recapture=False, **kwargs)

    def fracture(self, critical_strain, *, directional=False, **kwargs):
        """Initiate a wall crack using tensile strain in the accepted state."""
        editor = self._editor()
        operation = editor.tear if directional else editor.fracture
        return operation(critical_strain, recapture=False, **kwargs)

    def _editor(self):
        from enjade.model.topology import Topology

        if not self.settings.dynamic_topology:
            raise RuntimeError("Enable dynamic_topology when binding the wall")
        self.check()
        return Topology(self.simulation, _dependent=self)

    def _stage_topology(self, simulation):
        replacement = STFLIP(self.x.numpy(), self.v.numpy(), self.settings, simulation=simulation)
        replacement.initial_flow = tuple(x.clone() for x in self._flow())
        replacement._restore_flow()
        return replacement

    def step(self):
        stream = int(self._acquire().cuda_stream)
        if self.world is None:
            self.lib.st_step(self.handle, stream)
            return
        self.prev.copy_(self.now)
        if self.settings.conservative:
            self._centroid = self.x.numpy().mean(0, dtype=float)
        if self.checkpoint:
            self.checkpoint.save()
            self.guess.zero_()
        if self.rod is not None:
            self.rod._run(0)
        previous = None
        stop = False
        s = self.settings
        omega = s.relaxation
        for k in range(s.coupling_iterations):
            if k:
                self.checkpoint.restore()
                self._feedback(stream, self.guess)
            if self.solid:
                self.solid.launch(1)
            elif not stop and k + 1 < s.coupling_iterations:
                self.simulation.graph.replay()
            else:
                self.simulation.step()
            self.lib.st_step(self.handle, stream)
            self.last_iterations = k + 1
            if s.conservative:
                self._balance()
            if self.checkpoint and s.coupling_tolerance:
                residual = self.residual.numpy().astype(float)
                self.last_relative_residual = float(
                    np.linalg.norm(residual)
                    / max(np.linalg.norm(self.impulse.numpy()), 1.0e-12)
                )
                if stop or k + 1 == s.coupling_iterations:
                    break
                if self.last_relative_residual <= s.coupling_tolerance:
                    if self.solid:
                        break
                    stop = True  # one final committed dynamic step
                if previous is not None:
                    d = residual - previous
                    omega = float(
                        np.clip(
                            -omega * np.sum(previous * d) / max(np.sum(d * d), 1.0e-30),
                            0.05,
                            1.0,
                        )
                    )
                    self.guess.copy_(
                        (self.guess.numpy() + (omega - s.relaxation) * residual).astype(
                            "f"
                        )
                    )
                previous = residual
        if self.rod is not None:
            self.rod._run(1)
            self.rod.frames += 1
        # The predictor already consumed the previous guess. Only the
        # unconsumed residual remains to balance total momentum.
        self._feedback(stream, self.residual if self.checkpoint else self.impulse)

    def _balance(self):
        """Isolated mesh only. Minimum weighted impulse correction on loaded vertices."""
        state = self.ledger.numpy().astype(float)
        j = self.impulse.numpy().astype(float)
        weights = np.linalg.norm(j, axis=1)
        if weights.sum() == 0:
            return
        weights /= weights.sum()
        xyz = self.now.numpy().astype(float)
        center = weights @ xyz
        r = xyz - center
        target = state[0, 2:] - state[7, 2:]
        gravity = np.array(self.settings.gravity) * self.settings.dt
        mass = 1000 * self.settings.particle_spacing**3
        target[:3] += len(self.x) * mass * gravity
        # Integrate torque at the start of the accepted step.
        target[3:] += np.cross(self._centroid, gravity) * len(self.x) * mass
        delta = target - state[8, 2:]
        A = (r.T * weights) @ r
        angular = np.linalg.pinv(np.trace(A) * np.eye(3) - A, rcond=1.0e-7) @ (
            delta[3:] - np.cross(center, delta[:3])
        )
        fix = weights[:, None] * (delta[:3] + np.cross(angular, r))
        self.impulse.copy_((j + fix).astype("f"))
        state[8, 2:5] += fix.sum(0)
        state[8, 5:] += np.cross(xyz, fix).sum(0)
        self.ledger.copy_(state.astype("f"))
        if self.checkpoint:
            self.residual.copy_((self.residual.numpy() + fix).astype("f"))
            self.guess.copy_(
                (self.guess.numpy() + self.settings.relaxation * fix).astype("f")
            )

    def _feedback(self, stream, force):
        args = _Args.from_buffer_copy(self.args)
        args.impulse = force.data_ptr()
        if self.rod is not None:
            self.rod.lib.rod_feedback(
                ct.byref(self.rod.args), force[self.rod.offset :].data_ptr(), stream
            )
        if self.material_ids is not None:
            m = self.world.model.mpm
            self.lib.st_material(
                ct.byref(args),
                m.nodes,
                m.surface,
                self.material_ids.shape[1],
                self.material_ids.data_ptr(),
                m.x.data_ptr(),
                m.v.data_ptr(),
                m.mass.data_ptr(),
                m.settings.spacing,
                stream,
            )
        if self.world.model.soft_vertex_count:
            self.lib.st_feedback(
                ct.byref(args),
                self.world.velocity.data_ptr(),
                self.inv.data_ptr(),
                stream,
            )

        if self.affine is not None:
            self.lib.st_affine(
                ct.byref(args),
                self.world.body_velocity.data_ptr(),
                self.owner.data_ptr(),
                self.affine.data_ptr(),
                stream,
            )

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
