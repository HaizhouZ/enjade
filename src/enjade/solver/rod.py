"""CuTe Cosserat stepping and section-based Hybrid DAT contact."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cutlass
import numpy as np
from typing_extensions import disjoint_base

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.model.cosserat import _vectors
from enjade.model.mesh import MeshGeometryAlgo, tensor
from enjade.model.scene import Model, ModelData, array

from ._schedule.policy import MeshBudget
from .lifecycle import CaptureKey, OwnedGraph, StepGraph, StreamOrder, ordered
from .settings import SimulationCfg, SolverSettings, iteration_count, requires_section_lp

if TYPE_CHECKING:
    from enjade.solver.runtime import Simulation
    from enjade.solver.world import World


@dataclass(slots=True)
class Chain:
    longest: int
    mixed: bool
    cached: bool
    workers: int = 0
    assembly_workers: int = 0


def _properties(r):
    m = r.material
    law = (*r.stiffness, m.yield_strain or 0, m.yield_curvature or 0, m.yield_twist or 0)
    return np.column_stack((r.mass, r.inertia, np.r_[r.length, 0.0], r.pinned,
                            np.broadcast_to(law, (len(r.mass), len(law)))))


def _ring(k, radius):
    theta = np.arange(k) * (2 * np.pi / k)
    return np.column_stack((np.cos(theta), np.sin(theta), np.zeros(k))) * np.asarray(radius).reshape(-1, 1, 1)


def _surface(x, R, ring):
    return (x[:, None, :] + ring @ R.swapaxes(1, 2)).reshape(-1, 3)


class SectionMotion:
    """Group endpoint inequalities before admitting motion on each ring."""

    def __init__(self, budget, section, g, plane, count, cols, vals, packed, unit, *, prefix=None, grid_samples=0):
        n, k, radius, offset = section
        self.ring = radius if isinstance(radius, gpu.Tensor) else gpu.tensor(_ring(k, radius))
        kernels = programs().solver.rod
        shape = tuple(map(cutlass.Int32, (offset, n, k, budget.workers(n, threads=64))))
        self.project = gpu.BoundLaunch(kernels.motion, self.ring.cute_flat, g.anchor.cute_flat,
                                       g.displacement.cute_flat, g.status.cute_flat, *shape)
        self.caps = gpu.BoundLaunch(kernels.caps, plane.cute_flat, *shape)
        args = count.cute_flat, cols.cute_flat, vals.cute_flat
        stride = cutlass.Int32(1 if grid_samples or prefix is not None else 3)
        if prefix is None:
            shape = (cutlass.Int32(offset - grid_samples), *shape[1:])
            self.merge = gpu.BoundLaunch(kernels.rows, *args, packed.cute_flat,
                                         cutlass.Int32(unit.numel()), stride, *shape)
        else:
            # Scalar columns place moving bodies before marker fractions.
            shape = (cutlass.Int32(prefix + offset), *shape[1:])
            self.merge = gpu.BoundLaunch(kernels.pair_rows, *args, *shape)
            objective = packed[unit.numel() + 9 + prefix + offset:][:n*k].view(n, k)
            objective.fill_(0.)
            objective[:, 0].fill_(float(k))
        self.scatter = gpu.BoundLaunch(kernels.accept, unit.cute_flat, stride, *shape)


class _RodGraph(OwnedGraph):
    def _acquire(self, rod):
        rod._check_bindings()
        rod._access.acquire()


@disjoint_base
class RodState:
    """Section state and bound CuTe operations. No frame or graph owner."""

    gravity: np.ndarray

    def __init__(
        self,
        rod,
        dt,
        *,
        iterations=None,
        mixed_precision=False,
        contact=False,
        ground=False,
        sides=8,
        mesh=None,
        mpm_skin=None,
        mesh_gravity=None,
        obstacles=(),
        joints=(),
        sweeps=None,
        inner=None,
        _compile=False,
        _packed=None,
        _planes=(),
        _contact=None,
    ):
        coupled = bool(contact or ground or mesh is not None or obstacles or mpm_skin is not None or _packed)
        if coupled:
            if sweeps is not None and iterations is not None and sweeps != iterations:
                raise ValueError("Use one outer iteration budget for the coupled system")
            sweeps = iterations if iterations is not None else sweeps
        elif inner is not None or sweeps is not None:
            raise ValueError("Standalone PCR uses iterations, without a PCG budget")
        iterations = 5 if iterations is None else iterations
        self.rods = tuple(rod) if isinstance(rod, (list, tuple)) else (rod,)
        if (
            not self.rods
            or not np.isfinite(dt)
            or dt <= 0
            or type(iterations) != int
            or iterations < 1
            or type(sides) != int
            or sides < 3
        ):
            raise ValueError("Invalid rod or integration settings")
        if joints and not obstacles:
            raise ValueError("Provide bodies for the articulated joints")
        if type(mixed_precision) is not bool:
            raise ValueError("mixed_precision must be boolean")
        particles = mpm_skin[0] if mpm_skin is not None else None
        if mesh_gravity is None:
            mesh_gravity = (
                (0.0, 0.0, 0.0) if particles is None else particles.settings.gravity
            )
        mesh_gravity = tuple(_vectors(mesh_gravity, (3,)))
        if particles is not None and (
            dt != particles.settings.dt
            or not np.allclose(
                mesh_gravity, particles.settings.gravity, rtol=0, atol=1e-9
            )
        ):
            raise ValueError("Rod world and MPM must use the same dt and mesh gravity")
        self._options = {
            "_planes": _planes,
            "_contact": _contact,
            "iterations": None if coupled else iterations,
            "mixed_precision": mixed_precision,
            "contact": contact,
            "ground": ground,
            "sides": sides,
            "mesh": mesh,
            "mpm_skin": mpm_skin,
            "mesh_gravity": mesh_gravity,
            "obstacles": tuple(obstacles),
            "joints": tuple(joints),
            "sweeps": sweeps,
            "inner": inner,
        }
        self.dt = dt
        self.sizes = [r.section_count for r in self.rods]
        self.n = n = sum(self.sizes)
        self.world: World[gpu.Tensor] | None = None
        self.offset = 0
        self.k = sides if coupled else 0
        if _packed is not None:
            _, self.k, _, self.offset = _packed.rod_sections
        self._tube = {}
        self._budget = MeshBudget.device(gpu.device_properties(), 1)
        self._basis = gpu.tensor(_ring(self.k, 1.)) if self.k else None
        offsets = np.cumsum([0] + self.sizes)
        limits = gpu.tensor(np.column_stack((offsets[:-1], offsets[1:], [r.material.radius for r in self.rods])))
        properties = gpu.tensor(np.vstack([_properties(r) for r in self.rods]))
        if _compile:
            self._limits, self.props = limits, properties
            self._model = self._build_model()
            return
        nodes = gpu.tensor(np.vstack([
            np.column_stack((r.x, r.R.reshape(-1, 9), r.v, r.omega)) for r in self.rods
        ]))
        rest = gpu.tensor(np.vstack([np.vstack((r.rest, np.zeros(6))) for r in self.rods]))
        self._storage: dict[str, gpu.Tensor] = {}

        def sections(name, width, dtype="float64", *, source=None, size=n):
            base = self._storage[name] = gpu.empty((MeshBudget.topology_capacity(size), *width), dtype=dtype)
            rows = base[:size]
            return rows if source is None else rows.copy_(source)

        self._limits = sections("_limits", (3,), size=len(limits), source=limits)
        self.nodes = sections("nodes", (18,), source=nodes)
        self.rest = sections("rest", (6,), source=rest)
        self.initial, self.original = nodes, rest
        self.props = sections("props", properties.shape[1:], source=properties)
        self._commands = sections("_commands", (6,))
        self.load = sections("load", (6,))
        self._gravity_load = gpu.empty_like(self.load)
        self.trial = sections("trial", (18,))
        self.status = gpu.zeros(1, dtype="int32")
        self.ring = None
        self.matrix = sections("matrix", (6 * 19 + 7,))
        levels, cached = MeshBudget.section_storage(n, max(self.sizes), coupled)
        self.work = sections("work", (levels, 6, 19), "float32" if mixed_precision else "float64").view(levels, n, 6, 19)
        self.lever = sections("lever", (self.k, 3)) if coupled else None
        self.chain = Chain(max(self.sizes), mixed_precision, cached)
        if _packed is not None:
            self._surface_layout()
            return
        if self.k:
            self._model = self._build_model()

    def _bind(self, w: World[gpu.Tensor] | None = None, rhs=None, layout=None):
        self.world = w
        if w is not None:
            if hasattr(self, "_model"):
                del self._model
            q, vel = w.position_data[self.offset :], w.velocity[self.offset :]
        budget = w.mesh_budget if w is not None else MeshBudget.device(gpu.device_properties(), 1)
        assert budget is not None
        self._budget = budget
        self.chain.workers = budget.resident_workers(budget.warp_grid(self.n))
        self.chain.assembly_workers = budget.workers(self.n, 32, threads=64)
        kernels = programs().solver.rod
        n, k = cutlass.Int32(self.n), cutlass.Int32(self.k)
        dt = cutlass.Float64(self.dt)
        workers = cutlass.Int32(min(self.chain.workers, (self.n + 63) // 64))
        self._commit = gpu.BoundLaunch(
            kernels.commit, self.props.cute_flat, self.nodes.cute_flat, self.trial.cute_flat,
            self.rest.cute_flat, self.status.cute_flat, (w.count if w is not None else self.status).cute_flat,
            cutlass.Boolean(w is not None), dt, n, workers,
        )
        self._assembly = (
            self.matrix.cute_flat, self.props.cute_flat, self.nodes.cute_flat, self.trial.cute_flat,
            self.rest.cute_flat, self.load.cute_flat, self.status.cute_flat,
        )
        self._shape = dt, n, k, cutlass.Int32(self.chain.assembly_workers)
        self._access = w._access if w is not None else StreamOrder()
        if w is not None:
            from enjade.common.fields import Field

            assert self.ring is not None and self.lever is not None and rhs is not None
            self._q = q
            inertia = w.scalars[int(w.header[Field.inertia]) + 3 * self.offset:]
            self._assemble = gpu.BoundLaunch(
                kernels.assemble(True), *self._assembly, self.ring.cute_flat, self.lever.cute_flat,
                q.cute_flat, inertia.cute_flat, rhs.cute_flat,
                (layout if layout is not None else self.status).cute_flat,
                cutlass.Boolean(layout is not None), *self._shape,
            )
            self._predict = gpu.BoundLaunch(
                kernels.predict, self.props.cute_flat, self.nodes.cute_flat, self.load.cute_flat,
                self.ring.cute_flat, q.cute_flat, vel.cute_flat, w.gravity.cute_flat, dt, n, k,
                cutlass.Int32(min(self.chain.workers, (self.n * self.k + 127) // 128)),
            )
            self._fit = gpu.BoundLaunch(
                kernels.fit, self.props.cute_flat, self.trial.cute_flat, self.ring.cute_flat,
                q.cute_flat, self.status.cute_flat, n, k, workers,
            )
            self._latch = gpu.BoundLaunch(kernels.latch, self.status.cute_flat, w.count.cute_flat,
                                           cutlass.Int32(1))
            w.rod = self
        else:
            longest = self.chain.longest
            # Standalone PCR alternates two banks. Retraction reads the
            # last level directly, without copying its six-vector.
            last = self.work[(longest - 1).bit_length() % 2]
            assemble = gpu.BoundLaunch(
                kernels.assemble(False), *self._assembly, None, None, None, None, None, None,
                cutlass.Boolean(False), *self._shape,
            )
            direct = gpu.BoundLaunch(
                programs().solver.rod_direct.direct(self.chain.mixed),
                self.matrix.cute_flat, self.work.cute_flat, self.status.cute_flat, n,
                cutlass.Int32(longest), cutlass.Int32(self.chain.workers),
            )
            retract = gpu.BoundLaunch(
                kernels.retract(self.chain.mixed), self.props.cute_flat, self.trial.cute_flat,
                last.cute_flat, self.status.cute_flat, n, workers,
            )
            self.graph = _RodGraph(self)
            with self.graph.capture():
                self.trial.copy_(self.nodes)
                for _ in range(self._options["iterations"]):
                    assemble()
                    direct()
                    retract()
                self._commit()
        if not hasattr(self, "gravity"):
            self.set_load()
        self.frames = 0

    @property
    @ordered
    def faces(self):
        return self._faces.numpy()

    def _surface_layout(self):
        from functools import partial
        from .lifecycle import topology_view

        n, k = self.n, self.k
        reserve = partial(topology_view, self._tube)
        self.ring = reserve("ring", (n, k, 3), "float64")
        self._faces = reserve("faces", (2*n*k-4*len(self.sizes), 3), gpu.int32)
        self._tube_mass = reserve("mass", (n*k,))
        self._thickness = reserve("skin", (n*k,))
        flags = reserve("flags", (n*k,), gpu.int32)
        assert self._basis is not None
        programs().solver.rod.tube(
            self._limits.cute_flat, self.props.cute_flat, self._basis.cute_flat, self.ring.cute_flat,
            self._faces.cute_flat, self._tube_mass.cute_flat, flags.cute_flat, self._thickness.cute_flat,
            k, 0, self._budget.workers(n*k), gpu.current_stream().native_handle,
        )
        return flags

    def _build_model(self):
        n, k = self.n, self.k
        mesh, mpm_skin = self._options["mesh"], self._options["mpm_skin"]
        obstacles, joints = self._options["obstacles"], self._options["joints"]
        flags = self._surface_layout()
        q = tensor(self.surface(), gpu.float32)
        data: ModelData[gpu.Tensor] = ModelData(
            particle_mass=self._tube_mass, collision_thickness=self._thickness,
            particle_flags=flags, tri_indices=self._faces,
            tri_materials=gpu.zeros((len(self._faces), 5)),
            tet_indices=gpu.empty((0, 4), dtype=gpu.int32), tet_materials=gpu.empty((0, 3)),
        )
        MeshGeometryAlgo(data).prepare(q)
        data.edge_bending_properties = gpu.zeros((len(data.edge_indices), 2))
        planes = array(
            [[0., 0., 1., 0.]] if self._options["ground"] else self._options["_planes"], 4,
        )
        model = Model(q, data, planes, mesh.contact if mesh is not None else self._options["_contact"])
        if mesh is not None:
            if (
                mesh.bodies
                or mesh.mpm
                or mesh.length_unit != "m"
                or mesh.data.surface_tri_indices is not None
            ):
                raise ValueError(
                    "Supply an SI deformable mesh and pass rigid obstacles separately"
                )
            from enjade.model.mesh import concatenate

            data = Model.concatenate_data([model.data, mesh.data], [0, n * k])
            model = Model(
                concatenate([model.rest, mesh.rest]),
                data,
                planes=model.planes if self._options["ground"] else mesh.planes,
                contact=mesh.contact,
            )
            model._object_ranges = mesh._object_ranges.copy()
            model.plasticity = mesh.plasticity
            model.initial_plastic_strain = mesh.initial_plastic_strain
        if not obstacles and mpm_skin is None:
            model.validate()
        if obstacles:
            model = model.with_bodies(obstacles, joints=joints)
        if mpm_skin is not None:
            model.add_mpm(*mpm_skin)
            self.offset = model.material_slice("mpm").stop
        assert self.ring is not None
        model.rod_sections = (n, k, self.ring, self.offset)
        model.strand_sizes = tuple(self.sizes)
        model.fem_source = mesh
        return model

    def surface(self):
        return self._surface(self.rods)

    def _surface(self, rods):
        return np.vstack([_surface(r.x, r.R, _ring(self._options["sides"], .98 * r.material.radius)) for r in rods])

    def set_ring_state(self, positions, velocities):
        """Recover the six section coordinates and their rates from rigid rings."""
        assert self.world is not None and self.ring is not None
        span = slice(self.offset, self.offset + self.n * self.k)
        q, v = (a[span].numpy().astype(float).reshape(self.n, self.k, 3)
                for a in (positions, velocities))
        # Contact velocities are finite differences of FP32 chords. Preserve
        # the exact section state when editing other vertices in the world.
        old_q, old_v = (a[span].numpy().reshape(q.shape) for a in
                        (self.world.position_data, self.world.velocity))
        same_q = (old_q == q).all(axis=(1, 2))
        same_v = (old_v == v).all(axis=(1, 2))
        if same_q.all() and same_v.all():
            return
        ring = self.ring.numpy().reshape(q.shape)
        x, velocity = q.mean(1), v.mean(1)
        # Fit the two in-plane directors and complete a proper rotation.
        u, _, vt = np.linalg.svd((q - x[:, None]).transpose(0, 2, 1) @ ring[:, :, :2],
                                 full_matrices=False)
        axes = u @ vt
        rotation = np.dstack((axes, np.cross(axes[:, :, 0], axes[:, :, 1])))
        lever = ring @ rotation.transpose(0, 2, 1)
        spin = np.cross(lever, v - velocity[:, None]).sum(1)
        inertia = (np.eye(3) * (lever**2).sum((1, 2))[:, None, None]
                   - lever.transpose(0, 2, 1) @ lever)
        omega = np.linalg.solve(inertia, spin[..., None])[..., 0]
        if (not np.allclose(q, x[:, None] + lever, atol=1e-6, rtol=1e-6)
                or not np.allclose(v[~same_v], (velocity[:, None] + np.cross(omega[:, None], lever))[~same_v],
                                   atol=1e-6, rtol=1e-6)):
            raise ValueError("Rod rings require rigid section positions and velocities")
        nodes = np.column_stack((x, rotation.reshape(-1, 9), velocity, omega))
        previous = self.nodes.numpy()
        nodes[same_q, :12] = previous[same_q, :12]
        nodes[same_v, 12:] = previous[same_v, 12:]
        pins = np.concatenate([r.pinned for r in self.rods])
        if pins.any():
            fixed = self.initial.numpy()[pins]
            if not np.allclose(nodes[pins], fixed, atol=1e-5):
                raise ValueError("Cannot move a pinned rod section")
            nodes[pins] = fixed
        self.nodes.copy_(nodes)

    def assemble(self):
        self._fit()
        self._assemble()

    def _run(self, stage):
        if stage == 0:
            self.trial.copy_(self.nodes)
            self._predict()
        else:
            self._fit()
            self._commit()
            self._latch()

    def feedback(self, force):
        programs().solver.rod.feedback(
            force.cute_flat, self.nodes.cute_flat, self._q.cute_flat, self.props.cute_flat,
            cutlass.Int32(self.n), cutlass.Int32(self.k),
            cutlass.Int32(min(self.chain.workers, (self.n + 127) // 128)),
            gpu.current_stream().native_handle,
        )

    def record(self, src, dst, clock=None, initial=1):
        programs().solver.rod.record(
            src.cute_flat, dst.cute_flat, (self.status if clock is None else clock).cute_flat,
            cutlass.Int32(initial), cutlass.Boolean(clock is None), cutlass.Int32(len(dst) if dst.ndim == 3 else 1),
            cutlass.Int32(self.n), cutlass.Int32(min(self.chain.workers, (self.n + 127) // 128)),
            gpu.current_stream().native_handle,
        )

    @property
    @ordered
    def mass(self):
        return self.props.numpy()[:, 0]

    @property
    @ordered
    def forces(self):
        return self._commands.numpy()[:, :3]

    @property
    @ordered
    def torques(self):
        return self._commands.numpy()[:, 3:]

    def _section_load(self, commands, props, load):
        gx, gy, gz = map(cutlass.Float64, self.gravity)
        programs().solver.rod.section_load(
            commands.cute_flat, props.cute_flat, load.cute_flat, gx, gy, gz,
            self._budget.workers(len(load)), gpu.current_stream().native_handle,
        )

    def _command(self, values):
        from enjade.model.mesh import tensor, validate_array

        shape = self.n, 3
        if not isinstance(values, gpu.Tensor):
            return gpu.tensor(_vectors(values, shape))
        values = tensor(values.contiguous(), "float64")
        validate_array(values)
        if values.shape == shape:
            return values
        if len(values.shape) > 2 or np.broadcast_shapes(shape, values.shape) != shape:
            raise ValueError("Expected one force or torque vector per rod section")
        rows, cols = (1,)*(2-values.ndim) + values.shape
        return values._view(shape, (cols if rows > 1 else 0, int(cols > 1)))

    def _set_forces(self, values):
        self._commands[:, :3].copy_(values)
        self._section_load(self._commands, self.props, self.load)

    @ordered
    def set_load(self, *, forces=0.0, torques=0.0, gravity=(0.0, 0.0, -9.81)):
        force, torque = self._command(forces), self._command(torques)
        gravity = _vectors(gravity, (3,))
        if not hasattr(self, "gravity") or not np.array_equal(self.gravity, gravity):
            self.gravity = gravity.copy()
            self._section_load(self._commands.zero_(), self.props, self._gravity_load)
        self._commands[:, 3:].copy_(torque)
        self._set_forces(force)

    def _check_bindings(self):
        if self.world is not None and self.world.rod is not self:
            raise RuntimeError("Rod bindings changed. Reacquire the current world.")

    def _status(self):
        self._check_bindings()
        error = self.status[:1].item()
        if error:
            raise RuntimeError(
                f"Invalid GPU rod state {error}, reset and refine the step"
            )
        return self.world.count[2].item() if self.world is not None else 0

    @ordered
    def check(self):
        error = self._status()
        if error:
            raise RuntimeError(f"Rod contact world failed with status {error}")

    @ordered
    def download(self):
        self.check()
        return self._download()

    def _download(self):
        nodes = self.nodes.numpy()
        rest = self.rest.numpy()
        first = 0
        for r, n in zip(self.rods, self.sizes):
            y = nodes[first : first + n]
            r.x = y[:, :3].copy()
            r.R = y[:, 3:12].reshape(-1, 3, 3).copy()
            r.v = y[:, 12:15].copy()
            r.omega = y[:, 15:].copy()
            r.rest = rest[first : first + n - 1].copy()
            first += n
        if self.world is not None:
            world = self.world
            self.vertices = world.position_data[
                world.model.material_slice("rod")
            ].numpy()
            self.fit_error = float(
                np.linalg.norm(self.surface() - self.vertices, axis=1).max()
            )
        return self.rods


@disjoint_base
class CudaRod:
    """GPU-resident strand or bundle. Use download() to refresh host rods.

    With contact=True the rod mesh is a prefix of a native Hybrid DAT world.
    A supplied deformable mesh follows that prefix. Forces are world-space
    nodal forces and torques in SI.
    """

    def __init__(
        self, rod, dt, *, iterations=None, mixed_precision=False, contact=False,
        ground=False, sides=8, mesh=None, mpm_skin=None, mesh_gravity=None,
        obstacles=(), joints=(), sweeps=None, inner=None,
        _planes=(), _contact=None,
    ):
        state = RodState(
            rod, dt, iterations=iterations, mixed_precision=mixed_precision, contact=contact,
            ground=ground, sides=sides, mesh=mesh, mpm_skin=mpm_skin, mesh_gravity=mesh_gravity,
            obstacles=obstacles, joints=joints, sweeps=sweeps, inner=inner,
            _planes=_planes, _contact=_contact,
        )
        self.simulation: Simulation | None = None
        if not state.k:
            self._standalone = state
            state._bind()
        else:
            from .runtime import Simulation
            from ._schedule.materials import bind_rod

            spec = state._options
            inner = 5 if spec["inner"] is None else iteration_count("inner", spec["inner"])
            solver = (SolverSettings.mesh_hybrid(inner=inner) if requires_section_lp(state._model)
                      else SolverSettings(hybrid_dat_coordinates="unit", inner=inner))
            cfg = SimulationCfg(dt=dt, gravity=spec["mesh_gravity"],
                                sweeps=5 if spec["sweeps"] is None else spec["sweeps"], solver=solver)
            sim = Simulation(state._model, cfg=cfg)
            bind_rod(sim, 0, state)
            sim.graph = sim._capture_step(sections=True)
            self.simulation = sim

    @property
    def state(self) -> RodState:
        state = self._standalone if self.simulation is None else self.simulation.world.rod
        assert state is not None
        return state

    @property
    def graph(self):
        if self.simulation is None:
            return self.state.graph
        graph = self.simulation.graph
        if not isinstance(graph, StepGraph) or not graph.sections:
            raise RuntimeError("Contact graph is unavailable to CudaRod")
        return graph

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "state"), name)

    def _check_bindings(self, *, resetting=False):
        sim = self.simulation
        if sim is not None:
            key = self.graph.key
            if not (key == CaptureKey.record(sim) if resetting else key.current(sim)):
                raise RuntimeError("Rod bindings changed. Reset or recapture the contact simulation.")
        self.state._check_bindings()

    def _set_frame(self, frame):
        if self.simulation is None:
            self.state.frames = frame
        else:
            self.simulation._set_frame(frame)

    def step(self):
        from ._schedule.materials import advance
        advance(self.simulation, rod=self)

    @ordered
    def reset(self):
        from ._schedule.materials import reset
        reset(self.simulation, rod=self)

    @ordered
    def check(self):
        self._check_bindings()
        error = self.state._status()
        if error and self.simulation is not None:
            self.simulation._raise_status(error)

    @ordered
    def download(self):
        self.check()
        return self.state._download()
