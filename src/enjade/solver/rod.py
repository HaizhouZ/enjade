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
from enjade.model.momentum import point_loads
from enjade.model.scene import Model

from ._schedule.policy import MeshBudget
from .lifecycle import OwnedGraph, StepGraph, StreamOrder, ordered
from .settings import SimulationCfg, SolverSettings, iteration_count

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


def _ring(k, radius):
    theta = np.arange(k) * (2 * np.pi / k)
    return np.column_stack((np.cos(theta), np.sin(theta), np.zeros(k))) * np.asarray(radius).reshape(-1, 1, 1)


def _surface(x, R, ring):
    return (x[:, None, :] + ring @ R.swapaxes(1, 2)).reshape(-1, 3)


def _tube(n, k):
    faces: list[tuple[int, int, int]] = []
    for i in range(n - 1):
        for j in range(k):
            a = i * k + j
            b = i * k + (j + 1) % k
            faces.extend(((a, b, b + k), (a, b + k, a + k)))
    end = (n - 1) * k
    for j in range(1, k - 1):
        faces.extend(((0, j + 1, j), (end, end + j, end + j + 1)))
    return np.array(faces, np.int32)


class SectionMotion:
    """Group endpoint inequalities before admitting motion on each ring."""

    def __init__(self, budget, section, g, plane, count, cols, vals, packed, unit):
        n, k, radius, offset = section
        self.ring = gpu.tensor(_ring(k, radius))
        kernels = programs().solver.rod
        shape = tuple(map(cutlass.Int32, (offset, n, k, budget.workers(n, threads=64))))
        self.project = gpu.BoundLaunch(kernels.motion, self.ring.cute_flat, g.anchor.cute_flat,
                                       g.displacement.cute_flat, g.status.cute_flat, *shape)
        self.caps = gpu.BoundLaunch(kernels.caps, plane.cute_flat, *shape)
        self.merge = gpu.BoundLaunch(kernels.rows, count.cute_flat, cols.cute_flat, vals.cute_flat,
                                     packed.cute_flat, cutlass.Int32(unit.numel()), *shape)
        self.scatter = gpu.BoundLaunch(kernels.accept, unit.cute_flat, *shape)


class _RodGraph(OwnedGraph):
    def _acquire(self, rod):
        rod._check_bindings()
        rod._access.acquire()


@disjoint_base
class RodState:
    """Section state and bound CuTe operations. No frame or graph owner."""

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
        _tube_source=None,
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
        self.sizes = [len(r.x) for r in self.rods]
        self.n = n = sum(self.sizes)
        offsets = np.cumsum([0] + self.sizes, dtype=np.int32)
        self.mass = np.concatenate([r.mass for r in self.rods])
        self.world: World[gpu.Tensor] | None = None
        self.offset = 0
        if _compile:
            self._model = self._build_model(offsets, None)
            return
        props = []
        state = []
        reference = []
        for r in self.rods:
            m = r.material
            law = (*r.stiffness, m.yield_strain or 0, m.yield_curvature or 0, m.yield_twist or 0)
            props.append(np.column_stack((
                r.mass, r.inertia, np.r_[r.length, 0.0], r.pinned,
                np.broadcast_to(law, (len(r.x), len(law))),
            )))
            state.append(np.column_stack((r.x, r.R.reshape(-1, 9), r.v, r.omega)))
            reference.append(np.vstack((r.rest, np.zeros(6))))
        self.initial = gpu.tensor(np.vstack(state))
        self.original = gpu.tensor(np.vstack(reference))
        self.nodes = self.initial.clone()
        self.rest = self.original.clone()
        self.props = gpu.tensor(np.vstack(props))
        self.load = gpu.zeros((n, 6), dtype="float64")
        self.trial = self.nodes.clone()
        self.status = gpu.zeros(1, dtype="int32")
        self.ring = None
        self.k = sides if coupled else 0
        if _packed is not None:
            _, self.k, radius, self.offset = _packed.rod_sections
        self.matrix = gpu.empty((n, 6 * 19 + 7), dtype="float64")
        levels, cached = MeshBudget.section_storage(n, max(self.sizes), coupled)
        self.work = gpu.empty((levels, n, 6, 19), dtype="float32" if mixed_precision else "float64")
        self.lever = gpu.empty((n, self.k, 3), dtype="float64") if coupled else None
        self.chain = Chain(max(self.sizes), mixed_precision, cached)
        if _packed is not None:
            self._surface_layout(offsets, radius, self.k)
            return
        if self.k:
            self._model = self._build_model(offsets, _tube_source)

    def _bind(self, w: World[gpu.Tensor] | None = None, rhs=None, layout=None):
        self.world = w
        if w is not None:
            if hasattr(self, "_model"):
                del self._model
            q, vel = w.position_data[self.offset :], w.velocity[self.offset :]
        budget = w.mesh_budget if w is not None else MeshBudget.device(gpu.device_properties(), 1)
        assert budget is not None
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
        self.set_load()
        self.frames = 0

    def _surface_layout(self, offsets, radius, k):
        self.ring = gpu.tensor(_ring(k, radius))
        self.faces = np.vstack(
            [
                _tube(size, k) + k * start
                for start, size in zip(offsets[:-1], self.sizes)
            ]
        )

    def _build_model(self, offsets, _tube_source):
        n, k = self.n, self._options["sides"]
        mesh, mpm_skin = self._options["mesh"], self._options["mpm_skin"]
        obstacles, joints = self._options["obstacles"], self._options["joints"]
        radii = np.repeat([r.material.radius for r in self.rods], self.sizes)
        skin = np.repeat(.02 * radii, k)
        radius = .98 * radii
        self._surface_layout(offsets, radius, k)
        pins = np.repeat(np.concatenate([r.pinned for r in self.rods]), k)
        model = Model.mesh(
            self.surface(),
            self.faces,
            mass=np.repeat(self.mass / k, k),
            pinned=np.flatnonzero(pins),
            planes=[[0.0, 0.0, 1.0, 0.0]] if self._options["ground"] else self._options["_planes"],
            membrane=(0.0, 0.0, 0.0),
            bending=(0.0, 0.0),
            collision_thickness=skin,
            contact=mesh.contact if mesh is not None else self._options["_contact"],
        )
        if _tube_source is not None:
            # An edit in a different material cannot redefine the tube's
            # material metric from its current, possibly bent, shape.
            for key, view in _tube_source._reference_views().items():
                if key == "equivalent_plastic_strain":
                    continue
                dest = getattr(model.data, key)
                if len(dest):
                    dest.copy_(view[: len(dest)])
            for key in ("tri_areas", "edge_rest_length"):
                dest = getattr(model.data, key)
                dest.copy_(getattr(_tube_source.model.data, key)[: len(dest)])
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
            model.validate()
        if obstacles:
            model = model.with_bodies(obstacles, joints=joints)
        if joints and model.planes.tolist() != [[0., 0., 1., 0.]]:
            raise ValueError("Articulated Hybrid DAT requires ground=True")
        if mpm_skin is not None:
            mpm, points, triangles = mpm_skin
            model.add_mpm(mpm, points, triangles)
            self.offset = mpm.fem_offset
        model.rod_sections = (n, k, radius, self.offset)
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

    @ordered
    def set_load(self, *, forces=0.0, torques=0.0, gravity=(0.0, 0.0, -9.81)):
        shape = (self.n, 3)
        forces = _vectors(forces, shape).copy()
        torques = _vectors(torques, shape).copy()
        gravity = _vectors(gravity, (3,)).copy()
        self.load.copy_(np.column_stack((forces + self.mass[:, None] * gravity, torques)))
        self.forces, self.torques, self.gravity = forces, torques, gravity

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
        return self.world.count.numpy()[2] if self.world is not None else 0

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

    def _check_cut_opening(
        self, parts, start, end, edge, fraction, parent, rings_from, gap
    ):
        """Certify the replacement tube before changing the contact world."""
        from enjade.model.opening import (
            OpeningConflict,
            check_mesh_opening,
            plane_translation,
            support_planes,
        )

        world = self.world
        assert world is not None
        model = world.model
        k = self.k
        a, b = parts
        # Start the two added tip rings at the same material section of
        # the accepted contact tube. Include the section refit in the sweep.
        rings = self.vertices.reshape(-1, k, 3)[start:end].astype(float)
        tip = (1 - fraction) * rings[edge] + fraction * rings[edge + 1]
        x = np.vstack(
            (
                rings[: len(a.x) - 1].reshape(-1, 3),
                tip,
                tip,
                rings[len(rings) - len(b.x) + 1 :].reshape(-1, 3),
            )
        )

        # Preserve accepted samples wherever the physical section has not
        # moved. Reconstructing a tube from its fitted frames is lossy. Use
        # the exact same geometry for the sweep and for the published world.
        def destination():
            same = rings_from >= 0
            same &= np.all(
                np.vstack([r.x for r in parts]) == parent.x[rings_from], axis=1
            )
            same &= np.all(
                np.vstack([r.R for r in parts]) == parent.R[rings_from], axis=(1, 2)
            )
            keep = np.repeat(same, k)
            y = self._surface(parts)
            y[keep] = x[keep]
            return y, keep

        y, keep = destination()
        if not gap:
            return y, keep
        lo, hi = self.offset + k * start, self.offset + k * end
        skin = float(model.data.collision_thickness[lo])
        width = np.full(len(x), skin)
        planes = support_planes(model)
        if planes is not None:
            shift = plane_translation(planes, x, y - x, width)
            if np.any(shift):
                if a.pinned.any() or b.pinned.any():
                    raise OpeningConflict(
                        "Insufficient clearance between a clamp and a support plane"
                    )
                # A common translation changes neither the rest strains nor
                # the spin about the center of mass. Reset to the same pose.
                for part in parts:
                    part.x += shift
                    part._initial[0][:] = part.x
                y, keep = destination()
        split = len(a.x) * k
        faces = np.vstack((_tube(len(a.x), k), _tube(len(b.x), k) + split))
        source = np.arange(len(x))
        source[split : split + k] -= k
        check_mesh_opening(
            model,
            world.positions(),
            x,
            y - x,
            faces,
            width,
            np.zeros(len(x), int),
            source[:, None],
            a.R[-1, :, 2],
            replaced=(lo, hi),
        )
        return y, keep

    def _plan_blade(self, point, normal, *, strand, radius, end, gap=None):
        from enjade.model.cut_geometry import strand_intersection

        hit = strand_intersection(self.rods[strand].x, point, normal, radius, end)
        if hit is None:
            return None
        return self._plan_cut(*hit, strand=strand, gap=gap)

    def _plan_cut(self, edge, fraction=0.5, *, strand=0, gap=None):
        from enjade.model.topology_change import TopologyChange, VertexTransfer

        if not 0 <= strand < len(self.rods):
            raise IndexError(strand)
        old = self.rods[strand]
        if self.world is not None:
            from enjade.model.opening import mesh_gap, require_separation

            model = self.world.model
            gap = mesh_gap(
                model, gap, .02 * old.material.radius
            )
            require_separation(model, gap)
        elif gap is None:
            gap = 0.0
        parts = old.cut(edge, fraction, gap=gap)
        rods = self.rods[:strand] + parts + self.rods[strand + 1 :]
        start = sum(self.sizes[:strand])
        end = start + len(old.x)
        s = edge + fraction

        left, right = parts
        tip = int(s) if s == int(s) else -1
        source = np.r_[
            np.arange(len(left.x) - 1),
            tip,
            tip,
            np.arange(len(old.x) - len(right.x) + 1, len(old.x)),
        ]
        rings_from = source.copy()
        rings_from[len(left.x) - 1 : len(left.x) + 1] = -1
        if self.world is not None:
            accepted, keep = self._check_cut_opening(
                parts, start, end, edge, fraction, old, rings_from, gap
            )
        mass = np.r_[left.mass, right.mass]

        def migrate(values):
            split = point_loads(source, mass, values[start:end])
            return np.vstack((values[:start], split, values[end:]))

        transfer = None
        if self.world is not None:
            ids = (
                self.offset + (rings_from[:, None] + start) * self.k + np.arange(self.k)
            )
            ids[rings_from < 0] = -1
            transfer = VertexTransfer(
                ids.ravel(),
                np.flatnonzero(~keep),
                position_data=accepted.astype(np.float32) if keep.any() else None,
                first=start * self.k,
            )
        return TopologyChange(
            "rod", parts, transfer, (rods, migrate(self.forces), migrate(self.torques))
        )

    def _plan_fracture(self, critical_strain, *, strand=None, gap=None):
        if not np.isfinite(critical_strain) or critical_strain <= 0:
            raise ValueError("Expected a positive tensile limit")
        choices = range(len(self.rods)) if strand is None else (strand,)

        def peak(i):
            value, edge = self.rods[i]._peak_tension()
            return value, i, edge

        value, i, edge = max(map(peak, choices))
        return i, self._plan_cut(edge, strand=i, gap=gap) if value > critical_strain else None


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
        obstacles=(), joints=(), sweeps=None, inner=None, _tube_source=None, _defer=False,
        _planes=(), _contact=None,
    ):
        self.state = RodState(
            rod, dt, iterations=iterations, mixed_precision=mixed_precision, contact=contact,
            ground=ground, sides=sides, mesh=mesh, mpm_skin=mpm_skin, mesh_gravity=mesh_gravity,
            obstacles=obstacles, joints=joints, sweeps=sweeps, inner=inner, _tube_source=_tube_source,
            _planes=_planes, _contact=_contact,
        )
        self.simulation: Simulation | None = None
        if not self.state.k:
            self.state._bind()
            self.graph: StepGraph | _RodGraph = self.state.graph
        elif not _defer:
            from .runtime import Simulation

            spec = self.state._options
            inner = 5 if spec["inner"] is None else iteration_count("inner", spec["inner"])
            solver = (SolverSettings.mesh_hybrid(inner=inner) if spec["joints"] else
                      SolverSettings(hybrid_dat_coordinates="unit", inner=inner))
            cfg = SimulationCfg(dt=dt, gravity=spec["mesh_gravity"],
                                sweeps=5 if spec["sweeps"] is None else spec["sweeps"], solver=solver)
            self._bind(Simulation(self.state._model, cfg=cfg))

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "state"), name)

    def _bind(self, sim):
        from ._schedule.materials import bind_rod

        self.simulation = sim
        bind_rod(sim, 0, self.state)
        self.graph = sim._capture_step(sections=True)

    def _check_bindings(self):
        sim = self.simulation
        if sim is not None:
            if sim.device_run is not None:
                raise RuntimeError("Device graph owns the rod contact simulation")
            if not isinstance(self.graph, StepGraph) or self.graph is not sim.graph or not self.graph.key.current(sim):
                raise RuntimeError("Contact bindings changed. Rebuild CudaRod.")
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

    def cut(self, edge, fraction=0.5, *, strand=0, gap=None):
        """Split a strand after a committed step. Keep nodal loads on material nodes.

        A split at an existing node distributes its point load by child mass.
        Interpolated cut tips carry no additional point loads. Body acceleration
        is integrated against the new nodal masses. Stationary strands and
        obstacles keep history on unambiguously matched contact features.
        A self-contacting tube needs separated caps. Conflicts with clamps
        or other surfaces reject the edit before replacing the binding.
        """
        from enjade.model.topology import Topology

        return Topology(self)._apply("split", strand, "rod", edge, fraction, gap=gap)

    def fracture(self, critical_strain, *, strand=None, gap=None):
        from enjade.model.topology import Topology

        return Topology(self)._apply("fracture", strand, "rod", critical_strain, gap=gap)
