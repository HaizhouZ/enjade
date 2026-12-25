"""CUDA Cosserat stepping and section-based Hybrid DAT contact."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from enjade import Model, Simulation, SimulationCfg, SolverSettings
from enjade.aot.dispatch import native_fields, native_pointers, solver_library
from enjade.common import runtime as gpu
from enjade.model.cosserat import _vectors
from enjade.model.momentum import point_loads

from .lifecycle import CaptureKey, OwnedGraph, StreamOrder, ordered


class _Args(ct.Structure):
    _fields_ = native_fields(
        (ct.c_int, "n k steps longest"),
        (ct.c_double, "dt"),
        (ct.c_double * 6, "K"),
        (ct.c_double * 3, "limits"),
        (
            ct.c_void_p,
            "prop old trial rest load even odd status ring q vel contact offsets",
        ),
        (ct.c_int, "strands mixed"),
        (ct.c_void_p, "mesh_gravity"),
    )


@lru_cache
def _library():
    ptr, i = ct.c_void_p, ct.c_int
    return solver_library(
        "rod",
        rod_solve=(ct.POINTER(_Args), i, i, ptr),
        rod_feedback=(ptr, ptr, ptr),
        rod_map=[i] * 5 + [ptr] * 11,
    )


def _ring(k, radius):
    theta = np.arange(k) * (2 * np.pi / k)
    return np.column_stack((np.cos(theta), np.sin(theta), np.zeros(k))) * radius


def _surface(x, R, ring):
    return (x[:, None, :] + ring @ R.swapaxes(1, 2)).reshape(-1, 3)


def _tube(n, k):
    faces = []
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

    def __init__(self, section, g, plane, count, cols, vals, packed, unit):
        n, k, radius, offset = section
        self.ring = gpu.tensor(_ring(k, radius))
        self.args = (
            n,
            k,
            unit.numel(),
            offset,
            *native_pointers(self.ring, g.anchor, g.displacement, g.status, plane,
                             count, cols, vals, packed, unit),
        )
        self.fn = _library().rod_map

    def launch(self, stage):
        self.fn(stage, *self.args, gpu.current_stream().cuda_stream)

    def project(self):
        self.launch(0)

    def caps(self):
        self.launch(1)

    def merge(self):
        self.launch(2)

    def scatter(self):
        self.launch(3)


class _RodGraph(OwnedGraph):
    def _acquire(self, rod):
        rod._check_bindings()
        if rod.simulation and rod.simulation.device_run is not None:
            raise RuntimeError("Device graph owns the rod contact simulation")
        rod._access.acquire()


class CudaRod:
    """GPU-resident strand or bundle. Use download() to refresh host rods.

    With contact=True the rod mesh is a prefix of a native Hybrid DAT world.
    A supplied deformable mesh follows that prefix. Forces are world-space
    nodal forces and torques in SI. All strands use one section material.
    """

    def __init__(
        self,
        rod,
        dt,
        *,
        iterations=5,
        mixed_precision=False,
        contact=False,
        ground=False,
        sides=8,
        mesh=None,
        mpm_skin=None,
        mesh_gravity=None,
        obstacles=(),
        joints=(),
        sweeps=5,
        inner=5,
        _tube_source=None,
    ):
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
        m = self.rods[0].material
        if any(r.material != m for r in self.rods):
            raise ValueError("Bundle sections require a common material")
        if joints and not obstacles:
            raise ValueError("Provide bodies for the articulated joints")
        if type(mixed_precision) is not bool or (
            mixed_precision and max(len(r.x) for r in self.rods) > 32
        ):
            raise ValueError(
                "Mixed precision PCR requires strands of at most 32 sections"
            )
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
            "iterations": iterations,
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
        self.offsets = gpu.tensor(offsets)
        self.mass = np.concatenate([r.mass for r in self.rods])
        self.simulation = None
        self.graph = _RodGraph(self)
        self.lib = _library()
        props = []
        state = []
        reference = []
        for r in self.rods:
            props.append(
                np.column_stack((r.mass, r.inertia, np.r_[r.length, 0.0], r.pinned))
            )
            state.append(np.column_stack((r.x, r.R.reshape(-1, 9), r.v, r.omega)))
            reference.append(np.vstack((r.rest, np.zeros(6))))
        self.initial = gpu.tensor(np.vstack(state))
        self.original = gpu.tensor(np.vstack(reference))
        self.nodes = self.initial.clone()
        self.rest = self.original.clone()
        self.props = gpu.tensor(np.vstack(props))
        self.load = gpu.zeros((n, 6), dtype="float64")
        self.trial = self.nodes.clone()
        self.even = gpu.empty((n, 6, 13), dtype="float64")
        self.odd = gpu.empty((n, 6, 13), dtype="float64")
        self.status = gpu.zeros(iterations + 1, dtype="int32")
        self.ring = q = vel = None
        k = 0
        self.offset = 0
        if contact or ground or mesh is not None or obstacles or mpm_skin is not None:
            k = sides
            self._bind_world(offsets, _tube_source)
            w = self.simulation.worlds[0]
            q, vel = w.position_data[self.offset :], w.velocity[self.offset :]
        self.k = k
        self.args = _Args(
            n,
            k,
            iterations,
            max(self.sizes),
            dt,
            tuple(self.rods[0].stiffness),
            (m.yield_strain or 0, m.yield_curvature or 0, m.yield_twist or 0),
            *native_pointers(
                self.props, self.nodes, self.trial, self.rest, self.load,
                self.even, self.odd, self.status, self.ring, q, vel,
                self.simulation._status if self.simulation else None, self.offsets,
            ),
            len(self.sizes),
            mixed_precision,
            w.gravity.data_ptr() if self.simulation else None,
        )
        if self.simulation:
            self.simulation._execution.prepare()
            self._key = CaptureKey.record(self.simulation)
        self._access = self.simulation._access if self.simulation else StreamOrder()
        with self.graph.capture():
            self._run(0)
            if self.simulation:
                self.simulation._status[:, 2:].zero_()
                self.simulation._advance()
            self._run(1)
        self.set_load()
        self.frames = 0

    def _bind_world(self, offsets, _tube_source):
        m, n, k = self.rods[0].material, self.n, self._options["sides"]
        mesh, mpm_skin = self._options["mesh"], self._options["mpm_skin"]
        obstacles, joints = self._options["obstacles"], self._options["joints"]
        skin = 0.02 * m.radius
        radius = m.radius - skin
        self.section = _ring(k, radius)
        self.ring = gpu.tensor(self.section)
        self.faces = np.vstack(
            [
                _tube(size, k) + k * start
                for start, size in zip(offsets[:-1], self.sizes)
            ]
        )
        pins = np.repeat(np.concatenate([r.pinned for r in self.rods]), k)
        model = Model.mesh(
            self.surface(),
            self.faces,
            mass=np.repeat(self.mass / k, k),
            pinned=np.flatnonzero(pins),
            planes=[[0.0, 0.0, 1.0, 0.0]] if self._options["ground"] else (),
            membrane=(0.0, 0.0, 0.0),
            bending=(0.0, 0.0),
            collision_thickness=skin,
            contact=mesh.contact if mesh is not None else None,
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
            model.plasticity = mesh.plasticity
            model.initial_plastic_strain = mesh.initial_plastic_strain
            model.validate()
        if obstacles:
            model = model.with_bodies(obstacles, joints=joints)
        if joints and not self._options["ground"]:
            raise ValueError("Articulated Hybrid DAT requires ground=True")
        if mpm_skin is not None:
            mpm, points, triangles = mpm_skin
            model.add_mpm(mpm, points, triangles)
            self.offset = mpm.fem_offset
        model.rod_sections = (n, k, radius, self.offset)
        self.simulation = Simulation(
            model,
            cfg=SimulationCfg(
                dt=self.dt,
                gravity=self._options["mesh_gravity"],
                sweeps=self._options["sweeps"],
                solver=(
                    SolverSettings.mesh_hybrid(inner=self._options["inner"])
                    if joints
                    else SolverSettings(hybrid_dat_coordinates="unit", inner=self._options["inner"])
                ),
            ),
        )

    def surface(self):
        return self._surface(self.rods)

    def _surface(self, rods):
        return np.vstack([_surface(r.x, r.R, self.section) for r in rods])

    def _run(self, stage):
        self.lib.rod_solve(
            ct.byref(self.args),
            ct.sizeof(_Args),
            stage,
            gpu.current_stream().cuda_stream,
        )

    @ordered
    def set_load(self, *, forces=0.0, torques=0.0, gravity=(0.0, 0.0, -9.81)):
        shape = (self.n, 3)
        self.forces = _vectors(forces, shape).copy()
        self.torques = _vectors(torques, shape).copy()
        self.gravity = _vectors(gravity, (3,)).copy()
        self.load.copy_(
            np.column_stack(
                (
                    self.forces + self.mass[:, None] * self.gravity,
                    self.torques,
                )
            )
        )

    def _check_bindings(self):
        if self.simulation and not self._key.current(self.simulation):
            raise RuntimeError("Contact bindings changed. Rebuild CudaRod.")

    def step(self):
        self.graph.replay()
        self._set_frame(self.frames + 1)

    def _set_frame(self, frame):
        self.frames = frame
        if self.simulation is not None:
            self.simulation.time = frame * self.dt
            particles = self.simulation.world.model.mpm
            if particles is not None:
                particles.steps = frame

    def _reset_state(self):
        self.nodes.copy_(self.initial)
        self.rest.copy_(self.original)
        self.status.zero_()
        self.frames = 0

    @ordered
    def reset(self):
        self._check_bindings()
        self._reset_state()
        if self.simulation:
            self.simulation.reset([0])
        self._set_frame(0)

    @ordered
    def check(self):
        self._check_bindings()
        error = self.status[:1].item()
        if error:
            raise RuntimeError(
                f"Invalid GPU rod state {error}, reset and refine the step"
            )
        if self.simulation:
            error = self.simulation._status.numpy()[0, 2]
            if error:
                raise RuntimeError(f"Rod contact rejected {error}")

    @ordered
    def download(self):
        self.check()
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
        if self.simulation:
            world = self.simulation.world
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

        world = self.simulation.world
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
        if self.simulation:
            from enjade.model.opening import mesh_gap, require_separation

            model = self.simulation.world.model
            gap = mesh_gap(
                model, gap, float(model.data.collision_thickness[self.offset])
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
        if self.simulation:
            accepted, keep = self._check_cut_opening(
                parts, start, end, edge, fraction, old, rings_from, gap
            )
        mass = np.r_[left.mass, right.mass]

        def migrate(values):
            split = point_loads(source, mass, values[start:end])
            return np.vstack((values[:start], split, values[end:]))

        transfer = None
        if self.simulation:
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

    def fracture(self, critical_strain, *, strand=None, gap=None):
        from enjade.model.topology import Topology

        return Topology(self)._apply("fracture", strand, "rod", critical_strain, gap=gap)

    def _plan_fracture(self, critical_strain, *, strand=None, gap=None):
        if not np.isfinite(critical_strain) or critical_strain <= 0:
            raise ValueError("Expected a positive tensile limit")
        choices = range(len(self.rods)) if strand is None else (strand,)

        def peak(i):
            value, edge = self.rods[i]._peak_tension()
            return value, i, edge

        value, i, edge = max(map(peak, choices))
        if value > critical_strain:
            return self._plan_cut(edge, strand=i, gap=gap)
        return None
