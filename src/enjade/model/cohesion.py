"""Mixed-mode cohesive interfaces between conforming FEM shell layers."""

from dataclasses import dataclass

import numpy as np

from enjade.common import runtime as gpu
from enjade.model.surface_pairs import SurfacePairs


@dataclass(frozen=True, kw_only=True)
class CohesiveLaw:
    """Bilinear mixed-mode bond. Units are Pa/m, Pa and J/m²."""

    stiffness: float
    strength: float
    toughness: float

    def __post_init__(self):
        values = [self.stiffness, self.strength, self.toughness]
        if (
            not np.isfinite(values).all()
            or min(values) <= 0
            or self.strength**2 >= 2 * self.stiffness * self.toughness
        ):
            raise ValueError(
                "Require positive coefficients and a nonempty softening interval"
            )

    @property
    def thresholds(self):
        return self.strength / self.stiffness, 2 * self.toughness / self.strength

    def damage(self, peak):
        start, end = self.thresholds
        softening = end / (end - start) * (1 - start / np.maximum(peak, start))
        return np.where(peak >= end, 1.0, np.clip(softening, 0.0, 1.0))

    def transfer(self, peak, weights):
        """Interpolate damage in material space, then invert the bilinear law.

        Linear peak interpolation would overestimate damage on the softening
        branch. Keep peak itself in the undamaged and fully detached regions.
        """
        start, end = self.thresholds
        trial = np.einsum("tij,tj->ti", weights, peak)
        old = self.damage(peak)
        damage = np.einsum("tij,tj->ti", weights, old)
        detached = ((weights == 0) | (old[:, None, :] == 1)).all(-1)
        damage[detached] = 1
        result = start / (1 - np.clip(damage, 0, 1) * (1 - start / end))
        result = np.where(damage >= 1, np.maximum(end, trial), result)
        return np.where((damage <= 0) | (weights.max(-1) == 1), trial, result)


class BondedSheets:
    """Conforming shell plies with irreversible interfacial debonding.

    Use from_layers for folded or curved plies. Adjacent surfaces share
    the face order, but have independent positions and shell properties.
    Interface tractions are explicit at the last accepted state. Resolve
    sqrt(areal density / interface stiffness) in time.
    """

    def __init__(
        self, material, vertices, faces, *, direction=None, gap, law, **kwargs
    ):
        q = np.asarray(vertices, float)
        tri = gpu.host_array(material.triangle_indices(faces))
        if not np.isfinite(gap) or gap <= material.thickness:
            raise ValueError("Separate the mid surfaces by more than their thickness")
        _, normal, _ = self._geometry(q[tri])
        if not np.allclose(normal, normal[:1], atol=1e-7):
            raise ValueError("For nonflat plies supply the layers explicitly")
        if direction is not None:
            dirs = np.broadcast_to(direction, (len(tri), 3))
            kwargs["direction"] = np.vstack([dirs, dirs])
        self.gap = gap
        self.model = material.create_model(
            np.vstack([q, q + gap * normal[0]]),
            np.vstack([tri, tri + len(q)]),
            **kwargs,
        )
        self._initialize(2, law)

    @classmethod
    def from_layers(cls, layers, *, law):
        """Join independently built SI shell models in normal order."""
        from enjade.model.mesh import concatenate
        from enjade.model.scene import Model

        layers = tuple(layers)
        if len(layers) < 2:
            raise ValueError("Need at least two shell layers")
        base = layers[0]
        tri = gpu.host_array(base.data.tri_indices)
        for m in layers:
            if (
                m.length_unit != "m"
                or m.mpm is not None
                or m.bodies
                or len(m.data.tet_indices)
                or m.data.surface_tri_indices is not None
                or m.data.dat_group is not None
                or m.fem_reference is not None
                or m.surface_pairs is not None
                or m.initial_plastic_strain is not None
            ):
                raise ValueError("Supply unbound SI shell layers")
            if (
                m.contact != base.contact
                or m.plasticity != base.plasticity
                or not np.array_equal(
                    gpu.host_array(m.planes), gpu.host_array(base.planes)
                )
            ):
                raise ValueError(
                    "Layers must share contact, planes and plasticity settings"
                )
            if (
                m.rest.shape != base.rest.shape
                or not len(tri)
                or not np.array_equal(gpu.host_array(m.data.tri_indices), tri)
            ):
                raise ValueError("Layers require matching vertex and face order")
        data = Model.concatenate_data(
            [m.data for m in layers], [i * len(base.rest) for i in range(len(layers))]
        )
        self = cls.__new__(cls)
        self.model = Model(
            concatenate([m.rest for m in layers]),
            data,
            planes=base.planes,
            contact=base.contact,
        )
        self.model.plasticity = base.plasticity
        self.model.validate()
        self._initialize(len(layers), law)
        return self

    @staticmethod
    def _geometry(x):
        e = x[:, 1:] - x[:, :1]
        cross = np.cross(e[:, 0], e[:, 1])
        length = np.linalg.norm(cross, axis=1)
        if not np.isfinite(length).all() or (length <= 1e-14).any():
            raise ValueError("Invalid cohesive triangle")
        return e, cross / length[:, None], length

    def _initialize(self, count, law):
        self.law = law
        self.layers = count
        self.n = len(self.model.rest) // count
        self.bound = None
        cells = gpu.host_array(self.model.data.tri_indices).copy()
        self.tri = cells[: len(cells) // count]
        ids = np.arange(len(cells)).reshape(count, -1)
        faces = np.stack((ids[:-1], ids[1:]), axis=-1).reshape(-1, 2)
        self._layout = self.model.surface_pairs = SurfacePairs(faces)
        self._pairs = cells[faces]
        self._size = len(self.model.rest)
        self.peak = np.zeros((len(self._pairs), 3))
        self._reference = gpu.host_array(self.model.rest, np.float64)[self._pairs]
        self._set_geometry(self._reference)
        width = gpu.host_array(self.model.data.collision_thickness)[self._pairs].sum(1)
        if np.any(self._height <= width):
            raise ValueError(
                "Order layers along the face normal with sufficient separation"
            )

    def _set_geometry(self, reference):
        a, b = reference.transpose(1, 0, 2, 3)
        edges, n, L = self._geometry(0.5 * (a + b))
        self.area = 0.5 * L
        d = b - a
        self._height = np.einsum("tij,tj->ti", d, n)
        # Material coordinates of the tangential part of each rest connector.
        # Corners of nested shells have nonzero tangential offsets.
        et = edges.transpose(0, 2, 1)
        self._tangent = (d @ et) @ np.linalg.inv(edges @ et)

    def _remap(self, layout, cells, ref):
        old = self._layout
        if layout is None:
            raise ValueError("Expected paired material surfaces")
        pairs = cells[layout.faces]
        reference = ref[pairs].astype(float)
        if layout.shape is not None:
            reference = layout.shape @ reference
        peak = self.peak
        previous = self._reference
        for ids, rows, bary in layout.refinements_from(old):
            peak = peak[ids]
            previous = previous[ids]
            peak[rows] = self.law.transfer(peak[rows], bary)
            previous[rows] = bary[:, None] @ previous[rows]
        if previous.shape != reference.shape or not np.allclose(
            previous, reference, rtol=0, atol=1e-10
        ):
            raise ValueError("Inconsistent interface material coordinates")
        if layout is not old:
            self._set_geometry(reference)
            self._reference = reference
            self._layout = layout
            self.peak = peak
        self._pairs = pairs

    def _state(self, positions, history=None):
        q = np.asarray(positions, float)
        if q.shape != (self._size, 3):
            raise ValueError("Expected one position per material vertex")
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite cohesive positions")
        # Two detached faces may rotate independently until their mean
        # triangle collapses. They no longer have a shared material frame.
        if history is None:
            history = self.peak
        active = np.any(self.law.damage(history) < 1, axis=1)
        vertices = q[self._pairs[active]]
        if self._layout.shape is not None:
            vertices = self._layout.shape[active] @ vertices
        a, b = vertices.transpose(1, 0, 2, 3)
        edges, n, L = self._geometry(0.5 * (a + b))
        r = (
            b
            - a
            - self._tangent[active] @ edges
            - self._height[active, :, None] * n[:, None]
        )
        opening = np.einsum("tij,tj->ti", r, n)
        effective = r - np.minimum(opening, 0)[:, :, None] * n[:, None]
        peak = history.copy()
        peak[active] = np.maximum(history[active], np.linalg.norm(effective, axis=-1))
        return r, edges, n, L, active, peak

    def response(self, positions):
        r, edges, n, L, active, peak = self._state(positions)
        intact = 1 - self.law.damage(peak[active])
        scale = self.law.stiffness * self.area[active, None] / 3
        traction = (scale * intact)[:, :, None] * r
        # Differentiate both the convected tangential offset and the moving
        # unit normal. Splitting this gradient over the two plies preserves
        # virtual work, including the torque from a sheared connector.
        grad = -np.einsum("ti,tij->tj", self._height[active], traction)
        g = (grad - n * (n * grad).sum(1)[:, None]) / L[:, None]
        u, v = -(self._tangent[active].transpose(0, 2, 1) @ traction).transpose(1, 0, 2)
        u += np.cross(edges[:, 1], g)
        v += np.cross(g, edges[:, 0])
        bend = -0.5 * np.stack([-u - v, u, v], axis=1)
        force = np.zeros((self._size, 3))
        values = np.stack((traction + bend, -traction + bend), axis=1)
        if self._layout.shape is not None:
            values = self._layout.shape[active].swapaxes(-1, -2) @ values
        np.add.at(force, self._pairs[active], values)
        return force, peak

    def _bind(self, system):
        from enjade.model.fem_cut import mesh_region
        from enjade.solver.runtime import Simulation

        rod = None if isinstance(system, Simulation) else system
        sim = rod.simulation if rod is not None else system
        if sim is None or len(sim.worlds) != 1 or sim.device_run is not None:
            raise ValueError("Bind one host-stepped world with the bonded shell")
        w = sim.worlds[0]
        w._access.acquire()
        if self.bound is not w:
            region = mesh_region(w, rod)
            span = w._command_span("fem")
            cells = region.cells - region.first
            ref = region.model.fem_reference
            if ref is None:
                ref = gpu.host_array(w.model.rest[span])
            self._remap(region.model.surface_pairs, cells, ref)
            self._size = span.stop - span.start
            self._previous = gpu.empty((self._size, 3))
            self._device = None
            self.bound = w
        return w, rod

    def _stage_topology(self, owner):
        from copy import copy

        staged = copy(self)
        staged.rebind(owner)
        return staged

    def rebind(self, sim):
        """Refresh interface quadrature after edits without taking a time step.

        Also done automatically by step and reset.
        """
        self._bind(sim)

    def step(self, sim, external=0.0, *, backend=None):
        """Advance one step with explicit forces on the independent FEM span.

        The built-in law uses CUDA. Pass backend="cpu" for the NumPy
        reference. Custom laws use the reference implementation.
        """
        w, rod = self._bind(sim)
        if backend is None:
            backend = "cuda" if type(self.law) is CohesiveLaw else "cpu"
        if backend == "cuda":
            if type(self.law) is not CohesiveLaw:
                raise ValueError("Custom interface laws require the CPU evaluator")
            from enjade.solver.cohesion import Interface

            if self._device is None:
                self._device = Interface(self)
            device = self._device

            def assemble(x, load, trial):
                if load is not None:
                    device.peak.copy_(self.peak)
                device.evaluate(self.law, x, load, external)
                if load is None:
                    return device.peak.numpy()
        elif backend == "cpu":
            def assemble(x, load, trial):
                if load is None:
                    return self._state(x.numpy(), trial)[-1]
                force, trial = self.response(x.numpy())
                total = load.numpy() + force + np.broadcast_to(external, force.shape)
                if not np.isfinite(total).all():
                    raise ValueError("Nonfinite cohesive load")
                load.copy_(total)
                return trial
        else:
            raise ValueError("Expected cuda or cpu interface backend")
        self.peak = w._advance_fem(sim, rod, self._previous, assemble)

    def reset(self, sim):
        _, rod = self._bind(sim)
        if rod is not None:
            rod.reset()
        else:
            sim.reset([0])
        self.peak.fill(0.0)
