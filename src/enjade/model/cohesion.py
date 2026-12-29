"""Mixed-mode cohesive interfaces between conforming FEM shell layers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from typing_extensions import disjoint_base

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.model.mesh import tensor
from enjade.model.surface_pairs import SurfacePairs

if TYPE_CHECKING:
    from enjade.solver.world import World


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


@disjoint_base
class BondedSheets:
    """Conforming shell plies with irreversible interfacial debonding.

    Use from_layers for folded or curved plies. Adjacent surfaces share
    the face order, but have independent positions and shell properties.
    Interface tractions are explicit at the last accepted state. Resolve
    sqrt(areal density / interface stiffness) in time.
    """

    bound: World[gpu.Tensor] | None
    _bound_model: object
    _storage: dict
    _peak: gpu.Tensor | np.ndarray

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

    @classmethod
    def from_model(cls, model, count, law):
        """Restore an interface defined on the current mesh, including split faces."""
        self = cls.__new__(cls)
        self.model, self.layers, self.law = model, count, law
        self.bound = None
        self._layout = model.surface_pairs
        cells = gpu.host_array(model.data.tri_indices)
        span = model.material_slice("fem")
        self._size = span.stop - span.start
        self.n, self.tri = self._size // count, cells[:len(cells) // count]
        pairs = cells[self._layout.faces] - span.start
        reference = model.fem_reference
        if reference is None:
            reference = model.rest[span]
        points = gpu.host_array(reference, np.float64)[pairs]
        shape = self._layout.shape
        self._set_geometry(pairs, points if shape is None else shape @ points)
        return self

    def _initialize(self, count, law):
        if type(law) is not CohesiveLaw:
            raise TypeError("Expected CohesiveLaw")
        self.law = law
        self.layers = count
        self.n = len(self.model.rest) // count
        self.bound = None
        cells = gpu.host_array(self.model.data.tri_indices).copy()
        self.tri = cells[: len(cells) // count]
        ids = np.arange(len(cells)).reshape(count, -1)
        faces = np.stack((ids[:-1], ids[1:]), axis=-1).reshape(-1, 2)
        self._layout = self.model.surface_pairs = SurfacePairs(tensor(faces, gpu.int32))
        pairs = cells[faces]
        self._size = len(self.model.rest)
        self._set_geometry(pairs, gpu.host_array(self.model.rest, np.float64)[pairs])
        width = gpu.host_array(self.model.data.collision_thickness)[pairs].sum(1)
        if np.any(self._height <= width):
            raise ValueError(
                "Order layers along the face normal with sufficient separation"
            )

    @property
    def peak(self):
        """Read accepted damage history on demand, once per published frame."""
        if isinstance(self._peak, gpu.Tensor):
            assert self.bound is not None
            self.bound._access.acquire()
            self._peak = self._peak.numpy()
        if self.bound is not None and self.bound.bonds is self:
            assert isinstance(self._peak, np.ndarray)
            self._peak.flags.writeable = False
        return self._peak

    @peak.setter
    def peak(self, values):
        if self.bound is not None and self.bound.bonds is self:
            values = np.asarray(values, dtype=np.float64)
            if (values.shape != self._device.peak.shape or not np.isfinite(values).all()
                    or np.any(values < 0)):
                raise ValueError("Invalid peak separation history")
            self.bound._access.acquire()
            self._device.peak.copy_(np.ascontiguousarray(values))
            self._peak = self._device.peak
        else:
            self._peak = values

    @property
    def _pairs(self):
        return self._indices.numpy()

    @property
    def area(self):
        return self._geometry_data[:, 0].numpy()

    @property
    def _height(self):
        return self._geometry_data[:, 1:4].numpy()

    @property
    def _tangent(self):
        return self._geometry_data[:, 4:].numpy().reshape(-1, 3, 2)

    def _set_geometry(self, pairs, reference):
        a, b = reference.transpose(1, 0, 2, 3)
        edges, n, length = self._geometry(0.5 * (a + b))
        d = b - a
        height = np.einsum("tij,tj->ti", d, n)
        et = edges.transpose(0, 2, 1)
        tangent = (d @ et) @ np.linalg.inv(edges @ et)
        self._geometry_data = gpu.tensor(np.column_stack((0.5*length, height, tangent.reshape(-1, 6))))
        self._indices = tensor(pairs, gpu.int32)
        self._reference = tensor(reference, "float64")
        self.peak = np.zeros((len(pairs), 3))

    def _remap(self, w, region, storage, undo):
        from enjade.solver.lifecycle import topology_view

        layout = region.model.surface_pairs
        if layout is None:
            raise ValueError("Expected paired material surfaces")
        peak = tensor(self._peak, "float64")
        ref = self._reference
        kernels = programs().solver.cohesive
        stream = gpu.current_stream().native_handle
        if layout is not self._layout:
            raise ValueError("Expected the original paired material surface")
        n = len(layout._faces)
        if len(ref) != n or peak.shape != (n, 3):
            raise ValueError("Inconsistent interface history")
        pairs = topology_view(storage, "pairs", (n, 2, 3), gpu.int32, undo=undo)
        geometry = topology_view(storage, "geometry", (n, 10), "float64", undo=undo)
        shape = layout._shape if layout._shape is not None else ref.view(-1)[:0]
        error = w.scratch("ply_error", (1,), gpu.int32).zero_()
        kernels.patches(
            region.local.cute_flat, region.reference.cute_flat, layout._faces.cute_flat,
            shape.cute_flat, ref.cute_flat, pairs.cute_flat, geometry.cute_flat, error.cute_flat,
            w.mesh_budget.workers(n), stream,
        )
        if error.item():
            raise ValueError("Inconsistent interface material coordinates")
        self._layout, self._peak, self._reference = layout, peak, ref
        self._indices, self._geometry_data = pairs, geometry

    def response(self, positions):
        """Query trial forces and damage on CUDA without committing the step."""
        from enjade.solver.cohesion import Interface

        x = gpu.tensor(positions, dtype="float64")
        load = gpu.zeros_like(x)
        device = Interface(self)
        device.evaluate(self.law, x, load)
        return load.numpy(), device.peak.numpy()

    def _bind(self, system, undo=None):
        from enjade.solver.lifecycle import topology_view
        from enjade.model.fem_topology import mesh_region
        from enjade.solver.runtime import Simulation
        from enjade.solver.world import World

        if isinstance(system, World):
            w, rod = system, system.rod
        else:
            rod = None if isinstance(system, Simulation) else system
            sim = rod.simulation if rod is not None else system
            if sim is None or sim.device_run is not None:
                raise ValueError("Bind a host-stepped world with the bonded shell")
            w = rod.world if rod is not None else sim.world
        w._access.acquire()
        if self.bound is not w or self._bound_model is not w.model:
            region = mesh_region(w)
            span = w.model.material_slice("fem")
            storage = self._storage.copy() if undo is not None else {}
            self._remap(w, region, storage, undo)
            self._storage = storage
            self._size = span.stop - span.start
            self._previous = topology_view(storage, "previous", (self._size, 3))
            from enjade.solver.cohesion import Interface

            self.bound = w
            self._bound_model = w.model
            self._device = Interface(self, storage, undo)
        return w, rod


    def rebind(self, sim, *, undo=None):
        """Refresh interface quadrature after edits without taking a time step.

        Also done automatically by step and reset.
        """
        self._bind(sim, undo)

    def step(self, sim, external=0.0):
        """Advance a separately constructed solid with external interface loads."""
        from enjade.solver._schedule.materials import advance

        _, rod = self._bind(sim)
        owner = rod.simulation if rod is not None else sim
        if owner.bonds is self:
            raise RuntimeError("Use Simulation.set_forces and Simulation.step for a bound interface")
        advance(owner, rod=rod, bonds=self, external=external)

    def reset(self, sim):
        from enjade.solver._schedule.materials import reset

        _, rod = self._bind(sim)
        owner = rod.simulation if rod is not None else sim
        if owner.bonds is self:
            return owner.reset()
        reset(owner, rod=rod, bonds=self)
