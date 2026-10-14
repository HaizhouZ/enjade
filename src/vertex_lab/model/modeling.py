"""MotoSim-style named shell materials, mesh assets and object bindings.

Build-time only: produces the existing Model for dual-state BSR+PCG.
Contact settings remain model-wide; this is not MotoSim API compatibility.
"""

import copy
from dataclasses import dataclass

import numpy as np

from vertex_lab.model.materials import ShellMaterial
from vertex_lab.model.model import ContactSettings, Model


@dataclass(frozen=True)
class _ShellObject:
    mesh: str
    material: str
    position: np.ndarray
    pinned: tuple


class SceneBuilder:
    """Declare SI shell geometry/materials separately, then compile one Model."""

    def __init__(self):
        self._materials = {}
        self._meshes = {}
        self._objects = {}
        self._planes = {}

    @staticmethod
    def _check_name(name, namespace):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A nonempty string name is required")
        if name in namespace:
            raise ValueError(f"Duplicate name: {name}")

    def add_shell_material(
        self,
        name: str,
        *,
        model: str = "stable_neo_hookean",
        young: float = 1e5,
        poisson: float = 0.3,
        thickness: float = 1e-3,
        density: float = 1e3,
        membrane_damping_time: float = 0.0,
        bending_damping_time: float = 0.0,
        bending_modulus: float | None = None,
    ):
        """Register physical SI inputs; density is kg/m³, damping times are s."""
        self._check_name(name, self._materials)
        self._materials[name] = ShellMaterial(
            model=model,
            young=young,
            poisson=poisson,
            thickness=thickness,
            density=density,
            membrane_damping_time=membrane_damping_time,
            bending_damping_time=bending_damping_time,
            bending_modulus=bending_modulus,
        )
        return self

    def add_mesh(self, name, vertices, faces):
        """Register a reusable stress-free 3D triangle mesh; copy caller arrays."""
        self._check_name(name, self._meshes)
        from vertex_lab.model.preparation import tensor
        from vertex_lab.common import runtime as gpu

        index_dtype = (
            np.dtype(faces.dtype)
            if isinstance(faces, gpu.Tensor)
            else np.asarray(faces).dtype
        )
        if index_dtype.kind not in "iu":
            raise ValueError("Triangle indices must be integers")
        self._meshes[name] = (
            tensor(vertices, "float64").clone(),
            tensor(faces, "int32").clone(),
        )
        return self

    def add_shell_object(
        self, name, mesh, shell_material, *, position=(0, 0, 0), pinned_vertices=()
    ):
        """Bind an asset and material; position translates its rest geometry."""
        self._check_name(name, self._objects)
        p = np.asarray(position, dtype=np.float64)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Expected finite xyz position")
        self._objects[name] = _ShellObject(
            mesh, shell_material, p.copy(), tuple(pinned_vertices)
        )
        return self

    def add_plane(self, name, *, normal=(0, 0, 1), offset=0.0):
        """Register n·x=offset in metres; normalize both normal and offset."""
        self._check_name(name, self._planes)
        n = np.asarray(normal, dtype=np.float64)
        if n.shape != (3,) or not np.isfinite(n).all() or not np.isfinite(offset):
            raise ValueError("Expected finite plane normal and offset")
        length = np.linalg.norm(n)
        if length <= 0 or not np.isfinite(length):
            raise ValueError("Plane normal must have nonzero finite length")
        self._planes[name] = np.r_[n, offset]
        return self

    def build(self, *, contact=None, name="world"):
        """Compile shell objects in declaration order into an independent Model.

        Geometry/material conversion happens here, never during simulation.
        Attach rigid bodies/robots with Model.with_bodies or robot.to_model.
        """
        if not self._objects:
            raise ValueError("Declare at least one shell object before build")
        from vertex_lab.model.preparation import (
            concatenate,
            offset_indices,
            translate,
            planes,
        )

        models = []
        for object_name, obj in self._objects.items():
            if obj.mesh not in self._meshes:
                raise ValueError(f"{object_name}: unknown mesh {obj.mesh!r}")
            if obj.material not in self._materials:
                raise ValueError(
                    f"{object_name}: unknown shell material {obj.material!r}"
                )
            q, tri = self._meshes[obj.mesh]
            models.append(
                self._materials[obj.material].create_model(
                    translate(q, obj.position),
                    tri,
                    pinned_vertices=obj.pinned,
                    name=object_name,
                )
            )
        offset = 0
        for model in models:
            for key in ("tri_indices", "tet_indices", "edge_indices"):
                indices = model.data[key]
                model.data[key] = offset_indices(indices, offset)
            offset += len(model.rest)
        result = Model(
            concatenate([m.rest for m in models]),
            {k: concatenate([m.data[k] for m in models]) for k in models[0].data},
            planes(np.asarray(list(self._planes.values()), np.float64).reshape(-1, 4)),
            copy.deepcopy(contact) if contact is not None else ContactSettings(),
            name,
        )
        result.validate()
        return result
