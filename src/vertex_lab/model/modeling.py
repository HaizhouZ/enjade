"""MotoSim-style named shell materials, mesh assets and object bindings.

Build-time only: produces the existing Model for dual-state BSR+PCG.
Contact settings remain model-wide; this is not MotoSim API compatibility.
"""

import copy
from dataclasses import dataclass
from typing import TypedDict, Unpack

import numpy as np

from vertex_lab.common import runtime as gpu
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.model.scene import ContactSettings, Model


class ShellMaterialParameters(TypedDict, total=False):
    model: str
    young: float
    poisson: float
    thickness: float
    density: float
    membrane_damping_time: float
    bending_damping_time: float
    bending_modulus: float | None


@dataclass(frozen=True)
class _ShellObjectData:
    vertices: gpu.Tensor
    faces: gpu.Tensor
    material: ShellMaterial
    position: np.ndarray
    pinned: tuple[int, ...]


class SceneBuilder:
    """Declare SI shell geometry/materials separately, then compile one Model."""

    _materials: dict[str, ShellMaterial]
    _meshes: dict[str, tuple[gpu.Tensor, gpu.Tensor]]
    _objects: dict[str, _ShellObjectData]
    _planes: dict[str, np.ndarray]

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

    def add_shell_material(self, name: str, **parameters: Unpack[ShellMaterialParameters]):
        """Register physical shell parameters by name."""
        self._check_name(name, self._materials)
        self._materials[name] = ShellMaterial(**parameters)
        return self

    def add_mesh(self, name, vertices, faces):
        """Register a reusable stress-free 3D triangle mesh; copy caller arrays."""
        self._check_name(name, self._meshes)
        from vertex_lab.model.mesh import tensor

        self._meshes[name] = (
            tensor(vertices, "float32").clone(),
            ShellMaterial.triangle_indices(faces).clone(),
        )
        return self

    def add_shell_object(
        self, name, mesh, shell_material, *, position=(0, 0, 0), pinned_vertices=()
    ):
        """Bind an asset and material; position translates its rest geometry."""
        self._check_name(name, self._objects)
        if mesh not in self._meshes:
            raise ValueError(f"{name}: unknown mesh {mesh!r}")
        if shell_material not in self._materials:
            raise ValueError(f"{name}: unknown shell material {shell_material!r}")
        p = np.asarray(position, dtype=np.float32)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Expected finite xyz position")
        vertices, faces = self._meshes[mesh]
        self._objects[name] = _ShellObjectData(
            vertices,
            faces,
            self._materials[shell_material],
            p.copy(),
            tuple(pinned_vertices),
        )
        return self

    def add_plane(self, name, *, normal=(0, 0, 1), offset=0.0):
        """Register n·x=offset in metres; normalize both normal and offset."""
        self._check_name(name, self._planes)
        n = np.asarray(normal, dtype=np.float32)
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
        from vertex_lab.model.mesh import (
            concatenate,
            planes,
            translate,
        )

        models = []
        for object_name, obj in self._objects.items():
            models.append(
                obj.material.create_model(
                    translate(obj.vertices, obj.position),
                    obj.faces,
                    pinned_vertices=obj.pinned,
                    name=object_name,
                )
            )
        offsets = []
        offset = 0
        for model in models:
            offsets.append(offset)
            offset += len(model.rest)
        scene_planes = planes(
            np.asarray(list(self._planes.values()), np.float32).reshape(-1, 4)
        )
        scene_contact = (
            copy.deepcopy(contact) if contact is not None else ContactSettings()
        )
        if len(models) == 1:
            result = models[0]
            result.planes = scene_planes
            result.contact = scene_contact
            result.name = name
        else:
            result = Model(
                concatenate([m.rest for m in models]),
                Model.concatenate_data([m.data for m in models], offsets),
                scene_planes,
                scene_contact,
                name,
            )
        result.validate()
        return result
