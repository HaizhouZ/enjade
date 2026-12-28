"""Declarative scene configuration in SI units."""

from copy import deepcopy
from dataclasses import dataclass, field, fields
from os import PathLike
from typing import Callable, Mapping

import numpy as np
from numpy.typing import ArrayLike

from enjade.common import runtime as gpu
from enjade.model.materials import ShellMaterial, SolidMaterial
from enjade.model.mesh import concatenate, planes, tensor, translate
from enjade.model.scene import ContactSettings, Model


@dataclass(kw_only=True)
class URDFCfg:
    """Load an articulated robot from a URDF file."""

    path: str | PathLike[str]
    fixed_base: bool = True
    position: tuple[float, float, float] = (0, 0, 0)
    quaternion: tuple[float, float, float, float] = (1, 0, 0, 0)
    joint_positions: Mapping[str, float] | None = None
    packages: Mapping[str, str | PathLike[str]] | None = None
    stiffness: float = 1e5
    length_scale: float = 0.1
    analytic: bool = False
    self_collision: bool = True


@dataclass(kw_only=True)
class PlaneCfg:
    """Plane satisfying normal · x = offset in scene coordinates."""

    normal: tuple[float, float, float] = (0, 0, 1)
    offset: float = 0.0


@dataclass(kw_only=True)
class ClothGridCfg:
    """Flat square cloth mesh centered on the local origin."""

    size: float = 0.24
    vertices_per_side: int = 11


@dataclass(kw_only=True)
class TriangleMeshCfg:
    """A rest mesh with xyz vertices in metres and zero-based triangle indices."""

    vertices: ArrayLike | gpu.Tensor
    faces: ArrayLike | gpu.Tensor

    def __post_init__(self):
        self.vertices = (self.vertices.clone() if isinstance(self.vertices, gpu.Tensor)
                         else np.array(self.vertices, copy=True))
        self.faces = (self.faces.clone() if isinstance(self.faces, gpu.Tensor)
                      else np.array(self.faces, copy=True))


@dataclass(kw_only=True)
class ClothCfg:
    """A cloth asset with a material and a world-space translation.

    pin_where receives arrays x, y and z in mesh-local metres and returns
    one boolean per vertex. True holds the vertex at its initial position.
    """

    geometry: ClothGridCfg | TriangleMeshCfg = field(default_factory=ClothGridCfg)
    material: ShellMaterial = field(default_factory=ShellMaterial)
    position: tuple[float, float, float] = (0, 0, 0)
    pin_where: Callable[[np.ndarray, np.ndarray, np.ndarray], ArrayLike] | None = None
    omit_nonmanifold_hinges: bool = False
    #: Skip contact pairs entirely within prescribed deforming colliders.
    prescribed_collider: bool = False

    def _make_model(self, name):
        position = np.asarray(self.position, dtype=np.float32)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(f"{name}: position requires three finite coordinates")
        if isinstance(self.geometry, ClothGridCfg):
            from enjade.model.cloth import rectangular_cloth_mesh

            size = self.geometry.size
            vertices, faces = rectangular_cloth_mesh(
                (-size / 2, -size / 2, 0), n=self.geometry.vertices_per_side, size=size
            )
        elif isinstance(self.geometry, TriangleMeshCfg):
            vertices = tensor(self.geometry.vertices, gpu.float32)
            faces = self.geometry.faces
        else:
            raise TypeError(f"{name}: expected ClothGridCfg or TriangleMeshCfg")
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"{name}: vertices must have shape (N, 3)")
        pins = ()
        if self.pin_where is not None:
            mask = np.asarray(self.pin_where(*vertices.numpy().T))
            if mask.dtype != np.bool_ or mask.shape != (len(vertices),):
                raise ValueError("pin_where must return one boolean per vertex")
            pins = np.flatnonzero(mask)
            if not len(pins):
                raise ValueError(f"{name}: pin_where selected no vertices")
        if self.prescribed_collider and len(pins) != len(vertices):
            raise ValueError(f"{name}: a prescribed collider requires every vertex to be pinned")
        model = self.material.create_model(
            translate(vertices, position), faces, pinned_vertices=pins, name=name,
            omit_nonmanifold_hinges=self.omit_nonmanifold_hinges,
        )
        if self.prescribed_collider:
            model.data.particle_flags.fill_(2)
        return model


@dataclass(kw_only=True)
class SolidCfg:
    """Rest vertices in metres and zero-based tetrahedra in positive orientation."""

    vertices: ArrayLike | gpu.Tensor
    tets: ArrayLike | gpu.Tensor
    material: SolidMaterial = field(default_factory=SolidMaterial)

    def __post_init__(self):
        self.vertices = (self.vertices.clone() if isinstance(self.vertices, gpu.Tensor)
                         else np.array(self.vertices, copy=True))
        self.tets = (self.tets.clone() if isinstance(self.tets, gpu.Tensor)
                     else np.array(self.tets, copy=True))

    def _make_model(self, name):
        return self.material.create_model(self.vertices, self.tets, name=name)


@dataclass(kw_only=True)
class SceneCfg:
    """Configure one scene for Simulation, including named shells, solids and planes."""

    #: Optional articulated robot. Each scene supports one URDF.
    robot: URDFCfg | None = None
    #: Fixed contact planes keyed by scene name.
    planes: Mapping[str, PlaneCfg] = field(default_factory=dict)
    #: Cloth assets keyed by name for state and control lookups.
    cloth: Mapping[str, ClothCfg] = field(default_factory=dict)
    solids: Mapping[str, SolidCfg] = field(default_factory=dict)
    #: Contact settings shared by the entire scene.
    contact: ContactSettings = field(default_factory=ContactSettings)
    name: str = "world"

    def to_model(self) -> Model:
        """Compile an independent model for serialization or low-level geometry work."""
        if self.cloth.keys() & self.solids.keys():
            raise ValueError("Cloth and solid names must be distinct")
        objects = {**self.cloth, **self.solids}
        if not objects and self.robot is None:
            raise ValueError("Configure at least one cloth, solid or robot")
        for name in (*objects, *self.planes):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Object and plane names must be nonempty strings")
        overlap = objects.keys() & self.planes.keys()
        if overlap:
            raise ValueError(f"Duplicate scene names: {sorted(overlap)}")

        plane_rows = []
        for name, plane in self.planes.items():
            normal = np.asarray(plane.normal, dtype=np.float32)
            if (normal.shape != (3,) or not np.isfinite(normal).all()
                    or not np.isfinite(plane.offset)):
                raise ValueError(f"{name}: expected a finite offset and a nonzero normal")
            length = np.linalg.norm(normal)
            if not np.isfinite(length) or length <= 0:
                raise ValueError(f"{name}: plane normal must have nonzero finite length")
            plane_rows.append(np.r_[normal, plane.offset])
        scene_planes = planes(np.asarray(plane_rows, dtype=np.float32).reshape(-1, 4))
        contact = deepcopy(self.contact)
        robot = None
        if self.robot is not None:
            from enjade.model.robot import load_urdf

            options = {f.name: getattr(self.robot, f.name) for f in fields(self.robot)
                       if f.name != "path"}
            robot = load_urdf(self.robot.path, **options)
        if not objects:
            result = robot.to_model()
            result.planes, result.contact, result.name = scene_planes, contact, self.name
            result.validate()
            return result

        models = [cfg._make_model(name) for name, cfg in objects.items()]
        offsets = np.cumsum([0, *(len(model.rest) for model in models)])
        if len(models) == 1:
            result = models[0]
            result.planes, result.contact, result.name = scene_planes, contact, self.name
        else:
            result = Model(
                concatenate([m.rest for m in models]),
                Model.concatenate_data([m.data for m in models], offsets[:-1].tolist()),
                scene_planes,
                contact,
                self.name,
            )
        result._object_ranges = {
            name: (int(start), int(stop))
            for name, start, stop in zip(objects, offsets[:-1], offsets[1:], strict=True)
        }
        result.validate()
        return robot.to_model(result) if robot is not None else result
