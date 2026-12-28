"""Declarative scene configuration in SI units."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields
from os import PathLike
from typing import TYPE_CHECKING, Callable, Mapping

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


if TYPE_CHECKING:
    from .cosserat import CosseratMaterial, CosseratRod
    from .particles import MPMAlgo, MPMMaterial, MPMSettings
    from .cohesion import BondedSheets
    from enjade.solver.stflip import STFLIPSettings


@dataclass(kw_only=True)
class RodCfg:
    centerline: ArrayLike
    material: CosseratMaterial | None = None
    pinned: tuple[int, ...] = ()
    frames: ArrayLike | None = None

    def build(self):
        from .cosserat import CosseratRod

        return CosseratRod(self.centerline, material=self.material, pinned=self.pinned, frames=self.frames)


@dataclass(kw_only=True)
class MPMCfg:
    positions: ArrayLike
    rest_volumes: ArrayLike
    velocities: ArrayLike | None = None
    material: MPMMaterial | None = None
    settings: MPMSettings | None = None
    fragments: ArrayLike | None = None
    surface: TriangleMeshCfg | None = None

    def build(self, cfg):
        from .particles import MPMAlgo, MPMSettings

        settings = self.settings or MPMSettings(
            dt=cfg.dt, sweeps=cfg.sweeps,
            gravity=(0, 0, -9.81) if cfg.gravity is None else tuple(cfg.gravity),
        )
        return MPMAlgo(self.positions, self.rest_volumes, self.velocities,
                       material=self.material, settings=settings, fragments=self.fragments)


@dataclass(kw_only=True)
class STFLIPCfg:
    positions: ArrayLike
    settings: STFLIPSettings
    velocities: ArrayLike | None = None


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
    fem: Model | BondedSheets | None = None
    rods: Mapping[str, RodCfg | CosseratRod] = field(default_factory=dict)
    mpm: Mapping[str, MPMCfg | MPMAlgo] = field(default_factory=dict)
    fluids: Mapping[str, STFLIPCfg] = field(default_factory=dict)
    obstacles: tuple = ()
    joints: tuple = ()
    #: Contact settings shared by the entire scene.
    contact: ContactSettings = field(default_factory=ContactSettings)
    name: str = "world"

    @property
    def _has_materials(self):
        return bool(self.rods or self.mpm or self.fluids or self.fem is not None or self.obstacles or self.joints)

    def to_model(self, cfg=None) -> Model:
        """Compile shared inputs. Each World binds its own live material state."""
        names = [*self.cloth, *self.solids, *self.planes, *self.rods, *self.mpm, *self.fluids]
        if self.fem is not None:
            names.append("fem")
        if any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("Scene names must be nonempty strings")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate scene names are not allowed")
        if not self._has_materials:
            return self._mesh_model()
        from enjade.solver.settings import SimulationCfg

        fluid = next(iter(self.fluids.values()), None)
        if fluid is not None and len(self.fluids) > 1:
            flows = list(self.fluids.values())
            if any(f.settings != fluid.settings for f in flows):
                raise ValueError("Fluid objects must share ST-FLIP settings")
            positions = [gpu.host_array(f.positions) for f in flows]
            velocities = [gpu.host_array(f.velocities) if f.velocities is not None else np.zeros_like(x)
                          for f, x in zip(flows, positions, strict=True)]
            for x, v in zip(positions, velocities, strict=True):
                if x.ndim != 2 or not len(x) or x.shape[1] != 3 or x.shape != v.shape:
                    raise ValueError("Expected matching nonempty fluid positions and velocities")
            fluid = STFLIPCfg(settings=fluid.settings, positions=np.concatenate(positions),
                              velocities=np.concatenate(velocities))
        explicit = cfg is not None
        if cfg is None:
            cfg = (SimulationCfg() if fluid is None else
                   SimulationCfg(dt=fluid.settings.dt, gravity=fluid.settings.gravity))
        settings = next((s.settings for s in self.mpm.values() if s.settings is not None), None)
        if settings is not None and explicit and (cfg.dt != settings.dt or (
                cfg.gravity is not None and not np.allclose(cfg.gravity, settings.gravity, rtol=0, atol=1e-9))):
            raise ValueError("Simulation and MPM must use the same dt and gravity")
        mesh, bonds, rods, particles = self._materials(cfg, settings)
        if rods:
            from enjade.solver.rod import RodState

            settings = particles[0].settings if particles else cfg
            mesh = RodState(
                rods, settings.dt, contact=True, mesh=mesh, mesh_gravity=settings.gravity,
                mpm_skin=particles, obstacles=self.obstacles, joints=self.joints,
                _compile=True, _planes=self._plane_rows(), _contact=self.contact,
            )._model
            mesh.strands = rods
            mesh.strand_names = tuple(self.rods)
        if mesh is None:
            mesh = Model.mesh([], fluid=fluid, name=self.name)
        mesh.fluid = fluid
        mesh.sample_ranges = {}
        for group in (self.fluids, self.mpm):
            start = 0
            for key, obj in group.items():
                samples = obj.positions if isinstance(obj, (MPMCfg, STFLIPCfg)) else obj.x
                stop = start + len(samples)
                mesh.sample_ranges[key] = (start, stop)
                start = stop
        mesh.bonded = bonds
        mesh.assets = {name: kind for kind, group in (
            ("fem", self.cloth), ("fem", self.solids), ("rod", self.rods),
            ("mpm", self.mpm), ("fluid", self.fluids)
        ) for name in group}
        if self.fem is not None:
            mesh.assets["fem"] = "fem"
        return mesh

    def _mesh_model(self):
        objects = {**self.cloth, **self.solids}
        if not objects and self.robot is None:
            raise ValueError("Configure at least one cloth, solid or robot")
        scene_planes = planes(self._plane_rows())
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

    def _plane_rows(self):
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
        return np.asarray(plane_rows, dtype=np.float32).reshape(-1, 4)

    def _shared_mpm(self, cfg, settings):
        from .particles import MPMAlgo, MPMMaterial, MPMSettings

        specs = list(self.mpm.values())
        settings = settings or MPMSettings(dt=cfg.dt, sweeps=cfg.sweeps,
                                         gravity=cfg.gravity if cfg.gravity is not None else (0, 0, -9.81))
        positions, velocities, volumes, labels, regions = [], [], [], [], []
        points, faces, offset = [], [], 0
        exposed, skin_fields, skin_ranges = [], [], []
        first = 0
        for obj in specs:
            if obj.settings is not None and obj.settings != settings:
                raise ValueError("MPM objects must share grid and integration settings")
            segments = None
            if isinstance(obj, MPMAlgo):
                segments = obj.regions
                if obj.attached:
                    raise ValueError("Cannot merge a live MPM state")
                obj = MPMCfg(positions=obj.x.numpy(), velocities=obj.v.numpy(),
                             rest_volumes=obj.volume.numpy(), material=obj.material,
                             fragments=None if obj.labels is None else obj.labels.numpy())
            x = gpu.host_array(obj.positions)
            if x.ndim != 2 or x.shape[1] != 3 or not len(x):
                raise ValueError("Expected nonempty MPM positions")
            n = len(x)
            positions.append(x)
            v = np.zeros_like(x) if obj.velocities is None else gpu.host_array(obj.velocities)
            if v.shape != x.shape:
                raise ValueError("Expected one velocity per particle")
            velocities.append(v)
            volumes.append(np.broadcast_to(gpu.host_array(obj.rest_volumes), (n,)))
            ids = np.zeros(n, np.int32) if obj.fragments is None else gpu.host_array(obj.fragments)
            if ids.shape != (n,) or ids.dtype.kind not in "iu" or ids.min() < 0:
                raise ValueError("Expected one nonnegative integer field per particle")
            labels.append(ids)
            for count, law in segments or [(n, obj.material or MPMMaterial())]:
                if regions and regions[-1][1] == law:
                    count += regions.pop()[0]
                regions.append((count, law))
            if obj.surface is not None:
                if np.any(ids != ids[0]):
                    raise ValueError("Provide one named closed MPM surface per velocity field")
                skin_ranges.append((first, first + n, len(obj.surface.vertices)))
                skin_fields.append(np.full(len(obj.surface.vertices), ids[0]))
                points.append(gpu.host_array(obj.surface.vertices))
                tri = gpu.host_array(obj.surface.faces)
                if (tri.ndim != 2 or tri.shape[1] != 3 or not len(tri) or tri.dtype.kind not in "iu"
                        or tri.min() < 0 or tri.max() >= len(obj.surface.vertices)):
                    raise ValueError("Invalid MPM surface indices")
                faces.append(tri + offset)
                offset += len(obj.surface.vertices)
            else:
                exposed.append((first, first + n))
            first += n
        positions_all = np.concatenate(positions)
        fields = np.concatenate(labels)
        particles = MPMAlgo(positions_all, np.concatenate(volumes),
                            np.concatenate(velocities), settings=settings, regions=regions,
                            material=regions[0][1], fragments=fields)
        if points:
            particles.skin_ranges = tuple(skin_ranges)
            if exposed:
                ids = np.concatenate([np.arange(i, j, dtype=np.int32) for i, j in exposed])
                particles.point_ids = ids
                points.insert(0, positions_all[ids])
                skin_fields.insert(0, fields[ids])
                offset = len(ids)
            else:
                offset = 0
            if particles.fields > 1:
                owners = np.searchsorted(np.unique(fields), np.concatenate(skin_fields))
                particles.skin_labels = gpu.tensor(owners, dtype=gpu.int32)
            return particles, np.concatenate(points), np.concatenate(faces) + offset
        return particles, None, None

    def _materials(self, cfg, grid_settings):
        """Build independent scene inputs before attaching any particle buffers."""
        from .cohesion import BondedSheets

        if self.fem is not None and (self.cloth or self.solids or self.robot):
            raise ValueError("Use fem or the cloth/solid/robot scene builder")
        if self.joints and not self.obstacles:
            raise ValueError("Provide obstacles for the joints")
        if self.robot and (self.rods or self.obstacles):
            raise ValueError("Use explicit obstacles and joints with rods")
        bonds = self.fem if isinstance(self.fem, BondedSheets) else None
        if bonds is not None and self.fluids:
            settings = next(iter(self.fluids.values())).settings
            if not settings.dynamic_topology:
                raise ValueError("Bonded interfaces require dynamic_topology")
        mesh = bonds.model if bonds is not None else self.fem
        if mesh is not None:
            if mesh.mpm is not None or mesh.length_unit != "m":
                raise ValueError("Supply an SI FEM model without MPM")
            if mesh.surface_pairs is not None and bonds is None:
                raise ValueError("Pass BondedSheets directly to retain the interface law")
            if self.planes and len(mesh.planes):
                raise ValueError("Use scene planes or FEM planes")
            mesh = mesh.clone()
        if self.cloth or self.solids or self.robot:
            mesh = self._mesh_model()
        elif self.planes and mesh is not None:
            mesh.planes = planes(self._plane_rows())
        rods = tuple(r.build() if isinstance(r, RodCfg) else r for r in self.rods.values())
        spec = next(iter(self.mpm.values()), None)
        particles = None
        if len(self.mpm) > 1:
            particles = self._shared_mpm(cfg, grid_settings)
        elif spec is not None:
            surface = spec.surface if isinstance(spec, MPMCfg) else None
            m = spec.build(cfg) if isinstance(spec, MPMCfg) else spec
            particles = (m, None, None) if surface is None else (m, surface.vertices, surface.faces)
        if not rods:
            if mesh is None and (particles or self.obstacles):
                m, points, faces = particles or (None, None, None)
                mesh = Model.mesh([], bodies=self.obstacles, joints=self.joints or None,
                                  contact=deepcopy(self.contact), planes=self._plane_rows(),
                                  mpm=m, mpm_surface_vertices=points, mpm_surface_triangles=faces)
            elif mesh is not None:
                if self.obstacles:
                    mesh = mesh.with_bodies(self.obstacles, joints=self.joints)
                if particles:
                    mesh.add_mpm(*particles)
            elif self.planes:
                mesh = Model.mesh([], fluid=next(iter(self.fluids.values())), planes=self._plane_rows(), name=self.name)
        return mesh, bonds, rods, particles
