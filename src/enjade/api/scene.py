"""Declarative scene configuration in SI units."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields
from os import PathLike
from typing import TYPE_CHECKING

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike

from enjade.api import _compile
from enjade.api.materials import Plasticity, ShellMaterial, SolidMaterial
from enjade.api.model import ContactSettings, Model
from enjade.backend import runtime as gpu
from enjade.core.contracts import matches
from enjade.core.layout.mesh import concatenate, planes, tensor, translate


@dataclass(kw_only=True)
class _RobotCfg:
    path: str | PathLike[str]
    fixed_base: bool = True
    position: tuple[float, float, float] = (0, 0, 0)
    quaternion: tuple[float, float, float, float] = (1, 0, 0, 0)
    joint_positions: Mapping[str, float] | None = None
    stiffness: float = 1e5
    analytic: bool = False
    self_collision: bool = True


@dataclass(kw_only=True)
class URDFCfg(_RobotCfg):
    """An articulated robot from URDF."""

    packages: Mapping[str, str | PathLike[str]] | None = None
    length_scale: float = 0.1


@dataclass(kw_only=True)
class MJCFCfg(_RobotCfg):
    """An articulated robot from MJCF with absolute joint coordinates."""


@dataclass(kw_only=True)
class MeshCfg:
    """FEM mesh with explicit per-vertex mass and element coefficients."""

    positions: ArrayLike
    triangles: ArrayLike = ()
    tets: ArrayLike = ()
    mass: ArrayLike = 0.001
    membrane: tuple[float, float, float] | None = None
    solid: tuple[float, float, float] = (1.0e5, 0.3, 0.0)
    bending: tuple[float, float] | None = None
    pinned: ArrayLike = ()
    collision_thickness: ArrayLike | None = None
    plasticity: Plasticity | None = None
    omit_nonmanifold_hinges: bool = False


@dataclass(kw_only=True)
class FiberRodCfg:
    """A rod represented by a three-vertex FEM cross-section."""

    centerline: ArrayLike
    material: RodMaterial
    pinned: tuple[int, ...] = ()
    plasticity: Plasticity | None = None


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
        self.vertices = (
            self.vertices.clone()
            if isinstance(self.vertices, gpu.Tensor)
            else np.array(self.vertices, copy=True)
        )
        self.faces = (
            self.faces.clone()
            if isinstance(self.faces, gpu.Tensor)
            else np.array(self.faces, copy=True)
        )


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
    pinned_vertices: ArrayLike = ()
    direction: ArrayLike | None = None
    scores: tuple[tuple[int, int, float], ...] = ()
    plasticity: Plasticity | None = None
    omit_nonmanifold_hinges: bool = False
    #: Skip contact pairs entirely within prescribed deforming colliders.
    prescribed_collider: bool = False


if TYPE_CHECKING:
    from enjade.api.fiberic_fem import RodMaterial
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.cosserat import CosseratMaterial
    from enjade.core.layout.joints import JointModel
    from enjade.domains.fluid.stflip import STFLIPSettings
    from enjade.execution.settings import SimulationCfg


@dataclass(kw_only=True)
class RodCfg:
    centerline: ArrayLike
    material: CosseratMaterial | None = None
    pinned: tuple[int, ...] = ()
    frames: ArrayLike | None = None

    def compile_strand(self):
        from enjade.core.layout.cosserat import CosseratRod

        return CosseratRod(
            self.centerline,
            material=self.material,
            pinned=self.pinned,
            frames=self.frames,
        )


from enjade.domains.mpm.particles import MPMCfg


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
    pinned_vertices: ArrayLike = ()
    plasticity: Plasticity | None = None

    def __post_init__(self):
        self.vertices = (
            self.vertices.clone()
            if isinstance(self.vertices, gpu.Tensor)
            else np.array(self.vertices, copy=True)
        )
        self.tets = (
            self.tets.clone()
            if isinstance(self.tets, gpu.Tensor)
            else np.array(self.tets, copy=True)
        )


def _compile_fem(cfg: MeshCfg | ClothCfg | FiberRodCfg | SolidCfg, name: str) -> Model:
    if isinstance(cfg, MeshCfg):
        inputs = {f.name: getattr(cfg, f.name) for f in fields(MeshCfg)}
        for key in ("mass", "collision_thickness"):
            if isinstance(inputs[key], gpu.Tensor):
                inputs[key] = inputs[key].clone()
        return _compile.mesh(name=name, **inputs)
    if isinstance(cfg, FiberRodCfg):
        return _compile.fiber_rod(
            cfg.material,
            cfg.centerline,
            pinned=cfg.pinned,
            plasticity=cfg.plasticity,
            name=name,
        )
    if isinstance(cfg, ClothCfg):
        position = np.asarray(cfg.position, dtype=np.float32)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(f"{name}: position requires three finite coordinates")
        if isinstance(cfg.geometry, ClothGridCfg):
            from enjade.domains.fem.cloth import rectangular_cloth_mesh

            size = cfg.geometry.size
            vertices, faces = rectangular_cloth_mesh(
                (-size / 2, -size / 2, 0), n=cfg.geometry.vertices_per_side, size=size
            )
        else:
            if not matches(cfg.geometry, TriangleMeshCfg):
                raise TypeError(f"{name}: expected ClothGridCfg or TriangleMeshCfg")
            vertices = tensor(cfg.geometry.vertices, gpu.float32)
            faces = cfg.geometry.faces
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"{name}: vertices must have shape (N, 3)")
        pins = cfg.pinned_vertices
        if cfg.pin_where is not None:
            if (
                len(pins) if isinstance(pins, gpu.Tensor) else np.asarray(pins).size
            ) > 0:
                raise ValueError("Choose pin_where or pinned_vertices")
            with allow_host_comm(
                reason="Evaluate user pin mask on the rest positions before upload"
            ):
                mask = np.asarray(cfg.pin_where(*vertices.numpy().T))
            if mask.dtype != np.bool_ or mask.shape != (len(vertices),):
                raise ValueError("pin_where must return one boolean per vertex")
            pins = np.flatnonzero(mask)
            if not len(pins):
                raise ValueError(f"{name}: pin_where selected no vertices")
        if cfg.prescribed_collider and len(np.unique(pins)) != len(vertices):
            raise ValueError(
                f"{name}: a prescribed collider requires every vertex to be pinned"
            )
        model = _compile.shell(
            cfg.material,
            translate(vertices, position),
            faces,
            pinned_vertices=pins,
            name=name,
            omit_nonmanifold_hinges=cfg.omit_nonmanifold_hinges,
            plasticity=cfg.plasticity,
            direction=cfg.direction,
            scores=cfg.scores,
        )
        if cfg.prescribed_collider:
            assert isinstance(model.data.particle_flags, gpu.Tensor)
            model.data.particle_flags.fill_(2)
        return model
    model = _compile.solid(
        cfg.material,
        cfg.vertices,
        cfg.tets,
        name=name,
        pinned_vertices=cfg.pinned_vertices,
    )
    model.plasticity = cfg.plasticity
    return model


@dataclass(kw_only=True)
class SceneCfg:
    """Declare a scene in SI units. Pass it to Simulation or call to_model().

    Each name identifies one object. Use cloth and solids for named FEM meshes,
    or fem for a single mesh named "fem". Supply material configurations only.
    """

    #: Optional articulated robot. Each scene supports one URDF or MJCF robot.
    robot: URDFCfg | MJCFCfg | None = None
    #: Fixed contact planes keyed by scene name.
    planes: Mapping[str, PlaneCfg] = field(default_factory=dict[str, PlaneCfg])
    #: Cloth assets keyed by name for state and control lookups.
    cloth: Mapping[str, ClothCfg] = field(default_factory=dict[str, ClothCfg])
    solids: Mapping[str, SolidCfg] = field(default_factory=dict[str, SolidCfg])
    fem: MeshCfg | ClothCfg | SolidCfg | FiberRodCfg | None = None
    rods: Mapping[str, RodCfg] = field(default_factory=dict[str, RodCfg])
    mpm: Mapping[str, MPMCfg] = field(default_factory=dict[str, MPMCfg])
    fluids: Mapping[str, STFLIPCfg] = field(default_factory=dict[str, STFLIPCfg])
    obstacles: tuple[BodyModel, ...] = ()
    joints: tuple[JointModel, ...] = ()
    #: Contact settings shared by the entire scene.
    contact: ContactSettings = field(default_factory=ContactSettings)
    name: str = "world"

    def to_model(self, cfg: SimulationCfg | None = None) -> Model:
        """Compile shared inputs. Each World binds its own live material state."""
        from enjade.core.layout.body_model import BodyModel
        from enjade.core.layout.joints import JointModel

        names: list[object] = []
        for group, kind in (
            ("cloth", ClothCfg),
            ("solids", SolidCfg),
            ("planes", PlaneCfg),
            ("rods", RodCfg),
            ("mpm", MPMCfg),
            ("fluids", STFLIPCfg),
        ):
            for key, value in getattr(self, group).items():
                if not isinstance(value, kind):
                    raise TypeError(f"{group}[{key!r}] requires {kind.__name__}")
                names.append(key)
        if self.robot is not None and not matches(self.robot, (URDFCfg, MJCFCfg)):
            raise TypeError("robot requires URDFCfg or MJCFCfg")
        if self.fem is not None and not matches(
            self.fem, (MeshCfg, ClothCfg, SolidCfg, FiberRodCfg)
        ):
            raise TypeError("fem requires MeshCfg, ClothCfg, SolidCfg or FiberRodCfg")
        if any(not matches(b, BodyModel) for b in self.obstacles):
            raise TypeError("obstacles requires BodyModel entries")
        if any(not matches(j, JointModel) for j in self.joints):
            raise TypeError("joints requires JointModel entries")
        if self.fem is not None:
            names.append("fem")
        if any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("Scene names must be nonempty strings")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate scene names are not allowed")
        if self.fem is not None and (self.cloth or self.solids):
            raise ValueError("Use fem or named cloth and solids")
        if self.joints and not self.obstacles:
            raise ValueError("Provide obstacles for the joints")
        if self.robot and (self.rods or self.obstacles):
            raise ValueError("Use explicit obstacles and joints with rods")

        # One normalized, owned set of boundary inputs for every domain.
        scene_planes = planes(self._plane_rows())
        contact = deepcopy(self.contact)
        mesh = None
        if self.fem is not None or self.cloth or self.solids or self.robot:
            mesh = self._mesh_model(scene_planes, contact)
        if mesh is None and not (
            self.rods or self.mpm or self.fluids or self.obstacles
        ):
            raise ValueError("Configure at least one scene object")
        from enjade.execution.settings import SimulationCfg

        fluid = next(iter(self.fluids.values()), None)
        if fluid is not None:
            flows = list(self.fluids.values())
            if any(f.settings != fluid.settings for f in flows):
                raise ValueError("Fluid objects must share ST-FLIP settings")
            positions = [gpu.host_array(f.positions) for f in flows]
            velocities: list[np.ndarray | None] = []
            for f, x in zip(flows, positions, strict=True):
                v = None if f.velocities is None else gpu.host_array(f.velocities)
                if (
                    x.ndim != 2
                    or not len(x)
                    or x.shape[1] != 3
                    or (v is not None and x.shape != v.shape)
                ):
                    raise ValueError(
                        "Expected matching nonempty fluid positions and velocities"
                    )
                velocities.append(v)
            velocity = None
            if any(v is not None for v in velocities):
                velocity = np.concatenate(
                    [
                        np.zeros_like(x) if v is None else v
                        for x, v in zip(positions, velocities, strict=True)
                    ]
                )
            fluid = STFLIPCfg(
                settings=fluid.settings,
                positions=np.concatenate(positions),
                velocities=velocity,
            )
        explicit = cfg is not None
        if cfg is None:
            cfg = (
                SimulationCfg()
                if fluid is None
                else SimulationCfg(dt=fluid.settings.dt, gravity=fluid.settings.gravity)
            )
        settings = next(
            (s.settings for s in self.mpm.values() if s.settings is not None), None
        )
        if (
            settings is not None
            and explicit
            and (
                cfg.dt != settings.dt
                or (
                    cfg.gravity is not None
                    and not np.allclose(
                        cfg.gravity, settings.gravity, rtol=0, atol=1e-9
                    )
                )
            )
        ):
            raise ValueError("Simulation and MPM must use the same dt and gravity")
        rods = tuple(r.compile_strand() for r in self.rods.values())
        particles = _compile.shared_mpm(self.mpm, cfg, settings) if self.mpm else None
        if rods:
            from enjade.api.rod import compile_rod
            from enjade.domains.fem.rod import RodState

            settings = particles.settings if particles else cfg
            mesh = RodState(
                rods,
                settings.dt,
                contact=True,
                mesh=mesh,
                mesh_gravity=settings.gravity,
                mpm=particles,
                obstacles=self.obstacles,
                joints=self.joints,
                _builder=compile_rod,
                _compile=True,
                _planes=scene_planes,
                _contact=contact,
            ).model
            assert isinstance(mesh, Model)
            mesh.strands = rods
        elif mesh is None:
            mesh = _compile.mesh(
                [],
                bodies=self.obstacles,
                joints=self.joints or None,
                fluid=fluid,
                mpm=particles,
                contact=contact,
                planes=scene_planes,
            )
        else:
            if self.obstacles:
                mesh = _compile.attach_bodies(mesh, self.obstacles, joints=self.joints)
            if particles:
                _compile.attach_mpm(mesh, particles)
        mesh.name = self.name
        mesh.fluid = fluid
        mesh.assets = dict.fromkeys(mesh.object_ranges, "fem")
        mesh.sample_ranges = {}
        for kind, group in (
            ("rod", self.rods),
            ("mpm", self.mpm),
            ("fluid", self.fluids),
        ):
            start = 0
            for key, obj in group.items():
                values = obj.centerline if isinstance(obj, RodCfg) else obj.positions
                stop = start + (
                    len(values)
                    if isinstance(values, gpu.Tensor)
                    else len(np.asarray(values))
                )
                mesh.assets[key] = kind
                mesh.sample_ranges[key] = (start, stop)
                start = stop
        return mesh

    def _mesh_model(self, scene_planes: gpu.Tensor, contact: ContactSettings):
        objects = (
            {"fem": self.fem} if self.fem is not None else {**self.cloth, **self.solids}
        )
        robot = None
        if self.robot is not None:
            from enjade.api.robot import load_mjcf, load_urdf

            options = {
                f.name: getattr(self.robot, f.name)
                for f in fields(self.robot)
                if f.name != "path"
            }
            loader = load_mjcf if isinstance(self.robot, MJCFCfg) else load_urdf
            robot = loader(self.robot.path, **options)
        if not objects:
            assert robot is not None
            result = _compile.robot(robot)
            result.planes, result.contact, result.name = (
                scene_planes,
                contact,
                self.name,
            )
            result.validate()
            return result

        models = [_compile_fem(cfg, name) for name, cfg in objects.items()]
        offsets = np.cumsum([0, *(len(model.rest) for model in models)])
        if len(models) == 1:
            result = models[0]
            result.planes, result.contact, result.name = (
                scene_planes,
                contact,
                self.name,
            )
        else:
            law = models[0].plasticity
            if any(m.plasticity != law for m in models[1:]):
                raise ValueError("FEM objects must share the same plasticity settings")
            with allow_host_comm(reason="Combine host mesh offsets before upload"):
                result = _compile.from_data(
                    concatenate([m.rest for m in models]),
                    _compile.concatenate_data(
                        [m.data for m in models], offsets[:-1].tolist()
                    ),
                    scene_planes,
                    contact,
                    self.name,
                )
            result.plasticity = law
        result.object_ranges = {
            name: (int(start), int(stop))
            for name, start, stop in zip(
                objects, offsets[:-1], offsets[1:], strict=True
            )
        }
        result.validate()
        return _compile.robot(robot, result) if robot is not None else result

    def _plane_rows(self):
        plane_rows: list[np.ndarray] = []
        for name, plane in self.planes.items():
            normal = np.asarray(plane.normal, dtype=np.float32)
            if (
                normal.shape != (3,)
                or not np.isfinite(normal).all()
                or not np.isfinite(plane.offset)
            ):
                raise ValueError(
                    f"{name}: expected a finite offset and a nonzero normal"
                )
            length = np.linalg.norm(normal)
            if not np.isfinite(length) or length <= 0:
                raise ValueError(
                    f"{name}: plane normal must have nonzero finite length"
                )
            plane_rows.append(np.r_[normal, plane.offset])
        return np.asarray(plane_rows, dtype=np.float32).reshape(-1, 4)
