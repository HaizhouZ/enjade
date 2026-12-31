"""Scene construction and per-world material ownership; no Newton/Warp dependency."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from os import PathLike
from typing import IO, TYPE_CHECKING, Literal, TypedDict, TypeVar

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike, DTypeLike, NDArray

from enjade.backend.aot.dispatch import core_kernels
from enjade.backend.runtime import Tensor, host_array
from enjade.core.contracts import setting_value
from enjade.core.layout.body_model import BodyModel
from enjade.core.layout.joints import JointModel
from enjade.core.layout.mesh import MeshGeometryData
from enjade.core.state import Lifetime

if TYPE_CHECKING:
    from enjade.api.materials import Plasticity
    from enjade.api.scene import STFLIPCfg
    from enjade.core.layout.cosserat import CosseratRod
    from enjade.domains.mpm.particles import MPMAlgo


class _ParticleArchive(TypedDict):
    settings: dict[str, object]
    regions: list[tuple[int, str, dict[str, object]]]
    surface: int
    field_sizes: Sequence[int]
    grid_nodes: int
    particles: bool


class _MaterialArchive(TypedDict, total=False):
    assets: dict[str, str] | None
    samples: dict[str, Sequence[int]] | None
    fluid: dict[str, object]
    mpm: _ParticleArchive
    rod: list[dict[str, object]]
    sides: int
    fem_vertices: int


def _restore_settings[T](factory: Callable[..., T], fields: dict[str, object]) -> T:
    """Decode JSON through the same settings constructor and validation as SceneCfg."""
    return factory(**fields)


def array(
    x: Tensor | ArrayLike, width: int, dtype: DTypeLike = np.float32
) -> Tensor | np.ndarray:
    from enjade.backend import runtime as gpu
    from enjade.core.layout.mesh import tensor

    if isinstance(x, gpu.Tensor):
        return tensor(x, np.dtype(dtype).name).view(-1, width).clone()
    return np.asarray(x, dtype=dtype).reshape(-1, width).copy()


def validate_shell_thickness(
    triangles: Tensor | np.ndarray,
    tets: Tensor | np.ndarray,
    thickness: Tensor | ArrayLike,
    vertices: int,
    error: Tensor,
    require_positive: bool,
    compute_max: bool = False,
) -> None:
    from enjade.backend import runtime as gpu
    from enjade.core.layout.mesh import tensor

    if not len(triangles) and not compute_max:
        return
    triangles = tensor(triangles, gpu.int32)
    tets = tensor(tets, gpu.int32)
    if not isinstance(thickness, Tensor):
        source = np.asarray(thickness)
        if source.dtype.name not in {"float32", "float64", "int32", "int64"}:
            source = source.astype(np.float64)
        thickness = tensor(source)
    membership = gpu.zeros(
        vertices if len(tets) and len(triangles) else 0, dtype=gpu.int32
    )
    kernels = core_kernels().layout.mesh_init.kernel
    stream = gpu.current_stream().native_handle
    if len(tets) and len(triangles):
        kernels.mark_tet_vertices(tets.as_cute(1), membership.as_cute(0), stream)
    match str(thickness.dtype):
        case "float32":
            validate = kernels.validate_shell_float32
        case "float64":
            validate = kernels.validate_shell_float64
        case "int32":
            validate = kernels.validate_shell_int32
        case "int64":
            validate = kernels.validate_shell_int64
        case _:
            raise TypeError(f"Invalid thickness dtype {thickness.dtype}")
    validate(
        triangles.as_cute(1),
        len(tets),
        membership.as_cute(0),
        thickness.as_cute(0),
        error.as_cute(0),
        int(require_positive),
        int(compute_max),
        stream,
    )


def contact_capacity(dofs: int, minimum: int, multiplier: int) -> int:
    return 1 << (max(minimum, multiplier * dofs) - 1).bit_length()


CONTACT_FORMS = {"minmap": 1, "fb": 2}


@dataclass
class ContactSettings:
    #: Mesh contact radius in model length units.
    radius: float = 0.0005
    #: None targets 1 mm including thickness. Explicit margins are surface distances.
    margin: float | None = None
    #: Coulomb friction coefficient for mesh contacts.
    friction: float = 0.5
    damping: float = 0.0
    alpha: float = 0.95
    gamma: float = 0.99
    rest_exclusion: float = 0.0
    #: Contact storage capacity. Zero selects automatic sizing.
    capacity: int = 0
    #: Enable self-contact candidate generation.
    self_contact: bool = True
    #: Enable displacement truncation for rigid bodies.
    rigid_dat: bool = True
    # Negative values inherit the self-contact setting; native scene exports supply all four.
    plane_radius: float = -1.0
    plane_margin: float = -1.0
    #: Ground friction coefficient. Negative values inherit friction.
    plane_friction: float = -1.0
    plane_damping: float = -1.0
    plane_frozen: bool = False
    dat_epsilon: float = 1e-6
    dat_gamma: float = 0.9
    # Inward joint-DAT row offset in metres, scaled to the scene length unit.
    dat_bound_push: float = 8e-7
    swept_prediction: bool = True
    #: Reference patch area in squared model units. Zero disables shell area weighting.
    reference_area: float = 0.0
    force_decay: bool = False
    #: Contact residual: fb or minmap.
    normal_form: str = "fb"

    #: Width of the compliant normal response, capped at each contact offset.
    soft_contact_width: float = 0.0001

    #: Stages that use the incoming normal load for the Coulomb radius.
    #: Assembly includes line search. Recovery controls the final projection.
    freeze_friction_limit: Literal["assembly", "recovery", "both", "neither"] = (
        "assembly"
    )
    #: Allow contact within each connected deformable mesh. Distinct meshes
    #: still collide when the global self_contact switch is on.
    soft_self_contact: bool = True

    @property
    def effective_plane_radius(self) -> float:
        """Surface offset for plane force assembly."""
        return self.radius if self.plane_radius < 0 else self.plane_radius

    def widths(self) -> tuple[float, float]:
        plane = self.effective_plane_radius
        return min(self.soft_contact_width, self.radius), min(
            self.soft_contact_width, plane
        )

    def packed(self, padding: float = 0.0, units_per_meter: float = 1.0) -> list[float]:
        """Device settings. Preserve explicit surface margins when adding thickness."""
        plane = self.effective_plane_radius
        # Keep the default response horizon independent of a wider search.
        default = max(self.radius, 0.001 * units_per_meter - padding)
        margin = default if self.margin is None else self.margin
        plane_margin = self.plane_margin
        if plane_margin < 0:
            plane_margin = max(plane, margin)
        return [
            self.radius,
            margin + padding,
            self.friction,
            self.damping,
            self.alpha,
            default + padding,
            self.gamma,
            0.0,
            self.rest_exclusion,
            plane,
            plane_margin + padding,
            self.friction if self.plane_friction < 0 else self.plane_friction,
            self.damping if self.plane_damping < 0 else self.plane_damping,
            float(self.plane_frozen),
        ]

    def validate(self) -> None:
        setting_value(
            self.soft_self_contact,
            (bool, np.bool_),
            "Contact soft_self_contact must be boolean",
        )
        if self.freeze_friction_limit not in (
            "assembly",
            "recovery",
            "both",
            "neither",
        ):
            raise ValueError(
                "freeze_friction_limit must be assembly, recovery, both or neither"
            )
        if self.normal_form not in CONTACT_FORMS:
            raise ValueError(
                f"Contact normal_form must be one of {tuple(CONTACT_FORMS)}"
            )
        setting_value(
            self.force_decay, (bool, np.bool_), "Contact force_decay must be boolean"
        )
        setting_value(
            self.capacity,
            (int, np.integer),
            "Contact capacity must be an integer; zero selects automatic sizing",
        )
        for coefficient in (
            self.plane_radius,
            self.plane_margin,
            self.plane_friction,
            self.plane_damping,
        ):
            if coefficient < 0 and coefficient != -1:
                raise ValueError(
                    "Plane coefficients must be nonnegative or -1 to inherit"
                )
        if not all(
            np.isfinite(value)
            for value in (
                *self.packed(),
                self.plane_radius,
                self.plane_margin,
                self.plane_friction,
                self.plane_damping,
                self.capacity,
                self.self_contact,
                self.rigid_dat,
                self.dat_epsilon,
                self.dat_gamma,
                self.dat_bound_push,
                self.swept_prediction,
                self.reference_area,
                self.soft_contact_width,
            )
        ):
            raise ValueError("ContactAlgo settings must be finite")
        if (
            self.dat_epsilon <= 0
            or not 0 < self.dat_gamma <= 1
            or self.dat_bound_push < 0
        ):
            raise ValueError("Invalid DAT parameters")
        if not (
            0 <= self.radius
            and (self.margin is None or self.radius <= self.margin)
            and 0 <= self.alpha <= 1
            and 0 <= self.gamma <= 1
        ):
            raise ValueError("Require 0 <= radius <= margin and alpha/gamma in [0,1]")
        if (
            min(
                self.friction,
                self.damping,
                self.rest_exclusion,
                self.reference_area,
                self.soft_contact_width,
            )
            < 0
            or self.capacity < 0
        ):
            raise ValueError("Invalid contact coefficients/capacity")


ModelTensor = TypeVar("ModelTensor")


class ModelData[ModelTensor](MeshGeometryData[ModelTensor], lifetime=Lifetime.WORLD):
    collision_thickness: NDArray[np.generic] | Tensor
    particle_mass: NDArray[np.generic] | Tensor
    particle_flags: NDArray[np.generic] | Tensor
    tri_materials: NDArray[np.generic] | Tensor
    tet_materials: NDArray[np.generic] | Tensor
    edge_bending_properties: ModelTensor
    surface_tri_indices: NDArray[np.generic] | Tensor | None = None
    surface_edge_indices: NDArray[np.generic] | Tensor | None = None
    vertex_body: NDArray[np.generic] | Tensor | None = None
    collision_vertex_mask: NDArray[np.generic] | Tensor | None = None
    dat_group: NDArray[np.generic] | Tensor | None = None
    excluded_body_pairs: NDArray[np.generic] | Tensor | None = None

    def __init__(
        self,
        *,
        tri_indices: ModelTensor | None = None,
        tet_indices: ModelTensor | None = None,
        particle_mass: np.ndarray | Tensor | None = None,
        collision_thickness: np.ndarray | Tensor | None = None,
        particle_flags: np.ndarray | Tensor | None = None,
        tri_materials: np.ndarray | Tensor | None = None,
        tet_materials: np.ndarray | Tensor | None = None,
        edge_bending_properties: ModelTensor | None = None,
    ):
        super().__init__(tri_indices=tri_indices, tet_indices=tet_indices)
        if collision_thickness is not None:
            self.collision_thickness = collision_thickness
        elif particle_mass is not None:
            self.collision_thickness = np.zeros(len(particle_mass), dtype=np.float32)
        if particle_mass is not None:
            self.particle_mass = particle_mass
        if particle_flags is not None:
            self.particle_flags = particle_flags
        if tri_materials is not None:
            self.tri_materials = tri_materials
        if tet_materials is not None:
            self.tet_materials = tet_materials
        if edge_bending_properties is not None:
            self.edge_bending_properties = edge_bending_properties


class Model:
    """Compiled scene. Create via SceneCfg.to_model() or load a saved archive."""

    #: Rest positions in model units, one xyz row per vertex.
    rest: NDArray[np.generic] | Tensor
    data: ModelData[NDArray[np.generic] | Tensor]
    #: Ground plane equations stored as normal and offset.
    planes: np.ndarray | Tensor
    #: Scene-wide contact settings.
    contact: ContactSettings
    #: Scene name used in diagnostics.
    name: str
    #: Length convention, either m or cm.
    length_unit: str
    #: Rigid bodies in runtime order.
    bodies: list[BodyModel]
    #: Joints in runtime order.
    joints: list[JointModel]
    collision_geometry: tuple[np.ndarray | Tensor, np.ndarray | Tensor] | None
    valid_edge_count: int
    max_collision_thickness: float
    single_ground_plane: bool = False
    #: Optional particle state owned by this scene.
    mpm: MPMAlgo | None
    plasticity: Plasticity | None
    initial_plastic_strain: np.ndarray | Tensor | None
    body_aliases: dict[str, int]
    link_frames: dict[str, tuple[float, ...]]
    object_ranges: dict[str, tuple[int, int]]

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "Build scenes through SceneCfg or load a compiled archive with Model.load"
        )

    def contact_areas(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        from enjade.backend import runtime as gpu
        from enjade.core import prepare as device
        from enjade.core.layout.mesh import arange, incidence, tensor

        if len(self.data.tet_indices):
            raise ValueError(
                "Area-weighted contact currently supports shells and rigid bodies"
            )
        if self.contact.reference_area <= 0:
            raise ValueError("A positive fixed contact reference area is required")
        n, soft = len(self.rest), self.soft_vertex_count
        self.data.tri_indices = tensor(self.data.tri_indices, gpu.int32)
        offsets, entries = incidence(self.data.tri_indices, n)
        parent = arange(soft)
        metadata = gpu.zeros(1, dtype=gpu.int32)
        labels = gpu.empty(n, dtype=gpu.int32)
        if soft:
            core_kernels().layout.mesh_init.kernel.components(
                self.data.tri_indices.as_cute(1),
                parent.as_cute(0),
                gpu.current_stream().native_handle,
            )
            keys = gpu.empty((soft, 1), dtype=gpu.uint32)
            core_kernels().layout.mesh_init.kernel.component_keys(
                parent.as_cute(0),
                keys.as_cute(1),
                gpu.current_stream().native_handle,
            )
            _, inverse = device.unique(keys, metadata, 0)
            labels[:soft].copy_(inverse)
        area = gpu.empty(n)
        error = gpu.zeros(1, dtype=gpu.int32)
        owners = tensor(
            self.data.vertex_body
            if self.data.vertex_body is not None
            else gpu.full((n,), -1, dtype=gpu.int32),
            gpu.int32,
        )
        self.data.tri_areas = tensor(self.data.tri_areas, gpu.float32)
        core_kernels().layout.mesh_init.kernel.contact_area_initial(
            self.data.tri_areas.as_cute(0),
            offsets.as_cute(0),
            entries.as_cute(0),
            owners.as_cute(0),
            metadata.as_cute(0),
            area.as_cute(0),
            labels.as_cute(0),
            error.as_cute(0),
            soft,
            self.contact.reference_area,
            gpu.current_stream().native_handle,
        )
        with allow_host_comm(
            reason="Check contact area validation status during compilation"
        ):
            invalid = int(error.numpy()[0])
        if invalid:
            raise ValueError(
                "Area-weighted soft vertices must belong to a shell surface"
            )
        return area, labels, offsets, entries

    @property
    def soft_vertex_count(self) -> int:
        """Number of vertices excluding rigid surfaces."""
        return len(self.rest) - sum(b.slot_count for b in self.bodies)

    assets: dict[str, str] | None = None
    fluid: STFLIPCfg | None = None
    sample_ranges: dict[str, tuple[int, int]] | None = None
    strands: tuple[CosseratRod, ...] = ()
    rod_sections: tuple[int, int, Tensor, int] | None = None
    strand_count = 0

    @property
    def has_solid(self) -> bool:
        return bool(len(self.rest) or self.bodies)

    @property
    def topology(self):
        """Current counts by component, without reading device arrays.

        FEM indexes independent vertices, rods index strands, MPM counts
        the shared velocity grid. Body, joint and plane indices follow model order.
        """
        fem = self.material_slice("fem")
        counts = {
            "fem": fem.stop - fem.start,
            "rod": self.strand_count,
            "mpm": int(self.mpm is not None),
            "fluid": len(np.asarray(self.fluid.positions))
            if self.fluid is not None
            else 0,
            "body": len(self.bodies),
            "joint": len(self.joints),
            "plane": len(self.planes),
        }
        return {key: count for key, count in counts.items() if count}

    @property
    def mpm_point_pairs(self) -> bool:
        return (
            self.contact.self_contact
            and self.mpm is not None
            and self.mpm.internal_contact
        )

    def material_slice(self, material: str) -> slice:
        """Packed vertex spans. Rod rings and MPM samples are dependent vertices."""
        first = self.mpm.fem_offset if self.mpm is not None else 0
        section = self.rod_sections
        rings = section[0] * section[1] if section is not None else 0
        if self.mpm is not None and material == "mpm":
            return slice(self.mpm.nodes, first)
        if material == "body":
            return slice(self.soft_vertex_count, len(self.rest))
        if material == "rod" and rings:
            return slice(first, first + rings)
        if material == "fem":
            return slice(first + rings, self.soft_vertex_count)
        raise ValueError(f"No contact vertices for material {material!r}")

    @property
    def surface_triangles(self) -> np.ndarray | Tensor:
        """Triangle indices used for contact detection."""
        surface = self.data.surface_tri_indices
        return self.data.tri_indices if surface is None else surface

    @property
    def surface_edges(self) -> np.ndarray | Tensor:
        """Edge indices used for contact detection."""
        surface = self.data.surface_edge_indices
        return self.data.edge_indices if surface is None else surface

    @property
    def contact_geometry(self) -> tuple[bool, bool, bool]:
        """Compile only the distance families reachable by these collision shapes."""
        from enjade.core.layout.primitive import PrimitiveKind

        bodies = [b for b in self.bodies if b.collision_shapes]
        mesh = bool(bodies) and (
            self.soft_vertex_count > 0
            or any(len(b.collision_surface) for b in self.bodies)
        )
        # One body cannot generate an internal shape pair. Its boxes use
        # the dedicated box/simplex formula for every possible counterpart.
        extended = any(
            b.convex_parts
            or any(
                p.kind == PrimitiveKind.CYLINDER
                or (p.kind == PrimitiveKind.BOX and len(bodies) > 1)
                for p in b.primitives
            )
            for b in bodies
        )
        return bool(bodies), mesh, extended

    @property
    def analytic_collision(self) -> bool:
        """Whether any body uses primitives or convex parts."""
        return any(b.collision_shapes for b in self.bodies)

    @property
    def collision_vertex_mask(self) -> Tensor:
        from enjade.backend import runtime as gpu
        from enjade.core.layout.mesh import tensor

        n = len(self.rest)
        mask = gpu.empty(n, dtype=gpu.int32)
        triangles, edges = self.collision_surfaces()
        tetrahedra = tensor(self.data.tet_indices, gpu.int32)
        triangles = tensor(triangles, gpu.int32)
        edges = tensor(edges, gpu.int32)
        if not n:
            return mask
        kernels = core_kernels().layout.mesh_init.kernel
        core_kernels().layout.mesh_init.kernel.membership_initialize_geometry(
            mask.as_cute(0),
            self.soft_vertex_count,
            gpu.current_stream().native_handle,
        )
        if len(tetrahedra):
            core_kernels().layout.mesh_init.kernel.membership_tetrahedra(
                tetrahedra.as_cute(1),
                mask.as_cute(0),
                gpu.current_stream().native_handle,
            )
        if len(triangles) or len(edges):
            kernels.membership_geometry_surface(
                triangles.as_cute(1),
                edges.as_cute(1),
                mask.as_cute(0),
                gpu.current_stream().native_handle,
            )
        if self.data.collision_vertex_mask is not None:
            explicit = tensor(self.data.collision_vertex_mask, gpu.int32)
            core_kernels().layout.mesh_init.kernel.membership_explicit(
                explicit.as_cute(0),
                mask.as_cute(0),
                gpu.current_stream().native_handle,
            )
        return mask

    @property
    def contact_dofs(self):
        from enjade.backend import runtime as gpu
        from enjade.core import prepare as device

        if not len(self.rest):
            return max(1, 6 * len(self.bodies))
        mask = self.collision_vertex_mask
        prefix = device.scan(mask)
        counts = gpu.empty(4, dtype=gpu.int32)
        core_kernels().layout.mesh_init.kernel.contact_counts(
            prefix.as_cute(0),
            counts.as_cute(0),
            self.soft_vertex_count,
            gpu.current_stream().native_handle,
        )
        with allow_host_comm(
            reason="Size contact degrees of freedom from device counts at setup"
        ):
            return self.contact_dofs_from_counts(counts.numpy())

    def contact_dofs_from_counts(self, counts: np.ndarray) -> int:
        return max(1, 3 * int(counts[0]) + max(6 * len(self.bodies), int(counts[1])))

    @property
    def contact_capacity(self) -> int:
        return self.contact.capacity or contact_capacity(self.contact_dofs, 1024, 8)

    def pack_shapes(self):
        from enjade.core.layout.primitive import SHAPE_KINDS

        """Pack immutable geometry for support and distance evaluation.

        Integers: kind, body, vertex offset, vertex count. Floats: local translation,
        row-major rotation, padded dimensions. Kind 4 denotes a convex polyhedron.
        """
        integers: list[list[int]] = []
        values: list[np.ndarray] = []
        vertices: list[np.ndarray] = []
        offset = 0
        for body_id, body in enumerate(self.bodies):
            for shape in body.primitives:
                shape.validate()
                integers.append([SHAPE_KINDS[shape.kind], body_id, 0, 0])
                values.append(
                    np.concatenate(
                        [
                            shape.translation,
                            shape.rotation.ravel(),
                            np.pad(shape.size, (0, 3 - len(shape.size))),
                        ]
                    )
                )
            for part in body.convex_parts:
                part.validate()
                integers.append([4, body_id, offset, len(part.vertices)])
                values.append(
                    np.concatenate([np.zeros(3), np.eye(3).ravel(), np.zeros(3)])
                )
                vertices.extend(part.vertices)
                offset += len(part.vertices)
        return (
            np.asarray(integers, np.int32).reshape(-1, 4),
            np.asarray(values, np.float32).reshape(-1, 15),
            np.asarray(vertices or [np.zeros(3)], np.float32).reshape(-1, 3),
        )

    def pack_polygon_faces(
        self, data: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Shared box and convex faces for plane, pair and opening queries."""
        from enjade.backend import runtime as gpu
        from enjade.core.layout.mesh import tensor
        from enjade.core.layout.primitive import Primitive, PrimitiveKind

        ranges: list[list[int]] = []
        faces: list[list[int]] = []
        corners: list[int] = []
        points: list[ArrayLike] = []
        owners: list[int] = []
        box_faces = (
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        )
        shape_id = 0
        for body in self.bodies:
            for shape in body.collision_shapes:
                if isinstance(shape, Primitive):
                    if shape.kind != PrimitiveKind.BOX:
                        ranges.append([len(faces), 0])
                        shape_id += 1
                        continue
                    vertices = [
                        (x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
                    ]
                    polygons = box_faces
                    owner = shape_id
                else:
                    vertices, polygons, owner = shape.vertices, shape.faces, -1
                start = len(points)
                points.extend(vertices)
                owners.extend([owner] * len(vertices))
                ranges.append([len(faces), len(polygons)])
                for face in polygons:
                    faces.append([len(corners), len(face)])
                    corners.extend(start + int(a) for a in face)
                shape_id += 1
        raw = tensor(np.asarray(points or [[0, 0, 0]], np.float32))
        result = gpu.empty_like(raw)
        face_table = tensor(np.asarray(faces or [[0, 0]], np.int32))
        corner_table = tensor(np.asarray(corners or [0], np.int32))
        normals = gpu.empty((len(face_table), 3))
        owner_tensor = tensor(owners or [-1], gpu.int32)
        core_kernels().layout.mesh_init.kernel.polygon_points(
            raw.as_cute(1),
            owner_tensor.as_cute(0),
            data.as_cute(1),
            result.as_cute(1),
            gpu.current_stream().native_handle,
        )
        core_kernels().layout.mesh_init.kernel.polygon_normals(
            result.as_cute(1),
            face_table.as_cute(1),
            corner_table.as_cute(0),
            normals.as_cute(1),
            gpu.current_stream().native_handle,
        )
        return (
            tensor(np.asarray(ranges, np.int32).reshape(-1, 2)),
            face_table,
            corner_table,
            result,
            normals,
        )

    def geometry_routes(self) -> tuple[Tensor, Tensor]:
        from enjade.backend import runtime as gpu
        from enjade.core import prepare as device
        from enjade.core.layout.mesh import concatenate, gather, tensor

        plane = gpu.full((len(self.rest), 2), -1, dtype=gpu.int32)
        proxies: list[Tensor] = []
        start, shape_id = self.soft_vertex_count, 0
        for body in self.bodies:
            shapes = body.collision_shapes
            if shapes:
                samples: list[tuple[int, int]] = []
                first: list[int] = []
                for shape in shapes:
                    first.append(len(samples))
                    samples.extend(
                        (shape_id, sample) for sample in range(shape.plane_samples())
                    )
                    shape_id += 1
                n = body.slot_count
                if body.analytic_only:
                    # Dense analytic slots already have primitive/sample order.
                    plane[start : start + n].copy_(tensor(samples, gpu.int32))
                    proxies.append(
                        tensor(np.asarray(first, np.int32) + start, gpu.int32)
                    )
                    start += n
                    continue
                mask = gpu.ones(n, dtype=gpu.int32)
                tri = tensor(body.collision_surface, gpu.int32)
                routes = gpu.empty(len(samples), dtype=gpu.int32)
                if len(tri):
                    core_kernels().layout.mesh_init.kernel.shape_routes_mark(
                        tri.as_cute(1),
                        mask.as_cute(0),
                        gpu.current_stream().native_handle,
                    )
                prefix = device.scan(mask)
                sample_tensor = tensor(samples, gpu.int32)
                plane_slice = plane[start : start + n]
                core_kernels().layout.mesh_init.kernel.shape_routes_publish(
                    mask.as_cute(0),
                    prefix.as_cute(0),
                    sample_tensor.as_cute(1),
                    plane_slice.as_cute(1),
                    routes.as_cute(0),
                    start,
                    gpu.current_stream().native_handle,
                )
                proxies.append(gather(routes, tensor(first, gpu.int32)))
            start += body.slot_count
        return (
            concatenate(proxies) if proxies else gpu.empty(0, dtype=gpu.int32)
        ), plane

    @property
    def _filtered_surface(self) -> bool:
        return any(
            body.collision_shapes or isinstance(body.collision_faces, np.ndarray)
            for body in self.bodies
        )

    def collision_triangles(self) -> np.ndarray | Tensor:
        """Actual mesh faces only, without analytic BVH placeholders."""
        from enjade.backend import runtime as gpu
        from enjade.core.layout.mesh import (
            concatenate,
            offset_indices,
            select_rows,
            tensor,
        )

        if not self._filtered_surface:
            return self.surface_triangles
        soft = self.soft_vertex_count
        triangles = tensor(self.surface_triangles, gpu.int32)
        flags = gpu.empty(len(triangles), dtype=gpu.int32)
        if len(triangles):
            core_kernels().layout.mesh_init.kernel.soft_faces(
                triangles.as_cute(1),
                flags.as_cute(0),
                soft,
                gpu.current_stream().native_handle,
            )
        pieces = [select_rows(triangles, flags)]
        start = soft
        for body in self.bodies:
            pieces.append(offset_indices(body.collision_surface, start))
            start += body.slot_count
        return concatenate(pieces)

    def collision_surfaces(self) -> tuple[np.ndarray | Tensor, np.ndarray | Tensor]:
        if self.collision_geometry is not None:
            return self.collision_geometry
        from enjade.backend import runtime as gpu
        from enjade.core import prepare as device
        from enjade.core.layout.mesh import (
            concatenate,
            mesh_edge_keys,
            select_rows,
            tensor,
        )

        m = self.mpm
        if m is not None and not m.fem_count and not self.bodies:
            # Shared grid velocities already couple every sample in this field.
            return self.surface_triangles[:0], self.surface_edges[:0]
        if not self._filtered_surface:
            return self.surface_triangles, self.surface_edges
        native = self.collision_triangles()
        assert isinstance(native, Tensor)
        keys = mesh_edge_keys(native)
        if self.analytic_collision:
            proxies, _ = self.geometry_routes()
            proxy_faces = gpu.empty((len(proxies), 3), dtype=gpu.int32)
            core_kernels().layout.mesh_init.kernel.proxy_faces(
                proxies.as_cute(0),
                proxy_faces.as_cute(1),
                gpu.current_stream().native_handle,
            )
            native = concatenate([native, proxy_faces])
        edges = tensor(self.surface_edges, gpu.int32)
        flags = gpu.empty(len(edges), dtype=gpu.int32)
        if len(edges):
            edge_order = device.order(keys)
            core_kernels().layout.mesh_init.kernel.collision_edges(
                edges.as_cute(1),
                keys.as_cute(1),
                edge_order.as_cute(0),
                flags.as_cute(0),
                self.soft_vertex_count,
                gpu.current_stream().native_handle,
            )
        return native, select_rows(edges, flags)

    @staticmethod
    def _named_id(items: Sequence[BodyModel | JointModel], name: str, kind: str) -> int:
        ids = [i for i, item in enumerate(items) if item.name == name]
        if not ids:
            raise KeyError(f"Unknown {kind} {name!r}")
        if len(ids) > 1:
            raise ValueError(f"Ambiguous {kind} {name!r}. Use a numeric ID.")
        return ids[0]

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Named runtime joints, in model order."""
        return tuple(joint.name for joint in self.joints if joint.name)

    @property
    def body_names(self) -> tuple[str, ...]:
        """Names accepted by body_id, including merged URDF link aliases."""
        names = [body.name for body in self.bodies if body.name]
        return tuple(dict.fromkeys((*names, *self.body_aliases)))

    @property
    def shell_names(self) -> tuple[str, ...]:
        """Names of individually addressable shell and solid meshes."""
        return tuple(self.object_ranges)

    def joint_id(self, name: str) -> int:
        """Resolve a runtime joint name. Merged fixed joints have no runtime ID."""
        return self._named_id(self.joints, name, "joint")

    def body_id(self, name: str) -> int:
        """Resolve a body or merged URDF link to its owning rigid body."""
        if name in self.body_aliases:
            return self.body_aliases[name]
        return self._named_id(self.bodies, name, "body")

    def sample_layout(self, name: str | None) -> tuple[str, slice]:
        """Resolve the state owner and its local range for live reads and recording."""
        if name is None:
            return ("vertices" if self.has_solid else "fluid"), slice(None)
        kind = self.assets.get(name) if self.assets else None
        if kind is None and name in self.object_ranges:
            kind = "fem"
        if kind == "fem":
            return kind, self.vertex_slice(name)
        if kind in ("rod", "mpm", "fluid"):
            span = (self.sample_ranges or {}).get(name)
            return kind, slice(*span) if span else slice(None)
        raise KeyError(name)

    def vertex_slice(self, name: str) -> slice:
        """Range in the packed rest positions and full world vertex arrays."""
        start, stop = self.object_ranges[name]
        offset = self.material_slice("fem").start
        return slice(offset + start, offset + stop)

    @property
    def units_per_meter(self) -> float:
        """Number of model length units in one metre."""
        if self.length_unit not in ("m", "cm"):
            raise ValueError("length_unit must be m or cm")
        return 100.0 if self.length_unit == "cm" else 1.0

    def to_length_unit(self, unit: str) -> Model:
        """Return a physically equivalent model in kg, chosen length unit, seconds."""
        result = self.clone()
        result.length_unit = unit
        scale = result.units_per_meter / self.units_per_meter
        result.link_frames = {
            name: tuple(v * scale for v in frame[:3]) + frame[3:]
            for name, frame in self.link_frames.items()
        }
        from enjade.core.layout.mesh import scale as scale_array
        from enjade.core.layout.mesh import scale_planes

        result.rest = scale_array(result.rest[: self.soft_vertex_count], scale)
        result.data.collision_thickness = scale_array(
            result.data.collision_thickness, scale
        )
        result.planes = scale_planes(result.planes, scale)
        for body in result.bodies:
            body.rescale(scale)
        if result.bodies:
            from enjade.core.layout.mesh import concatenate

            result.rest = concatenate(
                [result.rest, *(b.device_points() for b in result.bodies)]
            )
        for joint in result.joints:
            joint.rescale(scale)
        result.data.tri_poses = scale_array(result.data.tri_poses, 1 / scale)
        result.data.tet_poses = scale_array(result.data.tet_poses, 1 / scale)
        result.data.tri_areas = scale_array(result.data.tri_areas, scale**2)
        result.data.tet_materials = scale_array(result.data.tet_materials, 1 / scale)
        result.data.edge_rest_length = scale_array(result.data.edge_rest_length, scale)
        result.data.edge_bending_properties = scale_array(
            result.data.edge_bending_properties, scale
        )
        result.contact.radius *= scale
        if result.contact.margin is not None:
            result.contact.margin *= scale
        result.contact.soft_contact_width *= scale
        result.contact.rest_exclusion *= scale
        result.contact.dat_epsilon *= scale
        if result.contact.plane_radius >= 0:
            result.contact.plane_radius *= scale
        if result.contact.plane_margin >= 0:
            result.contact.plane_margin *= scale
        result.contact.reference_area *= scale**2
        result.validate()
        return result

    def clone(self) -> Model:
        """Copy scene inputs and bind independent material state."""
        memo: dict[int, object] = {}
        if self.collision_geometry is not None:
            memo[id(self.collision_geometry)] = None
        if self.mpm is not None:
            memo[id(self.mpm)] = self.mpm.replica()
        return copy.deepcopy(self, memo)

    def validate_contact(self, contact: ContactSettings) -> None:
        """Validate a candidate against the same bodies used to pack device inputs."""
        contact.validate()
        radius = np.float32(contact.radius)
        if any(np.float32(b.soft_contact_width) > radius for b in self.bodies):
            raise ValueError("soft_contact_width exceeds the contact radius")

    def validate(self) -> None:
        from enjade.backend import runtime as gpu
        from enjade.core.layout.mesh import (
            arange,
            concatenate,
            tensor,
            validate_elasticity,
            validate_into,
        )

        if self.length_unit != "m" and (
            self.mpm is not None
            or self.fluid is not None
            or self.rod_sections is not None
        ):
            raise ValueError(
                "MPM, ST-FLIP and Rod require metre-unit model coordinates"
            )
        n = len(self.rest)
        if not n and not self.bodies:
            if self.fluid is not None:
                return
            raise ValueError("Expected at least one vertex or body")
        self.validate_contact(self.contact)
        _ = self.units_per_meter
        for body in self.bodies:
            body.validate()
        for joint in self.joints:
            joint.validate(self.bodies)
        membership = self.data.collision_vertex_mask
        if membership is not None and membership.shape != (n,):
            raise ValueError("Invalid collision_vertex_mask shape")
        groups = self.data.dat_group
        if groups is not None:
            if groups.shape != (n,):
                raise ValueError("Invalid dat_group shape")
            if not np.issubdtype(np.dtype(str(groups.dtype)), np.integer):
                raise ValueError("DAT group ownership must use integers")
        validation = gpu.zeros(6, dtype=gpu.int32)
        error = validation[:1]
        if n:
            rest = tensor(self.rest, gpu.float32).view(-1)
            core_kernels().layout.mesh_init.kernel.validate(
                rest.as_cute(0),
                error.as_cute(0),
                float("-inf"),
                float("inf"),
                0,
                gpu.current_stream().native_handle,
            )
        if len(self.planes):
            plane_tensor = tensor(self.planes, gpu.float32)
            core_kernels().layout.mesh_init.kernel.validate_planes(
                plane_tensor.as_cute(1),
                validation.as_cute(0),
                gpu.current_stream().native_handle,
            )
        data = self.data
        excluded = data.excluded_body_pairs
        if (
            excluded is not None
            and len(excluded)
            and (excluded.shape[1:] != (2,) or str(excluded.dtype) != "int32")
        ):
            raise ValueError("Expected int32 excluded body pairs")
        ordinary = (
            data.particle_flags,
            data.tri_indices,
            data.tri_poses,
            data.tri_areas,
            data.tet_indices,
            data.tet_poses,
            data.edge_indices,
            data.edge_rest_angle,
            data.edge_rest_length,
            data.edge_bending_properties,
            data.surface_tri_indices,
            data.surface_edge_indices,
            data.vertex_body,
        )
        entries = (
            *((value, float("-inf"), float("inf"), 0) for value in ordinary),
            (data.particle_mass, 0.0, float("inf"), 0),
            (data.collision_thickness, 0.0, float("inf"), 0),
            (membership, 0.0, 1.0, 1),
            (excluded, 0.0, float(len(self.bodies) - 1), 0),
            (groups, 0.0, float(n - 1), 0),
        )
        for value, lower, upper, binary in entries:
            if value is None:
                continue
            dtype = np.dtype(str(value.dtype))
            if dtype.name not in ("int32", "int64", "float32", "float64"):
                checked = tensor(value, gpu.float32)
            else:
                checked = tensor(value)
            if not checked.numel():
                continue
            validate_into(checked, error, lower, upper, binary)
        for value, width, minimum, label, coefficients, stride in (
            (data.tri_indices, 3, 0, "tri_indices", data.tri_materials, 5),
            (data.tet_indices, 4, 0, "tet_indices", data.tet_materials, 3),
            (data.edge_indices, 4, -1, "edge_indices", data.edge_bending_properties, 2),
        ):
            if coefficients.shape != (len(value), stride):
                raise ValueError(f"Invalid material table for {label}")
            if stride in (3, 5):
                validate_elasticity(coefficients, error)
            if np.dtype(value.dtype) != np.int32:
                raise ValueError(f"Expected int32 {label}")
            rows = tensor(value, gpu.int32)
            if rows.shape[1:] != (width,):
                raise ValueError(f"Invalid {label} shape")
            if len(rows):
                core_kernels().layout.mesh_init.kernel.validate_indices(
                    rows.as_cute(1),
                    validation.as_cute(0),
                    self.soft_vertex_count,
                    minimum,
                    gpu.current_stream().native_handle,
                )
        if self.data.collision_thickness.shape != (n,):
            raise ValueError("Invalid collision_thickness shape")
        if self.data.particle_mass.shape != (n,):
            raise ValueError("Invalid particle_mass shape")
        if self.data.particle_flags.shape != (n,):
            raise ValueError("Invalid particle_flags shape")
        ranges = [self.soft_vertex_count]
        for body in self.bodies:
            ranges.append(ranges[-1] + body.slot_count)
        expected = tensor(self.rest, gpu.float32)
        if self.bodies:
            tail = [body.device_points() for body in self.bodies]
            expected = concatenate([expected[: self.soft_vertex_count], *tail])
            if len(expected) != n:
                raise ValueError("Inconsistent rigid surface size")
        if n:
            vertex_body = self.data.vertex_body
            if vertex_body is None:
                vertex_body = gpu.full(n, -1, dtype=gpu.int32)
            if groups is None:
                groups = arange(n)
            vertex_owners = tensor(vertex_body, gpu.int32)
            body_ranges = (
                tensor(ranges, gpu.int32)
                if self.bodies
                else gpu.full(1, n, dtype=gpu.int32)
            )
            particle_mass = tensor(self.data.particle_mass, gpu.float32)
            particle_flags = tensor(self.data.particle_flags, gpu.int32)
            rest_tensor = tensor(self.rest, gpu.float32)
            body_groups = tensor(groups, gpu.int32)
            core_kernels().layout.mesh_init.kernel.validate_ownership(
                vertex_owners.as_cute(0),
                body_ranges.as_cute(0),
                particle_mass.as_cute(0),
                particle_flags.as_cute(0),
                rest_tensor.as_cute(1),
                expected.as_cute(1),
                body_groups.as_cute(0),
                error.as_cute(0),
                self.soft_vertex_count,
                int(self.data.dat_group is not None),
                float(1e-7 * self.units_per_meter),
                gpu.current_stream().native_handle,
            )

        if self.bodies:
            for rows in (self.surface_triangles, self.surface_edges[:, 2:]):
                if len(rows):
                    validate_into(tensor(rows, gpu.int32), error, lower=0, upper=n - 1)
        validate_shell_thickness(
            data.tri_indices,
            data.tet_indices,
            data.collision_thickness,
            n,
            validation,
            True,
            compute_max=True,
        )
        with allow_host_comm(
            reason="Validate compiled mesh metadata before allocating a World"
        ):
            metadata = validation.numpy()
        status, missing_edges, invalid_shell = map(int, metadata[:3])
        maximum_thickness = float(metadata[4:6].view(np.float64)[0])
        if status:
            raise ValueError("Invalid model geometry, material, ownership or indices")
        if invalid_shell:
            raise ValueError(
                "Shell collision half-thickness must be positive; use "
                "ClothCfg or supply collision_thickness=thickness/2. "
                "Legacy shell models require explicit physical-thickness migration."
            )
        self.valid_edge_count = len(data.edge_indices) - missing_edges
        self.max_collision_thickness = maximum_thickness
        self.single_ground_plane = len(self.planes) == 1 and not metadata[3]

    def _material_inputs(self, arrays: dict[str, np.ndarray]) -> dict[str, object]:
        """Store model inputs only. No Python objects or device addresses."""
        info: dict[str, object] = {"assets": self.assets, "samples": self.sample_ranges}
        if self.fluid is not None:
            info["fluid"] = asdict(self.fluid.settings)
            arrays["flow_x"] = host_array(self.fluid.positions)
            if self.fluid.velocities is not None:
                arrays["flow_v"] = host_array(self.fluid.velocities)
        if self.strands:
            info["rod"] = [asdict(r.material) for r in self.strands]
            info["fem_vertices"] = (
                self.soft_vertex_count - self.material_slice("fem").start
            )
            assert self.rod_sections is not None
            info["sides"] = self.rod_sections[1]
            for i, rod in enumerate(self.strands):
                for field in (
                    "x",
                    "R",
                    "pinned",
                    "length",
                    "mass",
                    "inertia",
                    "rest",
                    "v",
                    "omega",
                ):
                    arrays[f"rod_{i}_{field}"] = getattr(rod, field)
        m = self.mpm
        if m is not None:
            info["mpm"] = {
                "regions": [
                    (n, type(law).__name__, asdict(law)) for n, law in m.regions
                ],
                "settings": asdict(m.settings),
                "surface": m.surface,
                "grid_nodes": m.nodes,
                "field_sizes": m.field_sizes,
            }
            arrays["mpm_volume"] = host_array(m.volume)
            for key, (_, initial) in zip(
                m.reset_fields(), m.initial_pairs(), strict=True
            ):
                arrays["mpm_" + key] = host_array(initial)
        return info

    def _load_materials(self, info: _MaterialArchive, data: np.lib.npyio.NpzFile):
        fields = (
            set(data.files)
            - vars(self.data).keys()
            - {"metadata", "rest", "planes", "initial_plastic_strain"}
        )
        if any(not k.startswith(("flow_", "mpm_", "rod_")) for k in fields):
            raise ValueError(
                "Unsupported material arrays. Rebuild the scene from its source."
            )
        self.assets = info.get("assets")
        raw_samples = info.get("samples")
        assets = self.assets or {}
        samples = raw_samples or {}
        if any(
            not key.strip() or kind not in ("fem", "rod", "mpm", "fluid")
            for key, kind in assets.items()
        ):
            raise ValueError("Invalid material name or domain")
        if set(samples) != {key for key, kind in assets.items() if kind != "fem"}:
            raise ValueError("Sample names do not match the material layout")
        for kind, prefix in (("fluid", "flow_"), ("mpm", "mpm_"), ("rod", "rod_")):
            present = kind in info
            if present != any(k.startswith(prefix) for k in fields):
                raise ValueError(f"Inconsistent {kind} archive data")
            if present != (kind in assets.values()):
                raise ValueError(f"Inconsistent {kind} asset names")
            start = 0
            for key, domain in assets.items():
                if domain != kind:
                    continue
                span = samples[key]
                if (
                    not isinstance(span, list)
                    or len(span) != 2
                    or any(type(i) is not int for i in span)
                    or span[0] != start
                    or span[1] <= start
                ):
                    raise ValueError(f"Invalid {kind} sample range for {key}")
                start = span[1]
            if kind == "fluid" and present and start != len(data["flow_x"]):
                raise ValueError("Invalid fluid sample count")
        self.sample_ranges = (
            None
            if raw_samples is None
            else {k: (v[0], v[1]) for k, v in samples.items()}
        )
        if "mpm" in info or "rod" in info:
            from enjade.core.layout.mesh import tensor

            for name in vars(self.data):
                value: np.ndarray | Tensor | None = getattr(self.data, name)
                if isinstance(value, np.ndarray):
                    setattr(self.data, name, tensor(value))
            self.rest = tensor(self.rest, "float32")
        if "fluid" in info:
            from enjade.api.scene import STFLIPCfg
            from enjade.domains.fluid.stflip import STFLIPSettings

            self.fluid = STFLIPCfg(
                positions=data["flow_x"],
                velocities=data.get("flow_v"),
                settings=_restore_settings(STFLIPSettings, info["fluid"]),
            )
        if "mpm" in info:
            from enjade.domains.mpm.particles import (
                MPMAlgo,
                MPMClay,
                MPMMaterial,
                MPMPaper,
                MPMRod,
                MPMSand,
                MPMSettings,
                MPMSnow,
            )

            spec = info["mpm"]
            sizes = spec.get("field_sizes")
            if (
                not isinstance(sizes, list)
                or not sizes
                or not all(type(n) is int and n > 0 for n in sizes)
            ):
                raise ValueError(
                    "Missing or invalid MPM field layout. Rebuild the scene."
                )
            if sizes != [row[0] for row in spec["regions"]]:
                raise ValueError("MPM fields do not match material regions")
            if sizes != [
                samples[k][1] - samples[k][0]
                for k, kind in assets.items()
                if kind == "mpm"
            ]:
                raise ValueError("MPM fields do not match named sample ranges")
            laws = {
                cls.__name__: cls
                for cls in (MPMMaterial, MPMClay, MPMSand, MPMSnow, MPMPaper, MPMRod)
            }
            regions = [
                (n, _restore_settings(laws[kind], fields))
                for n, kind, fields in spec["regions"]
            ]
            m = MPMAlgo(
                data["mpm_x"],
                data["mpm_volume"],
                data["mpm_v"],
                material=regions[0][1],
                regions=regions,
                field_sizes=sizes,
                settings=_restore_settings(MPMSettings, spec["settings"]),
            )
            if spec.get("grid_nodes") != m.nodes:
                raise ValueError(
                    "Incompatible MPM grid layout. Rebuild the scene from its source."
                )
            # MPMAlgo already initialized and validated x and v.
            for key in m.reset_fields()[2:]:
                name = "mpm_" + key
                values = data.get(name)
                initial = getattr(m, "initial_" + key)
                if (
                    values is None
                    or values.shape != initial.shape
                    or values.dtype != np.float32
                    or not np.isfinite(values).all()
                    or (key == "plastic_volume" and np.any(values <= 0))
                    or (key == "accumulated" and np.any(values < 0))
                ):
                    raise ValueError(f"Invalid MPM history array {name}")
                initial.copy_(values)
                getattr(m, key).copy_(initial)
            if not spec.get("particles", True):
                raise ValueError("Rebuild this model with MPM particle contacts")
            from enjade.api._compile import bind_mpm

            bind_mpm(self, m, spec["surface"])
            m.attached = True
        if "rod" in info:
            from enjade.backend import runtime as gpu
            from enjade.core.layout.cosserat import (
                CosseratMaterial,
                CosseratRod,
                ring_coordinates,
            )

            strands: list[CosseratRod] = []
            start = 0
            names = [name for name, kind in assets.items() if kind == "rod"]
            if "fem_vertices" not in info or "sides" not in info:
                raise ValueError(
                    "Incompatible rod layout. Rebuild the scene from its source."
                )
            for i, (name, law) in enumerate(zip(names, info["rod"], strict=True)):
                material = _restore_settings(CosseratMaterial, law)
                prefix = f"rod_{i}_"
                rod = CosseratRod(
                    data[prefix + "x"],
                    frames=data[prefix + "R"],
                    material=material,
                    pinned=np.flatnonzero(data[prefix + "pinned"]),
                )
                for field in ("length", "mass", "inertia", "rest", "v", "omega"):
                    values = data[prefix + field]
                    if values.shape != getattr(rod, field).shape:
                        raise ValueError("Invalid section data")
                    setattr(rod, field, values)
                stop = start + rod.section_count
                if tuple(samples[name]) != (start, stop):
                    raise ValueError("Invalid rod sample range")
                start = stop
                rod.store_initial_state()
                strands.append(rod)
            self.strands = tuple(strands)
            self.strand_count = len(strands)
            sizes = [r.section_count for r in strands]
            offset = self.mpm.fem_offset if self.mpm else 0
            radii = np.repeat([0.98 * r.material.radius for r in strands], sizes)
            ring = gpu.tensor(ring_coordinates(info["sides"], radii))
            self.rod_sections = len(radii), info["sides"], ring, offset
            if (
                offset + len(radii) * info["sides"] + info["fem_vertices"]
                != self.soft_vertex_count
            ):
                raise ValueError("Invalid rod topology")

    def save(self, path: str | PathLike[str] | IO[bytes]) -> None:
        """Save mesh data, names and model configuration to an NPZ file."""

        arrays: dict[str, np.ndarray] = {}
        materials = self._material_inputs(arrays)
        arrays.update(
            rest=host_array(self.rest),
            planes=host_array(self.planes),
            **(
                {"initial_plastic_strain": host_array(self.initial_plastic_strain)}
                if self.initial_plastic_strain is not None
                else {}
            ),
            metadata=np.array(
                json.dumps(
                    {
                        "name": self.name,
                        "materials": materials,
                        "contact": asdict(self.contact),
                        "plasticity": asdict(self.plasticity)
                        if self.plasticity
                        else None,
                        "body_aliases": self.body_aliases,
                        "link_frames": self.link_frames,
                        "object_ranges": self.object_ranges,
                        "length_unit": self.length_unit,
                        "bodies": [body.to_dict() for body in self.bodies],
                        "joints": [joint.to_dict() for joint in self.joints],
                    },
                    default=np.generic.item,
                )
            ),
            **{k: host_array(v) for k, v in vars(self.data).items() if v is not None},
        )

        from enjade.api._archive import save_arrays

        save_arrays(path, arrays, compressed=True)

    @classmethod
    def load(cls, path: str | PathLike[str] | IO[bytes]) -> Model:
        """Load a model saved with Model.save."""
        from enjade.core.layout.primitive import ConvexPolyhedron, Primitive

        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            # Archived benchmark inputs predate force-based contact.
            meta["contact"].pop("beta", None)
            meta["contact"].pop("stiffness", None)
            mesh_data = ModelData(
                tri_indices=data["tri_indices"].copy(),
                tet_indices=data["tet_indices"].copy(),
                particle_mass=data["particle_mass"].copy(),
                collision_thickness=data["collision_thickness"].copy()
                if "collision_thickness" in data
                else None,
                particle_flags=data["particle_flags"].copy(),
                tri_materials=data["tri_materials"].copy(),
                tet_materials=data["tet_materials"].copy(),
                edge_bending_properties=data["edge_bending_properties"].copy(),
            )
            if "surface_tri_indices" in data:
                mesh_data.surface_tri_indices = data["surface_tri_indices"].copy()
            if "surface_edge_indices" in data:
                mesh_data.surface_edge_indices = data["surface_edge_indices"].copy()
            if "vertex_body" in data:
                mesh_data.vertex_body = data["vertex_body"].copy()
            if "collision_vertex_mask" in data:
                mesh_data.collision_vertex_mask = data["collision_vertex_mask"].copy()
            if "dat_group" in data:
                mesh_data.dat_group = data["dat_group"].copy()
            if "excluded_body_pairs" in data:
                mesh_data.excluded_body_pairs = data["excluded_body_pairs"].copy()
            mesh_data.tri_poses = data["tri_poses"].copy()
            mesh_data.tri_areas = data["tri_areas"].copy()
            mesh_data.tet_poses = data["tet_poses"].copy()
            mesh_data.edge_indices = data["edge_indices"].copy()
            mesh_data.edge_rest_angle = data["edge_rest_angle"].copy()
            mesh_data.edge_rest_length = data["edge_rest_length"].copy()
            # Older snapshots used a single switch for both stages.
            contact = meta["contact"]
            if isinstance(contact.get("freeze_friction_limit"), bool):
                contact["freeze_friction_limit"] = (
                    "both" if contact["freeze_friction_limit"] else "neither"
                )
            from enjade.api._compile import from_data

            bodies: list[BodyModel] = []
            for body in meta.get("bodies", ()):
                body["convex_parts"] = tuple(
                    ConvexPolyhedron(**part) for part in body.get("convex_parts", ())
                )
                body["primitives"] = tuple(
                    Primitive(**part) for part in body.get("primitives", ())
                )
                bodies.append(BodyModel(**body))
            model = from_data(
                data["rest"].copy(),
                mesh_data,
                data["planes"].copy(),
                ContactSettings(**meta["contact"]),
                meta["name"],
                meta["length_unit"],
                bodies,
                [JointModel(**joint) for joint in meta["joints"]]
                if "joints" in meta
                else [],
            )
            if "initial_plastic_strain" in data:
                model.initial_plastic_strain = data["initial_plastic_strain"].copy()
            if "materials" in meta or any(
                k.startswith(("flow_", "mpm_", "rod_")) for k in data.files
            ):
                model._load_materials(meta.get("materials", {}), data)
        if any(b.analytic_only and len(b.points) for b in model.bodies):
            raise ValueError("Rebuild the model with compact analytic contact slots")
        if meta.get("plasticity"):
            from enjade.api.materials import Plasticity

            model.plasticity = Plasticity(**meta["plasticity"])
        model.body_aliases = meta.get("body_aliases", {})
        model.link_frames = {
            k: tuple(v) for k, v in meta.get("link_frames", {}).items()
        }
        model.object_ranges = meta.get("object_ranges", {})
        if model.object_ranges:
            start = 0
            for key, span in model.object_ranges.items():
                if (
                    not key.strip()
                    or not isinstance(span, list)
                    or len(span) != 2
                    or any(type(i) is not int for i in span)
                    or span[0] != start
                    or span[1] <= start
                ):
                    raise ValueError("Invalid FEM vertex range")
                start = span[1]
            fem = model.material_slice("fem")
            if start != fem.stop - fem.start:
                raise ValueError("FEM ranges do not cover the mesh")
        if model.assets is not None:
            names = {key for key, kind in model.assets.items() if kind == "fem"}
            if names != set(model.object_ranges):
                raise ValueError("Invalid FEM asset names")
        model.validate()
        return model
