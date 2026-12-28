"""Scene construction and per-world material ownership; no Newton/Warp dependency."""
from __future__ import annotations


import copy
import json
from io import BytesIO
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Generic, Literal, TypeVar
from numpy.typing import DTypeLike

import numpy as np
import cuda.bindings.driver as cuda


from enjade.common.state import Lifetime
from enjade.aot.dispatch import programs
from enjade.common.runtime import Tensor, host_array
from enjade.model.body_model import BodyModel
from enjade.model.joints import JointModel
from enjade.model.mesh import MeshGeometryAlgo, MeshGeometryData


if TYPE_CHECKING:
    from enjade.model.materials import Plasticity
    from enjade.model.particles import MPMAlgo
    from enjade.model.surface_pairs import SurfacePairs


def array(x, width, dtype: DTypeLike = np.float32):
    from enjade.common import runtime as gpu
    from enjade.model.mesh import tensor

    if isinstance(x, gpu.Tensor):
        return tensor(x, np.dtype(dtype).name).view(-1, width).clone()
    return np.asarray(x, dtype=dtype).reshape(-1, width).copy()


def _validate_shell_thickness(triangles, tets, thickness, vertices, error, require_positive, compute_max=False):
    from enjade.common import runtime as gpu
    from enjade.model.mesh import tensor

    if not len(triangles) and not compute_max:
        return
    triangles = tensor(triangles, gpu.int32)
    tets = tensor(tets, gpu.int32)
    if not isinstance(thickness, Tensor):
        source = np.asarray(thickness)
        if source.dtype.name not in {"float32", "float64", "int32", "int64"}:
            source = source.astype(np.float64)
        thickness = tensor(source)
    membership = gpu.zeros(vertices if len(tets) and len(triangles) else 0, dtype=gpu.int32)
    getattr(programs().model.preparation.validate_shell, str(thickness.dtype))(
        triangles.as_cute(1), tets.as_cute(1), membership.as_cute(0),
        thickness.as_cute(0), error.as_cute(0), int(require_positive), int(compute_max),
        cuda.CUstream(gpu.current_stream().cuda_stream),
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
    beta: float = 1e5
    gamma: float = 0.99
    # TODO: Remove stiffness and its legacy penalty history after checking API compatibility.
    # The FB force and curvature calculations do not use this value.
    stiffness: float = 1e3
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
    freeze_friction_limit: Literal["assembly", "recovery", "both", "neither"] = "assembly"
    #: Allow contact within each connected deformable mesh. Distinct meshes
    #: still collide when the global self_contact switch is on.
    soft_self_contact: bool = True

    @property
    def effective_plane_radius(self):
        """Surface offset used by both plane force assembly and topology changes."""
        return self.radius if self.plane_radius < 0 else self.plane_radius

    def widths(self):
        plane = self.effective_plane_radius
        return min(self.soft_contact_width, self.radius), min(self.soft_contact_width, plane)

    def packed(self, padding=0.0, units_per_meter=1.0):
        """Device settings. Preserve explicit surface margins when adding thickness."""
        plane = self.effective_plane_radius
        margin = self.margin
        if margin is None:
            margin = max(self.radius, 0.001 * units_per_meter - padding)
        plane_margin = self.plane_margin
        if plane_margin < 0:
            plane_margin = max(plane, margin)
        return [
            self.radius,
            margin + padding,
            self.friction,
            self.damping,
            self.alpha,
            self.beta,
            self.gamma,
            self.stiffness,
            self.rest_exclusion,
            plane,
            plane_margin + padding,
            self.friction if self.plane_friction < 0 else self.plane_friction,
            self.damping if self.plane_damping < 0 else self.plane_damping,
            float(self.plane_frozen),
        ]

    def validate(self):
        if not isinstance(self.soft_self_contact, (bool, np.bool_)):
            raise ValueError("Contact soft_self_contact must be boolean")
        if self.freeze_friction_limit not in ("assembly", "recovery", "both", "neither"):
            raise ValueError("freeze_friction_limit must be assembly, recovery, both or neither")
        if self.normal_form not in CONTACT_FORMS:
            raise ValueError(f"Contact normal_form must be one of {tuple(CONTACT_FORMS)}")
        if not isinstance(self.force_decay, (bool, np.bool_)):
            raise ValueError("Contact force_decay must be boolean")
        if not isinstance(self.capacity, (int, np.integer)):
            raise ValueError(
                "Contact capacity must be an integer; zero selects automatic sizing"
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
            0 <= self.radius and (self.margin is None or self.radius <= self.margin)
            and 0 <= self.alpha <= 1
            and 0 <= self.gamma <= 1
        ):
            raise ValueError("Require 0 <= radius <= margin and alpha/gamma in [0,1]")
        if (
            min(
                self.friction,
                self.damping,
                self.beta,
                self.rest_exclusion,
                self.reference_area,
                self.soft_contact_width,
            )
            < 0
            or self.stiffness <= 0
            or self.capacity < 0
        ):
            raise ValueError("Invalid contact coefficients/capacity")




ModelTensor = TypeVar("ModelTensor")


class ModelData(MeshGeometryData[ModelTensor], Generic[ModelTensor], lifetime=Lifetime.WORLD):
    collision_thickness: np.ndarray | Tensor
    particle_mass: np.ndarray | Tensor
    particle_flags: np.ndarray | Tensor
    tri_materials: np.ndarray | Tensor
    tet_materials: np.ndarray | Tensor
    edge_bending_properties: ModelTensor
    surface_tri_indices: np.ndarray | Tensor | None = None
    surface_edge_indices: np.ndarray | Tensor | None = None
    vertex_body: np.ndarray | Tensor | None = None
    collision_vertex_mask: np.ndarray | Tensor | None = None
    dat_group: np.ndarray | Tensor | None = None
    excluded_body_pairs: np.ndarray | Tensor | None = None

    def __init__(
        self,
        *,
        tri_indices=None,
        tet_indices=None,
        particle_mass=None,
        collision_thickness=None,
        particle_flags=None,
        tri_materials=None,
        tet_materials=None,
        edge_bending_properties=None,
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
    #: Rest positions in model units, one xyz row per vertex.
    rest: np.ndarray | Tensor
    data: ModelData[np.ndarray | Tensor]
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
    #: Optional particle state owned by this scene.
    mpm: MPMAlgo | None
    plasticity: Plasticity | None
    initial_plastic_strain: np.ndarray | Tensor | None
    #: Unopened FEM coordinates in material order. Allocated only on a mesh split.
    fem_reference: np.ndarray | None
    #: Optional material traces on paired shell faces, independent of packed offsets.
    surface_pairs: SurfacePairs | None

    @staticmethod
    def concatenate_data(parts: list[ModelData], offsets: list[int] | None = None):
        from enjade.model.mesh import concatenate, offset_indices

        offsets = [0] * len(parts) if offsets is None else offsets

        def indices(rows):
            return concatenate(
                [
                    offset_indices(row, offset) if offset else row
                    for row, offset in zip(rows, offsets, strict=True)
                ]
            )

        result = ModelData(
            particle_mass=concatenate([p.particle_mass for p in parts]),
            collision_thickness=concatenate([p.collision_thickness for p in parts]),
            particle_flags=concatenate([p.particle_flags for p in parts]),
            tri_indices=indices([p.tri_indices for p in parts]),
            tri_materials=concatenate([p.tri_materials for p in parts]),
            tet_indices=indices([p.tet_indices for p in parts]),
            tet_materials=concatenate([p.tet_materials for p in parts]),
            edge_bending_properties=concatenate(
                [p.edge_bending_properties for p in parts]
            ),
        )
        result.tri_poses = concatenate([p.tri_poses for p in parts])
        result.tri_areas = concatenate([p.tri_areas for p in parts])
        result.tet_poses = concatenate([p.tet_poses for p in parts])
        result.edge_indices = indices([p.edge_indices for p in parts])
        result.edge_rest_angle = concatenate([p.edge_rest_angle for p in parts])
        result.edge_rest_length = concatenate([p.edge_rest_length for p in parts])
        return result





    def __init__(
        self,
        rest,
        data,
        planes=None,
        contact=None,
        name="world",
        length_unit="m",
        bodies=None,
        joints=None,
    ):
        self.rest = rest
        self.data = data
        self.planes = np.empty((0, 4), np.float32) if planes is None else planes
        self.contact = ContactSettings() if contact is None else contact
        self.name = name
        self.length_unit = length_unit
        self._body_aliases = {}
        self.link_frames: dict[str, tuple[float, ...]] = {}
        self._object_ranges = {}
        self.bodies = [] if bodies is None else bodies
        self.joints = [] if joints is None else joints
        self.collision_geometry = None
        self.valid_edge_count = 0
        self.max_collision_thickness = 0.0
        self.mpm = None
        self.plasticity = None
        self.initial_plastic_strain = None
        self.fem_reference = None
        self.surface_pairs = None

    def plate_bending(self, modulus, damping=0.0):
        from enjade.common import runtime as gpu
        from enjade.model.mesh import incidence, tensor

        self.data.tri_indices = tensor(self.data.tri_indices, gpu.int32)
        self.data.edge_indices = tensor(self.data.edge_indices, gpu.int32)
        self.data.tri_areas = tensor(self.data.tri_areas, gpu.float32)
        self.data.edge_rest_length = tensor(self.data.edge_rest_length, gpu.float32)
        self.data.edge_bending_properties = tensor(
            self.data.edge_bending_properties, gpu.float32
        )
        offsets, entries = incidence(self.data.tri_indices, len(self.rest))
        programs().model.preparation.plate_bending_kernel(
            self.data.tri_indices.as_cute(1), self.data.tri_areas.as_cute(0), self.data.edge_indices.as_cute(1), self.data.edge_rest_length.as_cute(0), self.data.edge_bending_properties.as_cute(1), offsets.as_cute(0), entries.as_cute(0), float(modulus),
            float(damping),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    def contact_areas(self):
        from enjade.common import prepare as device
        from enjade.common import runtime as gpu
        from enjade.model.mesh import arange, incidence, tensor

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
            programs().model.preparation.components(
                self.data.tri_indices.as_cute(1), parent.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
            )
            keys = gpu.empty((soft, 1), dtype=gpu.uint32)
            programs().model.preparation.component_keys(parent.as_cute(0), keys.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream))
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
        programs().model.preparation.contact_area_initial(
            self.data.tri_areas.as_cute(0), offsets.as_cute(0), entries.as_cute(0), owners.as_cute(0), metadata.as_cute(0), area.as_cute(0), labels.as_cute(0), error.as_cute(0), soft,
            self.contact.reference_area,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        if int(error.numpy()[0]):
            raise ValueError(
                "Area-weighted soft vertices must belong to a shell surface"
            )
        return area, labels, offsets, entries

    @property
    def soft_vertex_count(self):
        """Number of vertices excluding rigid surfaces."""
        return len(self.rest) - sum(b.slot_count for b in self.bodies)

    assets = None
    fluid = bonded = sample_ranges = None
    strands = ()
    strand_names: tuple[str, ...] = ()
    rod_sections = None
    strand_sizes: tuple[int, ...] = ()
    fem_source = None

    @property
    def has_solid(self):
        return bool(len(self.rest) or self.bodies)

    @property
    def topology(self):
        """Current counts by component, without reading device arrays.

        FEM indexes independent vertices, rods index strands, MPM indexes
        fragments. Body, joint and plane indices follow model order.
        """
        fem = self.material_slice("fem")
        counts = {
            "fem": fem.stop - fem.start,
            "rod": len(self.strand_sizes),
            "mpm": self.mpm.fragment_count if self.mpm is not None else 0,
            "fluid": len(self.fluid.positions) if self.fluid is not None else 0,
            "body": len(self.bodies),
            "joint": len(self.joints),
            "plane": len(self.planes),
        }
        return {key: count for key, count in counts.items() if count}

    def material_slice(self, material):
        """Packed vertex spans. Rod rings and MPM samples are dependent vertices."""
        first = self.mpm.fem_offset if self.mpm is not None else 0
        section = self.rod_sections
        rings = section[0] * section[1] if section is not None else 0
        if self.mpm is not None:
            if material == "mpm":
                return slice(self.mpm.nodes, first)
            if material == "points":
                return slice(self.mpm.nodes, self.mpm.nodes + self.mpm.point_count)
            if material == "skin":
                return slice(self.mpm.nodes + self.mpm.point_count, first)
        if material == "body":
            return slice(self.soft_vertex_count, len(self.rest))
        if material == "rod" and rings:
            return slice(first, first + rings)
        if material == "fem":
            return slice(first + rings, self.soft_vertex_count)
        raise ValueError(f"No contact vertices for material {material!r}")

    @property
    def surface_triangles(self):
        """Triangle indices used for contact detection."""
        surface = self.data.surface_tri_indices
        return self.data.tri_indices if surface is None else surface

    @property
    def surface_edges(self):
        """Edge indices used for contact detection."""
        surface = self.data.surface_edge_indices
        return self.data.edge_indices if surface is None else surface

    @property
    def contact_geometry(self):
        """Compile only the distance families reachable by these collision shapes."""
        from enjade.model.primitive import PrimitiveKind

        bodies = [b for b in self.bodies if b.collision_shapes]
        mesh = bool(bodies) and (self.soft_vertex_count > 0 or any(len(b.collision_surface) for b in self.bodies))
        # One body cannot generate an internal shape pair. Its boxes use
        # the dedicated box/simplex formula for every possible counterpart.
        extended = any(b.convex_parts or any(
            p.kind == PrimitiveKind.CYLINDER or (p.kind == PrimitiveKind.BOX and len(bodies) > 1)
            for p in b.primitives) for b in bodies)
        return bool(bodies), mesh, extended

    @property
    def analytic_collision(self):
        """Whether any body uses primitives or convex parts."""
        return any(b.collision_shapes for b in self.bodies)

    @property
    def collision_vertex_mask(self):
        from enjade.common import runtime as gpu
        from enjade.model.mesh import tensor

        n = len(self.rest)
        mask = gpu.empty(n, dtype=gpu.int32)
        triangles, edges = self.collision_surfaces()
        tetrahedra = tensor(self.data.tet_indices, gpu.int32)
        triangles = tensor(triangles, gpu.int32)
        edges = tensor(edges, gpu.int32)
        if not n:
            return mask
        kernels = programs().model.preparation
        kernels.membership_initialize_geometry(mask.as_cute(0), self.soft_vertex_count, cuda.CUstream(gpu.current_stream().cuda_stream))
        if len(tetrahedra):
            kernels.membership_tetrahedra(tetrahedra.as_cute(1), mask.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
        if len(triangles) or len(edges):
            kernels.membership_geometry_surface(triangles.as_cute(1), edges.as_cute(1), mask.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
        if self.data.collision_vertex_mask is not None:
            explicit = tensor(self.data.collision_vertex_mask, gpu.int32)
            kernels.membership_explicit(explicit.as_cute(0), mask.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
        return mask

    @property
    def contact_dofs(self):
        from enjade.common import prepare as device, runtime as gpu

        if not len(self.rest):
            return max(1, 6 * len(self.bodies))
        mask = self.collision_vertex_mask
        prefix = device.scan(mask)
        counts = gpu.empty(4, dtype=gpu.int32)
        programs().model.preparation.contact_counts(prefix.as_cute(0), counts.as_cute(0), self.soft_vertex_count, cuda.CUstream(gpu.current_stream().cuda_stream))
        values = counts.numpy().tolist()
        return max(1, 3 * values[0] + max(6 * len(self.bodies), values[1]))

    @property
    def contact_capacity(self):
        return self.contact.capacity or contact_capacity(self.contact_dofs, 1024, 8)

    def pack_shapes(self):
        from enjade.model.primitive import SHAPE_KINDS

        """Pack immutable geometry for support and distance evaluation.

        Integers: kind, body, vertex offset, vertex count. Floats: local translation,
        row-major rotation, padded dimensions. Kind 4 denotes a convex polyhedron.
        """
        integers, values, vertices = [], [], []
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

    def pack_polygon_faces(self, data):
        """Shared box and convex faces for plane, pair and opening queries."""
        from enjade.model.primitive import Primitive, PrimitiveKind

        from enjade.common import runtime as gpu
        from enjade.model.mesh import tensor

        ranges, faces, corners, points, owners = [], [], [], [], []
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
        programs().model.preparation.polygon_points(
            raw.as_cute(1), owner_tensor.as_cute(0), data.as_cute(1), result.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        programs().model.preparation.polygon_normals(
            result.as_cute(1), face_table.as_cute(1), corner_table.as_cute(0), normals.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        return (
            tensor(np.asarray(ranges, np.int32).reshape(-1, 2)),
            face_table,
            corner_table,
            result,
            normals,
        )

    def geometry_routes(self):
        from enjade.common import prepare as device
        from enjade.common import runtime as gpu
        from enjade.model.mesh import concatenate, gather, tensor

        plane = gpu.full((len(self.rest), 2), -1, dtype=gpu.int32)
        proxies = []
        start, shape_id = self.soft_vertex_count, 0
        for body in self.bodies:
            shapes = body.collision_shapes
            if shapes:
                samples, first = [], []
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
                    proxies.append(tensor(np.asarray(first, np.int32) + start, gpu.int32))
                    start += n
                    continue
                mask = gpu.ones(n, dtype=gpu.int32)
                tri = tensor(body.collision_surface, gpu.int32)
                routes = gpu.empty(len(samples), dtype=gpu.int32)
                if len(tri):
                    programs().model.preparation.shape_routes_mark(
                        tri.as_cute(1), mask.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
                    )
                prefix = device.scan(mask)
                sample_tensor = tensor(samples, gpu.int32)
                plane_slice = plane[start : start + n]
                programs().model.preparation.shape_routes_publish(
                    mask.as_cute(0), prefix.as_cute(0), sample_tensor.as_cute(1), plane_slice.as_cute(1), routes.as_cute(0), start,
                    cuda.CUstream(gpu.current_stream().cuda_stream),
                )
                proxies.append(gather(routes, tensor(first, gpu.int32)))
            start += body.slot_count
        return (
            concatenate(proxies) if proxies else gpu.empty(0, dtype=gpu.int32)
        ), plane

    def collision_triangles(self):
        """Actual mesh faces only, without analytic BVH placeholders."""
        from enjade.common import runtime as gpu
        from enjade.model.mesh import concatenate, offset_indices, select_rows, tensor

        if not self.analytic_collision:
            return self.surface_triangles
        soft = self.soft_vertex_count
        triangles = tensor(self.surface_triangles, gpu.int32)
        flags = gpu.empty(len(triangles), dtype=gpu.int32)
        if len(triangles):
            programs().model.preparation.soft_faces(triangles.as_cute(1), flags.as_cute(0), soft, cuda.CUstream(gpu.current_stream().cuda_stream))
        pieces = [select_rows(triangles, flags)]
        start = soft
        for body in self.bodies:
            pieces.append(offset_indices(body.collision_surface, start))
            start += body.slot_count
        return concatenate(pieces)

    def collision_surfaces(self):
        if self.collision_geometry is not None:
            return self.collision_geometry
        from enjade.common import prepare as device, runtime as gpu
        from enjade.model.mesh import (
            concatenate,
            mesh_edge_keys,
            select_rows,
            tensor,
        )

        m = self.mpm
        if m is not None and not m.fem_count and not self.bodies and m.fragment_count == 1 and m.ligament is None:
            # Shared grid velocities already couple every sample in this field.
            return self.surface_triangles[:0], self.surface_edges[:0]
        if not self.analytic_collision:
            return self.surface_triangles, self.surface_edges
        native = self.collision_triangles()
        proxies, _ = self.geometry_routes()
        proxy_faces = gpu.empty((len(proxies), 3), dtype=gpu.int32)
        programs().model.preparation.proxy_faces(proxies.as_cute(0), proxy_faces.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream))
        keys = mesh_edge_keys(native)
        edges = tensor(self.surface_edges, gpu.int32)
        flags = gpu.empty(len(edges), dtype=gpu.int32)
        if len(edges):
            edge_order = device.order(keys)
            programs().model.preparation.collision_edges(
                edges.as_cute(1), keys.as_cute(1), edge_order.as_cute(0), flags.as_cute(0), self.soft_vertex_count,
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )
        return concatenate([native, proxy_faces]), select_rows(edges, flags)

    def _without_mpm(self):
        """Unpack the material and rigid tail using the inverse of add_mpm."""
        from enjade.common import runtime as gpu
        from enjade.model.mesh import offset_indices, tensor

        # Slice before cloning so the old grid and samples are never copied.
        old = self.mpm
        start = old.fem_offset
        model = copy.copy(self)
        model.mpm = None
        model.rest = self.rest[start:]
        data = model.data = copy.copy(self.data)
        for name in (
            "particle_mass",
            "particle_flags",
            "collision_thickness",
            "vertex_body",
            "collision_vertex_mask",
            "dat_group",
        ):
            setattr(data, name, getattr(data, name)[start:])
        if old.skin_count:
            for name in ("surface_tri_indices", "surface_edge_indices"):
                rows = gpu.host_array(getattr(data, name))
                setattr(data, name, tensor(rows[rows[:, -1] >= start], "int32"))
        for name in (
            "tri_indices",
            "tet_indices",
            "edge_indices",
            "surface_tri_indices",
            "surface_edge_indices",
        ):
            setattr(data, name, offset_indices(getattr(data, name), -start))
        data.dat_group = offset_indices(data.dat_group.view(-1, 1), -start).view(-1)
        return model.clone()

    def add_mpm(self, mpm, surface_vertices=None, surface_triangles=None):
        """Add MPM grid and contact surface to this model's own geometry."""
        from enjade.common import runtime as gpu
        from enjade.model.particles import refine_surface
        from enjade.model.mesh import (
            arange,
            broadcast,
            concatenate,
            MeshGeometryAlgo,
            offset_indices,
            tensor,
        )

        if self.mpm is not None or mpm.attached:
            raise ValueError("MPM must be added once before simulation starts")
        if self.length_unit != "m":
            raise ValueError("MPM requires metre-unit model coordinates")
        particle_contacts = surface_vertices is None and surface_triangles is None
        mpm.validate_samples(particle_contacts, 0 if surface_vertices is None else len(surface_vertices))
        labels = mpm.skin_labels
        if particle_contacts:
            vertices = mpm.x.clone()
            triangles = gpu.empty((0, 3), dtype=gpu.int32)
        else:
            if surface_vertices is None or surface_triangles is None:
                raise ValueError("Provide both surface positions and triangles")
            vertices = tensor(surface_vertices, gpu.float32).view(-1, 3)
            triangles = tensor(surface_triangles, gpu.int32).view(-1, 3)
            if not len(vertices) or not len(triangles):
                raise ValueError("A material collision surface is required")
            if mpm.fields > 1 and mpm.fragment_count == 1 and labels is None:
                labels = gpu.zeros(len(vertices), dtype=gpu.int32)
            vertices, triangles, labels = refine_surface(
                vertices, triangles, mpm.settings.spacing, mpm.settings.nodes, labels
            )
        nodes = self._grid_nodes(mpm)
        surface = len(vertices)
        offset = nodes + surface
        edges = (
            MeshGeometryAlgo(MeshGeometryData(
                tri_indices=triangles, tet_indices=gpu.empty((0, 4), dtype=gpu.int32)
            ))
            .prepare(vertices)
            .edge_indices
        )
        old_surface_triangles = self.surface_triangles
        old_surface_edges = self.surface_edges
        original_count = len(self.rest)
        original_owners = self.data.vertex_body
        original_mask = self.data.collision_vertex_mask
        original_group = self.data.dat_group
        if original_owners is None:
            original_owners = gpu.full(original_count, -1, dtype=gpu.int32)
        if original_mask is None:
            original_mask = gpu.ones(original_count, dtype=gpu.int32)
        if original_group is None:
            original_group = arange(original_count)
        # All packed arrays are replacements. Keep the original model usable
        # until device validation and allocation of the embedding both succeed.
        candidate = copy.copy(self)
        data = candidate.data = copy.copy(self.data)
        candidate.rest = concatenate(
            [gpu.zeros((nodes, 3)), vertices, tensor(self.rest, gpu.float32)]
        )
        data.collision_thickness = concatenate([gpu.zeros(offset), data.collision_thickness])
        ids = mpm.point_ids
        if ids is not None:
            radii = np.cbrt(mpm.volume.numpy()[ids]) * mpm.settings.particle_radius_ratio
            data.collision_thickness[nodes:nodes + len(ids)].copy_(radii)
        elif particle_contacts and mpm.settings.particle_radius_ratio:
            # DAT and force response see the same physical particle extent.
            # The grid itself remains excluded from collision geometry.
            programs().model.mpm_solver.particle_radii(
                mpm.volume.as_cute(0), data.collision_thickness[nodes:offset].as_cute(0),
                mpm.settings.particle_radius_ratio, mpm.budget.workers(len(mpm.x)), gpu.current_stream().native_handle,
            )
        data.particle_mass = concatenate(
            [
                broadcast(mpm.parameters[3:4], offset).view(offset),
                data.particle_mass,
            ]
        )
        data.particle_flags = concatenate(
            [
                gpu.zeros(offset, dtype=gpu.int32),
                data.particle_flags,
            ]
        )
        data.tri_indices = offset_indices(data.tri_indices, offset)
        data.tet_indices = offset_indices(data.tet_indices, offset)
        data.edge_indices = offset_indices(data.edge_indices, offset)
        data.surface_tri_indices = concatenate(
            [
                offset_indices(triangles, nodes),
                offset_indices(old_surface_triangles, offset),
            ]
        )
        data.surface_edge_indices = concatenate(
            [
                offset_indices(edges, nodes),
                offset_indices(old_surface_edges, offset),
            ]
        )
        data.vertex_body = concatenate(
            [
                gpu.full(offset, -1, dtype=gpu.int32),
                original_owners,
            ]
        )
        data.collision_vertex_mask = concatenate(
            [
                gpu.zeros(nodes, dtype=gpu.int32),
                gpu.ones(surface, dtype=gpu.int32),
                original_mask,
            ]
        )
        data.dat_group = concatenate(
            [
                gpu.zeros(offset, dtype=gpu.int32),
                offset_indices(tensor(original_group, gpu.int32).view(-1, 1), offset).view(-1),
            ]
        )
        candidate.collision_geometry = None
        candidate.mpm = copy.copy(mpm)
        candidate.mpm.fem_count = self.soft_vertex_count
        candidate.validate()
        candidate._bind_mpm(mpm, particle_contacts, surface)
        self.rest, self.data, self.mpm = candidate.rest, data, mpm
        self.collision_geometry = None
        self.valid_edge_count = candidate.valid_edge_count
        self.max_collision_thickness = candidate.max_collision_thickness
        mpm.skin_labels = labels
        mpm.attached = True
        return self

    def _bind_mpm(self, mpm, particle_contacts, surface):
        from enjade.common import runtime as gpu
        from .particles import MPMEmbeddingAlgo

        nodes = self._grid_nodes(mpm)
        offset = nodes + surface
        if surface <= 0 or offset > self.soft_vertex_count or (particle_contacts and surface != len(mpm.x)):
            raise ValueError("Invalid MPM grid and contact layout")
        fem_count = self.soft_vertex_count - offset
        embedding = MPMEmbeddingAlgo(surface, mpm.settings, mpm.status)
        initial = gpu.empty((surface, 3))
        mpm.particle_contacts = particle_contacts
        mpm.surface = surface
        mpm.nodes = nodes
        mpm.fem_offset = offset
        mpm.fem_count = fem_count
        mpm.embedding_state = embedding
        mpm.surface_initial = initial
        self.mpm = mpm

    @staticmethod
    def _grid_nodes(mpm):
        # Two centres per axis each touch two nodes. Adjacent centres
        # share a node, so the union is only 3 x 3 x 3 per material point.
        limit = min(mpm.fields * mpm.settings.nodes**3, 27 * len(mpm.x))
        capacity = mpm.settings.active_node_capacity
        return min(limit, capacity) if capacity is not None else limit

    @staticmethod
    def _named_id(items, name, kind):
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
        return tuple(dict.fromkeys((*names, *self._body_aliases)))

    @property
    def shell_names(self) -> tuple[str, ...]:
        """Names of individually addressable shell and solid meshes."""
        return tuple(self._object_ranges)

    def joint_id(self, name: str) -> int:
        """Resolve a runtime joint name. Merged fixed joints have no runtime ID."""
        return self._named_id(self.joints, name, "joint")

    def body_id(self, name: str) -> int:
        """Resolve a body or merged URDF link to its owning rigid body."""
        if name in self._body_aliases:
            return self._body_aliases[name]
        return self._named_id(self.bodies, name, "body")

    def sample_slice(self, name):
        return self.sample_layout(name)[1]

    def sample_layout(self, name):
        """Resolve the state owner and its local range for live reads and recording."""
        if name is None:
            return ("vertices" if self.has_solid else "fluid"), slice(None)
        kind = self.assets.get(name) if self.assets else None
        if kind is None and name in self._object_ranges:
            kind = "fem"
        if kind == "rod":
            # Splitting inserts adjacent children with the same asset name.
            first = self.strand_names.index(name)
            start = sum(self.strand_sizes[:first])
            stop = start + sum(size for size, label in zip(self.strand_sizes, self.strand_names, strict=True)
                               if label == name)
            return kind, slice(start, stop)
        if kind == "fem":
            span = self.material_slice("fem")
            if name not in self._object_ranges:
                return kind, span
            local = self.vertex_slice(name)
            return kind, slice(span.start + local.start, span.start + local.stop)
        if kind in ("mpm", "fluid"):
            span = (self.sample_ranges or {}).get(name)
            return kind, slice(*span) if span else slice(None)
        raise KeyError(name)

    def vertex_slice(self, name: str) -> slice:
        """Return the vertex range of a named shell or solid."""
        return slice(*self._object_ranges[name])

    def with_bodies(self, bodies, *, joints=None):
        """Append independent rigid surfaces and optionally their joints."""
        if self.bodies:
            raise ValueError("Build the body list once from a model without bodies")
        result = self.clone()
        result.bodies = copy.deepcopy(list(bodies))
        if joints is not None:
            result.joints = copy.deepcopy(list(joints))
        if not result.bodies:
            if joints is not None:
                result.validate()
            return result
        from enjade.common import runtime as gpu
        from enjade.model.mesh import concatenate, tensor

        result._pack_body_geometry(len(self.rest))
        count = len(result.rest) - len(self.rest)
        result.data.collision_thickness = concatenate([tensor(result.data.collision_thickness), gpu.zeros(count)])
        result.data.particle_mass = concatenate(
            [tensor(result.data.particle_mass), gpu.zeros(count, dtype=gpu.float32)]
        )
        result.data.particle_flags = concatenate(
            [tensor(result.data.particle_flags), gpu.zeros(count, dtype=gpu.int32)]
        )
        result.validate()
        return result

    def _pack_body_geometry(self, soft):
        offset = soft
        from enjade.common import runtime as gpu
        from enjade.model.mesh import (
            concatenate,
            offset_indices,
            rigid_edges,
            tensor,
        )

        points = [tensor(self.rest[:soft], gpu.float32)]
        triangles = [self.data.tri_indices]
        edges = [self.data.edge_indices]
        owners = [gpu.full(offset, -1, dtype=gpu.int32)]
        for body_id, body in enumerate(self.bodies):
            if body.collision_shapes:
                body.prepare_geometry()
            body.validate()
            points.append(body.device_points())
            triangles.append(offset_indices(body.triangles, offset))
            edges.append(rigid_edges(body.triangles, offset))
            owners.append(gpu.full(body.slot_count, body_id, dtype=gpu.int32))
            offset += body.slot_count
        self.rest = concatenate(points)
        self.data.surface_tri_indices = concatenate(triangles)
        self.data.surface_edge_indices = concatenate(edges)
        self.data.vertex_body = concatenate(owners)

    def with_joints(self, joints):
        """Attach joints to the existing body list without changing geometry."""
        result = self.clone()
        result.joints = copy.deepcopy(list(joints))
        result.validate()
        return result

    @property
    def units_per_meter(self):
        """Number of model length units in one metre."""
        if self.length_unit not in ("m", "cm"):
            raise ValueError("length_unit must be m or cm")
        return 100.0 if self.length_unit == "cm" else 1.0

    def to_length_unit(self, unit):
        """Return a physically equivalent model in kg, chosen length unit, seconds."""
        result = self.clone()
        result.length_unit = unit
        scale = result.units_per_meter / self.units_per_meter
        result.link_frames = {
            name: tuple(v * scale for v in frame[:3]) + frame[3:]
            for name, frame in self.link_frames.items()
        }
        from enjade.model.mesh import scale as scale_array
        from enjade.model.mesh import scale_planes

        result.rest = scale_array(result.rest, scale)
        if result.fem_reference is not None:
            result.fem_reference *= scale
        result.data.collision_thickness = scale_array(result.data.collision_thickness, scale)
        result.planes = scale_planes(result.planes, scale)
        for body in result.bodies:
            body.rescale(scale)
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
        result.contact.beta /= scale
        result.contact.reference_area *= scale**2
        result.validate()
        return result

    def clone(self):
        """Copy model inputs. An attached MPM state remains shared."""
        memo = {}
        if self.collision_geometry is not None:
            memo[id(self.collision_geometry)] = None
        for spec in (self.mpm, self.fluid, self.bonded):
            if spec is not None:
                memo[id(spec)] = spec
        return copy.deepcopy(self, memo)

    def validate_contact(self, contact: ContactSettings):
        """Validate a candidate against the same bodies used to pack device inputs."""
        contact.validate()
        radius = np.float32(contact.radius)
        if any(np.float32(b.soft_contact_width) > radius for b in self.bodies):
            raise ValueError("soft_contact_width exceeds the contact radius")

    def validate(self):
        from enjade.common import runtime as gpu
        from enjade.model.mesh import (
            arange,
            concatenate,
            tensor,
            validate_into,
        )

        n = len(self.rest)
        if self.fem_reference is not None:
            count = self.mpm.fem_count if self.mpm is not None else self.soft_vertex_count
            if self.fem_reference.shape != (count, 3) or not np.isfinite(self.fem_reference).all():
                raise ValueError("Expected finite material positions for each FEM vertex")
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
            programs().model.preparation.validate.float32(
                rest.as_cute(0), error.as_cute(0), float("-inf"), float("inf"), 0,
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )
        if len(self.planes):
            plane_tensor = tensor(self.planes, gpu.float32)
            programs().model.preparation.validate_planes(
                plane_tensor.as_cute(1), error.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
            )
        data = self.data
        excluded = data.excluded_body_pairs
        if excluded is not None and len(excluded):
            if excluded.shape[1:] != (2,) or str(excluded.dtype) != "int32":
                raise ValueError("Expected int32 excluded body pairs")
        ordinary = (
            data.particle_flags,
            data.tri_indices,
            data.tri_poses,
            data.tri_areas,
            data.tri_materials,
            data.tet_indices,
            data.tet_poses,
            data.tet_materials,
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
            if dtype not in (np.int32, np.int64, np.float32, np.float64):
                checked = tensor(value, gpu.float32)
            else:
                checked = tensor(value)
            if not checked.numel():
                continue
            validate_into(checked, error, lower, upper, binary)
        for value, width, minimum, label in (
            (self.data.tri_indices, 3, 0, "tri_indices"),
            (self.data.tet_indices, 4, 0, "tet_indices"),
            (self.data.edge_indices, 4, -1, "edge_indices"),
        ):
            rows = tensor(value, gpu.int32)
            if rows.shape[1:] != (width,):
                raise ValueError(f"Invalid {label} shape")
            if len(rows):
                programs().model.preparation.validate_indices(
                    rows.as_cute(1), validation.as_cute(0), self.soft_vertex_count, minimum,
                    cuda.CUstream(gpu.current_stream().cuda_stream),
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
            expected = concatenate(
                [
                    expected[: self.soft_vertex_count],
                    *(body.device_points() for body in self.bodies),
                ]
            )
        if n:
            vertex_body = self.data.vertex_body
            if vertex_body is None:
                vertex_body = gpu.full(n, -1, dtype=gpu.int32)
            if groups is None:
                groups = arange(n)
            vertex_owners = tensor(vertex_body, gpu.int32)
            body_ranges = tensor(ranges, gpu.int32)
            particle_mass = tensor(self.data.particle_mass, gpu.float32)
            particle_flags = tensor(self.data.particle_flags, gpu.int32)
            rest_tensor = tensor(self.rest, gpu.float32)
            body_groups = tensor(groups, gpu.int32)
            programs().model.preparation.validate_ownership(
                vertex_owners.as_cute(0), body_ranges.as_cute(0), particle_mass.as_cute(0), particle_flags.as_cute(0), rest_tensor.as_cute(1), expected.as_cute(1), body_groups.as_cute(0), error.as_cute(0), self.soft_vertex_count,
                int(self.data.dat_group is not None),
                float(1e-7 * self.units_per_meter),
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )

        if self.bodies:
            for rows in (self.surface_triangles, self.surface_edges[:, 2:]):
                if len(rows):
                    validate_into(tensor(rows, gpu.int32), error, lower=0, upper=n - 1)
        _validate_shell_thickness(data.tri_indices, data.tet_indices, data.collision_thickness,
                                  n, validation, True, compute_max=True)
        metadata = validation.numpy()
        status, missing_edges, invalid_shell = map(int, metadata[:3])
        maximum_thickness = float(metadata[4:6].view(np.float64)[0])
        if status:
            raise ValueError("Invalid model geometry, material, ownership or indices")
        if invalid_shell:
            raise ValueError(
                "Shell collision half-thickness must be positive; use "
                "ShellMaterial.create_model or supply collision_thickness=thickness/2. "
                "Legacy shell models require explicit physical-thickness migration."
            )
        self.valid_edge_count = len(data.edge_indices) - missing_edges
        self.max_collision_thickness = maximum_thickness

    def _material_inputs(self, arrays):
        """Store model inputs only. No Python objects or device addresses."""
        info = dict(assets=self.assets, samples=self.sample_ranges)
        if self.fluid is not None:
            info["fluid"] = asdict(self.fluid.settings)
            arrays["flow_x"] = host_array(self.fluid.positions)
            if self.fluid.velocities is not None:
                arrays["flow_v"] = host_array(self.fluid.velocities)
        if self.strands:
            info["rod"] = [asdict(r.material) for r in self.strands]
            info["strand_names"] = self.strand_names
            info["sides"] = self.rod_sections[1]
            for i, rod in enumerate(self.strands):
                for field in ("x", "R", "pinned", "length", "mass", "inertia", "rest", "v", "omega"):
                    arrays[f"rod_{i}_{field}"] = getattr(rod, field)
            if self.fem_source is not None:
                buf = BytesIO()
                self.fem_source.save(buf)
                arrays["fem_source"] = np.frombuffer(buf.getvalue(), np.uint8)
        if self.surface_pairs is not None:
            arrays["pairs"] = self.surface_pairs.faces
            if self.surface_pairs.shape is not None:
                arrays["pair_shape"] = self.surface_pairs.shape
        if self.bonded is not None:
            info["bonds"] = asdict(self.bonded.law)
            info["layers"] = self.bonded.layers
        m = self.mpm
        if m is not None:
            info["mpm"] = dict(regions=[(n, type(law).__name__, asdict(law)) for n, law in m.regions],
                               settings=asdict(m.settings), surface=m.surface, grid_nodes=m.nodes,
                               particles=m.particle_contacts, fragments=m.fragment_count, skin_ranges=m.skin_ranges)
            if m.point_ids is not None:
                arrays["mpm_point_ids"] = m.point_ids
            for key in ("volume", "material_reference", "labels", "skin_labels"):
                if getattr(m, key) is not None:
                    arrays["mpm_" + key] = host_array(getattr(m, key))
            for key, (_, initial) in zip(m._reset_fields(), m.reset_pairs(), strict=True):
                arrays["mpm_" + key] = host_array(initial)
            if m.ligament is not None:
                for key in ("edges", "law", "roots"):
                    arrays["links_" + key] = getattr(m.ligament, key)
        return info

    def _load_materials(self, info, data):
        self.assets = info.get("assets")
        self.sample_ranges = info.get("samples")
        if self.assets is not None or "mpm" in info:
            from .mesh import tensor

            for name, value in vars(self.data).items():
                if isinstance(value, np.ndarray):
                    setattr(self.data, name, tensor(value, value.dtype.name))
            self.rest = tensor(self.rest, "float32")
        if "fluid" in info:
            from .modeling import STFLIPCfg
            from enjade.solver.stflip import STFLIPSettings

            self.fluid = STFLIPCfg(positions=data["flow_x"], velocities=data.get("flow_v"),
                                   settings=STFLIPSettings(**info["fluid"]))
        if "mpm" in info:
            from .particles import MPMAlgo, MPMClay, MPMMaterial, MPMSand, MPMSettings, MPMSnow

            spec = info["mpm"]
            laws = {cls.__name__: cls for cls in (MPMMaterial, MPMClay, MPMSand, MPMSnow)}
            regions = [(n, laws[kind](**fields)) for n, kind, fields in spec["regions"]]
            m = MPMAlgo(data["mpm_x"], data["mpm_volume"], data["mpm_v"],
                        material=regions[0][1], regions=regions,
                        settings=MPMSettings(**spec["settings"]), fragments=data.get("mpm_labels"))
            if spec.get("grid_nodes") != self._grid_nodes(m):
                raise ValueError("Incompatible MPM grid layout. Rebuild the scene from its source.")
            for key, (live, initial) in zip(m._reset_fields(), m.reset_pairs(), strict=True):
                initial.copy_(data["mpm_" + key])
                live.copy_(initial)
            m.material_reference = tensor(data["mpm_material_reference"], "float32")
            m.point_ids = data.get("mpm_point_ids")
            m.skin_ranges = tuple(map(tuple, spec.get("skin_ranges", ())))
            m.validate_samples(spec["particles"], spec["surface"])
            if "mpm_skin_labels" in data:
                m.skin_labels = tensor(data["mpm_skin_labels"], "int32")
            if "links_edges" in data:
                from .mpm_ligament import Ligament

                m.ligament = Ligament(data["links_edges"], data["links_law"], data["links_roots"])
            m.fragment_count = spec["fragments"]
            self._bind_mpm(m, spec["particles"], spec["surface"])
            m.attached = True
        if "rod" in info:
            from .cosserat import CosseratMaterial, CosseratRod

            laws = info["rod"]
            self.strand_names = tuple(info["strand_names"])
            strands = []
            for i in range(len(self.strand_names)):
                material = CosseratMaterial(**(laws[i] if isinstance(laws, list) else laws))
                prefix = f"rod_{i}_"
                rod = CosseratRod(data[prefix+"x"], frames=data[prefix+"R"], material=material,
                                  pinned=np.flatnonzero(data[prefix+"pinned"]))
                for field in ("length", "mass", "inertia", "rest", "v", "omega"):
                    values = data[prefix+field]
                    if values.shape != getattr(rod, field).shape:
                        raise ValueError("Invalid section data")
                    setattr(rod, field, values)
                rod._initial = rod.x.copy(), rod.R.copy(), rod.rest.copy()
                strands.append(rod)
            self.strands = tuple(strands)
            self.strand_sizes = tuple(len(r.x) for r in strands)
            offset = self.mpm.fem_offset if self.mpm else 0
            radii = np.repeat([.98 * r.material.radius for r in strands], self.strand_sizes)
            self.rod_sections = sum(self.strand_sizes), info["sides"], radii, offset
            if "fem_source" in data:
                self.fem_source = Model.load(BytesIO(data["fem_source"].tobytes()))
            tail = len(self.fem_source.rest) if self.fem_source is not None else 0
            if offset + sum(self.strand_sizes) * info["sides"] + tail != self.soft_vertex_count:
                raise ValueError("Invalid rod topology")
        if "pairs" in data:
            from .surface_pairs import SurfacePairs

            self.surface_pairs = SurfacePairs(data["pairs"], data.get("pair_shape"))
        if "bonds" in info:
            from .cohesion import BondedSheets, CohesiveLaw

            self.bonded = BondedSheets.from_model(self.fem_source or self, info["layers"],
                                                  CohesiveLaw(**info["bonds"]))

    def _require_model_inputs(self):
        # Reserved samples and their live collision mask belong to one World.
        if self.mpm is not None and self.mpm.fracture is not None:
            raise ValueError("Live MPM fracture state requires its original world. "
                             "Use the model compiled before enabling fracture.")

    def save(self, path):
        """Save mesh data, names and model configuration to an NPZ file."""
        self._require_model_inputs()
        arrays = {}
        materials = self._material_inputs(arrays)
        np.savez_compressed(
            path,
            **arrays,
            rest=host_array(self.rest),
            **({"fem_reference": self.fem_reference} if self.fem_reference is not None else {}),
            planes=host_array(self.planes),
            **({"initial_plastic_strain": host_array(self.initial_plastic_strain)}
               if self.initial_plastic_strain is not None else {}),
            metadata=np.array(
                json.dumps(
                    dict(
                        name=self.name, materials=materials,
                        contact=asdict(self.contact),
                        plasticity=asdict(self.plasticity) if self.plasticity else None,
                        body_aliases=self._body_aliases, link_frames=self.link_frames,
                        object_ranges=self._object_ranges,
                        length_unit=self.length_unit,
                        bodies=[body.to_dict() for body in self.bodies],
                        joints=[joint.to_dict() for joint in self.joints],
                    )
                )
            ),
            **{
                k: host_array(v)
                for k, v in vars(self.data).items()
                if v is not None
            },
        )

    def _compact_legacy_surfaces(self):
        data = self.data
        soft = len(self.rest) - sum(len(b.points) for b in self.bodies)
        if soft < 0:
            raise ValueError("Invalid legacy rigid surface ranges")
        keep = list(range(soft))
        start = soft
        for body in self.bodies:
            if body.slot_count > len(body.points):
                raise ValueError("Missing legacy contact slots")
            keep.extend(range(start, start + body.slot_count))
            start += len(body.points)
        self._pack_body_geometry(soft)
        for name in ("particle_mass", "particle_flags", "collision_thickness",
                     "collision_vertex_mask", "dat_group"):
            value = getattr(data, name)
            if value is not None:
                setattr(data, name, value[keep])

    @classmethod
    def load(cls, path):
        """Load a model saved with Model.save."""
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            mesh_data = ModelData(
                tri_indices=data["tri_indices"].copy(),
                tet_indices=data["tet_indices"].copy(),
                particle_mass=data["particle_mass"].copy(),
                collision_thickness=data["collision_thickness"].copy() if "collision_thickness" in data else None,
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
                contact["freeze_friction_limit"] = "both" if contact["freeze_friction_limit"] else "neither"
            model = cls(
                data["rest"].copy(),
                mesh_data,
                data["planes"].copy(),
                ContactSettings(**meta["contact"]),
                meta["name"],
                meta["length_unit"],
                [BodyModel(**body) for body in meta["bodies"]]
                if "bodies" in meta
                else [],
                [JointModel(**joint) for joint in meta["joints"]]
                if "joints" in meta
                else [],
            )
            if "fem_reference" in data:
                model.fem_reference = data["fem_reference"].copy()
            if "initial_plastic_strain" in data:
                model.initial_plastic_strain = data["initial_plastic_strain"].copy()
            if "materials" in meta:
                model._load_materials(meta["materials"], data)
        # Legacy rigid snapshots stored a tessellation even when every
        # contact used a primitive. The old route allocator took the first
        # plane_samples slots of each such body, in primitive order.
        if any(b.analytic_only and len(b.points) for b in model.bodies):
            model._compact_legacy_surfaces()
        if meta.get("plasticity"):
            from enjade.model.materials import Plasticity
            model.plasticity = Plasticity(**meta["plasticity"])
        model._body_aliases = meta.get("body_aliases", {})
        model.link_frames = {k: tuple(v) for k, v in meta.get("link_frames", {}).items()}
        model._object_ranges = meta.get("object_ranges", {})
        model.validate()
        return model

    @classmethod
    def mesh(
        cls,
        positions,
        triangles=(),
        tets=(),
        mass: float | np.ndarray | Tensor = 0.001,
        membrane=None,
        solid=(1e5, 0.3, 0.0),
        bending=None,
        pinned=(),
        planes=(),
        contact=None,
        name="world",
        bodies=(),
        mpm=None,
        mpm_surface_vertices=None,
        mpm_surface_triangles=None,
        plasticity: Plasticity | None = None,
        joints=None,
        collision_thickness=None,
        omit_nonmanifold_hinges=False,
        *, fluid=None,
    ):
        q = array(positions, 3)
        tri, tet = array(triangles, 3, np.int32), array(tets, 4, np.int32)
        if len(tet) and not len(tri):
            from enjade.model.mesh import tet_boundary

            tri = tet_boundary(tet)
        if membrane is None:
            membrane = (0.0, 0.0, 0.0) if len(tet) else (20.0, 20.0, 0.0)
        if bending is None:
            bending = (0.0, 0.0) if len(tet) else (1e-4, 0.0)
        n = len(q)
        if collision_thickness is None:
            if len(tri) and not len(tet):
                raise ValueError(
                    "Shell meshes require collision_thickness=thickness/2; "
                    "use ShellMaterial.create_model for physical shell inputs."
                )
            if len(tri):
                from enjade.common import runtime as gpu

                shell_error = gpu.zeros(6, dtype=gpu.int32)
                _validate_shell_thickness(tri, tet, gpu.zeros(n), n, shell_error, False)
                if int(shell_error.numpy()[2]):
                    raise ValueError(
                        "Shell meshes require collision_thickness=thickness/2; "
                        "use ShellMaterial.create_model for physical shell inputs."
                    )
            collision_thickness = 0.0
        from enjade.common import runtime as gpu
        from enjade.model.mesh import broadcast, pins, tensor

        q, tri, tet = (
            tensor(q, gpu.float32),
            tensor(tri, gpu.int32),
            tensor(tet, gpu.int32),
        )
        error = gpu.zeros(1, dtype=gpu.int32)
        for rows in (tri, tet):
            if len(rows):
                programs().model.preparation.validate_indices(
                    rows.as_cute(1), error.as_cute(0), n, 0,
                    cuda.CUstream(gpu.current_stream().cuda_stream),
                )
        if int(error.numpy()[0]):
            raise ValueError("Mesh index out of range or repeated vertex")
        E, nu, kd = solid
        if E < 0 or not -1 < nu < 0.5 or kd < 0:
            raise ValueError("Invalid isotropic solid coefficients")
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        flags = pins(n, pinned)
        data = ModelData(
            particle_mass=mass
            if isinstance(mass, Tensor)
            else gpu.full(n, float(mass))
            if np.ndim(mass) == 0
            else tensor(mass, gpu.float32),
            collision_thickness=(gpu.full(n, float(collision_thickness))
                if np.ndim(collision_thickness) == 0 and not isinstance(collision_thickness, Tensor)
                else tensor(collision_thickness, gpu.float32)),
            particle_flags=flags,
            tri_indices=tri,
            tri_materials=broadcast([*membrane, 0, 0], len(tri)),
            tet_indices=tet,
            tet_materials=broadcast([mu, lam, kd], len(tet)),
        )
        MeshGeometryAlgo(data).prepare(q, omit_nonmanifold_hinges=omit_nonmanifold_hinges)
        data.edge_bending_properties = broadcast(bending, len(data.edge_indices))
        model = cls(q, data, array(planes, 4), contact or ContactSettings(), name)
        model.plasticity = plasticity
        model.fluid = fluid
        if bodies:
            model = model.with_bodies(bodies, joints=joints)
        elif joints is not None:
            model = model.with_joints(joints)
        if mpm is not None:
            model.add_mpm(mpm, mpm_surface_vertices, mpm_surface_triangles)
        elif mpm_surface_vertices is not None or mpm_surface_triangles is not None:
            raise ValueError("An MPM material is required for an MPM surface")
        elif not bodies and joints is None:
            model.validate()
        return model


def cloth(resolution=9, size=0.24, height=0.2, pinned=True, ground=True, thickness=1e-3):
    """Build a square cloth with resolution vertices per side. Lengths are in metres."""
    from enjade.model.mesh import grid

    if resolution < 2 or size <= 0:
        raise ValueError("Expected positive size and at least two nodes")
    q, faces = grid((-size / 2, -size / 2, height), resolution, size, alternating=False)
    return Model.mesh(
        q,
        faces,
        mass=0.02 / len(q),
        collision_thickness=0.5 * thickness,
        pinned=[0, resolution - 1] if pinned else [],
        planes=[(0, 0, 1, 0)] if ground else [],
        name="cloth",
    )


def tetrahedron(height=0.15):
    """Build a single tetrahedral element above a horizontal plane."""
    q = np.array(
        [[0, 0, height], [0.06, 0, height], [0, 0.06, height], [0, 0, height + 0.06]],
        np.float32,
    )
    return Model.mesh(
        q,
        [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
        [(0, 1, 2, 3)],
        mass=0.005,
        membrane=(0, 0, 0),
        bending=(0, 0),
        planes=[(0, 0, 1, 0)],
        name="tet",
    )
