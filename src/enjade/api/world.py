"""Per-world state, device views, and explicit host snapshots."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypeGuard, TypeVar, overload

import numpy as np
import numpy.typing as npt
from cutlass import cute
from kCuteDSL.core import allow_host_comm
from typing_extensions import disjoint_base

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import contact_kernels, core_kernels
from enjade.core.contracts import Interaction
from enjade.core.data import IntegrationData
from enjade.core.domain import Generation, MotionSamples
from enjade.core.entity import Entity, local_range
from enjade.core.fields.spec import Field
from enjade.core.layout.contact_data import ContactSites
from enjade.core.layout.mesh import tensor, validate_array, validate_elasticity
from enjade.core.lifecycle import StreamOrder, ordered
from enjade.core.state import Lifetime, StateRecord
from enjade.domains.fem import FEMDomain
from enjade.domains.fluid import FluidDomain
from enjade.domains.mpm import MPMDomain
from enjade.domains.rigid import RigidDomain
from enjade.execution.settings import validate_contact_binding
from enjade.interactions.contact import ContactModel, contact_models

if TYPE_CHECKING:
    from enjade.api.initialization import InitializationAlgo
    from enjade.api.model import Model
    from enjade.core.budget import MeshBudget
    from enjade.core.layout.assembly_data import PlaneHistoryData, PlaneStateData
    from enjade.core.layout.contact_data import ContactHistoryData
    from enjade.core.layout.joint_data import JointData
    from enjade.core.layout.plan import CompactMaterialData
    from enjade.core.layout.rigid_data import RigidBodyStateData
    from enjade.core.search import MeshSearch, PageCache
    from enjade.domains.fem.rod import RodState
    from enjade.domains.fluid.stflip import FlowState
    from enjade.solver.assembly.local_step import CompactLocalData


def _is_scalar(value: object) -> TypeGuard[gpu.Scalar]:
    return isinstance(value, (int, float, np.generic))


def _pack_fields(
    header: npt.NDArray[np.int32],
    buffers: list[gpu.Tensor],
    offset: int,
    dtype: str,
    fields: tuple[tuple[int, gpu.Tensor | npt.ArrayLike | None], ...],
):
    """Record absolute offsets into a single packed integer or scalar array."""
    for field, values in fields:
        if values is not None:
            flat = (
                gpu.full(1, values, dtype=dtype)
                if _is_scalar(values)
                else tensor(values, dtype).view(-1)
            )
            header[field] = offset
            buffers.append(flat)
            offset += len(flat)
    return offset


type RigidGeometryCache = dict[
    int | None, list[tuple[tuple[npt.NDArray[np.generic], ...], gpu.Tensor, gpu.Tensor]]
]


class RuntimeBatch(StateRecord, lifetime=Lifetime.SOLVER):
    worlds: list[World[gpu.Tensor]]
    size: int
    local_data: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
    plane_data: PlaneStateData[gpu.Tensor]
    contact_history: ContactHistoryData[gpu.Tensor]
    contact_inputs: gpu.Tensor
    rigid_data: RigidBodyStateData[gpu.Tensor] | None
    joint_data: JointData[gpu.Tensor] | None
    integration: IntegrationData[gpu.Tensor]
    planes: gpu.Tensor
    degrees: gpu.Tensor
    cursor: gpu.Tensor
    rigid_geometry_cache: RigidGeometryCache

    def prepare_materials(self):
        from enjade.core.layout.plan import CompactMaterialData

        model = self.worlds[0].model
        return CompactMaterialData.prepare(
            self.integration,
            worlds=len(self.worlds),
            tri_count=len(model.data.tri_indices),
            edge_count=len(model.data.edge_indices),
            valid_edges=model.valid_edge_count,
            tetrahedra=len(model.data.tet_indices),
        )

    def validate_bindings(self) -> None:
        super().validate_bindings()
        for i, world in enumerate(self.worlds):
            if bool(world.model.bodies) != (self.rigid_data is not None):
                raise RuntimeError("Rigid layout does not match the world")
            if bool(world.model.joints) != (self.joint_data is not None):
                raise RuntimeError("Joint layout does not match the world")
            if self.rigid_data is not None:
                if world.body_force.data_ptr() != self.rigid_data.force[i].data_ptr():
                    raise RuntimeError("Solver lost the world's body force buffer")
                if world.body_target.data_ptr() != self.rigid_data.target[i].data_ptr():
                    raise RuntimeError("Solver lost the world's kinematic target")
            if self.joint_data is not None and (
                world.joint_control.data_ptr() != self.joint_data.control[i].data_ptr()
            ):
                raise RuntimeError("Solver lost the world's joint control buffer")

    def __init__(self, worlds: list[World[gpu.Tensor]]):
        self.worlds = worlds
        self.rigid_data = None
        self.joint_data = None
        # Each execution lane owns one world. The scheduler batches lanes.
        (w,) = worlds
        self.size = len(worlds)
        n = w.n
        self.planes = w.planes.view(1, *w.planes.shape)
        self.degrees = w.degrees.view(1, n + 1)
        self.cursor = w.cursor.view(1, n)
        self.integration = IntegrationData()
        self.integration.integers = w.integers.view(self.size, w.ni)
        self.integration.scalars = w.scalars.view(self.size, w.nf)
        self.integration.positions = w.position_data.view(self.size, n, 3)
        self.integration.trial = w.trial.view(self.size, n, 3)
        self.integration.anchor = w.anchor.view(self.size, n, 3)
        self.integration.displacement = w.displacement.view(self.size, n, 3)
        self.integration.factors = w.factors.view(self.size, n)
        self.integration.velocity = w.velocity.view(1, n, 3)
        self.integration.force = w.force.view(1, n, 3)
        self.integration.target = w.target.view(1, n, 3)
        self.integration.gravity = w.gravity.view(1, 3)
        self.integration.status = w.count.view(1, 3)
        self.integration.settings = w.settings.view(1, *w.settings.shape)


WorldTensor = TypeVar("WorldTensor", gpu.Tensor, cute.Tensor)


@disjoint_base
class World[WorldTensor: (gpu.Tensor, cute.Tensor)](
    StateRecord,
    lifetime=Lifetime.WORLD,
    conditional=(
        "body_anchor body_force body_pose body_prior body_rotation_rate body_target body_trial "
        "body_velocity contact_slot_area_weight initial_control joint_control joint_error joint_multiplier "
        "joint_state plastic_strain"
    ),
):
    stream_order: StreamOrder
    using_ccd: bool
    cloth_fb: bool
    frames: int = 0
    domain_generation: Generation
    domains: tuple[FEMDomain | MPMDomain | RigidDomain | FluidDomain, ...]
    interactions: tuple[Interaction, ...] = ()
    rod: RodState | None = None
    flow: FlowState | None = None
    _body_goals: dict[int, npt.NDArray[np.float32]]
    #: Independent model owned by this environment.
    model: Model
    cap: int
    candidate_storage: gpu.Tensor
    scratch_storage: dict[str, gpu.Tensor]
    binding_undo: list[tuple[gpu.Tensor, gpu.Tensor]] | None = None
    #: Total number of vertices, including rigid surface vertices.
    n: int
    ni: int
    nf: int
    initial_dt: float
    material_revision: int
    preparation: InitializationAlgo
    input_key: int | None
    contact_sites: ContactSites | None
    header: npt.NDArray[np.int32]
    integers: WorldTensor
    scalars: WorldTensor
    plastic_strain: gpu.Tensor
    position_data: WorldTensor
    trial: WorldTensor
    anchor: WorldTensor
    displacement: WorldTensor
    factors: gpu.Tensor
    initial: tuple[gpu.Tensor, gpu.Tensor]
    target: WorldTensor
    velocity: WorldTensor
    force: gpu.Tensor
    gravity: gpu.Tensor
    rest: gpu.Tensor
    planes: gpu.Tensor
    collision_padding: float
    settings: gpu.Tensor
    count: gpu.Tensor
    degrees: gpu.Tensor
    cursor: gpu.Tensor
    trees: list[tuple[gpu.Tensor, list[gpu.Tensor]]]
    tree_specs: list[tuple[int, int, tuple[int, ...]]]
    contact_models: frozenset[ContactModel]
    analytic_refresh: bool = False
    rigid_batch: bool = False
    mesh_budget: MeshBudget | None = None
    contact_grid: int | None = None
    contact_cache: PageCache | None = None
    contact_schedule: MeshSearch | None = None
    contact_history: ContactHistoryData[gpu.Tensor] | None
    plane_history: PlaneHistoryData[gpu.Tensor] | None
    plane_table: gpu.Tensor
    contact_slot_area_weight: gpu.Tensor
    body_dofs: int
    body_attached: bool
    joints_attached: bool
    body_pose: gpu.Tensor
    body_prior: gpu.Tensor
    body_target: WorldTensor
    body_trial: gpu.Tensor
    body_anchor: gpu.Tensor
    body_force: gpu.Tensor
    body_velocity: WorldTensor
    body_rotation_rate: gpu.Tensor
    initial_control: gpu.Tensor
    joint_control: gpu.Tensor
    joint_state: gpu.Tensor
    joint_multiplier: gpu.Tensor
    joint_error: gpu.Tensor
    contact_dofs: int | None
    cache_capacity: int
    default_candidates: int
    candidate_capacity: int

    @property
    def has_solid(self):
        """Rigid bodies can have inertia and joints without any mesh vertices."""
        return self.model.has_solid

    @property
    def response_grid(self):
        schedule = self.contact_schedule or self.contact_cache
        if schedule is not None:
            return schedule.response_grid
        if self.contact_grid is not None:
            assert self.mesh_budget is not None
            return self.mesh_budget.response_grid(self.contact_grid)
        return None

    def contact_topology(
        self: World[gpu.Tensor],
        triangles: gpu.Tensor,
        edges: gpu.Tensor,
        error: gpu.Tensor,
    ):
        n = self.n
        from enjade.core import prepare as device

        if n + len(edges) + len(triangles) >= 2**31:
            raise ValueError("ContactAlgo feature IDs exceed int32")
        if not len(edges) and not len(triangles):
            return gpu.full(3, n, dtype=gpu.int32)
        keys = self.scratch("contact_keys", (len(edges), 2), gpu.uint32)
        features = self.scratch(
            "contact_features", (3 + 3 * len(triangles),), gpu.int32
        )
        if len(edges):
            core_kernels().layout.mesh_init.kernel.topology_keys(
                edges.as_cute(1), keys.as_cute(1), gpu.current_stream().native_handle
            )
        ordering = device.order(
            keys,
            out=self.scratch("contact_order", (len(edges),), gpu.int32),
            scratch=self.scratch,
        )
        core_kernels().layout.mesh_init.kernel.topology_features(
            triangles.as_cute(1),
            keys.as_cute(1),
            ordering.as_cute(0),
            features.as_cute(0),
            error.as_cute(0),
            n,
            gpu.current_stream().native_handle,
        )
        return features

    def prepare_inputs(self: World[gpu.Tensor], positions: gpu.Tensor):
        from enjade.api.model import contact_capacity
        from enjade.core import prepare as device
        from enjade.core.layout.mesh import concatenate

        model = self.model
        n = self.n
        triangles, edges = model.collision_surfaces()
        tri = tensor(triangles, gpu.int32)
        edge = tensor(edges, gpu.int32)
        mask = model.collision_vertex_mask
        vertices = self.scratch("contact_vertices", (n,), gpu.int32)
        # One summary for the packed layout. The prefix used to compact
        # vertices also determines the contact budget.
        meta = self.scratch("contact_meta", (4,), gpu.int32).zero_()
        stream = gpu.current_stream().native_handle
        if n:
            kernels = core_kernels().layout.mesh_init.kernel
            prefix = self.scratch("contact_prefix", (n,), gpu.int32).copy_(mask)
            device.scan(prefix, inplace=True, scratch=self.scratch)
            kernels.contact_counts(
                prefix.as_cute(0), meta.as_cute(0), model.soft_vertex_count, stream
            )
            core_kernels().layout.mesh_init.kernel.pack_vertices(
                mask.as_cute(0),
                prefix.as_cute(0),
                vertices.as_cute(0),
                meta.as_cute(0),
                3,
                stream,
            )
        features = self.contact_topology(tri, edge, meta[2:3])
        with allow_host_comm(
            reason="Validate body and mesh counts before allocating a World"
        ):
            summary = meta.numpy(expected=np.int32)
        if summary[2] & 1:
            raise ValueError("Collision edge features must be unique")
        if summary[2] & 2:
            raise ValueError("Triangle edge is missing from collision topology")
        dofs = model.contact_dofs_from_counts(summary)
        self.cap = model.contact.capacity or contact_capacity(dofs, 1024, 8)
        if model.contact.reference_area > 0:
            area, component, tri_offsets, tri_inc = model.contact_areas()
        else:
            area, component = gpu.ones(1), gpu.empty(0, dtype=gpu.int32)
            tri_offsets = tri_inc = component
        header = np.zeros(65, dtype=np.int32)
        header[Field.contact_area_enabled] = int(model.contact.reference_area > 0)
        header[Field.preserve_contact_force] = int(not model.contact.force_decay)
        from enjade.api.model import CONTACT_FORMS

        # Signed law code travels with each line-search payload. Negative freezes the friction radius.
        law = CONTACT_FORMS[model.contact.normal_form]
        freeze = model.contact.freeze_friction_limit
        header[Field.contact_normal_form] = (
            -law if freeze in ("assembly", "both") else law
        )
        header[Field.freeze_friction_recovery] = int(freeze in ("recovery", "both"))
        header[:4] = [n, int(not model.contact.rigid_dat), 0, 0]
        if model.rod_sections is not None:
            count, width, _, start = model.rod_sections
            header[Field.section_start : Field.section_width + 1] = (
                start,
                start + count * width,
                width,
            )
        header[Field.body_count] = len(model.bodies)
        header[Field.soft_vertex_count] = model.soft_vertex_count
        header[Field.mesh_width : Field.plane_width + 1] = np.asarray(
            model.contact.widths(), np.float32
        ).view(np.int32)

        integers: list[gpu.Tensor] = []
        floats: list[gpu.Tensor] = []
        ni = self._pack_topology(
            header,
            integers,
            tri,
            edge,
            tri_offsets,
            tri_inc,
            component,
            mask,
            vertices,
            features,
        )
        nf = self._pack_scalars(header, floats, area, positions)
        contact_sites = None
        if model.analytic_collision:
            contact_sites = self._pack_shapes(
                header,
                integers,
                floats,
                ni,
                nf,
                tri,
                len(edges),
                mask,
            )
        ints = concatenate([tensor(header, gpu.int32), *integers])
        ints[Field.collision_vertex_count : Field.collision_vertex_count + 1].copy_(
            meta[3:4]
        )
        scalars = concatenate(floats)
        if model.contact.self_contact and model.analytic_collision:
            self._validate_initial_overlaps(ints, scalars)
        return ints, scalars, header, contact_sites, gpu.tensor(model.rest), dofs

    def _validate_initial_overlaps(self, integers: gpu.Tensor, scalars: gpu.Tensor):
        """Run once per shared input template, before capturing any solver work."""
        from enjade.core.layout.primitive import ROUND_PRIMITIVES

        bodies = self.model.bodies
        if (
            sum(any(p.kind in ROUND_PRIMITIVES for p in b.primitives) for b in bodies)
            < 2
        ):
            return
        # Shape IDs include convex parts even though this check only uses round shapes.
        owners = [
            (i, j) for i, b in enumerate(bodies) for j in range(len(b.collision_shapes))
        ]
        poses = gpu.tensor(
            [[np.r_[b.translation, b.quaternion] for b in bodies]], dtype=gpu.float32
        )
        # Row zero counts all hits. Limit host readback to 16 examples.
        hits = gpu.zeros((17, 3), dtype=gpu.int32)
        contact_kernels().initial_overlap.kernel.initial_overlaps(
            len(owners),
            integers.as_cute(),
            scalars.as_cute(),
            poses.as_cute(),
            hits.as_cute(),
            gpu.current_stream().native_handle,
        )
        with allow_host_comm(
            reason="Report overlapping body pairs during scene validation"
        ):
            rows = hits.numpy()
        count = int(rows[0, 0])
        if not count:
            return

        def label(shape: int):
            body, local = owners[shape]
            return f"{bodies[body].name or 'body'}[{body}] primitive {local}"

        details: list[str] = []
        with allow_host_comm(
            reason="Report overlapping body pairs during scene validation"
        ):
            overlaps = sorted(rows[1 : count + 1].tolist())
        for a, b, bits in overlaps:
            depth = (
                float(np.int32(bits).view(np.float32))
                * 1000
                / self.model.units_per_meter
            )
            details.append(f"{label(a)} vs {label(b)}: {depth:.6g} mm")
        if count > len(details):
            details.append(f"and {count - len(details)} more")
        raise ValueError(
            f"Initial sphere/capsule penetration in {count} pair(s): "
            + "; ".join(details)
            + ". Separate the shapes or set model.data.excluded_body_pairs for intentional overlaps."
        )

    def _contact_flags(self):
        model = self.model
        flags = tensor(model.data.particle_flags, gpu.int32)
        soft = model.soft_vertex_count
        m = model.mpm
        if (
            not model.contact.self_contact
            or not soft
            or (model.contact.soft_self_contact and m is None)
        ):
            return flags
        tagged = flags.clone()
        kernels = core_kernels().layout.mesh_init.kernel
        stream = gpu.current_stream().native_handle
        if not model.contact.soft_self_contact:
            from enjade.core.layout.mesh import arange

            # Label the material connectivity, including interior tet vertices.
            # Neither collision proxies nor the serialized particle flags change.
            parent = arange(soft)
            for cells in (model.data.tri_indices, model.data.tet_indices):
                if len(cells):
                    kernels.components(
                        tensor(cells, gpu.int32).as_cute(1), parent.as_cute(0), stream
                    )
            core_kernels().layout.mesh_init.kernel.tag_components(
                parent.as_cute(0), tagged.as_cute(0), 0, stream
            )
        return tagged

    def _pack_topology(
        self,
        header: npt.NDArray[np.int32],
        integers: list[gpu.Tensor],
        tri: gpu.Tensor,
        edge: gpu.Tensor,
        tri_offsets: gpu.Tensor,
        tri_inc: gpu.Tensor,
        component: gpu.Tensor,
        mask: gpu.Tensor,
        vertices: gpu.Tensor,
        features: gpu.Tensor,
    ):
        model = self.model
        data = model.data
        n = self.n

        widths = np.asarray(
            [body.soft_contact_width for body in model.bodies], dtype=np.float32
        )
        return _pack_fields(
            header,
            integers,
            len(header),
            gpu.int32,
            (
                (Field.particle_flags, self._contact_flags()),
                (Field.tri_indices, data.tri_indices),
                (Field.tet_indices, data.tet_indices),
                (Field.edge_indices, data.edge_indices),
                (Field.tri_offsets, tri_offsets),
                (Field.tri_inc, tri_inc),
                (Field.contact_offsets, gpu.zeros(n + 1, dtype=gpu.int32)),
                (Field.contact_inc, gpu.zeros(4 * self.cap, dtype=gpu.int32)),
                (Field.contact_component, component),
                (Field.surface_tri_indices, tri),
                (Field.surface_edge_indices, edge),
                (Field.vertex_body, data.vertex_body),
                (
                    Field.body_soft_contact_width,
                    widths.view(np.int32) if np.any(widths) else None,
                ),
                (Field.body_collision_filter, self._body_filter()),
                (Field.collision_vertex_mask, mask),
                (Field.dat_group, data.dat_group),
                (Field.collision_vertices, vertices),
                (Field.contact_features, features),
            ),
        )

    def _body_filter(self):
        model = self.model
        exclusions = model.data.excluded_body_pairs
        if not model.joints and (exclusions is None or not len(exclusions)):
            return None
        body_filter = gpu.zeros((len(model.bodies), len(model.bodies)), dtype=gpu.int32)
        if model.joints:
            ids = tensor(
                [[j.parent, j.child, int(j.collide_connected)] for j in model.joints],
                gpu.int32,
            )
            core_kernels().layout.mesh_init.kernel.collision_filter(
                ids.as_cute(1),
                body_filter.as_cute(1),
                gpu.current_stream().native_handle,
            )
        if exclusions is not None and len(exclusions):
            pairs = tensor(exclusions, gpu.int32)
            disabled = gpu.zeros((len(pairs), 3), dtype=gpu.int32)
            disabled[:, :2].copy_(pairs)
            core_kernels().layout.mesh_init.kernel.collision_filter(
                disabled.as_cute(1),
                body_filter.as_cute(1),
                gpu.current_stream().native_handle,
            )
        return body_filter

    def _pack_scalars(
        self,
        header: npt.NDArray[np.int32],
        floats: list[gpu.Tensor],
        area: gpu.Tensor,
        positions: gpu.Tensor,
    ):
        model = self.model
        data = model.data
        return _pack_fields(
            header,
            floats,
            0,
            gpu.float32,
            (
                (Field.particle_mass, data.particle_mass),
                (Field.collision_thickness, data.collision_thickness),
                (Field.old_q, positions),
                (Field.inertia, positions),
                (Field.reference, positions),
                (Field.tri_poses, data.tri_poses),
                (Field.tri_materials, data.tri_materials),
                (Field.tri_areas, data.tri_areas),
                (Field.tet_poses, data.tet_poses),
                (Field.tet_materials, data.tet_materials),
                (Field.edge_bending_properties, data.edge_bending_properties),
                (Field.edge_rest_angle, data.edge_rest_angle),
                (Field.edge_rest_length, data.edge_rest_length),
                (Field.dt, np.float32(self.initial_dt)),
                (Field.dat_eps, np.float32(model.contact.dat_epsilon)),
                (Field.dat_gamma, np.float32(model.contact.dat_gamma)),
                (
                    Field.dat_bound_push,
                    np.float32(model.contact.dat_bound_push * model.units_per_meter),
                ),
                (Field.prior_tri_metric, gpu.zeros((len(data.tri_indices), 3))),
                (Field.prior_edge_angle, gpu.zeros((len(data.edge_indices), 2))),
                (Field.length_scale, np.float32(model.units_per_meter)),
                (Field.contact_area, area),
            ),
        )

    def _pack_shapes(
        self,
        header: npt.NDArray[np.int32],
        integers: list[gpu.Tensor],
        floats: list[gpu.Tensor],
        ni: int,
        nf: int,
        collision_triangles: gpu.Tensor,
        edge_count: int,
        mask: gpu.Tensor,
    ):
        from enjade.core.fields.spec import ShapeField as S

        model = self.model
        geometry_offset = ni
        ni += S.size
        meta = np.zeros(S.size, np.int32)
        shapes, shape_data, vertices = model.pack_shapes()
        shapes = tensor(shapes, gpu.int32)
        shape_data = tensor(shape_data, gpu.float32)
        vertices = tensor(vertices, gpu.float32)
        ranges, faces, corners, points, normals = model.pack_polygon_faces(shape_data)
        proxies, plane = model.geometry_routes()
        contact_sites = ContactSites.build(model, plane, mask)
        radii = gpu.empty(len(shapes))
        core_kernels().layout.mesh_init.kernel.shape_radii(
            shapes.as_cute(1),
            shape_data.as_cute(1),
            vertices.as_cute(1),
            radii.as_cute(0),
            gpu.current_stream().native_handle,
        )
        meta[S.count], meta[S.vertices] = len(shapes), len(vertices)
        meta[S.triangles] = len(collision_triangles) - len(shapes)
        meta[S.face_count], meta[S.corner_count], meta[S.polygon_count] = (
            len(faces),
            len(corners),
            len(points),
        )
        metadata_index = len(integers)
        ni = _pack_fields(
            meta,
            integers,
            ni,
            gpu.int32,
            (
                (S.shapes, shapes),
                (S.proxies, proxies),
                (S.ranges, ranges),
                (S.faces, faces),
                (S.corners, corners),
                (S.plane_map, plane),
            ),
        )
        _pack_fields(
            meta,
            floats,
            nf,
            gpu.float32,
            (
                (S.data, shape_data),
                (S.points, vertices),
                (S.polygon_points, points),
                (S.normals, normals),
                (S.radii, radii),
                (S.contacts, gpu.zeros((self.cap, 12))),
            ),
        )
        tags = self._shape_tags(
            shapes, proxies, radii, collision_triangles[: meta[S.triangles]]
        )
        header[Field.shape_geometry] = geometry_offset
        header[Field.vertex_shape] = ni
        integers.insert(metadata_index, tensor(meta))
        integers.append(tags.view(-1))
        feature_base = len(model.rest) + edge_count + len(collision_triangles)
        shape_count = sum(len(body.collision_shapes) for body in model.bodies)
        if feature_base + shape_count >= 2**31:
            raise ValueError("ContactAlgo feature IDs exceed int32")
        return contact_sites

    def _shape_tags(
        self,
        shapes: gpu.Tensor,
        proxies: gpu.Tensor,
        radii: gpu.Tensor,
        triangles: gpu.Tensor,
    ):
        model = self.model
        tags = gpu.zeros((len(model.rest), 2), dtype=gpu.int32)
        surface_triangles = tensor(triangles, gpu.int32)
        if len(surface_triangles):
            core_kernels().layout.mesh_init.kernel.shape_tags_native(
                surface_triangles.as_cute(1),
                tags.as_cute(1),
                gpu.current_stream().native_handle,
            )
        origins = tensor(
            np.asarray([body.translation for body in model.bodies], dtype=np.float32)
        )
        rest_tensor = tensor(model.rest, gpu.float32)
        core_kernels().layout.mesh_init.kernel.shape_tags_proxy(
            shapes.as_cute(1),
            proxies.as_cute(0),
            radii.as_cute(0),
            origins.as_cute(1),
            rest_tensor.as_cute(1),
            tags.as_cute(1),
            gpu.current_stream().native_handle,
        )
        return tags

    def __init__(
        self: World[gpu.Tensor],
        *,
        _owned_model: Model,
        dt: float,
        gravity: npt.ArrayLike | gpu.Tensor,
        preparation: InitializationAlgo,
        cache_capacity: int,
    ):
        self.cache_capacity = cache_capacity
        self.stream_order = StreamOrder()
        self.preparation = preparation
        self.scratch_storage = {}
        self.frames = 0
        self.using_ccd = self.cloth_fb = self.analytic_refresh = self.rigid_batch = (
            False
        )
        self.body_dofs = 6
        self.body_attached = self.joints_attached = False
        self.plane_history = None
        self.domain_generation = Generation()
        self.rod = self.flow = None
        self.initial_dt = dt
        self.material_revision = 0
        model = self.model = _owned_model
        model.validate()
        # Inputs have the lifetime of the world. Rebinding a solver only
        # changes its views and the representation of kinematic poses.
        self._body_goals = {}
        if model.bodies:
            self.body_force = gpu.zeros((len(model.bodies), 3))
        if model.joints:
            self.initial_control = gpu.tensor(
                [
                    [j.target, j.target_velocity, j.effort, j.kp, j.kd]
                    for j in model.joints
                ],
                dtype=gpu.float32,
            )
            self.joint_control = self.initial_control.clone()
        self.n = len(model.rest)
        if self.n:
            triangles, edges = model.collision_surfaces()
            model.collision_geometry = (
                tensor(triangles, gpu.int32).contiguous(),
                tensor(edges, gpu.int32).contiguous(),
            )
        self.contact_models = contact_models(
            model, bool(self.n) and self._needs_pair_search()
        )
        self.contact_dofs = None
        self.cap = 0
        q_public = tensor(model.rest, gpu.float32)
        v_public = gpu.zeros_like(q_public)
        self.bind_contact_inputs(q_public)
        if model.plasticity is not None:
            initial = model.initial_plastic_strain
            self.plastic_strain = (
                gpu.zeros(max(1, len(model.data.tet_indices)))
                if initial is None
                else tensor(initial, gpu.float32).clone()
            )
        self.position_data = q_public.clone()
        self.trial = q_public.clone()
        self.anchor = q_public.clone()
        self.target = q_public.clone()
        self.velocity = v_public.clone()
        self.force = gpu.zeros_like(q_public)
        self.displacement = gpu.zeros_like(q_public)
        self.factors = gpu.ones(self.n)
        c = model.contact
        self.collision_padding = 2 * model.max_collision_thickness
        self.gravity = tensor(gravity, gpu.float32)
        self.planes = gpu.tensor(
            model.planes if len(model.planes) else np.zeros((1, 4), np.float32)
        )
        self.settings = tensor(
            c.packed(self.collision_padding, model.units_per_meter), gpu.float32
        )
        self.count = gpu.zeros(3, dtype=gpu.int32)
        self.degrees = gpu.zeros(self.n + 1, dtype=gpu.int32)
        self.cursor = gpu.zeros(self.n, dtype=gpu.int32)
        self.trees = []
        self.tree_specs = []
        if self.has_mesh_contact_pairs():
            triangles, edges = model.collision_surfaces()
            for kind, primitives in enumerate((triangles, edges[:, 2:])):
                if not len(primitives):
                    continue
                tree, levels = self.preparation.tree(
                    self.rest,
                    tensor(primitives, gpu.int32),
                    kind,
                )
                nn = len(tree)
                self.trees.append((tree, levels))
                self.tree_specs.append((kind, nn, tuple(len(ids) for ids in levels)))
        self.initial = (q_public.clone(), v_public)
        if model.mpm is not None:
            samples = model.material_slice("mpm")
            self.initial[0][samples].copy_(model.mpm.initial_x)
            self.initial[1][samples].copy_(model.mpm.initial_v)
            self.velocity[samples].copy_(model.mpm.v)
        self.bind_domains()

    def scratch(
        self,
        name: str,
        shape: gpu.Shape,
        dtype: npt.DTypeLike = gpu.float32,
        *,
        sparse: bool = False,
        preserve: bool = False,
    ) -> gpu.Tensor:
        buf = self.scratch_storage.get(name)
        if buf is None or buf.shape != shape or buf.dtype != dtype:
            buf = self.scratch_storage[name] = gpu.empty(
                shape, dtype=dtype, sparse=sparse
            )
        elif preserve and self.binding_undo is not None:
            self.binding_undo.append((buf, buf.clone()))
        return buf

    def bind_contact_inputs(self: World[gpu.Tensor], q_public: gpu.Tensor):
        from enjade.api.model import contact_capacity

        model = self.model
        if not self.has_solid:
            self.input_key = None
            self.rest, self.contact_sites = q_public, None
            self.header = np.empty(0, np.int32)
            ints, floats = gpu.empty(0, dtype="int32"), gpu.empty(0)
        else:
            templates = self.preparation.input_templates
            key = self.preparation.identify(model, q_public, self.initial_dt)
            self.input_key = key
            template = templates.get(key)
            if template is None:
                template = self.prepare_inputs(q_public)
                self.preparation.statistics["inputs"] += 1
                templates[key] = template
            ints, floats, header, self.contact_sites, self.rest, self.contact_dofs = (
                template
            )
            self.cap = model.contact.capacity or contact_capacity(
                self.contact_dofs, 1024, 8
            )
            self.header = header.copy()
        self.ni, self.nf = (len(ints), len(floats))
        # Candidate records follow the packed geometry. Only the prefix is
        # public, so snapshots and rollback never copy the transient queue.
        self.default_candidates = 0
        if self.ni:
            features = self.contact_dofs
            assert features is not None
            corners = 0
            if (
                model.bodies
                and model.soft_vertex_count
                and self.has_mesh_contact_pairs()
            ):
                tri, edge = model.collision_surfaces()
                corners = 3 * len(tri) + 2 * len(edge)
            self.default_candidates = contact_capacity(
                max(features, corners), 32768, 32
            )
        self.scalars = floats.clone()
        self.contact_history = None
        if self.ni and self.header[Field.contact_area_enabled]:
            self.contact_slot_area_weight = gpu.ones(self.cap)
        self.bind_candidates(ints)

    def bind_candidates(self: World[gpu.Tensor], ints: gpu.Tensor):
        self.candidate_capacity = (
            (self.cache_capacity or self.default_candidates) if self.ni else 0
        )
        tail = 5 * self.candidate_capacity
        self.candidate_storage = gpu.empty(
            self.ni + tail, dtype=gpu.int32, sparse=tail >= 5 * (1 << 18)
        )
        self.integers = self.candidate_storage[: self.ni].copy_(ints)

    @ordered
    def set_body_target(
        self: World[gpu.Tensor],
        body: int | str,
        translation: npt.ArrayLike,
        quaternion: npt.ArrayLike,
    ):
        """Set a kinematic goal by body name or ID. Quaternion order is w, x, y, z."""
        if isinstance(body, str):
            body = self.model.body_id(body)
        if (
            not 0 <= body < len(self.model.bodies)
            or self.model.bodies[body].mode != "kinematic"
        ):
            raise ValueError("Body target requires a kinematic body ID")
        if not self.body_attached:
            raise RuntimeError(
                "Body targets require a simulation with active rigid bodies"
            )
        pose = np.r_[
            np.asarray(translation).reshape(3), np.asarray(quaternion).reshape(4)
        ].astype(np.float32)
        if not np.isfinite(pose).all() or not np.isclose(
            np.linalg.norm(pose[3:]), 1.0, rtol=0, atol=1e-6
        ):
            raise ValueError(
                "Body target requires a finite position and unit quaternion (w,x,y,z)"
            )
        self._write_body_goal(self.body_target[body], pose)
        self._body_goals[body] = pose

    @staticmethod
    def _write_body_goal(target: gpu.Tensor, pose: npt.NDArray[np.float32]):
        if target.shape[-1] == 12:
            from enjade.core.layout.body_model import rotation

            target.copy_(np.r_[pose[:3], rotation(pose[3:]).T.ravel()])
        else:
            target.copy_(pose)

    def bind_body_target(self: World[gpu.Tensor], target: gpu.Tensor) -> None:
        # Host commands are always xyz + wxyz. The solver may store a
        # column-major matrix instead. Never round-trip an affine matrix.
        if self.body_attached and self.body_target.shape == target.shape:
            target.copy_(self.body_target)
        else:
            for body, pose in self._body_goals.items():
                self._write_body_goal(target[body], pose)
        self.body_target = target

    @ordered
    def set_joint_control(
        self,
        joint: int | str,
        *,
        target: float | None = None,
        velocity: float | None = None,
        effort: float | None = None,
        kp: float | None = None,
        kd: float | None = None,
    ):
        """Set drive inputs by joint name or ID. Unspecified fields keep their values.

        Targets use radians for revolute joints and model length units for
        prismatic joints. No limits or effort saturation are applied.
        """
        joint_id = self.driven_joint_id(joint)
        values = (target, velocity, effort, kp, kd)
        for col, value in enumerate(values):
            if value is not None and (
                not np.isfinite(value)
                or abs(value) > np.finfo(np.float32).max
                or (col >= 3 and value < 0)
            ):
                raise ValueError(
                    "Control values must be finite float32 and gains nonnegative"
                )
        for col, value in enumerate(values):
            if value is not None:
                self.joint_control[joint_id, col] = float(value)

    def driven_joint_id(self, joint: int | str) -> int:
        if isinstance(joint, str):
            joint = self.model.joint_id(joint)
        if not 0 <= joint < len(self.model.joints) or self.model.joints[
            joint
        ].kind not in ("revolute", "prismatic"):
            raise ValueError("Control requires a revolute/prismatic joint ID")
        if not self.joints_attached:
            raise RuntimeError("Joint controls require a simulation with active joints")
        return joint

    @ordered
    def joint_snapshot(self: World[gpu.Tensor]) -> dict[str, np.ndarray]:
        """Accepted coordinates plus separate trial/anchor constraint diagnostics."""
        if not self.model.joints:
            return {}
        if not self.joints_attached:
            raise RuntimeError("Joint state requires a simulation with active joints")
        if not self.body_attached:
            raise RuntimeError(
                "Body state requires a simulation with active rigid bodies"
            )
        affine = self.body_dofs == 12
        with allow_host_comm(
            reason="Export joint controls and state to the requested host snapshot"
        ):
            result = {
                "state": self.joint_state.numpy(),
                "control": self.joint_control.numpy(),
                "multiplier": self.joint_multiplier.numpy(),
                "error": self.joint_error.numpy(),
            }
        for state, pose_data in (
            ("trial", self.body_trial),
            ("anchor", self.body_anchor),
        ):
            with allow_host_comm(
                reason="Export joint controls and state to the requested host snapshot"
            ):
                poses = pose_data.numpy()
            result[state + "_residual"] = np.array(
                [
                    j.affine_joint_residual(poses)
                    if affine
                    else j.joint_geometry(poses)[0]
                    for j in self.model.joints
                ]
            )
        return result

    @ordered
    def body_snapshot(self: World[gpu.Tensor]) -> dict[str, npt.NDArray[np.float32]]:
        """Explicit host export; no synchronization in the solver path."""
        if not self.model.bodies:
            return {}
        if not self.body_attached:
            raise RuntimeError(
                "Body state requires a simulation with active rigid bodies"
            )
        affine = self.body_dofs == 12
        with allow_host_comm(
            reason="Export body pose and velocity to the requested host snapshot"
        ):
            result: dict[str, npt.NDArray[np.float32]] = {
                "pose": self.body_pose.numpy(expected=np.float32),
                "trial": self.body_trial.numpy(expected=np.float32),
                "anchor": self.body_anchor.numpy(expected=np.float32),
                "velocity": self.body_velocity.numpy(expected=np.float32),
            }
        if affine:
            result["rotation_rate"] = (
                result["velocity"][:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1).copy()
            )
        else:
            with allow_host_comm(
                reason="Export body pose and velocity to the requested host snapshot"
            ):
                result["rotation_rate"] = self.body_rotation_rate.numpy(
                    expected=np.float32
                )
        return result

    @staticmethod
    def _witness_points(
        poses: npt.NDArray[np.float32],
        owners: npt.NDArray[np.signedinteger],
        local: npt.NDArray[np.float32],
    ):
        """Evaluate stored local material points without rigidifying affine poses."""
        from enjade.core.layout.body_model import pose_axes

        selected = poses[owners]
        return selected[:, :3] + np.einsum("nij,nj->ni", pose_axes(selected), local)

    @overload
    def contact_snapshot(
        self: World[gpu.Tensor],
        /,
        *,
        forces_only: bool = False,
        device: Literal["cpu"] = "cpu",
    ) -> dict[str, npt.NDArray[np.number]]: ...
    @overload
    def contact_snapshot(
        self: World[gpu.Tensor],
        /,
        *,
        forces_only: bool = False,
        device: Literal["cuda"],
    ) -> dict[str, gpu.Tensor]: ...
    @overload
    def contact_snapshot(
        self: World[gpu.Tensor], /, *, forces_only: bool = False, device: str
    ) -> dict[str, gpu.Tensor] | dict[str, npt.NDArray[np.number]]: ...

    @ordered
    def contact_snapshot(
        self: World[gpu.Tensor], *, forces_only: bool = False, device: str = "cpu"
    ):
        """Sorted NumPy snapshot on CPU, or borrowed native slot views on CUDA.

        CUDA tensors implement DLPack and as_cute(). Use rows[:control[1]]
        with nonnegative slot IDs for mesh contacts, plane_active for planes.
        State stores unscaled force xyz and (mesh only) normal xyz.
        Views change on replay and must be rebound after a rebuild.
        Full CPU snapshots include the committed positive-side position and
        the relative tangential displacement over the last step in model units.
        """
        if device == "cuda":
            views: dict[str, gpu.Tensor] = {}
            history = self.contact_history
            if history is not None:
                views.update(
                    rows=history.rows,
                    control=history.control,
                    keys=history.keys,
                    ids=history.ids,
                    weights=history.weights,
                    state=history.state,
                    lam=history.state[:, :3],
                    normals=history.state[:, 4:7],
                )
                if not forces_only:
                    views["data"] = history.data
                if self.model.contact.reference_area > 0:
                    views["area_weight"] = self.contact_slot_area_weight
            plane = self.plane_history
            if plane is not None:
                views.update(
                    plane_active=plane.active,
                    plane_state=plane.state,
                    planes=self.plane_table,
                )
                if self.model.contact.reference_area > 0:
                    start = self.header[Field.contact_area]
                    views["plane_area"] = self.scalars[start : start + self.n]
            return views
        if device != "cpu":
            raise ValueError("contact_snapshot device must be cpu or cuda")
        out: dict[str, npt.NDArray[np.number]] = {
            name: np.empty((0, width), dtype=dtype)
            for name, width, dtype in (
                ("keys", 2, np.int32),
                ("ids", 4, np.int32),
                ("weights", 4, np.float32),
                ("normals", 3, np.float32),
                ("params", 7, np.float32),
                ("slip", 3, np.float32),
                ("position", 3, np.float32),
                ("lam", 3, np.float32),
            )
        }
        if self.contact_history is not None:
            history = self.contact_history
            with allow_host_comm(
                reason="Collect active contact rows for the requested host snapshot"
            ):
                count = int(history.control[1].item())
            if count:
                with allow_host_comm(
                    reason="Collect active contact rows for the requested host snapshot"
                ):
                    slots = history.rows[:count].numpy().astype(np.int64)
                slots = slots[slots >= 0]
                count = len(slots)
                with allow_host_comm(
                    reason="Collect active contact rows for the requested host snapshot"
                ):
                    state = history.state.numpy(expected=np.float32)[slots]
                    contact_ids = history.ids.numpy()[:, slots].T.astype(
                        np.int32, copy=True
                    )
                    out.update(
                        keys=history.keys.numpy(expected=np.int32)[:, slots].T.copy(),
                        ids=contact_ids,
                        weights=history.weights.numpy(expected=np.float32)[
                            :, slots
                        ].T.copy(),
                        normals=state[:, 4:7],
                        lam=state[:, :3],
                        params=np.zeros((count, 7), np.float32),
                        slip=np.zeros((count, 3), np.float32),
                    )
                if not forces_only:
                    with allow_host_comm(
                        reason="Collect active contact rows for the requested host snapshot"
                    ):
                        data = history.data.numpy(expected=np.float32)[
                            :, slots
                        ].T.copy()
                        settings = self.settings.numpy(expected=np.float32)
                    params = out["params"]
                    params[:, 1] = data[:, 12]
                    params[:, 2] = settings[3]
                    params[:, 4] = settings[4]
                    params[:, 5] = data[:, 15]
                    # The solver stores the prior weighted separation at the
                    # frozen witnesses. Analytic IDs alone only route the loads.
                    with allow_host_comm(
                        reason="Collect active contact rows for the requested host snapshot"
                    ):
                        points = self.position_data.numpy(expected=np.float32)[
                            contact_ids.clip(min=0)
                        ]
                    if data.shape[1] >= 32:
                        owners = data[:, 16:20].astype(np.int32) - 1
                        mask = owners >= 0
                        if mask.any():
                            with allow_host_comm(
                                reason="Collect active contact rows for the requested host snapshot"
                            ):
                                points[mask] = self._witness_points(
                                    self.body_pose.numpy(expected=np.float32),
                                    owners[mask],
                                    data[:, 20:32].reshape(-1, 4, 3)[mask],
                                )
                    weights = np.where(contact_ids >= 0, out["weights"], 0)
                    out["position"] = np.einsum(
                        "ij,ijk->ik", weights.clip(min=0), points
                    )
                    separation = np.einsum("ij,ijk->ik", weights, points)
                    out["slip"] = separation - data[:, :3]
                    depth = data[:, 15] - np.einsum(
                        "ij,ij->i", out["normals"], separation
                    )
                    params[:, 3] = np.maximum(depth, 0)
                if self.model.contact.reference_area > 0:
                    with allow_host_comm(
                        reason="Collect active contact rows for the requested host snapshot"
                    ):
                        area = self.contact_slot_area_weight.numpy(expected=np.float32)[
                            slots
                        ]
                    out["lam"] *= area[:, None]
                    if not forces_only:
                        out["params"][:, 2] *= area
        if self.plane_history is not None:
            with allow_host_comm(
                reason="Collect active contact rows for the requested host snapshot"
            ):
                active = self.plane_history.active.numpy()
            planes, vertices = np.nonzero(active)
            total = len(vertices)
            if total:
                with allow_host_comm(
                    reason="Collect active contact rows for the requested host snapshot"
                ):
                    table = self.plane_table.numpy(expected=np.float32)
                    state = self.plane_history.state.numpy(expected=np.float32)
                ids = np.full((total, 4), -1, np.int32)
                ids[:, 0] = vertices
                weights = np.zeros((total, 4), np.float32)
                weights[:, 0] = 1.0
                params = np.zeros((total, 7), np.float32)
                position = np.empty((total, 3), np.float32)
                slip = np.empty_like(position)
                if not forces_only:
                    with allow_host_comm(
                        reason="Collect active contact rows for the requested host snapshot"
                    ):
                        position[:] = self.position_data.numpy(expected=np.float32)[
                            vertices
                        ]
                    start = self.header[Field.old_q]
                    with allow_host_comm(
                        reason="Collect active contact rows for the requested host snapshot"
                    ):
                        previous = (
                            self.scalars[start : start + 3 * self.n]
                            .numpy(expected=np.float32)
                            .reshape(-1, 3)[vertices]
                        )
                    if state.shape[2] == 8:
                        mask = state[planes, vertices, 7] > 0
                        if mask.any():
                            start = self.header[Field.vertex_body]
                            with allow_host_comm(
                                reason="Collect active contact rows for the requested host snapshot"
                            ):
                                owners = self.integers[start : start + self.n].numpy(
                                    expected=np.int32
                                )[vertices[mask]]
                            local = state[planes[mask], vertices[mask], 4:7]
                            with allow_host_comm(
                                reason="Collect active contact rows for the requested host snapshot"
                            ):
                                position[mask] = self._witness_points(
                                    self.body_pose.numpy(expected=np.float32),
                                    owners,
                                    local,
                                )
                                previous[mask] = self._witness_points(
                                    self.body_prior.numpy(expected=np.float32),
                                    owners,
                                    local,
                                )
                    slip[:] = position - previous
                    params[:, 1] = table[planes, 8]
                    params[:, 2] = table[planes, 9] * float(
                        self.scalars[self.header[Field.dt]]
                    )
                    params[:, 4] = table[planes, 10]
                    start = self.header[Field.collision_thickness]
                    with allow_host_comm(
                        reason="Collect active contact rows for the requested host snapshot"
                    ):
                        params[:, 5] = (
                            table[planes, 3]
                            + self.scalars[start : start + self.n].numpy()[vertices]
                        )
                    params[:, 5] += table[planes, 11] * (
                        vertices < self.model.soft_vertex_count
                    )
                    params[:, 3] = np.maximum(
                        params[:, 5]
                        - np.einsum("ij,ij->i", table[planes, :3], position),
                        0,
                    )
                added = {
                    "keys": np.column_stack((-1 - planes, vertices)).astype(np.int32),
                    "ids": ids,
                    "weights": weights,
                    "normals": table[planes, :3],
                    "params": params,
                    "slip": slip,
                    "position": position,
                    "lam": state[planes, vertices, :3],
                }
                if self.model.contact.reference_area > 0:
                    start = self.header[Field.contact_area]
                    with allow_host_comm(
                        reason="Collect active contact rows for the requested host snapshot"
                    ):
                        area = self.scalars[start : start + self.n].numpy()[vertices]
                    added["lam"] *= area[:, None]
                    added["params"][:, 2] *= area
                out = {
                    key: np.concatenate((value, added[key]), axis=0)
                    for key, value in out.items()
                }
                # Export logical identities, not the scheduling-dependent slot order.
                # This also fixes the accumulation order of diagnostic force totals.
        if forces_only:
            del out["params"], out["slip"], out["position"]
        else:
            normals = out["normals"]
            out["slip"] -= normals * (out["slip"] * normals).sum(axis=1, keepdims=True)
        order = np.lexsort(out["keys"].T[::-1])
        return {key: value[order] for key, value in out.items()}

    @ordered
    def positions(
        self: World[gpu.Tensor], name: str | None = None
    ) -> npt.NDArray[np.float32 | np.float64]:
        """Export all vertex positions or one named shell as an (N, 3) host array."""
        with allow_host_comm(
            reason="Return the requested host array of vertex positions"
        ):
            values = self.sample_tensor(name, False)
            if values.dtype == "float64":
                return values.numpy(expected=np.float64)
            return values.numpy(expected=np.float32)

    def _reference_views(self: World[gpu.Tensor], model: Model | None = None):
        """Live material history, ordered by element within each field."""
        from math import prod

        result: dict[str, gpu.Tensor] = {}
        data = self.model.data
        if (
            self.model.plasticity is not None
            and self.model.plasticity.yield_stress is not None
        ):
            result["equivalent_plastic_strain"] = self.plastic_strain
        for name in (
            "tri_poses",
            "tet_poses",
            "edge_rest_angle",
            "edge_bending_properties",
        ):
            field: int = getattr(Field, name)
            shape = getattr(data, name).shape
            start = int(self.header[field])
            view = self.scalars[start : start + prod(shape)].view(shape)
            if model is not None:
                # Independent FEM elements follow the rod tube in packed worlds.
                count = len(getattr(model.data, name))
                if count > len(view):
                    raise ValueError(f"Missing FEM history for {name}")
                view = view[len(view) - count :]
            result[name] = view
        return result

    @ordered
    def reference_snapshot(
        self: World[gpu.Tensor], *, model: Model | None = None
    ) -> dict[str, npt.NDArray[np.float32]]:
        """Export current inverse rest matrices and signed hinge angles in model order."""
        with allow_host_comm(
            reason="Serialize rest coordinates for the requested host snapshot"
        ):
            return {
                name: view.numpy(expected=np.float32)
                for name, view in self._reference_views(model).items()
            }

    @ordered
    def joint_position(self, name: str) -> float:
        """Read the accepted scalar coordinate of a revolute or prismatic joint."""
        index = self.model.joint_id(name)
        if self.model.joints[index].kind not in ("revolute", "prismatic"):
            raise ValueError(f"Joint {name!r} has no scalar coordinate")
        return float(self.joint_state[index, 0])

    @ordered
    def body_pose_by_name(self, name: str):
        """Read the owning body's pose, including for a merged URDF link.

        See Simulation.body_poses for the rigid and affine layouts.
        """
        with allow_host_comm(reason="Return the named body pose to the caller"):
            return self.body_pose[self.model.body_id(name)].numpy()

    @ordered
    def velocities(
        self: World[gpu.Tensor], name: str | None = None
    ) -> npt.NDArray[np.float32 | np.float64]:
        """Export vertex velocities in model units per second, optionally for one shell."""
        with allow_host_comm(
            reason="Return the requested host array of vertex velocities"
        ):
            values = self.sample_tensor(name, True)
            if values.dtype == "float64":
                return values.numpy(expected=np.float64)
            return values.numpy(expected=np.float32)

    def _vertex_array(
        self: World[gpu.Tensor],
        values: gpu.Tensor | npt.ArrayLike,
        error: str,
        count: int | None = None,
    ):
        values = tensor(values, gpu.float32)
        if values.shape != (self.n if count is None else count, 3):
            raise ValueError(error)
        validate_array(values)
        return values

    @property
    def mpm(self):
        return self.model.mpm

    @property
    @ordered
    def topology(self):
        return self.model.topology

    def reset_frame(self):
        self._body_goals.clear()
        self.publish_frame(0)

    def publish_frame(self, frame: int):
        self.frames = frame
        if self.mpm is not None:
            self.mpm.steps = frame
        if self.rod is not None:
            self.rod.frames = frame
        if self.flow is not None:
            self.flow.publish_frame(frame)

    def bind_domains(self: World[gpu.Tensor]) -> None:
        fields: dict[str, MotionSamples] = {}
        if self.has_solid:
            for kind in ("body", "fem"):
                span = self.model.material_slice(kind)
                if span.stop > span.start:
                    fields[kind] = MotionSamples(
                        self.position_data[span],
                        self.velocity[span],
                        self.initial[0][span],
                    )
        entities: list[Entity] = []
        for name in self.model.assets or self.model.shell_names:
            kind, span = self.model.sample_layout(name)
            if kind == "fem":
                start = self.model.material_slice("fem").start
                span = slice(
                    *local_range(
                        span.start, span.stop, start, len(fields[kind].positions)
                    )
                )
            entities.append(Entity(name, kind, span))
        start = 0
        for body in self.model.bodies:
            end = start + body.slot_count
            if end > start:
                entities.append(Entity(body.name, "body", slice(start, end)))
            start = end
        owners: list[FEMDomain | MPMDomain | RigidDomain | FluidDomain] = []
        if "body" in fields:
            owners.append(RigidDomain(fields["body"], entities))
        if "fem" in fields or self.rod is not None:
            owners.append(FEMDomain((fields.get("fem"), self.rod), entities))
        if self.mpm is not None:
            owners.append(MPMDomain(self.mpm, entities))
        if self.flow is not None:
            owners.append(FluidDomain(self.flow, entities))
        self.domains = tuple(owners)

    def motion_field(self, kind: str) -> MotionSamples:
        for domain in self.domains:
            if kind in domain.fields:
                return domain.samples(kind)
        raise KeyError(kind)

    def sample_tensor(
        self: World[gpu.Tensor], name: str | None, velocity: bool
    ) -> gpu.Tensor:
        kind, span = self.model.sample_layout(name)
        if kind in ("vertices", "fem"):
            values = self.velocity if velocity else self.position_data
            if kind == "vertices" and self.mpm is not None:
                # Public full-state reads overlay the owner's committed APIC state.
                values = values.clone()
                field = self.motion_field("mpm")
                values[self.model.material_slice("mpm")].copy_(
                    field.velocities if velocity else field.positions
                )
        else:
            field = self.motion_field(kind)
            values = field.velocities if velocity else field.positions
        return values[span]

    def _command_span(self, material: str | None):
        if material is None:
            return slice(0, self.n)
        if material != "fem":
            raise ValueError(
                "Only independent FEM vertices accept material-local commands"
            )
        span = self.model.material_slice(material)
        if span.start == span.stop:
            raise ValueError("No independent FEM vertices")
        return span

    @ordered
    def set_kinematics(
        self: World[gpu.Tensor],
        positions: gpu.Tensor | npt.ArrayLike,
        velocities: gpu.Tensor | npt.ArrayLike,
        *,
        material: str | None = None,
    ):
        """Set public-ID state or independent FEM state before stepping."""
        span = self._command_span(material)
        n = span.stop - span.start
        q = self._vertex_array(positions, "Invalid kinematics", n)
        v = self._vertex_array(velocities, "Invalid kinematics", n)
        if material is None and self.rod is not None:
            self.rod.set_ring_state(q, v)
        if material is None and self.mpm is not None:
            samples = self.model.material_slice("mpm")
            self.mpm.x.copy_(q[samples])
            self.mpm.v.copy_(v[samples])
        self.position_data[span].copy_(q)
        self.velocity[span].copy_(v)

    @ordered
    def set_forces(
        self: World[gpu.Tensor],
        forces: gpu.Tensor | npt.ArrayLike,
        *,
        material: str | None = None,
    ):
        """Replace external forces on vertices or rod sections.

        In a full vertex array, MPM sample rows carry particle loads in newtons.
        Keep the transient grid rows zero. APIC transfers the loads each step.
        """
        self.apply_forces(*self.prepare_forces(forces, material))

    def prepare_forces(
        self: World[gpu.Tensor],
        forces: gpu.Tensor | npt.ArrayLike,
        material: str | None,
    ):
        if material == "rod":
            if self.rod is None:
                raise ValueError("No rod sections")
            return None, self.rod.prepare_command(forces)
        span = self._command_span(material)
        return span, self._vertex_array(
            forces, "Invalid external force", span.stop - span.start
        )

    def apply_forces(self: World[gpu.Tensor], span: slice | None, values: gpu.Tensor):
        if span is None:
            assert self.rod is not None
            self.rod.set_forces(values)
        else:
            self.force[span].copy_(values)

    @ordered
    def set_targets(
        self: World[gpu.Tensor],
        positions: gpu.Tensor | npt.ArrayLike,
        *,
        material: str | None = None,
    ):
        """Replace vertex targets, optionally on the independent FEM block only."""
        span = self._command_span(material)
        self.target[span].copy_(
            self._vertex_array(positions, "Invalid targets", span.stop - span.start)
        )

    @ordered
    def update_contact(
        self: World[gpu.Tensor],
        *,
        radius: float | None = None,
        margin: float | None = None,
        friction: float | None = None,
        damping: float | None = None,
        alpha: float | None = None,
        gamma: float | None = None,
        rest_exclusion: float | None = None,
        soft_contact_width: float | None = None,
    ):
        """Update coefficients in place. Set model.contact.capacity before sim.reset() to resize."""
        current = self.model.contact
        contact = replace(
            current,
            radius=current.radius if radius is None else float(radius),
            margin=current.margin if margin is None else float(margin),
            friction=current.friction if friction is None else float(friction),
            damping=current.damping if damping is None else float(damping),
            alpha=current.alpha if alpha is None else float(alpha),
            gamma=current.gamma if gamma is None else float(gamma),
            rest_exclusion=current.rest_exclusion
            if rest_exclusion is None
            else float(rest_exclusion),
            soft_contact_width=current.soft_contact_width
            if soft_contact_width is None
            else float(soft_contact_width),
        )
        self.model.validate_contact(contact)
        validate_contact_binding(contact, self.cloth_fb)
        # ACCD captures the radius by value in MeshInput.
        if self.using_ccd and contact.radius != self.model.contact.radius:
            raise ValueError(
                "Global CCD binds the radius at build time. Create a new simulation to change it."
            )
        if (
            contact.rest_exclusion > current.rest_exclusion
            and self.contact_history is not None
        ):
            # Search pages already compare saved_settings. Previously admitted
            # mesh rows also need to pass the stricter filter on the next search.
            from enjade.execution.episode import clear_mesh_history

            clear_mesh_history(self.contact_history)
        settings = contact.packed(self.collision_padding, self.model.units_per_meter)
        widths = np.asarray(contact.widths(), np.float32).view(np.int32)
        region = slice(Field.mesh_width, Field.plane_width + 1)
        self.header[region] = widths
        self.integers[region].copy_(widths)
        self.settings.copy_(np.asarray(settings, dtype=np.float32))
        self.model.contact = contact

    @ordered
    def update_material(
        self: World[gpu.Tensor],
        *,
        tri_materials: npt.ArrayLike | gpu.Tensor | None = None,
        tet_materials: npt.ArrayLike | gpu.Tensor | None = None,
        edge_bending_properties: npt.ArrayLike | gpu.Tensor | None = None,
        tri_poses: npt.ArrayLike | gpu.Tensor | None = None,
        tet_poses: npt.ArrayLike | gpu.Tensor | None = None,
        edge_rest_angle: npt.ArrayLike | gpu.Tensor | None = None,
        edge_rest_length: npt.ArrayLike | gpu.Tensor | None = None,
        tri_areas: npt.ArrayLike | gpu.Tensor | None = None,
        stiffness_scale: float = 1.0,
    ) -> None:
        """Edit material inputs. Include this world in the next reset before stepping."""
        data = self.model.data
        updates = (
            (data.tri_materials, tri_materials, Field.tri_materials, False, False),
            (data.tet_materials, tet_materials, Field.tet_materials, False, False),
            (
                data.edge_bending_properties,
                edge_bending_properties,
                Field.edge_bending_properties,
                False,
                False,
            ),
            (data.tri_poses, tri_poses, Field.tri_poses, True, True),
            (data.tet_poses, tet_poses, Field.tet_poses, True, True),
            (
                data.edge_rest_angle,
                edge_rest_angle,
                Field.edge_rest_angle,
                True,
                False,
            ),
            (
                data.edge_rest_length,
                edge_rest_length,
                Field.edge_rest_length,
                False,
                False,
            ),
            (data.tri_areas, tri_areas, Field.tri_areas, False, False),
        )
        if not any(values is not None for _, values, _, _, _ in updates):
            return
        result: list[gpu.Tensor | np.ndarray] = []
        for current, values, field, signed, matrix in updates:
            if values is None:
                result.append(current)
                continue
            x = tensor(values, gpu.float32)
            if x.shape != current.shape:
                raise ValueError("Invalid material field shape/value")
            x = x.clone()
            if stiffness_scale != 1.0 and len(x):
                if field in (Field.tri_materials, Field.tet_materials):
                    core_kernels().layout.mesh_init.kernel.scale_columns(
                        x.as_cute(1),
                        2,
                        stiffness_scale,
                        gpu.current_stream().native_handle,
                    )
                elif field == Field.edge_bending_properties:
                    core_kernels().layout.mesh_init.kernel.scale_columns(
                        x.as_cute(1),
                        1,
                        stiffness_scale,
                        gpu.current_stream().native_handle,
                    )
            if field in (Field.tri_materials, Field.tet_materials) and len(x):
                error = gpu.zeros(1, dtype=gpu.int32)
                validate_elasticity(x, error)
                with allow_host_comm(
                    reason="Reject invalid uploaded material parameters before use"
                ):
                    invalid = int(error.numpy()[0])
                if invalid:
                    raise ValueError("Invalid elastic material coefficients")
            else:
                validate_array(x, lower=float("-inf") if signed else 0.0)
            if matrix and len(x):
                error = gpu.zeros(1, dtype=gpu.int32)
                core_kernels().layout.mesh_init.kernel.validate_matrices(
                    x.as_cute(2),
                    error.as_cute(0),
                    gpu.current_stream().native_handle,
                )
                with allow_host_comm(
                    reason="Reject invalid uploaded material parameters before use"
                ):
                    invalid = int(error.numpy()[0])
                if invalid:
                    raise ValueError(
                        "Reference matrices must have positive determinant"
                    )
            result.append(x)
        for (_, values, field, _, _), material in zip(updates, result, strict=True):
            # Repack from rest inputs, never from the last episode's plastic strain.
            if values is not None or self.model.plasticity is not None:
                x = tensor(material, gpu.float32)
                start = int(self.header[field])
                self.scalars[start : start + x.numel()].copy_(x.view(-1))
        (
            data.tri_materials,
            data.tet_materials,
            data.edge_bending_properties,
            data.tri_poses,
            data.tet_poses,
            data.edge_rest_angle,
            data.edge_rest_length,
            data.tri_areas,
        ) = result
        self.material_revision += 1
        self.input_key = self.preparation.identify(
            self.model, self.position_data, self.initial_dt
        )

    def search_capacity(self, requested: int) -> int:
        from enjade.api.model import contact_capacity

        if requested or self.contact_cache is None:
            return requested or self.default_candidates
        shapes = sum(len(body.primitives) for body in self.model.bodies)
        return min(
            self.default_candidates,
            contact_capacity(shapes * (shapes - 1) // 2, 128, 1),
        )

    def has_mesh_contact_pairs(self: World[gpu.Tensor]) -> bool:
        return any(contact.dat == "candidate" for contact in self.contact_models)

    def _needs_pair_search(self: World[gpu.Tensor]):
        """Conservative proof: soft vertices or any unfiltered body pair need search."""
        model = self.model
        if not model.contact.self_contact or not any(
            len(rows) for rows in model.collision_surfaces()
        ):
            return False
        if model.soft_vertex_count:
            return True
        excluded = {
            tuple(sorted((joint.parent, joint.child)))
            for joint in model.joints
            if joint.parent >= 0 and not joint.collide_connected
        }
        pairs = model.data.excluded_body_pairs
        if pairs is not None and len(pairs):
            # Input topology metadata, never read during graph execution.
            excluded.update(
                tuple(sorted(map(int, pair))) for pair in gpu.host_array(pairs)
            )
        return any(
            (a, b) not in excluded
            for a in range(len(model.bodies))
            for b in range(a + 1, len(model.bodies))
        )
