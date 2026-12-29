"""Per-world state, device views, and explicit host snapshots."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Generic, TypeVar

import numpy as np
import numpy.typing as npt
from cutlass import cute
from typing_extensions import disjoint_base

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.common.state import Lifetime, StateRecord
from enjade.contact.data import ContactSites
from enjade.model.mesh import equal, tensor, validate_array
from enjade.solver.data import IntegrationData
from enjade.solver.lifecycle import StreamOrder, ordered
from enjade.solver.settings import validate_contact_binding

if TYPE_CHECKING:
    from enjade.assembly.data import PlaneHistoryData, PlaneStateData
    from enjade.assembly.local_step import CompactLocalData
    from enjade.assembly.plan import CompactMaterialData
    from enjade.common.prepare import InitializationAlgo
    from enjade.contact.data import ContactHistoryData
    from enjade.model.cohesion import BondedSheets
    from enjade.model.fem_topology import FEMTopology, _FEMRegion
    from enjade.model.joint_state import JointData
    from enjade.model.rigid_data import RigidBodyStateData
    from enjade.model.scene import Model

    from ._schedule.policy import MeshBudget
    from ._schedule.search import MeshSearch, PageCache
    from .rod import RodState
    from .stflip import FlowState


def _pack_fields(header, buffers, offset, dtype, fields):
    """Record absolute offsets into a single packed integer or scalar array."""
    for field, values in fields:
        if values is not None:
            flat = gpu.full(1, values, dtype=dtype) if np.isscalar(values) else tensor(values, dtype).view(-1)
            header[field] = offset
            buffers.append(flat)
            offset += len(flat)
    return offset


class RuntimeBatch(StateRecord, lifetime=Lifetime.SOLVER):
    worlds: list[World]
    size: int
    local_data: CompactLocalData[gpu.Tensor, int, CompactMaterialData[gpu.Tensor, int]]
    plane_data: PlaneStateData[gpu.Tensor]
    contact_history: ContactHistoryData[gpu.Tensor]
    contact_inputs: gpu.Tensor
    rigid_data: RigidBodyStateData | None
    joint_data: JointData | None
    integration: IntegrationData[gpu.Tensor]
    planes: gpu.Tensor
    degrees: gpu.Tensor
    cursor: gpu.Tensor
    rigid_geometry_cache: dict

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
            if self.joint_data is not None:
                if world.joint_control.data_ptr() != self.joint_data.control[i].data_ptr():
                    raise RuntimeError("Solver lost the world's joint control buffer")

    def __init__(self, worlds):
        self.worlds = worlds
        self.rigid_data = None
        self.joint_data = None
        self.size = len(worlds)
        w = worlds[0]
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
class World(
    StateRecord, Generic[WorldTensor], lifetime=Lifetime.WORLD,
    conditional=(
        "body_anchor body_force body_pose body_prior body_rotation_rate body_target body_trial "
        "body_velocity contact_slot_area_weight initial_control joint_control joint_error joint_multiplier "
        "joint_state plastic_strain"
    ),
):
    _access: StreamOrder
    _using_ccd: bool
    _cloth_fb: bool
    frames: int = 0
    rod: RodState | None = None
    bonds: BondedSheets | None = None
    flow: FlowState | None = None
    _surface: gpu.Tensor | None
    _body_goals: dict[int, np.ndarray]
    #: Independent model owned by this environment.
    model: Model
    cap: int
    vertex_storage: dict[str, gpu.Tensor]
    scratch_storage: dict[str, tuple[gpu.Tensor, gpu.Tensor]]
    _binding_undo: list[tuple[gpu.Tensor, gpu.Tensor]] | None = None
    #: Total number of vertices, including rigid surface vertices.
    n: int
    ni: int
    nf: int
    initial_dt: float
    material_revision: int
    _fem_region: _FEMRegion | None
    fem_topology: FEMTopology | None = None
    preparation: InitializationAlgo
    input_key: int | None
    contact_sites: ContactSites | None
    header: np.ndarray
    shape_header: np.ndarray | None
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
    trees: list[tuple]
    tree_specs: list[tuple]
    analytic_refresh: bool = False
    rigid_batch: bool = False
    mesh_budget: MeshBudget | None = None
    contact_grid: int | None = None
    contact_cache: PageCache | None = None
    contact_schedule: MeshSearch | None = None
    contact_history: ContactHistoryData[gpu.Tensor] | None
    plane_history: PlaneHistoryData | None
    plane_storage: gpu.Tensor | None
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
    material_pairs: int
    cache_capacity: int
    _default_candidates: int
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

    def contact_topology(self: World[gpu.Tensor], triangles, edges, error):
        n = self.n
        from enjade.common import prepare as device

        if n + len(edges) + len(triangles) >= 2**31:
            raise ValueError("ContactAlgo feature IDs exceed int32")
        if not len(edges) and not len(triangles):
            return gpu.full(3, n, dtype=gpu.int32)
        keys = self.scratch("contact_keys", (len(edges), 2), gpu.uint32)
        features = self.scratch("contact_features", (3 + 3 * len(triangles),), gpu.int32)
        if len(edges):
            programs().model.preparation.topology_keys(edges.as_cute(1), keys.as_cute(1), gpu.current_stream().native_handle)
        ordering = device.order(keys, out=self.scratch("contact_order", (len(edges),), gpu.int32), scratch=self.scratch)
        programs().model.preparation.topology_features(
            triangles.as_cute(1), keys.as_cute(1), ordering.as_cute(0), features.as_cute(0), error.as_cute(0), n,
            gpu.current_stream().native_handle,
        )
        return features

    def prepare_inputs(self: World[gpu.Tensor]):
        from enjade.common import prepare as device
        from enjade.model.mesh import concatenate
        from enjade.model.scene import contact_capacity
        from ._schedule.policy import MeshBudget

        model = self.model
        n = self.n
        triangles, edges = model.collision_surfaces()
        tri = tensor(triangles, gpu.int32)
        edge = tensor(edges, gpu.int32)
        mask = model.collision_vertex_mask
        vertices = self.scratch("contact_vertices", (n,), gpu.int32)
        # One summary for the packed layout. The prefix used to compact
        # vertices also determines the contact budget.
        meta = self.scratch("contact_meta", (8,), gpu.int32).zero_()
        stream = gpu.current_stream().native_handle
        if n:
            kernels = programs().model.preparation
            # Interior vertices can become exposed without changing the query list.
            candidates = mask
            if model.fem_spares and len(model.data.tet_indices):
                candidates = mask.clone()
                candidates[model.material_slice("fem")].fill_(1)
            prefix = self.scratch("contact_prefix", (n,), gpu.int32).copy_(candidates)
            device.scan(prefix, inplace=True, scratch=self.scratch)
            kernels.contact_counts(prefix.as_cute(0), meta.as_cute(0), model.soft_vertex_count, stream)
            kernels.pack_vertices(candidates.as_cute(0), prefix.as_cute(0), vertices.as_cute(0), meta.as_cute(0), 3, stream)
        if model.fem_spares:
            # Keep dormant rows in the query allocation, but no live contacts.
            mask[model.soft_vertex_count-model.fem_spares:model.soft_vertex_count].zero_()
        features = self.contact_topology(tri, edge, meta[2:3])
        if model.fem_reference is not None and len(model.data.tet_indices):
            ref = tensor(model.fem_reference, "float64")
            counts = self.scratch("material_counts", (len(ref),), gpu.int32).zero_()
            _, labels = device.unique(ref.view("uint32"), meta, 5, scratch=self.scratch)
            budget = self.mesh_budget or MeshBudget.device(gpu.device_properties(), 1)
            programs().model.topology.copies(
                labels.cute_flat, counts.cute_flat, meta[6:].view("float64").cute_flat, budget.workers(len(ref)), stream,
            )
        summary = meta.numpy()
        if summary[2] & 1:
            raise ValueError("Collision edge features must be unique")
        if summary[2] & 2:
            raise ValueError("Triangle edge is missing from collision topology")
        self.material_pairs = int(summary[6:].view(np.float64)[0])
        dofs = model._contact_dofs(summary)
        self.cap = model.contact.capacity or contact_capacity(dofs, 1024, 8)
        if model.contact.reference_area > 0:
            area, component, tri_offsets, tri_inc = model.contact_areas()
        else:
            area, component = gpu.ones(1), gpu.empty(0, dtype=gpu.int32)
            tri_offsets = tri_inc = component
        header = np.zeros(65, dtype=np.int32)
        header[Field.contact_area_enabled] = int(model.contact.reference_area > 0)
        header[Field.preserve_contact_force] = int(not model.contact.force_decay)
        from enjade.model.scene import CONTACT_FORMS
        # Signed law code travels with each line-search payload. Negative freezes the friction radius.
        law = CONTACT_FORMS[model.contact.normal_form]
        freeze = model.contact.freeze_friction_limit
        header[Field.contact_normal_form] = -law if freeze in ("assembly", "both") else law
        header[Field.freeze_friction_recovery] = int(freeze in ("recovery", "both"))
        header[:4] = [n, int(not model.contact.rigid_dat), 0, 0]
        if model.rod_sections is not None:
            count, width, _, start = model.rod_sections
            header[Field.section_start:Field.section_width + 1] = start, start + count * width, width
        header[Field.body_count] = len(model.bodies)
        header[Field.soft_vertex_count] = model.soft_vertex_count
        header[Field.mesh_width:Field.plane_width + 1] = np.asarray(model.contact.widths(), np.float32).view(np.int32)

        integers: list[gpu.Tensor] = []
        floats: list[gpu.Tensor] = []
        ni = self._pack_topology(header, integers, tri, edge, tri_offsets, tri_inc, component, mask, vertices, features)
        nf = self._pack_scalars(header, floats, area)
        shape_header = contact_sites = None
        if model.analytic_collision:
            shape_header, contact_sites = self._pack_shapes(
                header, integers, floats, ni, nf, triangles, len(edges), mask,
            )
        ints = concatenate([tensor(header, gpu.int32), *integers])
        ints[Field.collision_vertex_count : Field.collision_vertex_count + 1].copy_(meta[3:4])
        floats = concatenate(floats)
        if model.contact.self_contact and model.analytic_collision:
            self._validate_initial_overlaps(ints, floats)
        return ints, floats, header, shape_header, contact_sites, gpu.tensor(model.rest), dofs

    def _validate_initial_overlaps(self, integers, scalars):
        """Run once per shared input template, before capturing any solver work."""
        from enjade.model.primitive import ROUND_PRIMITIVES

        bodies = self.model.bodies
        if sum(any(p.kind in ROUND_PRIMITIVES for p in b.primitives) for b in bodies) < 2:
            return
        # Shape IDs include convex parts even though this check only uses round shapes.
        owners = [(i, j) for i, b in enumerate(bodies)
                  for j in range(len(b.collision_shapes))]
        poses = gpu.tensor([[np.r_[b.translation, b.quaternion] for b in bodies]], dtype=gpu.float32)
        # Row zero counts all hits. Limit host readback to 16 examples.
        hits = gpu.zeros((17, 3), dtype=gpu.int32)
        programs().contact.preparation.initial_overlaps(
            len(owners), integers.as_cute(), scalars.as_cute(), poses.as_cute(), hits.as_cute(),
            gpu.current_stream().native_handle,
        )
        rows = hits.numpy()
        count = int(rows[0, 0])
        if not count:
            return

        def label(shape):
            body, local = owners[shape]
            return f"{bodies[body].name or 'body'}[{body}] primitive {local}"

        details = []
        for a, b, bits in sorted(rows[1:count + 1].tolist()):
            depth = float(np.int32(bits).view(np.float32)) * 1000 / self.model.units_per_meter
            details.append(f"{label(a)} vs {label(b)}: {depth:.6g} mm")
        if count > len(details):
            details.append(f"and {count - len(details)} more")
        raise ValueError(
            f"Initial sphere/capsule penetration in {count} pair(s): " + "; ".join(details)
            + ". Separate the shapes or set model.data.excluded_body_pairs for intentional overlaps."
        )

    def _contact_flags(self):
        model = self.model
        flags = tensor(model.data.particle_flags, gpu.int32)
        soft = model.soft_vertex_count
        m = model.mpm
        if not model.contact.self_contact or not soft or (model.contact.soft_self_contact and m is None):
            return flags
        tagged = flags.clone()
        kernels = programs().model.preparation
        stream = gpu.current_stream().native_handle
        if not model.contact.soft_self_contact:
            from enjade.model.mesh import arange

            # Label the material connectivity, including interior tet vertices.
            # Neither collision proxies nor the serialized particle flags change.
            parent = arange(soft)
            for cells in (model.data.tri_indices, model.data.tet_indices):
                if len(cells):
                    kernels.components(tensor(cells, gpu.int32).as_cute(1), parent.as_cute(0), stream)
            kernels.tag_components(parent.as_cute(0), tagged.as_cute(0), 0, stream)
        if m is not None and m.skin_count:
            tagged[model.material_slice("mpm")].fill_(4)
        return tagged

    def _pack_topology(self, header, integers, tri, edge, tri_offsets, tri_inc, component, mask, vertices, features):
        model = self.model
        data = model.data
        n = self.n

        widths = np.asarray([body.soft_contact_width for body in model.bodies], dtype=np.float32)
        return _pack_fields(header, integers, len(header), gpu.int32, (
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
            (Field.body_soft_contact_width, widths.view(np.int32) if np.any(widths) else None),
            (Field.body_collision_filter, self._body_filter()),
            (Field.collision_vertex_mask, mask),
            (Field.dat_group, data.dat_group),
            (Field.collision_vertices, vertices),
            (Field.contact_features, features),
        ))

    def _body_filter(self):
        model = self.model
        exclusions = model.data.excluded_body_pairs
        if not model.joints and (exclusions is None or not len(exclusions)):
            return None
        body_filter = gpu.zeros(
            (len(model.bodies), len(model.bodies)), dtype=gpu.int32
        )
        if model.joints:
            ids = tensor(
                [
                    [j.parent, j.child, int(j.collide_connected)]
                    for j in model.joints
                ],
                gpu.int32,
            )
            programs().model.preparation.collision_filter(ids.as_cute(1), body_filter.as_cute(1), gpu.current_stream().native_handle)
        if exclusions is not None and len(exclusions):
            pairs = tensor(exclusions, gpu.int32)
            disabled = gpu.zeros((len(pairs), 3), dtype=gpu.int32)
            disabled[:, :2].copy_(pairs)
            programs().model.preparation.collision_filter(disabled.as_cute(1), body_filter.as_cute(1), gpu.current_stream().native_handle)
        return body_filter

    def _pack_scalars(self, header, floats, area):
        model = self.model
        data = model.data
        return _pack_fields(header, floats, 0, gpu.float32, (
            (Field.particle_mass, data.particle_mass),
            (Field.collision_thickness, data.collision_thickness),
            (Field.old_q, self.target),
            (Field.inertia, self.target),
            (Field.reference, self.target),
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
        ))

    def _pack_shapes(self, header, integers, floats, ni, nf, collision_triangles, edge_count, mask):
        from enjade.common.fields import ShapeField as S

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
        programs().model.preparation.shape_radii(
            shapes.as_cute(1), shape_data.as_cute(1), vertices.as_cute(1), radii.as_cute(0),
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
        integers.append(None)
        ni = _pack_fields(meta, integers, ni, gpu.int32, (
            (S.shapes, shapes),
            (S.proxies, proxies),
            (S.ranges, ranges),
            (S.faces, faces),
            (S.corners, corners),
            (S.plane_map, plane),
        ))
        _pack_fields(meta, floats, nf, gpu.float32, (
            (S.data, shape_data),
            (S.points, vertices),
            (S.polygon_points, points),
            (S.normals, normals),
            (S.radii, radii),
            (S.contacts, gpu.zeros((self.cap, 12))),
        ))
        tags = self._shape_tags(shapes, proxies, radii, collision_triangles[:meta[S.triangles]])
        header[Field.shape_geometry] = geometry_offset
        header[Field.vertex_shape] = ni
        integers[metadata_index] = tensor(meta)
        integers.append(tags.view(-1))
        feature_base = len(model.rest) + edge_count + len(collision_triangles)
        shape_count = sum(
            len(body.collision_shapes) for body in model.bodies
        )
        if feature_base + shape_count >= 2**31:
            raise ValueError("ContactAlgo feature IDs exceed int32")
        return meta, contact_sites

    def _shape_tags(self, shapes, proxies, radii, triangles):
        model = self.model
        tags = gpu.zeros((len(model.rest), 2), dtype=gpu.int32)
        surface_triangles = tensor(triangles, gpu.int32)
        if len(surface_triangles):
            programs().model.preparation.shape_tags_native(
                surface_triangles.as_cute(1), tags.as_cute(1), gpu.current_stream().native_handle,
            )
        origins = tensor([body.translation for body in model.bodies], gpu.float32)
        rest_tensor = tensor(model.rest, gpu.float32)
        programs().model.preparation.shape_tags_proxy(
            shapes.as_cute(1), proxies.as_cute(0), radii.as_cute(0), origins.as_cute(1), rest_tensor.as_cute(1), tags.as_cute(1), gpu.current_stream().native_handle,
        )
        return tags

    def __init__(
        self: World[gpu.Tensor],
        model: Model,
        positions=None,
        velocities=None,
        dt=1 / 240,
        gravity=None,
        preparation=None,
        *,
        replicate_materials=False, cache_capacity=0,
    ):
        self.cache_capacity = cache_capacity
        self._access = StreamOrder()
        from enjade.common.prepare import InitializationAlgo

        self.preparation = preparation if preparation is not None else InitializationAlgo()
        self.vertex_storage = {}
        self.scratch_storage = {}
        self._bind_geometry(model, positions, velocities, dt, gravity, replicate_materials)

    def scratch(self, name, shape, dtype=gpu.float32, *, sparse=False, preserve=False):
        from .lifecycle import topology_view

        return topology_view(self.scratch_storage, name, shape, dtype, sparse=sparse,
                             undo=self._binding_undo if preserve else None)


    def _bind_geometry(
        self: World[gpu.Tensor], model, positions, velocities, dt, gravity, replicate_materials=False, *,
        undo=None,
    ):
        from ._schedule.policy import MeshBudget

        if undo is not None:
            # Preserve reused rows until publication. Growing a buffer leaves
            # the original allocation intact, so it needs no undo copy.
            for name, storage in self.vertex_storage.items():
                if name in ("integers", "scalars", "plastic_strain"):
                    continue  # Packed arrays are journaled below.
                live = getattr(self, name)
                if len(model.rest) <= len(storage) - int(name == "degrees"):
                    saved = live.clone()
                    undo.append((live, saved))
            for field in self._conditional:
                vars(self).pop(field, None)
        self.frames = 0
        self._using_ccd = self._cloth_fb = self.analytic_refresh = self.rigid_batch = False
        self.body_dofs = 6
        self.body_attached = self.joints_attached = False
        self.contact_history = self.plane_history = self.plane_storage = None
        self.rod = self.flow = self.bonds = None
        self.fem_topology = None
        self.initial_dt = dt
        self.material_revision = 0
        self._fem_region = None
        self.model = model.clone()
        if replicate_materials and model.mpm is not None:
            self.model.mpm = model.mpm._replica()
        if replicate_materials and model.bonded is not None:
            from copy import copy

            self.model.bonded = copy(model.bonded)
            self.model.bonded._peak = model.bonded.peak.copy()
        self.model.validate()
        model = self.model
        # Inputs have the lifetime of the world. Rebinding a solver only
        # changes its views and the representation of kinematic poses.
        self._body_goals = {}
        if model.bodies:
            self.body_force = gpu.zeros((len(model.bodies), 3))
        if model.joints:
            self.initial_control = gpu.tensor([
                [j.target, j.target_velocity, j.effort, j.kp, j.kd] for j in model.joints
            ], dtype=gpu.float32)
            self.joint_control = self.initial_control.clone()
        self.n = len(model.rest)
        if self.n:
            model.collision_geometry = tuple(
                tensor(values, gpu.int32).contiguous() for values in model.collision_surfaces()
            )
        self.contact_dofs = None
        self.material_pairs = self.cap = 0
        q_public = tensor(
            self.model.rest if positions is None else positions, gpu.float32
        )
        v_public = (
            gpu.zeros_like(q_public)
            if velocities is None
            else tensor(velocities, gpu.float32)
        )
        if q_public.shape != (self.n, 3) or v_public.shape != q_public.shape:
            raise ValueError("Invalid initial state")
        # Model.validate already checked the rest pose. Only caller-provided
        # initial conditions can introduce nonfinite values here.
        if positions is not None and positions is not self.model.rest:
            validate_array(q_public)
        if velocities is not None:
            validate_array(v_public)
        if model.bodies and (
            (
                positions is not None
                and not equal(q_public, tensor(model.rest, gpu.float32))
            )
            or (
                velocities is not None and not equal(v_public, gpu.zeros_like(v_public))
            )
        ):
            raise ValueError(
                "Set rigid initial poses/velocities in BodyModel, not proxy arrays"
            )
        # Solver descriptors see active views, never the unused tail.
        self.target = q_public
        if not self.has_solid:
            self.input_key = None
            self.rest, self.shape_header, self.contact_sites = q_public, None, None
            self.header = np.empty(0, np.int32)
            ints, floats = gpu.empty(0, dtype="int32"), gpu.empty(0)
        else:
            from enjade.model.scene import contact_capacity

            # Edits own their packed image exclusively. Only immutable initial
            # layouts can be shared between environments.
            templates = self.preparation.input_templates
            private = model.fem_reference is not None
            key = self.preparation.new_key() if private else self.preparation.identify(model, q_public, dt)
            self.input_key = key
            template = templates.get(key)
            if template is None:
                template = self.prepare_inputs()
                self.preparation.statistics["inputs"] += 1
                if not private:
                    templates[key] = template
            ints, floats, header, self.shape_header, self.contact_sites, self.rest, self.contact_dofs = template
            self.cap = model.contact.capacity or contact_capacity(self.contact_dofs, 1024, 8)
            self.header = header.copy()
        arena = self.vertex_storage.copy()

        def rows(name, width=1, extra=0, dtype=gpu.float32):
            base = arena.get(name)
            capacity = MeshBudget.topology_capacity(self.n, len(base) - extra if base is not None else 0)
            if base is None or len(base) < capacity + extra:
                shape = (capacity + extra,) if width == 1 else (capacity + extra, width)
                base = arena[name] = gpu.empty(shape, dtype=dtype)
            return base[:self.n + extra]

        def packed(name, template, tail=0):
            size = len(template)
            base = arena.get(name)
            if base is None or size + tail > len(base):
                base = arena[name] = gpu.empty(MeshBudget.topology_capacity(size) + tail,
                                                dtype=template.dtype, sparse=tail >= 5 * (1 << 18))
                return base[:size].copy_(template)
            live = base[:size]
            if size:
                assert undo is not None and self.mesh_budget is not None
                previous = min(size, len(getattr(self, name)))
                undo.append((live[:previous], live[:previous].clone()))
            return live.copy_(template)

        arena.pop("plastic_strain", None)
        if model.plasticity is not None:
            initial = model.initial_plastic_strain
            strain = gpu.zeros(max(1, len(model.data.tet_indices))) if initial is None else tensor(initial, gpu.float32)
            self.plastic_strain = packed("plastic_strain", strain)
        self.vertex_storage = arena
        self.ni, self.nf = (len(ints), len(floats))
        # Candidate records follow the live topology. Only the prefix is
        # public, so snapshots and rollback never copy the transient queue.
        self._default_candidates = 0
        if self.ni:
            features = self.contact_dofs
            assert features is not None
            corners = 0
            if model.bodies and model.soft_vertex_count and self.has_mesh_contact_pairs():
                tri, edge = model.collision_surfaces()
                corners = 3 * len(tri) + 2 * len(edge)
            if model.fem_reference is not None and len(model.data.tet_indices):
                features = MeshBudget.fractured_features(
                    features, corners, len(model.surface_triangles), len(model.surface_edges),
                    self.material_pairs, len(model.fem_reference),
                )
            self._default_candidates = contact_capacity(max(features, corners), 32768, 32)
        self.candidate_capacity = (self.cache_capacity or self._default_candidates) if self.ni else 0
        self.integers = packed("integers", ints, 5 * self.candidate_capacity)
        self.scalars = packed("scalars", floats)
        if self.ni and (model.fem_spares or model.rod_sections is not None):
            def indices(field, source):
                start = int(self.header[field])
                return self.integers[start:start+int(np.prod(source.shape))].view(*source.shape)

            # Native rigid surfaces may differ from analytic collision proxies.
            tri, edge = model.collision_surfaces()
            model.collision_geometry = (
                indices(Field.surface_tri_indices, tri), indices(Field.surface_edge_indices, edge),
            )
            if not model.analytic_collision:
                model.data.surface_tri_indices, model.data.surface_edge_indices = model.collision_geometry
            if model.fem_spares:
                start = int(self.header[Field.particle_mass])
                model.data.particle_mass = self.scalars[start:start+self.n]
                if len(model.data.tet_indices):
                    model.data.tet_indices = indices(Field.tet_indices, model.data.tet_indices)
                else:
                    model.data.tri_indices = indices(Field.tri_indices, model.data.tri_indices)
        self.position_data = rows("position_data", 3)
        self.trial = rows("trial", 3)
        self.anchor = rows("anchor", 3)
        self.target = rows("target", 3)
        self.velocity = rows("velocity", 3)
        self.force = rows("force", 3)
        self.position_data.copy_(q_public)
        self.target.copy_(q_public)
        self.velocity.copy_(v_public)
        self.force.zero_()
        self.trial.copy_(q_public)
        self.anchor.copy_(q_public)
        self.displacement = rows("displacement", 3).zero_()
        self.factors = rows("factors").fill_(1)
        c = model.contact
        self.collision_padding = 2 * model.max_collision_thickness
        self.gravity = tensor(
            (0, 0, -9.81 * model.units_per_meter) if gravity is None else gravity,
            dtype=gpu.float32,
        )
        if self.gravity is gravity:
            self.gravity = self.gravity.clone()
        self.planes = gpu.tensor(
            model.planes if len(model.planes) else np.zeros((1, 4), np.float32)
        )
        self.settings = tensor(c.packed(self.collision_padding, model.units_per_meter), gpu.float32)
        self._surface = None
        self.count = gpu.zeros(3, dtype=gpu.int32)
        self.degrees = rows("degrees", extra=1, dtype=gpu.int32).zero_()
        self.cursor = rows("cursor", dtype=gpu.int32).zero_()
        self.trees = []
        self.tree_specs = []
        if self.n and c.self_contact:
            triangles, edges = model.collision_surfaces()
            for kind, primitives in enumerate((triangles, edges[:, 2:])):
                if not len(primitives):
                    continue
                tree, levels = self.preparation.tree(
                    self.rest, primitives, kind,
                )
                nn = len(tree)
                self.trees.append((tree, levels))
                self.tree_specs.append((kind, nn, tuple((len(ids) for ids in levels))))
        self.initial = (
            q_public.clone(),
            v_public if velocities is None else v_public.clone(),
        )

    @ordered
    def set_body_target(self: World[gpu.Tensor], body, translation, quaternion):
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
    def _write_body_goal(target, pose):
        if target.shape[-1] == 12:
            from enjade.model.body_model import rotation

            pose = np.r_[pose[:3], rotation(pose[3:]).T.ravel()]
        target.copy_(pose)

    def _bind_body_target(self, target):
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
        self, joint, *, target=None, velocity=None, effort=None, kp=None, kd=None
    ):
        """Set drive inputs by joint name or ID. Unspecified fields keep their values.

        Targets use radians for revolute joints and model length units for
        prismatic joints. No limits or effort saturation are applied.
        """
        joint = self._driven_joint_id(joint)
        values = (target, velocity, effort, kp, kd)
        for col, value in enumerate(values):
            if value is not None:
                if (not np.isfinite(value) or abs(value) > np.finfo(np.float32).max
                        or (col >= 3 and value < 0)):
                    raise ValueError("Control values must be finite float32 and gains nonnegative")
        for col, value in enumerate(values):
            if value is not None:
                self.joint_control[joint, col] = float(value)

    def _driven_joint_id(self, joint):
        if isinstance(joint, str):
            joint = self.model.joint_id(joint)
        if not 0 <= joint < len(self.model.joints) or self.model.joints[
            joint
        ].kind not in ("revolute", "prismatic"):
            raise ValueError("Control requires a revolute/prismatic joint ID")
        if not self.joints_attached:
            raise RuntimeError(
                "Joint controls require a simulation with active joints"
            )
        return joint

    @ordered
    def joint_snapshot(self: World[gpu.Tensor]):
        """Accepted coordinates plus separate trial/anchor constraint diagnostics."""
        if not self.model.joints:
            return {}
        if not self.joints_attached:
            raise RuntimeError("Joint state requires a simulation with active joints")
        if not self.body_attached:
            raise RuntimeError("Body state requires a simulation with active rigid bodies")
        affine = self.body_dofs == 12
        result = dict(
            state=self.joint_state.numpy(),
            control=self.joint_control.numpy(),
            multiplier=self.joint_multiplier.numpy(),
            error=self.joint_error.numpy(),
        )
        for state, pose_data in (("trial", self.body_trial), ("anchor", self.body_anchor)):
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
    def body_snapshot(self: World[gpu.Tensor]):
        """Explicit host export; no synchronization in the solver path."""
        if not self.model.bodies:
            return {}
        if not self.body_attached:
            raise RuntimeError(
                "Body state requires a simulation with active rigid bodies"
            )
        affine = self.body_dofs == 12
        result: dict[str, npt.NDArray[np.float32]] = dict(
            pose=self.body_pose.numpy(),
            trial=self.body_trial.numpy(),
            anchor=self.body_anchor.numpy(),
            velocity=self.body_velocity.numpy(),
        )
        if affine:
            result["rotation_rate"] = (
                result["velocity"][:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1).copy()
            )
        else:
            result["rotation_rate"] = self.body_rotation_rate.numpy()
        return result

    @staticmethod
    def _witness_points(poses, owners, local):
        """Evaluate stored local material points without rigidifying affine poses."""
        from enjade.model.body_model import pose_axes

        selected = poses[owners]
        return selected[:, :3] + np.einsum("nij,nj->ni", pose_axes(selected), local)

    @ordered
    def contact_snapshot(self: World[gpu.Tensor], *, forces_only=False, device="cpu"):
        """Sorted NumPy snapshot on CPU, or borrowed native slot views on CUDA.

        CUDA tensors implement DLPack and as_cute(). Use rows[:control[1]]
        with nonnegative slot IDs for mesh contacts, plane_active for planes.
        State stores unscaled force xyz, stiffness and (mesh only) normal xyz.
        Views change on replay and must be rebound after a rebuild.
        Full CPU snapshots include the committed positive-side position and
        the relative tangential displacement over the last step in model units.
        """
        if device == "cuda":
            views: dict[str, gpu.Tensor] = {}
            history = self.contact_history
            if history is not None:
                views.update(rows=history.rows, control=history.control, keys=history.keys,
                             ids=history.ids, weights=history.weights, state=history.state,
                             lam=history.state[:, :3], stiffness=history.state[:, 3],
                             normals=history.state[:, 4:7])
                if not forces_only:
                    views["data"] = history.data
                if self.model.contact.reference_area > 0:
                    views["area_weight"] = self.contact_slot_area_weight
            plane = self.plane_history
            if plane is not None:
                views.update(plane_active=plane.active, plane_state=plane.state,
                             planes=self.plane_table)
                if not forces_only:
                    views["plane_depth"] = plane.depth
                if self.model.contact.reference_area > 0:
                    start = self.header[Field.contact_area]
                    views["plane_area"] = self.scalars[start:start + self.n]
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
        out["stiffness"] = np.empty(0, np.float32)
        if self.contact_history is not None:
            history = self.contact_history
            count = int(history.control[1].item())
            if count:
                slots = history.rows[:count].numpy().astype(np.int64)
                slots = slots[slots >= 0]
                count = len(slots)
                state = history.state.numpy()[slots]
                contact_ids = history.ids.numpy()[:, slots].T.astype(np.int32, copy=True)
                out.update(
                    keys=history.keys.numpy()[:, slots].T.copy(),
                    ids=contact_ids,
                    weights=history.weights.numpy()[:, slots].T.copy(),
                    normals=state[:, 4:7],
                    lam=state[:, :3],
                    stiffness=state[:, 3],
                    params=np.empty((count, 7), np.float32),
                    slip=np.zeros((count, 3), np.float32),
                )
                if not forces_only:
                    data = history.data.numpy()[:, slots].T.copy()
                    settings = self.settings.numpy()
                    params = out["params"]
                    params[:, 0] = settings[7]
                    params[:, 1] = data[:, 12]
                    params[:, 2] = settings[3]
                    params[:, 4] = settings[4]
                    params[:, 5] = data[:, 15]
                    params[:, 6] = settings[5]
                    # The solver stores the prior weighted separation at the
                    # frozen witnesses. Analytic IDs alone only route the loads.
                    points = self.position_data.numpy()[contact_ids.clip(min=0)]
                    if data.shape[1] >= 32:
                        owners = data[:, 16:20].astype(np.int32) - 1
                        mask = owners >= 0
                        if mask.any():
                            points[mask] = self._witness_points(
                                self.body_pose.numpy(), owners[mask], data[:, 20:32].reshape(-1, 4, 3)[mask]
                            )
                    weights = np.where(contact_ids >= 0, out["weights"], 0)
                    out["position"] = np.einsum("ij,ijk->ik", weights.clip(min=0), points)
                    out["slip"] = np.einsum("ij,ijk->ik", weights, points) - data[:, :3]
                    depth = data[:, 15] - np.einsum("ij,ij->i", out["normals"], data[:, :3])
                    params[:, 3] = np.maximum(depth, 0)
                if self.model.contact.reference_area > 0:
                    area = self.contact_slot_area_weight.numpy()[slots]
                    out["lam"] *= area[:, None]
                    out["stiffness"] *= area
                    if not forces_only:
                        params[:, [0, 2, 6]] *= area[:, None]
        if self.plane_history is not None:
            active = self.plane_history.active.numpy()
            planes, vertices = np.nonzero(active)
            total = len(vertices)
            if total:
                table = self.plane_table.numpy()
                state = self.plane_history.state.numpy()
                ids = np.full((total, 4), -1, np.int32)
                ids[:, 0] = vertices
                weights = np.zeros((total, 4), np.float32)
                weights[:, 0] = 1.0
                params = np.zeros((total, 7), np.float32)
                position = np.empty((total, 3), np.float32)
                slip = np.empty_like(position)
                if not forces_only:
                    position[:] = self.position_data.numpy()[vertices]
                    start = self.header[Field.old_q]
                    previous = self.scalars[start:start + 3 * self.n].numpy().reshape(-1, 3)[vertices]
                    if state.shape[2] == 8:
                        mask = state[planes, vertices, 7] > 0
                        if mask.any():
                            start = self.header[Field.vertex_body]
                            owners = self.integers[start:start + self.n].numpy()[vertices[mask]]
                            local = state[planes[mask], vertices[mask], 4:7]
                            position[mask] = self._witness_points(self.body_pose.numpy(), owners, local)
                            previous[mask] = self._witness_points(self.body_prior.numpy(), owners, local)
                    slip[:] = position - previous
                    depth = self.plane_history.depth.numpy()
                    params[:, 0] = table[planes, 13]
                    params[:, 1] = table[planes, 8]
                    params[:, 2] = table[planes, 9] * float(
                        self.scalars[self.header[Field.dt]]
                    )
                    params[:, 3] = depth[planes, vertices]
                    params[:, 4] = table[planes, 10]
                    start = self.header[Field.collision_thickness]
                    params[:, 5] = table[planes, 3] + self.scalars[start:start + self.n].numpy()[vertices]
                    params[:, 6] = table[planes, 11]
                added = dict(
                    keys=np.column_stack((-1 - planes, vertices)).astype(np.int32),
                    ids=ids,
                    weights=weights,
                    normals=table[planes, :3],
                    params=params,
                    slip=slip,
                    position=position,
                    lam=state[planes, vertices, :3],
                    stiffness=state[planes, vertices, 3],
                )
                if self.model.contact.reference_area > 0:
                    start = self.header[Field.contact_area]
                    area = self.scalars[start:start + self.n].numpy()[vertices]
                    added["lam"] *= area[:, None]
                    added["stiffness"] *= area
                    added["params"][:, [0, 2, 6]] *= area[:, None]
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
    def positions(self: World[gpu.Tensor], name=None):
        """Export all vertex positions or one named shell as an (N, 3) host array."""
        return self._samples(name, False).numpy()

    def _reference_views(self: World[gpu.Tensor], model=None):
        """Live material history, ordered by element within each field."""
        from math import prod

        result = {}
        data = self.model.data
        if self.model.plasticity is not None and self.model.plasticity.yield_stress is not None:
            result["equivalent_plastic_strain"] = self.plastic_strain
        for name in ("tri_poses", "tet_poses", "edge_rest_angle", "edge_bending_properties"):
            field = getattr(Field, name)
            shape = getattr(data, name).shape
            start = int(self.header[field])
            view = self.scalars[start:start + prod(shape)].view(shape)
            if model is not None:
                # Independent FEM elements follow the rod tube in packed worlds.
                count = len(getattr(model.data, name))
                if count > len(view):
                    raise ValueError(f"Missing FEM history for {name}")
                view = view[len(view) - count:]
            result[name] = view
        return result

    @ordered
    def reference_snapshot(self: World[gpu.Tensor], *, model=None) -> dict[str, np.ndarray]:
        """Export current inverse rest matrices and signed hinge angles in model order."""
        return {name: view.numpy() for name, view in self._reference_views(model).items()}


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
        return self.body_pose[self.model.body_id(name)].numpy()

    @ordered
    def velocities(self: World[gpu.Tensor], name=None):
        """Export vertex velocities in model units per second, optionally for one shell."""
        return self._samples(name, True).numpy()

    def _vertex_array(self: World[gpu.Tensor], values, error, count=None):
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
        counts = self.model.topology
        if self.model.fem_spares:
            counts["fem"] -= self.model.fem_spares
            if self.fem_topology is not None:
                counts["fem"] += int(self.fem_topology.events[0].item())
        return counts

    def _publish_frame(self, frame):
        self.frames = frame
        if self.mpm is not None:
            self.mpm.steps = frame
        if self.rod is not None:
            self.rod.frames = frame
        if self.flow is not None:
            self.flow._rod_frame = frame
            self.flow._iterations = self.flow.settings.coupling_iterations if frame else 0
        if self.bonds is not None:
            self.bonds._peak = self.bonds._device.peak

    def _samples(self, name, velocity):
        model = self.model
        kind, span = model.sample_layout(name)
        if kind in ("fluid", "mpm"):
            domain = self.mpm if kind == "mpm" else self.flow
            assert domain is not None
            values = domain.v if velocity else domain.x
        elif kind == "rod":
            assert self.rod is not None
            values = self.rod.nodes[:, 12:15] if velocity else self.rod.nodes[:, :3]
        else:
            values = self.velocity if velocity else self.position_data
            if kind == "fem" and self.fem_topology is not None:
                from enjade.model.fem_topology import fem_samples

                topology = self.fem_topology
                return fem_samples(values, span, topology.span.start, topology.events, self.mesh_budget)
        return values[span]

    def _command_span(self, material):
        if material is None:
            return slice(0, self.n)
        if material != "fem":
            raise ValueError("Only independent FEM vertices accept material-local commands")
        span = self.model.material_slice(material)
        if span.start == span.stop:
            raise ValueError("No independent FEM vertices")
        if self.fem_topology is not None:
            return slice(span.start, span.start + self.topology["fem"])
        return span

    @ordered
    def set_kinematics(self: World[gpu.Tensor], positions, velocities, *, material=None):
        """Set public-ID state or independent FEM state before stepping."""
        span = self._command_span(material)
        n = span.stop - span.start
        q = self._vertex_array(positions, "Invalid kinematics", n)
        v = self._vertex_array(velocities, "Invalid kinematics", n)
        if material is None and self.rod is not None:
            self.rod.set_ring_state(q, v)
        self.position_data[span].copy_(q)
        self.velocity[span].copy_(v)

    @ordered
    def set_forces(self: World[gpu.Tensor], forces, *, material=None):
        """Replace external forces on vertices or rod sections."""
        self._apply_forces(*self._prepare_forces(forces, material))

    def _prepare_forces(self, forces, material):
        if material == "rod":
            if self.rod is None:
                raise ValueError("No rod sections")
            return None, self.rod._command(forces)
        span = self._command_span(material)
        return span, self._vertex_array(forces, "Invalid external force", span.stop - span.start)

    def _apply_forces(self, span, values):
        if span is None:
            assert self.rod is not None
            self.rod._set_forces(values)
        else:
            self.force[span].copy_(values)

    @ordered
    def set_targets(self: World[gpu.Tensor], positions, *, material=None):
        """Replace vertex targets, optionally on the independent FEM block only."""
        span = self._command_span(material)
        self.target[span].copy_(self._vertex_array(positions, "Invalid targets", span.stop - span.start))

    def _surface_settings(self):
        """FB geometry uses a zero mesh offset and shares every other coefficient."""
        if self._surface is None:
            self._surface = self.settings.clone()
            self._surface[:1].zero_()
        return self._surface

    @ordered
    def update_contact(
        self,
        *,
        radius=None,
        margin=None,
        friction=None,
        damping=None,
        alpha=None,
        beta=None,
        gamma=None,
        stiffness=None,
        rest_exclusion=None,
        soft_contact_width=None,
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
            beta=current.beta if beta is None else float(beta),
            gamma=current.gamma if gamma is None else float(gamma),
            stiffness=current.stiffness if stiffness is None else float(stiffness),
            rest_exclusion=current.rest_exclusion if rest_exclusion is None else float(rest_exclusion),
            soft_contact_width=current.soft_contact_width if soft_contact_width is None else float(soft_contact_width),
        )
        self.model.validate_contact(contact)
        validate_contact_binding(contact, self._cloth_fb)
        # ACCD captures the radius by value in MeshInput.
        if self._using_ccd and contact.radius != self.model.contact.radius:
            raise ValueError("Global CCD binds the radius at build time. Create a new simulation to change it.")
        settings = contact.packed(self.collision_padding, self.model.units_per_meter)
        widths = np.asarray(contact.widths(), np.float32).view(np.int32)
        region = slice(Field.mesh_width, Field.plane_width + 1)
        self.header[region] = widths
        self.integers[region].copy_(widths)
        self.settings.copy_(np.asarray(settings, dtype=np.float32))
        if self._surface is not None:
            self._surface[1:].copy_(self.settings[1:])
        self.model.contact = contact

    @ordered
    def update_material(
        self: World[gpu.Tensor],
        *,
        tri_materials=None,
        tet_materials=None,
        edge_bending_properties=None,
        tri_poses=None,
        tet_poses=None,
        edge_rest_angle=None,
        edge_rest_length=None,
        tri_areas=None,
        stiffness_scale=1.0,
    ):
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
        result = []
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
                    programs().model.preparation.scale_columns(
                        x.as_cute(1), 2,
                        stiffness_scale,
                        gpu.current_stream().native_handle,
                    )
                elif field == Field.edge_bending_properties:
                    programs().model.preparation.scale_columns(
                        x.as_cute(1), 1,
                        stiffness_scale,
                        gpu.current_stream().native_handle,
                    )
            validate_array(x, lower=float("-inf") if signed else 0.0)
            if matrix and len(x):
                error = gpu.zeros(1, dtype=gpu.int32)
                programs().model.preparation.validate_matrices(
                    x.as_cute(2), error.as_cute(0), gpu.current_stream().native_handle,
                )
                if int(error.numpy()[0]):
                    raise ValueError(
                        "Reference matrices must have positive determinant"
                    )
            result.append(x)
        for (_, values, field, _, _), x in zip(updates, result, strict=True):
            # Repack from rest inputs, never from the last episode's plastic strain.
            if values is not None or self.model.plasticity is not None:
                x = tensor(x, gpu.float32)
                assert isinstance(x, gpu.Tensor)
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
        self._fem_region = None
        self.input_key = self.preparation.identify(
            self.model, self.position_data, self.initial_dt
        )

    def search_capacity(self, requested):
        from enjade.model.scene import contact_capacity

        if requested or self.contact_cache is None:
            return requested or self._default_candidates
        shapes = sum(len(body.primitives) for body in self.model.bodies)
        return min(self._default_candidates, contact_capacity(shapes * (shapes - 1) // 2, 128, 1))

    def has_mesh_contact_pairs(self: World[gpu.Tensor]):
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
            excluded.update(tuple(sorted(map(int, pair))) for pair in gpu.host_array(pairs))
        return any(
            (a, b) not in excluded
            for a in range(len(model.bodies))
            for b in range(a + 1, len(model.bodies))
        )
