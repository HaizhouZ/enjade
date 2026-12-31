"""Internal compilation of SceneCfg inputs and reconstruction of validated archives."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike, NDArray

from enjade.api.model import (
    ContactSettings,
    Model,
    ModelData,
    array,
    validate_shell_thickness,
)
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import core_kernels, mpm_kernels
from enjade.backend.runtime import Tensor
from enjade.core.layout.body_model import BodyModel
from enjade.core.layout.joints import JointModel
from enjade.core.layout.mesh import (
    MeshGeometryAlgo,
    shell_mass,
    solid_mass,
    tensor,
    validate_array,
    vertex_indices,
)

if TYPE_CHECKING:
    from enjade.api.fiberic_fem import FibericFEM, RodMaterial
    from enjade.api.materials import Plasticity, ShellMaterial, SolidMaterial
    from enjade.api.robot import RobotModel
    from enjade.api.scene import STFLIPCfg
    from enjade.domains.mpm.particles import MPMAlgo, MPMCfg, MPMSettings
    from enjade.execution.settings import SimulationCfg


def concatenate_data(
    parts: list[ModelData[np.ndarray | Tensor]], offsets: list[int] | None = None
) -> ModelData[np.ndarray | Tensor]:
    from enjade.core.layout.mesh import concatenate, offset_indices

    offsets = [0] * len(parts) if offsets is None else offsets

    def indices(rows: list[np.ndarray | Tensor]) -> Tensor:
        return concatenate(
            [
                offset_indices(row, offset) if offset else row
                for row, offset in zip(rows, offsets, strict=True)
            ]
        )

    result: ModelData[np.ndarray | Tensor] = ModelData(
        particle_mass=concatenate([p.particle_mass for p in parts]),
        collision_thickness=concatenate([p.collision_thickness for p in parts]),
        particle_flags=concatenate([p.particle_flags for p in parts]),
        tri_indices=indices([p.tri_indices for p in parts]),
        tri_materials=concatenate([p.tri_materials for p in parts]),
        tet_indices=indices([p.tet_indices for p in parts]),
        tet_materials=concatenate([p.tet_materials for p in parts]),
        edge_bending_properties=concatenate([p.edge_bending_properties for p in parts]),
    )
    result.tri_poses = concatenate([p.tri_poses for p in parts])
    result.tri_areas = concatenate([p.tri_areas for p in parts])
    result.tet_poses = concatenate([p.tet_poses for p in parts])
    result.edge_indices = indices([p.edge_indices for p in parts])
    result.edge_rest_angle = concatenate([p.edge_rest_angle for p in parts])
    result.edge_rest_length = concatenate([p.edge_rest_length for p in parts])
    return result


def from_data(
    rest: np.ndarray | Tensor,
    data: ModelData[np.ndarray | Tensor],
    planes: np.ndarray | Tensor | None = None,
    contact: ContactSettings | None = None,
    name: str = "world",
    length_unit: str = "m",
    bodies: list[BodyModel] | None = None,
    joints: list[JointModel] | None = None,
) -> Model:
    model = Model.__new__(Model)
    model.rest = rest
    model.data = data
    model.planes = np.empty((0, 4), np.float32) if planes is None else planes
    model.contact = ContactSettings() if contact is None else contact
    model.name = name
    model.length_unit = length_unit
    model.body_aliases = {}
    model.link_frames = {}
    model.object_ranges = {}
    model.bodies = [] if bodies is None else bodies
    model.joints = [] if joints is None else joints
    model.collision_geometry = None
    model.valid_edge_count = 0
    model.max_collision_thickness = 0.0
    model.mpm = None
    model.plasticity = None
    model.initial_plastic_strain = None
    return model


def plate_bending(model: Model, modulus: float, damping: float = 0.0) -> None:
    from enjade.backend import runtime as gpu
    from enjade.core.layout.mesh import incidence, tensor

    model.data.tri_indices = tensor(model.data.tri_indices, gpu.int32)
    model.data.edge_indices = tensor(model.data.edge_indices, gpu.int32)
    model.data.tri_areas = tensor(model.data.tri_areas, gpu.float32)
    model.data.edge_rest_length = tensor(model.data.edge_rest_length, gpu.float32)
    model.data.edge_bending_properties = tensor(
        model.data.edge_bending_properties, gpu.float32
    )
    offsets, entries = incidence(model.data.tri_indices, len(model.rest))
    core_kernels().layout.mesh_init.kernel.plate_bending_kernel(
        model.data.tri_indices.as_cute(1),
        model.data.tri_areas.as_cute(0),
        model.data.edge_indices.as_cute(1),
        model.data.edge_rest_length.as_cute(0),
        model.data.edge_bending_properties.as_cute(1),
        offsets.as_cute(0),
        entries.as_cute(0),
        float(modulus),
        float(damping),
        gpu.current_stream().native_handle,
    )


def shared_mpm(
    entities: Mapping[str, MPMCfg], cfg: SimulationCfg, settings: MPMSettings | None
):
    from enjade.domains.mpm.particles import MPMAlgo, MPMMaterial, MPMSettings

    settings = settings or MPMSettings(
        dt=cfg.dt,
        sweeps=cfg.sweeps,
        gravity=cfg.gravity if cfg.gravity is not None else (0, 0, -9.81),
    )
    if len(entities) == 1:
        spec = next(iter(entities.values()))
        return MPMAlgo(
            spec.positions,
            spec.rest_volumes,
            spec.velocities,
            material=spec.material,
            settings=settings,
        )
    positions: list[np.ndarray] = []
    velocities: list[np.ndarray] = []
    volumes: list[np.ndarray] = []
    regions: list[tuple[int, MPMMaterial]] = []
    for obj in entities.values():
        if obj.settings is not None and obj.settings != settings:
            raise ValueError("MPM objects must share grid and integration settings")
        x = gpu.host_array(obj.positions)
        if x.ndim != 2 or x.shape[1] != 3 or not len(x):
            raise ValueError("Expected nonempty MPM positions")
        v = (
            np.zeros_like(x)
            if obj.velocities is None
            else gpu.host_array(obj.velocities)
        )
        if v.shape != x.shape:
            raise ValueError("Expected one velocity per particle")
        positions.append(x)
        velocities.append(v)
        volumes.append(np.broadcast_to(gpu.host_array(obj.rest_volumes), (len(x),)))
        regions.append((len(x), obj.material or MPMMaterial()))
    return MPMAlgo(
        np.concatenate(positions),
        np.concatenate(volumes),
        np.concatenate(velocities),
        settings=settings,
        regions=regions,
        field_sizes=tuple(map(len, positions)),
        material=regions[0][1],
    )


def attach_mpm(model: Model, mpm: MPMAlgo) -> Model:
    """Add MPM grid and contact surface to this model's own geometry."""
    from enjade.backend import runtime as gpu
    from enjade.core.layout.mesh import (
        arange,
        broadcast,
        concatenate,
        offset_indices,
        tensor,
    )

    if model.mpm is not None or mpm.attached:
        raise ValueError("MPM must be added once before simulation starts")
    if model.length_unit != "m":
        raise ValueError("MPM requires metre-unit model coordinates")
    nodes = mpm.nodes
    surface = len(mpm.x)
    offset = nodes + surface
    original_count = len(model.rest)
    original_owners = model.data.vertex_body
    original_mask = model.data.collision_vertex_mask
    original_group = model.data.dat_group
    if original_owners is None:
        original_owners = gpu.full(original_count, -1, dtype=gpu.int32)
    if original_mask is None:
        original_mask = gpu.ones(original_count, dtype=gpu.int32)
    if original_group is None:
        original_group = arange(original_count)
    # All packed arrays are replacements. Keep the original model usable
    # until device validation and allocation of the embedding both succeed.
    candidate = copy.copy(model)
    data = candidate.data = copy.copy(model.data)
    candidate.rest = concatenate(
        [gpu.zeros((nodes, 3)), mpm.x, tensor(model.rest, gpu.float32)]
    )
    data.collision_thickness = concatenate(
        [gpu.zeros(offset), data.collision_thickness]
    )
    if mpm.settings.particle_radius_ratio:
        volume = mpm.volume
        # DAT and force response see the same physical particle extent.
        # The grid itself remains excluded from collision geometry.
        mpm_kernels().mpm_state.kernel.particle_radii(
            volume.as_cute(0),
            data.collision_thickness[nodes : nodes + len(volume)].as_cute(0),
            mpm.settings.particle_radius_ratio,
            mpm.budget.workers(len(mpm.x)),
            gpu.current_stream().native_handle,
        )
        # Reduced geometry has a physical thickness independent of quadrature pitch.
        from enjade.domains.mpm.particles import MPMRod

        for region in mpm.sections:
            a, b = region.span.start, region.span.stop
            radius = (
                region.law.radius
                if isinstance(region.law, MPMRod)
                else 0.5 * region.law.thickness
            )
            data.collision_thickness[nodes + a : nodes + b].fill_(radius)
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
    data.surface_tri_indices = offset_indices(model.surface_triangles, offset)
    data.surface_edge_indices = offset_indices(model.surface_edges, offset)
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
            offset_indices(tensor(original_group, gpu.int32).view(-1, 1), offset).view(
                -1
            ),
        ]
    )
    candidate.collision_geometry = None
    candidate.mpm = copy.copy(mpm)
    candidate.mpm.fem_count = model.soft_vertex_count
    candidate.validate()
    bind_mpm(candidate, mpm, surface)
    model.rest, model.data, model.mpm = candidate.rest, data, mpm
    model.collision_geometry = None
    model.valid_edge_count = candidate.valid_edge_count
    model.max_collision_thickness = candidate.max_collision_thickness
    model.single_ground_plane = candidate.single_ground_plane
    mpm.attached = True
    return model


def bind_mpm(model: Model, mpm: MPMAlgo, surface: int) -> None:
    from enjade.backend import runtime as gpu
    from enjade.domains.mpm.particles import MPMEmbeddingAlgo

    nodes = mpm.nodes
    offset = nodes + surface
    if surface <= 0 or offset > model.soft_vertex_count or surface != len(mpm.x):
        raise ValueError("Invalid MPM grid and contact layout")
    fem_count = model.soft_vertex_count - offset
    embedding = MPMEmbeddingAlgo(surface)
    initial = gpu.empty((surface, 3))
    mpm.surface = surface
    mpm.fem_offset = offset
    mpm.fem_count = fem_count
    mpm.embedding_state = embedding
    mpm.surface_initial = initial
    model.mpm = mpm


def attach_bodies(
    model: Model,
    bodies: Sequence[BodyModel],
    *,
    joints: Sequence[JointModel] | None = None,
) -> Model:
    """Append independent rigid surfaces and optionally their joints."""
    if model.bodies:
        raise ValueError("Build the body list once from a model without bodies")
    result = model.clone()
    result.bodies = copy.deepcopy(list(bodies))
    if joints is not None:
        result.joints = copy.deepcopy(list(joints))
    if not result.bodies:
        if joints is not None:
            result.validate()
        return result
    from enjade.backend import runtime as gpu
    from enjade.core.layout.mesh import concatenate, tensor

    _pack_body_geometry(result, len(model.rest))
    count = len(result.rest) - len(model.rest)
    result.data.collision_thickness = concatenate(
        [tensor(result.data.collision_thickness), gpu.zeros(count)]
    )
    result.data.particle_mass = concatenate(
        [tensor(result.data.particle_mass), gpu.zeros(count, dtype=gpu.float32)]
    )
    result.data.particle_flags = concatenate(
        [tensor(result.data.particle_flags), gpu.zeros(count, dtype=gpu.int32)]
    )
    result.validate()
    return result


def _pack_body_geometry(model: Model, soft: int) -> None:
    offset = soft
    from enjade.backend import runtime as gpu
    from enjade.core.layout.mesh import (
        concatenate,
        offset_indices,
        rigid_edges,
        tensor,
    )

    points = [tensor(model.rest[:soft], gpu.float32)]
    triangles = [model.data.tri_indices]
    edges = [model.data.edge_indices]
    owners = [gpu.full(offset, -1, dtype=gpu.int32)]
    for body_id, body in enumerate(model.bodies):
        if body.collision_shapes:
            body.prepare_geometry()
        body.validate()
        points.append(body.device_points())
        triangles.append(offset_indices(body.triangles, offset))
        edges.append(rigid_edges(body.triangles, offset))
        owners.append(gpu.full(body.slot_count, body_id, dtype=gpu.int32))
        offset += body.slot_count
    model.rest = concatenate(points)
    model.data.surface_tri_indices = concatenate(triangles)
    model.data.surface_edge_indices = concatenate(edges)
    model.data.vertex_body = concatenate(owners)


def attach_joints(model: Model, joints: Sequence[JointModel]) -> Model:
    """Attach joints to the existing body list without changing geometry."""
    result = model.clone()
    result.joints = copy.deepcopy(list(joints))
    result.validate()
    return result


def mesh(
    positions: ArrayLike | Tensor,
    triangles: ArrayLike | Tensor = (),
    tets: ArrayLike | Tensor = (),
    mass: float | NDArray[np.generic] | Tensor = 0.001,
    membrane: tuple[float, float, float] | None = None,
    solid: tuple[float, float, float] = (1e5, 0.3, 0.0),
    bending: tuple[float, float] | None = None,
    pinned: ArrayLike | Tensor = (),
    planes: ArrayLike | Tensor = (),
    contact: ContactSettings | None = None,
    name: str = "world",
    bodies: Sequence[BodyModel] = (),
    mpm: MPMAlgo | None = None,
    plasticity: Plasticity | None = None,
    joints: Sequence[JointModel] | None = None,
    collision_thickness: ArrayLike | Tensor | None = None,
    omit_nonmanifold_hinges: bool = False,
    *,
    fluid: STFLIPCfg | None = None,
) -> Model:
    from enjade.backend import runtime as gpu
    from enjade.core.layout.mesh import broadcast, pins, tensor, vertex_indices

    q = tensor(array(positions, 3), gpu.float32)
    tri = vertex_indices(triangles, len(q), width=3)
    tet = vertex_indices(tets, len(q), width=4)
    if len(tet) and not len(tri):
        from enjade.core.layout.mesh import tet_boundary

        tri = tet_boundary(tet)
    if membrane is None:
        membrane = (0.0, 0.0, 0.0) if len(tet) else (20.0, 20.0, 0.0)
    if bending is None:
        bending = (0.0, 0.0) if len(tet) else (1e-4, 0.0)
    n = len(q)
    if np.shape(membrane) != (3,) or np.shape(bending) != (2,):
        raise ValueError("Expected three membrane and two bending coefficients")
    if collision_thickness is None:
        if len(tri) and not len(tet):
            raise ValueError(
                "Shell meshes require collision_thickness=thickness/2; "
                "use ClothCfg for physical shell inputs."
            )
        if len(tri):
            shell_error = gpu.zeros(6, dtype=gpu.int32)
            validate_shell_thickness(tri, tet, gpu.zeros(n), n, shell_error, False)
            with allow_host_comm(
                reason="Validate compiled mesh metadata before allocating a World"
            ):
                invalid = int(shell_error.numpy()[2])
            if invalid:
                raise ValueError(
                    "Shell meshes require collision_thickness=thickness/2; "
                    "use ClothCfg for physical shell inputs."
                )
        collision_thickness = 0.0
    error = gpu.zeros(1, dtype=gpu.int32)
    for rows in (tri, tet):
        if len(rows):
            core_kernels().layout.mesh_init.kernel.validate_indices(
                rows.as_cute(1),
                error.as_cute(0),
                n,
                0,
                gpu.current_stream().native_handle,
            )
    with allow_host_comm(
        reason="Validate compiled mesh metadata before allocating a World"
    ):
        invalid = int(error.numpy()[0])
    if invalid:
        raise ValueError("Mesh index out of range or repeated vertex")
    E, nu, kd = solid
    if E < 0 or not -1 < nu < 0.5 or kd < 0:
        raise ValueError("Invalid isotropic solid coefficients")
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    flags = pins(n, pinned)
    data: ModelData[np.ndarray | Tensor] = ModelData(
        particle_mass=mass
        if isinstance(mass, Tensor)
        else gpu.full(n, float(mass))
        if np.ndim(mass) == 0
        else tensor(mass, gpu.float32),
        collision_thickness=(
            gpu.full(n, float(np.asarray(collision_thickness)))
            if not isinstance(collision_thickness, Tensor)
            and np.ndim(collision_thickness) == 0
            else tensor(collision_thickness, gpu.float32)
        ),
        particle_flags=flags,
        tri_indices=tri,
        tri_materials=broadcast([*membrane, 0, 0], len(tri)),
        tet_indices=tet,
        tet_materials=broadcast([mu, lam, kd], len(tet)),
    )
    MeshGeometryAlgo(data).prepare(q, omit_nonmanifold_hinges=omit_nonmanifold_hinges)
    data.edge_bending_properties = broadcast(bending, len(data.edge_indices))
    model = from_data(q, data, array(planes, 4), contact or ContactSettings(), name)
    model.plasticity = plasticity
    model.fluid = fluid
    if bodies:
        model = attach_bodies(model, bodies, joints=joints)
    elif joints is not None:
        model = attach_joints(model, joints)
    if mpm is not None:
        attach_mpm(model, mpm)
    elif not bodies and joints is None:
        model.validate()
    return model


def solid(
    law: SolidMaterial,
    vertices: ArrayLike | Tensor,
    tets: ArrayLike | Tensor,
    *,
    pinned_vertices: ArrayLike | Tensor = (),
    planes: ArrayLike | Tensor = (),
    contact: ContactSettings | None = None,
    name: str = "solid",
):
    """Lump each positively oriented rest tetrahedron's mass onto its four nodes."""
    q = tensor(vertices, "float32")
    if q.ndim != 2 or q.shape[1:] != (3,) or not len(q):
        raise ValueError("Expected nonempty (N,3) rest vertices")
    validate_array(q)
    cells = vertex_indices(tets, len(q))
    if cells.ndim != 2 or cells.shape[1:] != (4,) or not len(cells):
        raise ValueError("Expected nonempty (T,4) integer tetrahedron indices")
    return mesh(
        q,
        tets=cells,
        mass=solid_mass(q, cells, law.density),
        solid=(law.young, law.poisson, law.damping),
        pinned=pinned_vertices,
        planes=planes,
        contact=copy.deepcopy(contact),
        name=name,
    )


def shell(
    law: ShellMaterial,
    vertices: ArrayLike | Tensor,
    faces: ArrayLike | Tensor,
    *,
    pinned_vertices: ArrayLike | Tensor = (),
    planes: ArrayLike | Tensor = (),
    contact: ContactSettings | None = None,
    name: str = "cloth",
    plasticity: Plasticity | None = None,
    omit_nonmanifold_hinges: bool = False,
    direction: ArrayLike | None = None,
    scores: Sequence[tuple[int, int, float]] = (),
):
    """Build a native metre-unit Model from stress-free 3D geometry."""
    q = tensor(vertices, "float32")
    if q.ndim != 2 or q.shape[1:] != (3,):
        raise ValueError("Expected finite (N,3) rest vertices")
    tri = vertex_indices(faces, len(q))
    if tri.ndim != 2 or tri.shape[1:] != (3,) or not len(tri):
        raise ValueError("Expected nonempty (T,3) integer triangle indices")
    validate_array(q)
    mass = shell_mass(q, tri, law.areal_density)
    mu = law.membrane_modulus / (2 * (1 + law.poisson))
    lam = law.membrane_modulus * law.poisson / (1 - law.poisson**2)
    bending = law.bending_rigidity
    result = mesh(
        q,
        tri,
        mass=mass,
        collision_thickness=0.5 * law.thickness,
        membrane=(mu, lam, mu * law.membrane_damping_time),
        bending=(bending, bending * law.bending_damping_time),
        pinned=pinned_vertices,
        planes=planes,
        contact=copy.deepcopy(contact),
        name=name,
        plasticity=plasticity,
        omit_nonmanifold_hinges=omit_nonmanifold_hinges,
    )
    plate_bending(result, bending, law.bending_damping_time)
    result.validate()
    from enjade.api.fiberic_fem import FibericFEM

    if isinstance(law, FibericFEM):
        if direction is None:
            raise ValueError("FibericFEM needs a fiber direction")
        _reinforce(law, result, direction, scores)
    elif direction is not None or len(scores):
        raise ValueError("Fiber direction and scores require FibericFEM")
    return result


def _reinforce(
    law: FibericFEM,
    model: Model,
    direction: ArrayLike,
    scores: Sequence[tuple[int, int, float]],
) -> None:
    data = model.data
    assert (
        isinstance(model.rest, Tensor)
        and isinstance(data.tri_indices, Tensor)
        and isinstance(data.tri_poses, Tensor)
        and isinstance(data.tri_materials, Tensor)
    )
    with allow_host_comm(
        reason="Compute reference fiber frames from the compiled rest mesh"
    ):
        q = model.rest.numpy(expected=np.float32).astype(np.float64)
        tri = q[data.tri_indices.numpy(expected=np.int32)]
    direction = gpu.host_array(direction, np.float64)
    if direction.shape not in ((3,), (len(tri), 3)):
        raise ValueError("Expected one fiber direction or one per triangle")
    # Rotate the material frame without changing the reference metric.
    # Columns of Ds @ Dm^-1 are the native orthonormal rest basis.
    with allow_host_comm(
        reason="Compute reference fiber frames from the compiled rest mesh"
    ):
        pose = data.tri_poses.numpy(expected=np.float32).astype(np.float64)
    basis = (tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1) @ pose
    axis = _unit(
        np.einsum("nji,nj->ni", basis, np.broadcast_to(direction, tri[:, 0].shape))
    )
    rotation = np.stack((axis, np.column_stack((-axis[:, 1], axis[:, 0]))), axis=2)
    data.tri_poses = tensor(pose @ rotation, gpu.float32)
    with allow_host_comm(
        reason="Compute reference fiber frames from the compiled rest mesh"
    ):
        materials = data.tri_materials.numpy(expected=np.float32)
    materials[:, 3:] = np.array([law.longitudinal, law.transverse]) * law.thickness
    data.tri_materials = tensor(materials, gpu.float32)
    if len(scores):
        assert isinstance(data.edge_indices, Tensor) and isinstance(
            data.edge_bending_properties, Tensor
        )
        # User-specified score segments are keyed by their endpoint IDs.
        # Apply before preparing the solver so damping, reset and cuts
        # all see the same manufactured crease.
        with allow_host_comm(
            reason="Compute reference fiber frames from the compiled rest mesh"
        ):
            edges = data.edge_indices.numpy(expected=np.int32)
        interior = {
            tuple(sorted(row[2:])): i for i, row in enumerate(edges) if row[1] >= 0
        }
        with allow_host_comm(
            reason="Compute reference fiber frames from the compiled rest mesh"
        ):
            bend = data.edge_bending_properties.numpy(expected=np.float32)
        seen: set[tuple[int, int]] = set()
        for a, b, factor in scores:
            key = (min(a, b), max(a, b))
            if key not in interior or key in seen or not 0 <= factor <= 1:
                raise ValueError("Score each interior edge once with a factor in [0,1]")
            bend[interior[key]] *= factor
            seen.add(key)
        data.edge_bending_properties = tensor(bend, gpu.float32)
    model.validate()


def fiber_rod(
    law: RodMaterial,
    centerline: ArrayLike | Tensor,
    *,
    pinned: ArrayLike = (),
    contact: ContactSettings | None = None,
    planes: ArrayLike | Tensor = (),
    plasticity: Plasticity | None = None,
    name: str = "rope",
):
    from enjade.api.fiberic_fem import FibericFEM

    centers = gpu.host_array(centerline, np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) < 2:
        raise ValueError("Expected at least two centerline samples")
    segments = np.diff(centers, axis=0)
    tangents = _unit(segments)
    from enjade.core.layout.cosserat import reference_frames

    frames = reference_frames(centers, tolerance=np.nextafter(1e-12, np.inf))
    angles = (2 * np.pi / 3) * np.arange(3)
    # The shell sections start a quarter turn from the Cosserat frame.
    offsets = (
        np.cos(angles)[None, :, None] * frames[:, None, :, 1]
        - np.sin(angles)[None, :, None] * frames[:, None, :, 0]
    )
    q = (centers[:, None, :] + law.radius * offsets).reshape(-1, 3)
    faces: list[tuple[int, int, int]] = []
    directions: list[np.ndarray] = []
    for i, tangent in enumerate(tangents):
        for k in range(3):
            a, b = 3 * i + k, 3 * i + (k + 1) % 3
            if (q[a + 3] - q[a]) @ tangent <= 0:
                raise ValueError("Rod bend is too tight for this radius")
            faces.extend(((a, b, b + 3), (a, b + 3, a + 3)))
            directions.extend((tangent, tangent))
    end = len(q) - 3
    faces.extend(((0, 2, 1), (end, end + 1, end + 2)))
    directions.extend((q[1] - q[0], q[end + 1] - q[end]))
    indices = np.asarray(pinned)
    if indices.ndim != 1 or (
        indices.size
        and (
            indices.dtype.kind not in "iu"
            or indices.min() < 0
            or indices.max() >= len(centers)
        )
    ):
        raise ValueError("Pinned sections must be valid integer indices")
    pins = (3 * indices.astype(np.int32)[:, None] + np.arange(3)).ravel()
    area = np.pi * law.radius**2
    thickness = area / (3 * np.sqrt(3) * law.radius)
    material = FibericFEM(
        young=2 * law.shear,
        poisson=0.0,
        density=law.density,
        thickness=thickness,
        longitudinal=law.young - 2 * law.shear,
        transverse=law.young,
        bending_modulus=law.shear * thickness**3 / 6,
    )
    model = shell(
        material,
        q,
        faces,
        direction=directions,
        pinned_vertices=pins,
        contact=contact,
        planes=planes,
        name=name,
        plasticity=plasticity,
    )
    # Lump the line mass, independent of cap area and curvature.
    mass = np.zeros(len(centers))
    half = 0.5 * law.density * area * np.linalg.norm(segments, axis=1)
    mass[:-1] += half
    mass[1:] += half
    model.data.particle_mass = tensor(np.repeat(mass / 3, 3), gpu.float32)
    model.validate()
    return model


def _unit(x: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 1e-12)):
        raise ValueError("Degenerate direction or cross section")
    return x / length


def robot(asset: RobotModel, soft: Model | None = None) -> Model:
    """Attach to a soft scene; all outputs own independent model inputs."""
    from itertools import combinations

    if soft is None:
        model = mesh([], bodies=asset.bodies, joints=asset.joints, name=asset.name)
    else:
        if soft.length_unit != "m":
            raise ValueError(
                "URDF inputs are metres; convert the complete model afterward"
            )
        model = attach_bodies(soft, asset.bodies, joints=asset.joints)
    model.body_aliases = {name: i for name, i in asset.body_ids.items() if i >= 0}
    model.link_frames = asset.link_frames.copy()
    excluded = (
        asset.excluded_pairs
        if asset.self_collision
        else tuple(combinations(range(len(asset.bodies)), 2))
    )
    if excluded:
        model.data.excluded_body_pairs = np.asarray(excluded, dtype=np.int32)
    return model
