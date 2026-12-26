"""FEM subdivision, material history transfer and crack selection."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from enjade.common.particle_diagnostics import component_labels
from enjade.common.runtime import host_array
from enjade.model.cut_geometry import Split, _plane, _stroke, fracture_score
from enjade.model.cut_geometry import split as _split
from enjade.model.mesh import tensor
from enjade.model.momentum import (
    balance_split,
    centered_opening,
    mesh_opening,
    point_loads,
)
from enjade.model.opening import (
    OpeningConflict,
    check_mesh_opening,
    mesh_gap,
    plane_translation,
    require_separation,
    support_planes,
)
from enjade.model.scene import Model
from enjade.model.topology_change import (
    TopologyChange,
    VertexTransfer,
)


def _shell_reference(data, old, state, mapping, basis, fractions):
    """Subdivide the material metric independently of the geometric reset pose."""
    # Each side is indexed by the opposite corner, in triangle order.
    sides = np.array([[1, 2], [2, 0], [0, 1]])

    def incidence(mesh):
        def key(pair):
            a, b = np.sort(pair.astype(np.int64), axis=-1).T
            return (a << 32) + b

        tri = host_array(mesh.tri_indices)
        edges = host_array(mesh.edge_indices)
        keys = key(edges[:, 2:])
        order = np.argsort(keys)
        rows = order[np.searchsorted(keys[order], key(tri[:, sides].reshape(-1, 2)))]
        return edges[:, 1] >= 0, rows.reshape(-1, 3)

    def scale(live, rows, length, area):
        # Boundary entries carry the unscaled plate coefficients.
        dual = np.bincount(rows.ravel(), weights=np.repeat(area, 3))
        result = np.ones(len(length))
        result[live] = length[live] / dual[live]
        return result

    old_live, src = incidence(old)
    live, dst = incidence(data)
    old_area = host_array(old.tri_areas, np.float64)
    old_length = host_array(old.edge_rest_length, np.float64)
    area = old_area[mapping.parents] * fractions

    # Choose one incident face per child edge. For a barycentric difference
    # d with sum(d)=0, |sum(d_i x_i)|^2 = -sum_{i<j} d_i d_j |x_i-x_j|^2.
    # This also works for a new diagonal between two subdivided edges.
    first = np.full(len(live), dst.size)
    np.minimum.at(first, dst.ravel(), np.arange(dst.size))
    face, side = np.divmod(first, 3)
    a, b = sides[side].T
    delta = basis[face, a] - basis[face, b]
    parent_edges = src[mapping.parents[face]]
    u, v = sides.T
    squared = -(delta[:, u] * delta[:, v] * old_length[parent_edges] ** 2).sum(1)
    if np.any(squared <= 0):
        raise ValueError("Cut creates a degenerate material edge")
    length = np.sqrt(squared)

    # A zero barycentric coordinate on both endpoints identifies a parent
    # side. Only these subedges inherit a crease or its plastic softening.
    shared = (basis[face, a] == 0) & (basis[face, b] == 0)
    inherited = shared.any(1)
    original = parent_edges[np.arange(len(live)), shared.argmax(1)]
    props = state["edge_bending_properties"] / scale(old_live, src, old_length, old_area)[:, None]
    new = props[original].copy()
    # Estimate a new edge's plate law from its own face. A single scored
    # edge must not soften a fresh diagonal or the opposite cut boundary.
    new[~inherited] = np.median(props[parent_edges[~inherited]], axis=1)
    new *= scale(live, dst, length, area)[:, None]
    angles = np.zeros(len(live))
    keep = live & inherited
    angles[keep] = state["edge_rest_angle"][original[keep]]
    data.tri_areas = tensor(area, "float32")
    data.edge_rest_length = tensor(length, "float32")
    data.edge_rest_angle = tensor(angles, "float32")
    data.edge_bending_properties = tensor(new, "float32")


@dataclass(frozen=True)
class _FEMRegion:
    """One material mesh in packed world coordinates, excluding rod tubes."""

    model: Model
    first: int
    cells: np.ndarray
    solid: bool

    def thickness(self, world):
        # Unrelated particle radii and tube thicknesses cannot set the
        # element snap threshold. External obstacles are checked separately.
        d = world.model.data
        return float(
            host_array(d.collision_thickness[self.first : world.model.soft_vertex_count]).max()
        )


def mesh_region(world):
    packed = world.model
    first = packed.material_slice("fem").start
    model = packed if packed.rod_sections is None else packed.fem_source
    if model is None:
        raise ValueError("No FEM component in this bundle")
    d = model.data
    if (
        not model.bodies
        and model.mpm is None
        and (d.surface_tri_indices is not None or d.dat_group is not None)
    ):
        raise ValueError("Cut an ungrouped deformable mesh")
    solid = bool(len(d.tet_indices))
    if solid and (host_array(d.tri_materials).any() or host_array(d.edge_bending_properties).any()):
        raise ValueError("Mixed shell and tet cuts require separate material meshes")
    cells = host_array(d.tet_indices if solid else d.tri_indices)
    if model is not packed:
        cells = cells + first
    if not len(cells) or len(np.unique(cells)) != packed.soft_vertex_count - first:
        raise ValueError("Every node must belong to a material element")
    return _FEMRegion(model, first, cells, solid)


def _transfer_mass(mapping, original, proposal):
    """Preserve the integral of every interpolated linear nodal field.

    With A the old-to-new interpolation, require A.T @ m_new == m_old.
    Each interior edge point consumes a fraction of both endpoint lumps.
    Limit its proposed mass by the smaller available ratio. Distribute
    each positive remainder among copies of the endpoint in proportion
    to their original support volumes. Uniform density is a fixed point.
    """
    a, b = mapping.ends.T
    interior = a != b
    vertex = ~interior
    first, second = a[interior], b[interior]
    t = mapping.fraction[interior]

    def contributions(values):
        return np.bincount(first, (1 - t) * values, minlength=len(original)) + np.bincount(
            second, t * values, minlength=len(original)
        )

    support = np.bincount(a[vertex], proposal[vertex], minlength=len(original))
    used = support + contributions(proposal[interior])
    ratio = np.divide(original, used, out=np.zeros_like(used), where=used > 0)
    mass = proposal.copy()
    mass[interior] *= np.minimum(ratio[first], ratio[second])
    remainder = original - contributions(mass[interior])
    roots = a[vertex]
    mass[vertex] *= remainder[roots] / support[roots]
    return mass


def _connectivity(cells):
    """Compact component labels without allocating a mixed grid prefix."""
    original, inverse = np.unique(cells, return_inverse=True)
    ids = inverse.reshape(cells.shape)
    a = np.repeat(ids[:, 0], ids.shape[1] - 1)
    b = ids[:, 1:].ravel()
    labels = component_labels(len(original), a, b)
    return original, np.unique(labels, return_index=True)[1][labels]


def _crack_candidates(score, cells, count):
    """Yield only supercritical locations, ranked by normalized driving load."""
    score = score.reshape(len(cells), -1)
    eligible = np.flatnonzero(score > 1)
    if not len(eligible):
        return
    vertices, roots = _connectivity(cells)
    labels = np.full(count, -1, dtype=int)
    labels[vertices] = roots
    for i in eligible[np.argsort(-score.ravel()[eligible], kind="stable")]:
        element, axis = divmod(i, score.shape[1])
        yield element, axis, labels == labels[cells[element, 0]]


def _try_crack(*args, **kwargs):
    """A blocked opening cannot nucleate here. Leave the world untouched."""
    try:
        return plan_cut(*args, **kwargs)
    except OpeningConflict:
        return None


def _material_components(cells, mapping, new_cells):
    """Return old and new vertex IDs grouped by pre-cut connectivity.

    A split can create several children. Only children from the same
    original connected material can exchange a momentum correction.
    """
    original, roots = _connectivity(cells)
    old = np.searchsorted(original, mapping.ends[:, 0])
    labels = roots[old]
    # New edge points and duplicate vertices identify the affected pieces.
    altered = (mapping.ends[:, 0] != mapping.ends[:, 1]) | (
        np.bincount(old, minlength=len(original))[old] > 1
    )
    affected = np.unique(labels[altered])

    def partition(tags):
        order = np.argsort(tags, kind="stable")
        return {
            k: order[i:j]
            for k, i, j in zip(
                affected,
                np.searchsorted(tags, affected, sorter=order),
                np.searchsorted(tags, affected, side="right", sorter=order),
                strict=True,
            )
        }

    before, after = partition(roots), partition(labels)
    # Partition child cells once, and only if a clamp needs a harmonic solve.
    groups = None

    def local_cells(group):
        nonlocal groups
        if groups is None:
            groups = partition(labels[new_cells[:, 0]])
        return np.searchsorted(after[group], new_cells[groups[group]])

    for group in affected:
        yield original[before[group]], after[group], partial(local_cells, group)


def _opening_offset(
    proposal,
    pos,
    mass,
    free,
    ends,
    planes,
    thickness,
    *,
    lip,
    reference,
    local_cells,
    jump,
):
    """Respect Dirichlet constraints independently on each material component."""
    fixed = ~free
    clamped = fixed.any() and free.any()
    if clamped:
        if np.any(proposal) and len(np.unique(ends[fixed], axis=0)) < fixed.sum():
            raise OpeningConflict("Cannot open a cut through a pinned section")
        held = proposal[fixed]
        if np.all(held == held[0]):
            # Translate both halves by the same vector to anchor the held
            # side. This exactly preserves the elastic strain on each half.
            offset = proposal - held[0]
        else:
            # A uniform translation of every mobile node would put the
            # entire compression in a single layer next to each clamp.
            try:
                offset = mesh_opening(reference, local_cells(), free, lip, mass, jump)
            except ValueError as exc:
                raise OpeningConflict(str(exc)) from exc
    else:
        # Free bodies conserve their first moment. A fully prescribed mesh
        # carries the requested opening as a change of its prescribed pose.
        offset = centered_opening(proposal, mass)
    if planes is not None:
        shift = plane_translation(planes, pos, offset, thickness)
        if clamped and np.any(shift):
            raise OpeningConflict("Insufficient clearance between a clamp and a support plane")
        offset += shift
    return offset


def _check_opening_orientation(cells, pos, offset):
    """A geometric cut must not reverse a child simplex before its first solve."""
    edges = cells[:, 1:]
    base = cells[:, :1]
    changed = np.any(offset[cells] != 0, axis=(1, 2))
    if not changed.any():
        return
    before = pos[edges[changed]] - pos[base[changed]]
    opened = (pos + offset).astype(np.float32).astype(float)
    after = opened[edges[changed]] - opened[base[changed]]
    if cells.shape[1] == 4:
        reversed_cell = np.linalg.det(before) * np.linalg.det(after) <= 0
    else:
        a = np.cross(before[:, 0], before[:, 1])
        b = np.cross(after[:, 0], after[:, 1])
        reversed_cell = np.einsum("ij,ij->i", a, b) <= 0
    if reversed_cell.any():
        raise OpeningConflict("Cut opening collapses or reverses a material element")


def plan_cut(
    world,
    region,
    point,
    normal,
    *,
    radius=np.inf,
    end=None,
    gap=None,
    snap=None,
    name=None,
    _prepared=None,
    _component=None,
):
    p, n = _plane(point, normal)
    travel = _stroke(p, n, radius, end)
    solid, cells = region.solid, region.cells
    model = world.model
    d = model.data
    width = region.thickness(world)
    gap = mesh_gap(model, gap, width)
    if not radius > 0:
        raise ValueError("Invalid cut radius")
    q = world.positions()
    ranges = region.model._object_ranges
    if name is not None:
        start, end_id = ranges[name]
        selected = np.zeros(len(q), bool)
        selected[region.first + start:region.first + end_id] = True
        _component = selected if _component is None else selected & _component
    if snap is None:
        snap = model.contact.self_contact
    clearance = (2 * width + model.contact.radius) if snap else 0.0
    result = (
        _prepared
        if _prepared is not None
        else _split(q, cells, p, n, radius, clearance, _component, travel)
    )
    if result is None:
        return None
    mapping, new_cells, basis, lip = result
    # New edge samples belong to the same named mesh as both endpoints.
    # Keep contiguous slices even after successive cuts.
    if ranges:
        stops = [stop for _, stop in ranges.values()]
        ids = np.searchsorted(stops, mapping.ends[:, 0] - region.first, side="right")
        order = ids.argsort(kind="stable")
        offsets = np.r_[0, np.bincount(ids, minlength=len(ranges)).cumsum()].tolist()
        mapping = Split(mapping.parents, mapping.side, mapping.ends[order], mapping.fraction[order])
        new_cells = np.argsort(order)[new_cells]
        lip = lip[order]
    # A duplicated mesh vertex starts in exact contact with the opposite
    # lip at zero opening. No separating normal exists for the initial
    # VT/EE search. Reject before publishing a world that cannot advance.
    if np.any(lip):
        require_separation(model, gap)
    parents = mapping.parents
    transform = (basis[:, 1:, 1:] - basis[:, :1, 1:]).transpose(0, 2, 1)
    fractions = np.linalg.det(transform)
    if np.min(fractions) <= 1e-10:
        raise ValueError("Cut creates a sliver. Move the blade away from the vertex.")
    # Each old nodal lump is partitioned by the integral of its hat function
    # on the children. Uniform-density children recover standard mass lumping.
    # A geometric reset starts in the accepted, opened configuration. It
    # cannot define a new material chart on a subsequent cut. Keep this
    # chart independent of the transient MPM prefix and the rigid tail.
    first = region.first
    reference = region.model.fem_reference
    if reference is None:
        reference = host_array(model.rest[first : model.soft_vertex_count], np.float64)
    child_reference = mapping.interpolate(reference, offset=first)
    if solid:
        points = reference[cells - first]
        weight = np.abs(np.linalg.det(points[:, 1:] - points[:, :1]))
    else:
        weight = host_array(region.model.data.tri_areas, np.float64)
    total = np.bincount(cells.ravel(), np.repeat(weight, cells.shape[1]))
    share = (
        fractions[:, None, None]
        * basis
        * weight[parents, None, None]
        / total[cells[parents]][:, None, :]
    )

    old_mass = host_array(d.particle_mass, np.float64)
    proposal = np.zeros(len(lip))
    np.add.at(proposal, new_cells, np.einsum("eij,ej->ei", share, old_mass[cells[parents]]))
    mass = _transfer_mass(mapping, old_mass, proposal)
    if (mass <= 0).any():
        raise ValueError("Cut needs positive lumped mass")
    pos = mapping.interpolate(q)
    offset = 0.5 * gap * lip[:, None] * n
    if np.isinf(radius):
        # Translate intact halves rigidly. Opening only cut nodes can invert
        # thin children. Keep the centre of mass fixed.
        offset = 0.5 * gap * np.sign((pos - p) @ n)[:, None] * n
        offset[lip != 0] = 0.5 * gap * lip[lip != 0, None] * n
    thickness = mapping.interpolate(d.collision_thickness)
    old_velocity = world.velocities()
    vel = mapping.interpolate(old_velocity)
    pins = np.flatnonzero(mapping.interpolate(host_array(d.particle_flags)) == 0)
    dynamic = np.ones(len(mass), bool)
    dynamic[pins] = False

    planes = support_planes(model) if gap else None
    # Opening a crack in one part must not translate or accelerate other
    # pieces. Use the material connectivity before adding the new crack.
    proposed = offset
    offset = np.zeros_like(proposed)
    component = np.full(len(pos), -1, int)
    # A partial tear can still be connected at the crack tip. Use actual
    # post-cut connectivity, never the sign of a node relative to the blade.
    _, children = _connectivity(new_cells)
    for label, (old_ids, ids, local_cells) in enumerate(
        _material_components(cells, mapping, new_cells)
    ):
        component[ids] = label
        offset[ids] = _opening_offset(
            proposed[ids],
            pos[ids],
            mass[ids],
            dynamic[ids],
            mapping.ends[ids],
            planes,
            thickness[ids],
            lip=lip[ids],
            reference=child_reference[ids],
            local_cells=local_cells,
            jump=gap * n,
        )
        updated = vel[ids]
        balance_split(
            q[old_ids],
            pos[ids] + offset[ids],
            mass[ids],
            updated,
            children[ids],
            free=dynamic[ids],
            parent_state=(old_mass[old_ids], old_velocity[old_ids]),
        )
        vel[ids] = updated
    if gap:
        _check_opening_orientation(new_cells, pos, offset)
    args = {"tets": new_cells} if solid else {"triangles": new_cells, "bending": (0.0, 0.0)}
    rebuilt = Model.mesh(
        child_reference,
        mass=mass,
        pinned=pins,
        planes=model.planes,
        contact=model.contact,
        plasticity=model.plasticity,
        name=model.name,
        collision_thickness=thickness,
        **args,
    )
    if ranges:
        rebuilt._object_ranges = {key: (offsets[i], offsets[i + 1]) for i, key in enumerate(ranges)}
    if gap:
        check_mesh_opening(
            model,
            q,
            pos,
            offset,
            host_array(rebuilt.surface_triangles),
            thickness,
            component,
            mapping.ends,
            n,
            replaced=(first, model.soft_vertex_count),
        )
    rebuilt.length_unit = model.length_unit
    data = rebuilt.data

    state = world.reference_snapshot(model=region.model)
    kind = "tet" if solid else "tri"
    # Ds_child = Ds_parent T. Thus F_e and all carried plastic stretches
    # are unchanged when T^{-1} multiplies the parent's inverse rest map.
    poses = np.linalg.solve(transform, state[kind + "_poses"][parents])
    setattr(data, kind + "_poses", tensor(poses, "float32"))
    setattr(
        data,
        kind + "_materials",
        tensor(
            host_array(getattr(d, kind + "_materials"))[-len(cells) :][parents],
            "float32",
        ),
    )
    if not solid:
        _shell_reference(data, region.model.data, state, mapping, basis, fractions)
        if region.model.surface_pairs is not None:
            rebuilt.surface_pairs = region.model.surface_pairs.subdivide(parents, basis)
    if "equivalent_plastic_strain" in state:
        rebuilt.initial_plastic_strain = state["equivalent_plastic_strain"][parents]
    # The geometric reset pose must also have an open crack. The reference
    # metrics above keep the original material volume and plastic memory.
    rebuilt.fem_reference = child_reference
    rebuilt.rest = tensor(pos + offset, "float32")
    rebuilt.validate()
    old_target, old_load = world.target.numpy(), world.force.numpy()
    source = np.where(mapping.ends[:, 0] == mapping.ends[:, 1], mapping.ends[:, 0], -1)
    target = mapping.interpolate(old_target)
    load = point_loads(source, mass, old_load)
    pos += offset
    target += offset
    moved = np.flatnonzero(np.any(offset != 0, axis=1))
    return TopologyChange(
        "fem", mapping, VertexTransfer(source, moved, pos, vel, target, load), rebuilt
    )


def _edge_tear(w, region, x, pose, stretch, limits, options):
    """Griffith estimate on a boundary edge fan. No new triangles.

    An edge costs Gc times its rest length. Estimate recoverable energy
    from tensile fibers in the two incident triangles, projected onto the
    normal of the prospective crack in the reference sheet.
    """
    cells = region.cells
    q = w.positions().astype(float)
    d = w.model.data
    sides = np.array([[1, 2], [2, 0], [0, 1]])
    edge = np.sort(cells[:, sides], axis=2).reshape(-1, 2)
    keys, rev, num = np.unique(edge, axis=0, return_inverse=True, return_counts=True)
    rev = rev.ravel()
    boundary = np.zeros(len(q), bool)
    boundary[keys[num == 1]] = True
    # A crack front remains welded at a clamp. A fully driven component
    # has no free DOFs and takes the prescribed opening with its targets.
    vertices, groups = _connectivity(cells)
    free = host_array(d.particle_flags)[vertices] != 0
    has_free = np.bincount(groups[free], minlength=len(groups)) > 0
    boundary[vertices] &= free | ~has_free[groups]
    candidates = (num == 2) & boundary[keys].any(1)
    if not candidates.any():
        return None
    rest = np.linalg.inv(pose.astype(float))
    tangent = np.stack([rest[:, :, 1] - rest[:, :, 0], -rest[:, :, 1], rest[:, :, 0]], axis=1)
    length = np.linalg.norm(tangent, axis=2)
    projection = (tangent[:, :, ::-1] / length[:, :, None]) ** 2
    stiffness = host_array(d.tri_materials)[-len(cells) :, 3:]
    area = 0.5 * abs(np.linalg.det(rest))
    energy = 0.5 * stiffness * np.maximum(stretch - 1, 0) ** 2 * area[:, None]
    gain = (projection * energy[:, None, :]).sum(2)
    cost = 0.5 * length * (projection @ limits)
    ratio = np.bincount(rev, gain.ravel()) / np.bincount(rev, cost.ravel())
    eligible = np.flatnonzero(candidates & (ratio > 1))
    if not len(eligible):
        return None
    order = np.argsort(rev)
    starts = np.cumsum(num) - num
    for key in eligible[np.argsort(-ratio[eligible])]:
        a, b = keys[key]
        f, g = order[starts[key] : starts[key] + 2] // 3
        tangent = q[a] - q[b]
        normal = x[f].mean(0) - x[g].mean(0)
        normal -= tangent * (tangent @ normal) / (tangent @ tangent)
        if np.linalg.norm(normal) < 1e-10:
            continue
        # Split the vertex fan by walking faces from one side without
        # traversing the crack. Interior endpoints remain welded tips.
        # Mesh vertices follow any MPM prefix and precede rigid surfaces.
        start = int(cells.min())
        new = cells.copy() - start
        ids = list(range(start, w.model.soft_vertex_count))
        original_count = len(ids)
        lip = [0] * len(ids)
        sign = np.zeros(len(cells), int)
        for vertex in (a, b):
            if not boundary[vertex]:
                continue
            ring = set(np.flatnonzero((cells == vertex).any(1)))
            component = {f}
            queue = [f]
            while queue:
                face = queue.pop()
                for k in rev[3 * face : 3 * face + 3]:
                    if k != key and vertex in keys[k] and num[k] == 2:
                        for nb in order[starts[k] : starts[k] + 2] // 3:
                            if nb not in component:
                                component.add(nb)
                                queue.append(nb)
            if g in component:
                continue
            for face in component:
                new[face, cells[face] == vertex] = len(ids)
                sign[face] = 1
            sign[list(ring - component)] = -1
            ids.append(vertex)
            lip[vertex - start] = -1
            lip.append(1)
        if len(ids) == original_count:
            continue
        mapping = Split(
            np.arange(len(cells)), sign, np.column_stack((ids, ids)), np.zeros(len(ids))
        )
        basis = np.broadcast_to(np.eye(3), (len(cells), 3, 3))
        hit = _try_crack(
            w,
            region,
            (q[a] + q[b]) / 2,
            normal,
            _prepared=(mapping, new, basis, np.asarray(lip)),
            **({"radius": np.linalg.norm(tangent)} | options),
        )
        if hit is not None:
            return hit
    return None


def plan_tear(world, region, critical_strain=None, *, fracture_energy=None, **options):
    cells = region.cells
    if region.solid:
        raise ValueError("Use fracture for a solid")
    if (critical_strain is None) == (fracture_energy is None):
        raise ValueError("Supply either two strain limits or two line energies")
    limits = np.asarray(critical_strain if fracture_energy is None else fracture_energy, float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or (limits <= 0).any():
        raise ValueError("Expected two positive material limits")
    x = world.positions()[cells].astype(float)
    pose = world.reference_snapshot(model=region.model)["tri_poses"]
    F = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1) @ pose
    stretch = np.linalg.norm(F, axis=1)
    if fracture_energy is None:
        ratio = np.log(np.maximum(stretch, 1.0e-12)) / limits
    else:
        return _edge_tear(world, region, x, pose, stretch, limits, options)
    for element, axis, component in _crack_candidates(ratio, cells, world.n):
        fiber = F[element, :, axis]
        tangent = F[element, :, 1 - axis]
        normal = np.cross(tangent, np.cross(fiber, tangent))
        tri = x[element]
        radius = 1.25 * np.linalg.norm(tri - np.roll(tri, 1, axis=0), axis=1).max()
        hit = _try_crack(
            world,
            region,
            tri.mean(0),
            normal,
            _component=component,
            **({"radius": radius} | options),
        )
        if hit is not None:
            return hit
    return None


def plan_fracture(
    world,
    region,
    critical_strain=None,
    *,
    plastic_limit=None,
    minimum_span=0.0,
    ligament_strain=None,
    **options,
):
    if ligament_strain is not None:
        raise ValueError("Ligament fracture requires an MPM component and only a ligament strain")
    solid, cells = region.solid, region.cells
    q = world.positions()
    x = q[cells]
    history = world.reference_snapshot(model=region.model)
    pose = history["tet_poses" if solid else "tri_poses"]
    F = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1) @ pose
    alpha = history.get("equivalent_plastic_strain") if solid else None
    score, directions = fracture_score(F, critical_strain, plastic_limit, alpha)
    if not np.isfinite(minimum_span) or minimum_span < 0:
        raise ValueError("Expected a nonnegative fracture length")
    if minimum_span and not solid:
        raise ValueError("Fracture length applies to tetrahedra")
    for worst, _, comp in _crack_candidates(score, cells, world.n):
        p, n = _plane(x[worst].mean(0), directions[worst])
        split = None
        if minimum_span:
            dist = (q[comp] - p) @ n
            if dist.min() > -minimum_span or dist.max() < minimum_span:
                continue
            # A crack cannot resolve children thinner than the opposing
            # contact skins. Snap to nearby vertices and check every new
            # child altitude in the accepted configuration before editing.
            clearance = 2 * region.thickness(world) + world.model.contact.radius
            split = _split(q, cells, p, n, np.inf, clearance, comp)
            if split is None:
                continue
            mapping, child, _, _ = split
            count = np.bincount(mapping.parents, minlength=len(cells))
            selected = count[mapping.parents] > 1
            if selected.any():
                y = mapping.interpolate(q)[child[selected]]
                axes = y[:, 1:] - y[:, :1]
                vol = np.linalg.det(axes)
                faces = y[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
                height_area = np.linalg.norm(
                    np.cross(faces[:, :, 1] - faces[:, :, 0], faces[:, :, 2] - faces[:, :, 0]),
                    axis=-1,
                ).max(axis=1)
                if np.any(vol <= np.maximum(1.0e-12, clearance * height_area)):
                    continue
        hit = _try_crack(world, region, p, n, _component=comp, _prepared=split, **options)
        if hit is not None:
            return hit
    return None
