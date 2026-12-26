"""MPM field separation, ligament release and particle opening."""

from dataclasses import dataclass

import numpy as np

from enjade.common.runtime import host_array
from enjade.model.cut_geometry import _plane, _radial, _stroke, fracture_score
from enjade.model.mesh import tensor
from enjade.model.momentum import balance_split, centered_opening, transport_affine
from enjade.model.opening import (
    check_sample_sweeps,
    mesh_gap,
    plane_translation,
    require_separation,
    support_planes,
)
from enjade.model.topology_change import FieldUpdate, TopologyChange, VertexTransfer


@dataclass(frozen=True)
class ParticleSplit:
    side: np.ndarray
    opening: float


def _check_fragment_sweeps(start, end, radii, roots, selected):
    """Check relative motion between different pre-cut components."""
    # A common opening moves the two sides of one component apart.
    # Previously separate components may move by different translations.
    moving = np.flatnonzero(selected)
    fixed = np.flatnonzero(~selected)
    one = np.all(roots[moving] == roots[moving[0]])
    if one and not len(fixed):
        return
    from scipy.spatial import cKDTree

    delta = end - start
    mid = start + 0.5 * delta
    bound = radii + 0.5 * np.linalg.norm(delta, axis=1)
    pool = fixed if one else np.arange(len(start))
    tree = cKDTree(mid[pool])
    maximum = bound[pool].max()
    for first in range(0, len(moving), 1024):
        ids = moving[first : first + 1024]
        reach = np.nextafter(bound[ids] + maximum, np.inf)
        hits = tree.query_ball_point(mid[ids], reach)
        i = np.repeat(ids, [len(h) for h in hits])
        if not len(i):
            continue
        j = pool[np.concatenate(hits).astype(int)]
        keep = (roots[i] != roots[j]) & (~selected[j] | (i < j))
        i, j = i[keep], j[keep]
        a = start[i] - start[j]
        b = delta[i] - delta[j]
        sq = (b * b).sum(axis=1)
        t = np.clip(-(a * b).sum(axis=1) / np.maximum(sq, np.finfo(float).tiny), 0, 1)
        closest = np.linalg.norm(a + t[:, None] * b, axis=1)
        safe = np.minimum(radii[i] + radii[j], np.linalg.norm(a, axis=1))
        if np.any(closest < safe):
            raise ValueError("Opening intersects a separate fragment")


def _particle_opening(world, start, side, normal, gap, roots, selected, children):
    """Translate each old component independently and preserve child momenta."""
    model = world.model
    m = model.mpm
    if model.analytic_collision:
        raise ValueError("Open particle cuts require mesh collision geometry")
    thickness = host_array(model.data.collision_thickness).astype(float)
    radii = thickness[m.nodes : m.fem_offset]
    mass = m.mass.numpy().astype(float)
    velocity = m.v.numpy().astype(float)
    end = start.copy()
    planes = support_planes(model) if m.particle_contacts else None
    skin_shifts = None if m.particle_contacts else np.zeros((m.fields, 3))
    ids = np.flatnonzero(selected)
    ids = ids[np.argsort(roots[ids], kind="stable")]
    for group in np.split(ids, np.flatnonzero(np.diff(roots[ids])) + 1):
        weights = mass[group]
        half = side[group]
        hit = half != 0
        if not hit.any():
            continue
        offset = np.zeros((len(group), 3))
        offset[hit] = (gap / 2) * centered_opening(half[hit], weights[hit])[:, None] * normal
        if not m.particle_contacts:
            # Apply the identical translation to the skin of this parent.
            first = np.flatnonzero(hit)[0]
            skin_shifts[roots[group[0]]] = offset[first] - (gap / 2) * half[first] * normal
        if planes is not None:
            offset += plane_translation(planes, start[group], offset, radii[group])
        end[group] = (start[group] + offset).astype(np.float32)
        updated = velocity[group]
        balance_split(start[group], end[group], weights, updated, children[group])
        velocity[group] = updated
    if m.particle_contacts:
        _check_fragment_sweeps(start, end, radii, roots, selected)
        _check_particle_opening(world, start, end, thickness, radii)
    return end, velocity, skin_shifts


def _check_particle_opening(world, start, end, thickness, radii):
    model = world.model
    m = model.mpm
    cell = end.astype(np.float32) / np.float32(m.settings.spacing) - np.float32(0.5)
    if not np.all((cell >= 0) & (cell < m.settings.nodes - 2)):
        raise ValueError("Particle opening leaves the grid interpolation domain")
    faces = host_array(model.surface_triangles)
    if not len(faces):
        return
    tri = world.positions().astype(float)[faces]
    check_sample_sweeps(start, end, radii, tri, tri, thickness[faces].max(1))


def _particle_transfer(world, new, start, end, selected, velocity):
    src = world.model.material_slice("mpm")
    offset = end - start
    pos, vel = None, new.v
    if not selected.all():
        # Unaffected samples may have pending public kinematics.
        pos = world.position_data[src].numpy()
        vel = world.velocity[src].numpy()
        pos[selected] = end[selected]
        vel[selected] = velocity[selected]
    return VertexTransfer(
        None,
        np.any(offset != 0, axis=1),
        pos,
        vel,
        world.target[src].numpy() + offset,
        world.force[src],
    )


def _disk_fields(labels, fields, distance, radial, radius, offset, travel):
    """Certify complete sections of individual particle fields.

    For any segment crossing the plane, distance to the blade centerline
    is convex and bounded by interpolating the endpoint distances. This test
    covers all such segments in linear time, even for tapered fragments.
    """
    inside = radial <= radius
    left = distance < 0

    def present(mask):
        return np.bincount(labels[mask], minlength=fields) > 0

    hit = present(inside & left) & present(inside & ~left)
    if np.isfinite(radius) and not inside.all():
        # The interpolated excess is nonpositive if the sum of the two
        # worst excess/distance ratios is nonpositive. Points on the
        # plane are themselves intersections and must be inside.
        slopes = np.full((2, fields), -np.inf)
        away = distance != 0
        np.maximum.at(
            slopes,
            (left[away].astype(int), labels[away]),
            (radial[away] - radius) / np.abs(distance[away]),
        )
        full = present(left) & present(~left) & ~present(~away & ~inside)
        full &= slopes[0] <= -slopes[1]
        # An oblique material segment can meet the blade with BOTH
        # endpoints outside. Cull only fields whose projected box misses
        # the blade. The material-neighbour test resolves remaining misses.
        lower = np.full((fields, 3), np.inf)
        upper = -lower
        np.minimum.at(lower, labels, offset)
        np.maximum.at(upper, labels, offset)
        path = np.zeros(3) if travel is None else travel
        possible = np.all(
            (lower <= np.maximum(0, path) + radius) & (upper >= np.minimum(0, path) - radius),
            axis=1,
        )
        hit |= full | (possible & present(left) & present(~left))
        inside |= full[labels]
    selected = hit[labels]
    return selected, inside & selected


def plan_cut(world, point, normal, *, radius=np.inf, gap=None, end=None, snap=None):
    p, n = _plane(point, normal)
    travel = _stroke(p, n, radius, end)
    model = world.model
    m = model.mpm
    if travel is not None and not m.particle_contacts:
        raise ValueError("Swept MPM cuts require particle contact")
    if not radius > 0:
        raise ValueError("Expected a positive cut radius")
    if gap is not None and (not np.isfinite(gap) or gap < 0):
        raise ValueError("Invalid fracture opening")
    m.check()
    if (
        m.labels is not None
        and m.particle_contacts
        and m.settings.separate_fragments
        and gap in (None, 0)
        and m.ligament is None
        and np.isinf(radius)
    ):
        from enjade.solver.mpm_grid import cut_fields

        count, signs, labels = cut_fields(m, p, n)
        if not count:
            return None
        if count <= m.fields:
            return FieldUpdate(ParticleSplit(signs.numpy(), 0.0), count, labels=labels)
    mixed = bool(m.fem_count or model.bodies)
    if mixed and not m.settings.separate_fragments:
        raise ValueError("Mixed MPM cuts require independent fields")
    x = m.x.numpy().astype(float)
    d = (x - p) @ n
    side = np.where(d >= 0, 1, -1)
    offset = (x - p) - d[:, None] * n
    radial = _radial(offset, travel)
    cfg = m.settings
    # Only a through cut disconnects the velocity fields. A connected
    # notch must still carry traction through its uncut ligament.
    split_fields = cfg.separate_fragments
    if split_fields:
        prev = np.zeros(len(x), np.int32) if m.labels is None else m.labels.numpy()
    if split_fields and m.particle_contacts:
        selected, active = _disk_fields(prev, m.fields, d, radial, radius, offset, travel)
    else:
        selected = np.ones(len(x), dtype=bool)
        active = radial <= radius
    separate = split_fields and np.all(active[selected])
    partial = (
        split_fields
        and m.particle_contacts
        and (m.ligament is not None or (np.any(selected) and not separate))
    )
    fragments = None
    if partial:
        from enjade.model.mpm_ligament import cut_ligament, opening_mask

        def intersects(hit):
            return _radial(hit - p, travel) <= radius

        plan = cut_ligament(m, x, prev, selected, active, d, intersects)
        if plan is None:
            return None
        fragments, ligament, connected, active = plan
        if gap:
            selected = active = opening_mask(m.ligament, ligament, prev, fragments, active, side)
    elif not np.any(active & (side < 0)) or not np.any(active & (side > 0)):
        return None
    elif separate:
        ids, fragments = np.unique(2 * prev + (active & (side > 0)), return_inverse=True)
        if len(ids) == len(np.unique(prev)):
            return None
    if not m.particle_contacts:
        gap = mesh_gap(model, gap, 0.0)
        require_separation(model, gap)
    elif gap is None:
        gap = 0.0

    if partial and gap == 0 and m.ligament is not None and np.array_equal(prev, fragments):
        return FieldUpdate(ParticleSplit(side * active, gap), connected, links=ligament)
    if not partial and separate and gap == 0 and m.particle_contacts and len(ids) <= m.fields:
        # Persistent labels are the new reference topology, just as in
        # replace_world. Only transient grid maps will change on replay.
        return FieldUpdate(
            ParticleSplit(side * active, gap), len(ids), labels=tensor(fragments, "int32")
        )

    start, velocity = x, m.v
    skin_shifts = affine = None
    vertices = triangles = skin_state = None
    if gap:
        if split_fields:
            roots = prev if m.ligament is None else m.ligament.roots[prev]
            children = prev if fragments is None else fragments
            if partial and ligament is not None:
                children = ligament.roots[fragments]
        else:
            roots = children = np.zeros(len(x), np.int32)
        x, velocity, skin_shifts = _particle_opening(
            world, x, side * active, n, gap, roots, selected, children
        )
        affine = transport_affine(start, x, m.G.numpy(), m.settings.spacing)
    if not m.particle_contacts:
        if mixed and not separate:
            raise ValueError("Mixed MPM skins require a through cut")
        from enjade.model.mpm_skin import split_skin

        skin = split_skin(world, p, n, radius, skin_shifts, ids if separate else None, gap)
        if skin is None:
            return None
        vertices, triangles, skin_labels, skin_state = skin
    new = m._copy_material(x, velocity, fragments, affine=affine)
    if not m.particle_contacts:
        new.skin_labels = skin_labels
    if partial:
        new.ligament = ligament
        new.fragment_count = connected
    transfer = skin_state
    if m.particle_contacts and gap:
        transfer = _particle_transfer(world, new, start, x, selected, velocity)
    return TopologyChange(
        "mpm", ParticleSplit(side * active, gap), transfer, (new, vertices, triangles)
    )


def plan_fracture(
    world,
    critical_strain=None,
    *,
    plastic_limit=None,
    ligament_strain=None,
    minimum_span=0.0,
    **options,
):
    from enjade.model.particles import MPMClay

    m = world.model.mpm
    if ligament_strain is not None:
        if critical_strain is not None or plastic_limit is not None or minimum_span or options:
            raise ValueError(
                "Ligament fracture requires an MPM component and only a ligament strain"
            )
        from enjade.model.mpm_ligament import release

        m.check()
        update = release(m, ligament_strain)
        if update is None:
            return None
        links, count, event = update
        return FieldUpdate(event, count, links=links)
    if minimum_span:
        raise ValueError("Fracture length applies to tetrahedra")
    alpha = (
        m.accumulated.numpy()
        if plastic_limit is not None and any(isinstance(law, MPMClay) for _, law in m.regions)
        else None
    )
    score, directions = fracture_score(
        m.F.numpy().reshape(-1, 3, 3), critical_strain, plastic_limit, alpha
    )
    worst = np.argmax(score)
    if score[worst] <= 1:
        return None
    return plan_cut(world, m.x[worst].numpy(), directions[worst], **options)
