"""Contact work and crack-front loading, evaluated on accepted frames."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from enjade.common.particle_diagnostics import component_labels
from enjade.common.runtime import host_array
from enjade.model.mesh import NonmanifoldEdge
from enjade.model.opening import OpeningConflict


@dataclass(frozen=True)
class Crack:
    point: np.ndarray
    normal: np.ndarray
    end: np.ndarray | None
    spacing: float
    # Eligible samples. For volume elements these seed the loaded one-ring.
    component: np.ndarray | None = None
    edge: int = 0
    fraction: float = 0.5
    sides: np.ndarray | None = None


def _deformation(old, new):
    """Remove the least-squares rigid motion before contracting with force."""
    a = old - old.mean(0)
    b = new - new.mean(0)
    u, _, v = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ v) < 0:
        u[:, -1] *= -1
    return b - a @ (u @ v), u @ v


def _stress(F, material):
    """Elastic Kirchhoff stress P F^T, including the two shell fibre families."""
    mu, lam = material[:, :2].T
    T = F.transpose(0, 2, 1)
    B = F @ T
    if F.shape[2] == 3:
        J = np.linalg.det(F)
        tangent = np.eye(3)
    else:
        cross = np.cross(F[:, :, 0], F[:, :, 1])
        J = np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(J[:, None], np.finfo(float).tiny)
        tangent = np.eye(3) - normal[:, :, None] * normal[:, None, :]
    pressure = J * ((mu + lam) * (J - 1) - mu)
    tau = mu[:, None, None] * B + pressure[:, None, None] * tangent
    if F.shape[2] == 2:
        extension = 0.5 * material[:, 3:5] * ((F * F).sum(1) - 1)
        tau += (F * extension[:, None, :]) @ T
    return tau


def _principal(tau):
    """Average tensile stress over the loaded support, with no preferred axis."""
    values, axes = np.linalg.eigh(tau)
    positive = (axes * np.maximum(values, 0)[:, None, :]) @ axes.transpose(0, 2, 1)
    sigma, directions = np.linalg.eigh(positive.sum(0))
    if sigma[-1] - sigma[-2] <= np.finfo(np.float32).eps * np.abs(values).sum():
        return None
    return directions[:, -1]


def _direction(w, x, v, work, force):
    """Resolve opening from accepted elastic history and material loads."""
    from enjade.model.fem_cut import mesh_region

    region = mesh_region(w)
    cells = region.cells - region.first
    incident = np.isin(cells, v).any(1)
    y = x[cells[incident]]
    prefix = "tet" if region.solid else "tri"
    pose = w.reference_snapshot(model=region.model)[prefix + "_poses"][incident]
    F = (y[:, 1:] - y[:, :1]).transpose(0, 2, 1) @ pose
    props = host_array(getattr(w.model.data, prefix + "_materials"))[-len(cells) :][
        incident
    ]
    tau = _stress(F, props)
    nodes = cells[incident]
    nodal = np.zeros(len(x))
    nodal[v] = work
    load = nodal[nodes].sum(1)
    if region.solid:
        # Under confined indentation use the plane of the loaded patch
        # and its resultant. An isolated point has no line of action.
        mean = np.average(tau, axis=0, weights=load)
        principal = np.linalg.eigvalsh(mean)
        eps = np.finfo(np.float32).eps
        if principal[-1] < 0 and np.ptp(principal) > eps * abs(principal[0]):
            pressure = force.sum(0)
            z = x[v] - np.average(x[v], axis=0, weights=work)
            bend = np.cross(z, pressure)
            value, axes = np.linalg.eigh((bend.T * work) @ bend)
            if value[-1] - value[-2] > eps * value[-1]:
                return axes[:, -1]
    return _facet_direction(x, nodes, tau, load)


def _facet_direction(x, nodes, tau, work):
    """Rank material face normals (shell co-normals) by tensile traction."""
    dim = nodes.shape[1] - 1
    local = np.array(list(combinations(range(dim + 1), dim)))
    faces = np.sort(nodes[:, local].reshape(-1, dim), axis=1)
    keys, inv, count = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    internal = np.flatnonzero(count == 2)
    if not len(internal):
        return _principal(tau * work[:, None, None])
    vertices = x[keys[internal]]
    a = vertices[:, 1] - vertices[:, 0]
    if dim == 3:
        normal = np.cross(a, vertices[:, 2] - vertices[:, 0])
    else:
        parents = np.argsort(inv.ravel())[
            np.cumsum(count)[internal, None] - [2, 1]
        ] // (dim + 1)
        y = x[nodes]
        b = y[parents[:, 0]].mean(1) - y[parents[:, 1]].mean(1)
        normal = np.cross(a, np.cross(b, a))
    normal /= np.maximum(
        np.linalg.norm(normal, axis=1, keepdims=True), np.finfo(float).tiny
    )
    # Sum only positive normal tractions. Bound temporary storage for
    # broad contacts instead of allocating a faces-by-elements matrix.
    score = np.empty(len(normal))
    block = max(1, (1 << 20) // len(nodes))
    for start in range(0, len(normal), block):
        n = normal[start : start + block]
        normal_stress = np.einsum("ni,kij,nj->nk", n, tau, n, optimize=True)
        score[start : start + block] = np.maximum(0, normal_stress) @ work
    if score.max() <= 0:
        return None
    return normal[score.argmax()]


def _scale(w, material):
    """Material spacing and area of one fracture increment, in m and m²."""
    m = w.model
    if material == "rod":
        radii = np.repeat(
            [r.material.radius for r in w.rod.rods], np.asarray(w.rod.sizes) * w.rod.k
        )
        return (
            radii,
            None,
            np.repeat(np.arange(len(w.rod.sizes)), np.array(w.rod.sizes) * w.rod.k),
        )
    from enjade.model.fem_cut import _connectivity, mesh_region

    region = mesh_region(w)
    cells = region.cells - region.first
    span = m.material_slice("fem")
    ref = region.model.fem_reference
    if ref is None:
        ref = host_array(m.rest[span], np.float64)
    h = np.full(len(ref), np.inf)
    for j in range(1, cells.shape[1]):
        distance = np.linalg.norm(ref[cells] - ref[np.roll(cells, j, axis=1)], axis=2)
        np.minimum.at(h, cells, distance)
    thickness = (
        None if region.solid else 2 * host_array(m.data.collision_thickness[span])
    )
    if thickness is not None and np.any(thickness <= 0):
        raise ValueError("Contact fracture needs positive shell thickness")
    return h, thickness, _connectivity(cells)[1]


def _front(w):
    """Paired material faces meet at vertices that are still welded."""
    from enjade.model.fem_cut import _clamps, mesh_region

    region = mesh_region(w)
    ref = region.model.fem_reference
    if ref is None:
        return
    faces = host_array(region.model.surface_triangles) - (
        region.first if region.model is w.model else 0
    )
    faces = faces[((faces >= 0) & (faces < len(ref))).all(1)]
    _, original = np.unique(ref, axis=0, return_inverse=True)
    ids = original.ravel()[faces]
    faces = np.take_along_axis(faces, np.argsort(ids, axis=1), axis=1)
    _, inv, counts = np.unique(
        np.sort(ids, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    pairs = np.argsort(inv.ravel())[np.cumsum(counts)[counts == 2, None] - [2, 1]]
    a, b = faces[pairs].transpose(1, 0, 2)
    if not len(a):
        return
    fixed = _clamps(region.cells, host_array(w.model.data.particle_flags))
    shared = (a == b) & ~fixed[a + region.first]
    tip = np.unique(a[shared])
    if not len(tip):
        return
    # A loaded crack wall must not repeatedly nucleate cracks along the
    # same opening. Only mark the two banks that meet an active front.
    banks = np.r_[a, b]
    links = component_labels(len(ref), banks.ravel(), np.roll(banks, 1, axis=1).ravel())
    covered = np.isin(links, links[tip])
    v = ref[a]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    tensors = np.zeros((len(ref), 3, 3))
    np.add.at(
        tensors, a[shared], (n[:, :, None] * n[:, None, :])[np.nonzero(shared)[0]]
    )
    normal = np.linalg.eigh(tensors[tip])[1][:, :, -1]
    cells = region.cells - region.first
    local = np.full(len(ref), -1)
    local[tip] = np.arange(len(tip))
    row, col = np.nonzero(local[cells] >= 0)
    end = local[a]
    groups = component_labels(
        len(tip), end[shared], np.broadcast_to(end.max(1)[:, None], a.shape)[shared]
    )
    return tip, normal, row, local[cells[row, col]], groups, covered


class Damage:
    """Directional work per material sample, for shells, tetrahedra and rods.

    work records positive contact work at loaded contacts. spent records
    the estimated fracture cost, including any initial tensile contribution.
    The peak ratio is capped at one and precedes geometric admissibility.
    """

    def __init__(self, w, material, toughness):
        if not np.isfinite(toughness) or toughness <= 0:
            raise ValueError("Fracture energy must be positive and finite")
        self.material = material
        self.gc = toughness
        self.span = w.model.material_slice(material)
        self.h, self.thickness, self.labels = _scale(w, material)
        self.energy = np.zeros((len(self.h), 3, 3))
        self.front = _front(w) if material == "fem" and self.thickness is None else None
        self.previous = w.position_data[self.span].numpy().astype(float)
        self.peak = 0.0
        self.work = 0.0
        self.spent = 0.0
        if material == "rod":
            self.remaining = np.ones(sum(w.rod.sizes))
            # Initial axial strain energy is available at a loaded section
            # in addition to external work done since registration.
            from enjade.model.cosserat import _strain

            nodes, rest = w.rod.nodes.numpy(), w.rod.rest.numpy()
            self.preload = np.zeros(len(nodes))
            first = 0
            for r in w.rod.rods:
                last = first + len(r.x)
                x = nodes[first:last]
                strain = _strain(x[:, :3], x[:, 3:12].reshape(-1, 3, 3), r.length)
                tension = np.maximum(strain[:, 2] - rest[first : last - 1, 2], 0)
                self.preload[first : last - 1] = (
                    0.5
                    * r.stiffness[2]
                    * r.length
                    * tension**2
                    / w.model.units_per_meter**2
                )
                first = last

    def reset(self, w):
        fresh = Damage(w, self.material, self.gc)
        if self.material == "rod":
            fresh.soften(w.rod)
        vars(self).update(vars(fresh))

    def transfer(self, w, change, strand):
        fresh = Damage(w, self.material, self.gc)
        fresh.peak, fresh.spent, fresh.work = self.peak, self.spent, self.work
        fresh.energy = self.energy.copy()
        if change.material == self.material == "fem":
            # Normalize columns of the interpolation, so duplicated crack
            # lips share the old work rather than each inheriting all of it.
            mapping = change.result
            ids = mapping.ends - self.span.start
            weights = np.column_stack((1 - mapping.fraction, mapping.fraction))
            support = np.bincount(
                ids.ravel(), weights.ravel(), minlength=len(self.energy)
            )
            fresh.energy = mapping.interpolate(
                self.energy / support[:, None, None], offset=self.span.start
            )
        if self.material == "rod":
            if change.material == "rod":
                a = change.vertices.first
                src = change.vertices.source - self.span.start
                b = a + len(src) - (len(fresh.h) - len(self.h))
                fresh.energy = np.r_[
                    self.energy[:a],
                    np.where(src[:, None, None] >= 0, self.energy[src.clip(min=0)], 0),
                    self.energy[b:],
                ]
                split = sum(w.rod.sizes[: strand + 1])
                extra = len(fresh.remaining) - len(self.remaining)
                for values, old, reset in (
                    (fresh.remaining, self.remaining, 1.0),
                    (fresh.preload, self.preload, 0.0),
                ):
                    values[: split - extra] = old[: split - extra]
                    values[split - extra : split + 1] = reset
                    values[split + 1 :] = old[split + 1 - extra :]
            else:
                fresh.remaining = self.remaining.copy()
                fresh.preload = self.preload.copy()
            fresh.soften(w.rod)
        return fresh

    def _advance(self, w, x):
        """Estimate opening and sliding energy available at a welded front."""
        from enjade.model.fem_cut import mesh_region

        tip, normals, rows, ids, groups, _ = self.front
        region = mesh_region(w)
        cells = region.cells - region.first
        ref = region.model.fem_reference
        model = region.model
        rest = ref[cells[rows]]
        dx = x[cells[rows]]
        ds = (dx[:, 1:] - dx[:, :1]).transpose(0, 2, 1)
        dm = (rest[:, 1:] - rest[:, :1]).transpose(0, 2, 1)
        history = w.reference_snapshot(model=model)
        pose = history["tet_poses"][rows]
        F = ds @ pose
        valid = np.linalg.det(F) > 0
        if not valid.any():
            return
        props = host_array(model.data.tet_materials)[rows]
        tau = _stress(F, props)
        n = np.zeros_like(dx[:, 0])
        n[valid] = np.linalg.solve(
            ds[valid].transpose(0, 2, 1),
            dm[valid].transpose(0, 2, 1) @ normals[ids[valid], :, None],
        )[:, :, 0]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), np.finfo(float).tiny)
        traction = (tau @ n[:, :, None])[:, :, 0]
        tn = (traction * n).sum(1)
        shear = traction - tn[:, None] * n
        mu, lam = props[:, :2].T
        young = mu * (3 * lam + 2 * mu) / (lam + mu)
        density = 0.5 * (np.maximum(tn, 0) ** 2 / young + (shear * shear).sum(1) / mu)
        # Each incident tetrahedron contributes a quarter of its reference
        # volume. Divide by the band width normal to the opening for area.
        vol = np.abs(np.linalg.det(dm)) / 24
        width = np.ptp((rest @ normals[ids, :, None])[:, :, 0], axis=1)
        area = vol / width
        if "equivalent_plastic_strain" in history:
            # Accumulated J2 work is a damage history, gated by the current
            # tensile load. Unloading must not spend it as stored energy.
            alpha = history["equivalent_plastic_strain"].reshape(-1)[rows]
            law = w.model.plasticity
            plastic = (
                (law.yield_stress + 0.5 * law.hardening * alpha)
                * alpha
                / w.model.units_per_meter
            )
            strength = (
                law.yield_stress + law.hardening * alpha
            ) / w.model.units_per_meter
            density += np.clip(tn / strength, 0, 1) ** 2 * plastic
        energy = np.bincount(ids, density * vol) / w.model.units_per_meter**2
        cost = self.gc * np.bincount(ids, area) / w.model.units_per_meter**2
        ratio = energy / cost
        self.peak = max(self.peak, min(1.0, float(ratio.max())))
        ready = ratio >= 1
        if not ready.any():
            return
        k = ratio.argmax()
        side = np.where(((ref[cells].mean(1) - ref[tip[k]]) @ normals[k]) > 0, 1, -1)
        # Batch only tips on this front whose incident cells straddle
        # the same material plane. Independent cracks keep their own normals.
        selected = ready & (groups == groups[k])
        selected &= np.bincount(ids[side[rows] > 0], minlength=len(tip)) > 0
        selected &= np.bincount(ids[side[rows] < 0], minlength=len(tip)) > 0
        live = tip[selected]
        if not len(live):
            return
        active = np.zeros(len(x), bool)
        active[live] = True
        direction = (n[ids == k] * vol[ids == k, None]).sum(0)
        length = np.linalg.norm(direction)
        if not length:
            return
        direction /= length
        crack = Crack(x[tip[k]], direction, None, self.h[tip[k]], active, sides=side)
        return 0, crack, live, cost[selected].sum()

    def update(self, w):
        values = w.position_data[self.span]
        x = values.numpy().astype(float)
        old, self.previous = self.previous, x
        labels = self.labels
        u = np.empty_like(x)
        for label in np.unique(labels):
            group = np.flatnonzero(labels == label)
            u[group], rot = _deformation(old[group], x[group])
            self.energy[group] = rot.T @ self.energy[group] @ rot
        # Account for this frame's work before testing the front. An
        # independent patch keeps its energy when propagation takes priority.
        best = self._contacts(w, x, u, labels)
        if self.front is not None:
            return self._advance(w, x) or best
        return best

    def _contacts(self, w, x, u, labels):
        c = w.contact_snapshot(forces_only=True)
        ids, weights = c["ids"], c["weights"]
        mask = (ids >= self.span.start) & (ids < self.span.stop)
        active = (
            mask.any(1)
            & np.any(c["lam"] != 0, axis=1)
            & (ids >= w.model.soft_vertex_count).any(1)
        )
        if not active.any():
            return
        ids, weights, mask, force = (
            ids[active],
            weights[active],
            mask[active],
            c["lam"][active],
        )
        # Gather nodal loads before applying the positive-work criterion.
        # No rigid feature IDs, face normals or edge coordinates enter failure.
        r, k = np.nonzero(mask & (weights != 0))
        v = ids[r, k] - self.span.start
        witnesses = np.zeros_like(force)
        np.add.at(witnesses, r, x[v] * abs(weights[r, k, None]))
        if self.front is not None:
            use = ~self.front[-1][v]
            r, k, v = r[use], k[use], v[use]
        if not len(v):
            return
        load = np.zeros((self.span.stop - self.span.start, 3))
        np.add.at(load, v, force[r] * weights[r, k, None])
        best = None
        # Split disconnected load patches before averaging their work. A
        # connected body can be touched at several unrelated locations.
        if self.material == "rod":
            # Never average two disjoint loads into an unloaded section.
            rings, inverse = np.unique(v // w.rod.k, return_inverse=True)
            patches = np.cumsum(
                np.r_[
                    True, (np.diff(rings) > 1) | (np.diff(labels[rings * w.rod.k]) != 0)
                ]
            )[inverse]
        else:
            samples, inverse = np.unique(v, return_inverse=True)
            from enjade.model.fem_cut import mesh_region
            region = mesh_region(w)
            local = np.full(len(x), -1)
            local[samples] = np.arange(len(samples))
            nodes = local[region.cells - region.first]
            # A simplex connects all its loaded corners.
            a = np.broadcast_to(nodes.max(1)[:, None], nodes.shape)
            a, b = a[nodes >= 0], nodes[nodes >= 0]
            patches = component_labels(len(samples), a, b)[inverse]
        for label in np.unique(patches):
            subset = patches == label
            live = np.unique(v[subset])
            points = witnesses[np.unique(r[subset])]
            candidate = self._load(w, x, u, live, load[live], points)
            if candidate is not None and (best is None or candidate[0] > best[0]):
                best = candidate
        if best is not None:
            _, strand, crack, live, cost = best
            if self.material != "rod":
                where = self.labels == self.labels[live[0]]
                if self.material == "fem" and self.thickness is None:
                    where = np.zeros(len(x), bool)
                    where[live] = True
                crack = Crack(
                    crack.point, crack.normal, crack.end, crack.spacing, where
                )
            return strand, crack, live, cost

    def _load(self, w, x, u, live, force, points):
        dW = np.einsum("ij,ij->i", force, u[live])
        if dW.sum() <= 0:
            return
        pos = np.maximum(0, dW)
        if self.material != "rod":
            a = np.average(x[live], axis=0, weights=pos)
        h = np.median(self.h[live])
        strand = 0
        if self.material == "rod":
            rod = w.rod
            ends = np.cumsum(rod.sizes)
            strand = int(np.searchsorted(ends, live[0] // rod.k, side="right"))
            start = ends[strand] - rod.sizes[strand]
            # A 1D rod can only fail across a section. Locate the element
            # by interpolating the loaded material coordinates.
            coordinate = np.average(
                live // rod.k, weights=np.linalg.norm(force, axis=1)
            )
            j = int(np.floor(coordinate))
            if not start < coordinate < ends[strand] - 1:
                return
            from enjade.model.cosserat import _strain

            section = rod.rods[strand]
            section_nodes = rod.nodes[j : j + 2].numpy()
            center = section_nodes[:, :3]
            frames = section_nodes[:, 3:12].reshape(2, 3, 3)
            length = section.length[j - start : j - start + 1]
            strain = _strain(center, frames, length)[0] - rod.rest[j].numpy()
            if strain[2] + section.material.radius * np.linalg.norm(strain[3:5]) <= 0:
                return
            # Cosserat failure separates sections. The third director is
            # their material normal even when the centerline is sheared.
            n = frames[:, :, 2].sum(0)
            n /= np.linalg.norm(n)
            a = center[0] + (coordinate - j) * (center[1] - center[0])
            lo = hi = 0.0
            t = np.zeros(3)
        else:
            n = _direction(w, x, live, pos, force)
            if n is None:
                return
            y = points - a
            planar = y - np.outer(y @ n, n)
            t = np.linalg.svd(planar, full_matrices=False)[2][0]
            t -= n * (t @ n)
            s = planar @ t
            lo, hi = s.min(), s.max()
        work = float(dW.sum()) / w.model.units_per_meter**2
        self.work += work
        self.energy[live] += pos[:, None, None] * (work / pos.sum()) * np.outer(n, n)
        # Each endpoint accounts for half a material sample beyond the
        # witness. Shell edges instead carry their individual thickness.
        if self.material == "rod":
            width = np.pi * h
        elif self.thickness is not None:
            width = np.sum(self.thickness[live])
        else:
            width = hi - lo + h
        cost = self.gc * h * width / w.model.units_per_meter**2
        # Integrate only the work in one material band across the opening.
        # Linear shape functions distribute a broad load over distinct bands.
        distance = np.abs((x[live] - a) @ n)
        support = length[0] if self.material == "rod" else h
        fraction = np.maximum(0, 1 - distance / support)
        ratio = (fraction @ (n @ self.energy[live] @ n)) / cost
        live = live[fraction > 0]
        crack = Crack(a + t * lo, n, a + t * hi if hi > lo else None, h)
        if self.material == "rod":
            crack = Crack(
                a, n, None, h, edge=int(j - start), fraction=float(coordinate - j)
            )
            if ratio < 1:
                self.remaining[j] = min(self.remaining[j], 1 - ratio)
                self.soften(rod)
            ratio += self.preload[j] / cost
        self.peak = max(self.peak, min(1.0, ratio))
        if ratio < 1:
            return
        return ratio, strand, crack, live, cost

    def publish(self, top, index, strand, crack, live, cost):
        saved = self.energy[live]
        self.energy[live] = 0
        committed = False
        try:
            committed = (
                top._apply("fracture", strand, self.material, crack, env_id=index)
                is not None
            )
        except (NonmanifoldEdge, OpeningConflict):
            # Retain work until there is a conforming, collision-free split.
            pass
        finally:
            if not committed:
                self.energy[live] = saved
        if committed:
            self.spent += float(cost)

    def soften(self, rod):
        props = rod.props.numpy()
        base = np.repeat(np.array([r.stiffness for r in rod.rods]), rod.sizes, axis=0)
        props[:, 6:12] = base * self.remaining[:, None]
        rod.props.copy_(props)
