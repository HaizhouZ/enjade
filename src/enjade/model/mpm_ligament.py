"""Event-time material connections across partially cut particle fields."""

from dataclasses import dataclass

import numpy as np

from enjade.common.particle_diagnostics import component_labels


@dataclass(frozen=True)
class Ligament:
    edges: np.ndarray
    law: np.ndarray
    roots: np.ndarray

    def __post_init__(self):
        for array in (self.edges, self.law, self.roots):
            array.flags.writeable = False


def _crossings(x, distance, edges, intersects):
    """Intersect the current material segments with the blade disk."""
    i, j = edges.T
    cross = (distance[i] < 0) != (distance[j] < 0)
    if np.any(cross):
        a, b = i[cross], j[cross]
        t = distance[a] / (distance[a] - distance[b])
        hit = x[a] + t[:, None] * (x[b] - x[a])
        cross[cross] = intersects(hit)
    return cross


def _neighbours(ref, size, left=None, right=None):
    """Material neighbours within one reference particle body diagonal."""
    from scipy.spatial import cKDTree

    tol = 8 * np.finfo(np.float32).eps * np.max(np.abs(ref))
    if left is None:
        radius = np.sqrt(3) * size.max() + tol
        i, j = cKDTree(ref).query_pairs(radius, output_type="ndarray").T
    else:
        radius = np.sqrt(3) * 0.5 * (size[left].max() + size[right].max()) + tol
        pairs = cKDTree(ref[left]).sparse_distance_matrix(
            cKDTree(ref[right]), radius, output_type="coo_matrix"
        )
        i, j = left[pairs.row], right[pairs.col]
    horizon = np.sqrt(3) * 0.5 * (size[i] + size[j])
    keep = np.linalg.norm(ref[i] - ref[j], axis=1) <= horizon + tol
    return np.column_stack((i[keep], j[keep])).astype(np.int32)


def reference_graph(m, size):
    """Use only reference neighbours and velocity discontinuities as material boundaries."""
    edges = _neighbours(m.material_reference.numpy().astype(float), size)
    if m.labels is not None:
        fields = m.labels.numpy()
        i, j = edges.T
        edges = edges[fields[i] == fields[j]]
    groups = component_labels(len(size), *edges.T)
    return edges, np.unique(groups, return_inverse=True)[1]


def _law(m, x, edges, volume):
    """Elastic central-force links initialized stress-free at insertion."""
    i, j = edges.T
    horizon = np.sqrt(3) * 0.5 * (np.cbrt(volume[i]) + np.cbrt(volume[j]))
    rest = np.linalg.norm(x[i] - x[j], axis=1)
    if np.any(rest <= 0):
        raise ValueError("A material connection requires distinct endpoints")
    # Match 1/2 E strain^2 for homogeneous uniaxial extension in the
    # continuum angular average (mean cos^4 = 1/5, unordered pairs).
    young = np.repeat([law.young for _, law in m.regions], [n for n, _ in m.regions])
    k = (
        (15 / (2 * np.pi))
        * (2 / (1 / young[i] + 1 / young[j]))
        * volume[i]
        * volume[j]
        / (horizon**3 * rest**2)
    )
    law = np.column_stack((rest, k)).astype(np.float32)
    if not np.all(np.isfinite(law)) or np.any(law <= 0):
        raise ValueError("Invalid ligament stiffness or length")
    return law


def cut_ligament(m, x, labels, selected, active, distance, intersects, natural):
    """Plan a partial or repeated cut, without mutating the captured world."""
    edges, laws = [], []
    touched = np.zeros(len(x), dtype=bool)
    old = m.ligament
    if old is not None:
        # Contact damage propagates on existing links by their own work.
        if not natural:
            sever = _crossings(x, distance, old.edges, intersects)
            touched[old.edges[sever].ravel()] = True
            edges.append(old.edges[~sever])
            laws.append(old.law[~sever])
        else:
            edges.append(old.edges)
            laws.append(old.law)

    split = selected.copy()
    partial = np.unique(labels[selected & ~active])
    if len(partial):
        ref = m.material_reference.numpy().astype(float)
        volume = m.volume.numpy().astype(float).reshape(-1)
        size = np.cbrt(volume)
    for label in partial:
        group = np.flatnonzero(selected & (labels == label))
        left = distance[group] < 0
        pairs = _neighbours(ref, size, group[left], group[~left])
        cut = _crossings(x, distance, pairs, intersects)
        if not cut.any():
            # Sparse samples cannot certify a disconnected cross-section.
            if not len(pairs) and all(
                np.any(active[group] & mask)
                for mask in (distance[group] < 0, distance[group] >= 0)
            ):
                raise ValueError(
                    "Cannot resolve whether this disk disconnects the particle field"
                )
            split[group] = False
            continue
        touched[pairs[cut].ravel()] = True
        if not cut.all():
            edges.append(pairs[~cut])
            laws.append(_law(m, x, pairs[~cut], volume))
    if not split.any() and not touched.any():
        return None
    ids, fields = np.unique(2 * labels + (split & (distance >= 0)), return_inverse=True)
    fields = fields.astype(np.int32)
    if any(len(e) for e in edges):
        ligament, count = components(
            fields, np.concatenate(edges), np.concatenate(laws)
        )
    else:
        ligament, count = None, len(ids)
    return fields, ligament, count, (active & split) | touched, ids


def components(fields, pairs, law):
    """Use the same field connectivity for cutting, failure and momentum."""
    n = int(fields.max()) + 1
    if not len(pairs):
        return None, n
    a, b = fields[pairs].T
    if np.any(a == b):
        raise ValueError("Ligament endpoints must use distinct velocity fields")
    labels = component_labels(n, a, b)
    roots = np.unique(labels, return_index=True)[1].astype(np.int32)
    return Ligament(pairs, law, roots[labels]), len(roots)


@dataclass(frozen=True)
class LinkFailure:
    edges: np.ndarray
    log_strain: np.ndarray
    released_energy: float


def release(m, limit):
    """Remove links whose current tensile log strain exceeds the limit."""
    if not np.isscalar(limit) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Expected a positive finite ligament strain")
    links = m.ligament
    if links is None:
        return None
    x = m.x.numpy().astype(float)
    i, j = links.edges.T
    rest, k = links.law.T.astype(float)
    length = np.linalg.norm(x[i] - x[j], axis=1)
    failed = np.zeros(len(length), dtype=bool)
    tensile = length > rest
    failed[tensile] = np.log(length[tensile] / rest[tensile]) > limit
    return _release(m, failed, length, rest, k)


class ContactFracture:
    """Reference bonds and GPU work history. Host accessors are explicit reports."""

    material = "mpm"

    def __init__(self, m, toughness):
        from enjade.common import runtime as gpu

        if not m.settings.separate_fragments or m.ligament is not None:
            raise ValueError("Enable contact fracture on intact MPM with separate_fragments")
        if not np.isfinite(toughness) or toughness <= 0:
            raise ValueError("Fracture energy must be positive and finite")
        self.gc = toughness
        n = len(m.x)
        volume = m.volume.numpy().astype(float).reshape(-1)
        h = np.cbrt(volume)
        ref = m.material_reference.numpy().astype(float)
        edges, groups = reference_graph(m, h)
        i, j = edges.T
        self.first = m.fragment_count
        self.count = int(groups.max()) + 1
        self.capacity = len(edges)
        if not self.capacity:
            raise ValueError("Contact fracture requires material neighbours")
        # Area dual to the radial quadrature of _law.
        law = _law(m, ref, edges, volume)
        law[:, 0] = toughness * (4 / np.pi) * (h[i] * h[j])**3 / (np.sqrt(3) * 0.5 * (h[i] + h[j]))**4
        threshold = (toughness * h**2).astype(np.float32)
        # Resolve incident motion over the time for a shear wave to cross
        # a cell, including impacts arrested by a single contact solve.
        shear_speed = min(np.sqrt(law.young/(2*(1+law.poisson)*law.density))
                          for _, law in m.regions)
        # One grid interval on each side of an incident bond, in reference
        # particle layers. Each endpoint already accounts for the first layer.
        self.support = max(1, int(np.ceil(m.settings.spacing/h.min()-np.finfo(np.float32).eps)))
        self.relaxation = float(m.settings.dt/(m.settings.dt+m.settings.spacing/shear_speed))
        order = np.argsort(edges.ravel())
        offsets = np.r_[0, np.bincount(edges.ravel(), minlength=n).cumsum()].astype(np.int32)
        self.reference = (gpu.tensor(threshold), *(gpu.tensor(np.asarray(x, dtype=np.int32)) for x in (
            groups, offsets, edges.ravel()[order ^ 1], order // 2, edges,
        )), gpu.tensor(law))
        # Only the next proposal needs scratch storage. Accepted cracks live
        # in particle fields and bonds, independent of the loading direction.
        self.storage = gpu.zeros(n)
        self.patch = gpu.empty(n)
        self.seed = gpu.zeros(4, dtype=gpu.int32)
        self.band = gpu.zeros(n, dtype=gpu.int32)
        self.moment = gpu.zeros(23)
        self.frame = gpu.zeros(9)
        self.profile = gpu.zeros((m.settings.nodes, 2))
        self.used = gpu.tensor(np.array([self.first], np.int32))
        self.rest = gpu.zeros(len(edges))
        self.share = gpu.zeros(n)
        self.degree = gpu.zeros(n, dtype=gpu.int32)
        self.totals = gpu.zeros(2)
        # One record per accepted step with at least one newly broken bond.
        self.events = gpu.zeros(5 + len(edges), dtype=gpu.int32)
        self.events[4:5].fill_(self.first)
        self.bonds = (
            gpu.empty((len(edges), 2), dtype=gpu.int32), gpu.empty((len(edges), 2)),
            gpu.empty((len(edges), 4)), gpu.zeros(1, dtype=gpu.int32),
        )
        self.adjacent = gpu.full(n+1+2*len(edges), -1, dtype=gpu.int32)
        self.adjacent[:n+1].copy_(offsets + n + 1)
        self.roots = gpu.tensor(np.arange(max(self.first + max(2, self.count), m.fields), dtype=np.int32))

    @property
    def work(self):
        return float(self.totals[0].item())

    @property
    def spent(self):
        return float(self.totals[1].item())

    @property
    def peak(self):
        return float(self.events[:2].numpy().view(np.float32)[1])

    @property
    def energy(self):
        return self.storage.numpy()

    def links(self, m):
        count = self.link_count
        if count:
            edges, law = (a[:count].numpy() for a in self.bonds[:2])
            return components(m.labels.numpy(), edges, law)[0]

    def fragments(self):
        return int(self.events[4].item())

    @property
    def link_count(self):
        return int(self.bonds[3].item())

    @property
    def remaining_fields(self):
        """Additional independent cuts available in this captured grid."""
        return len(self.roots) - int(self.used.item())

    @property
    def retired_proxies(self):
        return int(self.proxies.numpy().sum())

    def reset_values(self, w):
        """GPU reset and trial rollback share the live topology buffers."""
        from enjade.common.fields import Field

        m = w.mpm
        offset = int(w.header[Field.collision_vertex_mask]) + m.nodes
        yield w.integers[offset:offset + m.surface], self.initial_mask
        yield m.labels, self.initial_samples[:len(m.x)]
        yield self.samples, self.initial_samples
        yield self.roots, self.initial_roots
        yield self.used, self.initial_count
        yield self.adjacent[len(m.x)+1:], -1
        yield self.band, self.initial_band
        yield self.rest, self.initial_rest
        yield self.events[4:5], self.initial_count
        for dst in (self.totals, self.storage, self.motion, self.proxies, self.events[:4],
                    self.events[5:], self.bonds[0], self.bonds[1], self.bonds[3]):
            yield dst, 0


def enable_contact_fracture(sim, index, toughness):
    """Reserve both representations and grid fields once, before stepping."""
    from dataclasses import replace
    from enjade.common import runtime as gpu
    from enjade.model.mpm_skin import skin_mesh, _owners
    from enjade.model.topology_change import TopologyChange, VertexTransfer, commit

    w = sim.worlds[index]
    m = w.mpm
    state = ContactFracture(m, toughness)
    n = len(m.x)
    settings = replace(m.settings, field_capacity=len(state.roots), continuous_embedding=True)
    new = m._copy_material(m.x, m.v, settings=settings)
    new.fracture = state
    owners = np.full(n + m.skin_count, -1, np.int32)
    transfer = vertices = faces = None
    if m.skin_count:
        samples, faces, _ = skin_mesh(w.model)
        ranges = m.skin_ranges or ((0, n, m.skin_count),)
        for k, (a, b, _) in enumerate(ranges):
            owners[a:b] = k
        owners[n:] = _owners(m, faces)
        exposed = m.point_ids
        if exposed is not None:
            owners[exposed] = -1
        vertices = np.vstack((m.x.numpy(), samples[m.point_count:]))
        faces = faces + n - m.point_count
        new.point_ids = np.arange(n, dtype=np.int32)
        labels = new.labels.numpy()
        skin = np.array([labels[a] for a, _, _ in ranges])[owners[n:]]
        new.skin_labels = gpu.tensor(np.r_[labels, skin].astype(np.int32))
        span = w.model.material_slice("mpm")
        indices = np.r_[np.flatnonzero(owners[:n] < 0), n:len(vertices)]
        src = np.full(len(vertices), -1, int)
        src[indices] = np.arange(span.start, span.stop)
        v = np.vstack((m.v.numpy(), samples[m.point_count:]))
        target, force = vertices.copy(), np.zeros_like(vertices)
        for values, old in ((v, w.velocity), (target, w.target), (force, w.force)):
            values[indices] = old[span].numpy()
        transfer = VertexTransfer(src, np.empty(0, int), vertices, v, target, force)
    state.samples = new.labels.clone() if vertices is None else new.skin_labels
    state.motion = gpu.zeros((n+w.n-w.model.soft_vertex_count, 3))
    state.initial_samples = state.samples.clone()
    state.initial_roots = state.roots.clone()
    state.initial_count = state.first
    state.initial_rest = state.initial_band = 0
    mask = np.ones(len(owners), np.int32)
    mask[:n][owners[:n] >= 0] = -1
    state.initial_mask = gpu.tensor(mask)
    state.owners = gpu.tensor(owners)
    state.proxies = gpu.zeros(int(owners.max()) + 1, dtype=gpu.int32)
    change = TopologyChange("mpm", None, transfer, (new, vertices, faces), 0, None)
    commit(sim, index, change, rod=w.rod)
    return state


def _release(m, failed, length, rest, k):
    if not failed.any():
        return None
    links = m.ligament
    keep = ~failed
    updated, count = components(m.labels.numpy(), links.edges[keep], links.law[keep])
    loss = 0.5 * np.sum(k[failed] * (length[failed] - rest[failed]) ** 2)
    event = LinkFailure(
        links.edges[failed], np.log(length[failed] / rest[failed]), float(loss)
    )
    return updated, count, event


def opening_mask(old, new, labels, fields, touched, side):
    """Move whole disconnected pieces only. Never stretch surviving links."""
    original = labels if old is None else old.roots[labels]
    selected = np.isin(original, np.unique(original[touched]))
    pieces = fields if new is None else new.roots[fields]
    left = np.unique(pieces[selected & (side < 0)])
    right = np.unique(pieces[selected & (side > 0)])
    if np.intersect1d(left, right).size:
        raise ValueError("A surviving ligament prevents an imposed opening")
    return selected
