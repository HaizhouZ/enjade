"""Local FEM connectivity and attribute publication on reserved device storage."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.model.mesh import tensor
from enjade.model.scene import Model


@dataclass(frozen=True)
class _FEMRegion:
    """One material mesh in packed world coordinates, excluding rod tubes."""

    model: Model
    first: int
    indices: gpu.Tensor
    local: gpu.Tensor
    vertices: int
    initial: gpu.Tensor
    solid: bool

    @cached_property
    def incidence(self):
        from enjade.model.mesh import incidence

        return incidence(self.local, self.vertices)

    @cached_property
    def reference(self):
        ref = self.model.fem_reference
        return tensor(self.initial if ref is None else ref, "float64")


def mesh_region(world):
    if world._fem_region is not None:
        return world._fem_region
    packed = world.model
    first = packed.material_slice("fem").start
    model = packed if packed.rod_sections is None else packed.fem_source
    if model is None:
        raise ValueError("No FEM component in this bundle")
    d = model.data
    if (
        not packed.fem_spares and not model.bodies
        and model.mpm is None
        and (d.surface_tri_indices is not None or d.dat_group is not None)
    ):
        raise ValueError("Expected an ungrouped deformable mesh")
    from enjade.common.fields import Field
    from enjade.model.mesh import offset_indices, validate_into

    solid = bool(len(d.tet_indices))
    field = Field.tet_indices if solid else Field.tri_indices
    count = len(d.tet_indices if solid else d.tri_indices)
    total = len(packed.data.tet_indices if solid else packed.data.tri_indices)
    width = 4 if solid else 3
    end = int(world.header[field]) + width * total
    cells = world.integers[end-width*count:end].view(count, width)
    if not count:
        raise ValueError("Every node must belong to a material element")
    # Use the packed connectivity, which already includes rod and grid offsets.
    local = offset_indices(cells, -first) if first else cells
    degree = world.scratch("fem_degree", (packed.soft_vertex_count-first+1,), gpu.int32).zero_()
    programs().model.preparation.incidence_offsets(
        local.view(-1).as_cute(0), degree.as_cute(0), gpu.current_stream().native_handle,
    )
    errors = world.scratch("fem_errors", (2,), gpu.int32).zero_()
    validate_into(degree[1:len(degree)-packed.fem_spares], errors, 1, count)
    if solid:
        for values in (d.tri_materials, d.edge_bending_properties):
            if len(values):
                validate_into(tensor(values, gpu.float32), errors[1:], 0, 0)
    missing, mixed = errors.numpy()
    if mixed:
        raise ValueError("Mixed shell and tet edits require separate material meshes")
    if missing:
        raise ValueError("Every node must belong to a material element")
    span = slice(first, packed.soft_vertex_count)
    world._fem_region = _FEMRegion(
        model, first, cells, local, packed.soft_vertex_count-first,
        tensor(packed.rest[span], gpu.float32), solid,
    )
    return world._fem_region


def reserve_fem(sim, index):
    """Reserve independent material corners once, before the first frame."""
    from enjade.model.mesh import arange, concatenate, gather, offset_indices
    from enjade.model.topology import rebind_geometry

    w = sim.worlds[index]
    region = mesh_region(w)
    if w.frames or w.model.fem_spares:
        raise RuntimeError("Reserve FEM topology once before the first frame")
    model = w.model.clone()
    d = model.data
    end = model.soft_vertex_count
    n = region.vertices
    spare = w.mesh_budget.fem_slots(n, region.indices.numel())
    if not spare:
        raise ValueError("No shared FEM corners to separate")
    model.fem_spares = spare

    def insert(values, extra):
        return concatenate([values[:end], extra, values[end:]])

    def expand(values):
        return insert(values, gather(values, region.indices.view(-1)[:spare]))

    model.rest = expand(tensor(model.rest, gpu.float32))
    d.particle_flags = insert(tensor(d.particle_flags, gpu.int32), gpu.zeros(spare, dtype=gpu.int32))
    d.particle_mass = insert(tensor(d.particle_mass, gpu.float32), gpu.zeros(spare))
    d.collision_thickness = expand(tensor(d.collision_thickness, gpu.float32))
    if d.vertex_body is not None:
        d.vertex_body = insert(tensor(d.vertex_body, gpu.int32), gpu.full(spare, -1, dtype=gpu.int32))
    if d.collision_vertex_mask is not None:
        d.collision_vertex_mask = insert(tensor(d.collision_vertex_mask, gpu.int32), gpu.ones(spare, dtype=gpu.int32))
    if d.dat_group is not None:
        d.dat_group = concatenate([d.dat_group[:end], arange(len(model.rest))[end:]])
    if model.fem_reference is not None:
        ref = tensor(model.fem_reference, "float64")
        model.fem_reference = concatenate([ref, gather(ref, region.local.view(-1)[:spare])])
    nt, ne = model._soft_features()
    max_faces, max_edges = w.mesh_budget.fem_surface(len(region.indices), region.solid)
    source = region.model.data
    model.fem_padding = max_faces-len(source.tri_indices), max_edges-len(source.edge_indices)
    for field, count, extra, value in (
        ("surface_tri_indices", nt, model.fem_padding[0], model.surface_triangles),
        ("surface_edge_indices", ne, model.fem_padding[1], model.surface_edges),
    ):
        value = tensor(value, gpu.int32)
        padding = gpu.full((extra, value.shape[1]), end, dtype=gpu.int32)
        setattr(d, field, concatenate([value[:count], padding, offset_indices(value[count:], spare)]))
    q, v, target, force = map(expand, (w.position_data, w.velocity, w.target, w.force))
    force[end:end+spare].zero_()

    rebind_geometry(sim, index, model, (q, v, target, force))


def bind_surface(w, region, plan, mask, topology, elements, count, cache):
    """Bind the common triangle and edge topology at their final addresses."""
    from enjade.common.fields import Field
    from enjade.model.mesh import arange

    nt, ne = w.model._soft_features()
    nf, nb = w.mesh_budget.fem_surface(len(region.indices), region.solid)
    tf, te = nt-nf, ne-nb
    def live(field, size):
        start = int(w.header[field])
        return w.integers[start:start+size]

    triangles, lines = w.model.collision_surfaces()
    faces, edges = triangles[tf:nt], lines[te:ne]
    features = live(Field.contact_features, 3+3*nt)[3+3*tf:]
    prep, kernels = programs().model.preparation, programs().model.topology
    cells = region.indices
    nf0, ne0 = (limit-extra for limit, extra in zip((nf, nb), w.model.fem_padding))
    # At registration match the public slots once. Splits never merge material
    # faces or edges, so only corners from the same original group can meet.
    original = cells.numpy()
    if region.solid:
        raw = gpu.empty((nf, 3), dtype=gpu.int32)
        ids = arange(cells.numel()).view(-1, 4)
        keys = gpu.empty((nf, 3), dtype=gpu.uint32)
        prep.tet_boundary_faces(ids.as_cute(1), raw.as_cute(1), keys.as_cute(1),
                                gpu.current_stream().native_handle)
        own = raw.numpy()
        values = original.ravel()[own]
        rank = values.argsort(axis=1)
        sorted_ids = np.take_along_axis(own, rank, axis=1)
        _, inverse, counts = np.unique(np.sort(values, axis=1), axis=0, return_inverse=True, return_counts=True)
        if counts.max() > 2:
            raise ValueError("A facet has more than two incident tetrahedra")
        peers = np.full_like(own, -1)
        paired = inverse.argsort(kind="stable")[np.repeat(counts == 2, counts)].reshape(-1, 2)
        peers[paired.ravel()] = sorted_ids[paired[:, ::-1].ravel()]
        peers = np.take_along_axis(peers, rank.argsort(axis=1), axis=1)
        existing = faces[:nf0].numpy()
        lookup = {tuple(sorted(row)): i for i, row in enumerate(existing)}
        destinations = np.empty(nf, np.int32)
        next_slot = nf0
        for i, row in enumerate(values):
            dst = lookup.get(tuple(sorted(row)))
            if dst is None:
                dst = next_slot
                next_slot += 1
            else:
                permutation = rank[i, existing[dst].argsort().argsort()]
                own[i] = own[i, permutation]
            destinations[i] = dst
        if next_slot != nf:
            raise ValueError("FEM surface does not match the tetrahedral boundary")
        table = np.column_stack((own, peers))[destinations.argsort()]
        facet = gpu.tensor(np.ascontiguousarray(table))
        cell_faces = (table[:, 0]//4).argsort().reshape(-1, 4)
        original = original.ravel()[table[:, :3]]
    else:
        cell_faces = np.arange(nf).reshape(-1, 1)
        facet = gpu.empty(0, dtype=gpu.int32)
        # Original triangle corners never move in storage, only their vertex IDs do.
        hinges = plan.elements.view("int32")[plan.tri_count:]
        edge_ids = live(Field.edge_indices, 4*len(w.model.data.edge_indices))
        hinges = hinges[len(hinges)-region.model.valid_edge_count:]
        if len(hinges):
            neighbors = {}
            for t, row in enumerate(original):
                for h in range(3):
                    neighbors[row[h], row[(h+1)%3]] = 3*t+h
            rows = []
            for _, _, a, b in hinges[:, :4].numpy():
                left, right = neighbors[a, b], neighbors[b, a]
                def step(c, j):
                    return 3*(c//3)+(c+j)%3
                rows.append((step(left, 2), step(right, 2), left, step(left, 1), step(right, 1), right))
            corners = gpu.tensor(rows, dtype=gpu.int32)

    endpoints = np.column_stack((original.ravel(), np.roll(original, -1, axis=1).ravel()))
    unique, inverse, counts = np.unique(np.sort(endpoints, axis=1), axis=0,
                                         return_inverse=True, return_counts=True)
    order = gpu.tensor(inverse.argsort(kind="stable").astype(np.int32))
    starts = np.r_[0, counts.cumsum()].astype(np.int32)
    slots = np.full(nb, -1, np.int32)
    lookup = {tuple(row): i for i, row in enumerate(unique)}
    per_edge = 2 if region.solid else 1
    for e, row in enumerate(edges[:ne0].numpy()[:, 2:]):
        slots[starts[lookup[tuple(sorted(row))]]//per_edge] = e
    slots[slots < 0] = np.arange(ne0, nb)
    starts, slots = gpu.tensor(starts), gpu.tensor(slots)
    workers = w.mesh_budget.workers(len(unique))

    # Each tetrahedron contributes two half-edges to each original edge.
    cell_edges = np.sort(inverse.reshape(-1, 3)[cell_faces].reshape(len(cells), -1), axis=1)
    stencil = gpu.tensor(np.column_stack((cell_faces, cell_edges[:, ::per_edge])).astype(np.int32))
    if not region.solid and len(hinges):
        ids = np.full(len(unique), -1, np.int32)
        for i, (_, _, a, b) in enumerate(hinges[:, :4].numpy()):
            ids[lookup[tuple(sorted((a, b)))]] = i
        hinge_ids = gpu.tensor(ids)
    queue = gpu.empty(len(unique)+1, dtype=gpu.int32)
    dirty = gpu.zeros(len(unique), dtype=gpu.int32)
    empty = gpu.empty(0, dtype=gpu.int32)
    triangles = w.model.surface_triangles[tf:nt]
    lines_out = w.model.surface_edges[te:ne]
    fluid = w.flow.tri[tf:nt] if w.flow is not None else empty
    if fluid.data_ptr() in (triangles.data_ptr(), faces.data_ptr()):
        fluid = empty
    if triangles.data_ptr() == faces.data_ptr():
        triangles = empty
    if lines_out.data_ptr() == edges.data_ptr():
        lines_out = empty

    def publish(changed):
        stream = gpu.current_stream().native_handle
        queue[:1].zero_()
        kernels.expose(
            *(v.cute_flat for v in (cells, *topology.stars, topology.events, count, changed, facet,
                                    stencil, faces, mask, dirty, queue, elements,
                                    triangles, fluid, cache)),
            region.first, cells.shape[1], workers, stream,
        )
        if not region.solid:
            if len(hinges):
                kernels.hinge(cells.cute_flat, corners.cute_flat, hinges.cute_flat,
                              edge_ids.cute_flat, queue.cute_flat, hinge_ids.cute_flat, workers, stream)
        kernels.surface(
            *(v.cute_flat for v in (faces, edges, order, starts, slots, features, changed, queue, dirty, lines_out)),
            region.first, w.n+te, workers, stream,
        )
        if w.flow is not None and w.flow.dirty is not None:
            w.flow.dirty.fill_(1)

    return publish


def fem_samples(values, span, first, events, budget):
    """Resolve live rows on explicit readback only, for a frame or a recording."""
    from enjade.model.mesh import active_indices, gather

    count, base = map(int, events[:2].numpy())
    axis = values.ndim - 2
    original = values[:, span] if axis else values[span]
    if not count:
        return original
    start, stop = span.start - first, span.stop - first
    children = slice(first + base, first + base + count)
    if start == 0 and stop == base:
        live = slice(first, children.stop)
        return values[:, live] if axis else values[live]
    mask = gpu.empty(count, dtype=gpu.int32)
    programs().model.topology.descendants(
        events.cute_flat, mask.cute_flat, start, stop, budget.workers(count), gpu.current_stream().native_handle,
    )
    ids = active_indices(mask)
    if not len(ids):
        return original
    extra = (gpu.stack([gather(values[i, children], ids) for i in range(len(values))])
             if axis else gather(values[children], ids))
    return gpu.cat([original, extra], dim=axis)


class FEMTopology:
    """Internal GPU data edits. No simulation stage requests or schedules splits."""

    def __init__(self, w, solver):
        from enjade.common.fields import Field

        self.span = w.model.material_slice("fem")
        region = mesh_region(w)
        cells, local = region.indices, region.local
        n, first = region.vertices, region.first
        width = cells.shape[1]
        assembly = solver.assembly
        plan = assembly.local.plan
        stop = len(plan.elements) if region.solid else plan.tri_count
        elements = plan.elements.view("int32")[stop-len(cells):stop]
        # A rest simplex contributes equally to its corners. Its measure
        # remains constant between breaks, including under plastic flow.
        x = region.reference.numpy()[local.numpy()]
        d = x[:, 1:]-x[:, :1]
        measure = np.sqrt(np.maximum(0., np.linalg.det(d @ d.transpose(0, 2, 1))))
        weights = gpu.tensor(measure)
        flags = w.integers[int(w.header[Field.particle_flags]):][self.span]
        mask = w.integers[int(w.header[Field.collision_vertex_mask]):][self.span]
        mass = w.model.data.particle_mass[self.span]
        widths = w.scalars[int(w.header[Field.collision_thickness]):][:w.n]
        thickness = widths[self.span]
        position = w.position_data[self.span]
        self.events = gpu.zeros(w.model.fem_spares+2, dtype=gpu.int32)
        self.events[1:2].fill_(n-w.model.fem_spares)
        bounds, entries = region.incidence
        self.stars = bounds[:-1].clone(), bounds[1:].clone(), entries
        offsets, stops, entries = self.stars
        touched = gpu.zeros(n, dtype=gpu.int32)
        if w.bonds is not None:
            layer = w.bonds._device
            pairs = layer.pairs.view(-1, 3)
            face_ids = w.bonds._layout._faces.view(-1)
            scratch = gpu.empty_like(layer.order)
        kernels = programs().model.topology
        workers = w.mesh_budget.workers(n)
        count = gpu.zeros(1, dtype=gpu.int32)
        dat = solver.dat
        cache = (gpu.empty(0, dtype=gpu.int32) if dat.search_builder is None
                 else dat.search_data.vertex_dirty[0, self.span])
        publish = bind_surface(w, region, plan, mask, self, elements, count, cache)
        fractions = gpu.empty(n)
        empty = count[:0]
        area, groups, starts, inc = mass[:0], empty, empty, empty
        if w.model.contact.reference_area > 0:
            area = w.scalars[int(w.header[Field.contact_area]):][self.span]
            groups = w.integers[int(w.header[Field.contact_component]):][self.span]
            starts = w.integers[int(w.header[Field.tri_offsets]):][self.span]
            inc = w.integers[int(w.header[Field.tri_inc]):][:3*len(w.model.data.tri_indices)]
        tri_start = 3*(len(w.model.data.tri_indices)-len(cells)) if not region.solid else 0
        pattern = solver.assembly.material
        targets = [area, groups, starts, inc, region.indices, self.events,
                   solver.assembly.local.plan.elements, *self.stars, *w.model.collision_geometry, flags, mask,
                   w.model.surface_triangles, w.model.surface_edges]
        if w.bonds is not None:
            targets.extend((pairs, layer.rows, layer.order))
        if region.first:
            targets.append(region.local)
        if w.flow is not None:
            targets.append(w.flow.tri)
        for name in ("offsets", "incidence", "pairs", "pair_rows", "tiles", "contributions", "sources",
                     "rows", "columns"):
            targets.append(getattr(pattern, name))
        for field, size in ((Field.edge_indices, 4*len(w.model.data.edge_indices)),
                            (Field.contact_features, 3+3*len(w.model.collision_geometry[0]))):
            offset = int(w.header[field])
            targets.append(w.integers[offset:offset+size])
        for field in (Field.particle_mass, Field.collision_thickness):
            offset = int(w.header[field])
            targets.append(w.scalars[offset:offset+w.n])
        unique = {t.data_ptr(): t for t in targets if t.numel()}
        self.initial = [(t, t.clone()) for t in unique.values()]
        degrees = assembly.data.degrees if w.mpm is None else touched[:0]

        def update(queue, sides):
            """A unique live vertex queue and per-corner child bits, produced on device."""
            stream = gpu.current_stream().native_handle
            count.zero_()
            kernels.partition(
                *(t.cute_flat for t in (queue, sides, cells, local, *self.stars, weights,
                                        self.events, count, touched, fractions)),
                first, width, workers, stream,
            )
            publish(touched)
            kernels.inherit(
                *(t.cute_flat for t in (self.events, count, flags, mass, thickness, position,
                    w.velocity[self.span], w.target[self.span], w.force[self.span], mask, fractions,
                    w.anchor[self.span], w.trial[self.span], area, groups, starts, inc, offsets, entries, touched)),
                tri_start, workers, stream,
            )
            if w.bonds is not None:
                # Face and quadrature IDs are stable. Only their corner IDs change.
                programs().solver.cohesive.split(
                    *(t.cute_flat for t in (local, face_ids, pairs, layer.rows, layer.order,
                                            scratch, self.events, count)),
                    workers, stream,
                )
            assembly.refresh_material(self.events, count, first, degrees)

        self.update = update
