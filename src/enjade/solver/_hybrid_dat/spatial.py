"""Bind the bounded spatial LP to a deformable or articulated mesh using live DAT buffers."""
import numpy as np

from enjade.aot.dispatch import programs
from enjade.common.fields import Field
from enjade.common import runtime as gpu
from .rows import joint_tables


def allocate_rows(rows, *, local, storage=None):
    """LP inputs in admission order. Expanded grid rows also store 14 node IDs."""
    width = 16 if local else 2
    if width * rows >= 1 << 31:
        raise ValueError("Hybrid DAT exceeds encoded row capacity")
    sparse = rows >= 1 << 20
    cols = gpu.empty(width * rows, dtype=gpu.int32, sparse=sparse)
    values = (storage[:28 * rows].view("float64") if storage is not None
              else gpu.empty(14 * rows, dtype="float64", sparse=sparse))
    bounds = gpu.empty(rows, dtype="float64", sparse=sparse)
    return cols, values, bounds, gpu.zeros(1, dtype=gpu.int32)


def final_row_capacity(model, capacity):
    from enjade.model.joint_dat import JOINT_ROWS

    rigid_vertices = model.data.vertex_body.shape[0] - model.soft_vertex_count
    joint_rows = sum(JOINT_ROWS[joint.kind][1] for joint in model.joints)
    return 6 * rigid_vertices + joint_rows + 4 * capacity


def _box_rows(soft, counts):
    """Keep body, sign, vertex, axis order without scanning all vertices per body."""
    rows = np.empty((6 * sum(counts), 2), dtype=np.int32)
    axes = np.array([[1, 2, 3], [-1, -2, -3]], dtype=np.int32)[:, None, :]
    start = 0
    for count in counts:
        stop = start + count
        block = rows[6 * start : 6 * stop].reshape(2, count, 3, 2)
        block[..., 0] = np.arange(soft + start, soft + stop, dtype=np.int32)[:, None]
        block[..., 1] = axes
        start = stop
    return rows


def _rigid_surface(world, rigid, soft):
    from enjade.model.mesh import tensor

    counts = tuple(body.slot_count for body in world.model.bodies)
    # The rigid surface allocator shares points only after checking their exact
    # layout and values. Box rows also depend on the soft vertex prefix.
    key = (rigid.points, soft, counts)
    cache = world.preparation.spatial_surfaces
    if key not in cache:
        rest = tensor(rigid.points, "float64")
        cache[key] = rest, gpu.tensor(_box_rows(soft, counts))
    return cache[key]


class MeshSpatial:
    def __init__(self, solver, model, meta, bind, *, ratio_probe, final_ubt, cloth_final_lp):
        j = solver.joint_acceptance
        dat, g = solver.dat, solver.integration
        ns, nb = model.soft_vertex_count, len(model.bodies)
        nv = g.displacement.shape[1]
        if g.displacement.shape[0] != 1 or (model.data.dat_group is not None and model.mpm is None):
            raise ValueError("Mesh Hybrid DAT requires a single world and independent points")
        if j is None:
            if model.joints or any(b.mode != "static" for b in model.bodies):
                raise ValueError("Point-only Hybrid DAT requires stationary mesh obstacles")
            # Fixed surface vertices have zero chord and no rigid motion modes.
            ns, nb = nv, 0
        if (j is not None or len(model.planes)) and model.planes.tolist() != [[0., 0., 1., 0.]]:
            raise ValueError("Mesh Hybrid DAT currently requires one horizontal plane at z=0")
        self.buffers = []

        def hold(buffer):
            self.buffers.append(buffer)
            return buffer

        def array(data, dtype):
            return hold(gpu.tensor(np.asarray(data, dtype)))

        def empty(shape, dtype):
            return hold(gpu.empty(shape, dtype=dtype))

        c = dat.candidates
        world = solver.contact.world_group[0]
        header = world.header
        capacity = int(dat.search_data.capacity)
        stride = c.Geometry.shape[-1]
        gamma = float(np.float32(model.contact.dat_gamma))
        delta, status = g.displacement, g.status
        a, t = (j.rigid.anchor, j.rigid.trial) if j is not None else (g.anchor, g.trial)
        modes = empty((max(nb, 1), 4, 3, 3), "float64")
        if nb:
            # Model.validate checks the owner order before World packs it.
            if model.data.vertex_body.shape != (nv,) or j.rigid.points.shape != (nv - ns, 3, 1):
                raise ValueError("Mesh Hybrid DAT requires contiguous body vertices in body order")
            offset = int(header[Field.vertex_body])
            owner = g.integers[0, offset : offset + nv]
            ranges = j.rigid.ranges
            rest, faces = _rigid_surface(world, j.rigid, ns)
            fixed = array([b.mode == "static" for b in model.bodies], "i")
        else:
            owner = hold(gpu.full(nv, -1, dtype=gpu.int32))
            ranges = hold(gpu.zeros(1, dtype=gpu.int32))
            faces = empty((0, 2), "int32")
            rest, fixed = modes, owner
        # Tetrahedral surface vertices and static mesh proxies keep their existing modes.
        scalar_cloth = hold(gpu.zeros((max(1, nv),), dtype=gpu.int32))
        if cloth_final_lp == "scalar" and model.soft_vertex_count:
            from enjade.model.mesh import tensor

            stream = gpu.current_stream().native_handle
            kernels = programs().model.preparation
            triangles = tensor(model.data.tri_indices, gpu.int32)
            tets = tensor(model.data.tet_indices, gpu.int32)
            if len(triangles):
                edges = gpu.empty((0, 4), dtype=gpu.int32)
                kernels.membership_geometry_surface(
                    triangles.as_cute(1), edges.as_cute(1), scalar_cloth.as_cute(0), stream
                )
            if len(tets):
                kernels.membership_tetrahedra(tets.as_cute(1), scalar_cloth.as_cute(0), stream)
            if nv > model.soft_vertex_count:
                scalar_cloth[model.soft_vertex_count:].fill_(0)
        if model.mpm is not None:
            group = model.mpm.fem_offset
            if not np.array_equal(model.data.dat_group.numpy()[group:], np.arange(group, ns)):
                raise ValueError("MPM Hybrid DAT requires independent FEM vertices")
            scalar_cloth[:group].fill_(1)
        desc, frames, joint_cols = joint_tables(meta)
        desc, frames = array(desc, 'i'), array(frames, 'd')
        nj = len(joint_cols)
        jc = array(joint_cols + 3*ns, 'i')
        jv, jh = empty((nj,14), "float64"), empty((nj,), "float64")
        n = 3*ns + 7*nb
        packed = hold(gpu.zeros((2*n+9,)))
        packed[:n].fill_(1.)
        caps = empty((n,), "float64")
        unit = empty((n,), "float32")
        words = (capacity+7)//8
        # Scatter has consumed Raw before final selection. The next search
        # reconstructs it from Canonical and the new query results.
        ids = dat.search_data.Raw.view(4 * capacity)
        self.live_count = c.I[0,Field.candidate_count:Field.candidate_count+1]
        plane = dat.iteration.Caps
        mask_offset = int(header[Field.collision_vertex_mask])
        rows = faces.shape[0] + nj + ids.shape[0]
        local = model.mpm is not None
        self.local_grid = None
        self.preclip = None
        lp = allocate_rows(rows, local=local, storage=j.row_storage if j is not None else None)
        self.buffers.extend(lp)
        cols, vals, bounds, count = lp
        prefix = None if local else empty((words + 1,), "int32")
        self.selected_count = count if local else prefix[-1:]
        tolerance = 8e-7*float(np.float32(model.units_per_meter))
        import cutlass
        from enjade.contact import dat_joint as dat_kernels
        from enjade.contact.dat_rows import bind_admission
        i32, f32 = cutlass.Int32, cutlass.Float32
        scalars = g.scalars.view(-1)
        src = dat_kernels.SpatialSourceRows(
            faces, owner, jc, ids, self.selected_count, c.I.view(-1)[g.integers.shape[1]:],
            rest, modes, jv, jh, caps, a, t, c.Geometry, c.Coefficients, delta, g.positions,
            scalars[int(header[Field.collision_thickness]):], c.I.view(-1)[mask_offset:], status,
            i32(faces.shape[0]), i32(nj), i32(ids.numel()), i32(ns), i32(stride),
            cutlass.Float64(gamma), f32(float(tolerance)), f32(model.contact.dat_bound_push * model.units_per_meter), cutlass.Boolean(bool(mask_offset)), scalar_cloth)
        cache = empty((max(1, 12 * (nv - ns)),), "float64")
        chords = vals if vals.numel() >= 3 * nv else empty((3 * nv,), "float64")
        upper, flip = empty((n,), "float64"), empty((n,), "int32")
        chord_threads = ((ns + nb + 31) // 32) * 32 + 12 * (nv - ns)
        self.stages = []
        self.rod = None
        if getattr(model, "rod_sections", None) is not None:
            from ..rod import SectionMotion
            if ratio_probe != 3 or cloth_final_lp != "scalar":
                raise ValueError("Cosserat sections require scalar unit DAT")
            self.rod = SectionMotion(world.mesh_budget, model.rod_sections, g, plane, count, cols, vals, packed, unit)
            self.stages.append(self.rod.caps)
        if nb:
            self.stages.append(bind(dat_kernels.decompose_velocity, a, t, i32(nb), modes, status, blocks=(nb + 3) // 4))
        self.stages.append(bind(dat_kernels.prepare_point_modes, src, plane, fixed, i32(nb), i32(nv-ns),
                                caps, packed, cache, chords, blocks=(chord_threads + 127) // 128))
        if nj:
            self.stages.append(bind(dat_kernels.joint_rows, a, t, modes, desc, frames, status, jv, jh,
                                    blocks=desc.shape[0]))
        if local:
            from ..mpm_grid import GridLimits, LocalGridDAT

            if world.mesh_budget.needs_grid_preclip(model):
                self.preclip = GridLimits(solver, model, spatial=True).preclip

            self.local_grid = LocalGridDAT(solver, model, lp, unit, cloth=scalar_cloth)
            self.stages.append(self.local_grid.rows)
        else:
            masks = empty((words,), "uint32")
            totals = empty((512,), "int32")
            self.stages.extend((
                bind(dat_kernels.spatial_select_prepared, src, chords, self.live_count, i32(capacity),
                     masks, prefix, totals, ids),
                bind(dat_kernels.spatial_pack_cached_velocity, src, count, cols, vals, bounds, cache),
            ))
        self.stages.append(bind(dat_kernels.prepare_objective,
                 a, t, cache, ranges, delta, caps, i32(ns), i32(nb), upper, flip, packed,
                 count, cols, vals, bounds, i32(ratio_probe), scalar_cloth, i32(world.mesh_budget.share)))
        if self.rod is not None:
            self.stages.append(self.rod.merge)
        if final_ubt:
            tightened = empty((n,), "float32")
            tighten = bind(dat_kernels.tighten_final, count, cols, vals, bounds, packed, tightened, blocks=min(32, world.mesh_budget.share))
            def apply_ubt():
                tightened.copy_(packed[:n])
                tighten()
                packed[:n].copy_(tightened)
            self.stages.append(apply_ubt)
        self.admission, solve_lp = bind_admission(*lp, packed, unit, status, tolerance, bind, budget=world.mesh_budget)
        self.stages.extend([solve_lp, bind(dat_kernels.restore_ratios, unit, upper, flip, i32(n), blocks=world.mesh_budget.workers(n)),
                            bind(dat_kernels.accept_spatial_motion, unit, caps, a, t, modes, delta, i32(ns),
                                 i32(nb), status, delta, g.factors, a, scalar_cloth, blocks=(max(3*ns, 12*nb)+127)//128)])
        if self.rod is not None:
            self.stages.insert(-1, self.rod.scatter)
        if self.local_grid is not None:
            self.stages.append(self.local_grid.lift)
        if j is not None:
            j.bind_maximal_path(model)
            j._call_rows = lambda: None
            j.solve = self.solve
            j.call_publish = lambda: None
        self.row_count = count

    def solve(self):
        for launch in self.stages:
            launch()


def terminal_search(dat):
    """Keep terminal refits separate from incremental VT/EE bounds."""
    from copy import copy

    if dat.search_builder is None:
        raise ValueError("Mesh Hybrid DAT requires mesh contact search trees")
    final = copy(dat)
    final.search_builder = copy(dat.search_builder)
    final.initializers = dat.scalar_initializers
    spatial = final.search_builder.bind(final, terminal=True)[True]
    header = final._bind("header", (), final.search_data.capacity, refresh=True)
    final.search = {False: (*spatial, header)}
    return final


def bind_final_dual(solver, model, metadata, bind, *, ratio_probe=0, final_ubt=False, cloth_final_lp="scalar"):
    """Share the live state and attach the component LP only to final acceptance."""
    from copy import copy

    final = copy(solver)
    final.dat = terminal_search(solver.dat)
    final.joint_acceptance = copy(solver.joint_acceptance)
    final.point_calls = ()
    *spatial_search, header = final.dat.search[False]
    dual = MeshSpatial(final, model, metadata, bind, ratio_probe=ratio_probe, final_ubt=final_ubt, cloth_final_lp=cloth_final_lp)
    # Use the same motion preparation for intermediate and terminal searches.
    # Grid projection must precede the swept box expansion on both paths.
    project = (dual.rod.project,) if dual.rod is not None else ()
    preclip = (dual.preclip,) if dual.preclip is not None else ()
    cover = (dual.local_grid.cover,) if dual.local_grid is not None else ()
    final.dat.initializers = (*preclip, *final.dat.initializers, *cover)
    if final.joint_acceptance is None:
        dual.final_dat = final.dat  # Bound search kernels hold weak references.
        solver.before_outer = (*solver.before_outer, *project)
        if dual.rod is not None or dual.local_grid is not None:
            solver.local_grid_accept = (
                *final.dat.initializers, *solver.dat.search[False], header,
                dual.solve if dual.rod is not None else dual.local_grid.intermediate,
                *solver.point_publish,
            )
        stages = (*solver.before_outer, *final.dat.initializers, *spatial_search, header,
                  dual.solve, *solver.point_publish)

        def accept_points(reset):
            for stage in stages:
                stage()

        solver.final_accept = accept_points
    else:
        if dual.rod is not None:
            # Always use the coupled spatial LP for these sections, including
            # the intermediate sweeps of a moving articulated scene.
            final.dat.initializers = (*project, *final.dat.initializers)
            solver.section_accept = final.accept
        solver.final_accept = final.accept
    return dual
