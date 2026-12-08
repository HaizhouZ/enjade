"""Bind the bounded spatial LP to a deformable or articulated mesh using live DAT buffers."""
import numpy as np

from enjade.aot.dispatch import artifact_directory, programs
from enjade.common.fields import Field
from enjade.common import runtime as gpu
from .rows import joint_tables


def final_row_capacity(model, capacity):
    rigid_vertices = model.data.vertex_body.shape[0] - model.soft_vertex_count
    joint_rows = sum(42 if joint.kind == "prismatic" else 12 for joint in model.joints)
    return 6 * rigid_vertices + joint_rows + 4 * capacity


class MeshSpatial:
    def __init__(self, solver, model, meta, bind, *, ratio_probe, final_ubt, cloth_final_lp):
        j = solver.joint_acceptance
        dat, g = solver.dat, solver.integration
        ns, nb = model.soft_vertex_count, len(model.bodies)
        nv = g.displacement.shape[1]
        if g.displacement.shape[0] != 1 or model.data.dat_group is not None:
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

        def empty(shape, dtype, *, sparse=False):
            return hold(gpu.empty(shape, dtype=dtype, sparse=sparse))

        c = dat.candidates
        header = solver.contact.world_group[0].header
        capacity = int(dat.search_data.capacity)
        stride = c.Geometry.shape[-1]
        gamma = float(np.float32(model.contact.dat_gamma))
        delta, status = g.displacement, g.status
        a, t = (j.rigid.anchor, j.rigid.trial) if j is not None else (g.anchor, g.trial)
        modes = empty((max(nb, 1), 4, 3, 3), "float64")
        vertex_body = model.data.vertex_body if nb else np.full(nv, -1, dtype=np.int32)
        owners = np.asarray(vertex_body.numpy() if isinstance(vertex_body, gpu.Tensor) else vertex_body, dtype='i')
        expected = np.repeat(np.arange(nb, dtype=np.int32), [len(b.points) for b in model.bodies[:nb]])
        if owners.shape != (nv,) or not np.array_equal(owners[ns:], expected):
            raise ValueError("Mesh Hybrid DAT requires contiguous body vertices in body order")
        owner = array(owners, 'i')
        # Tetrahedral surface vertices and static mesh proxies keep their existing modes.
        scalar_cloth = hold(gpu.zeros((max(1, nv),), dtype=gpu.int32))
        if cloth_final_lp == "scalar" and model.soft_vertex_count:
            from cuda.bindings import driver as cuda
            from enjade.model.mesh import tensor

            stream = cuda.CUstream(gpu.current_stream().cuda_stream)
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
        rest = array(j.rigid.points.numpy()[:, :, 0], 'd') if nb else modes
        fixed = array([b.mode == "static" for b in model.bodies], 'i') if nb else owner
        desc, frames, joint_cols = joint_tables(meta)
        desc, frames = array(desc, 'i'), array(frames, 'd')
        nj = len(joint_cols)
        jc = array(joint_cols + 3*ns, 'i')
        jv, jh = empty((nj,14), "float64"), empty((nj,), "float64")
        faces = array([(v,sign*k) for body in range(nb) for sign in (1,-1)
                       for v in np.flatnonzero(owners==body) for k in (1,2,3)], 'i')
        n = 3*ns + 7*nb
        packed = hold(gpu.zeros((2*n+9,)))
        packed[:n].fill_(1.)
        caps = empty((n,), "float64")
        unit = empty((n,), "float32")
        words = (capacity+7)//8
        prefix = empty((words + 1,), "int32")
        # Scatter has consumed Raw before final selection. The next search
        # reconstructs it from Canonical and the new query results.
        ids = dat.search_data.Raw.view(4 * capacity)
        self.live_count = c.I[0,Field.candidate_count:Field.candidate_count+1]
        self.pair_capacity = capacity
        plane = dat.iteration.Caps
        self.selected_count = prefix[-1:]
        self.endpoint_ids = ids
        mask_offset = int(header[Field.collision_vertex_mask])
        rows = faces.shape[0] + nj + ids.shape[0]
        cols = empty((2 * rows,), "int32", sparse=rows >= 1 << 20)
        vals = (j.row_storage[:28 * rows].view("float64") if j is not None
                else empty((14 * rows,), "float64", sparse=rows >= 1 << 20))
        bounds = empty((rows,), "float64", sparse=rows >= 1 << 20)
        count = empty((1,), "int32")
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
        masks = empty((words,), "uint32")
        totals = empty((512,), "int32")
        ranges = array(np.r_[0, np.cumsum(np.bincount(owners[ns:], minlength=nb))], 'i')
        upper, flip = empty((n,), "float64"), empty((n,), "int32")
        self.price_flips = flip
        chord_threads = ((ns + nb + 31) // 32) * 32 + 12 * (nv - ns)
        self.stages = []
        if nb:
            self.stages.append(bind(dat_kernels.decompose_velocity, a, t, i32(nb), modes, status, blocks=(nb + 3) // 4))
        self.stages.append(bind(dat_kernels.prepare_point_modes, src, plane, fixed, i32(nb), i32(nv-ns),
                                caps, packed, cache, chords, blocks=(chord_threads + 127) // 128))
        if nj:
            self.stages.append(bind(dat_kernels.joint_rows, a, t, modes, desc, frames, status, jv, jh,
                                    blocks=desc.shape[0]))
        self.stages += [
            bind(dat_kernels.spatial_select_prepared, src, chords, self.live_count, i32(capacity),
                 masks, prefix, totals, ids),
            bind(dat_kernels.spatial_pack_cached_velocity, src, count, cols, vals, bounds, cache),
            bind(dat_kernels.prepare_objective,
                 a, t, cache, ranges, delta, caps, i32(ns), i32(nb), upper, flip, packed,
                 count, cols, vals, bounds, i32(ratio_probe), scalar_cloth),
        ]
        if final_ubt:
            tightened = empty((n,), "float32")
            tighten = bind(dat_kernels.tighten_final, count, cols, vals, bounds, packed, tightened, blocks=32)
            def apply_ubt():
                tightened.copy_(packed[:n])
                tighten()
                packed[:n].copy_(tightened)
            self.stages.append(apply_ubt)
        self.admission, solve_lp = bind_admission(cols, vals, bounds, count, packed, unit, status, tolerance, bind)
        self.device = self.admission
        self.stages.extend([solve_lp, bind(dat_kernels.restore_ratios, unit, upper, flip, i32(n), blocks=(n+127)//128),
                            bind(dat_kernels.accept_spatial_motion, unit, caps, a, t, modes, delta, i32(ns),
                                 i32(nb), status, delta, g.factors, a, scalar_cloth, blocks=(max(3*ns, 12*nb)+127)//128)])
        if j is not None:
            j.bind_maximal_path(model)
            j._call_rows = lambda: None
            j.solve = self.solve
            j.call_publish = lambda: None
        self.unit, self.caps, self.costs = unit, caps, packed[n+9:]
        self.packed_rows = (count,cols,vals,bounds,faces.shape[0],nj)
        self.capacity_bytes = sum(v.numel()*v.element_size() for v in self.buffers + self.device.buffers)

    def solve(self):
        for launch in self.stages:
            launch()


def bind_final_dual(solver, model, metadata, bind, *, ratio_probe=0, final_ubt=False, cloth_final_lp="scalar"):
    """Share the live state and attach the component LP only to final acceptance."""
    from copy import copy
    from dataclasses import fields, replace
    from cutlass.cute.runtime import load_module

    if solver.dat.search_builder is None:
        raise ValueError("Mesh Hybrid DAT requires mesh contact search trees")

    final = copy(solver)
    final.dat = copy(solver.dat)
    # bind() installs broad/scatter phases on its builder. Keep the scalar
    # anchor refit paired with the Dop buffers used by incremental VT/EE grow.
    # The spatial pass still shares the page arena and always refits its trees.
    final.dat.search_builder = copy(solver.dat.search_builder)
    final.joint_acceptance = copy(solver.joint_acceptance)
    final.point_calls = ()
    final.dat.initializers = solver.dat.scalar_initializers
    # A different support bound cannot reuse candidates certified on the scalar chord.
    # Both searches share the page arena. Prediction forces a refit on the next frame.
    support = artifact_directory() / "solver__hybrid_dat_search.so"
    module = load_module(str(support))
    search = programs().contact.dat_search
    overrides = {}
    for kind in (0, 1):
        for name, choices in (("refit", (kind, True, 128, True, False)),
                              ("group_query", (kind, True, False)),
                              ("query_grow_small", (kind, True, False))):
            original = getattr(search, name)(*choices)
            attr, = (f.name for f in fields(search) if getattr(search, f.name) is original)
            suffix = "_".join(str(choice).lower() for choice in choices)
            entry = f"solver_hybrid_dat_search_{name}_{suffix}"
            overrides[attr] = module[entry]
    spatial_search = final.dat.search_builder.bind(final.dat, tree_kernels=replace(search, **overrides))[True]
    final.dat.search = {False: (*spatial_search, solver.dat.search[True][-1])}
    dual = MeshSpatial(final, model, metadata, bind, ratio_probe=ratio_probe, final_ubt=final_ubt, cloth_final_lp=cloth_final_lp)
    if final.joint_acceptance is None:
        dual.final_dat = final.dat  # Bound search kernels hold weak references.
        header = final.dat._bind("header", (), final.dat.search_data.capacity, refresh=True)
        stages = (*solver.before_outer, *final.dat.initializers, *spatial_search, header,
                  dual.solve, *solver.point_publish)

        def accept_points(reset):
            for stage in stages:
                stage()

        solver.final_accept = accept_points
    else:
        solver.final_accept = final.accept
    return dual
