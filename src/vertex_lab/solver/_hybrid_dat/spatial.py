"""Bind the bounded spatial LP to the Franka frame graph, using live DAT buffers."""
import numpy as np

from vertex_lab.aot.dispatch import artifact_directory, programs
from vertex_lab.common.fields import Field
from vertex_lab.common import runtime as gpu
from .rows import joint_tables


class FrankaSpatial:
    def __init__(self, solver, model, meta, *, ratio_probe, final_ubt):
        j = solver.joint_acceptance
        dat, g = solver.dat, solver.integration
        ns, nb = model.soft_vertex_count, len(model.bodies)
        nv = g.displacement.shape[1]
        assert (nb, len(model.joints)) == (10, 9) and model.bodies[0].mode == "static"
        assert g.displacement.shape[0] == 1 and model.data.dat_group is None
        np.testing.assert_array_equal(model.planes, [[0., 0., 1., 0.]])
        self.buffers = []

        def hold(buffer):
            self.buffers.append(buffer)
            return buffer

        def array(data, dtype):
            return hold(gpu.tensor(np.asarray(data, dtype)))

        def empty(shape, dtype):
            return hold(gpu.empty(shape, dtype=dtype))

        c = dat.candidates
        header = c.I.numpy()[0]
        capacity = int(dat.search_data.capacity)
        stride = c.Geometry.shape[-1]
        gamma = float(g.scalars.numpy()[0, header[Field.dat_gamma]])
        a, t, delta, status = j.rigid.anchor, j.rigid.trial, g.displacement, g.status
        modes = empty((nb, 4, 3, 3), "float64")
        vertex_body = model.data.vertex_body
        owners = np.asarray(vertex_body.numpy() if isinstance(vertex_body, gpu.Tensor) else vertex_body, dtype='i')
        owner = array(owners, 'i')
        rest = array(j.rigid.points.numpy()[:, :, 0], 'd')
        fixed = array([b.mode == "static" for b in model.bodies], 'i')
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
        ids = empty((4*capacity,), "int32")
        self.live_count = c.I[0,Field.candidate_count:Field.candidate_count+1]
        self.pair_capacity = capacity
        plane = dat.iteration.Caps
        self.selected_count = prefix[-1:]
        self.endpoint_ids = ids
        mask_offset = int(header[Field.collision_vertex_mask])
        rows = faces.shape[0] + nj + ids.shape[0]
        cols = empty((2 * rows,), "int32")
        vals, bounds = empty((14*rows,), "float64"), empty((rows,), "float64")
        count = empty((1,), "int32")
        tolerance = 8e-7*float(g.scalars.numpy()[0,header[Field.length_scale]])
        import cutlass
        from vertex_lab.contact import dat_joint as dat_kernels
        from vertex_lab.contact.dat_rows import bind_admission
        bind = dat_kernels.bind_program
        i32, f32 = cutlass.Int32, cutlass.Float32
        scalars = g.scalars.view(-1)
        src = dat_kernels.SpatialSourceRows(
            faces, owner, jc, ids, self.selected_count, c.I.view(-1)[int(header[Field.dat_candidates]):],
            rest, modes, jv, jh, caps, a, t, c.Geometry, c.Coefficients, delta, g.positions,
            scalars[int(header[Field.collision_thickness]):], c.I.view(-1)[mask_offset:], status,
            i32(faces.shape[0]), i32(nj), i32(ids.numel()), i32(ns), i32(stride),
            cutlass.Float64(gamma), f32(float(tolerance)), f32(float(scalars[header[Field.dat_bound_push]])), cutlass.Boolean(bool(mask_offset)))
        cache = empty((max(1, 12 * (nv - ns)),), "float64")
        chords = vals if vals.numel() >= 3 * nv else empty((3 * nv,), "float64")
        masks = empty((words,), "uint32")
        totals = empty((512,), "int32")
        ranges = array(np.r_[0, np.cumsum(np.bincount(owners[ns:], minlength=nb))], 'i')
        upper, flip = empty((n,), "float64"), empty((n,), "int32")
        self.price_flips = flip
        chord_threads = ((ns + nb + 31) // 32) * 32 + 12 * (nv - ns)
        self.stages = [
            bind(dat_kernels.decompose_velocity, a, t, i32(nb), modes, status, blocks=(nb + 3) // 4),
            bind(dat_kernels.prepare_point_modes, src, plane, fixed, i32(nb), i32(nv-ns),
                 caps, packed, cache, chords, blocks=(chord_threads + 127) // 128),
            bind(dat_kernels.joint_rows, a, t, modes, desc, frames, status, jv, jh, blocks=desc.shape[0]),
            bind(dat_kernels.spatial_select_prepared, src, chords, self.live_count, i32(capacity),
                 masks, prefix, totals, ids),
            bind(dat_kernels.spatial_pack_cached_velocity, src, count, cols, vals, bounds, cache),
            bind(dat_kernels.prepare_objective,
                 a, t, cache, ranges, delta, caps, i32(ns), i32(nb), upper, flip, packed,
                 count, cols, vals, bounds, i32(ratio_probe)),
        ]
        if final_ubt:
            tightened = empty((n,), "float32")
            tighten = bind(dat_kernels.tighten_final, count, cols, vals, bounds, packed, tightened, blocks=32)
            def apply_ubt():
                tightened.copy_(packed[:n])
                tighten()
                packed[:n].copy_(tightened)
            self.stages.append(apply_ubt)
        self.admission, solve_lp = bind_admission(cols, vals, bounds, count, packed, unit, status, tolerance)
        self.device = self.admission
        self.stages.extend([solve_lp, bind(dat_kernels.restore_ratios, unit, upper, flip, i32(n), blocks=(n+127)//128),
                            bind(dat_kernels.accept_spatial_motion, unit, caps, a, t, modes, delta, i32(ns),
                                 i32(nb), status, delta, g.factors, a, blocks=(max(3*ns, 12*nb)+127)//128)])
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


def bind_final_dual(solver, model, metadata, *, ratio_probe=0, final_ubt=False):
    """Share the live state and attach the component LP only to final acceptance."""
    from copy import copy
    from dataclasses import fields, replace
    from cutlass.cute.runtime import load_module

    final = copy(solver)
    final.dat = copy(solver.dat)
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
    dual = FrankaSpatial(final, model, metadata, ratio_probe=ratio_probe, final_ubt=final_ubt)
    solver.final_accept = final.accept
    return dual
