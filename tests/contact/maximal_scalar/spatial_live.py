"""Bind the bounded spatial LP to the Franka frame graph, using live DAT buffers."""
import ctypes as C

import numpy as np

from shared_scenes import DeviceSimplex, Field, Input, OWNER_BACKEND, P, gpu, kernel, pointers
from spatial_franka import SourceRows, bind_prepared_selection, host_columns, joint_tables


class FrankaSpatial:
    def __init__(self, solver, model, meta, path_library, tie_rigid=False, tie_cloth=False, scalar_slide=False,
                 library=None, dense_columns=False, fem_dominance=False, displacement_objective=False, ratio_probe=0, snap_endpoints=False):
        j = solver.joint_acceptance
        dat, g = solver.dat, solver.integration
        ns, nb = model.soft_vertex_count, len(model.bodies)
        nv = g.displacement.shape[1]
        # path_only uses the existing 10-body, fixed-root Franka layout.
        assert (nb, len(model.joints)) == (10, 9) and model.bodies[0].mode == "static"
        assert g.displacement.shape[0] == 1 and model.data.dat_group is None
        np.testing.assert_array_equal(model.planes, [[0., 0., 1., 0.]])
        library = library or OWNER_BACKEND.with_name("libspatial_simplex.so")
        lib = C.CDLL(str(library))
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
        live = c.I.data_ptr() + 4 * Field.candidate_count
        pairs = c.I.data_ptr() + 4 * int(header[Field.dat_candidates])
        stride = c.Geometry.shape[-1]
        gamma = float(g.scalars.numpy()[0, header[Field.dat_gamma]])
        a, t, delta, status = j.rigid.anchor, j.rigid.trial, g.displacement, g.status
        modes = empty((nb, 4, 3, 3), "float64")
        owners = np.asarray(model.data.vertex_body, dtype='i')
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
        masks, prefix = empty((words,), "int32"), empty((words+1,), "int32")
        ids = empty((4*capacity,), "int32")
        select_types = [P,C.POINTER(C.c_size_t),*[P]*6,C.c_int,C.c_int,P,P,P,P,C.c_int,C.c_int,C.c_double,
                        P,P,P,C.c_int,P,P]
        select_args = [*pointers(a,t,modes,owner,rest,delta),ns,nv,pairs,*pointers(c.Geometry,c.Coefficients),
                       live,capacity,stride,gamma]
        def selection_args(chord):
            return [*select_args,chord,*pointers(masks,prefix),ids.shape[0],*pointers(ids,status)]
        def selection_workspace(library):
            size=C.c_size_t()
            kernel(library,"spatial_select_endpoints_live",select_types,[None,C.byref(size),*selection_args(None)])()
            return size,empty((max(1,(size.value+3)//4),),"int32")
        def bind_select(library):
            size,temp=selection_workspace(library)
            chord=empty((nv,3),"float64")
            return kernel(library,"spatial_select_endpoints_live",select_types,
                          [temp.data_ptr(),C.byref(size),*selection_args(chord.data_ptr())])

        self.bind_select = bind_select
        self.live_count = c.I[0,Field.candidate_count:Field.candidate_count+1]
        self.pair_capacity = capacity
        plane = dat.iteration.Caps
        self.selected_count = prefix[-1:]
        self.endpoint_ids = ids
        scalars = g.scalars.numpy()[0]
        thickness = g.scalars.data_ptr()+4*int(header[Field.collision_thickness])
        mask_offset = int(header[Field.collision_vertex_mask])
        selection = c.I.data_ptr()+4*mask_offset if mask_offset else None
        source = SourceRows(*pointers(faces,owner,jc,ids,self.selected_count),pairs,
                            *pointers(rest,modes,jv,jh,caps,a,t,c.Geometry,c.Coefficients,delta),
                            g.positions.data_ptr(),thickness,selection,status.data_ptr(),faces.shape[0],nj,ids.shape[0],
                            ns,stride,gamma,8e-7*float(scalars[header[Field.length_scale]]),
                            float(scalars[header[Field.dat_bound_push]]))
        rows = faces.shape[0] + nj + ids.shape[0]
        mask = int(tie_cloth) + 2*int(tie_rigid)
        self.owner_columns = not (dense_columns or mask) and hasattr(lib, "spatial_pack_owner_velocity")
        cols = empty(((2 if self.owner_columns else 14)*rows,), "int32")
        vals, bounds = empty((14*rows,), "float64"), empty((rows,), "float64")
        count = empty((1,), "int32")
        zero = hold(gpu.zeros((1,),dtype="int32"))
        q = Input(cols.data_ptr() if self.owner_columns else 0,vals.data_ptr(),bounds.data_ptr(),packed.data_ptr(),
                  0,0 if self.owner_columns else cols.data_ptr(),0,0,14,n,
                  count.data_ptr(),zero.data_ptr(),0,0,1.)
        self.device = DeviceSimplex(library,q,rows,
                                    empty((9,),"float32"),unit,status,
                                    8e-7*float(g.scalars.numpy()[0,header[Field.length_scale]]),coefficient_workspace=vals)
        pack_name="spatial_pack_owner_velocity" if self.owner_columns else "spatial_pack_selected_velocity"
        pack_inputs=[source,*pointers(count,cols,vals,bounds)]
        if self.owner_columns and hasattr(lib,"spatial_select_prepared"):
            rigid_points=nv-ns
            cached_chords=hasattr(lib,"spatial_prepare_chords")
            cache=empty((max(1,(12 if cached_chords else 15)*rigid_points),),"float64")
            # Compaction consumes the chords before packing writes any LP coefficients.
            chords=vals if not cached_chords or vals.numel()>=3*nv else empty((3*nv,),"float64")
            _,scan=selection_workspace(lib)
            prepare,select=bind_prepared_selection(lib,source,plane,fixed,nb,rigid_points,caps,packed,
                                                   cache,chords,live,capacity,masks,prefix,scan,ids)
            pack_name="spatial_pack_cached_velocity"
            pack_inputs.append(cache.data_ptr())
        else:
            prepare=kernel(lib,"spatial_velocity_box_cost",[P,P,P,C.c_int,C.c_int,P,P],
                           [*pointers(delta,plane,fixed),ns,nb,*pointers(caps,packed)])
            select=bind_select(lib)
        solve = [self.device.solve]
        if mask:
            solve = [kernel(lib,"spatial_restrict",[SourceRows]+[P]*5+[C.c_int,C.c_int],
                            [source,*pointers(count,cols,vals,bounds,packed),nb,mask]), self.device.solve,
                     kernel(lib,"spatial_expand",[P,P,C.c_int,C.c_int,C.c_int],[*pointers(unit,caps),ns,nb,mask])]
        if fem_dominance:
            if not self.owner_columns:
                raise ValueError("FEM dominance requires packed owner columns")
            prune_library = C.CDLL(str(OWNER_BACKEND.with_name("libfem_dominance.so")))
            prune = kernel(prune_library, "spatial_fem_dominance", [P]*6 + [C.c_int]*3,
                           [*pointers(cols, vals, bounds, count, ids, self.selected_count),
                            rows, faces.shape[0] + nj, ns])
            solve.insert(0, prune)
        if displacement_objective or ratio_probe:
            assert self.owner_columns and not mask
            mm = C.CDLL(str(OWNER_BACKEND.with_name("libdisplacement_objective.so")))
            rigid_owners = owners[ns:]
            assert (np.diff(rigid_owners) >= 0).all()
            ranges = array(np.r_[0, np.cumsum(np.bincount(rigid_owners, minlength=nb))], 'i')
            upper, flip = empty((n,), "float64"), empty((n,), "int32")
            self.price_flips = flip
            convert = kernel(mm, "prepare_ratio_probe" if ratio_probe else "prepare_mm",
                             [P]*7+[C.c_int]*2+[P]*7+([C.c_int] if ratio_probe else []),
                             [*pointers(a,t,modes,rest,ranges,delta,caps),ns,nb,
                              *pointers(upper,flip,packed,count,cols,vals,bounds), *([ratio_probe] if ratio_probe else [])])
            restore = kernel(mm, "restore_mm_snap" if snap_endpoints else "restore_mm", [P,P,P,C.c_int], [*pointers(unit,upper,flip),n])
            solve = [convert, *solve, restore]
        self.stages = (
            kernel(lib,"spatial_velocity_modes",[P,P,C.c_int,P,P],[*pointers(a,t),nb,*pointers(modes,status)]),
            prepare,
            kernel(lib,"velocity_tied_slide_rows" if scalar_slide else "velocity_joint_rows",[P]*5+[C.c_int,P,P,P],
                   [*pointers(a,t,modes,desc,frames),len(meta['joints']),*pointers(status,jv,jh)]),
            select,
            kernel(lib,pack_name,[SourceRows]+[P]*(len(pack_inputs)-1),pack_inputs),
            *solve,
            kernel(lib,"spatial_accept",[P]*6+[C.c_int,C.c_int]+[P]*4,
                   [*pointers(unit,caps,a,t,modes,delta),ns,nb,*pointers(status,delta,g.factors,a)]),
        )
        j.call_path = kernel(C.CDLL(str(path_library)),"path_only",[P]*4,pointers(j.Path,j.Rows,a,t))
        j._call_rows = lambda: None
        j.solve = self.solve
        j.call_publish = lambda: None
        self.unit, self.caps, self.costs = unit, caps, packed[n+9:]
        self.packed_rows = (count,cols,vals,bounds,faces.shape[0],nj)
        self.capacity_bytes = sum(v.numel()*v.element_size() for v in self.buffers + self.device.buffers)

    def host_columns(self, rows):
        return host_columns(self.packed_rows[1], rows, self.owner_columns)

    def solve(self):
        for launch in self.stages:
            launch()


def bind_final_dual(solver, model, metadata, path_library, spatial_library, *, displacement_objective=True):
    """Share the live state and attach the component LP only to final acceptance."""
    from copy import copy
    from point_support import search_kernels

    final = copy(solver)
    final.dat = copy(solver.dat)
    final.joint_acceptance = copy(solver.joint_acceptance)
    final.point_calls = ()
    final.dat.initializers = solver.dat.scalar_initializers
    # A different support bound cannot reuse candidates certified on the scalar chord.
    # Both searches share the page arena. Prediction forces a refit on the next frame.
    with search_kernels(OWNER_BACKEND.parent, "body_box_support"):
        spatial_search = final.dat.search_builder.bind(final.dat)[True]
    final.dat.search = {False: (*spatial_search, solver.dat.search[True][-1])}
    dual = FrankaSpatial(final, model, metadata, path_library, library=spatial_library,
                         displacement_objective=displacement_objective)
    solver.final_accept = final.accept
    return dual


def trace_first_grasp(sim, ctrl, candidate, trajectory, out):
    """Inspect six accepts per sampled frame without moving work out of the CUDA graph."""
    import json

    solver = sim.solvers[0]
    g, j = solver.integration, solver.joint_acceptance
    ns = j.soft_count
    material = np.asarray(sim.worlds[0].model.rest)[:ns]
    patch = np.flatnonzero((abs(material[:,0]-.22)<.016) & (abs(material[:,1]+.17525)<.02))
    frames = [89, 110, 114, *range(116,142), 160, 180]
    before = (g.anchor, g.displacement, j.rigid.anchor, j.rigid.trial)
    after = (g.displacement, j.rigid.anchor, candidate.unit, candidate.caps,
             candidate.device.buffers[0][:5], candidate.selected_count)
    slots = 1+sim.sweeps
    buffers = [gpu.empty((slots,*v.shape),dtype=v.dtype) for v in (*before,*after)]
    def trace_launches(inputs, outputs, offset):
        return [kernel(candidate.device.lib,"spatial_trace_words",[P,P,C.c_int,P,C.c_int,C.c_int],
                       [src.data_ptr(),dst.data_ptr(),src.numel()*src.element_size()//4,
                        candidate.device.stats.data_ptr(),slots,offset]) for src,dst in zip(inputs,outputs)]
    first = trace_launches(before,buffers,0)
    second = trace_launches(after,buffers[len(before):],1)
    def accept():
        for launch in first: launch()
        candidate.solve()
        for launch in second: launch()
    j.solve = accept
    run = sim.capture_run(controller=ctrl)
    records = []
    with np.load(trajectory) as data:
        expected_q, expected_pose = data['q'], data['pose']
    last = 0
    for frame in frames:
        run.launch(frame-last)
        status = run.result()
        if status['error'] or status['completed'] != frame:
            raise RuntimeError(status)
        last = frame
        np.testing.assert_array_equal(sim.worlds[0].positions(),expected_q[frame])
        np.testing.assert_array_equal(sim.worlds[0].body_pose.numpy(),expected_pose[frame])
        for outer, row in enumerate(zip(*(buf.numpy() for buf in buffers))):
            a,d,qa,qt,step,qp,u,caps,work,kept = row
            point = a[0,:ns]
            proposed = d[0,:ns]
            accepted = step[0,:ns]
            physical = caps*u
            ref_delta = (proposed.astype(float)*physical[:3*ns].reshape(ns,3)).astype('f')
            np.testing.assert_array_equal(ref_delta,accepted)
            expected_rigid = []
            from maximal_scalar.spatial_rotation import velocity_basis
            for b,(anchor,trial) in enumerate(zip(qa[0],qt[0])):
                basis,_,_ = velocity_basis(anchor.astype(float),trial.astype(float),np.zeros((1,3)))
                expected_rigid.append(anchor+physical[3*ns+7*b:3*ns+7*b+7]@basis)
            np.testing.assert_allclose(qp[0],np.asarray(expected_rigid,dtype='f'),atol=1.e-8,rtol=0)
            trial_z = point[patch,2] + proposed[patch,2]
            end_z = point[patch,2] + accepted[patch,2]
            records.append(dict(frame=frame,call=outer,anchor_high_mm=1000*float(point[patch,2].max()),
                trial_high_mm=1000*float(trial_z.max()),accepted_high_mm=1000*float(end_z.max()),
                largest_patch_z_cut_mm=1000*float(np.max(abs(proposed[patch,2]-accepted[patch,2]))),
                vertex1_mm=[1000*float(v) for v in (point[1,2],point[1,2]+proposed[1,2],point[1,2]+accepted[1,2])],
                retained_endpoints=int(kept[0]),pivots=int(work[1])))
    (out/'grasp-accepts.json').write_text(json.dumps(records,indent=2))


def save_capacity_input(spatial, out):
    work = spatial.device.buffers[0][:5].numpy()
    if work[3] in (1,2,3,4,5) and work[0]==spatial.device.stats.numpy()[4]:
        count, columns, values, bounds, *_ = spatial.packed_rows
        m = int(count.item())
        np.savez_compressed(out/'capacity-input.npz',columns=spatial.host_columns(m),
            values=values[:14*m].numpy().reshape(14,m),bounds=bounds[:m].numpy(),
            costs=spatial.costs.numpy(),row_capacity=bounds.numel(),mapping=spatial.device.buffers[1].numpy()[9:],work=work,
            retained=spatial.device.buffers[4].numpy(), mask=spatial.device.buffers[5].numpy()[:(m+31)//32])


def trace_trial_frame(sim, run, candidate, out):
    """Capture the six DAT inputs for the next frame on the existing graph stream."""
    import json
    from franka_shared_simplex import recapture_remaining_frames

    solver = sim.solvers[0]
    g, joint, data = solver.integration, solver.joint_acceptance, solver.dat.candidates
    sources = {
        "anchor": g.anchor,
        "displacement": g.displacement,
        "body_anchor": joint.rigid.anchor,
        "body_trial": joint.rigid.trial,
        "candidate_header_pairs": data.I,
        "candidate_geometry": data.Geometry,
        "candidate_coefficients": data.Coefficients,
    }
    slots = 1 + sim.sweeps
    captures = {name: gpu.empty((slots, *src.shape), dtype=src.dtype) for name, src in sources.items()}
    launches = [
        kernel(candidate.device.lib, "spatial_trace_words", [P, P, C.c_int, P, C.c_int, C.c_int],
               [src.data_ptr(), captures[name].data_ptr(), src.numel() * src.element_size() // 4,
                candidate.device.stats.data_ptr(), slots, 0])
        for name, src in sources.items()
    ]

    def traced_solve():
        for launch in launches:
            launch()
        candidate.solve()

    joint.solve = traced_solve
    recapture_remaining_frames(run)
    start_frame = run.result()["completed"]
    run.launch(1)
    status = run.result()
    arrays = {name: capture.numpy() for name, capture in captures.items()}
    arrays["stats"] = candidate.device.stats.numpy()
    arrays["status"] = g.status.numpy()
    arrays["previous_positions"] = run.records[0].positions[start_frame].numpy()
    arrays["previous_pose"] = run.records[0].poses[start_frame].numpy()
    arrays["header"] = data.I.numpy()[0, :int(max(Field.dat_candidates, Field.candidate_count)) + 1]
    np.savez_compressed(out / "trial-capture.npz", **arrays)
    count, _, values, bounds, *_ = candidate.packed_rows
    row_count = int(count.item())
    np.savez_compressed(out / "trial-lp.npz", columns=candidate.host_columns(row_count),
                        values=values[:14 * row_count].numpy().reshape(14, row_count),
                        bounds=bounds[:row_count].numpy(), costs=candidate.costs.numpy())
    (out / "trial-capture.json").write_text(json.dumps(dict(
        start_frame=start_frame, status=status, slots=slots, stats=arrays["stats"].tolist(),
        expected_previous_frame=1011), indent=2))
