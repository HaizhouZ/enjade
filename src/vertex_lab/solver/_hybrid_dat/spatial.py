"""Bind the bounded spatial LP to the Franka frame graph, using live DAT buffers."""
import ctypes as C
from pathlib import Path

import numpy as np

from vertex_lab.aot.dispatch import artifact_directory, programs
from vertex_lab.common.fields import Field
from .simplex import DeviceSimplex, Input, P, gpu, kernel, pointers

from .rows import SourceRows, bind_prepared_selection, host_columns, joint_tables


class FrankaSpatial:
    def __init__(self, solver, model, meta, path_library, tie_rigid=False, tie_cloth=False, scalar_slide=False,
                 library=None, dense_columns=False, fem_dominance=False, displacement_objective=False, ratio_probe=0, snap_endpoints=False, scheduled_final=False, final_ubt=False):
        j = solver.joint_acceptance
        dat, g = solver.dat, solver.integration
        ns, nb = model.soft_vertex_count, len(model.bodies)
        nv = g.displacement.shape[1]
        # The native row packer still requires this layout.
        assert (nb, len(model.joints)) == (10, 9) and model.bodies[0].mode == "static"
        assert g.displacement.shape[0] == 1 and model.data.dat_group is None
        np.testing.assert_array_equal(model.planes, [[0., 0., 1., 0.]])
        library = library or artifact_directory("hybrid_dat") / "libspatial_simplex.so"
        lib = C.CDLL(str(library))
        self.geometry_library = lib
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
        tolerance = 8e-7*float(g.scalars.numpy()[0,header[Field.length_scale]])
        if scheduled_final:
            from .franka_admission import bind_franka_admission
            if not self.owner_columns or mask:
                raise ValueError("Final admission requires the packed component LP")
            bounded_library = artifact_directory("hybrid_dat") / "libbounded_dat.so"
            self.device, self.admission, solve_lp = bind_franka_admission(
                bounded_library, q, packed, vals, rows, unit, status, tolerance, native_library=library)
        else:
            self.device = DeviceSimplex(library, q, rows, empty((9,), "float32"), unit, status,
                                        tolerance, coefficient_workspace=vals)
            solve_lp = self.device.solve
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
        solve = [solve_lp]
        if mask:
            solve = [kernel(lib,"spatial_restrict",[SourceRows]+[P]*5+[C.c_int,C.c_int],
                            [source,*pointers(count,cols,vals,bounds,packed),nb,mask]), self.device.solve,
                     kernel(lib,"spatial_expand",[P,P,C.c_int,C.c_int,C.c_int],[*pointers(unit,caps),ns,nb,mask])]
        if fem_dominance:
            if not self.owner_columns:
                raise ValueError("FEM dominance requires packed owner columns")
            prune_library = C.CDLL(str(Path(library).with_name("libfem_dominance.so")))
            prune = kernel(prune_library, "spatial_fem_dominance", [P]*6 + [C.c_int]*3,
                           [*pointers(cols, vals, bounds, count, ids, self.selected_count),
                            rows, faces.shape[0] + nj, ns])
            solve.insert(0, prune)
        if final_ubt:
            lib_box = C.CDLL(str(artifact_directory("hybrid_dat") / "libjacobi_box.so"))
            cap_view = packed[:n]
            tightened = empty((n,), "float32")
            tighten = kernel(lib_box, "final_box", [P]*6,
                             pointers(count, cols, vals, bounds, cap_view, tightened))
            def precondition():
                tightened.copy_(cap_view)
                tighten()
                cap_view.copy_(tightened)
            solve.insert(0, precondition)
        if displacement_objective or ratio_probe:
            assert self.owner_columns and not mask
            mm = C.CDLL(str(artifact_directory("hybrid_dat") / "libdisplacement_objective.so"))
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
        j.bind_maximal_path(model)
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


def bind_final_dual(solver, model, metadata, path_library, spatial_library, *, displacement_objective=True, ratio_probe=0, cute_experimental=False, final_ubt=False):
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
    if cute_experimental:
        from .cute_library import hybrid_programs
        module = hybrid_programs().search
    else:
        module = load_module(str(artifact_directory("hybrid_dat") / "body_box_support.so"))
    search = programs().contact.dat_search
    overrides = {}
    for kind in (0, 1):
        for name, choices in (("refit", (kind, True, 128, True, False)),
                              ("group_query", (kind, True, False)),
                              ("query_grow_small", (kind, True, False))):
            original = getattr(search, name)(*choices)
            attr, = (f.name for f in fields(search) if getattr(search, f.name) is original)
            if cute_experimental:
                overrides[attr] = getattr(module, name)(*choices)
            else:
                overrides[attr] = module[f"{name}_{kind}"]
    spatial_search = final.dat.search_builder.bind(final.dat, tree_kernels=replace(search, **overrides))[True]
    final.dat.search = {False: (*spatial_search, solver.dat.search[True][-1])}
    if cute_experimental:
        from .spatial_cute import CuteSpatial
        dual = CuteSpatial(final, model, metadata, displacement_objective=displacement_objective,
                           ratio_probe=ratio_probe)
    else:
        dual = FrankaSpatial(final, model, metadata, path_library, library=spatial_library,
                             displacement_objective=displacement_objective, ratio_probe=ratio_probe, scheduled_final=True, final_ubt=final_ubt)
    solver.final_accept = final.accept
    return dual
