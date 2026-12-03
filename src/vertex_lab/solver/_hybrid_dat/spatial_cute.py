"""Explicit, unvalidated CuTe spatial final-DAT path for the existing Franka graph.

This experimental path supports the existing objectives and reports failure
when its solver or inverse workspace cannot handle the current input.
"""
import numpy as np
import cutlass

from .cute_library import hybrid_programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from .component_runtime import GroupedLaunch
from .rows import joint_tables
from .subset_front_cute import SubsetFrontLaunch
from .working_set_cute import WorkingSetLaunch
from .analytic_cute import AnalyticShapeViews, AnalyticContactLaunch, AnalyticPlaneRowsLaunch


class CuteSpatial:
    def __init__(self, solver, model, meta, *, displacement_objective, ratio_probe,
                 _allow_analytic_capture=False):
        j, dat, integration = solver.joint_acceptance, solver.dat, solver.integration
        analytic = bool(model.analytic_collision)
        if analytic and not _allow_analytic_capture:
            raise ValueError("Analytic CuTe spatial binding is only available for internal capture")
        self._analytic_capture_only = analytic
        ns, nb = model.soft_vertex_count, len(model.bodies)
        nv = integration.displacement.shape[1]
        if integration.displacement.shape[0] != 1 or model.data.dat_group is not None:
            raise ValueError("CuTe hybrid DAT currently supports one world without DAT groups")
        planes = np.asarray(model.planes)
        if (planes.ndim != 2 or planes.shape[1] != 4 or not np.isfinite(planes).all()
                or np.any(np.linalg.norm(planes[:, :3].astype(np.float64), axis=1) == 0.0)):
            raise ValueError("CuTe hybrid DAT requires finite planes with nonzero normals")
        horizontal = len(planes) == 1 and np.array_equal(planes[0, :3], [0., 0., 1.])
        plane_height = np.float32(planes[0, 3]) if horizontal else np.float32(0.0)
        if not np.isfinite(plane_height):
            raise ValueError("CuTe hybrid DAT plane height exceeds FP32 range")
        c = dat.candidates
        header = c.I.numpy()[0]
        scalars = integration.scalars.numpy()[0]
        shape_views = (AnalyticShapeViews.from_packed(c.I[0], integration.scalars[0], header, vertex_count=nv)
                       if analytic else None)
        capacity = int(dat.search_data.capacity)
        n, id_capacity = 3*ns + 7*nb, 4*capacity
        if n == 0 or id_capacity == 0:
            raise ValueError("CuTe hybrid DAT requires variables and contact candidate capacity")
        self.buffers = []
        def hold(t):
            self.buffers.append(t)
            return t
        def empty(shape, dtype="float32"):
            return hold(gpu.empty(shape, dtype=dtype))
        def array(value, dtype):
            return hold(gpu.tensor(np.asarray(value, dtype=dtype)))
        def flat(t):
            return t.view(-1)
        def launch(fn, *args):
            return gpu.BoundLaunch(fn, *(v.as_cute(len(v.shape)-1) if isinstance(v, gpu.Tensor) else v for v in args))

        owners = np.asarray(model.data.vertex_body, dtype=np.int32)
        if (owners.shape != (nv,) or np.any(owners[:ns] != -1)
                or np.any(owners[ns:] < 0) or np.any(owners[ns:] >= nb)):
            raise ValueError("CuTe hybrid DAT requires valid soft and rigid vertex ownership")
        owner = array(owners, np.int32)
        rigid_owners = owners[ns:]
        if not (np.diff(rigid_owners) >= 0).all():
            raise ValueError("CuTe hybrid DAT requires rigid vertices ordered by body")
        counts = np.bincount(rigid_owners, minlength=nb)
        if not np.array_equal(counts, np.asarray([len(body.points) for body in model.bodies], dtype=np.int64)):
            raise ValueError("CuTe hybrid DAT requires rigid vertex ownership to match each body's geometry")
        ranges = array(np.r_[0, np.cumsum(counts)], np.int32)
        points = array(j.rigid.points.numpy()[:, :, 0].reshape(-1), np.float64)
        fixed = array([b.mode == "static" for b in model.bodies], np.int32)
        desc, frames, joint_cols = joint_tables(meta)
        desc, frames = array(desc, np.int32).view(-1), array(frames, np.float64).view(-1)
        joint_cols = array(np.asarray(joint_cols, dtype=np.int32) + 3*ns, np.int32).view(-1)
        joint_rows = joint_cols.numel() // 14
        faces = array([(v, sign*k) for body in range(nb) for sign in (1, -1)
                       for v in np.flatnonzero(owners == body) for k in (1, 2, 3)], np.int32).view(-1)
        boxes = faces.numel() // 2
        plane_count = len(planes)
        plane_rows = 0 if horizontal else (nv-ns)*plane_count
        analytic_plane_rows = shape_views.shape_count*plane_count if analytic else 0
        row_capacity = boxes + joint_rows + id_capacity + plane_rows + analytic_plane_rows
        if row_capacity > 2147483647 // 14:
            raise ValueError("CuTe hybrid DAT row capacity exceeds Int32 indexing")
        modes = empty((36*nb,), "float64")
        caps = empty((n,), "float64")
        packed = hold(gpu.zeros((2*n+9,), dtype="float32"))
        packed[:n].fill_(1.0)
        cache, chord = empty((12*(nv-ns),), "float64"), empty((3*nv,), "float64")
        joint_values, joint_bounds = empty((14*joint_rows,), "float64"), empty((joint_rows,), "float64")
        raw_cols, raw_values, raw_bounds = empty((14*id_capacity,), "int32"), empty((14*id_capacity,), "float64"), empty((id_capacity,), "float64")
        ids, selected = empty((id_capacity,), "int32"), empty((1,), "int32")
        source_entries = 4*capacity
        blocks = max(1, (source_entries+127)//128)
        local_prefix, keep = empty((source_entries,), "int32"), empty((source_entries,), "int32")
        totals, offsets = empty((blocks,), "int32"), empty((blocks,), "int32")
        bases, values, bounds = empty((row_capacity, 2), "int32"), empty((14, row_capacity), "float64"), empty((row_capacity,), "float64")
        live, candidate = empty((1,), "int32"), empty((n,), "float32")
        original_values, original_bounds = empty((14, row_capacity), "float64"), empty((row_capacity,), "float64")
        unit_caps = hold(gpu.ones((n,), dtype="float32"))
        upper, flip = empty((n,), "float64"), empty((n,), "int32")
        anchors, trial = flat(j.rigid.anchor), flat(j.rigid.trial)
        delta, status = flat(integration.displacement), flat(integration.status)
        positions, factors = flat(integration.positions), flat(integration.factors)
        pair_offset = int(header[Field.dat_candidates])
        pairs = c.I[0, pair_offset:].view(-1)
        live_pairs = c.I[0, Field.candidate_count:Field.candidate_count+1]
        geometry, coefficients = flat(c.Geometry), flat(c.Coefficients)
        plane = dat.iteration.Caps.view(-1)[:ns]
        thickness_offset = int(header[Field.collision_thickness])
        thickness = integration.scalars[0, thickness_offset:thickness_offset+nv]
        mask_offset = int(header[Field.collision_vertex_mask])
        plane_mask = c.I[0, mask_offset:mask_offset+nv] if mask_offset else empty((1,), "int32")
        plane_data = solver.plane.data.table
        if plane_count and (plane_data.shape[0] != 1 or plane_data.shape[1] != plane_count or plane_data.shape[2] < 8):
            raise ValueError("CuTe hybrid DAT plane table does not match the model")
        plane_stride = plane_data.shape[2] if plane_count else 0
        plane_table = flat(plane_data) if plane_count else empty((1,), "float32")
        gamma = float(scalars[header[Field.dat_gamma]])
        allowance = 8.e-7 * float(scalars[header[Field.length_scale]])
        push = float(scalars[header[Field.dat_bound_push]])
        a = hybrid_programs().assembly
        comp = hybrid_programs().component
        as_i = cutlass.Int32
        as_d = cutlass.Float64
        if not meta['joints']:
            raise ValueError("CuTe hybrid DAT currently requires at least one joint")
        common_prepare = (
            launch(a.decompose_modes, anchors, trial, modes, status, as_i(nb)),
            launch(a.prepare, delta, plane, fixed, anchors, trial, modes, owner, points, caps,
                   packed, cache, chord, as_i(ns), as_i(nb), as_i(nv)),
            launch(a.joint_rows, anchors, trial, modes, desc, frames, status,
                   joint_values, joint_bounds, as_i(len(meta['joints']))),
        )
        if analytic:
            self.analytic_contacts = AnalyticContactLaunch(pairs, geometry, coefficients, live_pairs,
                shape_views.tags, shape_views.shapes, shape_views.data, shape_views.vertices,
                modes, owner, anchors, trial, delta, chord, cache, status, pair_capacity=capacity,
                geometry_stride=c.Geometry.shape[-1], soft_vertices=ns, gamma=gamma, rigid_margin=8.e-7)
            ac = self.analytic_contacts
            pack = launch(a.pack_analytic_owner, faces, owner, joint_cols, joint_values, joint_bounds,
                ac.ids, ac.count, pairs, ac.values, ac.bounds, anchors, trial, points, cache, caps, positions,
                thickness, plane_mask, plane_table, status, live, bases, values, bounds,
                as_i(boxes), as_i(joint_rows), as_i(id_capacity), as_i(ns), as_d(gamma),
                cutlass.Float32(allowance), cutlass.Float32(push), cutlass.Float32(float(plane_height)),
                as_i(mask_offset != 0), as_i(horizontal), as_i(plane_count), as_i(plane_stride),
                as_i(plane_rows), ac.shape_ids, shape_views.tags)
            self.prepare = (*common_prepare, ac.enqueue, pack)
            if plane_count:
                self.analytic_planes = AnalyticPlaneRowsLaunch(shape_views.shapes, shape_views.data,
                    shape_views.vertices, shape_views.proxies, plane_table, anchors, trial, modes,
                    thickness, plane_mask, caps, live, status, bases, values, bounds,
                    shape_count=shape_views.shape_count, plane_count=plane_count, plane_stride=plane_stride,
                    soft_vertices=ns, has_mask=bool(mask_offset), gamma=gamma, allowance=allowance, push=push)
                self.prepare = (*self.prepare, self.analytic_planes.enqueue)
        else:
            self.prepare = (*common_prepare,
                launch(a.select_endpoints, pairs, geometry, coefficients, chord, live_pairs,
                       local_prefix, keep, totals, offsets, ids, selected, status,
                       as_i(ns), as_i(capacity), as_i(id_capacity), as_i(c.Geometry.shape[-1]), as_d(gamma), as_d(8.e-7)),
                launch(a.endpoint_rows, ids, selected, pairs, geometry, coefficients, anchors, trial, owner,
                       delta, cache, raw_cols, raw_values, raw_bounds, status, as_i(id_capacity), as_i(ns),
                       as_i(c.Geometry.shape[-1]), as_d(gamma), as_d(8.e-7)),
                launch(a.pack_owner, faces, owner, joint_cols, joint_values, joint_bounds, ids, selected,
                       pairs, raw_values, raw_bounds, anchors, trial, points, cache, caps, positions,
                       thickness, plane_mask, plane_table, status, live, bases, values, bounds,
                       as_i(boxes), as_i(joint_rows), as_i(id_capacity), as_i(ns), as_d(gamma),
                       cutlass.Float32(allowance), cutlass.Float32(push), cutlass.Float32(float(plane_height)),
                       as_i(mask_offset != 0), as_i(horizontal), as_i(plane_count), as_i(plane_stride), as_i(plane_rows)))
        self.original_values, self.original_bounds = original_values, original_bounds
        self.values, self.bounds = values, bounds
        if displacement_objective or ratio_probe:
            self.objective = launch(a.prepare_objective, anchors, trial, modes, points, ranges, delta, caps, upper,
                flip, packed, live, bases, values, bounds, status, as_i(ns), as_i(nb),
                as_i(ratio_probe if ratio_probe else 0))
            self.restore = launch(a.restore_mm, candidate, upper, flip, as_i(n))
        else:
            self.objective = self.restore = lambda: None
        working_caps = empty((n,), "float32")
        self.group = GroupedLaunch(live, bases, values, bounds, working_caps, packed[n+9:], candidate,
                                   inverse_words=2*768*768, tolerance=allowance)
        self.full_front = SubsetFrontLaunch(live, bases, values, bounds, working_caps, packed[n+9:],
                                           candidate, status, tolerance=allowance)
        self.working = WorkingSetLaunch(live, bases, values, bounds, working_caps, packed[n+9:], candidate,
                                        inverse_words=2*768*768, tolerance=allowance)
        programs = hybrid_programs()
        screen, admission = programs.screening, programs.batch_admission
        corner, corner_result = empty((n,), "float32"), empty((3,), "int32")
        leaders = empty((n if n <= 1024 else 1,), "uint64")
        large_state = empty((5,), "int32")
        large_corner = empty((n if n <= 1024 else 1,), "float32")
        violated, parent, counts = empty((row_capacity,), "int32"), empty((n,), "int32"), empty((n,), "int32")
        self.upper_corner = launch(screen.upper_corner, live, bases, values, bounds, packed[:n],
                                   packed[n+9:], corner, corner_result, status,
                                   as_i(row_capacity), as_d(allowance))
        self.upper_gate = launch(screen.upper_fallback_gate, corner_result, corner, candidate,
                                 cutlass.Uint64(0)).with_handle
        self.large_gate = launch(screen.large_screen_gate, live, status, as_i(row_capacity),
                                 cutlass.Uint64(0)).with_handle
        self.propagate = launch(screen.propagate, live, bases, values, bounds, packed[:n],
                                working_caps, leaders, as_i(n <= 1024))
        if n <= 1024:
            self.reset_leaders = launch(screen.reset_leaders, leaders)
            self.compose_large = launch(screen.compose_selected, live, bases, values, bounds,
                                        packed[:n], packed[n+9:], leaders, large_corner, large_state)
            self.check_large = launch(screen.check_all_rows, live, bases, values, bounds,
                                      large_corner, large_state, as_d(allowance))
        self.mark_violated = launch(screen.mark_violated, live, bases, values, bounds, working_caps, violated)
        self.measure = launch(admission.measure_components, live, bases, values, working_caps, violated,
                              parent, counts, large_state, as_i(256))
        self.large_fallback = launch(screen.large_certificate_gate, large_state, large_corner, candidate,
                                     cutlass.Uint64(0)).with_handle
        def route(op):
            return launch(screen.admission_gate, live, status, large_state, self.group.decision,
                          as_i(row_capacity), as_i(op), cutlass.Uint64(0)).with_handle
        self.direct_gate, self.prepare_gate, self.prepared_gate, self.working_gate = (route(op) for op in range(4))
        (self.lp_stream, self.screen_stream, self.unresolved_stream, self.direct_stream,
         self.prepare_stream, self.prepared_stream, self.working_stream, self.fallback_stream,
         self.direct_front_stream, self.recovery_front_stream) = [gpu.Stream() for _ in range(10)]
        def full_solve(front_stream):
            self.group.status.zero_()
            self.full_front.enqueue()
            with gpu.conditional(gpu.ConditionalMode.IF, front_stream, self.full_front.fallback_gate):
                self.group.enqueue()
        def enqueue_lp():
            self.group.status.zero_()
            self.upper_corner()
            with gpu.conditional(gpu.ConditionalMode.IF, self.lp_stream, self.upper_gate):
                working_caps.copy_(packed[:n])
                large_state.zero_()
                self.group.decision.zero_()
                with gpu.conditional(gpu.ConditionalMode.IF, self.screen_stream, self.large_gate):
                    if n <= 1024:
                        self.reset_leaders()
                    self.propagate()
                    if n <= 1024:
                        self.compose_large()
                        self.check_large()
                    self.mark_violated()
                    self.measure()
                with gpu.conditional(gpu.ConditionalMode.IF, self.unresolved_stream, self.large_fallback):
                    with gpu.conditional(gpu.ConditionalMode.IF, self.direct_stream, self.direct_gate):
                        full_solve(self.direct_front_stream)
                    with gpu.conditional(gpu.ConditionalMode.IF, self.prepare_stream, self.prepare_gate):
                        self.group.prepare()
                        self.group.classify()
                    with gpu.conditional(gpu.ConditionalMode.IF, self.prepared_stream, self.prepared_gate):
                        self.group.solve_prepared()
                    with gpu.conditional(gpu.ConditionalMode.IF, self.working_stream, self.working_gate):
                        self.working.enqueue()
                        with gpu.conditional(gpu.ConditionalMode.IF, self.fallback_stream, self.working.fallback_gate):
                            full_solve(self.recovery_front_stream)
        self.enqueue_lp = enqueue_lp
        self.lp_graph = gpu.Graph()
        with self.lp_graph.capture():
            enqueue_lp()
        self.expand_original = launch(comp.expand_source, live, bases, original_values, unit_caps,
            self.group.source_count, self.group.source_columns, self.group.source_cap)
        self.certify_original = launch(comp.certify_live, live, self.group.source_count,
            self.group.source_columns, original_values, original_bounds, candidate, self.group.source_cap,
            self.group.status, as_d(allowance))
        self.merge = launch(comp.merge_status, self.group.status, status)
        self.accept = launch(a.accept_spatial, candidate, caps, anchors, trial, modes, delta, status,
                             delta, factors, anchors, as_i(ns), as_i(nb))
        j.bind_maximal_path(model)
        j._call_rows = lambda: None
        j.solve = self.solve
        j.call_publish = lambda: None
        self.candidate, self.caps = candidate, caps

    def solve(self):
        if self._analytic_capture_only and not gpu.is_current_stream_capturing():
            raise RuntimeError("Unvalidated analytic spatial path is limited to internal graph capture")
        for call in self.prepare:
            call()
        self.original_values.copy_(self.values)
        self.original_bounds.copy_(self.bounds)
        self.objective()
        if gpu.is_current_stream_capturing():
            self.enqueue_lp()
        else:
            self.lp_graph.replay()
        self.restore()
        self.expand_original()
        self.certify_original()
        self.merge()
        self.accept()
