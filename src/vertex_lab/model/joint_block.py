"""Joint-tree block ownership inside the live dual-state DAT pipeline."""

from __future__ import annotations

from collections.abc import Callable
from functools import partialmethod
from typing import TYPE_CHECKING

import tilelang.language as T
from tvm.tirx import Buffer, Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.aot.backend import set_conditional
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field, ShapeField
from vertex_lab.common.math import dot
from vertex_lab.common.views import leading_slice, local_arrays, view
from vertex_lab.model.body_math import quaternion_matrix
from vertex_lab.model.body import bodies, worlds
from vertex_lab.model.body_math import inverse_frame
from vertex_lab.contact.geometry import pair_fraction

if TYPE_CHECKING:
    from vertex_lab.solver.data import IntegrationData
    from vertex_lab.model.body import RigidBodyStateData
    from vertex_lab.contact.data import (
        ContactCandidatesData,
        DATIterationData,
        SearchData,
    )


BLOCK_THREADS = 1024


class JointBlockStep:
    integration: IntegrationData
    rigid: RigidBodyStateData
    candidates: ContactCandidatesData
    search_data: SearchData
    joint_frames: gpu.Tensor | Buffer
    plane_table: gpu.Tensor | Buffer
    iteration: DATIterationData
    jobs: int | Var
    Basis: gpu.Tensor | Buffer
    BasisInverse: gpu.Tensor | Buffer
    BasisBudget: gpu.Tensor | Buffer
    _worlds: Var = worlds
    _nq: Var = T.dynamic("nq")
    _rows: Var = T.dynamic("rows")
    Raw: gpu.Tensor | Buffer = T.Tensor((_worlds, _nq, _rows), "float32")
    Bound: gpu.Tensor | Buffer = T.Tensor((_worlds, _rows), "float32")
    Budget: gpu.Tensor | Buffer = T.Tensor((_worlds, _rows), "float32")
    SoftId: gpu.Tensor | Buffer = T.Tensor((_worlds, _rows, 2), "int32")
    Soft: gpu.Tensor | Buffer = T.Tensor((_worlds, _rows, 2), "float32")
    Scale: gpu.Tensor | Buffer = T.Tensor((_worlds, _rows, 2), "float32")
    Rows: gpu.Tensor | Buffer = T.Tensor((_worlds,), "int32")
    Work: gpu.Tensor | Buffer = T.Tensor((_worlds, 4), "int32")
    JointPrevious: gpu.Tensor | Buffer = T.Tensor((_worlds, _nq), "float32")
    JointNext: gpu.Tensor | Buffer = T.Tensor((_worlds, _nq), "float32")
    running0: gpu.Tensor | Buffer = T.Tensor((_worlds,), "int32")
    running1: gpu.Tensor | Buffer = T.Tensor((_worlds,), "int32")
    Local: gpu.Tensor | Buffer = T.Tensor((_worlds, _nq, _rows), "float32")
    _soft_count: Var = T.dynamic("soft_count")
    soft0: gpu.Tensor | Buffer = T.Tensor((worlds, _soft_count), "float32")
    soft1: gpu.Tensor | Buffer = T.Tensor((worlds, _soft_count), "float32")
    Path: gpu.Tensor | Buffer = T.Tensor((worlds, bodies, _nq, 12), "float32")
    Tree: gpu.Tensor | Buffer = T.Tensor((bodies, 3), "int32")
    Kinds: gpu.Tensor | Buffer = T.Tensor((bodies,), "int32")
    ColumnOffset: int | Var = Var("ColumnOffset", "int32")
    PrimitiveCount: int | Var = Var("PrimitiveCount", "int32")

    _aot_prune_unused: bool = True

    def _native_affine(self):
        from vertex_lab.contact.data import (
            ContactCandidatesData,
            SearchData,
        )
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.solver.data import IntegrationData

        n, ni, candidate_ni, capacity, nf, extent = T.dynamic(
            "n ni candidate_ni capacity nf extent"
        )
        self.integration = IntegrationData.native(
            worlds,
            n,
            nf,
            ni=ni,
            status=True,
            scalars=True,
            positions=True,
            displacement=True,
        )
        self.rigid = RigidBodyStateData()
        self.rigid.anchor = T.Tensor((worlds, bodies, 12), "float32")
        self.rigid.trial = T.Tensor((worlds, bodies, 12), "float32")
        self.rigid.points = T.Tensor((T.dynamic("proxies"), 3, worlds), "float32")
        self.rigid.curve = T.Tensor((worlds, n, 5), "float32")
        self.joint_frames = T.Tensor((worlds, T.dynamic("joints"), 2, 7), "float32")
        self.plane_table = T.Tensor((worlds, T.dynamic("planes"), 22), "float32")
        self.search_data = SearchData.native_coverage(worlds, n)
        self.candidates = ContactCandidatesData.__new__(ContactCandidatesData)
        self.candidates.I = T.Tensor((worlds, candidate_ni), "int32")
        self.candidates.Geometry = T.Tensor((worlds, capacity, 10), "float32")
        self.candidates.Coefficients = T.Tensor((worlds, capacity, 8), "float32")
        from vertex_lab.contact.native_data import DATIterationNative

        self.iteration = DATIterationNative()
        self.iteration.Caps = T.Tensor((worlds, extent), "float32")

    _configure = _native_affine

    def _native_propagation(self):
        from vertex_lab.contact.data import ContactCandidatesData
        from vertex_lab.solver.data import IntegrationData

        ni, nf, capacity = T.dynamic("ni nf capacity")
        self.jobs = Var("jobs", "int32")
        self.Basis = T.Tensor((worlds, self._nq), "int32")
        self.BasisInverse = T.Tensor((worlds, self._nq, self._nq), "float32")
        self.BasisBudget = T.Tensor((worlds, self._nq), "float32")
        self.integration = IntegrationData.native(
            worlds, self._soft_count, nf, status=True, scalars=True
        )
        self.candidates = ContactCandidatesData.__new__(ContactCandidatesData)
        self.candidates.I = T.Tensor((worlds, ni), "int32")
        self.candidates.Active = T.Tensor((worlds, capacity), "int32")
        self.candidates.ActiveCount = T.Tensor((worlds,), "int32")
        self.candidates.Coefficients = T.Tensor((worlds, capacity, 8), "float32")

    def _native_finish(self):
        from vertex_lab.contact.data import ContactCandidatesData
        from vertex_lab.solver.data import IntegrationData

        ni, nf, extent, published_vertices = T.dynamic(
            "ni nf extent published_vertices"
        )
        self.jobs = Var("jobs", "int32")
        self.integration = IntegrationData.native(
            worlds, published_vertices, nf, status=True, scalars=True, factors=True
        )
        self.candidates = ContactCandidatesData.__new__(ContactCandidatesData)
        self.candidates.I = T.Tensor((worlds, ni), "int32")
        from vertex_lab.contact.native_data import DATIterationNative

        self.iteration = DATIterationNative()
        self.iteration.Caps = T.Tensor((worlds, extent), "float32")

    @partialmethod
    @T.macro
    def store_row(self, raw, bound, soft_ids, soft_values, w):
        lane = T.get_thread_binding() % 32
        push = self.integration.scalars[w, self.candidates.I[w, Field.dat_bound_push]]
        bound = T.max(0.0, T.ieee_sub(bound, push, rounding_mode="rd"))
        own = T.if_then_else(lane < self.Local.shape[1], T.max(raw, 0), 0.0)
        joint_closing = T.warp_reduce_sum(own)
        closing = T.alloc_var("float32", init=joint_closing)
        for h in T.unroll(2):
            closing += T.max(soft_values[h], 0)
        if closing > bound:
            row = T.alloc_var("int32", init=0)
            if lane == 0:
                row = T.atomic_add(self.Rows[w], 1, return_prev=True)
            row = T.shfl_sync(row, 0)
            if row < self.Local.shape[2]:
                theta = joint_closing / closing
                coefficient = T.if_then_else(
                    lane < self.Local.shape[1],
                    T.max(raw, 0) - theta * T.max(-raw, 0),
                    0.0,
                )
                scale = T.max(T.warp_reduce_max(T.abs(coefficient)), 1e-30)
                factor = T.alloc_var("float32", init=theta / scale)
                normalized = T.alloc_var("float32", init=coefficient / scale)
                budget = T.alloc_var("float32", init=factor * bound)
                if lane < self.Local.shape[1]:
                    self.Raw[w, lane, row] = raw
                    self.Local[w, lane, row] = normalized
                if lane == 0:
                    self.Bound[w, row] = bound
                    self.Scale[w, row, 0] = factor
                    self.Budget[w, row] = budget
                    self.Scale[w, row, 1] = closing
                    for h in T.unroll(2):
                        self.SoftId[w, row, h] = soft_ids[h]
                        self.Soft[w, row, h] = soft_values[h]
            elif lane == 0:
                T.atomic_or(self.integration.status[w, 2], 1)

    @partialmethod
    @T.macro
    def point_motion(self, w, body, column, local, normal, path=None):
        if path is None:
            path = self.Path
        result = T.alloc_var("float32", init=0.0)
        for i in T.unroll(3):
            displacement = T.alloc_var("float32", init=path[w, body, column, i])
            for j in T.unroll(3):
                displacement += path[w, body, column, 3 + 3 * j + i] * local[j]
            result += normal[i] * displacement
        return result

    @partialmethod
    @T.macro
    def checked_inverse(self, frame, inverse, valid, w):
        inverse_frame(leading_slice(frame, 0), inverse, valid)
        if valid[0] == 0:
            T.atomic_or(self.integration.status[w, 2], 32)

    @partialmethod
    @T.macro
    def initialize_rows(self, w, index):
        if index < self.JointPrevious.shape[1]:
            self.JointPrevious[w, index] = 0.0
            self.JointNext[w, index] = 0.0
        if index < 4:
            self.Work[w, index] = 0
        if index == 0:
            self.running0[w], self.running1[w] = 1, 0

    @variants((), policy="grouped_jit", bind=True)
    def publish(self):
        with T.Kernel(
            T.ceildiv(self.Path.shape[1] * 12, 128), self.Path.shape[0], threads=128
        ) as (
            block,
            w,
        ):
            at = block * 128 + T.get_thread_binding()
            body, a = at // 12, at % 12
            if body < self.Path.shape[1] and self.integration.status[w, 2] == 0:
                value = T.alloc_var("float32", init=self.rigid.anchor[w, body, a])
                for column in T.serial(self.Path.shape[2]):
                    value = T.ieee_fmaf(
                        self.Path[w, body, column, a],
                        self.JointPrevious[w, column],
                        value,
                    )
                self.rigid.anchor[w, body, a] = value

    @variants((), policy="grouped_jit", bind=True)
    def path(self):
        body_state = self.rigid
        integration = self.integration
        with T.Kernel(self.Path.shape[0], threads=32) as w:
            column = T.get_thread_binding()
            if column == 0:
                self.Rows[w] = 0
            for position in T.serial(self.Path.shape[1]):
                body = self.Tree[position, 2]
                if column < self.Path.shape[2] and integration.status[w, 2] == 0:
                    for a in T.unroll(12):
                        self.Path[w, body, column, a] = 0.0
                    if position == 0 and self.ColumnOffset != 1:
                        if self.ColumnOffset == 0:
                            for a in T.unroll(12):
                                if (column == 0 and a < 3) or (column == 1 and a >= 3):
                                    self.Path[w, body, column, a] = (
                                        body_state.trial[w, body, a]
                                        - body_state.anchor[w, body, a]
                                    )
                    else:
                        parent, joint = self.Tree[body, 0], self.Tree[body, 1]
                        own = column == body + 1 - self.ColumnOffset
                        U, F, FT = local_arrays(3, (2, 3, 3))
                        point, point_trial = local_arrays(2, (2, 3))
                        inverse = T.alloc_local((3, 3), "float32")
                        valid = T.alloc_local((1,), "int32")
                        relative, motion = local_arrays(2, (3, 3))
                        origin = T.alloc_local((3,), "float32")
                        parent_path = T.alloc_local((12,), "float32")
                        for a in T.unroll(12):
                            parent_path[a] = 0.0
                            if parent >= 0:
                                parent_path[a] = self.Path[w, parent, column, a]
                        for side in T.unroll(2):
                            owner = T.if_then_else(side == 0, parent, body)
                            frames = self.joint_frames
                            quaternion = view(
                                frames,
                                (4,),
                                offset=((w * frames.shape[1] + joint) * 2 + side) * 7
                                + 3,
                            )
                            quaternion_matrix(quaternion, leading_slice(U, side))
                            for i in T.unroll(3):
                                point[side, i], point_trial[side, i] = 0.0, 0.0
                                if owner < 0:
                                    point[side, i] = self.joint_frames[w, joint, side, i]
                                    point_trial[side, i] = point[side, i]
                                else:
                                    point[side, i] = body_state.anchor[w, owner, i]
                                    point_trial[side, i] = body_state.trial[w, owner, i]
                                for j in T.unroll(3):
                                    F[side, i, j], FT[side, i, j] = 0.0, 0.0
                                    if owner < 0:
                                        F[side, i, j], FT[side, i, j] = U[side, i, j], U[side, i, j]
                                    else:
                                        point[side, i] += (
                                            body_state.anchor[w, owner, 3 + 3 * j + i]
                                            * self.joint_frames[w, joint, side, j]
                                        )
                                        point_trial[side, i] += (
                                            body_state.trial[w, owner, 3 + 3 * j + i]
                                            * self.joint_frames[w, joint, side, j]
                                        )
                                        for k in T.unroll(3):
                                            F[side, i, j] += (
                                                body_state.anchor[w, owner, 3 + 3 * k + i]
                                                * U[side, k, j]
                                            )
                                            FT[side, i, j] += (
                                                body_state.trial[w, owner, 3 + 3 * k + i]
                                                * U[side, k, j]
                                            )
                        self.checked_inverse(F, inverse, valid, w)
                        for i in T.unroll(3):
                            origin[i] = 0.0
                            for k in T.unroll(3):
                                origin[i] += inverse[i, k] * (point[1, k] - point[0, k])
                            for j in T.unroll(3):
                                relative[i, j] = T.float32(i == j)
                                if self.Kinds[body] == 1 and j != 2:
                                    relative[i, j] = 0.0
                                    for k in T.unroll(3):
                                        relative[i, j] += inverse[i, k] * F[1, k, j]
                        slide = T.alloc_var("float32", init=0.0)
                        if self.Kinds[body] == 2:
                            self.checked_inverse(FT, inverse, valid, w)
                            for i in T.unroll(3):
                                slide += inverse[2, i] * (
                                    point_trial[1, i] - point_trial[0, i]
                                )
                            slide -= origin[2]
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                motion[i, j] = 0.0
                                for k in T.unroll(3):
                                    delta = T.alloc_var("float32", init=0.0)
                                    for h in T.unroll(3):
                                        delta += (
                                            parent_path[3 + 3 * h + i]
                                            * U[0, h, k]
                                        )
                                    motion[i, j] += delta * relative[k, j]
                                if own:
                                    correction = T.alloc_var(
                                        "float32", init=F[0, i, j] - F[1, i, j]
                                    )
                                    if self.Kinds[body] == 1 and j != 2:
                                        correction = FT[1, i, j] - F[1, i, j]
                                        for k in T.unroll(3):
                                            correction -= (
                                                FT[0, i, k] - F[0, i, k]
                                            ) * relative[k, j]
                                    motion[i, j] += correction
                        for i in T.unroll(3):
                            for j in T.unroll(3):
                                for k in T.unroll(3):
                                    self.Path[w, body, column, 3 + 3 * j + i] += (
                                        motion[i, k] * U[1, j, k]
                                    )
                            translation = T.alloc_var(
                                "float32", init=parent_path[i]
                            )
                            for j in T.unroll(3):
                                translation += (
                                    parent_path[3 + 3 * j + i]
                                    * self.joint_frames[w, joint, 0, j]
                                )
                                translation -= (
                                    self.Path[w, body, column, 3 + 3 * j + i]
                                    * self.joint_frames[w, joint, 1, j]
                                )
                            if self.Kinds[body] == 2:
                                for j in T.unroll(3):
                                    for k in T.unroll(3):
                                        translation += (
                                            parent_path[3 + 3 * k + i]
                                            * U[0, k, j]
                                            * origin[j]
                                        )
                                    if own:
                                        translation += F[0, i, j] * T.if_then_else(
                                            j == 2, slide, -origin[j]
                                        )
                            elif own:
                                translation += point[0, i] - point[1, i]
                            self.Path[w, body, column, i] = translation
                T.sync_threads()

    @variants((), policy="grouped_jit", bind=True)
    def rows(self):
        with T.Kernel(128, self.Path.shape[0], threads=128) as (block, w):
            thread = block * 128 + T.get_thread_binding()
            warp = block * 4 + T.get_thread_binding() // 32
            lane = T.get_thread_binding() % 32
            integers = leading_slice(self.candidates.I, w)
            cached_path = T.alloc_shared(
                (1, self.Path.shape[1], self.Path.shape[2], 12), "float32"
            )
            for index in T.Parallel(self.Path.shape[1] * self.Path.shape[2] * 12):
                body, coordinate = (
                    index // (self.Path.shape[2] * 12),
                    index % (self.Path.shape[2] * 12),
                )
                cached_path[0, body, coordinate // 12, coordinate % 12] = self.Path[
                    w, body, coordinate // 12, coordinate % 12
                ]
            T.sync_threads()
            if self.integration.status[w, 2] == 0:
                for tile in T.serial(T.ceildiv(self.soft0.shape[1], 16384)):
                    vertex = tile * 16384 + thread
                    if vertex < self.soft0.shape[1]:
                        self.soft0[w, vertex] = 0.0
                        self.soft1[w, vertex] = self.iteration.Caps[w, vertex]
                self.initialize_rows(w, thread)
                count = integers[Field.candidate_count]
                n = self.integration.positions.shape[1]
                total = 4 * count + n * self.plane_table.shape[1]
                allowance = (
                    8e-7 * self.integration.scalars[w, integers[Field.length_scale]]
                )
                for tile in T.serial(T.ceildiv(total, 16384)):
                    candidate = tile * 16384 + lane * 512 + warp
                    vertex_a = T.alloc_var("int32", init=-1)
                    vertex_b = T.alloc_var("int32", init=-1)
                    if candidate < total:
                        if candidate < 4 * count:
                            pair, side = candidate // 4, candidate % 4
                            first = integers[Field.dat_candidates] + 5 * pair
                            kind = integers[first]
                            vertex_a = integers[
                                first + 1 + T.if_then_else(kind == 0, 0, side // 2)
                            ]
                            vertex_b = integers[
                                first
                                + 1
                                + T.if_then_else(
                                    kind == 0, T.min(side + 1, 3), 2 + side % 2
                                )
                            ]
                        else:
                            vertex_a = (candidate - 4 * count) % n
                            # Classify 32 successive entries of this same warp in parallel.
                            # Keep its original work assignment and surviving row order.
                    selected = T.alloc_var(
                        "uint32",
                        init=T.ballot_sync(
                            candidate < total
                            and (
                                vertex_a >= self.soft0.shape[1]
                                or vertex_b >= self.soft0.shape[1]
                            )
                        ),
                    )
                    while selected != 0:
                        first_bit = selected & (T.uint32(0) - selected)
                        leader = T.popcount(first_bit - T.uint32(1))
                        entry = T.shfl_sync(candidate, leader)
                        selected_a = T.shfl_sync(vertex_a, leader)
                        selected_b = T.shfl_sync(vertex_b, leader)
                        normal = T.alloc_local((3,), "float32")
                        raw = T.alloc_var("float32", init=0.0)
                        ids = T.alloc_local((2,), "int32")
                        soft = T.alloc_local((2,), "float32")
                        gap = T.alloc_var("float32", init=0.0)
                        valid = T.alloc_var("bool", init=True)
                        if entry < 4 * count:
                            pair, side = entry // 4, entry % 4
                            first = integers[Field.dat_candidates] + 5 * pair
                            kind = integers[first]
                            valid = kind != 0 or side < 3
                            for k in T.unroll(3):
                                normal[k] = self.candidates.Geometry[w, pair, k]
                        else:
                            plane = (entry - 4 * count) // n
                            gap = -self.plane_table[w, plane, 7] - self.integration.scalars[w, integers[Field.collision_thickness] + selected_a]
                            for k in T.unroll(3):
                                normal[k] = self.plane_table[w, plane, k]
                                gap += (
                                    normal[k]
                                    * self.integration.positions[w, selected_a, k]
                                )
                            if integers[Field.collision_vertex_mask] != 0:
                                valid = (
                                    integers[
                                        integers[Field.collision_vertex_mask]
                                        + selected_a
                                    ]
                                    != 0
                                )
                        has_body = T.alloc_var("bool", init=False)
                        for side in T.unroll(2):
                            vertex = T.if_then_else(side == 0, selected_a, selected_b)
                            ids[side], soft[side] = 0, 0.0
                            if vertex >= 0:
                                owner = integers[integers[Field.vertex_body] + vertex]
                                sign = T.float32(1 - 2 * side)
                                if owner >= 0:
                                    has_body = True
                                    if lane < self.Path.shape[2]:
                                        local = T.alloc_local((3,), "float32")
                                        for k in T.unroll(3):
                                            local[k] = self.rigid.points[
                                                vertex - self.soft0.shape[1],
                                                k,
                                                w,
                                            ]
                                        raw -= sign * self.point_motion(
                                            0,
                                            owner,
                                            lane,
                                            local,
                                            normal,
                                            cached_path,
                                        )
                                else:
                                    ids[side] = vertex
                                    for k in T.unroll(3):
                                        soft[side] -= (
                                            sign
                                            * normal[k]
                                            * self.integration.displacement[
                                                w, vertex, k
                                            ]
                                        )
                        if valid and has_body:
                            bound = T.alloc_var("float32", init=0.0)
                            if entry < 4 * count:
                                bound = self.integration.scalars[
                                    w, integers[Field.dat_gamma]
                                ] * T.float32(
                                    self.candidates.Coefficients[
                                        w, entry // 4, entry % 4
                                    ]
                                )
                            else:
                                if gap < -allowance:
                                    T.atomic_or(self.integration.status[w, 2], 32)
                                bound = self.integration.scalars[
                                    w, integers[Field.dat_gamma]
                                ] * T.max(gap - allowance, 0.0)
                            self.store_row(raw, bound, ids, soft, w)
                        selected &= selected - T.uint32(1)

    @variants((), policy="grouped_jit", bind=True)
    def primitive(self):
        with T.Kernel(
            T.ceildiv(2 * self.PrimitiveCount * self.plane_table.shape[1], 4),
            self.Path.shape[0],
            threads=128,
        ) as (block, w):
            tid = T.get_thread_binding()
            lane = tid % 32
            entry = 4 * block + tid // 32
            if block == 0:
                self.initialize_rows(w, tid)
            if (
                entry < 2 * self.PrimitiveCount * self.plane_table.shape[1]
                and self.integration.status[w, 2] == 0
            ):
                shape = (entry // 2) % self.PrimitiveCount
                side = entry % 2
                plane = entry // (2 * self.PrimitiveCount)
                integers = leading_slice(self.integration.integers, w)
                scalars = leading_slice(self.integration.scalars, w)
                geometry = integers[Field.shape_geometry]
                shape_entry = (
                    integers[geometry + ShapeField.shapes]
                    + ShapeField.shape_stride * shape
                )
                shape_data = (
                    integers[geometry + ShapeField.data]
                    + ShapeField.data_stride * shape
                )
                body = integers[shape_entry + 1]
                kind = integers[shape_entry]
                if kind == 2 or side == 0:
                    state = T.alloc_local((12,), "float32")
                    normal, center, u, v = local_arrays(4)
                    radius = scalars[shape_data + 12]
                    for a in T.unroll(12):
                        state[a] = self.rigid.anchor[w, body, a]
                    for j in T.unroll(3):
                        normal[j] = self.plane_table[w, plane, j]
                        center[j] = scalars[shape_data + j]
                        if kind == 2:
                            center[j] += (
                                (1 - 2 * side)
                                * scalars[shape_data + 13]
                                * scalars[shape_data + 5 + 3 * j]
                            )
                        u[j], v[j] = 0.0, 0.0
                    gap = T.alloc_var("float32", init=-self.plane_table[w, plane, 7]
                        - scalars[integers[Field.collision_thickness]
                            + integers[integers[geometry + ShapeField.proxies] + shape]])
                    for i in T.unroll(3):
                        point = T.alloc_var("float32", init=state[i])
                        for j in T.unroll(3):
                            point += state[3 + 3 * j + i] * center[j]
                            u[j] += state[3 + 3 * j + i] * normal[i]
                            if lane < self.Path.shape[2]:
                                v[j] += (
                                    self.Path[w, body, lane, 3 + 3 * j + i] * normal[i]
                                )
                        gap += normal[i] * point
                    norm = T.sqrt(dot(u, u))
                    gap -= radius * norm
                    allowance = (
                        8e-7 * self.integration.scalars[w, integers[Field.length_scale]]
                    )
                    norm_v = T.sqrt(dot(v, v))
                    total = T.warp_reduce_sum(norm_v)
                    raw = T.alloc_var("float32", init=0.0)
                    if lane < self.Path.shape[2]:
                        raw = -self.point_motion(
                            w, body, lane, center, normal
                        ) + radius * (dot(u, v) + 0.5 * total * norm_v) / T.max(
                            norm, 1e-30
                        )
                    ids = T.alloc_local((2,), "int32")
                    soft = T.alloc_local((2,), "float32")
                    for i in T.unroll(2):
                        ids[i], soft[i] = -1, 0.0
                    bound = self.integration.scalars[
                        w, integers[Field.dat_gamma]
                    ] * T.max(gap - allowance, 0.0)
                    self.store_row(raw, bound, ids, soft, w)

    @variants((), policy="grouped_jit", bind=True)
    def coverage(self):
        with T.Kernel(
            T.ceildiv(self.integration.displacement.shape[1], 128),
            self.Path.shape[0],
            threads=128,
        ) as (
            _block,
            w,
        ):
            vertex = _block * 128 + T.get_thread_binding()
            if vertex < self.integration.displacement.shape[1]:
                I = self.integration.integers
                owner = I[w, I[w, Field.vertex_body] + vertex]
                low, high, full = local_arrays(3)
                for k in T.unroll(3):
                    low[k], high[k], full[k] = 0.0, 0.0, 0.0
                if owner >= 0:
                    point = vertex - I[w, Field.soft_vertex_count]
                    for column in T.serial(self.Path.shape[2]):
                        for k in T.unroll(3):
                            value = T.alloc_var(
                                "float32", init=self.Path[w, owner, column, k]
                            )
                            lower = T.alloc_var("float32", init=value)
                            upper = T.alloc_var("float32", init=value)
                            for j in T.unroll(3):
                                coefficient = T.alloc_var(
                                    "float32",
                                    init=self.Path[w, owner, column, 3 + 3 * j + k],
                                )
                                coordinate = T.alloc_var(
                                    "float32",
                                    init=self.rigid.points[point, j, w],
                                )
                                lower = T.ieee_fmaf(
                                    coefficient,
                                    coordinate,
                                    lower,
                                    rounding_mode="rd",
                                )
                                upper = T.ieee_fmaf(
                                    coefficient,
                                    coordinate,
                                    upper,
                                    rounding_mode="ru",
                                )
                                value += coefficient * coordinate
                            low[k] = T.ieee_add(
                                low[k], T.min(lower, 0.0), rounding_mode="rd"
                            )
                            high[k] = T.ieee_add(
                                high[k], T.max(upper, 0.0), rounding_mode="ru"
                            )
                            full[k] += value
                padding = T.alloc_var("float32", init=0.0)
                radius2 = T.alloc_var("float32", init=0.0)
                for k in T.unroll(3):
                    chord = self.integration.displacement[w, vertex, k]
                    if owner >= 0:
                        padding = T.max(
                            padding,
                            T.max(
                                T.ieee_add(
                                    T.min(chord, 0.0), -low[k], rounding_mode="ru"
                                ),
                                T.ieee_add(
                                    high[k], -T.max(chord, 0.0), rounding_mode="ru"
                                ),
                            ),
                        )
                        radius = T.max(T.abs(low[k]), T.abs(high[k]))
                        radius2 = T.ieee_fmaf(
                            radius, radius, radius2, rounding_mode="ru"
                        )
                    else:
                        radius2 += chord * chord
                    self.rigid.curve[w, vertex, k] = T.if_then_else(
                        owner >= 0, full[k], chord
                    )
                    self.search_data.coverage[w, vertex, k] = chord
                self.rigid.curve[w, vertex, 3] = 0.0
                radius_bound = T.nextafter(T.sqrt(radius2), T.float32(3.402823e38))
                self.rigid.curve[w, vertex, 4] = radius_bound
                self.search_data.coverage[w, vertex, 3] = 8.0 * padding
                self.search_data.coverage[w, vertex, 4] = radius_bound

    @partialmethod
    @T.macro
    def warp_ratio(self, step, speed, candidate, lane):
        ratio = T.alloc_var("float32", init=step)
        rate = T.alloc_var("float32", init=speed)
        index = T.alloc_var("int32", init=candidate)
        for level in T.unroll(5):
            peer = lane ^ (1 << level)
            other_ratio = T.shfl_sync(ratio, peer)
            other_rate = T.shfl_sync(rate, peer)
            other_index = T.shfl_sync(index, peer)
            if other_ratio < ratio or (
                other_ratio == ratio
                and (other_rate > rate or (other_rate == rate and other_index < index))
            ):
                ratio = other_ratio
                rate = other_rate
                index = other_index
        return ratio, rate, index

    @partialmethod
    @T.macro
    def select_ratio(
        self, candidate_step, candidate_rate, candidate, step, selected, counts
    ):
        tid = T.get_thread_binding()
        steps = T.alloc_shared((BLOCK_THREADS // 32,), "float32")
        rates = T.alloc_shared((BLOCK_THREADS // 32,), "float32")
        indices = T.alloc_shared((BLOCK_THREADS // 32,), "int32")
        for lane in T.Parallel(BLOCK_THREADS):
            ratio, rate, index = self.warp_ratio(
                candidate_step[lane], candidate_rate[lane], candidate[lane], lane % 32
            )
            if lane % 32 == 0:
                steps[lane // 32] = ratio
                rates[lane // 32] = rate
                indices[lane // 32] = index
        T.sync_threads()
        if tid < 32:
            ratio, rate, index = self.warp_ratio(
                steps[tid], rates[tid], indices[tid], tid
            )
            if tid == 0:
                step[0] = ratio
                selected[3] = index
                if not T.isfinite(ratio):
                    counts[3] = 2
        T.sync_threads()

    @partialmethod
    @T.macro
    def restore_bound_rows(self, inverse, basis_rows, active, rows):
        nq = inverse.shape[0]
        for row, j in T.Parallel(nq, nq):
            if active[row] >= rows:
                coordinate = (active[row] - rows) % nq
                sign = T.if_then_else(active[row] < rows + nq, 1.0, -1.0)
                inverse[coordinate, j] = sign * T.cast(row == j, "float32")
                basis_rows[row, j] = sign * T.cast(coordinate == j, "float32")

    @partialmethod
    @T.macro
    def row_coefficient(self, row, column, rows, nq, w):
        result = T.alloc_var("float32", init=0.0)
        if row < rows:
            result = self.Local[w, column, row]
        elif row < rows + nq:
            result = T.cast(row - rows == column, "float32")
        else:
            result = -T.cast(row - rows - nq == column, "float32")
        return result

    @partialmethod
    @T.macro
    def solve_joint_block(self, previous, updated, budget, counts, w, nq, save_basis):
        tid = T.get_thread_binding()
        rows = self.Rows[w]
        allowance = (
            8e-7 * self.integration.scalars[w, self.candidates.I[w, Field.length_scale]]
        )
        gamma = (nq + 1) * 5.960464477539063e-8 / (1 - (nq + 1) * 5.960464477539063e-8)
        inverse = T.alloc_shared((nq, nq), "float32")
        basis_rows = T.alloc_shared((nq, nq), "float32")
        active = T.alloc_shared((nq,), "int32")
        direction = T.alloc_shared((nq,), "float32")
        transformed = T.alloc_shared((nq,), "float32")
        selected = T.alloc_shared((5,), "int32")
        full_motion = T.alloc_shared((1,), "int32")
        step = T.alloc_shared((1,), "float32")
        score = T.alloc_shared((nq,), "float32")
        best = T.alloc_shared((1,), "float32")
        closing_columns = T.alloc_shared((1,), "uint32")
        reduction = T.alloc_fragment((BLOCK_THREADS,), "float32")
        reduced = T.alloc_fragment((1,), "float32")
        candidate = T.alloc_fragment((BLOCK_THREADS,), "int32")
        candidate_step = T.alloc_fragment((BLOCK_THREADS,), "float32")
        candidate_rate = T.alloc_fragment((BLOCK_THREADS,), "float32")
        acc = T.alloc_var("float32")
        slack = T.alloc_var("float32")
        rate = T.alloc_var("float32")
        magnitude = T.alloc_var("float32")
        row_norm = T.alloc_var("float32")
        direction_norm = T.alloc_shared((1,), "float32")
        if tid == 0:
            selected[0], selected[1] = 0, 0
            closing_columns[0] = 0
        for j in T.Parallel(nq):
            updated[j] = previous[j]
            active[j] = T.if_then_else(
                self.Work[w, 0] == 0, rows + nq + j, self.Basis[w, j]
            )
        for i, j in T.Parallel(nq, nq):
            inverse[i, j] = T.if_then_else(
                self.Work[w, 0] == 0,
                -T.cast(i == j, "float32"),
                self.BasisInverse[w, i, j],
            )
            basis_rows[i, j] = self.row_coefficient(
                T.if_then_else(self.Work[w, 0] == 0, rows + nq + i, self.Basis[w, i]),
                j,
                rows,
                nq,
                w,
            )
        T.sync_threads()
        # Full-motion gate: the box objective has its exact maximum at all ones.
        for lane in T.Parallel(BLOCK_THREADS):
            reduction[lane] = 0
            mask = T.alloc_var("uint32", init=0)
            for tile in T.serial(T.ceildiv(rows, BLOCK_THREADS)):
                index = tile * BLOCK_THREADS + lane
                if index < rows:
                    row = index
                    acc = -budget[row]
                    for j in T.unroll(nq):
                        acc = T.ieee_add(acc, self.Local[w, j, row], rounding_mode="ru")
                        if self.Local[w, j, row] > 0:
                            mask = T.bitwise_or(mask, T.shift_left(T.uint32(1), j))
                    reduction[lane] = T.max(reduction[lane], acc)
            mask = T.warp_reduce_bitor(mask)
            if lane % 32 == 0:
                T.atomic_or(closing_columns[0], mask)
        T.reduce_max(reduction, reduced, dim=0)
        if tid == 0:
            full_motion[0] = T.cast(reduced[0] <= 0, "int32")
            if full_motion[0] != 0:
                selected[0] = 1
            else:
                counts[1] += 1
        T.sync_threads()
        # Only rows whose right-hand side relaxed leave the old tight basis.
        # The new monotone lower bounds all pass through the current feasible point.
        if self.Work[w, 0] != 0 and full_motion[0] == 0:
            for row in T.serial(nq):
                if (
                    active[row] < rows
                    and budget[active[row]] != self.BasisBudget[w, row]
                ):
                    if tid == 0:
                        best[0] = -1
                        selected[4] = 0
                        for i in T.serial(nq):
                            if T.abs(inverse[i, row]) > best[0]:
                                best[0] = T.abs(inverse[i, row])
                                selected[4] = i
                    T.sync_threads()
                    for j in T.Parallel(nq):
                        transformed[j] = -inverse[selected[4], j]
                        direction[j] = inverse[j, row]
                    T.sync_threads()
                    for i, j in T.Parallel(nq, nq):
                        if j == row:
                            inverse[i, j] = direction[i] / transformed[row]
                        else:
                            inverse[i, j] -= (
                                direction[i] * transformed[j] / transformed[row]
                            )
                    if tid == 0:
                        active[row] = rows + nq + selected[4]
                    T.sync_threads()
                    self.restore_bound_rows(inverse, basis_rows, active, rows)
                    T.sync_threads()
        for j in T.Parallel(nq):
            if selected[0] != 0:
                updated[j] = 1
            elif (
                self.Work[w, 0] == 0
                and T.bitwise_and(closing_columns[0], T.shift_left(T.uint32(1), j)) == 0
            ):
                # This column can only open constraints, so its optimum is exactly 1.
                updated[j] = 1
                active[j] = rows + j
                inverse[j, j] = 1
                basis_rows[j, j] = 1
        T.sync_threads()
        while selected[0] == 0 and selected[1] < 256 and counts[3] == 0:
            # Only basis columns participate in the small algebra. The full block
            # participates below when scanning actual contact constraints.
            for lane in T.Parallel(nq):
                acc, rate, magnitude = 0, 0, 0
                for i in T.unroll(nq):
                    acc += inverse[i, lane]
                    magnitude += T.abs(inverse[i, lane])
                    rate += inverse[i, lane] * inverse[i, lane]
                score[lane] = 0
                if acc < -gamma * magnitude:
                    score[lane] = -acc / T.sqrt(rate)
            T.sync_warp()
            if tid == 0:
                best[0] = 0
                selected[4] = 2147483647
                for j in T.serial(nq):
                    if score[j] > best[0] or (
                        score[j] == best[0] and active[j] < selected[4]
                    ):
                        best[0] = score[j]
                        selected[4] = active[j]
                        selected[2] = j
                if best[0] == 0:
                    selected[0] = 1
            T.sync_threads()
            if selected[0] == 0:
                # With nq <= 31, only warp 0 exchanges these intermediate vectors.
                # The block barrier below publishes the final direction to row tests.
                for j in T.Parallel(nq):
                    direction[j] = -inverse[j, selected[2]]
                T.sync_warp()
                # Refine B d = -e_leave using the original active rows. This only
                # corrects the search direction; the ratio test still owns motion.
                for row in T.Parallel(nq):
                    acc = -T.cast(row == selected[2], "float32")
                    for j in T.unroll(nq):
                        acc = T.ieee_fmaf(-basis_rows[row, j], direction[j], acc)
                    transformed[row] = acc
                T.sync_warp()
                for j in T.Parallel(nq):
                    acc = direction[j]
                    for row in T.unroll(nq):
                        acc = T.ieee_fmaf(inverse[j, row], transformed[row], acc)
                    direction[j] = acc
                    inverse[j, selected[2]] = -acc
                T.sync_warp()
                if tid == 0:
                    direction_norm[0] = 0
                    for j in T.serial(nq):
                        direction_norm[0] = T.max(
                            direction_norm[0], T.abs(direction[j])
                        )
                T.sync_threads()
                # Ratio test streams only this joint block's rows; no FEM solve.
                for lane in T.Parallel(BLOCK_THREADS):
                    reduction[lane] = T.infinity("float32")
                    candidate[lane] = 2147483647
                    candidate_rate[lane] = 0
                    for tile in T.serial(T.ceildiv(rows + 2 * nq, BLOCK_THREADS)):
                        index = tile * BLOCK_THREADS + lane
                        constraint = index
                        eligible = T.alloc_var("bool", init=index < rows + 2 * nq)
                        for j in T.unroll(nq):
                            eligible = eligible and constraint != active[j]
                        if eligible:
                            slack = 1
                            if constraint < rows:
                                slack = budget[constraint]
                            elif constraint >= rows + nq:
                                slack = -previous[constraint - rows - nq]
                            rate, row_norm = 0, 0
                            magnitude = T.abs(slack)
                            if constraint < rows:
                                for j in T.unroll(nq):
                                    coefficient = self.Local[w, j, constraint]
                                    slack = T.ieee_fmaf(-coefficient, updated[j], slack)
                                    magnitude += T.abs(coefficient * updated[j])
                                    row_norm += T.abs(coefficient)
                                    rate = T.ieee_fmaf(coefficient, direction[j], rate)
                                if slack <= 0:
                                    # Recover cancellation before treating the row as tight.
                                    high = T.alloc_var("float32", init=budget[constraint])
                                    correction = T.alloc_var("float32", init=0)
                                    for j in T.serial(nq):
                                        coefficient = -self.Local[w, j, constraint]
                                        product = T.ieee_mul(coefficient, updated[j])
                                        product_error = T.ieee_fmaf(
                                            coefficient, updated[j], -product
                                        )
                                        total = T.ieee_add(high, product)
                                        z = T.ieee_add(total, -high)
                                        addition_error = T.ieee_add(
                                            T.ieee_add(high, -T.ieee_add(total, -z)),
                                            T.ieee_add(product, -z),
                                        )
                                        correction = T.ieee_add(
                                            correction,
                                            T.ieee_add(product_error, addition_error),
                                        )
                                        high = total
                                    slack = T.ieee_add(high, correction)
                            else:
                                coordinate = (constraint - rows) % nq
                                sign = T.if_then_else(constraint < rows + nq, 1.0, -1.0)
                                slack = T.ieee_fmaf(-sign, updated[coordinate], slack)
                                magnitude += T.abs(updated[coordinate])
                                row_norm = 1
                                rate = sign * direction[coordinate]
                            tolerance = T.alloc_var("float32", init=gamma * magnitude)
                            if constraint < rows:
                                tolerance = T.max(
                                    tolerance, allowance * self.Scale[w, constraint, 0]
                                )
                            if slack < -tolerance:
                                T.atomic_or(counts[3], 2)
                            if rate > gamma * row_norm * direction_norm[0]:
                                ratio = T.max(0.0, slack) / rate
                                if ratio < reduction[lane] or (
                                    ratio == reduction[lane]
                                    and (
                                        rate > candidate_rate[lane]
                                        or (
                                            rate == candidate_rate[lane]
                                            and constraint < candidate[lane]
                                        )
                                    )
                                ):
                                    reduction[lane] = ratio
                                    candidate_rate[lane] = rate
                                    candidate[lane] = constraint
                    candidate_step[lane] = reduction[lane]
                self.select_ratio(
                    candidate_step, candidate_rate, candidate, step, selected, counts
                )
                if counts[3] == 0:
                    for j in T.Parallel(nq):
                        basis_rows[selected[2], j] = self.row_coefficient(
                            selected[3], j, rows, nq, w
                        )
                    T.sync_warp()
                    for j in T.Parallel(nq):
                        acc = 0
                        for i in T.unroll(nq):
                            acc += basis_rows[selected[2], i] * inverse[i, j]
                        transformed[j] = acc
                        updated[j] = T.ieee_fmaf(step[0], direction[j], updated[j])
                    T.sync_threads()
                    # Rank-one inverse update after replacing the leaving basis row.
                    for i, j in T.Parallel(nq, nq):
                        if j == selected[2]:
                            inverse[i, j] = -direction[i] / transformed[selected[2]]
                        else:
                            inverse[i, j] += (
                                direction[i] * transformed[j] / transformed[selected[2]]
                            )
                    if tid == 0:
                        active[selected[2]] = selected[3]
                        selected[1] += 1
                        counts[2] += 1
                    T.sync_threads()
                    # A bound row is an exact signed coordinate vector. Preserve
                    # its inverse identity rather than allowing rank-update drift
                    # to move coordinates whose bounds remain active.
                    self.restore_bound_rows(inverse, basis_rows, active, rows)
                    T.sync_threads()
                    # The ratio-test step owns the primal point. Re-solving the
                    # active equalities here amplifies roundoff through the basis inverse
                    # and can move it outside the other inequalities.
                    for i in T.Parallel(nq):
                        if updated[i] < previous[i] - gamma or updated[i] > 1 + gamma:
                            T.atomic_or(counts[3], 16)
                        updated[i] = T.min(1.0, T.max(previous[i], updated[i]))
                    T.sync_threads()
        for j in T.Parallel(nq):
            if updated[j] < previous[j] - gamma or updated[j] > 1 + gamma:
                T.atomic_or(counts[3], 16)
            updated[j] = T.min(1.0, T.max(previous[j], updated[j]))
        T.sync_threads()
        if tid == 0 and selected[0] == 0 and counts[3] == 0:
            counts[3] = 4
        T.sync_threads()
        # Intermediate almost-parallel bases can lose accuracy in rank-one updates.
        # Rebuild the final small inverse before carrying it into another round.
        # Without scalar blocks, the sole local solve has no next-round consumer.
        if save_basis and counts[3] == 0 and full_motion[0] == 0:
            if tid < 32:
                # One lane owns a matrix column; pivot row swaps stay in registers.
                factor, result = local_arrays(2, (nq,))
                pivot = T.alloc_var("int32")
                diagonal = T.alloc_var("float32")
                pivot_factor = T.alloc_var("float32")
                pivot_inverse = T.alloc_var("float32")
                for i in T.unroll(nq):
                    factor[i] = 0
                    result[i] = T.cast(i == tid, "float32")
                    if tid < nq:
                        factor[i] = basis_rows[i, tid]
                for k in T.unroll(nq):
                    pivot = k
                    diagonal = T.abs(factor[k])
                    for i in T.unroll(nq):
                        if i > k and T.abs(factor[i]) > diagonal:
                            diagonal = T.abs(factor[i])
                            pivot = i
                    pivot = T.shfl_sync(pivot, k)
                    pivot_factor = factor[k]
                    pivot_inverse = result[k]
                    for i in T.unroll(nq):
                        if pivot == i:
                            pivot_factor = factor[i]
                            pivot_inverse = result[i]
                    for i in T.unroll(nq):
                        if pivot == i:
                            factor[i] = factor[k]
                            result[i] = result[k]
                    factor[k] = pivot_factor
                    result[k] = pivot_inverse
                    diagonal = T.shfl_sync(factor[k], k)
                    if tid == 0 and diagonal == 0:
                        counts[3] = 2
                    factor[k] /= diagonal
                    result[k] /= diagonal
                    for i in T.unroll(nq):
                        if i != k:
                            rate = T.shfl_sync(factor[i], k)
                            result[i] = T.ieee_fmaf(-rate, result[k], result[i])
                            if tid != k:
                                factor[i] = T.ieee_fmaf(-rate, factor[k], factor[i])
                            else:
                                factor[i] = 0
                if tid < nq:
                    for i in T.unroll(nq):
                        inverse[i, tid] = result[i]
            T.sync_threads()
        if save_basis and full_motion[0] == 0:
            for j in T.Parallel(nq):
                self.Basis[w, j] = active[j]
                if active[j] < rows:
                    self.BasisBudget[w, j] = budget[active[j]]
            for i, j in T.Parallel(nq, nq):
                self.BasisInverse[w, i, j] = inverse[i, j]
        T.sync_threads()

    @variants(
        *(
            (nq, save_basis, parity)
            for nq in range(1, 32)
            for save_basis in (False, True)
            for parity in (0, 1)
        ),
        policy="grouped_jit",
        state=lambda owner, nq, save_basis, parity: owner._native_propagation(),
        bind=True,
        selected=True,
    )
    def propagate(self, nq, save_basis, parity, handle: T.int64 = 0):
        running = self.running0 if parity == 0 else self.running1
        next_running = self.running1 if parity == 0 else self.running0
        accepted_soft = self.soft0 if parity == 0 else self.soft1
        factors = self.soft1 if parity == 0 else self.soft0
        with T.Kernel(
            self.jobs + 1, (self.candidates.I).shape[0], threads=BLOCK_THREADS
        ) as (
            block,
            w,
        ):
            if (handle) != 0 and block == 0 and w == 0 and T.get_thread_binding() == 0:
                active = T.alloc_var("bool", init=False)
                for world in T.serial((running).shape[0]):
                    active = active or (
                        (running)[world] != 0
                        and (self.integration.status)[world, 2] == 0
                    )
                set_conditional((handle), active)
            enabled = (running)[w] != 0 and (self.integration.status)[w, 2] == 0
            if block == 0 and T.get_thread_binding() == 0:
                (next_running)[w] = 0
            if enabled:
                if block == 0:
                    previous = T.alloc_shared((nq,), "float32")
                    updated = T.alloc_shared((nq,), "float32")
                    counts = T.alloc_shared((4,), "int32")
                    for j in T.Parallel(nq):
                        previous[j] = (self.JointPrevious)[w, j]
                        updated[j] = (self.JointNext)[w, j]
                    for j in T.Parallel(4):
                        counts[j] = (self.Work)[w, j]
                    budget = view(
                        (self.Budget),
                        ((self.Budget).shape[1],),
                        offset=w * (self.Budget).shape[1],
                    )
                    solve = T.alloc_shared((1,), "int32")
                    T.sync_threads()
                    if T.get_thread_binding() == 0:
                        full = T.alloc_var("bool", init=True)
                        solve[0] = T.cast((self.Work)[w, 0] == 0, "int32")
                        for j in T.serial(nq):
                            full = full and previous[j] == 1
                            if (self.Work)[w, 0] != 0:
                                row = (self.Basis)[w, j]
                                if row < (self.Rows)[w]:
                                    if budget[row] != (self.BasisBudget)[w, j]:
                                        solve[0] = 1
                        if full:
                            solve[0] = 0
                    T.sync_threads()
                    if (self.Rows)[w] == 0:
                        for j in T.Parallel(nq):
                            updated[j] = 1
                    elif solve[0] != 0:
                        self.solve_joint_block(
                            previous,
                            updated,
                            budget,
                            counts,
                            w,
                            nq,
                            save_basis,
                        )
                    for j in T.Parallel(nq):
                        (self.JointNext)[w, j] = updated[j]
                    for j in T.Parallel(4):
                        (self.Work)[w, j] = counts[j]
                else:
                    # Ordinary DAT stays distributed across contact work blocks.
                    integers = view(
                        (self.candidates.I),
                        ((self.candidates.I).shape[1],),
                        offset=w * (self.candidates.I).shape[1],
                        dtype="int32",
                    )
                    ns = integers[Field.soft_vertex_count]
                    jobs = self.jobs
                    for tile in T.serial(
                        T.ceildiv(
                            (self.candidates.ActiveCount)[w],
                            BLOCK_THREADS * jobs,
                        )
                    ):
                        entry = (
                            tile * jobs + block - 1
                        ) * BLOCK_THREADS + T.get_thread_binding()
                        if entry < (self.candidates.ActiveCount)[w]:
                            e = (self.candidates.Active)[w, entry]
                            start = integers[Field.dat_candidates] + 5 * e
                            kind = integers[start]
                            for h in T.serial(4):
                                if kind != 0 or h < 3:
                                    a = T.if_then_else(kind == 0, 0, h // 2)
                                    b = T.if_then_else(
                                        kind == 0, T.min(h + 1, 3), 2 + h % 2
                                    )
                                    va, vb = (
                                        integers[start + 1 + a],
                                        integers[start + 1 + b],
                                    )
                                    if va < ns and vb < ns:
                                        ca, cb = (
                                            (self.candidates.Coefficients)[w, e, 4 + a],
                                            (self.candidates.Coefficients)[w, e, 4 + b],
                                        )
                                        safe = T.alloc_local((1,), "float32")
                                        pair_fraction(
                                            ca,
                                            cb,
                                            (self.candidates.Coefficients)[w, e, h],
                                            (accepted_soft)[w, va],
                                            (accepted_soft)[w, vb],
                                            (self.integration.scalars)[
                                                w, integers[Field.dat_gamma]
                                            ],
                                            safe,
                                        )
                                        if safe[0] < 1:
                                            if ca < 0:
                                                T.atomic_min((factors)[w, va], safe[0])
                                            if cb < 0:
                                                T.atomic_min((factors)[w, vb], safe[0])
                    for tile in T.serial(
                        T.ceildiv((self.Rows)[w], BLOCK_THREADS * jobs)
                    ):
                        r = (
                            tile * jobs + block - 1
                        ) * BLOCK_THREADS + T.get_thread_binding()
                        if r < (self.Rows)[w] and (
                            (self.Soft)[w, r, 0] > 0 or (self.Soft)[w, r, 1] > 0
                        ):
                            acc = T.alloc_var("float32", init=(self.Bound)[w, r])
                            for j in T.unroll(nq):
                                acc = T.ieee_fmaf(
                                    T.max(-(self.Raw)[w, j, r], 0),
                                    (self.JointPrevious)[w, j],
                                    acc,
                                    rounding_mode="rd",
                                )
                            for h in T.unroll(2):
                                if (self.Soft)[w, r, h] < 0:
                                    acc = T.ieee_fmaf(
                                        -(self.Soft)[w, r, h],
                                        (accepted_soft)[w, (self.SoftId)[w, r, h]],
                                        acc,
                                        rounding_mode="rd",
                                    )
                            safe = T.nextafter(
                                T.min(1.0, T.max(0.0, acc / (self.Scale)[w, r, 1])), 0.0
                            )
                            for h in T.unroll(2):
                                if (self.Soft)[w, r, h] > 0:
                                    T.atomic_min(
                                        (factors)[w, (self.SoftId)[w, r, h]], safe
                                    )

    @variants(
        *((nq, parity) for nq in range(1, 32) for parity in (0, 1)),
        policy="grouped_jit",
        state=lambda owner, nq, parity: owner._native_finish(),
        bind=True,
        selected=True,
    )
    def finish(self, nq, parity):
        running = self.running0 if parity == 0 else self.running1
        next_running = self.running1 if parity == 0 else self.running0
        accepted_soft = self.soft0 if parity == 0 else self.soft1
        factors = self.soft1 if parity == 0 else self.soft0
        with T.Kernel((self.jobs), (self.candidates.I).shape[0], threads=128) as (
            block,
            w,
        ):
            if (running)[w] != 0 and (self.integration.status)[w, 2] == 0:
                change = T.alloc_fragment((128,), "int32")
                errors = T.alloc_fragment((128,), "int32")
                result = T.alloc_fragment((1,), "int32")
                for lane in T.Parallel(128):
                    change[lane], errors[lane] = 0, 0
                    for tile in T.serial(T.ceildiv((self.Rows)[w], 128 * (self.jobs))):
                        r = (tile * (self.jobs) + block) * 128 + lane
                        if r < (self.Rows)[w]:
                            acc = T.alloc_var("float32", init=-(self.Bound)[w, r])
                            upper = T.alloc_var("float32", init=-(self.Bound)[w, r])
                            for j in T.unroll(nq):
                                acc = T.ieee_fmaf(
                                    (self.Raw)[w, j, r], (self.JointNext)[w, j], acc
                                )
                                upper = T.ieee_fmaf(
                                    (self.Raw)[w, j, r],
                                    (self.JointNext)[w, j],
                                    upper,
                                    rounding_mode="ru",
                                )
                            next_budget = T.alloc_var(
                                "float32", init=(self.Bound)[w, r]
                            )
                            for h in T.unroll(2):
                                if (self.Soft)[w, r, h] != 0:
                                    value = (factors)[w, (self.SoftId)[w, r, h]]
                                    acc = T.ieee_fmaf((self.Soft)[w, r, h], value, acc)
                                    upper = T.ieee_fmaf(
                                        (self.Soft)[w, r, h],
                                        value,
                                        upper,
                                        rounding_mode="ru",
                                    )
                                    if (self.Soft)[w, r, h] < 0:
                                        next_budget -= (self.Soft)[w, r, h] * value
                            next_budget *= (self.Scale)[w, r, 0]
                            (self.Budget)[w, r] = next_budget
                            allowance = (
                                8e-7
                                * (self.integration.scalars)[
                                    w,
                                    (self.candidates.I)[w, Field.length_scale],
                                ]
                            )
                            if (
                                not T.isfinite(acc)
                                or not T.isfinite(allowance)
                                or not T.isfinite(next_budget)
                            ):
                                errors[lane] = 1
                            elif not T.isfinite(upper) or upper > allowance:
                                # Resolve cancellation only when the inexpensive
                                # directed interval cannot certify this row.
                                hi = T.alloc_var("float32", init=-(self.Bound)[w, r])
                                correction = T.alloc_var("float32", init=0)
                                finite = T.alloc_var("bool", init=True)
                                for j in T.serial(nq + 2):
                                    coefficient = T.alloc_var("float32", init=0)
                                    term_value = T.alloc_var("float32", init=0)
                                    if j < nq:
                                        coefficient = (self.Raw)[w, j, r]
                                        term_value = (self.JointNext)[w, j]
                                    else:
                                        h = j - nq
                                        coefficient = (self.Soft)[w, r, h]
                                        if coefficient != 0:
                                            term_value = (factors)[
                                                w, (self.SoftId)[w, r, h]
                                            ]
                                    product = T.ieee_mul(coefficient, term_value)
                                    product_error = T.ieee_fmaf(
                                        coefficient, term_value, -product, rounding_mode="ru"
                                    )
                                    total = T.ieee_add(hi, product)
                                    z = T.ieee_add(total, -hi)
                                    e1 = T.ieee_add(hi, -T.ieee_add(total, -z))
                                    e2 = T.ieee_add(product, -z)
                                    addition_error = T.ieee_add(e1, e2)
                                    correction = T.ieee_add(
                                        T.ieee_add(
                                            correction, product_error, rounding_mode="ru"
                                        ),
                                        addition_error,
                                        rounding_mode="ru",
                                    )
                                    hi = total
                                    finite = finite and T.isfinite(hi) and T.isfinite(correction)
                                certified_upper = T.ieee_add(
                                    hi, correction, rounding_mode="ru"
                                )
                                if (
                                    not finite
                                    or not T.isfinite(certified_upper)
                                    or certified_upper > allowance
                                ):
                                    errors[lane] = 1
                    for tile in T.serial(
                        T.ceildiv((accepted_soft).shape[1], 128 * (self.jobs))
                    ):
                        v = (tile * (self.jobs) + block) * 128 + lane
                        if v < (accepted_soft).shape[1]:
                            if T.abs((factors)[w, v] - (accepted_soft)[w, v]) >= 1e-12:
                                change[lane] = 1
                            (self.integration.factors)[w, v] = (factors)[w, v]
                            (accepted_soft)[w, v] = (self.iteration.Caps)[w, v]
                    if block == 0 and lane < nq:
                        value = (self.JointNext)[w, lane]
                        if (
                            not T.isfinite(value)
                            or value < (self.JointPrevious)[w, lane] - 1e-10
                            or value > 1 + 1e-10
                        ):
                            errors[lane] = 1
                        if T.abs(value - (self.JointPrevious)[w, lane]) >= 1e-12:
                            change[lane] = 1
                        (self.JointPrevious)[w, lane] = value
                T.reduce_max(change, result, dim=0)
                if T.get_thread_binding() == 0 and result[0] != 0:
                    T.atomic_or((next_running)[w], 1)
                T.reduce_max(errors, result, dim=0)
                if T.get_thread_binding() == 0:
                    if result[0] != 0:
                        T.atomic_or((self.integration.status)[w, 2], 32)
                    if block == 0:
                        (self.Work)[w, 0] += 1
                        if (self.Work)[w, 3] != 0:
                            T.atomic_or((self.integration.status)[w, 2], 32)

    call_path: Callable[[], object]
    rows_kernel: Callable[[], object]
    call_publish: Callable[[], object]
    coverage_kernel: Callable[[], object]
    has_coverage: bool
    rounds: int
    iterations: tuple[tuple[Callable[..., object], Callable[..., object]], ...]
    streams: list[gpu.Stream]





globals().update(export_methods(JointBlockStep))
