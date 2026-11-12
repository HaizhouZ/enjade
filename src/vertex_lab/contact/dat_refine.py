# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""DAT state, acceptance and finite-pass refinement."""

from __future__ import annotations

from functools import partialmethod
from itertools import product
from typing import TYPE_CHECKING
import tilelang.language as T
from tvm.tirx import Var
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.common.views import local_arrays, view
from vertex_lab.contact.geometry import pair_fraction, rigid_support, shape_direction
from vertex_lab.model.body_math import curve_fraction
from vertex_lab.aot.dispatch import programs
from vertex_lab.common.device import warp_increment
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.common.views import leading_slice
from vertex_lab.contact.geometry import (
    pair_geometry,
    interior_separation,
    edge_separation,
    separating_edge_normal,
    closest_triangle,
    edge_st,
    norm,
    robust_normal,
    unit,
)
from vertex_lab.contact.geometry import primitive_pair
from vertex_lab.contact.geometry import local_pair_radius, vertex_shape
from vertex_lab.contact.views import (
    DATPairData,
    ContactGeometryData,
    PrimitiveGeometryAlgo,
    ShapeStateData,
)
from vertex_lab.contact.data import ContactCandidatesData, DATRefinementData
from vertex_lab.contact.native_data import DATIterationNative as DATIterationData
from vertex_lab.common.math import dot


if TYPE_CHECKING:
    from vertex_lab.model.body import RigidBodyStateData
    from vertex_lab.solver.data import IntegrationData, AssemblyData
    from vertex_lab.contact.data import SearchData
    from vertex_lab.contact.data import ContactHistoryData
    from vertex_lab.assembly.data import PlaneStateData


class DATAcceptanceAlgo:
    """Evaluate contact bounds and update the shared Jacobi iterates."""

    integration: IntegrationData
    candidates: ContactCandidatesData
    iteration: DATIterationData
    _worlds, _extent = DATIterationData._worlds, DATIterationData._extent

    @partialmethod
    @T.macro
    def unknown(self, w, v, out):
        I = view(
            self.candidates.I,
            (self.candidates.I.shape[1],),
            offset=w * self.candidates.I.shape[1],
        )
        n = self.integration.factors.shape[1]
        bodies = self.iteration.Next.shape[1] - n
        out[0] = v
        if I[Field.dat_group] != 0:
            out[0] = I[I[Field.dat_group] + v]
        if bodies > 0:
            owner = I[I[Field.vertex_body] + v]
            if owner >= 0:
                out[0] = n + owner

    @partialmethod
    @T.macro
    def pair_bounds(self, w, pair, bounds, updated=False):
        gamma = self.integration.scalars[w, self.candidates.I[w, Field.dat_gamma]]
        previous = self.iteration.Next if updated else self.iteration.Previous
        kind, c, gaps, owners = pair.kind, pair.coefficients, pair.gaps, pair.owners
        fraction = T.alloc_local((1,), "float32")
        for h in T.unroll(4):
            bounds[h] = 1.0
        for h in T.unroll(4):
            if kind != 0 or h < 3:
                a = T.if_then_else(kind == 0, 0, h // 2)
                b = T.if_then_else(kind == 0, h + 1, 2 + h % 2)
                pair_fraction(
                    c[a],
                    c[b],
                    gaps[h],
                    previous[w, owners[a]],
                    previous[w, owners[b]],
                    gamma,
                    fraction,
                )
                if c[a] < 0:
                    bounds[a] = T.min(bounds[a], fraction[0])
                if c[b] < 0:
                    bounds[b] = T.min(bounds[b], fraction[0])

    search_data: SearchData
    _aot_prune_unused: bool
    body: RigidBodyStateData
    _n, _ni, _nf, _curve_n, _plane_storage, _body_storage = T.dynamic(
        "n ni nf curve_n plane_storage body_storage"
    )
    _shape_pose_width_0 = T.dynamic("pose_width")
    _shape_motion_width_0 = T.dynamic("motion_width")
    _aot_variant_state = True

    def __init__(
        self,
        candidates=None,
        *,
        native_acceptance=True,
        analytic=False,
        threads=None,
        empty_mesh=False,
    ):
        self.iteration = DATIterationData()
        if not native_acceptance:
            return
        self.candidates = ContactCandidatesData.__new__(ContactCandidatesData)
        self.candidates.I = T.Tensor((self._worlds, self._ni), "int32")
        self.candidates.ActiveCount = T.Tensor((self._worlds,), "int32")
        original_ni = T.dynamic("original_ni") if threads is not None else self._ni
        self._aot_prune_unused = True
        from vertex_lab.contact.data import SearchData
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.solver.data import IntegrationData

        self.integration = IntegrationData.native(
            self._worlds,
            self._n,
            self._nf,
            ni=original_ni,
            scalars=True,
            positions=True,
            displacement=True,
            factors=True,
            status=True,
        )
        self.search_data = SearchData()
        self.search_data.Sizes = T.Tensor((self._worlds, 2), "int32")
        self.search_data.capacity = Var("capacity", "int32")
        self.body = RigidBodyStateData.native(
            anchor=(self._worlds, self._body_storage, self._shape_pose_width_0),
            motion=(
                self._worlds,
                self._body_storage,
                self._shape_motion_width_0,
            ),
            curve=(self._worlds, self._curve_n, 5),
            factor=(self._worlds, self._body_storage),
        )

    @partialmethod
    @T.macro
    def publish_factors(self, w, v):
        n = self._n
        if v < n:
            self.integration.factors[w, v] = self.iteration.Next[
                w,
                T.if_then_else(
                    self.candidates.I[w, Field.dat_group] != 0,
                    self.candidates.I[w, self.candidates.I[w, Field.dat_group] + v],
                    v,
                ),
            ]
        else:
            self.body.factor[w, v - n] = self.iteration.Next[w, v]

    @variants((False,), (True,), bind=True, selected=True)
    def publish(self, analytic=False):
        with T.Kernel(T.ceildiv(self._extent, 128), self._worlds, threads=128) as (
            block,
            w,
        ):
            v = block * 128 + T.get_thread_binding()
            if v < self._extent:
                self.publish_factors(w, v)

    @partialmethod
    @T.macro
    def initialize_vertex(self, w, v):
        if v < self._extent:
            self.iteration.Previous[w, v], self.iteration.Next[w, v], self.iteration.Caps[w, v] = 0, 1, 1
        if v < 2:
            self.integration.status[w, v] = 0
            self.search_data.Sizes[w, v] = 0
        if v == 0:
            self.integration.integers[w, Field.candidate_count] = 0
            self.integration.integers[w, Field.contact_count] = 0
            self.candidates.ActiveCount[w] = 0

    @variants((), bind=True, selected=True)
    def header(self):
        with T.Kernel(self._worlds) as w:
            self.candidates.I[w, Field.candidate_count] = T.min(
                self.integration.status[w, 0], self.search_data.capacity
            )

    @variants((), bind=True, selected=True)
    def initialize_dat(self):
        with T.Kernel(T.ceildiv(self._extent, 128), self._worlds, threads=128) as (
            _block,
            w,
        ):
            v = _block * 128 + T.get_thread_binding()
            self.initialize_vertex(w, v)


worlds, extent = DATIterationData._worlds, DATIterationData._extent
capacity, ni, nf = T.dynamic("capacity ni nf")


class DATRefinementAlgo(DATAcceptanceAlgo, DATRefinementData):
    """Own DAT refinement state and its device kernels."""

    _aot_variant_state = True
    _cap, _cache_cap, _dat_cap, _curve_worlds, _curve_channels = T.dynamic(
        "cap cache_cap dat_cap curve_worlds curve_channels"
    )
    body: RigidBodyStateData
    jobs: Var | int
    predict = 0

    def __init__(self, contact=None, *, first=None):
        super().__init__(None, native_acceptance=False)
        self.candidates = ContactCandidatesData.__new__(ContactCandidatesData)
        from vertex_lab.solver.data import IntegrationData

        vertices = T.dynamic("vertices")
        self.candidates.I = T.Tensor((worlds, ni), "int32")
        self.integration = IntegrationData.native(
            worlds,
            vertices,
            nf,
            scalars=True,
            positions=True,
            factors=True,
            status=True,
        )
        self.candidates.Active = T.Tensor((worlds, capacity), "int32")
        self.candidates.ActiveCount = T.Tensor((worlds,), "int32")
        self.candidates.Coefficients = T.Tensor((worlds, capacity, 8), "float32")
        self.jobs = Var("jobs", "int32")

        self.allocate_refinement_storage(T.Tensor)

    @variants((), bind=True)
    def initialize_refinement(self):

        with T.Kernel(
            T.ceildiv(self.iteration.Next.shape[1], 128), self.iteration.Next.shape[0], threads=128
        ) as (block, w):
            i = block * 128 + T.get_thread_binding()
            if i < self.iteration.Next.shape[1]:
                self.Counts[w, i], self.Cursor[w, i], self.Dirty[w, i] = (0, 0, 0)
            if i == 0:
                self.candidates.I[w, Field.candidate_count] = T.min(
                    self.integration.status[w, 0], self.candidates.Active.shape[1]
                )
                self.Offsets[w, 0] = 0

    @variants((), bind=True)
    def index(self):

        with T.Kernel(self.jobs, self.iteration.Next.shape[0], threads=128) as (block, w):
            integers = view(
                self.candidates.I,
                (self.candidates.I.shape[1],),
                offset=w * self.candidates.I.shape[1],
            )
            for step in T.serial(
                T.ceildiv(self.candidates.ActiveCount[w], self.jobs * 128)
            ):
                row = (step * self.jobs + block) * 128 + T.get_thread_binding()
                if row < self.candidates.ActiveCount[w]:
                    e = self.candidates.Active[w, row]
                    enabled = T.alloc_var("bool", init=True)
                    ids = T.alloc_local((4,), "int32")
                    for h in T.unroll(4):
                        owner = T.alloc_local((1,), "int32")
                        self.unknown(
                            w,
                            integers[integers[Field.dat_candidates] + 5 * e + 1 + h],
                            owner,
                        )
                        ids[h] = owner[0]
                        if (
                            integers[Field.rigid_dat_disabled] != 0
                            and ids[h] >= integers[Field.vertex_count]
                        ):
                            enabled = False
                    self.Kind[w, row] = T.if_then_else(
                        enabled, integers[integers[Field.dat_candidates] + 5 * e], -1
                    )
                    for h in T.unroll(4):
                        self.Owners[w, row, h] = ids[h]
                        if enabled and self.candidates.Coefficients[w, e, 4 + h] < 0:
                            T.atomic_add(self.Counts[w, ids[h]], 1)
                    for h in T.unroll(8):
                        self.Values[w, row, h] = self.candidates.Coefficients[w, e, h]

    @variants((), policy="grouped_jit", bind=True)
    def prefix(self):

        with T.Kernel(self.iteration.Next.shape[0], threads=128) as w:
            values = T.alloc_shared((128,), "int32")
            carry = T.alloc_shared((1,), "int32")
            for once in T.Parallel(1):
                carry[0] = 0
            T.sync_threads()
            for chunk in T.serial(T.ceildiv(self.iteration.Next.shape[1], 128)):
                for lane in T.Parallel(128):
                    i = chunk * 128 + lane
                    values[lane] = 0
                    if i < self.iteration.Next.shape[1]:
                        values[lane] = self.Counts[w, i]
                T.sync_threads()
                T.cumsum(values, values)
                T.sync_threads()
                for lane in T.Parallel(128):
                    i = chunk * 128 + lane
                    if i < self.iteration.Next.shape[1]:
                        self.Offsets[w, i + 1] = carry[0] + values[lane]
                T.sync_threads()
                for once in T.Parallel(1):
                    carry[0] += values[127]
                T.sync_threads()

    @variants((True,), (False,), policy="grouped_jit", bind=True)
    def bounds(self, first):

        with T.Kernel(self.jobs, self.iteration.Next.shape[0], threads=128) as (block, w):
            for step in T.serial(
                T.ceildiv(self.candidates.ActiveCount[w], self.jobs * 128)
            ):
                row = (step * self.jobs + block) * 128 + T.get_thread_binding()
                if row < self.candidates.ActiveCount[w] and self.Kind[w, row] >= 0:
                    ids = T.alloc_local((4,), "int32")
                    c, gaps = local_arrays(2, (4,))
                    dirty = T.alloc_var("bool", init=first)
                    for h in T.unroll(4):
                        ids[h] = self.Owners[w, row, h]
                        c[h] = self.Values[w, row, 4 + h]
                        if not first:
                            if (
                                c[h] > 0
                                and self.iteration.Next[w, ids[h]] != self.iteration.Previous[w, ids[h]]
                            ):
                                dirty = True
                    if dirty:
                        for h in T.unroll(4):
                            gaps[h] = self.Values[w, row, h]
                        bounds = T.alloc_local((4,), "float32")
                        self.pair_bounds(
                            w,
                            DATPairData(self.Kind[w, row], c, gaps, ids),
                            bounds,
                            updated=True,
                        )
                        for h in T.unroll(4):
                            if c[h] < 0:
                                changed = T.alloc_var("bool", init=first)
                                if not first:
                                    changed = bounds[h] != self.Bounds[w, row, h]
                                if changed:
                                    self.Bounds[w, row, h] = bounds[h]
                                    T.atomic_or(self.Dirty[w, ids[h]], 1)
                                if first:
                                    slot = T.atomic_add(
                                        self.Cursor[w, ids[h]], 1, return_prev=True
                                    )
                                    self.Entries[w, self.Offsets[w, ids[h]] + slot] = (
                                        4 * row + h
                                    )

    @variants((), policy="grouped_jit", bind=True)
    def gather(self):

        with T.Kernel(
            T.ceildiv(self.iteration.Next.shape[1], 4), self.iteration.Next.shape[0], threads=128
        ) as (block, w):
            minimum = T.alloc_fragment((4, 32), "float32")
            result = T.alloc_fragment((4,), "float32")
            for warp, lane in T.Parallel(4, 32):
                owner = block * 4 + warp
                minimum[warp, lane] = 1
                if owner < self.iteration.Next.shape[1] and self.Dirty[w, owner] != 0:
                    minimum[warp, lane] = self.iteration.Caps[w, owner]
                    for step in T.serial(T.ceildiv(self.Counts[w, owner], 32)):
                        i = step * 32 + lane
                        if i < self.Counts[w, owner]:
                            entry = self.Entries[w, self.Offsets[w, owner] + i]
                            minimum[warp, lane] = T.min(
                                minimum[warp, lane],
                                self.Bounds[w, entry // 4, entry % 4],
                            )
            T.reduce_min(minimum, result, dim=1)
            for warp in T.Parallel(4):
                owner = block * 4 + warp
                if owner < self.iteration.Next.shape[1]:
                    self.iteration.Previous[w, owner] = self.iteration.Next[w, owner]
                    if self.Dirty[w, owner] != 0:
                        self.iteration.Next[w, owner] = result[warp]
                    self.Dirty[w, owner] = 0


class DATCandidateDetectionAlgo(DATAcceptanceAlgo, PrimitiveGeometryAlgo):
    """Fused candidate geometry and first DAT acceptance over existing buffers."""

    history: ContactHistoryData
    plane_data: PlaneStateData
    plane_count: int | Var
    local_n: int | Var
    local_capacity: int | Var
    assembly_data: AssemblyData
    _aot_variant_state = True
    _cap, _cache_cap, _dat_cap, _curve_worlds, _curve_channels = (
        DATRefinementAlgo._cap,
        DATRefinementAlgo._cache_cap,
        DATRefinementAlgo._dat_cap,
        DATRefinementAlgo._curve_worlds,
        DATRefinementAlgo._curve_channels,
    )
    predict = 0

    def __init__(
        self,
        search_data=None,
        *,
        kind=None,
        analytic=False,
        threads=None,
        empty_mesh=False,
    ):
        if kind is None:
            super().__init__(
                None,
                native_acceptance=True,
                analytic=analytic,
                threads=threads,
                empty_mesh=empty_mesh,
            )
            from vertex_lab.assembly.data import PlaneStateData
            from vertex_lab.contact.data import ContactHistoryData
            from vertex_lab.solver.data import AssemblyData

            self.history = ContactHistoryData.__new__(ContactHistoryData)
            self.history.control = T.Tensor((self._worlds, 4), "int32")
            self.plane_data = PlaneStateData(
                table=T.Tensor((self._worlds, self._plane_storage, 22), "float32"),
                counts=T.Tensor((self._worlds,), "int32"),
            )
            self.plane_count = Var("planes", "int32")
            vertices = T.dynamic("vertices")
            self.local_n, self.local_capacity = Var("n", "int32"), Var("cap", "int32")
            self.assembly_data = AssemblyData(
                contact_ends=T.Tensor((self._worlds, vertices), "int32")
            )
            return
        super().__init__(None, native_acceptance=False)
        self.candidates = ContactCandidatesData.__new__(ContactCandidatesData)
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.contact.data import SearchData
        from vertex_lab.solver.data import IntegrationData

        self.body = RigidBodyStateData.native(
            anchor=(self._worlds, self._body_storage, self._shape_pose_width_0),
            curve=(self._curve_worlds, self._curve_n, self._curve_channels),
            motion=(
                self._worlds,
                self._body_storage,
                self._shape_motion_width_0,
            ),
        )
        self.integration = IntegrationData.native(
            self._worlds,
            self._n,
            self._nf,
            positions=True,
            scalars=True,
            displacement=True,
            factors=True,
            status=True,
        )
        self.integration.settings = T.Tensor((self._worlds, 14), "float32")
        self.integration.keys = T.Tensor((self._worlds, self._cap, 2), "int32")
        self.search_data = SearchData()
        self.search_data.Queue = T.Tensor((self._worlds, self._cache_cap, 2), "int32")
        self.search_data.Sizes = T.Tensor((self._worlds, 2), "int32")
        self.search_data.search_motion = T.Tensor((self._worlds, self._n), "float32")
        self.candidates.I = T.Tensor((self._worlds, self._ni), "int32")
        self.predict = Var("predict", "int32")
        self.candidates.Geometry = T.Tensor(
            (self._worlds, self._dat_cap, 10), "float32"
        )
        self.candidates.Coefficients = T.Tensor(
            (self._worlds, self._dat_cap, 8), "float32"
        )
        self.candidates.Active = T.Tensor((self._worlds, self._dat_cap), "int32")
        self.candidates.ActiveCount = T.Tensor((self._worlds,), "int32")

    @variants((), bind=True, selected=True)
    def empty_refresh(self):
        layout = view(self.integration.integers, (self._ni,), dtype="int32")
        with T.Kernel(T.ceildiv(self.local_n + 1, 128), self._worlds, threads=128) as (
            block,
            w,
        ):
            for lane in T.Parallel(128):
                v = block * 128 + lane
                if v < self.local_n:
                    self.assembly_data.contact_ends[w, v] = self.integration.integers[
                        w, layout[Field.contact_offsets] + v
                    ]
                if v == self.local_n:
                    self.integration.integers[
                        w, layout[Field.contact_offsets] + self.local_n
                    ] = 0
                if v == 0:
                    self.integration.integers[w, Field.candidate_count] = 0
                    self.integration.integers[w, Field.contact_count] = 0
                    self.integration.integers[w, Field.dat_vertex_count] = 0
                    self.integration.status[w, 0] = 0
                    self.integration.status[w, 1] = 0
                    if self.plane_data.counts[w] > self.local_capacity:
                        T.atomic_or(self.integration.status[w, 2], 1)
                    if self.history.control[w, 0] < 2147483647:
                        self.history.control[w, 0] += 1
                    else:
                        T.atomic_or(self.integration.status[w, 2], 2)
                    self.history.control[w, 1] = 0
                    self.history.control[w, 2] = 0
                    self.history.control[w, 3] = 0

    @partialmethod
    @T.macro
    def plane_accept_point(self, w, v, analytic):
        n = self._n
        bodies = self._extent - n
        I, F, D, Curve, Table = (
            self.candidates.I,
            self.integration.scalars,
            self.integration.displacement,
            self.body.curve,
            self.plane_data.table,
        )
        Caps, Next, planes = self.iteration.Caps, self.iteration.Next, self.plane_count
        Pose = self.body.anchor if analytic else None
        Motion = self.body.motion if analytic else None
        integers = view(I, (I.shape[1],), offset=w * I.shape[1], dtype="int32")
        scalars = view(F, (F.shape[1],), offset=w * F.shape[1], dtype="float32")

        if (
            v < n
            and (
                integers[Field.rigid_dat_disabled] == 0
                or bodies == 0
                or v < integers[Field.soft_vertex_count]
            )
            and (
                integers[Field.collision_vertex_mask] == 0
                or integers[integers[Field.collision_vertex_mask] + v] != 0
            )
        ):
            index = T.alloc_var("int32", init=v)
            if integers[Field.dat_group] != 0:
                index = integers[integers[Field.dat_group] + v]
            rigid = T.alloc_var("bool", init=False)
            if bodies > 0:
                owner = integers[integers[Field.vertex_body] + v]
                if owner >= 0:
                    index = n + owner
                    rigid = True
            cap = T.alloc_var("float32", init=1)
            for plane in T.serial(planes):
                shape = T.alloc_var("int32", init=-1)
                if Pose is not None:
                    shape = vertex_shape(integers, v)
                t = T.alloc_local((1,), "float32")
                if Pose is not None and shape >= 0:
                    meta = integers[Field.shape_geometry]
                    shape_state = ShapeStateData.from_packed(
                        integers,
                        scalars,
                        meta,
                        Pose,
                        motion=Motion,
                        shapes=True,
                        data=True,
                        vertices=True,
                        radii=True,
                    )
                    normal, negative, origin, point = local_arrays(4, (3,), "float32")
                    coefficient = T.alloc_local((1,), "float32")
                    for k in T.unroll(3):
                        normal[k] = Table[w, plane, k]
                        negative[k] = -normal[k]
                        origin[k] = 0
                    rigid_support(shape_state, w, shape, negative, origin, point)
                    shape_direction(shape_state, w, shape, normal, coefficient)
                    gap = T.alloc_var("float32", init=-T.float32(Table[w, plane, 7]) - scalars[integers[Field.collision_thickness] + v])
                    scale = T.alloc_var(
                        "float32", init=scalars[integers[Field.length_scale]]
                    )
                    for k in T.unroll(3):
                        gap = T.ieee_fmaf(
                            normal[k], point[k], gap, rounding_mode="rd"
                        )
                        scale = T.max(scale, T.abs(T.float32(point[k])))
                    curve_fraction(
                        -coefficient[0],
                        0.0,
                        T.max(
                            0.0, T.ieee_fmaf(-8e-7, scale, gap, rounding_mode="rd")
                        ),
                        scalars[integers[Field.dat_gamma]],
                        t,
                    )
                else:
                    budget = T.alloc_var("float32", init=-T.float32(Table[w, plane, 7]) - scalars[integers[Field.collision_thickness] + v])
                    closing = T.alloc_var("float32", init=0)
                    curvature = T.alloc_var("float32", init=0)
                    if bodies > 0:
                        if rigid:
                            curvature = Curve[w, v, 3]
                    for k in T.unroll(3):
                        budget = T.ieee_fmaf(
                            Table[w, plane, k],
                            scalars[integers[Field.reference] + 3 * v + k],
                            budget,
                            rounding_mode="rd",
                        )
                        velocity = T.alloc_var("float32", init=D[w, v, k])
                        if bodies > 0:
                            if rigid:
                                velocity = Curve[w, v, k]
                        closing = T.ieee_fmaf(
                            -Table[w, plane, k], velocity, closing, rounding_mode="ru"
                        )
                    curve_fraction(
                        T.float32(closing),
                        curvature,
                        T.float32(budget),
                        scalars[integers[Field.dat_gamma]],
                        t,
                    )
                cap = T.min(cap, t[0])
            T.atomic_min(Caps[w, index], cap)
            T.atomic_min(Next[w, index], cap)

    @variants((False,), (True,), bind=True, selected=True)
    def planes(self, analytic=False):
        with T.Kernel(T.ceildiv(self._extent, 128), self._worlds, threads=128) as (
            block,
            w,
        ):
            v = block * 128 + T.get_thread_binding()
            if v < self._extent:
                self.plane_accept_point(w, v, analytic)

    @variants(
        *(
            (threads, empty_mesh, analytic)
            for threads, empty_mesh, analytic in product(
                (32, 64, 128, 256, 512, 1024), (False, True), (False, True)
            )
        ),
        bind=True,
        selected=True,
    )
    def prepare(self, threads, empty_mesh=False, analytic=False):
        with T.Kernel(self._worlds, threads=threads) as w:
            v = T.get_thread_binding()
            self.initialize_vertex(w, v)
            T.sync_threads()
            if v < self._n:
                self.plane_accept_point(w, v, analytic)

            if empty_mesh:
                T.sync_threads()
                if v < self._extent:
                    self.publish_factors(w, v)
                if v == 0:
                    (self.candidates.I)[w, Field.candidate_count] = 0

    @variants((0, False), (1, False), (0, True), (1, True), bind=True, selected=True)
    def scan_geometry(self, kind, analytic=False):
        worlds = self.search_data.Sizes.shape[0]
        cap, cache_cap = self.integration.keys.shape[1], self.search_data.Queue.shape[1]
        tile = 32
        jobs = T.min(T.ceildiv(cap, tile), T.max(1, 512 // worlds))
        with T.Kernel(jobs, worlds, threads=32) as (bx, world):
            total = T.alloc_var("int32", init=self.search_data.Sizes[world, kind])
            for step in T.serial(T.ceildiv(total, jobs * tile)):
                for j in T.Parallel(tile):
                    slot = (step * jobs + bx) * tile + j
                    if slot < total:
                        source = slot if kind == 0 else cache_cap - 1 - slot
                        self.emit_pair(
                            world,
                            kind,
                            self.search_data.Queue[world, source, 0],
                            self.search_data.Queue[world, source, 1],
                            analytic,
                        )

    @partialmethod
    @T.macro
    def accept(self, world, pair, changed):
        w = world
        I = leading_slice(self.candidates.I, w)
        owners = pair.owners
        enabled = T.alloc_var("bool", init=True)
        if I[Field.rigid_dat_disabled] != 0:
            for h in T.unroll(4):
                if owners[h] >= I[Field.vertex_count]:
                    enabled = False
        changed[0] = False
        if enabled:
            bounds = T.alloc_local((4,), "float32")
            self.pair_bounds(w, pair, bounds)
            for h in T.unroll(4):
                if bounds[h] < 1.0:
                    changed[0] = True
                    T.atomic_min(self.iteration.Next[w, owners[h]], bounds[h])

    @partialmethod
    @T.macro
    def direction(self, world, pair):
        w = world
        n = self.integration.displacement.shape[1]
        bodies = self.iteration.Previous.shape[1] - n
        kind, ids, owners = pair.kind, pair.ids, pair.owners
        normal, c = pair.normal, pair.coefficients
        D, Curve = self.integration.displacement, self.body.curve
        for h in T.unroll(4):
            sign = T.if_then_else(T.if_then_else(kind == 0, h == 0, h < 2), 1.0, -1.0)
            value = T.alloc_var("float32", init=0)
            for k in T.unroll(3):
                velocity = T.alloc_var("float32", init=D[w, ids[h], k])
                if bodies > 0 and owners[h] >= n:
                    velocity = Curve[w, ids[h], k]
                value = T.ieee_fmaf(
                    sign * normal[k], velocity, value, rounding_mode="rd"
                )
            if bodies > 0 and owners[h] >= n and Curve[w, ids[h], 3] > 0:
                squared = T.alloc_var("float32", init=0)
                for k in T.unroll(3):
                    squared = T.ieee_fmaf(
                        normal[k], normal[k], squared, rounding_mode="ru"
                    )
                norm = T.ieee_fsqrt(squared, rounding_mode="ru")
                remainder = T.ieee_mul(
                    0.5 * norm, Curve[w, ids[h], 3], rounding_mode="ru"
                )
                value = T.ieee_sub(value, remainder, rounding_mode="rd")
            c[h] = value

    @partialmethod
    @T.macro
    def prepare_geometry(self, world, pair, e):
        w = world
        I = leading_slice(self.candidates.I, w)
        F = leading_slice(self.integration.scalars, w)
        Geometry = self.candidates.Geometry
        n = self.integration.displacement.shape[1]
        kind, ids = pair.kind, pair.ids
        normal, c, gaps = pair.normal, pair.coefficients, pair.gaps
        self.direction(world, pair)
        unrestricted = T.alloc_var(
            "bool",
            init=(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
            >= 0.5,
        )
        for k in T.unroll(3):
            unrestricted = unrestricted and T.isfinite(normal[k])
        for h in T.unroll(4):
            a = T.if_then_else(kind == 0, 0, h // 2)
            b = T.if_then_else(kind == 0, T.min(h + 1, 3), 2 + h % 2)
            gaps[h] = -F[I[Field.collision_thickness] + ids[a]] - F[I[Field.collision_thickness] + ids[b]]
            publication_scale = T.alloc_var("float32", init=F[I[Field.length_scale]])
            for k in T.unroll(3):
                publication_scale = T.max(
                    publication_scale,
                    T.max(
                        T.abs(F[I[Field.reference] + 3 * ids[a] + k]),
                        T.abs(F[I[Field.reference] + 3 * ids[b] + k]),
                    ),
                )
                gaps[h] = T.ieee_fmaf(
                    normal[k],
                    F[I[Field.reference] + 3 * ids[a] + k],
                    gaps[h],
                    rounding_mode="rd",
                )
                gaps[h] = T.ieee_fmaf(
                    -normal[k],
                    F[I[Field.reference] + 3 * ids[b] + k],
                    gaps[h],
                    rounding_mode="rd",
                )
                # Preserve a positive separation through FP32 anchor publication.
            if (
                T.ieee_mul(gaps[h], 1.0 - F[I[Field.dat_gamma]], rounding_mode="rd")
                < 8e-7 * publication_scale
            ):
                gaps[h] = T.ieee_sub(
                    gaps[h], 8e-7 * publication_scale, rounding_mode="rd"
                )
            closing = T.ieee_add(
                T.max(-c[a], 0.0), T.max(-c[b], 0.0), rounding_mode="ru"
            )
            budget = T.ieee_mul(F[I[Field.dat_gamma]], gaps[h], rounding_mode="rd")
            unrestricted = (
                unrestricted
                and gaps[h] >= 0
                and budget >= closing
                and T.isfinite(gaps[h])
                and T.isfinite(c[h])
            )
        if not unrestricted:
            projected, scales = local_arrays(2, (4,))
            repair = T.alloc_var(
                "bool",
                init=(
                    normal[0] * normal[0]
                    + normal[1] * normal[1]
                    + normal[2] * normal[2]
                )
                < 0.5,
            )
            for h in T.unroll(4):
                a = T.if_then_else(kind == 0, 0, h // 2)
                b = T.if_then_else(kind == 0, T.min(h + 1, 3), 2 + h % 2)
                projected[h] = -F[I[Field.collision_thickness] + ids[a]] - F[I[Field.collision_thickness] + ids[b]]
                scales[h] = T.float32(F[I[Field.length_scale]])
                for k in T.unroll(3):
                    ra = T.float32(F[I[Field.reference] + 3 * ids[a] + k])
                    rb = T.float32(F[I[Field.reference] + 3 * ids[b] + k])
                    projected[h] = T.ieee_fmaf(
                        normal[k], ra, projected[h], rounding_mode="rd"
                    )
                    projected[h] = T.ieee_fmaf(
                        -normal[k], rb, projected[h], rounding_mode="rd"
                    )
                    scales[h] = T.max(scales[h], T.max(T.abs(ra), T.abs(rb)))
                if projected[h] < 0:
                    repair = True
            if repair:
                p0, p1, p2, p3, nearest, sep = local_arrays(6, (3,), "float32")
                st = T.alloc_local((2,), "float32")
                bary = T.alloc_local((3,), "float32")
                u, v, offset = local_arrays(3, (3,), "float32")
                for k in T.unroll(3):
                    origin = T.float32(F[I[Field.reference] + 3 * ids[0] + k])
                    p0[k] = 0
                    p1[k] = T.float32(F[I[Field.reference] + 3 * ids[1] + k]) - origin
                    p2[k] = T.float32(F[I[Field.reference] + 3 * ids[2] + k]) - origin
                    p3[k] = T.float32(F[I[Field.reference] + 3 * ids[3] + k]) - origin
                if kind == 0:
                    closest_triangle(p1, p2, p3, p0, nearest, "float32", bary)
                    for k in T.unroll(3):
                        sep[k] = -nearest[k]
                    if bary[0] > 0 and bary[1] > 0 and bary[2] > 0:
                        for k in T.unroll(3):
                            u[k], v[k], offset[k] = p2[k] - p1[k], p3[k] - p1[k], -p1[k]
                        interior_separation(u, v, offset, sep)
                    elif bary[0] > 0 and bary[2] > 0:
                        for k in T.unroll(3):
                            u[k], offset[k] = p3[k] - p1[k], -p1[k]
                        edge_separation(u, offset, sep)
                    elif bary[0] > 0 and bary[1] > 0:
                        for k in T.unroll(3):
                            u[k], offset[k] = p2[k] - p1[k], -p1[k]
                        edge_separation(u, offset, sep)
                    elif bary[1] > 0 and bary[2] > 0:
                        for k in T.unroll(3):
                            u[k], offset[k] = p3[k] - p2[k], -p2[k]
                        edge_separation(u, offset, sep)
                else:
                    edge_st(
                        p0,
                        p1,
                        p2,
                        p3,
                        st,
                        1e-24 * F[I[Field.length_scale]] * F[I[Field.length_scale]],
                        "float32",
                    )
                    for k in T.unroll(3):
                        nearest[k] = p2[k] + st[1] * (p3[k] - p2[k])
                        sep[k] = st[0] * p1[k] - nearest[k]
                    if st[0] > 0 and st[0] < 1 and st[1] > 0 and st[1] < 1:
                        for k in T.unroll(3):
                            u[k], v[k], offset[k] = p1[k], p3[k] - p2[k], -p2[k]
                        interior_separation(u, v, offset, sep)
                    elif st[0] > 0 and st[0] < 1:
                        for k in T.unroll(3):
                            u[k] = p1[k]
                            offset[k] = -T.if_then_else(st[1] == 0, p2[k], p3[k])
                        edge_separation(u, offset, sep)
                    elif st[1] > 0 and st[1] < 1:
                        for k in T.unroll(3):
                            u[k] = p3[k] - p2[k]
                            offset[k] = T.if_then_else(st[0] == 0, p0[k], p1[k]) - p2[k]
                        edge_separation(u, offset, sep)
                length = T.sqrt(sep[0] * sep[0] + sep[1] * sep[1] + sep[2] * sep[2])
                valid_length = T.alloc_var("bool", init=length >= 1e-14 * F[I[Field.length_scale]])
                for k in T.unroll(3):
                    normal[k] = T.float32(sep[k] / T.max(length, 1e-30))
                if kind == 0:
                    invalid = T.alloc_var("bool", init=not valid_length)
                    for h in T.unroll(3):
                        projection = T.alloc_var("float32", init=0)
                        for k in T.unroll(3):
                            ra = F[I[Field.reference] + 3 * ids[0] + k]
                            rb = F[I[Field.reference] + 3 * ids[h + 1] + k]
                            projection = T.ieee_fmaf(
                                normal[k], ra, projection, rounding_mode="rd"
                            )
                            projection = T.ieee_fmaf(
                                -normal[k], rb, projection, rounding_mode="rd"
                            )
                        invalid = invalid or projection < -8e-7 * scales[h]
                    if invalid:
                        face = T.alloc_local((3,), "float32")
                        for k in T.unroll(3):
                            u[k] = p2[k] - p1[k]
                            v[k] = p3[k] - p1[k]
                        for k in T.unroll(3):
                            face[k] = (
                                u[(k + 1) % 3] * v[(k + 2) % 3]
                                - u[(k + 2) % 3] * v[(k + 1) % 3]
                            )
                        face_length = T.sqrt(
                            face[0] * face[0]
                            + face[1] * face[1]
                            + face[2] * face[2]
                        )
                        side_value = -(
                            face[0] * p1[0] + face[1] * p1[1] + face[2] * p1[2]
                        )
                        if (
                            face_length
                            > 1e-14 * F[I[Field.length_scale]] * F[I[Field.length_scale]]
                            and T.abs(side_value) > 0
                        ):
                            valid_length = True
                            for k in T.unroll(3):
                                normal[k] = (
                                    T.if_then_else(side_value >= 0, face[k], -face[k])
                                    / face_length
                                )
                if kind == 1:
                    invalid = T.alloc_var("bool", init=not valid_length)
                    for h in T.unroll(4):
                        value = T.alloc_var("float32", init=0)
                        for k in T.unroll(3):
                            ra = F[I[Field.reference] + 3 * ids[h // 2] + k]
                            rb = F[I[Field.reference] + 3 * ids[2 + h % 2] + k]
                            value = T.ieee_fmaf(normal[k], ra, value, rounding_mode="rd")
                            value = T.ieee_fmaf(-normal[k], rb, value, rounding_mode="rd")
                        invalid = invalid or value < -8e-7 * scales[h]
                    if invalid:
                        points = T.alloc_local((4, 3), "float32")
                        candidate = T.alloc_local((3,), "float32")
                        valid = T.alloc_local((1,), "bool")
                        for h in T.unroll(4):
                            for k in T.unroll(3):
                                points[h, k] = F[I[Field.reference] + 3 * ids[h] + k]
                        separating_edge_normal(points, candidate, valid)
                        if valid[0]:
                            valid_length = True
                            for k in T.unroll(3):
                                normal[k] = candidate[k]
                for k in T.unroll(3):
                    Geometry[w, e, k] = normal[k]
                    Geometry[w, e, 3 + k] = T.float32(
                        nearest[k] + T.float32(F[I[Field.reference] + 3 * ids[0] + k])
                    )
                    Geometry[w, e, 6 + k] = T.float32(sep[k])
                if not valid_length:
                    T.atomic_or(self.integration.status[w, 2], 32)
            for k in T.unroll(3):
                if not T.isfinite(normal[k]):
                    T.atomic_or(self.integration.status[w, 2], 32)
            self.direction(world, pair)
            for h in T.unroll(4):
                a = T.if_then_else(kind == 0, 0, h // 2)
                b = T.if_then_else(kind == 0, T.min(h + 1, 3), 2 + h % 2)
                value = T.alloc_var("float32", init=projected[h])
                if repair:
                    value = -F[I[Field.collision_thickness] + ids[a]] - F[I[Field.collision_thickness] + ids[b]]
                    for k in T.unroll(3):
                        ra = T.float32(F[I[Field.reference] + 3 * ids[a] + k])
                        rb = T.float32(F[I[Field.reference] + 3 * ids[b] + k])
                        value = T.ieee_fmaf(normal[k], ra, value, rounding_mode="rd")
                        value = T.ieee_fmaf(-normal[k], rb, value, rounding_mode="rd")
                if value < -8e-7 * scales[h]:
                    T.atomic_or(self.integration.status[w, 2], 32)
                if value * (1.0 - T.float32(F[I[Field.dat_gamma]])) < 8e-7 * scales[h]:
                    value = T.max(T.float32(0), value - 8e-7 * scales[h])
                gaps[h] = T.float32(value)

        for h in T.unroll(4):
            self.candidates.Coefficients[w, e, h] = gaps[h]
            self.candidates.Coefficients[w, e, 4 + h] = c[h]

    @partialmethod
    @T.macro
    def reference(self, world, e, geometry):
        I = leading_slice(self.candidates.I, world)
        F = leading_slice(self.integration.scalars, world)
        r = T.alloc_local((4, 3), "float32")
        a, b, c, d, close, c1, c2, sep, normal, base = local_arrays(10, (3,), "float32")
        st = T.alloc_local((2,), "float32")
        for j in T.unroll(4):
            v = I[I[Field.dat_candidates] + 5 * e + j + 1]
            for k in T.unroll(3):
                r[j, k] = F[I[Field.reference] + 3 * v + k]
        for k in T.unroll(3):
            a[k], b[k], c[k], d[k] = r[0, k], r[1, k], r[2, k], r[3, k]
        if I[I[Field.dat_candidates] + 5 * e] == 0:
            closest_triangle(b, c, d, a, close)
            for k in T.unroll(3):
                sep[k] = r[0, k] - close[k]
            if norm(sep) < 1e-12:
                for k in T.unroll(3):
                    normal[k] = 0.0
                    base[k] = r[0, k]
            else:
                unit(sep, normal)
                for k in T.unroll(3):
                    base[k] = close[k]
        else:
            edge_st(a, b, c, d, st, epsilon=1e-6)
            for k in T.unroll(3):
                c1[k] = r[0, k] + (r[1, k] - r[0, k]) * st[0]
                c2[k] = r[2, k] + (r[3, k] - r[2, k]) * st[1]
                sep[k] = c1[k] - c2[k]
            if norm(sep) < 1e-12:
                robust_normal(a, b, c, d, normal)
                for k in T.unroll(3):
                    base[k] = c1[k] * 0.5 + c2[k] * 0.5
            else:
                unit(sep, normal)
                for k in T.unroll(3):
                    base[k] = c2[k]
        for k in T.unroll(3):
            geometry[k] = normal[k]
            geometry[k + 3] = base[k]
            geometry[k + 6] = sep[k]
        geometry[9] = T.float32(norm(sep) < 1e-12)

    @partialmethod
    @T.macro
    def body_reference(self, world, e, geometry):
        I = leading_slice(self.candidates.I, world)
        F = leading_slice(self.integration.scalars, world)
        points = T.alloc_local((4, 3), "float32")
        a, b, c, d, first, second, sep = local_arrays(7)
        st = T.alloc_local((2,), "float32")
        origin = T.alloc_local((3,), "float32")
        for k in T.unroll(3):
            origin[k] = F[
                I[Field.reference] + 3 * I[I[Field.dat_candidates] + 5 * e + 1] + k
            ]
        for h in T.unroll(4):
            vertex = I[I[Field.dat_candidates] + 5 * e + h + 1]
            for k in T.unroll(3):
                points[h, k] = F[I[Field.reference] + 3 * vertex + k] - origin[k]
        for k in T.unroll(3):
            a[k], b[k], c[k], d[k] = (
                points[0, k],
                points[1, k],
                points[2, k],
                points[3, k],
            )
        if I[I[Field.dat_candidates] + 5 * e] == 0:
            closest_triangle(b, c, d, a, second, dtype="float32")
            for k in T.unroll(3):
                first[k] = a[k]
        else:
            edge_st(a, b, c, d, st, epsilon=0.0, dtype="float32")
            for k in T.unroll(3):
                first[k] = a[k] + st[0] * (b[k] - a[k])
                second[k] = c[k] + st[1] * (d[k] - c[k])
        for k in T.unroll(3):
            sep[k] = first[k] - second[k]
        length = T.sqrt(dot(sep, sep))
        inverse_length = T.alloc_var(
            "float32", init=T.float32(1.0) / T.max(length, T.float32(1e-30))
        )
        for k in T.unroll(3):
            geometry[k] = T.float32(sep[k] * inverse_length)
            geometry[k + 3] = second[k] + origin[k]
            geometry[k + 6] = T.float32(sep[k])
        geometry[9] = T.float32(length < 1e-12)

    @partialmethod
    @T.macro
    def emit_pair(self, world, kind, left, right, analytic):
        """Queue filtering already checked rest distance; only current geometry lives here."""
        I = leading_slice(self.candidates.I, world)
        F = leading_slice(self.integration.scalars, world)
        bodies = self.iteration.Previous.shape[1] - self.integration.displacement.shape[1]
        count = leading_slice(self.integration.status, world)
        shape = T.alloc_var("bool", init=False)
        if analytic and kind == 0:
            sa = vertex_shape(I, left)
            sb = vertex_shape(I, I[I[Field.surface_tri_indices] + 3 * right])
            shape = sa >= 0 or sb >= 0
        if analytic and shape:
            self.emit_primitive(world, left, right)
        else:
            cap = self.candidates.Geometry.shape[1]
            ids = T.alloc_local((4,), "int32")
            x, lo, hi = local_arrays(3, (4, 3), "float32")
            radius = T.alloc_local((1,), "float32")
            local_pair_radius(
                kind,
                left,
                right,
                I,
                self.search_data.search_motion,
                world,
                self.integration.settings[world, 1],
                radius,
            )
            ownership = T.alloc_local((2,), "int32")
            valid = T.alloc_var(
                "int32",
                init=self.prepare_mesh(
                    world,
                    kind,
                    left,
                    right,
                    ids,
                    x,
                    lo,
                    hi,
                    ownership,
                ),
            )
            for k in T.unroll(3):
                gap = T.alloc_var("float32", init=0.0)
                if kind == 0:
                    gap = T.max(
                        lo[0, k] - T.max(hi[1, k], T.max(hi[2, k], hi[3, k])),
                        T.min(lo[1, k], T.min(lo[2, k], lo[3, k])) - hi[0, k],
                    )
                else:
                    gap = T.max(
                        T.min(lo[0, k], lo[1, k]) - T.max(hi[2, k], hi[3, k]),
                        T.min(lo[2, k], lo[3, k]) - T.max(hi[0, k], hi[1, k]),
                    )
                if gap > radius[0]:
                    valid = 0
            if valid != 0:
                weights = T.alloc_local((4,), "float32")
                normal = T.alloc_local((3,), "float32")
                distance = T.alloc_local((1,), "float32")
                pair_geometry(kind, x, weights, normal, distance, F[I[Field.dat_eps]])
                if distance[0] < radius[0] or self.predict != 0:
                    row = T.alloc_var("int32", init=0)
                    reserved = T.alloc_local((1,), "int32")
                    warp_increment(count, 0, reserved)
                    row = reserved[0]
                    if row < cap:
                        I[I[Field.dat_candidates] + row * 5] = kind
                        for h in T.unroll(4):
                            I[I[Field.dat_candidates] + row * 5 + h + 1] = ids[h]
                        prepared = T.alloc_local((10,), "float32")
                        if bodies > 0 and ownership[1] == 0:
                            self.body_reference(world, row, prepared)
                        else:
                            self.reference(world, row, prepared)
                        for component in T.unroll(10):
                            self.candidates.Geometry[world, row, component] = prepared[
                                component
                            ]
                        owners = T.alloc_local((4,), "int32")
                        c, gaps = local_arrays(2, (4,))
                        normal_ref = T.alloc_local((3,), "float32")
                        for h in T.unroll(4):
                            idx = T.alloc_local((1,), "int32")
                            self.unknown(world, ids[h], idx)
                            owners[h] = idx[0]
                        for k in T.unroll(3):
                            normal_ref[k] = prepared[k]
                        pair = DATPairData(kind, c, gaps, owners, ids, normal_ref)
                        self.prepare_geometry(world, pair, row)
                        changed = T.alloc_local((1,), "bool")
                        self.accept(world, pair, changed)
                        if changed[0]:
                            active_row = T.atomic_add(
                                self.candidates.ActiveCount[world], 1, return_prev=True
                            )
                            self.candidates.Active[world, active_row] = row
                    else:
                        T.atomic_or(count[2], 1)

    @partialmethod
    @T.macro
    def primitive_coefficients(
        self, world, a, b, normal, ids, owners, c, gaps, valid, kind
    ):
        w = world
        I = leading_slice(self.candidates.I, w)
        F = leading_slice(self.integration.scalars, w)
        Q = leading_slice(self.integration.positions, w)
        BodyPose, BodyMotion = self.body.anchor, self.body.motion
        D, Curve = self.integration.displacement, self.body.curve
        meta = I[Field.shape_geometry]
        Pose = view(
            BodyPose,
            (1, BodyPose.shape[1], BodyPose.shape[2]),
            offset=w * BodyPose.shape[1] * BodyPose.shape[2],
            dtype="float32",
        )
        Motion = view(
            BodyMotion,
            (1, BodyMotion.shape[1], BodyMotion.shape[2]),
            offset=w * BodyMotion.shape[1] * BodyMotion.shape[2],
            dtype="float32",
        )
        shape_state = ShapeStateData.from_packed(
            I,
            F,
            meta,
            Pose,
            motion=Motion,
            shapes=True,
            data=True,
            vertices=True,
            radii=True,
        )
        Shapes = shape_state.shapes
        origin, neg, pa, pb = local_arrays(4, (3,), "float32")
        coefficient = T.alloc_local((1,), "float32")
        for k in T.unroll(3):
            origin[k] = Pose[0, Shapes[a, 1], k]
            neg[k] = -normal[k]
        rigid_support(shape_state, 0, a, neg, origin, pa)
        shape_direction(shape_state, 0, a, normal, coefficient)
        ids[0] = I[I[meta + S.proxies] + a]
        c[0] = coefficient[0]
        kind[0] = 0
        if b >= 0:
            kind[0] = 1
            ids[1], c[1] = ids[0], c[0]
            ids[2] = I[I[meta + S.proxies] + b]
            ids[3] = ids[2]
            shape_direction(shape_state, 0, b, neg, coefficient)
            c[2], c[3] = coefficient[0], coefficient[0]
            rigid_support(shape_state, 0, b, normal, origin, pb)
        else:
            for h in T.unroll(3):
                vertex = T.alloc_var("int32", init=-1 - b - I[meta + S.triangles])
                if -1 - b < I[meta + S.triangles]:
                    vertex = I[I[Field.surface_tri_indices] + 3 * (-1 - b) + h]
                ids[1 + h] = vertex
                body = I[I[Field.vertex_body] + vertex]
                value = T.alloc_var("float32", init=0)
                norm2 = T.alloc_var("float32", init=0)
                for k in T.unroll(3):
                    velocity = T.if_then_else(
                        body >= 0, Curve[w, vertex, k], D[w, vertex, k]
                    )
                    value = T.ieee_fmaf(
                        -normal[k], velocity, value, rounding_mode="rd"
                    )
                    norm2 = T.ieee_fmaf(
                        normal[k], normal[k], norm2, rounding_mode="ru"
                    )
                if body >= 0:
                    normal_length = T.nextafter(T.sqrt(norm2), T.infinity("float32"))
                    curvature = T.ieee_mul(0.5, normal_length, rounding_mode="ru")
                    curvature = T.ieee_mul(
                        curvature, Curve[w, vertex, 3], rounding_mode="ru"
                    )
                    value = T.ieee_add(value, -curvature, rounding_mode="rd")
                c[1 + h] = value
        for h in T.unroll(4):
            if b < 0:
                for k in T.unroll(3):
                    pb[k] = Q[ids[1 + T.min(h, 2)], k] - origin[k]
            gap = T.alloc_var("float32", init=-F[I[Field.collision_thickness] + ids[0]])
            if b < 0:
                gap -= F[I[Field.collision_thickness] + ids[1 + T.min(h, 2)]]
            else:
                gap -= F[I[Field.collision_thickness] + ids[2]]
            scale = T.alloc_var("float32", init=F[I[Field.length_scale]])
            for k in T.unroll(3):
                gap = T.ieee_fmaf(normal[k], pa[k], gap, rounding_mode="rd")
                gap = T.ieee_fmaf(-normal[k], pb[k], gap, rounding_mode="rd")
                scale = T.max(
                    scale,
                    T.max(
                        T.nextafter(T.abs(pa[k] + origin[k]), T.infinity("float32")),
                        T.nextafter(T.abs(pb[k] + origin[k]), T.infinity("float32")),
                    ),
                )
            valid[0] = (
                valid[0]
                and gap >= -8e-7 * scale
                and T.abs(gap) < T.infinity("float32")
                and T.abs(c[h]) < T.infinity("float32")
            )
            gaps[h] = T.max(0.0, T.ieee_fmaf(-8e-7, scale, gap, rounding_mode="rd"))
            owner = T.alloc_local((1,), "int32")
            self.unknown(w, ids[h], owner)
            owners[h] = owner[0]

    @partialmethod
    @T.macro
    def emit_primitive(self, world, left, right):
        I = leading_slice(self.candidates.I, world)
        count = leading_slice(self.integration.status, world)
        pair = T.alloc_local((2,), "int32")
        primitive_pair(I, left, right, pair)
        weights = T.alloc_local((4,), "float32")
        normal = T.alloc_local((3,), "float32")
        distance = T.alloc_local((1,), "float32")
        points = T.alloc_local((4, 3), "float32")
        status = T.alloc_local((1,), "int32")
        self.primitive_distance(
            world,
            pair[0],
            pair[1],
            ContactGeometryData(None, weights, normal, points, distance, status, None),
        )
        ids, owners = local_arrays(2, (4,), "int32")
        c, gaps = local_arrays(2, (4,))
        valid = T.alloc_local((1,), "bool")
        kind = T.alloc_local((1,), "int32")
        valid[0] = status[0] == 1
        if valid[0]:
            self.primitive_coefficients(
                world,
                pair[0],
                pair[1],
                normal,
                ids,
                owners,
                c,
                gaps,
                valid,
                kind,
            )
        if not valid[0]:
            T.atomic_or(count[2], 32)
        else:
            row = T.atomic_add(count[0], 1, return_prev=True)
            if row < self.candidates.Geometry.shape[1]:
                I[I[Field.dat_candidates] + 5 * row] = kind[0]
                for h in T.unroll(4):
                    I[I[Field.dat_candidates] + 5 * row + 1 + h] = ids[h]
                    self.candidates.Coefficients[world, row, h] = gaps[h]
                    self.candidates.Coefficients[world, row, 4 + h] = c[h]
                changed = T.alloc_local((1,), "bool")
                pair_kind = kind[0]
                self.accept(world, DATPairData(pair_kind, c, gaps, owners), changed)
                if changed[0]:
                    active_row = T.atomic_add(
                        self.candidates.ActiveCount[world], 1, return_prev=True
                    )
                    self.candidates.Active[world, active_row] = row
            else:
                T.atomic_or(count[2], 1)



globals().update(
    export_methods(DATAcceptanceAlgo, DATRefinementAlgo, DATCandidateDetectionAlgo)
)
