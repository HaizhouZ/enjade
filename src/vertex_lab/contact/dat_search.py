# SPDX-License-Identifier: Apache-2.0
"""Search-cache ownership and fixed native call sequences."""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING

import tilelang.language as T
from functools import partialmethod
from tvm.tirx import Var
from vertex_lab.aot.backend import warp_bitor
from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.device import warp_increment
from vertex_lab.common.math import dot
from vertex_lab.common.views import leading_slice, local_arrays, view
from vertex_lab.contact.geometry import mesh_ids, pair_geometry, projected_gap
from vertex_lab.contact.geometry import (
    local_pair_radius,
    search_bound,
    shape_pair_eligible,
    swept_shape_bounds,
    vertex_shape,
)
from vertex_lab.contact.bvh import diagonal_bounds, update_leaf_dop
from vertex_lab.contact.views import MotionBoundsData
from vertex_lab.contact.data import SearchData
from vertex_lab.model.body_math import pair_ownership

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field

if TYPE_CHECKING:
    from tvm.tirx import Var
    from vertex_lab.contact.data import ContactHistoryData
    from vertex_lab.model.body import RigidBodyStateData
    from vertex_lab.solver.data import IntegrationData


class SearchPagesAlgo:
    """Own the grouped search pages and free-list storage."""

    pages: SearchData
    jobs: int
    integration: IntegrationData
    predict = 0

    _worlds, _pages, _n, _ni, _nodes, _groups, _cap = T.dynamic(
        "worlds pages n ni nodes groups cap"
    )
    _aot_prune_unused: bool

    def __init__(self):
        self.pages = SearchData()
        from vertex_lab.solver.data import IntegrationData

        worlds, capacity, groups = self._worlds, self._cap, self._groups
        pages = self._pages
        self.integration = IntegrationData(
            integers=T.Tensor((worlds, self._ni), "int32"),
            positions=T.Tensor((worlds, self._n, 3), "float32"),
            settings=T.Tensor((worlds, 14), "float32"),
            status=T.Tensor((worlds, 3), "int32"),
        )
        self.pages.control = T.Tensor((worlds, 6), "int32")
        self.pages.vertex_dirty = T.Tensor((worlds, self._n), "int32")
        self.pages.node_dirty = T.Tensor((worlds, self._nodes), "int32")
        self.pages.search_motion = T.Tensor((worlds, self._n), "float32")
        self.pages.triangles = Var("triangles", "int32")
        self.pages.capacity = Var("capacity", "int32")
        self._aot_prune_unused = True
        self.jobs = Var("jobs", "int32")
        self.predict = Var("predict", "int32")

        self.pages.allocate_pages(T.Tensor, worlds, capacity, groups, pages)

    @partialmethod
    @T.macro
    def retain_row(self, w, e, primary):
        counters = view(self.pages.control, (6,), offset=w * 6, dtype="int32")
        group_counts = view(
            self.pages.Counts,
            (self.pages.Counts.shape[1],),
            offset=w * self.pages.Counts.shape[1],
            dtype="int32",
        )
        reserved, order = local_arrays(2, (1,), "int32")
        warp_increment(counters, 1, reserved)
        warp_increment(group_counts, primary, order)
        row = reserved[0]
        ordinal = order[0]
        if row < self._cap:
            for k in T.unroll(4):
                self.pages.Raw[w, row, k] = self.pages.Canonical[w, e, k]
            self.pages.Queue[w, row, 0] = primary
            self.pages.Queue[w, row, 1] = ordinal
        else:
            T.atomic_or(self.integration.status[w, 2], 5)

    @partialmethod
    @T.macro
    def pair_dirty(self, world, kind, left, right, result):
        I = view(
            self.integration.integers,
            (self._ni,),
            offset=world * self._ni,
            dtype="int32",
        )
        result[0] = 0
        if kind == 0:
            result[0] = self.pages.vertex_dirty[world, left]
            for j in T.unroll(3):
                result[0] = T.max(
                    result[0],
                    self.pages.vertex_dirty[
                        world, I[I[Field.surface_tri_indices] + 3 * right + j]
                    ],
                )
        else:
            for j in T.unroll(2):
                result[0] = T.max(
                    result[0],
                    self.pages.vertex_dirty[
                        world, I[I[Field.surface_edge_indices] + 4 * left + j + 2]
                    ],
                )
                result[0] = T.max(
                    result[0],
                    self.pages.vertex_dirty[
                        world, I[I[Field.surface_edge_indices] + 4 * right + j + 2]
                    ],
                )

    @variants((128,), bind=True)
    def group_commit(self, tile=128):
        with T.Kernel(self.jobs, self._worlds, threads=tile) as (bx, w):
            t = T.get_thread_binding()
            lane = t % 32
            warp = t // 32
            dirty_mask = T.alloc_shared((32,), "int32")
            if (self.pages.control)[w, 0] != 0:
                if t < 32:
                    dirty_mask[t] = (self.pages.DependencyMask)[w, t]
                T.sync_threads()
                for step in T.serial(T.ceildiv(self._nodes, self.jobs * tile)):
                    x = (step * self.jobs + bx) * tile + t
                    if x < self._nodes:
                        (self.pages.node_dirty)[w, x] = 0
                if (self.pages.control)[w, 5] != 0:
                    for step in T.serial(T.ceildiv(self._pages, self.jobs * tile)):
                        page = (step * self.jobs + bx) * tile + t
                        if page < self._pages:
                            (self.pages.Free)[w, page] = self._pages - 1 - page
                            (self.pages.Pages)[w, page, 0] = -1
                            (self.pages.Pages)[w, page, 1] = -1
                            (self.pages.Pages)[w, page, 2] = 0
                    if bx == 0 and t == 0:
                        (self.pages.State)[w, 0] = self._pages
                        (self.pages.State)[w, 1] = 0
                        (self.pages.State)[w, 2] = 0
                for step in T.serial(T.ceildiv(self._groups, self.jobs * (tile // 32))):
                    primary = (step * self.jobs + bx) * (tile // 32) + warp
                    if primary < self._groups:
                        affected = T.alloc_var(
                            "int32", init=T.int32((self.pages.control)[w, 5] != 0)
                        )
                        affected = affected | T.any_sync(
                            ((self.pages.Mask)[w, primary, lane] & dirty_mask[lane]) != 0
                        )
                        if lane == 0:
                            (self.pages.Changed)[w, primary] = affected
                        if (self.pages.control)[w, 5] != 0:
                            if lane == 0:
                                (self.pages.Heads)[w, primary] = -1
                                (self.pages.Lengths)[w, primary] = 0
                        elif affected != 0:
                            page = T.alloc_var("int32", init=(self.pages.Heads)[w, primary])
                            while page >= 0:
                                if lane < (self.pages.Pages)[w, page, 2]:
                                    e = page * 16 + lane
                                    secondary = (self.pages.Canonical)[w, e, 3]
                                    changed = T.alloc_local((1,), "int32")
                                    if primary < self.pages.triangles:
                                        self.pair_dirty(
                                            w, 0, secondary, primary, changed
                                        )
                                    else:
                                        self.pair_dirty(
                                            w,
                                            1,
                                            primary - self.pages.triangles,
                                            secondary,
                                            changed,
                                        )
                                    if changed[0] == 0:
                                        self.retain_row(w, e, primary)
                                page = (self.pages.Pages)[w, page, 0]

    @variants((256,), bind=True)
    def group_prefix_tiles(self, tile=256):
        with T.Kernel(
            T.ceildiv(self._groups, tile // 32), self._worlds, threads=tile
        ) as (bx, w):
            t = T.get_thread_binding()
            lane = t % 32
            primary = bx * (tile // 32) + t // 32
            if (self.pages.control)[w, 0] != 0 and primary < self._groups:
                # Query arrivals may touch a group with no old dirty dependency.
                copy_old = T.alloc_var(
                    "int32",
                    init=T.int32(
                        (self.pages.Changed)[w, primary] == 0
                        and (self.pages.Counts)[w, primary] > 0
                    ),
                )
                if (self.pages.Changed)[w, primary] != 0 or copy_old != 0:
                    (self.pages.Mask)[w, primary, lane] = 0
                    page = T.alloc_var("int32", init=(self.pages.Heads)[w, primary])
                    while page >= 0:
                        next_page = (self.pages.Pages)[w, page, 0]
                        if copy_old != 0 and lane < (self.pages.Pages)[w, page, 2]:
                            self.retain_row(w, page * 16 + lane, primary)
                        T.evaluate(T.sync_warp())
                        if lane == 0:
                            slot = T.atomic_add((self.pages.State)[w, 0], 1, return_prev=True)
                            (self.pages.Free)[w, slot] = page
                            (self.pages.Pages)[w, page, 2] = 0
                            (self.pages.Pages)[w, page, 1] = -1
                        page = next_page
                    if lane == 0:
                        (self.pages.Changed)[w, primary] = 1
                        (self.pages.Heads)[w, primary] = -1
                        T.atomic_add((self.pages.State)[w, 2], -(self.pages.Lengths)[w, primary])
                        (self.pages.Lengths)[w, primary] = 0

    @variants((256,), bind=True)
    def group_prefix_offsets(self, tile=256):
        with T.Kernel(T.ceildiv(self._groups, tile), self._worlds, threads=tile) as (
            bx,
            w,
        ):
            I = view(
                (self.integration.integers),
                (self._ni,),
                offset=w * self._ni,
                dtype="int32",
            )
            for t in T.Parallel(tile):
                primary = bx * tile + t
                if (
                    (self.pages.control)[w, 0] != 0
                    and primary < self._groups
                    and (self.pages.Changed)[w, primary] != 0
                ):
                    count = (self.pages.Counts)[w, primary]
                    needed = T.ceildiv(count, 16)
                    end = T.atomic_add((self.pages.State)[w, 0], -needed, return_prev=True)
                    old_total = T.atomic_add(
                        (self.pages.State)[w, 2], count, return_prev=True
                    )
                    if end >= needed and old_total + count <= self.pages.capacity:
                        (self.pages.Lengths)[w, primary] = count
                        previous = T.alloc_var("int32", init=-1)
                        for j in T.serial(needed):
                            page = (self.pages.Free)[w, end - 1 - j]
                            if j == 0:
                                (self.pages.Heads)[w, primary] = page
                            else:
                                (self.pages.Pages)[w, previous, 0] = page
                            (self.pages.Pages)[w, page, 0] = -1
                            (self.pages.Pages)[w, page, 1] = primary
                            (self.pages.Pages)[w, page, 2] = T.min(16, count - j * 16)
                            T.atomic_max((self.pages.State)[w, 1], page + 1)
                            previous = page
                    else:
                        T.atomic_or((self.integration.status)[w, 2], 5)
                    if count > 0:
                        for k in T.unroll(3):
                            if primary < self.pages.triangles or k < 2:
                                vertex = T.if_then_else(
                                    primary < self.pages.triangles,
                                    I[I[Field.surface_tri_indices] + 3 * primary + k],
                                    I[
                                        I[Field.surface_edge_indices]
                                        + 4 * (primary - self.pages.triangles)
                                        + 2
                                        + k
                                    ],
                                )
                                bucket = vertex * 1024 // self._n
                                word = bucket // 32
                                bit = T.int32(T.uint32(1) << (bucket % 32))
                                (self.pages.Mask)[w, primary, word] = (self.pages.Mask)[
                                    w, primary, word
                                ] | bit

    @variants((128,), bind=True)
    def group_scatter(self, tile=128):
        with T.Kernel(self.jobs, self._worlds, threads=tile) as (bx, w):
            I = view(
                (self.integration.integers),
                (self._ni,),
                offset=w * self._ni,
                dtype="int32",
            )
            if bx == 0:
                for k in T.Parallel(2):
                    (self.pages.Sizes)[w, k] = 0
            if (self.pages.control)[w, 0] != 0:
                for step in T.serial(
                    T.ceildiv(T.min((self.pages.control)[w, 1], self._cap), self.jobs * tile)
                ):
                    for j in T.Parallel(tile):
                        row = (step * self.jobs + bx) * tile + j
                        if row < T.min((self.pages.control)[w, 1], self._cap):
                            primary = (self.pages.Queue)[w, row, 0]
                            ordinal = (self.pages.Queue)[w, row, 1]
                            page = T.alloc_var("int32", init=(self.pages.Heads)[w, primary])
                            for skip in T.serial(ordinal // 16):
                                if page >= 0:
                                    page = (self.pages.Pages)[w, page, 0]
                            if page >= 0:
                                for k in T.unroll(4):
                                    (self.pages.Canonical)[w, page * 16 + ordinal % 16, k] = (
                                        self.pages.Raw
                                    )[w, row, k]
                                secondary = (self.pages.Raw)[w, row, 3]
                                ids = T.alloc_local((2,), "int32")
                                ids[0] = secondary
                                if primary >= self.pages.triangles:
                                    for k in T.unroll(2):
                                        ids[k] = I[
                                            I[Field.surface_edge_indices]
                                            + 4 * secondary
                                            + 2
                                            + k
                                        ]
                                for k in T.unroll(2):
                                    if primary >= self.pages.triangles or k == 0:
                                        bucket = ids[k] * 1024 // self._n
                                        bit = T.uint32(1) << (bucket % 32)
                                        active = T.uint32(T.activemask())
                                        peers = T.match_any_sync(
                                            primary * 32 + bucket // 32, mask=active
                                        )
                                        merged = warp_bitor(bit, peers)
                                        leader = T.__ffs(peers) - 1
                                        if T.get_thread_binding() % 32 == leader:
                                            T.atomic_or(
                                                (self.pages.Mask)[w, primary, bucket // 32],
                                                T.int32(merged),
                                            )

    @variants((128, False), (128, True), bind=True, selected=True)
    def group_filter(self, tile=128, analytic=False):

        AllI = view(
            (self.integration.integers), (self._worlds * self._ni,), dtype="int32"
        )
        Q = view(
            (self.integration.positions), (self._worlds * self._n, 3), dtype="float32"
        )
        Physical = view(
            self.integration.settings, (self._worlds * 14,), dtype="float32"
        )
        with T.Kernel(self.jobs, self._worlds) as (bx, w):
            I = view(AllI, (self._ni,), offset=w * self._ni, dtype="int32")
            counter = view((self.pages.Sizes), (2,), offset=w * 2, dtype="int32")
            points = T.alloc_shared((tile // 16, 3, 3), "float32")
            if bx == 0:
                for once in T.Parallel(1):
                    (self.pages.control)[w, 1] = (self.pages.State)[w, 2]
            for step in T.serial(
                T.ceildiv((self.pages.State)[w, 1], self.jobs * (tile // 16))
            ):
                for j in T.Parallel(tile // 16):
                    page = (step * self.jobs + bx) * (tile // 16) + j
                    if page < (self.pages.State)[w, 1] and (self.pages.Pages)[w, page, 2] > 0:
                        p = (self.pages.Pages)[w, page, 1]
                        for h in T.unroll(3):
                            v = T.alloc_var("int32", init=0)
                            if p < self.pages.triangles:
                                v = I[I[Field.surface_tri_indices] + 3 * p + h]
                            elif h < 2:
                                v = I[
                                    I[Field.surface_edge_indices]
                                    + 4 * (p - self.pages.triangles)
                                    + 2
                                    + h
                                ]
                            for k in T.unroll(3):
                                points[j, h, k] = Q[w * self._n + v, k]
                T.sync_threads()
                for j in T.Parallel(tile, coalesced_width=T.int32(1)):
                    g = j // 16
                    page = (step * self.jobs + bx) * (tile // 16) + g
                    if page < (self.pages.State)[w, 1]:
                        if j % 16 < (self.pages.Pages)[w, page, 2]:
                            p = (self.pages.Pages)[w, page, 1]
                            e = page * 16 + j % 16
                            record = T.alloc_local((4,), "int32")
                            for component in T.vectorized(4):
                                record[component] = (self.pages.Canonical)[w, e, component]
                            secondary = record[3]
                            kind = T.int32(p >= self.pages.triangles)
                            axis = T.alloc_local((3,), "float32")
                            values = T.alloc_local((4,), "float32")
                            scale = T.alloc_var("float32", init=1.0)
                            for k in T.unroll(3):
                                raw_axis = T.reinterpret(record[k], "float32")
                                axis[k] = T.if_then_else(
                                    T.abs(raw_axis) < T.infinity("float32"),
                                    raw_axis,
                                    0.0,
                                )
                            for h in T.unroll(4):
                                values[h] = 0.0
                                for k in T.unroll(3):
                                    coord = T.alloc_var("float32", init=0.0)
                                    if kind == 0:
                                        if h == 0:
                                            coord = Q[w * self._n + secondary, k]
                                        else:
                                            coord = points[g, h - 1, k]
                                    else:
                                        if h < 2:
                                            coord = points[g, h, k]
                                        else:
                                            secondary_vertex = I[
                                                I[Field.surface_edge_indices]
                                                + 4 * secondary
                                                + h
                                            ]
                                            coord = Q[w * self._n + secondary_vertex, k]
                                    values[h] += coord * axis[k]
                                    scale = T.max(scale, T.abs(coord))
                            gap = T.alloc_local((1,), "float32")
                            projected_gap(kind, values, gap)
                            length = T.sqrt(dot(axis, axis))
                            one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
                            radius = T.alloc_local((1,), "float32")
                            local_pair_radius(
                                kind,
                                T.if_then_else(
                                    kind == 0, secondary, p - self.pages.triangles
                                ),
                                T.if_then_else(kind == 0, p, secondary),
                                I,
                                self.pages.search_motion,
                                w,
                                Physical[w * 14 + 1],
                                radius,
                                analytic=analytic,
                            )
                            if self.predict != 0 or not (
                                gap[0]
                                > radius[0] * length
                                + 1e-6 * scale * T.max(1.0, one_norm)
                            ):
                                index = T.alloc_var("int32", init=0)
                                reserved = T.alloc_local((1,), "int32")
                                warp_increment(counter, kind, reserved)
                                index = reserved[0]
                                target = T.if_then_else(
                                    kind == 0, index, self._cap - 1 - index
                                )
                                (self.pages.Queue)[w, target, 0] = T.if_then_else(
                                    kind == 0, secondary, p - self.pages.triangles
                                )
                                (self.pages.Queue)[w, target, 1] = T.if_then_else(
                                    kind == 0, p, secondary
                                )

                T.sync_threads()



class SearchCoverageAlgo:
    _aot_variant_state = True
    _worlds, _groups, _ni, _blocks = T.dynamic("worlds groups ni blocks")
    _n, _nf, _bodies = T.dynamic("n nf bodies")
    _vertices = T.dynamic("vertices")
    _extent = 128
    data: SearchData
    integration: IntegrationData
    history: ContactHistoryData
    body: RigidBodyStateData
    _aot_prune_unused: bool
    force: int | Var
    dynamic_radius: int | Var
    prepared: int | Var
    force = Var("force", "int32")
    dynamic_radius = Var("dynamic_radius", "int32")
    prepared = Var("prepared", "int32")

    def __init__(self, data=None, tile=None, curved=False, analytic=False):
        from vertex_lab.contact.data import ContactHistoryData
        from vertex_lab.model.body import RigidBodyStateData
        from vertex_lab.solver.data import IntegrationData

        self._aot_prune_unused = True
        integration = IntegrationData.native(
            self._worlds,
            self._n,
            self._nf,
            ni=self._ni,
            positions=True,
            scalars=True,
            displacement=True,
            status=True,
        )
        integration.settings = T.Tensor((self._worlds, 14), "float32")
        vertices = self._vertices if tile is None else self._n
        self.data = SearchData()
        self.data.saved_settings = T.Tensor((self._worlds, 14), "float32")
        self.data.control = T.Tensor((self._worlds, 6), "int32")
        self.data.guard_partial = T.Tensor((self._worlds, self._blocks, 2), "int32")
        self.data.vertex_dirty = T.Tensor((self._worlds, vertices), "int32")
        self.data.search_motion = T.Tensor((self._worlds, vertices), "float32")
        self.data.cache_motion = T.Tensor((self._worlds, vertices), "float32")
        self.data.anchor = T.Tensor((self._worlds, vertices, 3), "float32")
        self.data.slack = Var("slack", "float32")
        self.data.Counts = T.Tensor((self._worlds, self._groups), "int32")
        self.data.DependencyMask = T.Tensor((self._worlds, 32), "int32")
        self.history = ContactHistoryData.__new__(ContactHistoryData)
        self.history.control = T.Tensor((self._worlds, 4), "int32")
        self.integration = integration
        self.body = RigidBodyStateData.native(
            anchor=(self._worlds, self._bodies, T.dynamic("pose_width")),
            motion=(self._worlds, self._bodies, T.dynamic("motion_width")),
        )
        self.data.search_delta = T.Tensor(
            (self._worlds, self._n, 10 if analytic else 4 if curved else 3), "float32"
        )
        self.data.coverage = T.Tensor(
            (
                self._worlds if curved else 1,
                self._n if curved else 1,
                5 if curved else 1,
            ),
            "float32",
        )

    @variants((), bind=True)
    def coverage_publish(self):
        Settings = view(
            self.integration.settings, (self._worlds * 14,), dtype="float32"
        )
        with T.Kernel(self._worlds) as world:
            changed = T.alloc_fragment((self._extent,), "int32")
            any_changed = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(self._extent):
                changed[j] = 0
                for stripe in T.serial(T.ceildiv(self._blocks, self._extent)):
                    part = stripe * self._extent + j
                    if part < self._blocks:
                        changed[j] = T.max(
                            changed[j], self.data.guard_partial[world, part, 0]
                        )
            T.reduce_max(changed, any_changed, dim=0)
            forced = self.data.guard_partial[world, 0, 1]
            for j in T.Parallel(14):
                if forced != 0:
                    self.data.saved_settings[world, j] = Settings[world * 14 + j]
            for owner in T.Parallel(1):
                self.data.control[world, 0] = any_changed[0]
                self.data.control[world, 5] = forced
                if any_changed[0] != 0:
                    self.data.control[world, 4] = T.if_then_else(
                        forced != 0, 0, self.data.control[world, 1]
                    )
                    self.data.control[world, 1] = 0
                    self.data.control[world, 2] = 1
                    self.data.control[world, 3] = (
                        T.if_then_else(self.force != 0, 0, self.data.control[world, 3])
                        + 1
                    )
            if any_changed[0] != 0:
                tid = T.get_thread_binding()
                for stripe in T.serial(8):
                    bucket = stripe * 128 + tid
                    dirty = T.alloc_var("int32", init=0)
                    for v in T.serial(
                        T.ceildiv(bucket * self.data.vertex_dirty.shape[1], 1024),
                        T.ceildiv(
                            (bucket + 1) * self.data.vertex_dirty.shape[1], 1024
                        ),
                    ):
                        dirty = dirty | self.data.vertex_dirty[world, v]
                    bits = T.uint32(T.ballot_sync(dirty != 0))
                    if tid % 32 == 0:
                        self.data.DependencyMask[world, stripe * 4 + tid // 32] = (
                            T.int32(bits)
                        )
                for chunk in T.serial(T.ceildiv(self._groups, 256)):
                    for j in T.Parallel(256):
                        g = chunk * 256 + j
                        if g < self._groups:
                            self.data.Counts[world, g] = 0
            for owner in T.Parallel(1):
                if self.prepared != 0:
                    self.integration.status[world, 0] = 0
                    self.integration.status[world, 1] = 0
                    if self.history.control[world, 0] < 2147483647:
                        self.history.control[world, 0] += 1
                    else:
                        T.atomic_or(self.integration.status[world, 2], 2)
                    self.history.control[world, 2] = 0
                    self.history.control[world, 3] = 0
                    self.integration.integers[world, Field.dat_vertex_count] = 0

    @variants(
        (256, True, False),
        (32, True, False),
        (256, False, False),
        (256, True, True),
        (32, True, True),
        (256, False, True),
        bind=True,
        selected=True,
    )
    def dat_guard_tiles(self, tile=256, curved=False, analytic=False):
        Q = view(
            self.integration.positions,
            (self._worlds * self._n, 3),
            dtype="float32",
        )
        Settings = view(
            self.integration.settings, (self._worlds * 14,), dtype="float32"
        )
        D = view(
            self.integration.displacement,
            (self._worlds * self._n, 3),
            dtype="float32",
        )
        with T.Kernel(self._blocks, self._worlds, threads=min(128, tile)) as (
            block,
            world,
        ):
            settings_changed = T.alloc_fragment((tile,), "int32")
            forced = T.alloc_fragment((1,), "int32")
            changed = T.alloc_fragment((tile,), "int32")
            any_changed = T.alloc_fragment((1,), "int32")
            for j in T.Parallel(tile):
                settings_changed[j] = T.int32(self.force) | T.int32(
                    self.data.control[world, 2] == 0
                )
                if j < 14:
                    if Settings[world * 14 + j] != self.data.saved_settings[world, j]:
                        settings_changed[j] = 1
            T.reduce_max(settings_changed, forced, dim=0)
            for j in T.Parallel(tile):
                v = block * tile + j
                changed[j] = 0
                if v < self._n:
                    self.data.vertex_dirty[world, v] = 0
                if v < self._n and (
                    self.integration.integers[world, Field.collision_vertex_mask]
                    == 0
                    or self.integration.integers[
                        world,
                        self.integration.integers[
                            world, Field.collision_vertex_mask
                        ]
                        + v,
                    ]
                    != 0
                ):
                    changed[j] = forced[0]
                    for k in T.unroll(3):
                        if (
                            T.abs(
                                Q[world * self._n + v, k]
                                - self.data.anchor[world, v, k]
                            )
                            > self.data.slack
                        ):
                            changed[j] = 1
                    shape_bounds = T.alloc_local((2, 3), "float32")
                    shape = T.alloc_var("int32", init=-1)
                    if analytic:
                        ii = view(
                            self.integration.integers,
                            (self._ni,),
                            offset=world * self._ni,
                            dtype="int32",
                        )
                        ff = view(
                            self.integration.scalars,
                            (self.integration.scalars.shape[1],),
                            offset=world * self.integration.scalars.shape[1],
                            dtype="float32",
                        )
                        shape = vertex_shape(ii, v)
                        if shape >= 0:
                            swept_shape_bounds(
                                ii,
                                ff,
                                self.body.anchor,
                                self.body.motion,
                                world,
                                shape,
                                shape_bounds,
                            )
                            for k in T.unroll(3):
                                if (
                                    shape_bounds[0, k]
                                    < self.data.search_delta[world, v, 4 + k]
                                    - self.data.slack
                                    or shape_bounds[1, k]
                                    > self.data.search_delta[world, v, 7 + k]
                                    + self.data.slack
                                ):
                                    changed[j] = 1
                    length2 = T.alloc_var("float32", init=0.0)
                    for k in T.unroll(3):
                        if (
                            T.abs(
                                Q[world * self._n + v, k]
                                + T.if_then_else(
                                    self.dynamic_radius != 0,
                                    D[world * self._n + v, k],
                                    0.0,
                                )
                                - self.data.anchor[world, v, k]
                                - self.data.search_delta[world, v, k]
                            )
                            > self.data.slack
                        ):
                            changed[j] = 1
                        if self.dynamic_radius != 0:
                            length2 += (
                                D[world * self._n + v, k] * D[world * self._n + v, k]
                            )
                    length = T.alloc_var("float32", init=T.sqrt(length2))
                    if curved:
                        length = T.max(length, self.data.coverage[world, v, 4])
                        if (
                            self.data.coverage[world, v, 3] / 8
                            > self.data.search_delta[world, v, 3]
                        ):
                            changed[j] = 1
                        if changed[j] != 0:
                            self.data.search_delta[world, v, 3] = (
                                self.data.coverage[world, v, 3] / 8
                            )
                    self.data.search_motion[world, v] = length
                    self.data.vertex_dirty[world, v] = changed[j]
                    if changed[j] != 0:
                        self.data.cache_motion[world, v] = length
                        if analytic and shape >= 0:
                            for side in T.unroll(2):
                                for k in T.unroll(3):
                                    self.data.search_delta[
                                        world, v, 4 + 3 * side + k
                                    ] = shape_bounds[side, k]
                    if changed[j] != 0:
                        for k in T.unroll(3):
                            self.data.anchor[world, v, k] = Q[world * self._n + v, k]
                            self.data.search_delta[world, v, k] = T.if_then_else(
                                self.dynamic_radius != 0, D[world * self._n + v, k], 0.0
                            )
            T.reduce_max(changed, any_changed, dim=0)
            self.data.guard_partial[world, block, 0] = any_changed[0]
            self.data.guard_partial[world, block, 1] = forced[0]


class SearchTreeAlgo:
    """One tree's persistent views and fixed native calls."""

    _aot_variant_state = True

    data: SearchData
    integration: IntegrationData
    Tree: gpu.Tensor
    Bounds: gpu.Tensor
    Dop: gpu.Tensor
    node_offset: int
    QueryPlan: gpu.Tensor
    Wide: gpu.Tensor
    Leaf: gpu.Tensor
    Parents: gpu.Tensor
    Levels: gpu.Tensor | None
    LevelRanges: gpu.Tensor | None
    ArgAllLevel: gpu.Tensor
    jobs: int
    predict = 0

    _worlds, _n, _ni, _nf, _nn, _count = T.dynamic("worlds n ni nf nn count")
    _shape_leaves_0 = T.dynamic("leaves")
    _aot_prune_unused: bool
    Tree = T.Tensor((_worlds, _nn, 4), "int32")
    ArgAllLevel = T.Tensor((_worlds, _count), "int32")
    Bounds = T.Tensor((_worlds, _nn, 2, 3), "float32")
    Dop = T.Tensor((_worlds, _shape_leaves_0, 6, 2), "float32")

    def __init__(
        self,
        data=None,
        *,
        kind=None,
        tile=None,
        curved=None,
        analytic=False,
        leaf=None,
        packed=None,
        clear_query=None,
    ):
        from vertex_lab.solver.data import IntegrationData

        self._aot_prune_unused = True
        integration = IntegrationData.native(
            self._worlds,
            self._n,
            self._nf,
            ni=self._ni,
            positions=True,
        )
        self.data = SearchData()
        self.data.control = T.Tensor((self._worlds, 6), "int32")
        self.data.vertex_dirty = T.Tensor((self._worlds, self._n), "int32")
        self.data.node_dirty = T.Tensor((self._worlds, self._total_nodes), "int32")
        self.data.query_sizes = T.Tensor((self._worlds,), "int32")
        self.data.slack = Var("slack", "float32")
        self.data.Raw = T.Tensor((self._worlds, self._cache_cap, 4), "int32")
        self.data.Queue = T.Tensor((self._worlds, self._cache_cap, 2), "int32")
        self.data.Counts = T.Tensor((self._worlds, T.dynamic("groups")), "int32")
        self.integration = integration
        self.data.triangles = Var("triangles", "int32")
        self.data.cache_motion = T.Tensor((self._worlds, self._n), "float32")
        integration.scalars = T.Tensor((self._worlds, self._nf), "float32")
        integration.status = T.Tensor((self._worlds, 3), "int32")
        integration.settings = T.Tensor((self._worlds, 14), "float32")
        self.data.rest = T.Tensor((self._worlds, self._n, 3), "float32")
        self.data.query_rows = T.Tensor(
            (self._worlds, self._cache_cap, 2), "int32"
        )
        width = (
            T.dynamic("delta_width")
            if curved is None
            else 10
            if analytic
            else 4
            if curved
            else 3
        )
        self.data.search_delta = T.Tensor(
            (self._worlds, self._n, width), "float32"
        )
        self.QueryPlan = T.Tensor(
            (self._worlds, T.dynamic("plan_count"), 2), "int32"
        )
        self.Wide = T.Tensor((self._worlds, self._nn, 2, 8), "int32")
        self.Dop = T.Tensor((self._worlds, self._leaves, 6, 2), "float32")
        self.jobs = Var("jobs", "int32")
        self.predict = Var("predict", "int32")
        self.node_offset = Var("node_offset", "int32")
        self.Leaf = T.Tensor((self._worlds, self._leaves), "int32")
        self.Parents = T.Tensor((self._worlds, self._nn), "int32")
        self.Levels = T.Tensor((self._worlds, self._nn), "int32")
        self.LevelRanges = T.Tensor((self._depth, 2), "int32")

    _total_nodes, _cache_cap = T.dynamic("total_nodes cache_cap")
    _tile = 128
    _query_tile = 16

    @variants((), bind=True, selected=True)
    def parents(self):
        with T.Kernel(
            T.ceildiv(self.Tree.shape[1], 128), self.Tree.shape[0], threads=128
        ) as (
            _block,
            w,
        ):
            for _lane in T.Parallel(128):
                node = _block * 128 + _lane
                if node < self.Tree.shape[1] and self.Tree[w, node, 3] < 0:
                    for side in T.unroll(2):
                        child = self.Tree[w, node, side]
                        if child >= 0:
                            self.Parents[w, child] = node

    @variants(
        *product((0, 1), (False, True), (False, True)),
        policy="grouped_jit",
        bind=True,
        selected=True,
    )
    def group_query(self, kind, curved=False, analytic=False):
        with T.Kernel(
            T.ceildiv((self.jobs), self._query_tile), self._worlds, threads=self._tile
        ) as (
            bx,
            world,
        ):
            tid = T.get_thread_binding()
            lane, group = tid % 8, tid // 8
            query = bx * self._query_tile + group
            mask = T.uint32(255) << ((tid % 32 // 8) * 8)
            Stack = T.alloc_shared((self._query_tile, 80), "int32")
            Projection = T.alloc_shared((self._query_tile, 6, 2), "float32")
            if (
                query < self.jobs
                and self.data.control[world, 0] != 0
                and (
                    kind != 0
                    or query
                    < self.integration.integers[
                        world, Field.collision_vertex_count
                    ]
                )
            ):
                I = view(
                    self.integration.integers,
                    (self._ni,),
                    offset=world * self._ni,
                    dtype="int32",
                )
                F = view(
                    self.integration.scalars,
                    (self._nf,),
                    offset=world * self._nf,
                    dtype="float32",
                )
                Q = view(
                    self.integration.positions,
                    (self._n, 3),
                    offset=world * self._n * 3,
                    dtype="float32",
                )
                Count = view(
                    self.integration.status, (3,), offset=world * 3, dtype="int32"
                )
                motion = MotionBoundsData(
                    I, (self.data.search_delta), world, curved, analytic
                )
                left = (self.QueryPlan)[world, query, 0]
                own = (self.QueryPlan)[world, query, 1] - 1 if kind == 1 else -1
                dirty = T.alloc_var("int32", init=0)
                for h in T.unroll(1 if kind == 0 else 2):
                    v = (
                        left
                        if kind == 0
                        else I[I[Field.surface_edge_indices] + left * 4 + h + 2]
                    )
                    dirty = T.max(dirty, (self.data.vertex_dirty)[world, v])
                if kind == 1:
                    dirty = T.max(
                        dirty, (self.data.node_dirty)[world, (self.node_offset) + own]
                    )
                low = T.alloc_var("float32", init=T.infinity("float32"))
                high = T.alloc_var("float32", init=-T.infinity("float32"))
                if lane < 3:
                    if kind == 0:
                        end = T.if_then_else(
                            (self.predict) != 0,
                            F[I[Field.inertia] + left * 3 + lane],
                            Q[left, lane]
                            + (self.data.search_delta)[world, left, lane],
                        )
                        low = search_bound(motion, left, lane, 0, Q[left, lane], end)
                        high = search_bound(motion, left, lane, 1, Q[left, lane], end)
                    else:
                        low = (self.Bounds)[world, own, 0, lane]
                        high = (self.Bounds)[world, own, 1, lane]
                if lane < 6:
                    extent = T.alloc_local((2,), "float32")
                    if kind == 0:
                        diagonal_bounds(
                            motion, Q, F, left, lane, (self.predict), extent
                        )
                    else:
                        extent[0] = (self.Dop)[world, left, lane, 0]
                        extent[1] = (self.Dop)[world, left, lane, 1]
                    pad = 2 * (
                        (self.integration.settings)[world, 1]
                        + 2 * (self.data.slack)
                    )
                    Projection[group, lane, 0] = extent[0] - pad
                    Projection[group, lane, 1] = extent[1] + pad
                T.sync_warp(mask)
                top = T.alloc_var("int32", init=0)
                node = T.alloc_var("int32", init=0)
                while node >= 0:
                    child = (self.Wide)[world, node, 0, lane]
                    hit = T.alloc_var("bool", init=child >= 0)
                    right = T.alloc_var("int32", init=-1)
                    if child >= 0:
                        right = (self.Wide)[world, node, 1, lane]
                        if (
                            dirty == 0
                            and (self.data.node_dirty)[
                                world, (self.node_offset) + child
                            ]
                            == 0
                        ):
                            hit = False
                        if kind == 1:
                            escape = T.if_then_else(right >= 0, child + 1, -right - 1)
                            if escape <= own + 1:
                                hit = False
                    for k in T.unroll(3):
                        lo = T.shfl_sync(low, k, 8, mask=mask)
                        hi = T.shfl_sync(high, k, 8, mask=mask)
                        if hit:
                            lower = (self.Bounds)[world, child, 0, k]
                            upper = (self.Bounds)[world, child, 1, k]
                            scale = T.max(1.0, T.max(T.abs(lo), T.abs(hi)))
                            if kind == 1:
                                scale = T.max(scale, T.max(T.abs(lower), T.abs(upper)))
                            pad = (
                                (self.integration.settings)[world, 1]
                                + 2 * (self.data.slack)
                                + 1e-6 * scale
                            )
                            if lo > upper + pad or hi < lower - pad:
                                hit = False
                    valid = T.alloc_var("bool", init=hit and right >= 0)
                    if valid:
                        ids = T.alloc_local((4,), "int32")
                        mesh_ids(I, kind, left, right, ids)
                        ownership = T.alloc_local((2,), "int32")
                        pair_ownership(I, ids, ownership)
                        valid = ownership[0] == 0
                        if analytic:
                            eligible = shape_pair_eligible(kind, left, right, I)
                            valid = valid and eligible
                        for a in T.unroll(1 if kind == 0 else 2):
                            for b in T.unroll(1 if kind == 0 else 2, 4):
                                if ids[a] == ids[b]:
                                    valid = False
                        if valid:
                            for axis in T.unroll(6):
                                extent = T.alloc_local((2,), "float32")
                                for side in T.vectorized(2):
                                    extent[side] = (self.Dop)[world, right, axis, side]
                                if (
                                    Projection[group, axis, 0] > extent[1]
                                    or Projection[group, axis, 1] < extent[0]
                                ):
                                    valid = False
                    bits = (
                        T.ballot_sync(valid, mask) >> ((tid % 32 // 8) * 8)
                    ) & T.uint32(255)
                    rank = T.popcount(bits & ((T.uint32(1) << lane) - T.uint32(1)))
                    if bits != 0:
                        start = T.alloc_var("int32", init=0)
                        if lane == 0:
                            start = T.atomic_add(
                                (self.data.query_sizes)[world],
                                T.popcount(bits),
                                return_prev=True,
                            )
                        start = T.shfl_sync(start, 0, 8, mask=mask)
                        if valid:
                            if start + rank < self._cache_cap:
                                (self.data.query_rows)[world, start + rank, 0] = (
                                    left if kind == 0 else own
                                )
                                (self.data.query_rows)[world, start + rank, 1] = (
                                    right if kind == 0 else child
                                )
                            else:
                                T.atomic_or(Count[2], 5)
                    branch = hit and right < 0
                    branches = (
                        T.ballot_sync(branch, mask) >> ((tid % 32 // 8) * 8)
                    ) & T.uint32(255)
                    rank = T.popcount(branches & ((T.uint32(1) << lane) - T.uint32(1)))
                    if branch:
                        if top + rank < 80:
                            Stack[group, top + rank] = child
                        else:
                            T.atomic_or(Count[2], 5)
                    top += T.popcount(branches)
                    T.sync_warp(mask)
                    if top > 0 and top <= 80:
                        top -= 1
                        node = Stack[group, top]
                    else:
                        node = -1

    @partialmethod
    @T.macro
    def edge_direction(self, ids, direction, own_node, node, world, accepted):
        I = leading_slice(self.integration.integers, world)
        F = leading_slice(self.integration.scalars, world)
        Q = leading_slice(self.integration.positions, world)
        Delta = self.data.search_delta
        target_node = node if direction == 0 else own_node
        dirty = T.alloc_var(
            "int32",
            init=self.data.node_dirty[
                world, self._total_nodes - self._nn + target_node
            ],
        )
        for h in T.unroll(2):
            v = ids[2 * direction + h]
            dirty = T.max(dirty, self.data.vertex_dirty[world, v])
        accepted[0] = T.int32(dirty != 0)
        for k in T.serial(3):
            lower = T.alloc_var("float32", init=T.infinity("float32"))
            upper = T.alloc_var("float32", init=-T.infinity("float32"))
            for h in T.unroll(2):
                v = ids[2 * direction + h]
                future = T.if_then_else(
                    self.predict != 0,
                    F[I[Field.inertia] + v * 3 + k],
                    Q[v, k] + Delta[world, v, k],
                )
                bend = Delta[world, v, 3] if Delta.shape[2] >= 4 else 0.0
                lower = T.min(lower, T.min(Q[v, k], future) - bend)
                upper = T.max(upper, T.max(Q[v, k], future) + bend)
            margin = self.integration.settings[world, 1]
            slack = self.data.slack
            if lower > self.Bounds[
                world, target_node, 1, k
            ] + margin + 2 * slack + 1e-6 * T.max(
                1.0, T.abs(lower)
            ) or upper < self.Bounds[
                world, target_node, 0, k
            ] - margin - 2 * slack - 1e-6 * T.max(1.0, T.abs(upper)):
                accepted[0] = 0

    @partialmethod
    @T.macro
    def separating_gap(self, kind, ids, Q, normal, gap, scale):
        values = T.alloc_local((4,), "float32")
        scale[0] = 1.0
        for h in T.unroll(4):
            values[h] = 0.0
            for k in T.unroll(3):
                values[h] += Q[ids[h], k] * normal[k]
                scale[0] = T.max(scale[0], T.abs(Q[ids[h], k]))
        projected_gap(kind, values, gap)

    @partialmethod
    @T.macro
    def filter(self, world, kind, left, right, analytic=False):
        integers = leading_slice(self.integration.integers, world)
        scalars = leading_slice(self.integration.scalars, world)
        positions = leading_slice(self.integration.positions, world)
        rest = leading_slice(self.data.rest, world)
        count = leading_slice(self.integration.status, world)
        settings = leading_slice(self.integration.settings, world)
        ids = T.alloc_local((4,), "int32")
        mesh_ids(integers, kind, left, right, ids)
        radius = T.alloc_local((1,), "float32")
        local_pair_radius(
            kind,
            left,
            right,
            integers,
            self.data.cache_motion,
            world,
            settings[1],
            radius,
            analytic=analytic,
        )
        ownership = T.alloc_local((2,), "int32")
        pair_ownership(integers, ids, ownership)
        eligible = (
            shape_pair_eligible(kind, left, right, integers) if analytic else True
        )
        valid = T.alloc_var("int32", init=T.int32(ownership[0] == 0 and eligible))
        for a in T.unroll(1 if kind == 0 else 2):
            for b in T.unroll(1 if kind == 0 else 2, 4):
                if ids[a] == ids[b]:
                    valid = 0
        if valid != 0 and ownership[1] != 0 and settings[8] > 0:
            xr = T.alloc_local((4, 3), "float32")
            weights = T.alloc_local((4,), "float32")
            normal = T.alloc_local((3,), "float32")
            distance = T.alloc_local((1,), "float32")
            for h in T.unroll(4):
                for k in T.unroll(3):
                    xr[h, k] = rest[ids[h], k]
            pair_geometry(
                kind,
                xr,
                weights,
                normal,
                distance,
                scalars[integers[Field.dat_eps]],
            )
            if distance[0] < settings[8]:
                valid = 0
        axis = T.alloc_local((3,), "float32")
        if valid != 0:
            x = T.alloc_local((4, 3), "float32")
            weights_now = T.alloc_local((4,), "float32")
            distance_now, gap, scale = local_arrays(3, (1,), "float32")
            for h in T.unroll(4):
                for k in T.unroll(3):
                    x[h, k] = positions[ids[h], k]
            sa = vertex_shape(integers, ids[0]) if analytic else -1
            sb = vertex_shape(integers, ids[1]) if analytic else -1
            if analytic and kind == 0 and (sa >= 0 or sb >= 0):
                for k in T.unroll(3):
                    axis[k] = x[0, k] - x[1, k]
                norm2 = dot(axis, axis)
                for k in T.unroll(3):
                    axis[k] /= T.max(T.sqrt(norm2), 1e-30)
            else:
                pair_geometry(
                    kind,
                    x,
                    weights_now,
                    axis,
                    distance_now,
                    scalars[integers[Field.dat_eps]],
                )
            for k in T.unroll(3):
                axis[k] = T.if_then_else(
                    T.abs(axis[k]) < T.infinity("float32"), axis[k], 0.0
                )
            self.separating_gap(kind, ids, positions, axis, gap, scale)
            length = T.sqrt(dot(axis, axis))
            one_norm = T.abs(axis[0]) + T.abs(axis[1]) + T.abs(axis[2])
            if self.predict == 0 and gap[0] > radius[
                0
            ] * length + 2 * self.data.slack * one_norm + 1e-06 * scale[0] * T.max(
                1.0, one_norm
            ):
                valid = 0
        if valid != 0:
            row = T.alloc_var("int32", init=0)
            counter = view(self.data.control, (6,), offset=world * 6, dtype="int32")
            reserved = T.alloc_local((1,), "int32")
            warp_increment(counter, 1, reserved)
            row = reserved[0]
            if row < self.data.Raw.shape[1]:
                primary = T.if_then_else(kind == 0, right, self.data.triangles + left)
                self.data.Raw[world, row, 3] = T.if_then_else(kind == 0, left, right)
                self.data.Queue[world, row, 0] = primary
                self.data.Queue[world, row, 1] = T.atomic_add(
                    self.data.Counts[world, primary], 1, return_prev=True
                )
                for k in T.unroll(3):
                    self.data.Raw[world, row, k] = T.reinterpret(axis[k], "int32")
            else:
                T.atomic_or(count[2], 5)

    @variants(
        (0, 128, False),
        (1, 128, False),
        (0, 128, True),
        (1, 128, True),
        bind=True,
        selected=True,
    )
    def group_pair_filter(self, kind, tile=128, analytic=False):
        with T.Kernel((self.jobs), self._worlds) as (bx, world):
            I = leading_slice(self.integration.integers, world)
            F = leading_slice(self.integration.scalars, world)
            Q = leading_slice(self.integration.positions, world)
            Tree = view(
                self.Tree, (self._nn, 4), offset=world * self._nn * 4, dtype="int32"
            )
            Bounds = view(
                self.Bounds,
                (self._nn, 2, 3),
                offset=world * self._nn * 6,
                dtype="float32",
            )
            for step in T.serial(
                T.ceildiv(
                    T.min((self.data.query_sizes)[world], self._cache_cap)
                    * (2 if kind == 1 else 1),
                    (self.jobs) * tile,
                )
            ):
                for j in T.Parallel(tile):
                    row = (step * (self.jobs) + bx) * tile + j
                    if row < T.min((self.data.query_sizes)[world], self._cache_cap) * (
                        2 if kind == 1 else 1
                    ):
                        left = T.alloc_var(
                            "int32",
                            init=(self.data.query_rows)[
                                world, row // (2 if kind == 1 else 1), 0
                            ],
                        )
                        right = T.alloc_var(
                            "int32",
                            init=(self.data.query_rows)[
                                world, row // (2 if kind == 1 else 1), 1
                            ],
                        )
                        accepted = T.alloc_local((1,), "int32")
                        accepted[0] = 1
                        if kind == 1:
                            own_node = T.alloc_var("int32", init=left)
                            node = T.alloc_var("int32", init=right)
                            left = Tree[own_node, 3]
                            right = Tree[node, 3]
                            ids = T.alloc_local((4,), "int32")
                            for h in T.unroll(2):
                                ids[h] = I[
                                    I[Field.surface_edge_indices] + 4 * left + h + 2
                                ]
                                ids[h + 2] = I[
                                    I[Field.surface_edge_indices] + 4 * right + h + 2
                                ]
                            self.edge_direction(
                                ids, row % 2, own_node, node, world, accepted
                            )
                            original_left = T.alloc_var("int32", init=left)
                            left = T.if_then_else(row % 2 == 0, left, right)
                            right = T.if_then_else(row % 2 == 0, right, original_left)
                        if accepted[0] != 0:
                            self.filter(world, kind, left, right, analytic)

    _leaves, _depth = T.dynamic("leaves depth")
    _padded = T.ceildiv(_nn, 32) * 32

    @partialmethod
    @T.macro
    def dirty_leaf(self, state, kind, primitive):
        I = state.integers
        changed = T.alloc_var("int32", init=0)
        for h in T.unroll(3 if kind == 0 else 2):
            vertex = (
                I[I[Field.surface_tri_indices] + primitive * 3 + h]
                if kind == 0
                else I[I[Field.surface_edge_indices] + primitive * 4 + h + 2]
            )
            changed = T.max(changed, self.data.vertex_dirty[state.world, vertex])
        return changed

    @partialmethod
    @T.macro
    def grow_leaf_geometry(self, state, node, kind, primitive, lo, hi):
        I = state.integers
        world = state.world
        positions = leading_slice(self.integration.positions, world)
        update_leaf_dop(
            kind,
            primitive,
            state,
            positions,
            None,
            0,
            self.Dop,
            False,
            self.data.slack,
        )
        outside = T.alloc_var("int32", init=0)
        for k in T.unroll(3):
            lo[k] = T.infinity("float32")
            hi[k] = -T.infinity("float32")
            for h in T.unroll(3 if kind == 0 else 2):
                v = (
                    I[I[Field.surface_tri_indices] + primitive * 3 + h]
                    if kind == 0
                    else I[I[Field.surface_edge_indices] + primitive * 4 + h + 2]
                )
                x = positions[v, k]
                end = x + state.displacement[world, v, k]
                lo[k] = T.min(lo[k], search_bound(state, v, k, 0, x, end))
                hi[k] = T.max(hi[k], search_bound(state, v, k, 1, x, end))
            if (
                lo[k] < self.Bounds[world, node, 0, k]
                or hi[k] > self.Bounds[world, node, 1, k]
            ):
                outside = 1
            lo[k] -= self.data.slack
            hi[k] += self.data.slack
        return outside

    @variants(
        *(
            (kind, 128, curved, analytic)
            for kind, curved, analytic in product((0, 1), (False, True), (False, True))
        ),
        bind=True,
        selected=True,
    )
    def query_grow_warp(self, kind, tile=128, curved=False, analytic=False):
        AllI = view(
            self.integration.integers, (self._worlds * self._ni,), dtype="int32"
        )
        Tree = view(self.Tree, (self._worlds * self._nn, 4), dtype="int32")
        Bounds = view(self.Bounds, (self._worlds * self._nn, 2, 3), dtype="float32")
        SignedBounds = view(self.Bounds, (self._worlds * self._nn, 2, 3), dtype="int32")
        UnsignedBounds = view(
            self.Bounds, (self._worlds * self._nn, 2, 3), dtype="uint32"
        )
        Leaf = view(self.Leaf, (self._worlds * self._leaves,), dtype="int32")
        with T.Kernel(T.ceildiv(self._leaves, tile), self._worlds, threads=tile) as (
            bx,
            world,
        ):
            if bx == 0:
                (self.data.query_sizes)[world] = 0
            I = view(AllI, (self._ni,), offset=world * self._ni, dtype="int32")
            bounds_state = MotionBoundsData(
                I, (self.data.search_delta), world, curved, analytic
            )
            for j in T.Parallel(tile):
                item = bx * tile + j
                if item < self._leaves and (self.data.control)[world, 0] != 0:
                    node = T.alloc_var("int32", init=Leaf[world * self._leaves + item])
                    primitive = Tree[world * self._nn + node, 3]
                    changed = self.dirty_leaf(bounds_state, kind, primitive)
                    if changed != 0:
                        lo, hi = local_arrays(2)
                        outside = self.grow_leaf_geometry(
                            bounds_state, node, kind, primitive, lo, hi
                        )
                        # One thread owns this leaf; atomics are only needed
                        # above it, where different leaves can meet.
                        (self.data.node_dirty)[world, (self.node_offset) + node] = 1
                        if outside != 0:
                            for k in T.unroll(3):
                                lo[k] = T.min(
                                    Bounds[world * self._nn + node, 0, k], lo[k]
                                )
                                hi[k] = T.max(
                                    Bounds[world * self._nn + node, 1, k], hi[k]
                                )
                                Bounds[world * self._nn + node, 0, k] = lo[k]
                                Bounds[world * self._nn + node, 1, k] = hi[k]
                        node = (self.Parents)[world, node]
                        while node >= 0:
                            T.atomic_or(
                                (self.data.node_dirty)[
                                    world, (self.node_offset) + node
                                ],
                                1,
                            )
                            if outside != 0:
                                for k in T.unroll(3):
                                    # IEEE float order: positive bits use signed
                                    # order; negative bits use reversed unsigned
                                    # order. Test sign bits to include signed zero.
                                    low_bits = T.reinterpret(lo[k], "int32")
                                    high_bits = T.reinterpret(hi[k], "int32")
                                    if low_bits >= 0:
                                        T.atomic_min(
                                            SignedBounds[world * self._nn + node, 0, k],
                                            low_bits,
                                        )
                                    else:
                                        T.atomic_max(
                                            UnsignedBounds[
                                                world * self._nn + node, 0, k
                                            ],
                                            T.reinterpret(lo[k], "uint32"),
                                        )
                                    if high_bits >= 0:
                                        T.atomic_max(
                                            SignedBounds[world * self._nn + node, 1, k],
                                            high_bits,
                                        )
                                    else:
                                        T.atomic_min(
                                            UnsignedBounds[
                                                world * self._nn + node, 1, k
                                            ],
                                            T.reinterpret(hi[k], "uint32"),
                                        )
                            node = (self.Parents)[world, node]

    @partialmethod
    @T.macro
    def grow_level(self, Box, Flags, world, level, packed):
        count, start = self.LevelRanges[level, 0], self.LevelRanges[level, 1]
        for entry in T.Parallel(T.ceildiv(count, 32) * 32):
            parent_node = T.alloc_var("int32", init=entry)
            if packed:
                if entry < count:
                    parent_node = self.Levels[world, start + entry]
            if (
                entry < count
                and parent_node < self._nn
                and (packed or self.Levels[world, parent_node] == level)
            ):
                child_a = self.Tree[world, parent_node, 0]
                child_b = self.Tree[world, parent_node, 1]
                for k in T.unroll(3):
                    Box[parent_node, 0, k] = T.min(
                        Box[parent_node, 0, k],
                        T.min(Box[child_a, 0, k], Box[child_b, 0, k]),
                    )
                    Box[parent_node, 1, k] = T.max(
                        Box[parent_node, 1, k],
                        T.max(Box[child_a, 1, k], Box[child_b, 1, k]),
                    )
                Flags[parent_node] = (
                    Flags[parent_node] | Flags[child_a] | Flags[child_b]
                )
        T.sync_threads()

    @variants(
        (0, True, True, False),
        (1, True, True, False),
        (0, True, True, True),
        (1, True, True, True),
        (0, False, True, False),
        (1, False, True, False),
        policy="grouped_jit",
        bind=True,
        selected=True,
    )
    def query_grow_small(self, kind, curved=False, packed=True, analytic=False):
        AllI = view(
            self.integration.integers, (self._worlds * self._ni,), dtype="int32"
        )
        Tree = view(self.Tree, (self._worlds * self._nn, 4), dtype="int32")
        Leaf = view(self.Leaf, (self._worlds * self._leaves,), dtype="int32")
        Bounds = view(self.Bounds, (self._worlds * self._nn, 2, 3), dtype="float32")
        with T.Kernel(self._worlds, threads=128) as world:
            Box = T.alloc_shared((self._padded, 2, 3), "float32")
            Flags = T.alloc_shared((self._padded,), "int32")
            for once in T.Parallel(1):
                (self.data.query_sizes)[world] = 0
            if (self.data.control)[world, 0] != 0:
                for node, side, k in T.Parallel(self._padded, 2, 3):
                    Box[node, side, k] = T.if_then_else(
                        node < self._nn, Bounds[world * self._nn + node, side, k], 0.0
                    )
                for node in T.Parallel(self._padded):
                    Flags[node] = T.if_then_else(
                        node < self._nn,
                        (self.data.node_dirty)[world, (self.node_offset) + node],
                        0,
                    )
                T.sync_threads()
                I = view(AllI, (self._ni,), offset=world * self._ni, dtype="int32")
                bounds_state = MotionBoundsData(
                    I, (self.data.search_delta), world, curved, analytic
                )
                for item in T.Parallel(self._leaves):
                    if item < self._leaves and (self.data.control)[world, 0] != 0:
                        leaf_node = T.alloc_var(
                            "int32", init=Leaf[world * self._leaves + item]
                        )
                        primitive = Tree[world * self._nn + leaf_node, 3]
                        changed = self.dirty_leaf(bounds_state, kind, primitive)
                        if changed != 0:
                            lo, hi = local_arrays(2)
                            outside = self.grow_leaf_geometry(
                                bounds_state, leaf_node, kind, primitive, lo, hi
                            )
                            Flags[leaf_node] = 1
                            if outside != 0:
                                for k in T.unroll(3):
                                    Box[leaf_node, 0, k] = T.min(
                                        Box[leaf_node, 0, k], lo[k]
                                    )
                                    Box[leaf_node, 1, k] = T.max(
                                        Box[leaf_node, 1, k], hi[k]
                                    )
                T.sync_threads()
                for level in T.serial(1, self._depth):
                    self.grow_level(
                        Box,
                        Flags,
                        world,
                        level,
                        packed,
                    )
                for node, side, k in T.Parallel(self._padded, 2, 3):
                    if node < self._nn:
                        Bounds[world * self._nn + node, side, k] = Box[node, side, k]
                for node in T.Parallel(self._padded):
                    if node < self._nn:
                        (self.data.node_dirty)[world, (self.node_offset) + node] = (
                            Flags[node]
                        )

    @variants(
        *(
            (kind, leaf, 128, curved, analytic, clear)
            for kind, leaf, curved, analytic, clear in product(
                (0, 1), (True, False), (True, False), (False, True), (False, True)
            )
        ),
        bind=True,
        selected=True,
    )
    def refit(
        self, kind, leaf, tile=128, curved=False, analytic=False, clear_query=False
    ):
        AllI = view(
            self.integration.integers, (self._worlds * self._ni,), dtype="int32"
        )
        AllF = view(
            self.integration.scalars, (self._worlds * self._nf,), dtype="float32"
        )
        AllQ = view(
            self.integration.positions,
            (self._worlds * self._n, 3),
            dtype="float32",
        )
        AllTree = view(self.Tree, (self._worlds * self._nn, 4), dtype="int32")
        AllBounds = view(self.Bounds, (self._worlds * self._nn, 2, 3), dtype="float32")
        AllLevel = view(self.ArgAllLevel, (self._worlds * self._count,), dtype="int32")
        with T.Kernel(T.ceildiv(self._count, tile), self._worlds) as (bx, world):
            if clear_query and bx == 0:
                self.data.query_sizes[world] = 0
            I = view(AllI, (self._ni,), offset=world * self._ni, dtype="int32")
            bounds_state = MotionBoundsData(
                I, self.data.search_delta, world, curved, analytic
            )
            F = view(AllF, (self._nf,), offset=world * self._nf, dtype="float32")
            Q = view(AllQ, (self._n, 3), offset=world * (self._n * 3), dtype="float32")
            Tree = view(
                AllTree, (self._nn, 4), offset=world * (self._nn * 4), dtype="int32"
            )
            Level = view(
                AllLevel, (self._count,), offset=world * self._count, dtype="int32"
            )
            Bounds = view(
                AllBounds,
                (self._nn, 2, 3),
                offset=world * (self._nn * 2 * 3),
                dtype="float32",
            )
            for j in T.Parallel(tile):
                index = bx * tile + j
                if index < self._count:
                    node = T.alloc_var("int32", init=Level[index])
                    if leaf and clear_query:
                        update_leaf_dop(
                            kind,
                            Tree[node, 3],
                            bounds_state,
                            Q,
                            F,
                            self.predict,
                            self.Dop,
                            True,
                            0.0,
                        )
                    for k in T.unroll(3):
                        if leaf:
                            primitive = T.alloc_var("int32", init=Tree[node, 3])
                            lo = T.alloc_var("float32", init=T.infinity("float32"))
                            hi = T.alloc_var("float32", init=-T.infinity("float32"))
                            for h in T.unroll(3 if kind == 0 else 2):
                                vertex = T.alloc_var(
                                    "int32",
                                    init=I[
                                        I[Field.surface_tri_indices] + primitive * 3 + h
                                    ]
                                    if kind == 0
                                    else I[
                                        I[Field.surface_edge_indices]
                                        + primitive * 4
                                        + h
                                        + 2
                                    ],
                                )
                                future = T.alloc_var(
                                    "float32",
                                    init=T.if_then_else(
                                        self.predict != 0,
                                        F[I[Field.inertia] + vertex * 3 + k],
                                        Q[vertex, k]
                                        + self.data.search_delta[world, vertex, k],
                                    ),
                                )
                                lo = T.min(
                                    lo,
                                    search_bound(
                                        bounds_state, vertex, k, 0, Q[vertex, k], future
                                    ),
                                )
                                hi = T.max(
                                    hi,
                                    search_bound(
                                        bounds_state, vertex, k, 1, Q[vertex, k], future
                                    ),
                                )
                            Bounds[node, 0, k] = lo
                            Bounds[node, 1, k] = hi
                        else:
                            a = T.alloc_var("int32", init=Tree[node, 0])
                            b = T.alloc_var("int32", init=Tree[node, 1])
                            Bounds[node, 0, k] = T.min(Bounds[a, 0, k], Bounds[b, 0, k])
                            Bounds[node, 1, k] = T.max(Bounds[a, 1, k], Bounds[b, 1, k])




globals().update(export_methods(SearchPagesAlgo, SearchCoverageAlgo, SearchTreeAlgo))
