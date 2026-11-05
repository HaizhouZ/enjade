# ruff: noqa: E741
"""Stable median BVH topology and immutable query scheduling, on device."""

from __future__ import annotations

import tilelang.language as T
from tvm.tirx import Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.fields import Field
from vertex_lab.common.preparation import block_sort
from vertex_lab.contact.data import QueryPlanData, TreeBuildData

class TreeBuildAlgo(TreeBuildData):
    """Own scratch and outputs for one stable median BVH build."""

    _vertices: Var
    _leaves: Var
    _arity: Var
    _nodes: Var
    _heap: Var
    _jobs: Var
    _aot_prune_unused: bool = True

    def __init__(self):
        self._vertices, self._leaves, self._arity = T.dynamic(
            "vertices leaves arity"
        )
        self._nodes, self._heap, self._jobs = T.dynamic("nodes heap jobs")
        self.Rest = T.Tensor((self._vertices, 3), "float32")
        self.Primitives = T.Tensor((self._leaves, self._arity), "int32")
        self.Centers = T.Tensor((self._leaves, 3), "float32")
        self.Current = T.Tensor((self._leaves,), "int32")
        self.Queue = T.Tensor((self._heap, 3), "int32")
        self.Tree = T.Tensor((self._nodes, 4), "int32")
        self.LevelMap = T.Tensor((self._nodes,), "int32")
        self.Keys = T.Tensor((self._leaves, 2), "uint32")
        self.level = Var("level", "int32")
        self.jobs = Var("jobs", "int32")
        self.local_sort = Var("local_sort", "int32")
        self.internal_offset = Var("internal_offset", "int32")
        self.last_internal = Var("last_internal", "int32")

    @variants((), bind=True, selected=True)
    def centers(self):
        with T.Kernel(T.ceildiv(self._leaves, 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                i = _block * 128 + _lane
                if i < self._leaves:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        for c in T.serial(self._arity):
                            value += self.Rest[self.Primitives[i, c], k]
                        self.Centers[i, k] = T.ieee_fdiv(value, T.float32(self._arity))

    @variants((), bind=True, selected=True)
    def bvh_level(self):
        with T.Kernel(self.jobs, threads=128) as job:
            q = (1 << self.level) - 1 + job
            if self.Queue[q, 0] >= 0:
                first, last, node = (
                    self.Queue[q, 0],
                    self.Queue[q, 1],
                    self.Queue[q, 2],
                )
                size = last - first
                minimum = T.alloc_fragment((3, 128), "float32")
                maximum = T.alloc_fragment((3, 128), "float32")
                low_fragment = T.alloc_fragment((3,), "float32")
                low = T.alloc_shared((3,), "float32")
                high_fragment = T.alloc_fragment((3,), "float32")
                high = T.alloc_shared((3,), "float32")
                axis = T.alloc_shared((1,), "int32")
                T.fill(minimum, T.infinity("float32"))
                T.fill(maximum, -T.infinity("float32"))
                for block in T.serial(T.ceildiv(size, 128)):
                    for k, lane in T.Parallel(3, 128):
                        row = first + block * 128 + lane
                        if row < last:
                            value = self.Centers[self.Current[row], k]
                            minimum[k, lane] = T.min(minimum[k, lane], value)
                            maximum[k, lane] = T.max(maximum[k, lane], value)
                T.reduce_min(minimum, low_fragment, dim=1)
                T.reduce_max(maximum, high_fragment, dim=1)
                T.copy(low_fragment, low)
                T.copy(high_fragment, high)
                T.sync_threads()
                for once in T.Parallel(1):
                    axis[0] = 0
                    extent = T.alloc_var("float32", init=high[0] - low[0])
                    for k in T.unroll(1, 3):
                        if high[k] - low[k] > extent:
                            extent = high[k] - low[k]
                            axis[0] = k
                    self.Tree[node, 0], self.Tree[node, 1], self.Tree[node, 3] = (
                        -1,
                        -1,
                        -1,
                    )
                    self.Tree[node, 2] = node + 2 * size - 1
                    if size == 1:
                        self.Tree[node, 3] = self.Current[first]
                        self.LevelMap[first] = node
                    else:
                        rank = T.if_then_else(
                            self.level == self.last_internal, first - job, job
                        )
                        self.LevelMap[self.internal_offset + rank] = node
                        middle = first + size // 2
                        self.Tree[node, 0], self.Tree[node, 1] = (
                            node + 1,
                            node + 2 * (size // 2),
                        )
                        (
                            self.Queue[2 * q + 1, 0],
                            self.Queue[2 * q + 1, 1],
                            self.Queue[2 * q + 1, 2],
                        ) = (first, middle, node + 1)
                        (
                            self.Queue[2 * q + 2, 0],
                            self.Queue[2 * q + 2, 1],
                            self.Queue[2 * q + 2, 2],
                        ) = (middle, last, node + 2 * (size // 2))
                T.sync_threads()
                for block in T.serial(T.ceildiv(size, 128)):
                    for lane in T.Parallel(128):
                        row = first + block * 128 + lane
                        if row < last:
                            value = self.Centers[self.Current[row], axis[0]]
                            bits = T.reinterpret(
                                T.if_then_else(value == 0, T.float32(0), value),
                                "uint32",
                            )
                            ordered = T.if_then_else(
                                bits >> T.uint32(31) != 0,
                                T.bitwise_not(bits),
                                bits ^ T.uint32(2147483648),
                            )
                            self.Keys[row, 0] = T.Cast("uint32", first)
                            self.Keys[row, 1] = T.if_then_else(
                                size > 1, ordered, T.uint32(0)
                            )
                T.sync_threads()
                if self.local_sort != 0:
                    indices = T.alloc_shared((128,), "int32")
                    identities = T.alloc_shared((128,), "int32")
                    for lane in T.Parallel(128):
                        indices[lane] = T.if_then_else(
                            first + lane < last, first + lane, self._leaves
                        )
                    T.sync_threads()
                    block_sort(self.Keys, indices)
                    for lane in T.Parallel(128):
                        if first + lane < last:
                            identities[lane] = self.Current[indices[lane]]
                    T.sync_threads()
                    for lane in T.Parallel(128):
                        if first + lane < last:
                            self.Current[first + lane] = identities[lane]


class QueryPlanAlgo(QueryPlanData):
    """Own the per-world scratch and final result of one query-plan build."""

    _ni: Var
    _nodes: Var
    _leaves: Var
    _vertices: Var
    _queries: Var
    _lanes: int
    _aot_prune_unused: bool = True

    _aot_variant_state = True

    def __init__(self, data=None, *, kind=0):
        self._ni, self._nodes, self._leaves, self._vertices, self._queries = (
            T.dynamic("ni nodes leaves n queries")
        )
        self._lanes = 8 if kind == 0 else 2
        self.I = T.Tensor((self._ni,), "int32")
        self.Tree = T.Tensor((self._nodes, 4), "int32")
        self.Leaves = T.Tensor((self._leaves,), "int32")
        self.Rest = T.Tensor((self._vertices, 3), "float32")
        self.Rank = T.Tensor((self._vertices,), "int32")
        self.Extent = T.Tensor((4,), "float32")
        self.Keys = T.Tensor((self._queries, 4), "uint32")
        self.Order = T.Tensor((self._queries,), "int32")
        self.Plan = T.Tensor((self._queries + self._lanes, 2), "int32")
        self.leaves = Var("leaves", "int32")

    @variants((), bind=True, selected=True)
    def leaf_ranks(self):
        with T.Kernel(T.ceildiv(self._leaves, 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                row = _block * 128 + _lane
                if row < self._leaves:
                    triangle = self.Tree[self.Leaves[row], 3]
                    for k in T.unroll(3):
                        vertex = self.I[
                            self.I[Field.surface_tri_indices] + 3 * triangle + k
                        ]
                        T.atomic_min(self.Rank[vertex], row)

    @variants((), bind=True, selected=True)
    def query_extent(self):
        with T.Kernel(1, threads=128):
            lo = T.alloc_fragment((3, 128), "float32")
            hi = T.alloc_fragment((3, 128), "float32")
            low_fragment = T.alloc_fragment((3,), "float32")
            low = T.alloc_shared((3,), "float32")
            high_fragment = T.alloc_fragment((3,), "float32")
            high = T.alloc_shared((3,), "float32")
            T.fill(lo, T.infinity("float32"))
            T.fill(hi, -T.infinity("float32"))
            for block in T.serial(T.ceildiv(self.I[Field.collision_vertex_count], 128)):
                for k, lane in T.Parallel(3, 128):
                    row = block * 128 + lane
                    if row < self.I[Field.collision_vertex_count]:
                        vertex = self.I[self.I[Field.collision_vertices] + row]
                        value = T.float32(self.Rest[vertex, k])
                        lo[k, lane], hi[k, lane] = (
                            T.min(lo[k, lane], value),
                            T.max(hi[k, lane], value),
                        )
            T.reduce_min(lo, low_fragment, dim=1)
            T.reduce_max(hi, high_fragment, dim=1)
            T.copy(low_fragment, low)
            T.copy(high_fragment, high)
            T.sync_threads()
            for once in T.Parallel(1):
                self.Extent[3] = 0
                for k in T.unroll(3):
                    self.Extent[k] = low[k]
                    self.Extent[3] = T.max(self.Extent[3], high[k] - low[k])

    @variants((), bind=True, selected=True)
    def query_keys(self):
        with T.Kernel(T.ceildiv(self._queries, 128), threads=128) as _block:
            for _lane in T.Parallel(128):
                row = _block * 128 + _lane
                if row < self._queries and row < self.I[Field.collision_vertex_count]:
                    vertex = self.I[self.I[Field.collision_vertices] + row]
                    code = T.alloc_var("uint64", init=T.uint64(0))
                    if self.Rank[vertex] >= self.leaves and self.Extent[3] > 0:
                        for k in T.unroll(3):
                            relative = (
                                T.float32(self.Rest[vertex, k]) - self.Extent[k]
                            ) / self.Extent[3]
                            bits = T.alloc_var(
                                "uint64",
                                init=T.Cast(
                                    "uint64",
                                    T.floor(relative * T.float32((1 << 21) - 1)),
                                ),
                            )
                            bits = (bits | bits << T.uint64(32)) & T.uint64(
                                8725724278095871
                            )
                            bits = (bits | bits << T.uint64(16)) & T.uint64(
                                8725728556220671
                            )
                            bits = (bits | bits << T.uint64(8)) & T.uint64(
                                1157144660301377551
                            )
                            bits = (bits | bits << T.uint64(4)) & T.uint64(
                                1207822528635744451
                            )
                            bits = (bits | bits << T.uint64(2)) & T.uint64(
                                1317624576693539401
                            )
                            code = code | bits << T.Cast("uint64", k)
                    self.Keys[row, 0] = T.Cast("uint32", self.Rank[vertex])
                    self.Keys[row, 1], self.Keys[row, 2] = (
                        T.Cast("uint32", code >> T.uint64(32)),
                        T.Cast("uint32", code & T.uint64(4294967295)),
                    )
                    self.Keys[row, 3] = T.Cast("uint32", vertex)
                elif row < self._queries:
                    for k in T.unroll(4):
                        self.Keys[row, k] = T.uint32(4294967295)

    @variants((0,), (1,), bind=True, selected=True)
    def query_plan(self, kind):
        with T.Kernel(
            T.ceildiv(self._queries + self._lanes, 128), threads=128
        ) as _block:
            for _lane in T.Parallel(128):
                row = _block * 128 + _lane
                if row < self._queries:
                    if kind == 0:
                        self.Plan[row, 0] = T.if_then_else(
                            row < self.I[Field.collision_vertex_count],
                            self.I[self.I[Field.collision_vertices] + self.Order[row]],
                            0,
                        )
                        self.Plan[row, 1] = 0
                    else:
                        self.Plan[row, 0] = self.Tree[self.Leaves[row], 3]
                        self.Plan[row, 1] = self.Leaves[row] + 1
                elif row < self._queries + self._lanes:
                    part = row - self._queries
                    node = T.alloc_var("int32", init=0)
                    for depth in T.unroll(3 if kind == 0 else 1):
                        branch = part >> (2 if kind == 0 else 0) - depth & 1
                        if node < self._nodes:
                            if self.Tree[node, 3] < 0:
                                child = self.Tree[node, branch]
                                node = T.if_then_else(child >= 0, child, self._nodes)
                            elif branch != 0:
                                node = self._nodes
                    self.Plan[row, 0] = node
                    self.Plan[row, 1] = T.if_then_else(
                        node < self._nodes,
                        self.Tree[T.min(node, self._nodes - 1), 2],
                        self._nodes,
                    )


globals().update(export_methods(TreeBuildAlgo, QueryPlanAlgo))
