"""GPU BVH construction and query-plan scheduling at runtime."""
# ruff: noqa: E741

from __future__ import annotations
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.data import QueryPlanData, TreeBuildData


class TreeBuildAlgo(TreeBuildData):
    def __init__(self, rest, primitives):
        from vertex_lab.common.prepare import order

        self.Rest = rest
        self.Primitives = primitives.contiguous()
        leaves = len(self.Primitives)
        if not leaves:
            self.Tree = gpu.tensor([[-1, -1, 1, -1]], dtype=gpu.int32)
            self.levels = [gpu.empty(0, dtype=gpu.int32)]
            return
        height = (leaves - 1).bit_length()
        nodes = 2 * leaves - 1
        self.Tree = gpu.full((nodes, 4), -1, dtype=gpu.int32)
        self.LevelMap = gpu.empty(nodes, dtype=gpu.int32)
        self.Queue = gpu.full(((1 << height + 1) - 1, 3), -1, dtype=gpu.int32)
        self.Queue[0].copy_(gpu.tensor([0, leaves, 0], dtype=gpu.int32))
        self.Centers = gpu.empty((leaves, 3))
        kernels = programs().contact.preparation
        kernels.bind_kernel_centers(self)()
        self.Current = gpu.empty(leaves, dtype=gpu.int32)
        programs().common.storage.range(self.Current, 0)
        self.Keys = gpu.empty((leaves, 2), dtype=gpu.uint32)
        shapes = [(-1, leaves)] + [
            (d, leaves - (1 << d) if d == height - 1 else 1 << d)
            for d in reversed(range(height))
        ]
        self.levels, offsets, cursor = ([], {}, 0)
        for level, count in shapes:
            self.levels.append(self.LevelMap[cursor : cursor + count])
            offsets[level] = cursor
            cursor += count
        for level in range(height + 1):
            local = leaves <= 128 * (1 << level)
            self.level = level
            self.jobs = 1 << level
            self.local_sort = int(local)
            self.internal_offset = offsets[level] if level in offsets else 0
            self.last_internal = height - 1
            kernels.bind_kernel_bvh_level(self)()
            if not local:
                target = gpu.empty_like(self.Current)
                programs().common.storage.gather.int32(
                    self.Current.view(-1, 1), order(self.Keys), target.view(-1, 1)
                )
                self.Current = target


class QueryPlanAlgo(QueryPlanData):
    def __init__(self, data, index, *, integration):
        from vertex_lab.common.prepare import order

        world = data.world
        kind, nodes, lengths = world.tree_specs[index]
        count = world.n if kind == 0 else len(world.model.collision_surfaces()[1])
        self.result = gpu.empty(
            (data.worlds, count + (8 if kind == 0 else 2), 2), dtype=gpu.int32
        )
        trees = data.trees[index][0].view(data.worlds, nodes, 4)
        leaves = data.trees[index][2][0][1].view(data.worlds, lengths[0])
        kernels = programs().contact.preparation
        for w in range(data.worlds):
            self.I = integration.integers[w]
            self.Tree = trees[w]
            self.Leaves = leaves[w]
            self.Plan = self.result[w]
            self.Order = gpu.empty(count, dtype=gpu.int32)
            if kind == 0 and count:
                self.Rest = data.rest.view(data.worlds, world.n, 3)[w]
                self.Rank = gpu.full(world.n, lengths[0], dtype=gpu.int32)
                self.Extent = gpu.empty(4, dtype="float32")
                self.Keys = gpu.empty((count, 4), dtype=gpu.uint32)
                self.leaves = lengths[0]
                kernels.bind_kernel_leaf_ranks(self)()
                kernels.bind_kernel_query_extent(self)()
                kernels.bind_kernel_query_keys(self)()
                self.Order = order(self.Keys)
            kernels.bind_kernel_query_plan(self, kind)()
