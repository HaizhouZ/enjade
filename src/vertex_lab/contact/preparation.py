"""Immutable spatial preparation; numeric topology never leaves the device."""

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common import preparation as device


def operation(name, *choices):
    return kernel("contact.preparation_kernels." + name + "_program", *choices)


def build_tree(rest, primitives):
    rest = rest if isinstance(rest, gpu.Tensor) else gpu.tensor(rest, dtype=gpu.float32)
    primitives = (
        primitives
        if isinstance(primitives, gpu.Tensor)
        else gpu.tensor(primitives, dtype=gpu.int32)
    )
    primitives = primitives.contiguous()
    leaves = len(primitives)
    if not leaves:
        return gpu.tensor([[-1, -1, 1, -1]], dtype=gpu.int32), [
            gpu.empty(0, dtype=gpu.int32)
        ]
    height = (leaves - 1).bit_length()
    nodes = 2 * leaves - 1
    tree = gpu.full((nodes, 4), -1, dtype=gpu.int32)
    level_map = gpu.empty(nodes, dtype=gpu.int32)
    queue = gpu.full(((1 << (height + 1)) - 1, 3), -1, dtype=gpu.int32)
    queue[0].copy_(gpu.tensor([0, leaves, 0], dtype=gpu.int32))
    centers = gpu.empty((leaves, 3))
    operation("centers")(rest, primitives, centers)
    current = gpu.empty(leaves, dtype=gpu.int32)
    kernel("common.preparation_kernels.order_program")(current)
    keys = gpu.empty((leaves, 2), dtype=gpu.uint32)
    shapes = [(-1, leaves)] + [
        (d, leaves - (1 << d) if d == height - 1 else 1 << d)
        for d in reversed(range(height))
    ]
    levels, offsets, cursor = [], {}, 0
    for level, count in shapes:
        levels.append(level_map[cursor : cursor + count])
        offsets[level] = cursor
        cursor += count
    for level in range(height + 1):
        local = leaves <= 128 * (1 << level)
        operation("bvh_level")(
            centers,
            current,
            queue,
            tree,
            level_map,
            keys,
            level,
            1 << level,
            int(local),
            offsets.get(level, 0),
            height - 1,
        )
        if not local:
            target = gpu.empty_like(current)
            operation("gather")(current, device.order(keys), target)
            current = target
    return tree, levels


def parents(tree):
    result = gpu.full(tree.shape[:2], -1, dtype=gpu.int32)
    operation("parents")(tree, result)
    return result


def query_plan(batch, index):
    world = batch.worlds[0]
    kind, nodes, lengths = world.tree_specs[index]
    count = int(world.header[61]) if kind == 0 else len(world.model.collision_edges)
    plan = gpu.empty((batch.size, count + (8 if kind == 0 else 2), 2), dtype=gpu.int32)
    trees = batch.trees[index][0].view(batch.size, nodes, 4)
    leaves = batch.trees[index][2][0][1].view(batch.size, lengths[0])
    for w in range(batch.size):
        integers = batch.args[0].view(batch.size, world.ni)[w]
        order = gpu.empty(count, dtype=gpu.int32)
        if kind == 0 and count:
            rest = batch.rest.view(batch.size, world.n, 3)[w]
            ranks = gpu.full(world.n, lengths[0], dtype=gpu.int32)
            operation("leaf_ranks")(integers, trees[w], leaves[w], ranks)
            extent = gpu.empty(4, dtype="float64")
            operation("query_extent")(integers, rest, extent)
            keys = gpu.empty((count, 4), dtype=gpu.uint32)
            operation("query_keys")(integers, rest, ranks, extent, keys, lengths[0])
            order = device.order(keys)
        operation("query_plan", kind)(integers, trees[w], leaves[w], order, plan[w])
    return plan


class OnlineMorton:
    """Frame-start leaf refit, stable order and fused bounds/query publication."""

    def __init__(self, batch, index, plan, sizes, parents):
        from vertex_lab.common.launch import arguments_for

        world = batch.worlds[0]
        kind, nodes, lengths = world.tree_specs[index]
        count, worlds = lengths[0], batch.size
        tree, bounds, levels, _ = batch.trees[index]
        self.leaf_bounds = gpu.empty((worlds, count, 2, 3))
        self.leaf_ids = gpu.empty((worlds, count), dtype=gpu.int32)
        self.keys = gpu.empty((worlds, count), dtype=gpu.int64)
        self.extent = gpu.empty((worlds, 4))
        self.refit = kernel(
            "contact.spatial.morton_refit_program",
            kind,
            batch.curved,
            world.model.analytic_collision,
        )
        self.refit_args = {
            predict: arguments_for(
                self.refit,
                dict(
                    I=batch.args[0].view(worlds, world.ni),
                    F=batch.args[1].view(worlds, world.nf),
                    Q=batch.args[2].view(worlds, world.n, 3),
                    Tree=tree.view(worlds, nodes, 4),
                    Level=levels[0][1].view(worlds, count),
                    Bounds=bounds.view(worlds, nodes, 2, 3),
                    LeafBounds=self.leaf_bounds,
                    LeafIds=self.leaf_ids,
                    Delta=batch.search_delta,
                    predict=predict,
                ),
            )
            for predict in (0, 1)
        }
        self.calls = []
        for w in range(worlds):
            order = device.Order(
                self.keys[w],
                initializer=(
                    operation("morton_order"),
                    (self.leaf_bounds[w], self.leaf_ids[w], self.extent[w]),
                ),
            )
            self.calls.extend(
                (
                    (operation("morton_extent"), (self.leaf_bounds[w], self.extent[w])),
                    (order, ()),
                    (
                        operation("radix_topology"),
                        (
                            self.keys[w],
                            order.result,
                            bounds.view(worlds, nodes, 2, 3)[w]
                            .view(gpu.int32)
                            .view(nodes, 6),
                        ),
                    ),
                    (
                        operation("radix_preorder", kind),
                        (
                            bounds.view(worlds, nodes, 2, 3)[w]
                            .view(gpu.int32)
                            .view(nodes, 6),
                            order.result,
                            self.leaf_ids[w],
                            tree.view(worlds, nodes, 4)[w],
                            parents[w],
                            levels[0][1].view(worlds, count)[w],
                            self.keys[w].view(gpu.int32).view(-1),
                            plan[w],
                        ),
                    ),
                    (
                        operation("radix_bounds", kind),
                        (
                            self.leaf_bounds[w],
                            order.result,
                            levels[0][1].view(worlds, count)[w],
                            tree.view(worlds, nodes, 4)[w],
                            parents[w],
                            bounds.view(worlds, nodes, 2, 3)[w],
                            self.keys[w].view(gpu.int32).view(-1),
                            plan[w],
                            sizes[w : w + 1],
                        ),
                    ),
                )
            )
        # Online leaf ownership and EE identities are mutable and must rewind
        # together with geometry after warmup/capture and benchmark replay.
        for name, value in dict(
            tree=tree, bounds=bounds, plan=plan, parents=parents, leaves=levels[0][1]
        ).items():
            batch.storage[f"search_morton_{index}_{name}"] = value

    def __call__(self, predict):
        self.refit(*self.refit_args[predict])
        for program, args in self.calls:
            program(*args)
