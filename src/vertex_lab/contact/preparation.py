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
    kernel("common.storage_kernels.range_program")(current, 0)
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
            kernel("common.storage_kernels.gather_program", "int32")(
                current.view(-1, 1), device.order(keys), target.view(-1, 1)
            )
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
