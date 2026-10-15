# ruff: noqa: E741
"""Stable median BVH topology and immutable query scheduling, on device."""

import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.preparation_kernels import block_sort


@variants(())
def centers_program():
    vertices, leaves, arity = T.dynamic("vertices leaves arity")

    @T.prim_func
    def main(
        Rest: T.Tensor((vertices, 3), "float32"),
        Primitives: T.Tensor((leaves, arity), "int32"),
        Centers: T.Tensor((leaves, 3), "float32"),
    ):
        with T.Kernel(T.ceildiv(leaves, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < leaves:
                    for k in T.unroll(3):
                        value = T.alloc_var("float32", init=0)
                        for c in T.serial(arity):
                            value += Rest[Primitives[i, c], k]
                        Centers[i, k] = T.call_extern(
                            "float", "__fdiv_rn", value, T.float32(arity)
                        )

    return main


@variants(())
def bvh_level_program():
    leaves, nodes, heap, jobs = T.dynamic("leaves nodes heap jobs")

    @T.prim_func
    def main(
        Centers: T.Tensor((leaves, 3), "float32"),
        Current: T.Tensor((leaves,), "int32"),
        Queue: T.Tensor((heap, 3), "int32"),
        Tree: T.Tensor((nodes, 4), "int32"),
        LevelMap: T.Tensor((nodes,), "int32"),
        Keys: T.Tensor((leaves, 2), "uint32"),
        level: T.int32,
        jobs: T.int32,
        local_sort: T.int32,
        internal_offset: T.int32,
        last_internal: T.int32,
    ):
        with T.Kernel(jobs, threads=128) as job:
            q = (1 << level) - 1 + job
            if Queue[q, 0] >= 0:
                first, last, node = Queue[q, 0], Queue[q, 1], Queue[q, 2]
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
                            value = Centers[Current[row], k]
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
                    Tree[node, 0], Tree[node, 1], Tree[node, 3] = -1, -1, -1
                    Tree[node, 2] = node + 2 * size - 1
                    if size == 1:
                        Tree[node, 3] = Current[first]
                        LevelMap[first] = node
                    else:
                        rank = T.if_then_else(level == last_internal, first - job, job)
                        LevelMap[internal_offset + rank] = node
                        middle = first + size // 2
                        Tree[node, 0], Tree[node, 1] = node + 1, node + 2 * (size // 2)
                        (
                            Queue[2 * q + 1, 0],
                            Queue[2 * q + 1, 1],
                            Queue[2 * q + 1, 2],
                        ) = first, middle, node + 1
                        (
                            Queue[2 * q + 2, 0],
                            Queue[2 * q + 2, 1],
                            Queue[2 * q + 2, 2],
                        ) = middle, last, node + 2 * (size // 2)
                T.sync_threads()
                for block in T.serial(T.ceildiv(size, 128)):
                    for lane in T.Parallel(128):
                        row = first + block * 128 + lane
                        if row < last:
                            value = Centers[Current[row], axis[0]]
                            bits = T.reinterpret(
                                T.if_then_else(value == 0, T.float32(0), value),
                                "uint32",
                            )
                            ordered = T.if_then_else(
                                bits >> T.uint32(31) != 0,
                                T.bitwise_not(bits),
                                bits ^ T.uint32(0x80000000),
                            )
                            Keys[row, 0] = T.Cast("uint32", first)
                            Keys[row, 1] = T.if_then_else(
                                size > 1, ordered, T.uint32(0)
                            )
                T.sync_threads()
                if local_sort != 0:
                    indices = T.alloc_shared((128,), "int32")
                    identities = T.alloc_shared((128,), "int32")
                    for lane in T.Parallel(128):
                        indices[lane] = T.if_then_else(
                            first + lane < last, first + lane, leaves
                        )
                    T.sync_threads()
                    block_sort(Keys, indices)
                    for lane in T.Parallel(128):
                        if first + lane < last:
                            identities[lane] = Current[indices[lane]]
                    T.sync_threads()
                    for lane in T.Parallel(128):
                        if first + lane < last:
                            Current[first + lane] = identities[lane]

    return main


@variants(())
def gather_program():
    n = T.dynamic("n")

    @T.prim_func
    def main(
        Input: T.Tensor((n,), "int32"),
        Order: T.Tensor((n,), "int32"),
        Output: T.Tensor((n,), "int32"),
    ):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    Output[i] = Input[Order[i]]

    return main


@variants(())
def parents_program():
    worlds, nodes = T.dynamic("worlds nodes")

    @T.prim_func
    def main(
        Tree: T.Tensor((worlds, nodes, 4), "int32"),
        Parent: T.Tensor((worlds, nodes), "int32"),
    ):
        with T.Kernel(T.ceildiv(nodes, 128), worlds, threads=128) as (block, w):
            for lane in T.Parallel(128):
                node = block * 128 + lane
                if node < nodes and Tree[w, node, 3] < 0:
                    for side in T.unroll(2):
                        child = Tree[w, node, side]
                        if child >= 0:
                            Parent[w, child] = node

    return main


@variants(())
def leaf_ranks_program():
    ni, nodes, leaves, vertices = T.dynamic("ni nodes leaves vertices")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Tree: T.Tensor((nodes, 4), "int32"),
        Leaves: T.Tensor((leaves,), "int32"),
        Rank: T.Tensor((vertices,), "int32"),
    ):
        with T.Kernel(T.ceildiv(leaves, 128), threads=128) as block:
            for lane in T.Parallel(128):
                row = block * 128 + lane
                if row < leaves:
                    triangle = Tree[Leaves[row], 3]
                    for k in T.unroll(3):
                        vertex = I[I[Field.surface_tri_indices] + 3 * triangle + k]
                        T.atomic_min(Rank[vertex], row)

    return main


@variants(())
def query_extent_program():
    ni, n = T.dynamic("ni n")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Rest: T.Tensor((n, 3), "float32"),
        Extent: T.Tensor((4,), "float64"),
    ):
        with T.Kernel(1, threads=128):
            lo = T.alloc_fragment((3, 128), "float64")
            hi = T.alloc_fragment((3, 128), "float64")
            low_fragment = T.alloc_fragment((3,), "float64")
            low = T.alloc_shared((3,), "float64")
            high_fragment = T.alloc_fragment((3,), "float64")
            high = T.alloc_shared((3,), "float64")
            T.fill(lo, T.infinity("float64"))
            T.fill(hi, -T.infinity("float64"))
            for block in T.serial(T.ceildiv(I[Field.collision_vertex_count], 128)):
                for k, lane in T.Parallel(3, 128):
                    row = block * 128 + lane
                    if row < I[Field.collision_vertex_count]:
                        vertex = I[I[Field.collision_vertices] + row]
                        value = T.float64(Rest[vertex, k])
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
                Extent[3] = 0
                for k in T.unroll(3):
                    Extent[k] = low[k]
                    Extent[3] = T.max(Extent[3], high[k] - low[k])

    return main


@variants(())
def query_keys_program():
    ni, n, queries = T.dynamic("ni n queries")

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Rest: T.Tensor((n, 3), "float32"),
        Rank: T.Tensor((n,), "int32"),
        Extent: T.Tensor((4,), "float64"),
        Keys: T.Tensor((queries, 4), "uint32"),
        leaves: T.int32,
    ):
        with T.Kernel(T.ceildiv(queries, 128), threads=128) as block:
            for lane in T.Parallel(128):
                row = block * 128 + lane
                if row < queries:
                    vertex = I[I[Field.collision_vertices] + row]
                    code = T.alloc_var("uint64", init=T.uint64(0))
                    if Rank[vertex] >= leaves and Extent[3] > 0:
                        for k in T.unroll(3):
                            relative = (
                                T.float64(Rest[vertex, k]) - Extent[k]
                            ) / Extent[3]
                            bits = T.alloc_var(
                                "uint64",
                                init=T.Cast(
                                    "uint64",
                                    T.floor(relative * T.float64((1 << 21) - 1)),
                                ),
                            )
                            bits = (bits | (bits << T.uint64(32))) & T.uint64(
                                0x1F00000000FFFF
                            )
                            bits = (bits | (bits << T.uint64(16))) & T.uint64(
                                0x1F0000FF0000FF
                            )
                            bits = (bits | (bits << T.uint64(8))) & T.uint64(
                                0x100F00F00F00F00F
                            )
                            bits = (bits | (bits << T.uint64(4))) & T.uint64(
                                0x10C30C30C30C30C3
                            )
                            bits = (bits | (bits << T.uint64(2))) & T.uint64(
                                0x1249249249249249
                            )
                            code = code | (bits << T.Cast("uint64", k))
                    Keys[row, 0] = T.Cast("uint32", Rank[vertex])
                    Keys[row, 1], Keys[row, 2] = (
                        T.Cast("uint32", code >> T.uint64(32)),
                        T.Cast("uint32", code & T.uint64(0xFFFFFFFF)),
                    )
                    Keys[row, 3] = T.Cast("uint32", vertex)

    return main


@variants((0,), (1,))
def query_plan_program(kind):
    ni, nodes, leaves, queries = T.dynamic("ni nodes leaves queries")
    lanes = 8 if kind == 0 else 2

    @T.prim_func
    def main(
        I: T.Tensor((ni,), "int32"),
        Tree: T.Tensor((nodes, 4), "int32"),
        Leaves: T.Tensor((leaves,), "int32"),
        Order: T.Tensor((queries,), "int32"),
        Plan: T.Tensor((queries + lanes, 2), "int32"),
    ):
        with T.Kernel(T.ceildiv(queries + lanes, 128), threads=128) as block:
            for lane in T.Parallel(128):
                row = block * 128 + lane
                if row < queries:
                    if kind == 0:
                        Plan[row, 0] = I[I[Field.collision_vertices] + Order[row]]
                        Plan[row, 1] = 0
                    else:
                        Plan[row, 0] = Tree[Leaves[row], 3]
                        Plan[row, 1] = Leaves[row] + 1
                elif row < queries + lanes:
                    part = row - queries
                    node = T.alloc_var("int32", init=0)
                    for depth in T.unroll(3 if kind == 0 else 1):
                        branch = (part >> ((2 if kind == 0 else 0) - depth)) & 1
                        if node < nodes:
                            if Tree[node, 3] < 0:
                                child = Tree[node, branch]
                                node = T.if_then_else(child >= 0, child, nodes)
                            elif branch != 0:
                                node = nodes
                    Plan[row, 0] = node
                    Plan[row, 1] = T.if_then_else(
                        node < nodes, Tree[T.min(node, nodes - 1), 2], nodes
                    )

    return main


@variants(())
def morton_extent_program():
    leaves = T.dynamic("leaves")

    @T.prim_func
    def main(
        Bounds: T.Tensor((leaves, 2, 3), "float32"),
        Extent: T.Tensor((4,), "float32"),
    ):
        with T.Kernel(1, threads=128):
            minimum = T.alloc_fragment((3, 128), "float32")
            maximum = T.alloc_fragment((3, 128), "float32")
            low_fragment = T.alloc_fragment((3,), "float32")
            high_fragment = T.alloc_fragment((3,), "float32")
            low = T.alloc_shared((3,), "float32")
            high = T.alloc_shared((3,), "float32")
            T.fill(minimum, T.infinity("float32"))
            T.fill(maximum, -T.infinity("float32"))
            for block in T.serial(T.ceildiv(leaves, 128)):
                for k, lane in T.Parallel(3, 128):
                    row = block * 128 + lane
                    if row < leaves:
                        center = 0.5 * Bounds[row, 0, k] + 0.5 * Bounds[row, 1, k]
                        minimum[k, lane] = T.min(minimum[k, lane], center)
                        maximum[k, lane] = T.max(maximum[k, lane], center)
            T.reduce_min(minimum, low_fragment, dim=1)
            T.reduce_max(maximum, high_fragment, dim=1)
            T.copy(low_fragment, low)
            T.copy(high_fragment, high)
            T.sync_threads()
            for once in T.Parallel(1):
                Extent[3] = T.max(
                    T.max(high[0] - low[0], high[1] - low[1]), high[2] - low[2]
                )
                for k in T.unroll(3):
                    Extent[k] = low[k]

    return main


@T.macro
def morton_code(Bounds, Extent, row):
    code = T.alloc_var("uint32", init=T.uint32(0))
    scale = T.if_then_else(Extent[3] > 0, 1023.0 / Extent[3], 0.0)
    for k in T.unroll(3):
        center = 0.5 * Bounds[row, 0, k] + 0.5 * Bounds[row, 1, k]
        bits = T.alloc_var(
            "uint32",
            init=T.Cast(
                "uint32", T.max(0.0, T.min(1023.0, (center - Extent[k]) * scale))
            ),
        )
        bits = (bits | (bits << T.uint32(16))) & T.uint32(0x030000FF)
        bits = (bits | (bits << T.uint32(8))) & T.uint32(0x0300F00F)
        bits = (bits | (bits << T.uint32(4))) & T.uint32(0x030C30C3)
        bits = (bits | (bits << T.uint32(2))) & T.uint32(0x09249249)
        code = code | (bits << T.Cast("uint32", k))
    return code


@variants(())
def morton_order_program():
    leaves = T.dynamic("leaves")

    @T.prim_func
    def main(
        Bounds: T.Tensor((leaves, 2, 3), "float32"),
        Ids: T.Tensor((leaves,), "int32"),
        Extent: T.Tensor((4,), "float32"),
        Keys: T.Tensor((leaves,), "int64"),
        Order: T.Tensor((leaves,), "int32"),
    ):
        with T.Kernel(T.ceildiv(leaves, 128), threads=128) as block:
            local_keys = T.alloc_shared((128, 1), "int64")
            indices = T.alloc_shared((128,), "int32")
            for lane in T.Parallel(128):
                row = block * 128 + lane
                indices[lane] = lane
                if row < leaves:
                    key = (
                        T.Cast("int64", morton_code(Bounds, Extent, row)) << T.int64(32)
                    ) | T.Cast("int64", Ids[row])
                    local_keys[lane, 0] = key
                    Keys[row] = key
                else:
                    local_keys[lane, 0] = T.int64(0x7FFFFFFFFFFFFFFF)
            T.sync_threads()
            block_sort(local_keys, indices)
            for lane in T.Parallel(128):
                row = block * 128 + lane
                if row < leaves:
                    Order[row] = block * 128 + indices[lane]

    return main


@T.macro
def radix_prefix(Keys, Order, a, b):
    result = T.alloc_var("int32", init=-1)
    if b >= 0 and b < Order.shape[0]:
        result = T.Cast("int32", T.clz(Keys[Order[a]] ^ Keys[Order[b]]))
    return result


@variants(())
def radix_topology_program():
    leaves, nodes = T.dynamic("leaves nodes")

    @T.prim_func
    def main(
        Keys: T.Tensor((leaves,), "int64"),
        Order: T.Tensor((leaves,), "int32"),
        Topology: T.Tensor((nodes, 6), "int32"),
    ):
        with T.Kernel(T.ceildiv(nodes, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < nodes:
                    if i == 0:
                        Topology[0, 4] = -1
                    if i >= leaves - 1:
                        rank = i - leaves + 1
                        Topology[i, 0], Topology[i, 1] = -1, -1
                        Topology[i, 2], Topology[i, 3] = rank, rank
                    else:
                        direction = T.if_then_else(
                            radix_prefix(Keys, Order, i, i + 1)
                            > radix_prefix(Keys, Order, i, i - 1),
                            1,
                            -1,
                        )
                        minimum = radix_prefix(Keys, Order, i, i - direction)
                        maximum = T.alloc_var("int32", init=2)
                        candidate = T.alloc_var(
                            "int32",
                            init=radix_prefix(Keys, Order, i, i + maximum * direction),
                        )
                        while candidate > minimum:
                            maximum *= 2
                            candidate = radix_prefix(
                                Keys, Order, i, i + maximum * direction
                            )
                        length = T.alloc_var("int32", init=0)
                        step = T.alloc_var("int32", init=maximum // 2)
                        while step > 0:
                            if (
                                radix_prefix(
                                    Keys, Order, i, i + (length + step) * direction
                                )
                                > minimum
                            ):
                                length += step
                            step //= 2
                        last = i + length * direction
                        prefix = radix_prefix(Keys, Order, i, last)
                        split_length = T.alloc_var("int32", init=0)
                        step = (length + 1) // 2
                        while step > 0:
                            if split_length + step < length:
                                candidate_prefix = radix_prefix(
                                    Keys,
                                    Order,
                                    i,
                                    i + (split_length + step) * direction,
                                )
                                if candidate_prefix > prefix:
                                    split_length += step
                            step = T.if_then_else(step == 1, 0, (step + 1) // 2)
                        split = i + split_length * direction + T.min(direction, 0)
                        first, end = T.min(i, last), T.max(i, last)
                        left = T.if_then_else(split == first, leaves - 1 + split, split)
                        right = T.if_then_else(
                            split + 1 == end, leaves + split, split + 1
                        )
                        Topology[i, 0], Topology[i, 1] = left, right
                        Topology[i, 2], Topology[i, 3] = first, end
                        Topology[left, 4], Topology[right, 4] = i, i

    return main


@variants((0,), (1,))
def radix_preorder_program(kind):
    leaves, nodes, queries = T.dynamic("leaves nodes queries")

    @T.prim_func
    def main(
        Topology: T.Tensor((nodes, 6), "int32"),
        Order: T.Tensor((leaves,), "int32"),
        Ids: T.Tensor((leaves,), "int32"),
        Tree: T.Tensor((nodes, 4), "int32"),
        Parents: T.Tensor((nodes,), "int32"),
        Leaves: T.Tensor((leaves,), "int32"),
        Counters: T.Tensor((2 * leaves,), "int32"),
        Plan: T.Tensor((queries, 2), "int32"),
    ):
        with T.Kernel(T.ceildiv(nodes, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < nodes:
                    current = T.alloc_var("int32", init=i)
                    position = T.alloc_var("int32", init=0)
                    parent = T.alloc_var("int32", init=Topology[current, 4])
                    while parent >= 0:
                        left = Topology[parent, 0]
                        position += T.if_then_else(
                            current == left,
                            1,
                            2 * (Topology[left, 3] - Topology[left, 2] + 1),
                        )
                        current = parent
                        parent = Topology[current, 4]
                    first, last = Topology[i, 2], Topology[i, 3]
                    Counters[position] = 0
                    Tree[position, 2] = position + 2 * (last - first + 1) - 1
                    if i == 0:
                        Parents[position] = -1
                    if first == last:
                        Tree[position, 0], Tree[position, 1] = -1, -1
                        Tree[position, 3] = Ids[Order[first]]
                        Leaves[first] = position
                        if kind == 1:
                            Plan[first, 0], Plan[first, 1] = (
                                Ids[Order[first]],
                                position + 1,
                            )
                    else:
                        left = Topology[i, 0]
                        right_position = position + 2 * (
                            Topology[left, 3] - Topology[left, 2] + 1
                        )
                        Tree[position, 0], Tree[position, 1], Tree[position, 3] = (
                            position + 1,
                            right_position,
                            -1,
                        )
                        Parents[position + 1], Parents[right_position] = (
                            position,
                            position,
                        )

    return main


@variants((0,), (1,))
def radix_bounds_program(kind):
    leaves, nodes, queries = T.dynamic("leaves nodes queries")
    parts = 8 if kind == 0 else 2

    @T.prim_func
    def main(
        LeafBounds: T.Tensor((leaves, 2, 3), "float32"),
        Order: T.Tensor((leaves,), "int32"),
        Leaves: T.Tensor((leaves,), "int32"),
        Tree: T.Tensor((nodes, 4), "int32"),
        Parents: T.Tensor((nodes,), "int32"),
        Bounds: T.Tensor((nodes, 2, 3), "float32"),
        Counters: T.Tensor((2 * leaves,), "int32"),
        Plan: T.Tensor((queries, 2), "int32"),
        QuerySizes: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(T.ceildiv(leaves, 128), threads=128) as block:
            for lane in T.Parallel(128):
                rank = block * 128 + lane
                if rank == 0:
                    QuerySizes[0] = 0
                    if kind == 0:
                        intervals = T.alloc_local((parts, 2), "int32")
                        for part in T.unroll(parts):
                            intervals[part, 0] = T.if_then_else(part == 0, 0, nodes)
                            intervals[part, 1] = nodes
                        for split in T.unroll(1, parts):
                            largest = T.alloc_var("int32", init=-1)
                            maximum = T.alloc_var("int32", init=1)
                            for part in T.unroll(parts):
                                length = intervals[part, 1] - intervals[part, 0]
                                if length > maximum:
                                    largest, maximum = part, length
                            if largest >= 0:
                                chosen = T.alloc_var("int32", init=0)
                                for part in T.unroll(parts):
                                    if part == largest:
                                        chosen = intervals[part, 0]
                                for offset in T.unroll(parts - 1):
                                    part = parts - 1 - offset
                                    if part > largest:
                                        intervals[part, 0] = intervals[part - 1, 0]
                                        intervals[part, 1] = intervals[part - 1, 1]
                                for part in T.unroll(parts):
                                    if part == largest or part == largest + 1:
                                        child = Tree[chosen, part - largest]
                                        intervals[part, 0] = child
                                        intervals[part, 1] = Tree[child, 2]
                        for part in T.unroll(parts):
                            Plan[queries - parts + part, 0] = intervals[part, 0]
                            Plan[queries - parts + part, 1] = intervals[part, 1]
                    else:
                        for part in T.unroll(parts):
                            root = T.alloc_var("int32", init=nodes)
                            if leaves > 1:
                                root = Tree[0, part]
                            elif part == 0:
                                root = 0
                            Plan[queries - parts + part, 0] = root
                            Plan[queries - parts + part, 1] = T.if_then_else(
                                root < nodes, Tree[T.min(root, nodes - 1), 2], nodes
                            )
                if rank < leaves:
                    leaf_node, source = Leaves[rank], Order[rank]
                    for side in T.unroll(2):
                        for k in T.unroll(3):
                            Bounds[leaf_node, side, k] = LeafBounds[source, side, k]
                    parent = T.alloc_var("int32", init=Parents[leaf_node])
                    while parent >= 0:
                        previous = T.atomic_add(
                            Counters[parent],
                            1,
                            memory_order="acq_rel",
                            return_prev=True,
                        )
                        if previous == 0:
                            parent = -1
                        else:
                            a, b = Tree[parent, 0], Tree[parent, 1]
                            for k in T.unroll(3):
                                Bounds[parent, 0, k] = T.min(
                                    Bounds[a, 0, k], Bounds[b, 0, k]
                                )
                                Bounds[parent, 1, k] = T.max(
                                    Bounds[a, 1, k], Bounds[b, 1, k]
                                )
                            parent = Parents[parent]

    return main
