# ruff: noqa: E741
"""Stable median BVH topology and immutable query scheduling, on device."""

from __future__ import annotations

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.contact.views import element_ptr
from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.fields import Field
from enjade.common.preparation import block_sort

@cute.kernel
def _initial_overlaps(count: cutlass.Int32, I: cute.Tensor, F: cute.Tensor, Pose: cute.Tensor, Hits: cute.Tensor):
    """Check enabled sphere/capsule pairs once, using the solver's packed geometry."""
    from enjade.common.fields import ShapeField as S
    from enjade.common.views import local_arrays
    from enjade.contact.geometry import _shape_segment, segment_witness
    from enjade.contact.views import ShapeStateData, mesh_eligible

    a = cute.arch.block_idx()[0]
    state = ShapeStateData.from_packed(I, F, Pose)
    shapes, data = state.shapes, state.data
    proxies = I[I[Field.shape_geometry] + S.proxies]
    if shapes[a, 0] == 0 or shapes[a, 0] == 2:
        origin, center, axis, p0, p1, q0, q1, left, right = local_arrays(9)
        ids, = local_arrays(1, (4,), cutlass.Int32)
        ownership, = local_arrays(1, (2,), cutlass.Int32)
        ids[0] = I[proxies + a]
        for k in cutlass.range_constexpr(3):
            origin[k] = Pose[0, shapes[a, 1], k]
        _shape_segment(state, 0, a, origin, center, axis, p0, p1)
        for b in range(a + 1 + cute.arch.thread_idx()[0], count, 128):
            if shapes[b, 0] == 0 or shapes[b, 0] == 2:
                for h in cutlass.range_constexpr(1, 4):
                    ids[h] = I[proxies + b]
                if mesh_eligible(I, 0, ids, ownership):
                    _shape_segment(state, 0, b, origin, center, axis, q0, q1)
                    segment_witness(p0, p1, q0, q1, left, right, centered=True)
                    square = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(3):
                        square += (left[k] - right[k]) * (left[k] - right[k])
                    gap = cute.math.sqrt(square) - data[a, 12] - data[b, 12]
                    if gap < 0:
                        row = cute.arch.atomic_add(Hits.iterator, cutlass.Int32(1)) + 1
                        if row < cute.size(Hits, mode=[0]):
                            Hits[row, 0], Hits[row, 1] = a, b
                            Hits[row, 2] = (-gap).bitcast(cutlass.Int32)


@cute.kernel
def _centers(Rest: cute.Tensor, Primitives: cute.Tensor, Centers: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        i = _block * 128 + _lane
        if i < cute.size(Primitives, mode=[0]):
            for k in cutlass.range_constexpr(3):
                value = cutlass.Float32(0)
                for c in range(cute.size(Primitives, mode=[1])):
                    value += Rest[cutlass.Int32(Primitives[i, c]), k]
                Centers[i, k] = cute.math.div(value, cutlass.Float32(cute.size(Primitives, mode=[1])))

@cute.jit
def _bounds(points, indices, first, count, low, high):
    """Reduce one indexed point range per 128-thread block."""
    lane = cute.arch.thread_idx()[0]
    for k in cutlass.range_constexpr(3):
        lower = cutlass.Float32(float("inf"))
        upper = -lower
        for i in cutlass.range(lane, count, 128):
            value = points[indices[first + i], k]
            lower, upper = min(lower, value), max(upper, value)
        low[k, lane], high[k, lane] = lower, upper
    cute.arch.sync_threads()
    for step in cutlass.range_constexpr(7):
        stride = 64 >> step
        if lane < stride:
            for k in cutlass.range_constexpr(3):
                low[k, lane] = min(low[k, lane], low[k, lane + stride])
                high[k, lane] = max(high[k, lane], high[k, lane + stride])
        cute.arch.sync_threads()


@cute.kernel
def _bvh_level(Primitives: cute.Tensor, Centers: cute.Tensor, Current: cute.Tensor, Queue: cute.Tensor, Tree: cute.Tensor, LevelMap: cute.Tensor, Keys: cute.Tensor, level: cutlass.Int32, local_sort: cutlass.Int32, internal_offset: cutlass.Int32, last_internal: cutlass.Int32):
    smem = SmemAllocator()
    minimum = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    maximum = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    axis = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
    indices = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((128,), order=(0,)))
    identities = smem.allocate_tensor(cutlass.Int32, cute.make_ordered_layout((128,), order=(0,)))
    job = cute.arch.block_idx()[0]
    q = (1 << level) - 1 + job
    if cutlass.Int32(Queue[q, 0]) >= 0:
        first, last, node = (
            cutlass.Int32(Queue[q, 0]),
            cutlass.Int32(Queue[q, 1]),
            cutlass.Int32(Queue[q, 2]),
        )
        size = last - first
        _bounds(Centers, Current, first, size, minimum, maximum)
        if cute.arch.thread_idx()[0] == 0:
            axis[0] = 0
            extent = cutlass.Float32(maximum[0, 0] - minimum[0, 0])
            for k in cutlass.range_constexpr(1, 3):
                if maximum[k, 0] - minimum[k, 0] > extent:
                    extent = maximum[k, 0] - minimum[k, 0]
                    axis[0] = k
            Tree[node, 0], Tree[node, 1], Tree[node, 3] = (-1, -1, -1)
            Tree[node, 2] = node + 2 * size - 1
            if size == 1:
                Tree[node, 3] = cutlass.Int32(Current[first])
                LevelMap[first] = node
            else:
                if internal_offset >= 0:
                    rank = (first - job if level == last_internal else job)
                    LevelMap[internal_offset + rank] = node
                middle = first + size // 2
                Tree[node, 0], Tree[node, 1] = (node + 1, node + 2 * (size // 2))
                (
                    Queue[2 * q + 1, 0],
                    Queue[2 * q + 1, 1],
                    Queue[2 * q + 1, 2],
                ) = (first, middle, node + 1)
                (
                    Queue[2 * q + 2, 0],
                    Queue[2 * q + 2, 1],
                    Queue[2 * q + 2, 2],
                ) = (middle, last, node + 2 * (size // 2))
        cute.arch.sync_threads()
        for block in range(cute.ceil_div(size, 128)):
            for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
                row = first + block * 128 + lane
                if row < last:
                    value = cutlass.Float32(Centers[cutlass.Int32(Current[row]), axis[0]])
                    bits = ((cutlass.Float32(0) if value == 0 else value)).bitcast(cutlass.Uint32)
                    ordered = (cutlass.Uint32(4294967295) ^ cutlass.Uint32(bits) if bits >> cutlass.Uint32(31) != 0 else bits ^ cutlass.Uint32(2147483648))
                    Keys[row, 0] = cutlass.Uint32(first)
                    Keys[row, 1] = (ordered if size > 1 else cutlass.Uint32(0))
        cute.arch.sync_threads()
        if local_sort != 0:
            for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
                indices[lane] = (first + lane if first + lane < last else cute.size(Primitives, mode=[0]))
            cute.arch.sync_threads()
            block_sort(Keys, indices, cute.size(Primitives, mode=[0]), False)
            for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
                if first + lane < last:
                    identities[lane] = Current[indices[lane]]
            cute.arch.sync_threads()
            for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
                if first + lane < last:
                    Current[first + lane] = identities[lane]

@cute.kernel
def _leaf_ranks(I: cute.Tensor, Tree: cute.Tensor, Leaves: cute.Tensor, Rank: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        row = _block * 128 + _lane
        if row < cute.size(Leaves, mode=[0]):
            triangle = cutlass.Int32(Tree[cutlass.Int32(Leaves[row]), 3])
            for k in cutlass.range_constexpr(3):
                vertex = cutlass.Int32(I[
                    cutlass.Int32(I[Field.surface_tri_indices]) + 3 * triangle + k
                ])
                cute.arch.atomic_min(element_ptr(Rank, vertex), cutlass.Int32(row))

@cute.kernel
def _query_extent(I: cute.Tensor, Rest: cute.Tensor, Extent: cute.Tensor):
    smem = SmemAllocator()
    lo = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    hi = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    _bounds(Rest, I, I[Field.collision_vertices], I[Field.collision_vertex_count], lo, hi)
    if cute.arch.thread_idx()[0] == 0:
        Extent[3] = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            Extent[k] = lo[k, 0]
            Extent[3] = max(cutlass.Float32(Extent[3]), hi[k, 0] - lo[k, 0])

@cute.kernel
def _query_keys(I: cute.Tensor, Rest: cute.Tensor, Rank: cute.Tensor, Extent: cute.Tensor, Keys: cute.Tensor, Leaves: cute.Tensor, Order: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        row = _block * 128 + _lane
        if row < cute.size(Order, mode=[0]) and row < cutlass.Int32(I[Field.collision_vertex_count]):
            vertex = cutlass.Int32(I[cutlass.Int32(I[Field.collision_vertices]) + row])
            code = cutlass.Uint64(0)
            if cutlass.Int32(Rank[vertex]) >= cute.size(Leaves, mode=[0]) and cutlass.Float32(Extent[3]) > 0:
                for k in cutlass.range_constexpr(3):
                    relative = (Rest[vertex, k] - Extent[k]) / Extent[3]
                    bits = cutlass.Uint64(cute.math.floor(relative * cutlass.Float32((1 << 21) - 1)))
                    # Spread 21 bits across every third bit of the Morton key.
                    masks = (0x1f00000000ffff, 0x1f0000ff0000ff, 0x100f00f00f00f00f,
                             0x10c30c30c30c30c3, 0x1249249249249249)
                    for step in cutlass.range_constexpr(5):
                        bits = (bits | bits << cutlass.Uint64(32 >> step)) & cutlass.Uint64(masks[step])
                    code |= bits << cutlass.Uint64(k)
            Keys[row, 0] = cutlass.Uint32(Rank[vertex])
            Keys[row, 1], Keys[row, 2] = (
                cutlass.Uint32(code >> cutlass.Uint64(32)),
                cutlass.Uint32(code & cutlass.Uint64(4294967295)),
            )
            Keys[row, 3] = cutlass.Uint32(vertex)
        elif row < cute.size(Order, mode=[0]):
            for k in cutlass.range_constexpr(4):
                Keys[row, k] = cutlass.Uint32(4294967295)

@cute.kernel
def _query_plan(kind: cutlass.Constexpr, I: cute.Tensor, Tree: cute.Tensor, Leaves: cute.Tensor, Order: cute.Tensor, Plan: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        row = _block * 128 + _lane
        if row < cute.size(Order, mode=[0]):
            if kind == 0:
                Plan[row, 0] = (I[cutlass.Int32(I[Field.collision_vertices]) + cutlass.Int32(Order[row])] if row < cutlass.Int32(I[Field.collision_vertex_count]) else 0)
                Plan[row, 1] = 0
            else:
                Plan[row, 0] = Tree[cutlass.Int32(Leaves[row]), 3]
                Plan[row, 1] = cutlass.Int32(Leaves[row]) + 1
        elif row < cute.size(Order, mode=[0]) + (8 if kind == 0 else 2):
            part = row - cute.size(Order, mode=[0])
            node = cutlass.Int32(0)
            for depth in cutlass.range_constexpr(3 if kind == 0 else 1):
                branch = part >> (2 if kind == 0 else 0) - depth & 1
                if node < cute.size(Tree, mode=[0]):
                    if cutlass.Int32(Tree[node, 3]) < 0:
                        child = cutlass.Int32(Tree[node, branch])
                        node = (child if child >= 0 else cute.size(Tree, mode=[0]))
                    elif branch != 0:
                        node = cute.size(Tree, mode=[0])
            Plan[row, 0] = node
            Plan[row, 1] = (Tree[min(node, cute.size(Tree, mode=[0]) - 1), 2] if node < cute.size(Tree, mode=[0]) else cute.size(Tree, mode=[0]))

def _launch(kernel, grid, *choices):
    @kernel_launcher(kernel)
    @cute.jit
    def launch(*args):
        blocks = grid(launch.arguments(*args))
        if blocks > 0:
            kernel(*args[:-1]).launch(grid=[blocks, 1, 1], block=[128, 1, 1], stream=args[-1])

    launch.__name__ = kernel.__name__.lstrip("_")
    return variants(*(choices or ((),)))(launch)


def _tiles(tensor, extra=0):
    return cute.ceil_div(cute.size(tensor, mode=[0]) + extra, 128)


initial_overlaps = _launch(_initial_overlaps, lambda a: a.count)
centers = _launch(_centers, lambda a: _tiles(a.Primitives))
bvh_level = _launch(_bvh_level, lambda a: 1 << a.level)
leaf_ranks = _launch(_leaf_ranks, lambda a: _tiles(a.Leaves))
query_extent = _launch(_query_extent, lambda a: 1)
query_keys = _launch(_query_keys, lambda a: _tiles(a.Order))
query_plan = _launch(_query_plan, lambda a: _tiles(a.Order, 8 if a.kind == 0 else 2), (0,), (1,))


def aot_exports():
    return kernel_exports("contact_preparation", centers, bvh_level, leaf_ranks, query_extent, query_keys, query_plan, initial_overlaps)


def aot_arguments(function, choices):
    def layout(name):
        if name == "Pose":
            return 3, "f"
        rank = 2 if name in {"Rest", "Primitives", "Centers", "Queue", "Tree", "Keys", "Plan", "Hits"} else 1
        kind = "f" if name in {"Rest", "Centers", "Extent", "F"} else "u" if name == "Keys" else "i"
        return rank, kind

    return tensor_arguments(function, choices, layout)
