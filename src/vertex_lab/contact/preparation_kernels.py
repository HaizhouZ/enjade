# ruff: noqa: E741
"""Stable median BVH topology and immutable query scheduling, on device."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
from cutlass.utils import SmemAllocator
import cuda.bindings.driver as cuda

from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.preparation import block_sort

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

@cute.kernel
def _bvh_level(Primitives: cute.Tensor, Centers: cute.Tensor, Current: cute.Tensor, Queue: cute.Tensor, Tree: cute.Tensor, LevelMap: cute.Tensor, Keys: cute.Tensor, level: cutlass.Int32, local_sort: cutlass.Int32, internal_offset: cutlass.Int32, last_internal: cutlass.Int32):
    smem = SmemAllocator()
    minimum = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    maximum = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    low_fragment = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    low = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    high_fragment = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    high = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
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
        for _fill_index in range(cute.arch.thread_idx()[0], (3) * (128), cute.arch.block_dim()[0]):
            minimum[_fill_index // (128), _fill_index % (128)] = cutlass.Float32(float("inf"))
        cute.arch.sync_threads()
        for _fill_index in range(cute.arch.thread_idx()[0], (3) * (128), cute.arch.block_dim()[0]):
            maximum[_fill_index // (128), _fill_index % (128)] = -cutlass.Float32(float("inf"))
        cute.arch.sync_threads()
        for block in range(cute.ceil_div(size, 128)):
            for _parallel_idx in range(cute.arch.thread_idx()[0], (3) * (128), cute.arch.block_dim()[0]):
                k = (_parallel_idx // ((128)))
                lane = (_parallel_idx % (128))
                row = first + block * 128 + lane
                if row < last:
                    value = Centers[cutlass.Int32(Current[row]), k]
                    minimum[k, lane] = min(minimum[k, lane], value)
                    maximum[k, lane] = max(maximum[k, lane], value)
        cute.arch.sync_threads()
        _reduce_stride = (128) // 2
        while _reduce_stride > 0:
            _reduce_lane = cute.arch.thread_idx()[0]
            if _reduce_lane < _reduce_stride:
                for _reduce_row in cutlass.range_constexpr(3):
                    minimum[_reduce_row, _reduce_lane] = min(minimum[_reduce_row, _reduce_lane], minimum[_reduce_row, _reduce_lane + _reduce_stride])
            cute.arch.sync_threads()
            _reduce_stride //= 2
        if cute.arch.thread_idx()[0] == 0:
            for _reduce_row in cutlass.range_constexpr(3):
                low_fragment[_reduce_row] = minimum[_reduce_row, 0]
        cute.arch.sync_threads()
        cute.arch.sync_threads()
        _reduce_stride = (128) // 2
        while _reduce_stride > 0:
            _reduce_lane = cute.arch.thread_idx()[0]
            if _reduce_lane < _reduce_stride:
                for _reduce_row in cutlass.range_constexpr(3):
                    maximum[_reduce_row, _reduce_lane] = max(maximum[_reduce_row, _reduce_lane], maximum[_reduce_row, _reduce_lane + _reduce_stride])
            cute.arch.sync_threads()
            _reduce_stride //= 2
        if cute.arch.thread_idx()[0] == 0:
            for _reduce_row in cutlass.range_constexpr(3):
                high_fragment[_reduce_row] = maximum[_reduce_row, 0]
        cute.arch.sync_threads()
        for _copy_index in range(cute.arch.thread_idx()[0], 3, cute.arch.block_dim()[0]):
            low[_copy_index] = low_fragment[_copy_index]
        cute.arch.sync_threads()
        for _copy_index in range(cute.arch.thread_idx()[0], 3, cute.arch.block_dim()[0]):
            high[_copy_index] = high_fragment[_copy_index]
        cute.arch.sync_threads()
        cute.arch.sync_threads()
        for once in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
            axis[0] = 0
            extent = cutlass.Float32(high[0] - low[0])
            for k in cutlass.range_constexpr(1, 3):
                if high[k] - low[k] > extent:
                    extent = high[k] - low[k]
                    axis[0] = k
            Tree[node, 0], Tree[node, 1], Tree[node, 3] = (
                -1,
                -1,
                -1,
            )
            Tree[node, 2] = node + 2 * size - 1
            if size == 1:
                Tree[node, 3] = cutlass.Int32(Current[first])
                LevelMap[first] = node
            else:
                rank = (first - job if level == last_internal else job)
                LevelMap[internal_offset + rank] = node
                middle = first + size // 2
                Tree[node, 0], Tree[node, 1] = (
                    node + 1,
                    node + 2 * (size // 2),
                )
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
                cute.arch.atomic_min(Rank.iterator + (vertex) * cute.get(Rank.stride, mode=[0]), cutlass.Int32(row))

@cute.kernel
def _query_extent(I: cute.Tensor, Rest: cute.Tensor, Extent: cute.Tensor):
    smem = SmemAllocator()
    lo = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    hi = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3, 128), order=(1, 0)))
    low_fragment = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    low = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    high_fragment = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    high = smem.allocate_tensor(cutlass.Float32, cute.make_ordered_layout((3,), order=(0,)))
    for _fill_index in range(cute.arch.thread_idx()[0], (3) * (128), cute.arch.block_dim()[0]):
        lo[_fill_index // (128), _fill_index % (128)] = cutlass.Float32(float("inf"))
    cute.arch.sync_threads()
    for _fill_index in range(cute.arch.thread_idx()[0], (3) * (128), cute.arch.block_dim()[0]):
        hi[_fill_index // (128), _fill_index % (128)] = -cutlass.Float32(float("inf"))
    cute.arch.sync_threads()
    for block in range(cute.ceil_div(cutlass.Int32(I[Field.collision_vertex_count]), 128)):
        for _parallel_idx in range(cute.arch.thread_idx()[0], (3) * (128), cute.arch.block_dim()[0]):
            k = (_parallel_idx // ((128)))
            lane = (_parallel_idx % (128))
            row = block * 128 + lane
            if row < cutlass.Int32(I[Field.collision_vertex_count]):
                vertex = cutlass.Int32(I[cutlass.Int32(I[Field.collision_vertices]) + row])
                value = cutlass.Float32(Rest[vertex, k])
                lo[k, lane], hi[k, lane] = (
                    min(lo[k, lane], value),
                    max(hi[k, lane], value),
                )
    cute.arch.sync_threads()
    _reduce_stride = (128) // 2
    while _reduce_stride > 0:
        _reduce_lane = cute.arch.thread_idx()[0]
        if _reduce_lane < _reduce_stride:
            for _reduce_row in cutlass.range_constexpr(3):
                lo[_reduce_row, _reduce_lane] = min(lo[_reduce_row, _reduce_lane], lo[_reduce_row, _reduce_lane + _reduce_stride])
        cute.arch.sync_threads()
        _reduce_stride //= 2
    if cute.arch.thread_idx()[0] == 0:
        for _reduce_row in cutlass.range_constexpr(3):
            low_fragment[_reduce_row] = lo[_reduce_row, 0]
    cute.arch.sync_threads()
    cute.arch.sync_threads()
    _reduce_stride = (128) // 2
    while _reduce_stride > 0:
        _reduce_lane = cute.arch.thread_idx()[0]
        if _reduce_lane < _reduce_stride:
            for _reduce_row in cutlass.range_constexpr(3):
                hi[_reduce_row, _reduce_lane] = max(hi[_reduce_row, _reduce_lane], hi[_reduce_row, _reduce_lane + _reduce_stride])
        cute.arch.sync_threads()
        _reduce_stride //= 2
    if cute.arch.thread_idx()[0] == 0:
        for _reduce_row in cutlass.range_constexpr(3):
            high_fragment[_reduce_row] = hi[_reduce_row, 0]
    cute.arch.sync_threads()
    for _copy_index in range(cute.arch.thread_idx()[0], 3, cute.arch.block_dim()[0]):
        low[_copy_index] = low_fragment[_copy_index]
    cute.arch.sync_threads()
    for _copy_index in range(cute.arch.thread_idx()[0], 3, cute.arch.block_dim()[0]):
        high[_copy_index] = high_fragment[_copy_index]
    cute.arch.sync_threads()
    cute.arch.sync_threads()
    for once in range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
        Extent[3] = cutlass.Float32(0)
        for k in cutlass.range_constexpr(3):
            Extent[k] = low[k]
            Extent[3] = max(cutlass.Float32(Extent[3]), high[k] - low[k])

@cute.kernel
def _query_keys(I: cute.Tensor, Rest: cute.Tensor, Rank: cute.Tensor, Extent: cute.Tensor, Keys: cute.Tensor, Leaves: cute.Tensor, Order: cute.Tensor):
    _block = cute.arch.block_idx()[0]
    for _lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
        row = _block * 128 + _lane
        if row < cute.size(Order, mode=[0]) and row < cutlass.Int32(I[Field.collision_vertex_count]):
            vertex = cutlass.Int32(I[cutlass.Int32(I[Field.collision_vertices]) + row])
            code = cutlass.Uint64(cutlass.Uint64(0))
            if cutlass.Int32(Rank[vertex]) >= cute.size(Leaves, mode=[0]) and cutlass.Float32(Extent[3]) > 0:
                for k in cutlass.range_constexpr(3):
                    relative = (
                        cutlass.Float32(Rest[vertex, k]) - cutlass.Float32(Extent[k])
                    ) / cutlass.Float32(Extent[3])
                    bits = cutlass.Uint64(cutlass.Uint64(cute.math.floor(relative * cutlass.Float32((1 << 21) - 1))))
                    bits = cutlass.Uint64((bits | bits << cutlass.Uint64(32)) & cutlass.Uint64(
                        8725724278095871
                    ))
                    bits = cutlass.Uint64((bits | bits << cutlass.Uint64(16)) & cutlass.Uint64(
                        8725728556220671
                    ))
                    bits = cutlass.Uint64((bits | bits << cutlass.Uint64(8)) & cutlass.Uint64(
                        1157144660301377551
                    ))
                    bits = cutlass.Uint64((bits | bits << cutlass.Uint64(4)) & cutlass.Uint64(
                        1207822528635744451
                    ))
                    bits = cutlass.Uint64((bits | bits << cutlass.Uint64(2)) & cutlass.Uint64(
                        1317624576693539401
                    ))
                    code = cutlass.Uint64(code | bits << cutlass.Uint64(k))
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

@variants(())
@cute.jit
def centers(
    rest: cute.Tensor,
    primitives: cute.Tensor,
    centers: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(primitives, mode=[0]) > 0:
        _centers(rest, primitives, centers).launch(
            grid=[cute.ceil_div(cute.size(primitives, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )

@variants(())
@cute.jit
def bvh_level(
    primitives: cute.Tensor,
    centers: cute.Tensor,
    current: cute.Tensor,
    queue: cute.Tensor,
    tree: cute.Tensor,
    levelmap: cute.Tensor,
    keys: cute.Tensor,
    level: cutlass.Int32,
    local_sort: cutlass.Int32,
    internal_offset: cutlass.Int32,
    last_internal: cutlass.Int32,
    stream: cuda.CUstream,
):
    _bvh_level(primitives, centers, current, queue, tree, levelmap, keys, level, local_sort, internal_offset, last_internal).launch(
        grid=[1 << level, 1, 1], block=[128, 1, 1], stream=stream,
    )

@variants(())
@cute.jit
def leaf_ranks(
    i: cute.Tensor,
    tree: cute.Tensor,
    leaves: cute.Tensor,
    rank: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(leaves, mode=[0]) > 0:
        _leaf_ranks(i, tree, leaves, rank).launch(
            grid=[cute.ceil_div(cute.size(leaves, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )

@variants(())
@cute.jit
def query_extent(
    i: cute.Tensor,
    rest: cute.Tensor,
    extent: cute.Tensor,
    stream: cuda.CUstream,
):
    _query_extent(i, rest, extent).launch(
        grid=[1, 1, 1], block=[128, 1, 1], stream=stream,
    )

@variants(())
@cute.jit
def query_keys(
    i: cute.Tensor,
    rest: cute.Tensor,
    rank: cute.Tensor,
    extent: cute.Tensor,
    keys: cute.Tensor,
    leaves: cute.Tensor,
    order: cute.Tensor,
    stream: cuda.CUstream,
):
    if cute.size(order, mode=[0]) > 0:
        _query_keys(i, rest, rank, extent, keys, leaves, order).launch(
            grid=[cute.ceil_div(cute.size(order, mode=[0]), 128), 1, 1], block=[128, 1, 1], stream=stream,
        )

@variants((0,), (1,))
@cute.jit
def query_plan(
    kind: cutlass.Constexpr,
    i: cute.Tensor,
    tree: cute.Tensor,
    leaves: cute.Tensor,
    order: cute.Tensor,
    plan: cute.Tensor,
    stream: cuda.CUstream,
):
    _query_plan(kind, i, tree, leaves, order, plan).launch(
        grid=[cute.ceil_div(cute.size(order, mode=[0]) + (8 if kind == 0 else 2), 128), 1, 1], block=[128, 1, 1], stream=stream,
    )

def aot_exports() -> Iterator[tuple[Callable[..., object], tuple[int, ...], str]]:
    yield centers, (), "contact_preparation_centers"
    yield bvh_level, (), "contact_preparation_bvh_level"
    yield leaf_ranks, (), "contact_preparation_leaf_ranks"
    yield query_extent, (), "contact_preparation_query_extent"
    yield query_keys, (), "contact_preparation_query_keys"
    yield query_plan, (0,), "contact_preparation_query_plan_0"
    yield query_plan, (1,), "contact_preparation_query_plan_1"

def aot_arguments(function, choices):
    stream = make_fake_stream()
    if function is centers:
        args = (cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), stream,)
    elif function is bvh_level:
        args = (cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Uint32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), stream,)
    elif function is leaf_ranks:
        args = (cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), stream,)
    elif function is query_extent:
        args = (cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), stream,)
    elif function is query_keys:
        args = (cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Uint32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), stream,)
    else:
        args = (*choices, cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,)), cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1)), stream,)
    return args
