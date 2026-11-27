"""GPU preparation primitives; host loops depend only on input extents."""
from __future__ import annotations

import cutlass
from cutlass import cute
from vertex_lab.aot.declarations import variants
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda


@cute.jit
def before(Keys, a, b, packed):
    less = cutlass.Boolean(False)
    equal = cutlass.Boolean(True)
    for field in range(Keys.shape[1]):
        if cutlass.const_expr(not packed):
            left = cutlass.Uint64(cutlass.Uint32(Keys[a, field]))
            right = cutlass.Uint64(cutlass.Uint32(Keys[b, field]))
            less = less or (equal and left < right)
            equal = equal and left == right
        else:
            less = less or (equal and Keys[a, field] < Keys[b, field])
            equal = equal and Keys[a, field] == Keys[b, field]
    return less or (equal and a < b)


@cute.jit
def block_sort(Keys, Indices, count, packed):
    lane = cute.arch.thread_idx()[0]
    for stage in range(7):
        for step in range(stage + 1):
            other = lane ^ (1 << (stage - step))
            if lane < other:
                a, b = cutlass.Int32(Indices[lane]), cutlass.Int32(Indices[other])
                less = cutlass.Boolean(False)
                if a < count:
                    if b < count:
                        less = before(Keys, a, b, packed)
                    else:
                        less = True
                ascending = (lane & (1 << (stage + 1))) == 0
                if (ascending and not less) or (not ascending and less):
                    Indices[lane], Indices[other] = b, a
            cute.arch.sync_threads()


@cute.jit
def scan_tile(Input, Output, Totals, width, row, block):
    lane = cute.arch.thread_idx()[0]
    column = block * 128 + lane
    value = cutlass.Int32(0)
    if column < width:
        value = Input[row * width + column]
    for level in cutlass.range_constexpr(5):
        prior = cute.arch.shuffle_sync_up(value, 1 << level, mask_and_clamp=0)
        if lane % 32 >= 1 << level:
            value += prior
    sums = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 4), cute.make_layout((4,)))
    if lane % 32 == 31:
        sums[lane // 32] = value
    cute.arch.sync_threads()
    for warp in cutlass.range_constexpr(4):
        if warp < lane // 32:
            value += sums[warp]
    if column < width:
        Output[row * width + column] = value
    if width > 128 and lane == 127:
        Totals[row * cute.ceil_div(width, 128) + block] = value


@cute.jit
def add_tile(Output, Totals, width, row, block):
    column = block * 128 + cute.arch.thread_idx()[0]
    if column < width and block > 0:
        Output[row * width + column] += Totals[row * cute.ceil_div(width, 128) + block - 1]


@cute.kernel
def _block_work(packed: cutlass.Constexpr, Keys: cute.Tensor, Order: cute.Tensor):
    n, width = cute.size(Keys, mode=[0]), cute.size(Keys, mode=[1])
    block = cute.arch.block_idx()[0]
    lane = cute.arch.thread_idx()[0]
    indices = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 128), cute.make_layout((128,)))
    local_keys = cute.make_tensor(
        cute.arch.get_dyn_smem(Keys.element_type), cute.make_layout((128, width), stride=(width, 1)),
    )
    i = block * 128 + lane
    for field in range(width):
        value = cutlass.Int64(0x7FFFFFFFFFFFFFFF) if packed else cutlass.Uint32(0xFFFFFFFF)
        if i < n:
            value = cutlass.Int64(Keys[i, field]) if packed else cutlass.Uint32(Keys[i, field])
        local_keys[lane, field] = value
    indices[lane] = lane
    cute.arch.sync_threads()
    block_sort(local_keys, indices, min(128, n - block * 128), packed)
    if i < n:
        Order[i] = block * 128 + indices[lane]

@cute.kernel
def _merge_work(packed: cutlass.Constexpr, Keys: cute.Tensor, Input: cute.Tensor, Output: cute.Tensor, half: cutlass.Int32):
    n = cute.size(Keys, mode=[0])
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < n:
        start = i // (2 * half) * (2 * half)
        middle = min(start + half, n)
        end = min(start + 2 * half, n)
        left = cutlass.Int32(middle if i < middle else start)
        right = cutlass.Int32(end if i < middle else middle)
        base = left
        own = start if i < middle else middle
        identity = cutlass.Int32(Input[i])
        while left < right:
            mid = (left + right) // 2
            precedes = cutlass.Boolean(False)
            if packed:
                candidate = cutlass.Int32(Input[mid])
                other = cutlass.Int64(Keys[candidate, 0])
                key = cutlass.Int64(Keys[identity, 0])
                precedes = other < key or (other == key and candidate < identity)
            else:
                precedes = before(Keys, Input[mid], identity, packed)
            if precedes:
                left = mid + 1
            else:
                right = mid
        Output[start + i - own + left - base] = identity


@cute.jit
def unique_start(keys, order, i, current):
    first = cutlass.Boolean(i == 0)
    if i > 0:
        previous = order[i - 1]
        for field in range(keys.shape[1]):
            first = first or keys[current, field] != keys[previous, field]
    return first


@cute.kernel
def _unique_flags(keys: cute.Tensor, order: cute.Tensor, flags: cute.Tensor):
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < cute.size(keys, mode=[0]):
        flags[i] = cutlass.Int32(unique_start(keys, order, i, order[i]))


@cute.kernel
def _unique_publish(
    keys: cute.Tensor, order: cute.Tensor, prefix: cute.Tensor,
    representatives: cute.Tensor, inverse: cute.Tensor, metadata: cute.Tensor,
    offset: cutlass.Int32, require_pairs: cutlass.Int32,
):
    unique_n, unique_width = cute.size(keys, mode=[0]), cute.size(keys, mode=[1])
    i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if i < unique_n:
        group = cutlass.Int32(prefix[i]) - 1
        inverse[cutlass.Int32(order[i])] = group
        first = i == 0 or prefix[i] != prefix[max(0, i - 1)]
        if first:
            representatives[group] = order[i]
        if require_pairs != 0:
            next_same = cutlass.Boolean(i + 1 < unique_n)
            if i + 1 < unique_n:
                for field in range(unique_width):
                    next_same = next_same and keys[order[i], field] == keys[order[i + 1], field]
            if (not first) == next_same:
                cute.arch.atomic_or(metadata.iterator + cute.crd2idx(offset + 2, metadata.layout), cutlass.Int32(1))
        if i == unique_n - 1:
            metadata[offset] = prefix[i]



@cute.kernel
def _scan_local(Input: cute.Tensor, Output: cute.Tensor, Totals: cute.Tensor, width: cutlass.Int32):
    block, row, _ = cute.arch.block_idx()
    scan_tile(Input, Output, Totals, width, row, block)


@cute.kernel
def _scan_add(Output: cute.Tensor, Totals: cute.Tensor, width: cutlass.Int32):
    block, row, _ = cute.arch.block_idx()
    add_tile(Output, Totals, width, row, block)


@variants((False,), (True,))
@cute.jit
def order_block(packed: cutlass.Constexpr, keys: cute.Pointer, order: cute.Pointer,
                n: cutlass.Int32, width: cutlass.Int32, key_row: cutlass.Int64,
                key_col: cutlass.Int64, order_stride: cutlass.Int64, stream: cuda.CUstream):
    K = cute.make_tensor(keys, cute.make_layout((n, width), stride=(key_row, key_col)))
    O = cute.make_tensor(order, cute.make_layout((n,), stride=(order_stride,)))
    if n > 0:
        _block_work(packed, K, O).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1),
            smem=128 * width * (8 if packed else 4), stream=stream)


@variants((False,), (True,))
@cute.jit
def order_merge(packed: cutlass.Constexpr, keys: cute.Pointer, input_ptr: cute.Pointer,
                output_ptr: cute.Pointer, n: cutlass.Int32, width: cutlass.Int32,
                key_row: cutlass.Int64, key_col: cutlass.Int64, input_stride: cutlass.Int64,
                output_stride: cutlass.Int64, half: cutlass.Int32, stream: cuda.CUstream):
    K = cute.make_tensor(keys, cute.make_layout((n, width), stride=(key_row, key_col)))
    I = cute.make_tensor(input_ptr, cute.make_layout((n,), stride=(input_stride,)))
    O = cute.make_tensor(output_ptr, cute.make_layout((n,), stride=(output_stride,)))
    if n > 0:
        _merge_work(packed, K, I, O, half).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def scan_local(input_ptr: cute.Pointer, output_ptr: cute.Pointer, totals: cute.Pointer,
               rows: cutlass.Int32, width: cutlass.Int32, input_stride: cutlass.Int64,
               output_stride: cutlass.Int64, total_stride: cutlass.Int64, stream: cuda.CUstream):
    I = cute.make_tensor(input_ptr, cute.make_layout((rows * width,), stride=(input_stride,)))
    O = cute.make_tensor(output_ptr, cute.make_layout((rows * width,), stride=(output_stride,)))
    T = cute.make_tensor(totals, cute.make_layout((rows * cute.ceil_div(width, 128),), stride=(total_stride,)))
    if rows > 0 and width > 0:
        _scan_local(I, O, T, width).launch(grid=(cute.ceil_div(width, 128), rows, 1), block=(128, 1, 1), stream=stream)


@variants(())
@cute.jit
def scan_add(output_ptr: cute.Pointer, totals: cute.Pointer, rows: cutlass.Int32,
             width: cutlass.Int32, output_stride: cutlass.Int64, total_stride: cutlass.Int64,
             stream: cuda.CUstream):
    O = cute.make_tensor(output_ptr, cute.make_layout((rows * width,), stride=(output_stride,)))
    T = cute.make_tensor(totals, cute.make_layout((rows * cute.ceil_div(width, 128),), stride=(total_stride,)))
    if rows > 0 and width > 0:
        _scan_add(O, T, width).launch(grid=(cute.ceil_div(width, 128), rows, 1), block=(128, 1, 1), stream=stream)


@variants((False,), (True,))
@cute.jit
def unique_flags(packed: cutlass.Constexpr, keys: cute.Pointer, order: cute.Pointer,
                 flags: cute.Pointer, n: cutlass.Int32, width: cutlass.Int32,
                 key_row: cutlass.Int64, key_col: cutlass.Int64, order_stride: cutlass.Int64,
                 flags_stride: cutlass.Int64, stream: cuda.CUstream):
    K = cute.make_tensor(keys, cute.make_layout((n, width), stride=(key_row, key_col)))
    O = cute.make_tensor(order, cute.make_layout((n,), stride=(order_stride,)))
    F = cute.make_tensor(flags, cute.make_layout((n,), stride=(flags_stride,)))
    if n > 0:
        _unique_flags(K, O, F).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)


@variants((False,), (True,))
@cute.jit
def unique_publish(packed: cutlass.Constexpr, keys: cute.Pointer, order: cute.Pointer,
                   prefix: cute.Pointer, representatives: cute.Pointer, inverse: cute.Pointer,
                   metadata: cute.Pointer, n: cutlass.Int32, width: cutlass.Int32,
                   key_row: cutlass.Int64, key_col: cutlass.Int64, order_stride: cutlass.Int64,
                   prefix_stride: cutlass.Int64, representatives_stride: cutlass.Int64,
                   inverse_stride: cutlass.Int64, metadata_stride: cutlass.Int64,
                   offset: cutlass.Int32, require_pairs: cutlass.Int32, stream: cuda.CUstream):
    K = cute.make_tensor(keys, cute.make_layout((n, width), stride=(key_row, key_col)))
    O = cute.make_tensor(order, cute.make_layout((n,), stride=(order_stride,)))
    P = cute.make_tensor(prefix, cute.make_layout((n,), stride=(prefix_stride,)))
    R = cute.make_tensor(representatives, cute.make_layout((n,), stride=(representatives_stride,)))
    I = cute.make_tensor(inverse, cute.make_layout((n,), stride=(inverse_stride,)))
    M = cute.make_tensor(metadata, cute.make_layout((offset + 3,), stride=(metadata_stride,)))
    if n > 0:
        _unique_publish(K, O, P, R, I, M, offset, require_pairs).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)


def aot_exports():
    for function in (order_block, order_merge, scan_local, scan_add, unique_flags, unique_publish):
        for choices in function.aot_choices:
            suffix = "_" + str(choices[0]).lower() if choices else ""
            yield function, choices, "preparation_" + function.__name__ + suffix


def aot_arguments(function, choices):
    pointer = lambda dtype: cute.runtime.make_ptr(dtype, 0, cute.AddressSpace.gmem)
    i32, i64, stream = cutlass.Int32(0), cutlass.Int64(0), make_fake_stream()
    key = pointer(cutlass.Int64 if choices and choices[0] else cutlass.Uint32)
    word = lambda: pointer(cutlass.Int32)
    if function is order_block:
        args = (*choices, key, word(), i32, i32, i64, i64, i64, stream)
    elif function is order_merge:
        args = (*choices, key, word(), word(), i32, i32, i64, i64, i64, i64, i32, stream)
    elif function is scan_local:
        args = (word(), word(), word(), i32, i32, i64, i64, i64, stream)
    elif function is scan_add:
        args = (word(), word(), i32, i32, i64, i64, stream)
    elif function is unique_flags:
        args = (*choices, key, word(), word(), i32, i32, i64, i64, i64, i64, stream)
    else:
        args = (*choices, key, word(), word(), word(), word(), word(), i32, i32,
                i64, i64, i64, i64, i64, i64, i64, i32, i32, stream)
    return args
