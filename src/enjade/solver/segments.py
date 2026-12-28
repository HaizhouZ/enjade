"""Save and restore disjoint 32-bit state segments on the current stream."""

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel


@cute.kernel
def _segments(save: cutlass.Constexpr, byte_mask: cutlass.Constexpr, table: cute.Tensor,
              mask: cute.Tensor, count: cutlass.Int32, workers: cutlass.Int32):
    for row in range(cute.arch.block_idx()[0], count, workers):
        base = 7 * row
        selected = cutlass.Boolean(True)
        if cutlass.const_expr(not save):
            selected = mask[cutlass.Int32(table[base + 3])] != 0
        if selected:
            n = table[base + 2]
            step = table[base + 6]
            dst = cute.make_tensor(cute.make_ptr(cutlass.Uint32, table[base]), cute.make_layout(n))
            src = cute.make_tensor(cute.make_ptr(cutlass.Uint32, table[base + 1]), cute.make_layout(n))
            i = cutlass.Int64(cute.arch.thread_idx()[0])
            while i < n:
                if cutlass.const_expr(save):
                    src[i] = dst[i * step]
                else:
                    if table[base + 1] != 0:
                        dst[i * step] = src[i]
                    else:
                        dst[i * step] = cutlass.Uint32(table[base + 4] + i * table[base + 5])
                i += 128


segments = worker_kernel(_segments, 128, (False, False), (False, True), (True, False))


def aot_exports():
    return kernel_exports("segments", segments)


def aot_arguments(function, choices):
    return tensor_arguments(function, choices, lambda name: (1, "i64" if name == "table" else "b" if choices[1] else "i"))
