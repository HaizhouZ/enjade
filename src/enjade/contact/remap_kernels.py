"""Preserve accepted contact rows across changes of collision feature IDs."""
from typing import Optional

import cutlass
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel


@cute.jit
def _map(v, features, shift):
    out = v
    if v >= 0:
        out = v + shift
        if cutlass.const_expr(features is not None):
            if v < cute.size(features):
                out = features[v]
    return out


@cute.jit
def _ordered(x, y, features, shift):
    u = _map(x, features, shift)
    v = _map(y, features, shift)
    return u >= 0 and v >= 0 and ((x < y) == (u < v))


@cute.kernel
def _mark(explicit: cutlass.Constexpr, keys: cute.Tensor, ids: cute.Tensor, data: cute.Tensor,
          previous: cute.Tensor, control: cute.Tensor, moved: Optional[cute.Tensor],
          features: Optional[cute.Tensor], prefix: cute.Tensor, cap: cutlass.Int32,
          start: cutlass.Int32, stop: cutlass.Int32, shift: cutlass.Int32, workers: cutlass.Int32):
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    for r in range(tid, control[1], workers * 128):
        slot = previous[r]
        keep = cutlass.Boolean(True)
        for j in cutlass.range_constexpr(4):
            v = ids[j * cap + slot]
            if v >= 0:
                if _map(v, features, shift) < 0:
                    keep = cutlass.Boolean(False)
                if cutlass.const_expr(not explicit):
                    if start <= v and v < stop:
                        if moved[v - start] != 0:
                            keep = cutlass.Boolean(False)
        if cutlass.const_expr(explicit):
            # Reversing either canonical pair would also reverse the normal.
            keep = keep and _ordered(keys[slot], keys[cap + slot], features, shift)
            x = data[3 * cap + slot].bitcast(cutlass.Int32)
            y = data[4 * cap + slot].bitcast(cutlass.Int32)
            keep = keep and _ordered(x, y, features, shift)
        prefix[r] = cutlass.Int32(keep)


@cute.kernel
def _restore(explicit: cutlass.Constexpr, filtered: cutlass.Constexpr,
             keys: cute.Tensor, ids: cute.Tensor, weights: cute.Tensor, data: cute.Tensor,
             state: cute.Tensor, previous: cute.Tensor, control: cute.Tensor, masks: cute.Tensor,
             area: cute.Tensor, new_keys: cute.Tensor, new_ids: cute.Tensor,
             new_weights: cute.Tensor, new_data: cute.Tensor, new_state: cute.Tensor,
             new_previous: cute.Tensor, new_control: cute.Tensor, new_masks: cute.Tensor,
             new_area: cute.Tensor, rows: cute.Tensor, free_count: cute.Tensor,
             features: Optional[cute.Tensor], prefix: Optional[cute.Tensor],
             cap: cutlass.Int32, capacity: cutlass.Int32, width: cutlass.Int32,
             shift: cutlass.Int32, copy_area: cutlass.Int32, workers: cutlass.Int32):
    tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
    n = control[1]
    if tid == 0:
        kept = n
        if cutlass.const_expr(filtered):
            if n > 0:
                kept = prefix[n - 1]
        new_control[1] = kept
        free_count[0] = capacity - kept
    for r in range(tid, n, workers * 128):
        out = r
        keep = cutlass.Boolean(True)
        if cutlass.const_expr(filtered):
            out = prefix[r - 1] if r > 0 else 0
            keep = prefix[r] != out
        if keep:
            slot = previous[r]
            rows[out] = out
            new_previous[out] = out
            new_masks[out] = masks[slot]
            if copy_area != 0:
                new_area[out] = area[slot]
            for j in cutlass.range_constexpr(2):
                new_keys[j * capacity + out] = _map(keys[j * cap + slot], features, shift)
            for j in cutlass.range_constexpr(4):
                new_ids[j * capacity + out] = _map(ids[j * cap + slot], features, shift)
                new_weights[j * capacity + out] = weights[j * cap + slot]
            for j in cutlass.range_constexpr(8):
                new_state[8 * out + j] = state[8 * slot + j]
            for j in range(width):
                value = data[j * cap + slot]
                if j == 3 or j == 4:
                    value = _map(value.bitcast(cutlass.Int32), features, shift).bitcast(cutlass.Float32)
                new_data[j * capacity + out] = value


mark = worker_kernel(_mark, 128, (False,), (True,))
restore = worker_kernel(_restore, 128, (False, False), (False, True), (True, True))


def aot_exports():
    return kernel_exports("remap", mark, restore)


def aot_arguments(function, choices):
    floats = {"weights", "state", "data", "area"}
    return tensor_arguments(function, choices, lambda name: (
        1, "f" if name.removeprefix("new_") in floats else "i",
    ), enabled=lambda name: choices[-1] if name == "prefix" else (name == "features") == choices[0])
