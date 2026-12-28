"""Incremental eight-lane traversal of Morton-ordered wide trees."""

from typing import Optional

import cutlass as c
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants
from enjade.common.views import local_arrays
from enjade.contact.bvh import outside_root
from enjade.contact.views import block_any
from enjade.solver._schedule.bounds import Scene, eligible, first_lane, inspect, layout, query_bounds


@cute.jit
def _read(bounds, offset):
    result, = local_arrays(1, (6,))
    for k in c.range_constexpr(6):
        result[k] = bounds[offset + k]
    return result


@cute.jit
def _inside(x, ref, r):
    ok = c.Boolean(True)
    for k in c.range_constexpr(6):
        ok = ok and abs(x[k] - ref[k]) <= r
    return ok


@cute.jit
def _overlaps(x, y, pad):
    ok = c.Boolean(True)
    for k in c.range_constexpr(3):
        mag = max(1.0, max(max(abs(x[k]), abs(x[k + 3])), max(abs(y[k]), abs(y[k + 3]))))
        p = pad + 4e-6 * mag
        ok = ok and x[k] <= y[k + 3] + p and y[k] <= x[k + 3] + p
    return ok


@cute.kernel
def _changed(bounds: cute.Tensor, leaves: cute.Tensor, previous: cute.Tensor,
             changes: cute.Tensor, nl: c.Int32, groups: c.Int32, slack: c.Float32):
    block = cute.arch.block_idx()[0]
    tid = cute.arch.thread_idx()[0]
    first = c.Int32(c.Int64(block) * nl // groups)
    end = c.Int32(c.Int64(block + 1) * nl // groups)
    moved = c.Boolean(False)
    box, = local_arrays(1, (6,))
    box.fill(c.Float32(float("inf")))
    for i in range(first + tid, end, 128):
        live = _read(bounds, 6 * leaves[i])
        if not _inside(live, _read(previous, 6 * i), slack):
            for j in c.range_constexpr(6):
                previous[6 * i + j] = live[j]
                v = live[j] if c.const_expr(j < 3) else -live[j]
                box[j] = min(box[j], v)
            moved = c.Boolean(True)
    partial = SmemAllocator().allocate_tensor(c.Float32, cute.make_layout((24,)))
    if block_any(moved):
        for j in c.range_constexpr(6):
            v = box[j]
            for k in c.range_constexpr(5):
                v = min(v, cute.arch.shuffle_sync_down(v, 16 >> k))
            if tid % 32 == 0:
                partial[4 * j + tid // 32] = v
        cute.arch.sync_threads()
        if tid < 6:
            v = partial[4 * tid]
            for j in c.range_constexpr(1, 4):
                v = min(v, partial[4 * tid + j])
            changes[6 * block + tid] = v if tid < 3 else -v
    else:
        if tid == 0:
            changes[6 * block] = c.Float32(float("inf"))


@cute.jit
def _emit(s, left, own, prim, child, nodes, dirty, ee: c.Constexpr, box: c.Constexpr):
    test = dirty
    if c.const_expr(nodes is not None):
        if not dirty:
            test = nodes[child] != 0
    if test:
        inspect(s, left, own, prim, child, ee, box)


@cute.kernel
def _local(ee: c.Constexpr, box: c.Constexpr, incremental: c.Constexpr,
           bounds: cute.Tensor, dop: cute.Tensor, x: cute.Tensor, step: cute.Tensor,
           settings: cute.Tensor, control: cute.Tensor, size: cute.Tensor, rows: cute.Tensor,
           status: cute.Tensor, cap: c.Int32, slack: c.Float32,
           plan: cute.Tensor, items: cute.Tensor, integers: cute.Tensor,
           nl: c.Int32, vertices: Optional[cute.Tensor], nodes: Optional[cute.Tensor],
           wide: cute.Tensor, changes: cute.Tensor, cache: cute.Tensor,
           candidates: cute.Tensor, stats: cute.Tensor, width: c.Int32, frontier: c.Int32, workers: c.Int32):
    s = Scene(bounds, dop, x, step, settings, control, size, rows, status, cap, slack)
    tid = cute.arch.thread_idx()[0]
    lane = tid % 8
    mask = c.Uint32(255) << (tid % 32 & ~7)
    lower = (c.Uint32(1) << (tid % 32)) - c.Uint32(1)
    stack = SmemAllocator().allocate_tensor(c.Int32, cute.make_layout((1280,)))
    nq = cute.size(plan) // 2
    for tile in range(cute.arch.block_idx()[0], (nq + 15) // 16, workers):
        q = tile * 16 + tid // 8
        # Fix the participating lanes before eight-lane groups diverge on cache validity.
        active = q < nq and control[0] != 0
        left, own = c.Int32(0), c.Int32(0)
        pad = settings[1] + 2.0 * slack
        b, = local_arrays(1, (6,))
        if active:
            left, own = plan[2 * q], plan[2 * q + 1]
            b.store(query_bounds(s, left, own, ee, box).load())
            if c.const_expr(not ee):
                if frontier != 0:
                    outside = c.Boolean(False)
                    for k in c.range_constexpr(3):
                        outside = outside or outside_root(b[k], b[3 + k], bounds[k], bounds[3 + k], pad)
                    if outside:
                        # A skipped row cannot retain a certificate across a target recenter.
                        if lane == 0:
                            cache[8 * q + 7] = 0.0
                        active = c.Boolean(False)
        live = cute.arch.vote_ballot_sync(active)
        if active:
            dirty = c.Boolean(True)
            if c.const_expr(incremental):
                if c.const_expr(ee):
                    dirty = (vertices[items[4 * left]] != 0 or vertices[items[4 * left + 1]] != 0
                             or nodes[own] != 0)
                else:
                    dirty = vertices[left] != 0
            row = _read(cache, 8 * q)
            count = cache[8 * q + 7].bitcast(c.Int32) - 1
            radius = cache[8 * q + 6]
            valid = count >= 0 and pad <= radius and _inside(b, row, slack)
            offset = c.Int64(q) * width * 2
            if valid:
                stale = c.Boolean(False)
                for i in range(lane, cute.size(changes) // 6, 8):
                    if changes[6 * i] != c.Float32(float("inf")):
                        stale = stale or _overlaps(row, _read(changes, 6 * i), radius + 2.0 * slack)
                valid = (cute.arch.vote_ballot_sync(stale, mask) & mask) == 0
            hits = cute.arch.vote_ballot_sync(valid and lane == 0, live)
            misses = cute.arch.vote_ballot_sync(not valid and lane == 0, live)
            if tid % 32 == first_lane(live):
                if hits != 0:
                    cute.arch.atomic_add(stats.iterator, c.Int64(cute.arch.popc(hits)))
                if misses != 0:
                    cute.arch.atomic_add(stats.iterator + 1, c.Int64(cute.arch.popc(misses)))
            if valid:
                for i in range(lane, count, 8):
                    prim = candidates[offset + 2 * i]
                    child = candidates[offset + 2 * i + 1]
                    _emit(s, left, own, prim, child, nodes, dirty, ee, box)
            else:
                # Store the entire candidate list even when emission is restricted
                # to changed nodes. Overflow invalidates reuse without dropping pairs.
                item = left if c.const_expr(ee) else nl + left
                node, top, n = c.Int32(0), c.Int32(0), c.Int32(0)
                while node >= 0:
                    child = wide[16 * node + lane]
                    prim = wide[16 * node + 8 + lane]
                    hit = child >= 0
                    if c.const_expr(ee):
                        if (child + 1 if prim >= 0 else -prim - 1) <= own + 1:
                            hit = c.Boolean(False)
                    if hit:
                        hit = _overlaps(b, _read(bounds, 6 * child), pad + 3.0 * slack)
                    candidate = c.Boolean(False)
                    if hit and prim >= 0:
                        candidate = eligible(items, item, prim, integers, ee)
                    bits = cute.arch.vote_ballot_sync(candidate, mask) & mask
                    if candidate:
                        index = n + c.Int32(cute.arch.popc(bits & lower))
                        if index < width:
                            candidates[offset + 2 * index] = prim
                            candidates[offset + 2 * index + 1] = child
                        _emit(s, left, own, prim, child, nodes, dirty, ee, box)
                    n += c.Int32(cute.arch.popc(bits))
                    sub = cute.arch.vote_ballot_sync(hit and prim < 0, mask) & mask
                    if sub != 0:
                        last = (31 - c.Int32(cute.arch.clz(sub))) % 8
                        pending = c.Int32(cute.arch.popc(sub)) - 1
                        if top + pending >= 80:
                            if lane == 0:
                                cute.arch.atomic_or(status.iterator + 2, c.Int32(5))
                                cache[8 * q + 7] = 0.0
                            node = -1
                            n = -1
                        else:
                            if hit and prim < 0 and lane != last:
                                stack[80 * (tid // 8) + top + c.Int32(cute.arch.popc(sub & lower))] = child
                            top += pending
                            node = cute.arch.shuffle_sync(child, last, mask=mask, mask_and_clamp=0x181f)
                    elif top > 0:
                        top -= 1
                        cute.arch.sync_warp(mask)
                        node = stack[80 * (tid // 8) + top]
                        cute.arch.sync_warp(mask)
                    else:
                        node = -1
                if lane == 0 and n >= 0:
                    for j in c.range_constexpr(6):
                        cache[8 * q + j] = b[j]
                    cache[8 * q + 6] = pad
                    length = n + 1 if n <= width else 0
                    cache[8 * q + 7] = length.bitcast(c.Float32)
                    if n > width:
                        cute.arch.atomic_add(stats.iterator + 2, c.Int64(1))


@variants(())
@kernel_launcher(_changed)
@cute.jit
def changed(*args):
    a = changed.arguments(*args)
    _changed(*args[:-1]).launch(grid=(a.groups, 1, 1), block=(128, 1, 1), smem=96, stream=a.stream)


@variants((False, False, False), (True, False, False), (False, True, False),
          (False, False, True), (True, False, True))
@kernel_launcher(_local)
@cute.jit
def local(*args):
    _local(*args[:-1]).launch(grid=(args[-2], 1, 1), block=(128, 1, 1), smem=5120, stream=args[-1])


def aot_exports():
    return kernel_exports("schedule", changed, local)


def aot_arguments(function, choices):
    return tensor_arguments(function, choices, layout, enabled=lambda name: choices[-1])
