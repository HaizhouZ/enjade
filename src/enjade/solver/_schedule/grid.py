"""Spatial hash with a conservative Morton group traversal for spills and wide queries."""

from typing import Optional

import cutlass as c
from cutlass import cute

from enjade.aot.declarations import kernel_exports, tensor_arguments, worker_kernel
from enjade.common.views import local_arrays, view
from enjade.contact.accd import triangle_interval
from enjade.solver._schedule.bounds import Scene, eligible, first_lane, inspect, layout, query_bounds


@cute.jit
def _key(x, y, z, mask):
    h = ((c.Uint32(x >> 2) * c.Uint32(73856093)) ^ (c.Uint32(y >> 2) * c.Uint32(19349663))
         ^ (c.Uint32(z >> 2) * c.Uint32(83492791)))
    return (c.Int32((h ^ (h >> 16)) << 6) & mask) | ((z & 3) << 4) | ((y & 3) << 2) | (x & 3)


@cute.jit
def _addresses(nl, bins):
    groups = (nl + 31) // 32
    full = bins + 4 + bins * (32 if nl <= 65536 else 64)
    leaves = full + 16 * groups
    return full, full + 8 * groups, leaves, leaves + 8 * nl


@cute.jit
def _store(work, at, b, bits, base):
    for k in c.range_constexpr(3):
        work[at + k] = b[k].bitcast(c.Int32)
        work[at + 4 + k] = b[k + 3].bitcast(c.Int32)
    work[at + 3] = c.Int32(bits)
    work[at + 7] = base


@cute.jit
def _group(work, at, b, bits, base, bins, spill: c.Constexpr):
    lane = cute.arch.thread_idx()[0] % 32
    result, = local_arrays(1, (6,))
    for k in c.range_constexpr(6):
        v = b[k] if c.const_expr(k < 3) else -b[k]
        if (bits & (c.Uint32(1) << lane)) == 0:
            v = c.Float32(float("inf"))
        for j in c.range_constexpr(5):
            v = min(v, cute.arch.shuffle_sync_down(v, 16 >> j))
        result[k] = v if c.const_expr(k < 3) else -v
    if lane == 0:
        if c.const_expr(spill):
            group = cute.arch.atomic_add(work.iterator + bins, c.Int32(1))
        else:
            group = base // 32
        _store(work, at + group * 8, result, bits, base)


@cute.kernel
def _build(group_only: c.Constexpr, track: c.Constexpr, bounds: cute.Tensor, control: cute.Tensor,
           order: cute.Tensor, work: cute.Tensor, bins: c.Int32, cell: c.Float32,
           nodes: Optional[cute.Tensor], workers: c.Int32):
    nl = cute.size(order) // 2
    full, spill, leaves, changed = _addresses(nl, bins)
    tid = cute.arch.thread_idx()[0]
    if control[0] != 0:
        for tile in range(cute.arch.block_idx()[0], (nl + 127) // 128, workers):
            i = tile * 128 + tid
            base = i & ~31
            if base < nl:
                b, = local_arrays(1, (6,))
                b.fill(0.0)
                moved, overflow = c.Boolean(False), c.Boolean(False)
                if i < nl:
                    prim, node = order[2 * i], order[2 * i + 1]
                    if c.const_expr(track):
                        moved = nodes[node] != 0
                    for j in c.range_constexpr(6):
                        b[j] = bounds[6 * node + j]
                    _store(work, leaves + 8 * i, b, prim, node)
                    if c.const_expr(not group_only):
                        overflow = max(b[3] - b[0], max(b[4] - b[1], b[5] - b[2])) > cell
                        if not overflow:
                            r = 0.5 / cell
                            x = c.Int32(cute.math.floor((b[0] + b[3]) * r))
                            y = c.Int32(cute.math.floor((b[1] + b[4]) * r))
                            z = c.Int32(cute.math.floor((b[2] + b[5]) * r))
                            h = _key(x, y, z, bins - 1)
                            n = cute.arch.atomic_add(work.iterator + h, c.Int32(1))
                            if n < 64:
                                idx = 64 * h + n
                                if nl <= 65536:
                                    slots = view(work, (bins * 64,), offset=bins + 4, dtype=c.Uint16)
                                    slots[idx] = c.Uint16(i)
                                else:
                                    work[bins + 4 + idx] = i
                            else:
                                overflow = c.Boolean(True)
                _group(work, full, b, cute.arch.vote_ballot_sync(i < nl), base, bins, False)
                if c.const_expr(track):
                    mask = cute.arch.vote_ballot_sync(moved)
                    if mask != 0 and tid % 32 == 0:
                        pos = cute.arch.atomic_add(work.iterator + bins + 1, c.Int32(1))
                        if pos < 32:
                            work[changed + 2 * pos] = base // 32
                            work[changed + 2 * pos + 1] = c.Int32(mask)
                if c.const_expr(not group_only):
                    live = cute.arch.vote_ballot_sync(overflow)
                    if live != 0:
                        _group(work, spill, b, live, base, bins, True)


@cute.jit
def _read(work, at):
    # The padded header and each eight-word record preserve 16-byte alignment.
    record, = local_arrays(1, (8,), c.Int32)
    src = cute.make_tensor((work.iterator + at).align(16), cute.make_layout(8))
    cute.autovec_copy(src, record)
    b, = local_arrays(1, (6,))
    for k in c.range_constexpr(3):
        b[k] = record[k].bitcast(c.Float32)
        b[k + 3] = record[k + 4].bitcast(c.Float32)
    return b, record[3], record[7]


@cute.jit
def _overlap(win, b):
    ok = c.Boolean(True)
    for k in c.range_constexpr(3):
        ok = ok and win[k] <= b[k + 3] and win[k + 3] >= b[k]
    return ok


@cute.kernel
def _swept(prev: cute.Tensor, now: cute.Tensor, tri: cute.Tensor, tree: cute.Tensor,
           leaf: cute.Tensor, control: cute.Tensor, bounds: cute.Tensor, order: cute.Tensor,
           sample: cute.Tensor, membership: cute.Tensor,
           nx: c.Int32, ny: c.Int32, nz: c.Int32, h: c.Float32, margin: c.Float32, workers: c.Int32):
    # Inclusive MAC indices. Keep the same Morton leaf order as solid VT.
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if control[0] != 0:
        for i in range(tid, cute.size(leaf), workers * 128):
            prim = tree[4 * leaf[i] + 3]
            face = prim
            if cute.size(sample) > 0:
                slot = sample[prim]
                if slot >= 0 and membership[slot] <= 0:
                    face = c.Int32(-1)
            order[2 * i], order[2 * i + 1] = face, i
            for k in c.range_constexpr(3):
                lo, hi = triangle_interval(prev, now, tri, prim, k)
                last = c.Float32((nx, ny, nz)[k] - 1)
                bounds[6 * i + k] = min(last, max(0.0, cute.math.floor((lo - margin) / h) + 1.0))
                bounds[6 * i + 3 + k] = min(last, max(0.0, cute.math.floor((hi + margin) / h) + 1.0))


@cute.jit
def _emit_cells(s, win, leaf, prim):
    head, links, counters, nx, ny = s
    lo, hi = local_arrays(2, (3,), c.Int32)
    for k in c.range_constexpr(3):
        lo[k] = c.Int32(max(win[k], leaf[k]))
        hi[k] = c.Int32(min(win[k + 3], leaf[k + 3]))
    n = (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1)
    at = cute.arch.atomic_add(counters.iterator + 1, n)
    if at + n > cute.size(links) // 2:
        cute.arch.atomic_or(counters.iterator + 2, c.Int32(1))
    else:
        for z in range(lo[2], hi[2] + 1):
            for y in range(lo[1], hi[1] + 1):
                for x in range(lo[0], hi[0] + 1):
                    cell = x + nx * (y + ny * z)
                    links[2 * at] = prim
                    links[2 * at + 1] = cute.arch.atomic_exch(head.iterator + cell, at)
                    at += 1


@cute.kernel
def _cells(work: cute.Tensor, control: cute.Tensor, head: cute.Tensor, links: cute.Tensor,
           counters: cute.Tensor, nx: c.Int32, ny: c.Int32, nz: c.Int32, nl: c.Int32,
           bins: c.Int32, workers: c.Int32):
    # One warp per 4^3 block. Tiles partition the output, even for large
    # swept triangles which live in the same spill groups as solid queries.
    lane = cute.arch.thread_idx()[0] % 32
    warp = cute.arch.block_idx()[0] * 4 + cute.arch.thread_idx()[0] // 32
    tx, ty, tz = (nx + 3) // 4, (ny + 3) // 4, (nz + 3) // 4
    s = (head, links, counters, nx, ny)
    if control[0] != 0:
        for tile in range(warp, tx * ty * tz, workers * 4):
            win, = local_arrays(1, (6,))
            win[0] = c.Float32(4 * (tile % tx))
            win[1] = c.Float32(4 * (tile // tx % ty))
            win[2] = c.Float32(4 * (tile // (tx * ty)))
            for k in c.range_constexpr(3):
                win[3 + k] = win[k] + 3.0
            _traverse(s, work, bins, 4.0, nl, None, win, 0, lane, False, False, False, 1, False)


swept = worker_kernel(_swept, 128)
cells = worker_kernel(_cells, 128)


@cute.jit
def _visit(s, work, at, mesh, win, ee: c.Constexpr, box: c.Constexpr):
    if c.const_expr(mesh is not None):
        items, integers, left, own, item, b, dirty, nodes = mesh
    leaf, prim, node = _read(work, at)
    if _overlap(win, leaf):
        if c.const_expr(mesh is None):
            if prim >= 0:
                _emit_cells(s, win, leaf, prim)
        elif c.const_expr(ee):
            if node <= own:
                if c.const_expr(nodes is not None):
                    if nodes[node] == 0 and eligible(items, prim, item, integers, True):
                        inspect(s, prim, node, left, own, True, False, leaf, b)
            elif eligible(items, item, prim, integers, True):
                inspect(s, left, own, prim, node, True, False, b, leaf)
        else:
            active = dirty
            if c.const_expr(nodes is not None):
                active = dirty or nodes[node] != 0
            if active and eligible(items, item, prim, integers, False):
                inspect(s, left, own, prim, node, False, box, b, leaf)


@cute.jit
def _probe(s, work, bins, cell, leaves, nl, mesh, win,
           part, lane, ee: c.Constexpr, box: c.Constexpr, warps: c.Constexpr):
    wide = c.Boolean(False)
    lo, dim = local_arrays(2, (3,), c.Int32)
    for k in c.range_constexpr(3):
        r = 1.0 / cell
        low, high = win[k] * r - 0.50001, win[k + 3] * r + 0.50001
        if abs(low) <= 1048576.0 and abs(high) <= 1048576.0:
            lo[k] = c.Int32(cute.math.floor(low))
            dim[k] = c.Int32(cute.math.floor(high)) - lo[k] + 1
            wide = wide or dim[k] < 1 or dim[k] > 4
        else:
            wide = c.Boolean(True)
    if not wide:
        rx, ry = 1.0 / c.Float32(dim[0]), 1.0 / c.Float32(dim[1])
        cells = dim[0] * dim[1] * dim[2]
        for base in range(part, cells, 32 * warps):
            i = base + lane * warps
            h, count = c.Int32(0), c.Int32(0)
            if i < cells:
                yz = c.Int32((c.Float32(i) + 0.25) * rx)
                z = c.Int32((c.Float32(yz) + 0.25) * ry)
                h = _key(lo[0] + i - yz * dim[0], lo[1] + yz - z * dim[1], lo[2] + z, bins - 1)
                count = min(64, work[h])
            # Pack short buckets into full warps. Each lane owns [end - count, end)
            # in the concatenation, including empty ranges for missing buckets.
            end = count
            for level in c.range_constexpr(5):
                prior = cute.arch.shuffle_sync_up(end, 1 << level, mask_and_clamp=0)
                if lane >= 1 << level:
                    end += prior
            total = cute.arch.shuffle_sync(end, 31)
            origin = 64 * h + count - end
            for batch in range(0, total, 32):
                k = batch + lane
                # Find the first inclusive prefix strictly greater than k.
                owner = c.Int32(0)
                for level in c.range_constexpr(5):
                    step = 16 >> level
                    if k >= cute.arch.shuffle_sync(end, owner + step - 1):
                        owner += step
                slot = cute.arch.shuffle_sync(origin, owner) + k
                if k < total:
                    idx = c.Int32(0)
                    if nl <= 65536:
                        slots = view(work, (bins * 64,), offset=bins + 4, dtype=c.Uint16)
                        # CuTe can sign-extend a uint16 load when casting directly to Int32.
                        idx = c.Int32(slots[slot]) & 0xffff
                    else:
                        idx = work[bins + 4 + slot]
                    _visit(s, work, leaves + 8 * idx, mesh, win, ee, box)
    return wide


@cute.jit
def _traverse(s, work, bins, cell, nl, mesh, win, part, lane, ee: c.Constexpr,
              box: c.Constexpr, incremental: c.Constexpr, warps: c.Constexpr,
              group_only: c.Constexpr):
    full, spill, leaves, changed = _addresses(nl, bins)
    nchanged = c.Int32(33)
    if c.const_expr(incremental):
        dirty = mesh[6]
        if not dirty:
            nchanged = work[bins + 1]
    sparse = nchanged <= 32
    wide = c.Boolean(True)
    if c.const_expr(not group_only):
        if bins != 0 and not sparse:
            wide = _probe(s, work, bins, cell, leaves, nl, mesh, win, part, lane, ee, box, warps)
    n = (nl + 31) // 32 if wide else work[bins]
    if sparse:
        n = nchanged
    groups = full if wide else spill
    first = c.Int32(0)
    if c.const_expr(ee and not incremental):
        if wide:
            items, item = mesh[0], mesh[4]
            first = items[4 * item + 2]
    for offset in range(first + part, n, 32 * warps):
        i = offset + lane * warps
        base, live = c.Int32(0), c.Uint32(0)
        hit = c.Boolean(False)
        if i < n:
            index = work[changed + 2 * i] if sparse else i
            at = groups + 8 * index
            bounds, mask, base = _read(work, at)
            live = c.Uint32(work[changed + 2 * i + 1] if sparse else mask)
            hit = _overlap(win, bounds)
        bits = c.Uint32(cute.arch.vote_ballot_sync(hit))
        while bits != 0:
            owner = first_lane(bits)
            bits = bits & (bits - c.Uint32(1))
            start = cute.arch.shuffle_sync(base, owner)
            valid = cute.arch.shuffle_sync(live, owner)
            if (valid & (c.Uint32(1) << lane)) != 0:
                _visit(s, work, leaves + 8 * (start + lane), mesh, win, ee, box)


@cute.kernel
def _search(ee: c.Constexpr, box: c.Constexpr, incremental: c.Constexpr,
            warps: c.Constexpr, group_only: c.Constexpr, bounds: cute.Tensor,
            dop: cute.Tensor, x: cute.Tensor, step: cute.Tensor, settings: cute.Tensor,
            control: cute.Tensor, size: cute.Tensor, rows: cute.Tensor, status: cute.Tensor,
            cap: c.Int32, slack: c.Float32, plan: cute.Tensor, items: cute.Tensor,
            integers: cute.Tensor, nl: c.Int32, vertices: Optional[cute.Tensor],
            nodes: Optional[cute.Tensor], work: cute.Tensor, bins: c.Int32,
            cell: c.Float32, workers: c.Int32):
    s = Scene(bounds, dop, x, step, settings, control, size, rows, status, cap, slack)
    nq = cute.size(plan) // 2
    lane = cute.arch.thread_idx()[0] % 32
    for tile in range(cute.arch.block_idx()[0], (nq * warps + 3) // 4, workers):
        warp = tile * 4 + cute.arch.thread_idx()[0] // 32
        q, part = warp // warps, warp % warps
        if q < nq and control[0] != 0:
            left, own = plan[2 * q], plan[2 * q + 1]
            item = left if c.const_expr(ee) else nl + left
            dirty, active = c.Boolean(True), c.Boolean(True)
            if c.const_expr(incremental):
                if c.const_expr(ee):
                    active = nodes[own] != 0
                else:
                    dirty = vertices[left] != 0
            if active:
                b = query_bounds(s, left, own, ee, box)
                scale = c.Float32(1)
                for k in c.range_constexpr(6):
                    scale = max(scale, abs(b[k]))
                pad = settings[1] + 2.0 * slack + 8e-6 * scale + 1e-6
                win, = local_arrays(1, (6,))
                for k in c.range_constexpr(3):
                    win[k], win[k + 3] = b[k] - pad, b[k + 3] + pad
                mesh = (items, integers, left, own, item, b, dirty, nodes)
                _traverse(s, work, bins, cell, nl, mesh, win, part, lane, ee, box,
                          incremental, warps, group_only)


build = worker_kernel(_build, 128, (False, False), (False, True), (True, False), (True, True))
search = worker_kernel(_search, 128, *((ee, box, incremental, warps, group_only)
            for ee, box in ((True, False), (False, False), (False, True))
            for incremental in (False, True) if not (box and incremental)
            for group_only in (False, True) for warps in ((1, 8) if group_only else (1, 2, 4, 8))))


def aot_exports():
    return kernel_exports("schedule", build, search, swept, cells)


def aot_arguments(function, choices):
    if function in (swept, cells):
        return tensor_arguments(function, choices, lambda n: (1, "f") if n in ("prev", "now") else layout(n))
    return tensor_arguments(function, choices, layout, enabled=lambda name: choices[1] if function is build else choices[2])
