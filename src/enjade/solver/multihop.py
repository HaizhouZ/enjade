# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Warp-local sparse factored approximate inverse setup for mesh PCG."""

import cutlass
from cutlass import Float32 as F, Int32 as I, Uint32 as U, cute
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import kernel_exports, kernel_launcher, tensor_arguments, variants, worker_kernel
from enjade.common.math import packed_read

# Two 128-slot hash tables, a 3x3 diagonal, two scalar scales and a
# compact 32-slot scan or a full 128-slot priority table per row.
_MASK = 0x7fff
_VARIANTS = ((7, False, False), (7, False, True), (7, True, True),
             (10, False, False), (10, False, True))


@cute.jit
def _pack(j, x):
    bits = min(x.bitcast(U), U(0x7f7f8000))
    return I((bits + U(0x4000)) & U(0xffff8000)) | j


@cute.jit
def _slot(keys, row, key, fail, score, packed: cutlass.Constexpr, insert: cutlass.Constexpr):
    # Low seven bits of the multiplicative hash, with linear probing.
    pos = (key * 49) & 127
    count = I(0)
    result = I(-1)
    while count < 128:
        at = 128 * row + pos
        if cutlass.const_expr(insert):
            word = _pack(key, score) if cutlass.const_expr(packed) else key
            x = cute.arch.atomic_cas(keys.iterator + at, cmp=I(-1), val=word)
        else:
            x = keys[at]
        if cutlass.const_expr(packed):
            if x >= 0:
                x &= _MASK
        if x == key or x < 0:
            if cutlass.const_expr(insert):
                result = at
            elif x == key:
                result = at
            count = I(128)
        count += 1
        pos = (pos + 1) & 127
    if cutlass.const_expr(insert):
        if result < 0:
            cute.arch.atomic_or(fail.iterator, I(1))
    return result


@cute.jit
def _set_diag(diag, n, i, d, ranked: cutlass.Constexpr):
    scale = F(1)
    if cutlass.const_expr(ranked):
        if d > 0:
            scale = cute.math.rsqrt(cute.math.sqrt(d))
    diag[9 * n + i] = scale
    diag[10 * n + i] = d * scale


@cute.jit
def _unpack_row(width: cutlass.Constexpr, packed: cutlass.Constexpr, ranked: cutlass.Constexpr,
                rows, meta, coeff, inv, diagnostic, index, keys, refs, diag, extra, soft, stride, n, i, lane):
    if lane == 0:
        index[1 + (66 + width) * i] = I(0)
        index[2 + (66 + width) * i] = I(0)
    for j in cutlass.range_constexpr(4):
        keys[128 * i + 4 * lane + j] = I(-1)
    if cutlass.const_expr(packed):
        extra[32 * i + lane] = I(-1)
    if diagnostic[0] == 0:
        if lane == 0:
            _set_diag(diag, n, i, F(0), ranked)
        cute.arch.sync_warp()
        off = 0 if i < soft else (3 * (i - soft)) % stride
        free = inv[3 * i * stride + off] > 0
        valid = cutlass.Boolean(True)
        for k in cutlass.range_constexpr(1, 3):
            if (inv[(3 * i + k) * stride + off + k] > 0) != free:
                valid = cutlass.Boolean(False)
        if not valid and lane == 0:
            cute.arch.atomic_or(index.iterator, I(8))
        if free and valid:
            first, last = rows[4 * i], rows[4 * i + 1]
            packed_edge = I(-1)
            for k in range(first + lane, last, 32):
                col, ref = meta[2 * k], meta[2 * k + 1]
                offset = 0 if col < soft else (3 * (col - soft)) % stride
                if inv[3 * col * stride + offset] > 0:
                    block = cute.make_rmem_tensor(cute.make_layout((9,)), F)
                    norm = F(0)
                    score = F(0)
                    for j in cutlass.range_constexpr(9):
                        x = packed_read(coeff, ref, j // 3, j % 3)
                        block[j] = x
                        norm += abs(x)
                        score += x * x
                    if not cute.math.isfinite(norm) or not cute.math.isfinite(score):
                        cute.arch.atomic_or(index.iterator, I(2))
                    if norm > 0 or col == i:
                        if col == i:
                            if i >= soft:
                                _set_diag(diag, n, i, score, ranked)
                        else:
                            if cutlass.const_expr(ranked):
                                neg = max(F(0), -(block[0] + block[4] + block[8]))
                                score += 0.5 * (neg * neg / 3.0 - score)
                            if cutlass.const_expr(packed):
                                packed_edge = _pack(col, score)
                        slot = _slot(keys, i, col, index, score, packed, True)
                        if slot >= 0:
                            if col == i:
                                for j in cutlass.range_constexpr(9):
                                    diag[9 * i + j] = block[j]
                            else:
                                refs[slot] = ref
                                if cutlass.const_expr(not packed):
                                    extra[slot] = _pack(I(0), score) if cutlass.const_expr(ranked) else score.bitcast(I)
            if cutlass.const_expr(packed):
                extra[32 * i + lane] = -2 if last - first > 32 else packed_edge
            cute.arch.sync_warp()
            if lane == 0:
                slot = _slot(keys, i, i, index, F(0), packed, False)
                if i < soft:
                    exists = slot >= 0
                    if not exists:
                        slot = _slot(keys, i, i, index, F(0), packed, True)
                    if slot >= 0:
                        strength = F(0)
                        for j in cutlass.range_constexpr(9):
                            d = diag[9 * i + j] if exists else 0.0
                            d += inv[(3 * i + j // 3) * stride + 3 + j % 3]
                            diag[9 * i + j] = d
                            strength += d * d
                        _set_diag(diag, n, i, strength, ranked)
                if slot < 0:
                    cute.arch.atomic_or(index.iterator, I(8))


@cute.kernel
def _unpack(width: cutlass.Constexpr, packed: cutlass.Constexpr, three: cutlass.Constexpr,
            rows: cute.Tensor, meta: cute.Tensor, coeff: cute.Tensor, inv: cute.Tensor,
            diagnostic: cute.Tensor, index: cute.Tensor, keys: cute.Tensor, refs: cute.Tensor,
            diag: cute.Tensor, extra: cute.Tensor, soft: I, stride: I, n: I, workers: I):
    thread = cute.arch.thread_idx()[0]
    for i in range(4 * cute.arch.block_idx()[0] + thread // 32, n, workers * 4):
        _unpack_row(width, packed, three and width == 7, rows, meta, coeff, inv, diagnostic,
                    index, keys, refs, diag, extra, soft, stride, n, i, thread % 32)


@cute.jit
def _select(width: cutlass.Constexpr, packed: cutlass.Constexpr, three: cutlass.Constexpr,
            compact: cutlass.Constexpr, keys, diag, extra, radius, n, i, lane):
    # Extend the three strongest direct edges first. The third-hop path
    # starts from the most recent winner. A wide source restarts on full rows.
    stride = 1 if cutlass.const_expr(compact) else 4
    links = 5 if cutlass.const_expr(three) else 4
    score = cute.make_rmem_tensor(cute.make_layout((links * stride,)), F)
    ids = cute.make_rmem_tensor(cute.make_layout((links * stride,)), I)
    score.fill(0)
    ids.fill(0)
    pick = I(-1)
    used = I(0)
    path_score = F(0)
    p = I(0)
    complete = cutlass.Boolean(True)
    while p < width - 1 and complete:
        for link in cutlass.range_constexpr(links):
            if p == (0 if link == 0 else 4 if link == 4 else 3) and (p != 3 or radius >= 2):
                k = i
                weight = F(1)
                if cutlass.const_expr(link != 0):
                    source = used - 1 if cutlass.const_expr(link == 4) else link - 1
                    k = cute.arch.shuffle_sync(pick, source)
                    if k >= 0:
                        d = diag[10 * n + k]
                        if d > 0:
                            weight = cute.arch.shuffle_sync(path_score, source) / d
                            if cutlass.const_expr(three and width == 7 and link != 4):
                                weight *= 2.0
                        else:
                            k = I(-1)
                if k >= 0:
                    for q in cutlass.range_constexpr(stride):
                        pos = k * 128 + q * 32 + lane
                        idx = link * stride + q
                        if cutlass.const_expr(compact):
                            word = extra[32 * k + lane]
                            if cute.arch.vote_any_sync(word == -2):
                                complete = cutlass.Boolean(False)
                        else:
                            word = keys[pos]
                        j = word
                        if cutlass.const_expr(packed):
                            if word >= 0:
                                j = word & _MASK
                        ids[idx] = j
                        if cutlass.const_expr(link != 0):
                            for a in cutlass.range_constexpr(4 if link == 4 else 3):
                                prev = cute.arch.shuffle_sync(pick, a)
                                if j == prev:
                                    j = I(-1)
                        if j >= 0 and j < i:
                            if cutlass.const_expr(packed):
                                edge = (word & ~_MASK).bitcast(F)
                            else:
                                edge = extra[pos].bitcast(F)
                            score[idx] = edge * weight
                            if cutlass.const_expr(three and width == 7):
                                score[idx] *= diag[9 * n + j]
        best = F(0)
        for q in cutlass.range_constexpr(links * stride):
            best = max(best, score[q])
        best = cute.arch.warp_redux_sync(best.bitcast(U), "umax").bitcast(F)
        winner = n
        for q in cutlass.range_constexpr(links * stride):
            if score[q] == best:
                winner = min(winner, ids[q])
        winner = cute.arch.warp_redux_sync(winner, "min")
        if best == 0:
            if not (p < 3 and used > 0 and radius >= 2):
                p = I(width)
        else:
            if lane == used:
                pick = winner
                path_score = best
            used += 1
            for q in cutlass.range_constexpr(links * stride):
                if ids[q] == winner:
                    score[q] = F(0)
        p += 1
    return pick, used, complete


@cute.jit
def _factor_row(width: cutlass.Constexpr, packed: cutlass.Constexpr, three: cutlass.Constexpr,
                keys, refs, diag, extra, coeff, index, weights, radius, n, i, lane, tile):
    dim = 3 * width
    pivot = dim - 3
    if cutlass.const_expr(packed):
        pick, used, complete = _select(width, packed, three, True, keys, diag, extra, radius, n, i, lane)
        if not complete:
            pick, used, complete = _select(width, packed, three, False, keys, diag, extra, radius, n, i, lane)
    else:
        pick, used, complete = _select(width, packed, three, False, keys, diag, extra, radius, n, i, lane)
    if lane == width - 1:
        pick = i
    vtx = cute.arch.shuffle_sync(pick, lane // 3)
    if lane >= dim:
        vtx = I(-1)

    # Cooperatively materialize the local symmetric patch once per warp.
    a = cute.make_rmem_tensor(cute.make_layout((dim,)), F)
    rhs = cute.make_rmem_tensor(cute.make_layout((3,)), F)
    base = (cute.arch.thread_idx()[0] // 32) * dim * dim
    for t in cutlass.range_constexpr(width):
        j = cute.arch.shuffle_sync(pick, t)
        slot = I(-1)
        if vtx >= 0 and j >= 0:
            slot = _slot(keys, vtx, j, index, F(0), packed, False)
        for k in cutlass.range_constexpr(3):
            x = F(0)
            if slot >= 0:
                if vtx == j:
                    x = diag[9 * vtx + 3 * (lane % 3) + k]
                else:
                    x = packed_read(coeff, refs[slot], lane % 3, k)
            a[3 * t + k] = x
            if lane < dim:
                tile[base + lane * dim + 3 * t + k] = x
    cute.arch.sync_warp()
    for j in cutlass.range_constexpr(dim):
        if vtx < 0:
            a[j] = F(I(lane == j))
        else:
            a[j] = 0.5 * (a[j] + tile[base + j * dim + lane])
    for j in cutlass.range_constexpr(3):
        rhs[j] = F(I(lane == pivot + j))

    # Only the last three pivot rows can have a nonzero RHS.
    valid = cutlass.Boolean(True)
    for k in cutlass.range_constexpr(dim):
        d = cute.arch.shuffle_sync(a[k], k)
        if not (d > 0 and cute.math.isfinite(d)):
            valid = cutlass.Boolean(False)
            d = F(1)
        scale = F(1) / d if lane == k else -a[k] / d
        for j in cutlass.range_constexpr(k + 1, dim):
            a[j] = scale * cute.arch.shuffle_sync(a[j], k) + (0.0 if lane == k else a[j])
        if cutlass.const_expr(k >= pivot):
            for j in cutlass.range_constexpr(3):
                rhs[j] = scale * cute.arch.shuffle_sync(rhs[j], k) + (0.0 if lane == k else rhs[j])
    # Normalize by the Cholesky factor of the inverse's trailing block.
    for k in cutlass.range_constexpr(3):
        d = cute.arch.shuffle_sync(rhs[k], pivot + k)
        if not (d > 0 and cute.math.isfinite(d)):
            valid = cutlass.Boolean(False)
            d = F(1)
        r = cute.math.rsqrt(d)
        x = rhs[k] * r
        for j in cutlass.range_constexpr(k + 1, 3):
            rhs[j] -= x * (cute.arch.shuffle_sync(rhs[j], pivot + k) * r)
        rhs[k] = x
    finite = cute.math.isfinite(rhs[0]) and cute.math.isfinite(rhs[1]) and cute.math.isfinite(rhs[2])
    if cute.arch.vote_all_sync(finite) and valid:
        row = 1 + i * (66 + width)
        if lane == 0:
            index[row] = used + 1
        if lane < dim and vtx >= 0:
            k = used if lane // 3 == width - 1 else lane // 3
            ref = i * width + k
            for j in cutlass.range_constexpr(3):
                weights[9 * ref + 3 * j + lane % 3] = rhs[j]
            if lane % 3 == 0:
                index[row + 2 + k] = vtx
                rev = 1 + vtx * (66 + width)
                u = cute.arch.atomic_add(index.iterator + rev + 1, I(1))
                if u < 64:
                    index[rev + 2 + width + u] = ref
                else:
                    cute.arch.atomic_or(index.iterator, I(4))
    elif lane == 0:
        cute.arch.atomic_or(index.iterator, I(2))


@cute.kernel
def _factor(width: cutlass.Constexpr, packed: cutlass.Constexpr, three: cutlass.Constexpr,
            keys: cute.Tensor, refs: cute.Tensor, diag: cute.Tensor, extra: cute.Tensor,
            coeff: cute.Tensor, index: cute.Tensor, weights: cute.Tensor, radius: I, n: I, workers: I):
    tile = SmemAllocator().allocate_tensor(F, cute.make_layout((36 * width * width,)))
    thread = cute.arch.thread_idx()[0]
    for i in range(4 * cute.arch.block_idx()[0] + thread // 32, n, 4 * workers):
        if _slot(keys, i, i, index, F(0), packed, False) >= 0:
            _factor_row(width, packed, three, keys, refs, diag, extra, coeff, index, weights,
                        radius, n, i, thread % 32, tile)


@cute.kernel
def _sort_reverse(index: cute.Tensor, width: I, n: I, workers: I):
    thread = cute.arch.thread_idx()[0]
    lane = thread % 32
    for i in range(4 * cute.arch.block_idx()[0] + thread // 32, n, 4 * workers):
        row = 1 + i * (66 + width)
        count = min(index[row + 1], 64)
        if count > 1:
            offset = row + 2 + width
            a = index[offset + lane] if lane < count else -1
            b = index[offset + lane + 32] if lane + 32 < count else -1
            ra, rb = I(0), I(0)
            for k in range(min(count, 32)):
                x = cute.arch.shuffle_sync(a, k)
                ra += I(x < a)
                rb += I(x < b)
            for k in range(max(0, count - 32)):
                x = cute.arch.shuffle_sync(b, k)
                ra += I(x < a)
                rb += I(x < b)
            cute.arch.sync_warp()
            if lane < count:
                index[offset + ra] = a
            if lane + 32 < count:
                index[offset + rb] = b


unpack = worker_kernel(_unpack, 128, *_VARIANTS)


@variants(*_VARIANTS)
@kernel_launcher(_factor)
@cute.jit
def factor(*args):
    a = factor.arguments(*args)
    _factor(*args[:-1]).launch(grid=(a.workers, 1, 1), block=(128, 1, 1),
                             smem=144 * a.width * a.width, stream=a.stream)


sort_reverse = worker_kernel(_sort_reverse, 128)


def aot_exports():
    return kernel_exports("solver_multihop", unpack, factor, sort_reverse)


def aot_arguments(function, choices):
    floats = {"coeff", "inv", "weights", "diag"}
    return tensor_arguments(function, choices, lambda name: (1, "f" if name in floats else "i"))
