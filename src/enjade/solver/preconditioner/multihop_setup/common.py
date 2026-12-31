"""Warp-local multihop candidate selection and factorization."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float32, Int32
from kCuteDSL.core import GMemRead, GMemReadWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.solver.preconditioner.multihop_setup.components import SetupAtomics
from enjade.solver.preconditioner.multihop_setup.spec import MultihopSetupSpec
from enjade.solver.preconditioner.multihop_setup.workspace import PatchWorkspace

F = cutlass.Float32
I = cutlass.Int32
U = cutlass.Uint32
_MASK = 0x7FFF


@common_kernel
@cute.jit
def _packed_value(coeff: GMemRead[F32], reference: Int32, a: Int32, b: Int32):
    row = b if (reference & 1) != 0 else a
    column = a if (reference & 1) != 0 else b
    low, high = min(a, b), max(a, b)
    offset = (
        low * 3 - low * (low + 1) // 2 + high
        if (reference & 2) != 0
        else row * 3 + column
    )
    return coeff.load((reference >> 2) + offset)


@common_kernel
@cute.jit
def _pack(j: Int32, x: Float32):
    bits = min(U(F(x).bitcast(U)), U(2139062272))
    return I(bits + U(16384) & U(4294934528)) | j


@common_kernel
@cute.jit
def find_slot(
    keys: GMemReadWrite[I32],
    row: Int32,
    key: Int32,
    fail: GMemReadWrite[I32],
    score: Float32,
    packed: Constexpr[bool],
    insert: Constexpr[bool],
    atomics: SetupAtomics,
):
    pos = key * 49 & 127
    count = I(0)
    result = I(-1)
    while count < 128:
        at = 128 * row + pos
        if cutlass.const_expr(insert):
            word = _pack(key, score) if cutlass.const_expr(packed) else key
            x = atomics.claim(at, word)
        else:
            x = keys.load(at)
        if cutlass.const_expr(packed):
            lane_active = x >= 0
            if lane_active:
                x &= _MASK
        if x == key or x < 0:
            if cutlass.const_expr(insert) or x == key:
                result = at
            count = I(128)
        count += 1
        pos = pos + 1 & 127
    if cutlass.const_expr(insert):
        result_active = result < 0
        if result_active:
            atomics.fail(I(1))
    return result


@common_kernel
@cute.jit
def _set_diag(
    diag: GMemReadWrite[F32], n: Int32, i: Int32, d: Int32, ranked: Constexpr[bool]
):
    scale = F(1)
    if cutlass.const_expr(ranked):
        lane_active = d > 0
        if lane_active:
            scale = cute.math.rsqrt(cute.math.sqrt(d))
    diag.store(scale, 9 * n + i)
    diag.store(d * scale, 10 * n + i)


@common_kernel
@cute.jit
def unpack_row(
    width: Constexpr[int],
    packed: Constexpr[bool],
    ranked: Constexpr[bool],
    rows: GMemRead[I32],
    meta: GMemRead[I32],
    coeff: GMemRead[F32],
    inv: GMemRead[F32],
    diagnostic: GMemRead[I32],
    index: GMemReadWrite[I32],
    keys: GMemReadWrite[I32],
    refs: GMemReadWrite[I32],
    diag: GMemReadWrite[F32],
    extra: GMemReadWrite[I32],
    soft: Int32,
    stride: Int32,
    n: Int32,
    i: Int32,
    lane: Int32,
    atomics: SetupAtomics,
):
    if lane == 0:
        index.store(I(0), 1 + (66 + width) * i)
        index.store(I(0), 2 + (66 + width) * i)
    for j in cutlass.range_constexpr(4):
        keys.store(I(-1), 128 * i + 4 * lane + j)
    if cutlass.const_expr(packed):
        extra.store(I(-1), 32 * i + lane)
    if diagnostic.load(0) == 0:
        if lane == 0:
            _set_diag(diag, n, i, F(0), ranked)
        cute.arch.sync_warp()
        off = 0 if i < soft else 3 * (i - soft) % stride
        free = inv.load(3 * i * stride + off) > 0
        valid = cutlass.Boolean(True)
        for k in cutlass.range_constexpr(1, 3):
            if (inv.load((3 * i + k) * stride + off + k) > 0) != free:
                valid = cutlass.Boolean(False)
        if not valid and lane == 0:
            atomics.fail(I(8))
        if free and valid:
            first, last = (rows.load(4 * i), rows.load(4 * i + 1))
            packed_edge = I(-1)
            for k in range(first + lane, last, 32):
                col, ref = (meta.load(2 * k), meta.load(2 * k + 1))
                offset = 0 if col < soft else 3 * (col - soft) % stride
                if inv.load(3 * col * stride + offset) > 0:
                    block = cute.make_rmem_tensor(cute.make_layout((9,)), F)
                    norm = F(0)
                    score = F(0)
                    for j in cutlass.range_constexpr(9):
                        x = _packed_value(coeff, ref, j // 3, j % 3)
                        block[j] = x
                        norm += abs(x)
                        score += x * x
                    if not cute.math.isfinite(norm) or not cute.math.isfinite(score):
                        atomics.fail(I(2))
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
                        slot = find_slot(
                            keys, i, col, index, score, packed, True, atomics
                        )
                        if slot >= 0:
                            if col == i:
                                for j in cutlass.range_constexpr(9):
                                    diag.store(block[j], 9 * i + j)
                            else:
                                refs.store(ref, slot)
                                if cutlass.const_expr(not packed):
                                    extra.store(
                                        _pack(I(0), score)
                                        if cutlass.const_expr(ranked)
                                        else score.bitcast(I),
                                        slot,
                                    )
            if cutlass.const_expr(packed):
                extra.store(-2 if last - first > 32 else packed_edge, 32 * i + lane)
            cute.arch.sync_warp()
            if lane == 0:
                slot = find_slot(keys, i, i, index, F(0), packed, False, atomics)
                if i < soft:
                    exists = slot >= 0
                    if not exists:
                        slot = find_slot(keys, i, i, index, F(0), packed, True, atomics)
                    if slot >= 0:
                        strength = F(0)
                        for j in cutlass.range_constexpr(9):
                            d = diag.load(9 * i + j) if exists else 0.0
                            d += inv.load((3 * i + j // 3) * stride + 3 + j % 3)
                            diag.store(d, 9 * i + j)
                            strength += d * d
                        _set_diag(diag, n, i, strength, ranked)
                if slot < 0:
                    atomics.fail(I(8))


@common_kernel
@cute.jit
def _select(
    width: Constexpr[int],
    packed: Constexpr[bool],
    three: Constexpr[bool],
    compact: Constexpr[bool],
    keys: GMemReadWrite[I32],
    diag: GMemReadWrite[F32],
    extra: GMemReadWrite[I32],
    radius: Int32,
    n: Int32,
    i: Int32,
    lane: Int32,
):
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
            if p == (0 if link == 0 else 4 if link == 4 else 3) and (
                p != 3 or radius >= 2
            ):
                k = i
                weight = F(1)
                if cutlass.const_expr(link != 0):
                    source = used - 1 if cutlass.const_expr(link == 4) else link - 1
                    k = cute.arch.shuffle_sync(pick, source)
                    if k >= 0:
                        d = diag.load(10 * n + k)
                        if d > 0:
                            weight = cute.arch.shuffle_sync(path_score, source) / d
                            if cutlass.const_expr(three and width == 7 and (link != 4)):
                                weight *= 2.0
                        else:
                            k = I(-1)
                if k >= 0:
                    for q in cutlass.range_constexpr(stride):
                        pos = k * 128 + q * 32 + lane
                        idx = link * stride + q
                        if cutlass.const_expr(compact):
                            word = extra.load(32 * k + lane)
                            if cute.arch.vote_any_sync(word == -2):
                                complete = cutlass.Boolean(False)
                        else:
                            word = keys.load(pos)
                        j = word
                        if cutlass.const_expr(packed):
                            word_active = word >= 0
                            if word_active:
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
                                edge = extra.load(pos).bitcast(F)
                            score[idx] = edge * weight
                            if cutlass.const_expr(three and width == 7):
                                score[idx] *= diag.load(9 * n + j)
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
            if not (p < 3 and used > 0 and (radius >= 2)):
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
    return (pick, used, complete)


@common_kernel
@cute.jit
def factor_row(
    width: Constexpr[int],
    packed: Constexpr[bool],
    three: Constexpr[bool],
    keys: GMemReadWrite[I32],
    refs: GMemReadWrite[I32],
    diag: GMemReadWrite[F32],
    extra: GMemReadWrite[I32],
    coeff: GMemRead[F32],
    index: GMemReadWrite[I32],
    weights: GMemReadWrite[F32],
    radius: Int32,
    n: Int32,
    i: Int32,
    lane: Int32,
    tile: CuteTensorLike,
    atomics: SetupAtomics,
    spec: MultihopSetupSpec,
):
    dim = 3 * width
    pivot = dim - 3
    if cutlass.const_expr(packed):
        pick, used, complete = _select(
            width, packed, three, True, keys, diag, extra, radius, n, i, lane
        )
        if not complete:
            pick, used, complete = _select(
                width, packed, three, False, keys, diag, extra, radius, n, i, lane
            )
    else:
        pick, used, complete = _select(
            width, packed, three, False, keys, diag, extra, radius, n, i, lane
        )
    if lane == width - 1:
        pick = i
    vtx = cute.arch.shuffle_sync(pick, lane // 3)
    if lane >= dim:
        vtx = I(-1)
    a = cute.make_rmem_tensor(cute.make_layout((dim,)), F)
    rhs = cute.make_rmem_tensor(cute.make_layout((3,)), F)
    base = cute.arch.thread_idx()[0] // 32 * dim * dim
    with PatchWorkspace(spec, tile) as workspace:
        with workspace.produce_stage() as dst:
            for t in cutlass.range_constexpr(width):
                j = cute.arch.shuffle_sync(pick, t)
                slot = I(-1)
                if vtx >= 0 and j >= 0:
                    slot = find_slot(keys, vtx, j, index, F(0), packed, False, atomics)
                for k in cutlass.range_constexpr(3):
                    x = F(0)
                    if slot >= 0:
                        if vtx == j:
                            x = diag.load(9 * vtx + 3 * (lane % 3) + k)
                        else:
                            x = _packed_value(coeff, refs.load(slot), lane % 3, k)
                    a[3 * t + k] = x
                    if lane < dim:
                        dst.store(x, base + lane * dim + 3 * t + k)
        cute.arch.sync_warp()
        with workspace.consume_stage() as src:
            for j in cutlass.range_constexpr(dim):
                if vtx < 0:
                    a[j] = F(I(lane == j))
                else:
                    a[j] = 0.5 * (a[j] + src.as_read_view().load(base + j * dim + lane))
    for j in cutlass.range_constexpr(3):
        rhs[j] = F(I(lane == pivot + j))
    valid = cutlass.Boolean(True)
    for k in cutlass.range_constexpr(dim):
        d = cute.arch.shuffle_sync(a[k], k)
        if not (d > 0 and cute.math.isfinite(d)):
            valid = cutlass.Boolean(False)
            d = F(1)
        scale = F(1) / d if lane == k else -a[k] / d
        for j in cutlass.range_constexpr(k + 1, dim):
            a[j] = scale * cute.arch.shuffle_sync(a[j], k) + (
                0.0 if lane == k else a[j]
            )
        if cutlass.const_expr(k >= pivot):
            for j in cutlass.range_constexpr(3):
                rhs[j] = scale * cute.arch.shuffle_sync(rhs[j], k) + (
                    0.0 if lane == k else rhs[j]
                )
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
    finite = (
        cute.math.isfinite(rhs[0])
        and cute.math.isfinite(rhs[1])
        and cute.math.isfinite(rhs[2])
    )
    if cute.arch.vote_all_sync(finite) and valid:
        row = 1 + i * (66 + width)
        if lane == 0:
            index.store(used + 1, row)
        if lane < dim and vtx >= 0:
            k = used if lane // 3 == width - 1 else lane // 3
            ref = i * width + k
            for j in cutlass.range_constexpr(3):
                weights.store(rhs[j], 9 * ref + 3 * j + lane % 3)
            if lane % 3 == 0:
                index.store(vtx, row + 2 + k)
                rev = 1 + vtx * (66 + width)
                u = atomics.append(rev + 1)
                if u < 64:
                    index.store(ref, rev + 2 + width + u)
                else:
                    atomics.fail(I(4))
    elif lane == 0:
        atomics.fail(I(2))
