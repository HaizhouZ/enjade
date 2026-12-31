"""Cosserat section projection and block cyclic reduction for resident PCG."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Integer, Numeric
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    SMemReadView,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteTensorLike

from enjade.backend.device.common import grid_sync
from enjade.backend.device.spec import Addressable
from enjade.core.operators.pcg_vectors.common import reduce_state
from enjade.core.operators.pcg_vectors.components import ResidentState
from enjade.core.operators.rod_pcg.workspace import RodScratchWorkspace


@common_kernel
@cute.jit
def _normalize(
    v: CuteTensorLike,
    work: GMemReadWrite[F32 | F64],
    base: int | Integer,
    status: GMemWrite[I32],
    scalar: Constexpr[type[Numeric]],
    lane: int | Integer,
) -> None:
    valid = cutlass.Boolean(True)
    if lane >= 19:
        for j in cutlass.range_constexpr(6):
            v[j] = scalar(cutlass.Int32(lane == 19 + j))
    for k in cutlass.range_constexpr(6):
        largest = abs(v[k])
        winner = cutlass.Int32(k)
        for j in cutlass.range_constexpr(k + 1, 6):
            if abs(v[j]) > largest:
                largest = abs(v[j])
                winner = cutlass.Int32(j)
        p = cute.arch.shuffle_sync(winner, k)
        old = v[k]
        for j in cutlass.range_constexpr(k + 1, 6):
            if p == j:
                v[k] = v[j]
                v[j] = old
        pivot = cute.arch.shuffle_sync(v[k], k)
        if pivot == 0 or not cute.math.isfinite(pivot):
            if lane == 0:
                status.store(cutlass.Int32(2), 0)
            valid = cutlass.Boolean(False)
            pivot = scalar(1)
        v[k] = v[k] / pivot
        for j in cutlass.range_constexpr(6):
            if cutlass.const_expr(j != k):
                v[j] -= cute.arch.shuffle_sync(v[j], k) * v[k]
    if valid and lane >= 6 and (lane < 25):
        for j in cutlass.range_constexpr(6):
            work.store(v[j], base + 19 * j + lane - 6)


@common_kernel
@cute.jit
def _eliminate(
    work: GMemReadWrite[F32 | F64],
    status: GMemWrite[I32],
    scalar: Constexpr[type[Numeric]],
    n: int | Integer,
    i: int | Integer,
    lane: int | Integer,
    src: int | Integer,
    dst: int | Integer,
    stride: int | Integer,
) -> None:
    v = cute.make_rmem_tensor(cute.make_layout((6,)), scalar)
    base = src + 114 * i
    for j in cutlass.range_constexpr(6):
        v[j] = scalar(cutlass.Int32(lane == j))
        if lane == 18:
            v[j] = work.load(base + 19 * j + 12)
    for side in cutlass.range_constexpr(2):
        other = i + (2 * side - 1) * stride
        if other >= 0 and other < n:
            col = cutlass.Int32(-1)
            if lane < 6:
                col = 6 * (1 - side) + lane
            elif lane // 6 == 1 + side:
                col = lane - 6
            elif lane == 18:
                col = cutlass.Int32(12)
            for k in cutlass.range_constexpr(6):
                b = scalar(0)
                if col >= 0:
                    b = work.load(src + 114 * other + 19 * k + col)
                for j in cutlass.range_constexpr(6):
                    v[j] -= work.load(base + 19 * j + 6 * side + k) * b
    _normalize(v, work, dst + 114 * i, status, scalar, lane)


@common_kernel
@cute.jit
def factor(
    matrix: GMemRead[F64],
    work: GMemReadWrite[F32 | F64],
    status: GMemWrite[I32],
    scalar: Constexpr[type[Numeric]],
    sections: int | Integer,
    warp: int | Integer,
    warps: int | Integer,
    residual: Addressable | None = None,
    layout: Addressable | None = None,
    k: int | Integer = 0,
) -> None:
    lane = cute.arch.thread_idx()[0] % 32
    for i in range(warp, sections, warps):
        col = cute.make_rmem_tensor(cute.make_layout((6,)), scalar)
        col.fill(0)
        if lane < 19:
            for j in cutlass.range_constexpr(6):
                col[j] = scalar(matrix.load(121 * i + 19 * j + lane))
                if cutlass.const_expr(residual is not None):
                    assert residual is not None and layout is not None
                    lane_active = lane == 18
                    if lane_active:
                        col[j] = scalar(residual[3 * (layout[0] + i * k) + j])
        _normalize(col, work, 114 * i, status, scalar, lane)


@common_kernel
@cute.jit
def solve_levels(
    work: GMemReadWrite[F32 | F64],
    status: GMemWrite[I32],
    scalar: Constexpr[type[Numeric]],
    sections: int | Integer,
    workers: int | Integer,
    longest: int | Integer,
    cached: int | Integer,
) -> int | Integer:
    src = cutlass.Int32(0)
    dst = sections * 114
    stride = cutlass.Int32(1)
    while stride < longest:
        tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
        for i in range(tid // 32, sections, workers * 4):
            _eliminate(work, status, scalar, sections, i, tid % 32, src, dst, stride)
        grid_sync()
        prev = src
        src = dst
        dst = src + sections * 114 if cached != 0 else prev
        stride *= 2
    return src


@common_kernel
@cute.jit
def publish_chain(
    a: ResidentState, src: int | Integer, step: int | Integer, budget: int | Integer
) -> None:
    assert a.work is not None
    tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    rho = cutlass.Float32(0)
    projected = cutlass.Float32(0)
    for i in range(tid, a.sections, a.workers * 128):
        base = 3 * (a.layout.load(0) + i * a.k)
        for j in cutlass.range_constexpr(6):
            z = cutlass.Float32(a.work.load(src + 114 * i + 19 * j + 12))
            if step == 0 and a.forward == 0:
                a.p.store(z, base + j)
            else:
                a.z.store(z, base + j)
            if a.forward != 0:
                projected += z * a.image.load(base + j)
            rho += z * a.r.load(base + j)
    if a.forward != 0:
        reduce_state(projected, a, 5 + budget + step, True)
    reduce_state(rho, a, 2 * step, False)


@common_kernel
@cute.jit
def _apply_row(
    a: ResidentState,
    b: SMemReadView[F32 | F64],
    tid: int | Integer,
    level: int | Integer,
) -> Numeric:
    assert a.work is not None
    result = (cutlass.Float64 if a.spec.precision == 64 else cutlass.Float32)(0)
    row = 114 * level * a.sections + 19 * tid
    for k in cutlass.range_constexpr(6):
        result += a.work.load(row + 13 + k) * b.load(6 * (tid // 6) + k)
    return result


@common_kernel
@cute.jit
def apply_short(
    a: ResidentState, step: int | Integer, budget: int | Integer, b: Addressable
) -> None:
    assert a.work is not None
    scalar = cutlass.Float64 if a.spec.precision == 64 else cutlass.Float32
    first = cute.make_tensor(b.iterator, cute.make_layout((768,)))
    second = cute.make_tensor(b.iterator + 768, cute.make_layout((768,)))
    thread = cute.arch.thread_idx()[0]
    with (
        RodScratchWorkspace(a.spec, first) as left,
        RodScratchWorkspace(a.spec, second) as right,
    ):
        with left.produce_stage() as dst:
            for tid in cutlass.range(thread, 6 * a.sections, 128):
                base = 3 * (a.layout.load(0) + tid // 6 * a.k)
                dst.store(scalar(a.r.load(base + tid % 6)), tid)
        cute.arch.sync_threads()
        with left.consume_stage() as src, right.produce_stage() as dst:
            for tid in cutlass.range(thread, 6 * a.sections, 128):
                dst.store(_apply_row(a, src.as_read_view(), tid, 0), tid)
        level = cutlass.Int32(0)
        stride = cutlass.Int32(1)
        # Cached application is limited to at most 128 sections by MeshBudget.
        for _level in cutlass.range_constexpr(7):
            active = stride < a.longest
            if active:
                cute.arch.sync_threads()
            with right.consume_stage() as src, left.produce_stage() as dst:
                view = src.as_read_view()
                if active:
                    for tid in cutlass.range(thread, 6 * a.sections, 128):
                        i = tid // 6
                        row = 114 * level * a.sections + 19 * tid
                        y = view.load(tid)
                        for k in cutlass.range_constexpr(6):
                            if i >= stride:
                                y -= a.work.load(row + k) * view.load(
                                    6 * (i - stride) + k
                                )
                            if i + stride < a.sections:
                                y -= a.work.load(row + 6 + k) * view.load(
                                    6 * (i + stride) + k
                                )
                        dst.store(y, tid)
            if active:
                cute.arch.sync_threads()
                level += 1
            with left.consume_stage() as src, right.produce_stage() as dst:
                if active:
                    for tid in cutlass.range(thread, 6 * a.sections, 128):
                        dst.store(_apply_row(a, src.as_read_view(), tid, level), tid)
            if active:
                stride *= 2
        with right.consume_stage() as src:
            view = src.as_read_view()
            for first_row in cutlass.range(0, 6 * a.sections, 128):
                rho = cutlass.Float32(0)
                projected = cutlass.Float32(0)
                tid = thread + first_row
                if tid < 6 * a.sections:
                    idx = 3 * (a.layout.load(0) + tid // 6 * a.k) + tid % 6
                    z = cutlass.Float32(view.load(tid))
                    a.z.store(z, idx)
                    if a.forward != 0:
                        projected = z * a.image.load(idx)
                    rho = z * a.r.load(idx)
                if a.forward != 0:
                    reduce_state(projected, a, 5 + budget + step, True)
                reduce_state(rho, a, 2 * step, False)


@common_kernel
@cute.jit
def lift(a: ResidentState, final: Constexpr[bool]) -> None:
    assert a.lever is not None
    assert a.matrix is not None
    tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    lane = tid % 32
    vector = a.solution if cutlass.const_expr(final) else a.p
    for i in range(tid // 32, a.sections, a.workers * 4):
        base = 3 * (a.layout.load(0) + i * a.k)
        dx = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float64)
        for j in cutlass.range_constexpr(6):
            dx[j] = cutlass.Float64(vector.load(base + j))
            if cutlass.const_expr(not final):
                lane_active = lane == 0
                if lane_active:
                    a.matrix.store(dx[j], 121 * i + 115 + j)
        cute.arch.sync_warp()
        for j in range(lane, a.k, 32):
            arm = 3 * (i * a.k + j)
            for k in cutlass.range_constexpr(3):
                u, v = ((k + 1) % 3, (k + 2) % 3)
                dw = dx[3 + u] * a.lever.load(arm + v) - dx[3 + v] * a.lever.load(
                    arm + u
                )
                vector.store(cutlass.Float32(dx[k] + dw), base + 3 * j + k)


@common_kernel
@cute.jit
def section_sum(x: float | Float) -> float | Float:
    for level in cutlass.range_constexpr(5):
        x += cute.arch.shuffle_sync_bfly(x, 16 >> level)
    return x


@common_kernel
@cute.jit
def pull(a: ResidentState, step: int | Integer) -> None:
    assert a.lever is not None
    assert a.matrix is not None
    tid = cute.arch.thread_idx()[0] + 128 * cute.arch.block_idx()[0]
    lane = tid % 32
    for i in range(tid // 32, a.sections, a.workers * 4):
        row = 121 * i
        mass = a.matrix.load(row + 114)
        base = 3 * (a.layout.load(0) + i * a.k)
        other = i
        if lane >= 6:
            other = i - 1 if lane < 12 else i + 1
        direction = cutlass.Float64(0)
        if lane < 18 and other >= 0 and (other < a.sections):
            direction = a.matrix.load(121 * other + 115 + lane % 6)
        energy = cutlass.Float64(0)
        load = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float64)
        load.fill(0)
        for j in range(lane, a.k, 32):
            arm = 3 * (i * a.k + j)
            f = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float64)
            for k in cutlass.range_constexpr(3):
                pos = base + 3 * j + k
                f[k] = (
                    cutlass.Float64(a.ap.load(pos))
                    - cutlass.Float64(a.p.load(pos)) * mass
                )
                if j < 2:
                    a.p.store(
                        cutlass.Float32(a.matrix.load(row + 115 + 3 * j + k)), pos
                    )
                else:
                    a.p.store(0.0, pos)
                    a.ap.store(0.0, pos)
            for k in cutlass.range_constexpr(3):
                u, v = ((k + 1) % 3, (k + 2) % 3)
                load[k] += f[k]
                load[3 + k] += (
                    a.lever.load(arm + u) * f[v] - a.lever.load(arm + v) * f[u]
                )
        cute.arch.sync_warp()
        for j in cutlass.range_constexpr(6):
            value = cutlass.Float64(0)
            if lane < 18:
                value = a.matrix.load(row + 19 * j + lane) * direction
            h = section_sum(value)
            force = section_sum(load[j])
            if lane == j:
                if mass != 0:
                    energy = direction * (h + force)
                    a.ap.store(cutlass.Float32(h + force), base + j)
                else:
                    a.ap.store(0.0, base + j)
        reduce_state(cutlass.Float32(energy), a, 2 * step + 1, False)


@common_kernel
@cute.jit
def factor_resident(
    matrix: GMemReadWrite[F64],
    work: GMemReadWrite[F32 | F64],
    status: GMemWrite[I32],
    scalar: Constexpr[type[Numeric]],
    sections: int | Integer,
    warp: int | Integer,
    warps: int | Integer,
    residual: GMemReadWrite[F32],
    layout: GMemRead[I32],
    k: int | Integer,
) -> None:
    lane = cute.arch.thread_idx()[0] % 32
    for i in cutlass.range(warp, sections, warps):
        col = cute.make_rmem_tensor(cute.make_layout((6,)), scalar)
        col.fill(0)
        if lane < 19:
            for j in cutlass.range_constexpr(6):
                col[j] = scalar(matrix.load(121 * i + 19 * j + lane))
                if lane == 18:
                    col[j] = scalar(residual.load(3 * (layout.load(0) + i * k) + j))
        _normalize(col, work, 114 * i, status, scalar, lane)
