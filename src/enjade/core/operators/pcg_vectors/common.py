"""Vector updates and packed mesh rows for cooperative matrix-free PCG."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Integer
from kCuteDSL.core import GMemRead, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cofactor, dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.operators.pcg_vectors.components import ResidentState


@common_kernel
@cute.jit
def free_soft(a: ResidentState, i: int | Integer) -> bool | Boolean:
    vertex = i if i < a.layout.load(0) else a.cap + a.embedded + i - a.layout.load(0)
    assert a.ints is not None
    return a.ints.load(a.ints.load(Field.particle_flags) + vertex) & 1 != 0


@common_kernel
@cute.jit
def prepare_soft(a: ResidentState, i: int | Integer, width: Constexpr[int]) -> None:
    free = free_soft(a, i)
    h = cute.make_rmem_tensor(cute.make_layout((3, 3)), cutlass.Float32)
    for j in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            h[j, k] = a.inv.load(width * (3 * i + j) + 3 + k)
    det = (
        h[0, 0] * cofactor(h, 0, 0)
        + h[0, 1] * cofactor(h, 0, 1)
        + h[0, 2] * cofactor(h, 0, 2)
    )
    for j in cutlass.range_constexpr(3):
        if not free:
            a.rhs.store(0.0, 3 * i + j)
        for k in cutlass.range_constexpr(3):
            value = cofactor(h, k, j) / det if free and det > 0.0 else 0.0
            a.inv.store(value, width * (3 * i + j) + k)
            if a.grid_only == 0:
                a.inv.store(0.0, width * (3 * i + j) + 3 + k)
            if not cute.math.isfinite(value):
                a.flag_error()


@common_kernel
@cute.jit
def reduce(value: float | Float, out: Addressable, index: int | Integer) -> None:
    for level in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_down(value, 16 >> level)
    if cute.arch.thread_idx()[0] % 32 == 0 and value != 0.0:
        cute.arch.atomic_add(out.iterator + index, value)


@common_kernel
@cute.jit
def rhs(
    a: ResidentState, i: int | Integer, k: int | Integer, has_rod: Constexpr[bool]
) -> float | Float:
    value = cutlass.Float32(0)
    if cutlass.const_expr(has_rod):
        assert a.matrix is not None
        offset = i - a.layout.load(0)
        if offset >= 0 and offset < a.sections * a.k:
            slot = offset % a.k
            if slot < 2:
                value = cutlass.Float32(
                    a.matrix.load(121 * (offset // a.k) + 19 * (3 * slot + k) + 18)
                )
        else:
            value = a.rhs.load(3 * i + k)
    else:
        value = a.rhs.load(3 * i + k)
    return value


@common_kernel
@cute.jit
def seed(a: ResidentState, has_rod: Constexpr[bool]) -> None:
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    value = cutlass.Float32(0)
    for i in range(tid, a.layout.load(2), 128 * a.workers):
        for k in cutlass.range_constexpr(3):
            h = a.history.load(3 * i + k)
            a.p.store(h, 3 * i + k)
            a.ap.store(0.0, 3 * i + k)
            value += h * rhs(a, i, k, has_rod)
    reduce_state(value, a, 1, True)


@common_kernel
@cute.jit
def update(
    a: ResidentState,
    iter: int | Integer,
    budget: int | Integer,
    init: Constexpr[bool],
    width: Constexpr[int],
    is_mpm: Constexpr[bool],
    has_rod: Constexpr[bool],
    first_block: int | Integer,
    block_count: int | Integer,
) -> None:
    tid = (cute.arch.block_idx()[0] - first_block) * 128 + cute.arch.thread_idx()[0]
    soft, end = (a.layout.load(1), a.layout.load(2))
    if cutlass.const_expr(has_rod):
        first_block_active = a.split > 0 and first_block == 0
        if first_block_active:
            tid += a.layout.load(0)
            end = a.layout.load(0) + a.sections * a.k
    step = 0 if cutlass.const_expr(init) else iter + 1
    alpha = cutlass.Float32(0)
    if cutlass.const_expr(init):
        if a.forward != 0:
            denom = a.sum.load(2 * budget + 1)
            if denom > 0.0:
                alpha = a.stats.load(1) / denom
    else:
        denom = a.sum.load(2 * iter + 1)
        if denom > 0.0:
            alpha = a.sum.load(2 * iter) / denom
    (translation,) = local_arrays(1)
    translation.fill(0.0)
    rho, norm = (cutlass.Float32(0), cutlass.Float32(0))
    initial, projected = (cutlass.Float32(0), cutlass.Float32(0))
    for i in range(tid, end, 128 * block_count):
        owned = i < soft or (i - soft) % (width // 3) == 0
        chain = cutlass.Boolean(False)
        if cutlass.const_expr(has_rod):
            chain = i >= a.layout.load(0) and i < a.layout.load(0) + a.sections * a.k
            owned = owned and (not (chain and a.split > 0 and (first_block > 0)))
        if owned:
            cols = width if i >= soft else 3
            if cutlass.const_expr(init and is_mpm):
                soft_active = i < soft
                if soft_active:
                    prepare_soft(a, i, width)
            residual = cute.make_rmem_tensor(
                cute.make_layout((width,)), cutlass.Float32
            )
            for j in cutlass.range_constexpr(width):
                if j < cols:
                    idx = 3 * i + j
                    if cutlass.const_expr(init):
                        b = rhs(a, i + j // 3, j % 3, has_rod)
                        v = cutlass.Float32(0)
                        if a.record != 0:
                            initial += b * b
                        if a.forward != 0:
                            a.image.store(a.ap.load(idx), idx)
                            b -= alpha * a.ap.load(idx)
                            v += alpha * a.p.load(idx)
                    else:
                        b = a.r.load(idx) - alpha * a.ap.load(idx)
                        v = a.solution.load(idx) + alpha * a.p.load(idx)
                    residual[j] = b
                    a.r.store(b, idx)
                    a.solution.store(v, idx)
                    if a.record != 0:
                        norm += b * b
                    a.ap.store(0.0, idx)
            if cutlass.const_expr(is_mpm):
                soft_active = (
                    a.shell_rows > 0 and i < soft and (not chain) and free_soft(a, i)
                )
                if soft_active:
                    for axis in cutlass.range_constexpr(3):
                        translation[axis] += residual[axis]
            for j in cutlass.range_constexpr(width):
                if j < cols:
                    idx = 3 * i + j
                    z = cutlass.Float32(0)
                    if not chain:
                        for k in cutlass.range_constexpr(width):
                            if k < cols:
                                z += a.inv.load(width * idx + k) * residual[k]
                    if not cute.math.isfinite(z) or not cute.math.isfinite(
                        a.solution.load(idx)
                    ):
                        a.flag_error()
                    if cutlass.const_expr(init):
                        if a.forward == 0:
                            a.p.store(z, idx)
                        else:
                            a.z.store(z, idx)
                    else:
                        a.z.store(z, idx)
                    if a.forward != 0:
                        projected += z * a.image.load(idx)
                    rho += z * residual[j]
    if a.forward != 0:
        reduce_state(projected, a, 5 + budget + step, True)
    reduce_state(rho, a, 2 * step, False)
    if cutlass.const_expr(is_mpm):
        lane_active = a.shell_rows > 0
        if lane_active:
            for axis in cutlass.range_constexpr(3):
                reduce_state(
                    translation[axis], a, 2 * a.inner + 9 + 3 * step + axis, True
                )
    if a.record != 0:
        if cutlass.const_expr(init):
            reduce_state(initial, a, 3, True)
        reduce_state(norm, a, 4 + step, True)


@common_kernel
@cute.jit
def finish_solution(a: ResidentState, iter: int | Integer) -> None:
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    denom = a.sum.load(2 * iter + 1)
    alpha = a.sum.load(2 * iter) / denom if denom > 0.0 else 0.0
    for i in range(tid, a.layout.load(2), 128 * a.workers):
        for k in cutlass.range_constexpr(3):
            idx = 3 * i + k
            v = a.solution.load(idx) + alpha * a.p.load(idx)
            if not cute.math.isfinite(v) or not cute.math.isfinite(a.ap.load(idx)):
                a.flag_error()
            a.solution.store(v, idx)


@common_kernel
@cute.jit
def direction(
    a: ResidentState, iter: int | Integer, budget: int | Integer, done: bool | Boolean
) -> None:
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    prev = cutlass.Float32(0)
    if iter > 0:
        prev = a.sum.load(2 * iter - 2)
    rho = a.sum.load(2 * iter)
    if rho <= 9.094947017729282e-13 * a.sum.load(0):
        rho = 0.0
    beta = rho / prev if prev > 0.0 else 0.0
    gamma = cutlass.Float32(0)
    if a.forward != 0:
        denom = a.sum.load(2 * budget + 1)
        if denom > 0.0:
            gamma = a.stats.load(5 + budget + iter) / denom
    for i in range(tid, a.layout.load(2), 128 * a.workers):
        for k in cutlass.range_constexpr(3):
            idx = 3 * i + k
            p = a.z.load(idx) + beta * a.p.load(idx)
            if a.forward != 0:
                p -= gamma * a.history.load(idx)
            a.p.store(p if rho > 0.0 else 0.0, idx)
            if a.forward != 0 and done:
                a.history.store(p * cute.math.rsqrt(rho) if rho > 0.0 else 0.0, idx)


@common_kernel
@cute.jit
def bsr_block(
    a: ResidentState, ref: int | Integer, column: int | Integer, y: CuteTensorLike
) -> None:
    for j in cutlass.range_constexpr(3):
        value = y[j]
        for k in cutlass.range_constexpr(3):
            if cutlass.const_expr(a.cells is None):
                entry = packed_coefficient(a.coeff, ref, j, k)
            else:
                offset = 3 * k + j if ref & 1 != 0 else 3 * j + k
                entry = a.coeff.load((ref >> 2) + offset)
            value += entry * a.p.load(3 * column + k)
        y[j] = value


@common_kernel
@cute.jit
def bsr_row(
    a: ResidentState,
    i: int | Integer,
    lane: int | Integer,
    width: Constexpr[int],
    lanes: Constexpr[int],
) -> float | Float:
    (y,) = local_arrays(1)
    y.fill(0.0)
    for at in range(a.rows.load(4 * i) + lane, a.rows.load(4 * i + 1), lanes):
        if cutlass.const_expr(lanes == 32):
            (q,) = local_arrays(1)
            q.fill(0.0)
            bsr_block(a, a.meta.load(2 * at + 1), a.meta.load(2 * at), q)
            for j in cutlass.range_constexpr(3):
                y[j] += q[j]
        else:
            bsr_block(a, a.meta.load(2 * at + 1), a.meta.load(2 * at), y)
    if cutlass.const_expr(lanes == 32):
        for level in cutlass.range_constexpr(5):
            for j in cutlass.range_constexpr(3):
                y[j] += cute.arch.shuffle_sync_down(y[j], 16 >> level)
    energy = cutlass.Float32(0)
    if lane == 0:
        grid = a.layout.load(0)
        (p,) = local_arrays(1)
        for j in cutlass.range_constexpr(3):
            p[j] = a.p.load(3 * i + j)
        if cutlass.const_expr(a.cells is None):
            lane_active = i < a.layout.load(1)
            if lane_active:
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        y[j] += a.inv.load((3 * i + j) * width + 3 + k) * p[k]
        for j in cutlass.range_constexpr(3):
            if cutlass.const_expr(a.cells is not None):
                a.add_ap(cutlass.Int32(0 + 3 * i + j), cutlass.Float32(y[j]))
            else:
                a.ap.store(y[j], 3 * i + j)
        if i < grid or i >= grid + a.sections * a.k:
            energy = dot(p, y)
    return energy


@common_kernel
@cute.jit
def mesh_action(
    a: ResidentState, iter: int | Integer, width: Constexpr[int], lanes: Constexpr[int]
) -> None:
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    energy = cutlass.Float32(0)
    for i in range(tid // lanes, a.layout.load(2), 128 // lanes * a.workers):
        energy += bsr_row(a, i, tid % lanes, width, lanes)
    reduce_state(energy, a, 2 * iter + 1, False)


@common_kernel
@cute.jit
def publish_mesh(a: ResidentState, width: Constexpr[int]) -> None:
    tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    soft = a.layout.load(1)
    for i in range(tid, a.layout.load(2), 128 * a.workers):
        if i < soft:
            if cutlass.const_expr(a.soft_result is not None):
                assert a.soft_result is not None
                for j in cutlass.range_constexpr(3):
                    a.soft_result.store(a.solution.load(3 * i + j), 3 * i + j)
        elif cutlass.const_expr(width == 12):
            assert a.basis is not None and a.body_direction is not None
            base = soft + 4 * ((i - soft) // 4)
            for j in cutlass.range_constexpr(3):
                row = 3 * (i - soft) + j
                value = cutlass.Float32(0)
                for k in cutlass.range_constexpr(12):
                    value += a.basis.load(12 * row + k) * a.solution.load(3 * base + k)
                a.body_direction.store(value, row)


@common_kernel
@cute.jit
def reduce_state(
    value: float | Float, a: ResidentState, index: int | Integer, stats: Constexpr[bool]
) -> None:
    """Accumulate one warp reduction into resident PCG statistics or sums."""
    for level in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_down(value, 16 >> level)
    if cute.arch.thread_idx()[0] % 32 == 0 and value != 0.0:
        if cutlass.const_expr(stats):
            a.add_stats(cutlass.Int32(index), cutlass.Float32(value))
        else:
            a.add_sum(cutlass.Int32(index), cutlass.Float32(value))


@common_kernel
@cute.jit
def packed_coefficient(
    coefficients: GMemRead[F32],
    reference: int | Integer,
    a: int | Integer,
    b: int | Integer,
) -> Float:
    row = b if reference & 1 != 0 else a
    column = a if reference & 1 != 0 else b
    low, high = min(a, b), max(a, b)
    offset = (
        low * 3 - low * (low + 1) // 2 + high
        if reference & 2 != 0
        else row * 3 + column
    )
    return coefficients.load((reference >> 2) + offset)
