"""Warp-parallel bounded joint basis algebra."""

from cutlass.cute import Boolean, Float32, Int32, Uint32
from kCuteDSL.core import GMemRead, GMemReadWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.indices.common import joint_tile_slot
from enjade.solver.hybrid_dat.joint_offer.spec import BLOCK_THREADS
from enjade.solver.hybrid_dat.joint_primal.spec import PrimalSpec


class PrimalScratch(KernelComponent[PrimalSpec]):
    def __init__(
        self,
        spec: PrimalSpec,
        counts: Addressable,
        inverse: Addressable,
        basis_rows: Addressable,
        active: Addressable,
        direction: Addressable,
        transformed: Addressable,
        selected: Addressable,
        full_motion: Addressable,
        step: Addressable,
        best: Addressable,
        closing_columns: Addressable,
        reduction: Addressable,
        reduced: Addressable,
        direction_norm: Addressable,
        steps: Addressable,
        rates: Addressable,
        indices: Addressable,
    ) -> None:
        super().__init__(
            spec,
            counts,
            inverse,
            basis_rows,
            active,
            direction,
            transformed,
            selected,
            full_motion,
            step,
            best,
            closing_columns,
            reduction,
            reduced,
            direction_norm,
            steps,
            rates,
            indices,
        )
        self.counts = counts
        self.inverse = inverse
        self.basis_rows = basis_rows
        self.active = active
        self.direction = direction
        self.transformed = transformed
        self.selected = selected
        self.full_motion = full_motion
        self.step = step
        self.best = best
        self.closing_columns = closing_columns
        self.reduction = reduction
        self.reduced = reduced
        self.direction_norm = direction_norm
        self.steps = steps
        self.rates = rates
        self.indices = indices

    @cute.jit
    def or_closing(self, value: Uint32) -> None:
        cute.arch.atomic_or(self.closing_columns.iterator, value)

    @cute.jit
    def or_counts(self, value: Int32) -> None:
        cute.arch.atomic_or(
            self.counts.iterator + 3 * cute.get(self.counts.stride, mode=[0]), value
        )


class PrimalAlgebra(KernelComponent[PrimalSpec]):
    def __init__(self, spec: PrimalSpec) -> None:
        super().__init__(spec)

    @cute.jit
    def warp_ratio(
        self, step: Float32, speed: Float32, candidate: Int32, lane: Int32
    ) -> tuple[Float32, Float32, Int32]:
        ratio = cutlass.Float32(step)
        rate = cutlass.Float32(speed)
        index = cutlass.Int32(candidate)
        for level in cutlass.range_constexpr(5):
            peer = lane ^ 1 << level
            other_ratio = cute.arch.shuffle_sync(ratio, peer)
            other_rate = cute.arch.shuffle_sync(rate, peer)
            other_index = cute.arch.shuffle_sync(index, peer)
            if other_ratio < ratio or (
                other_ratio == ratio
                and (other_rate > rate or (other_rate == rate and other_index < index))
            ):
                ratio = other_ratio
                rate = other_rate
                index = other_index
        return (ratio, rate, index)

    @cute.jit
    def select_ratio(
        self,
        candidate_step: CuteTensorLike,
        candidate_rate: CuteTensorLike,
        candidate: CuteTensorLike,
        step: Addressable,
        selected: Addressable,
        counts: Addressable,
        scratch: PrimalScratch,
    ) -> None:
        tid = cute.arch.thread_idx()[0]
        steps = scratch.steps
        rates = scratch.rates
        indices = scratch.indices
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], BLOCK_THREADS, cute.arch.block_dim()[0]
        ):
            ratio, rate, index = self.warp_ratio(
                candidate_step[0], candidate_rate[0], candidate[0], lane % 32
            )
            if lane % 32 == 0:
                steps[lane // 32] = ratio
                rates[lane // 32] = rate
                indices[lane // 32] = index
        cute.arch.sync_threads()
        if tid < 32:
            ratio, rate, index = self.warp_ratio(
                steps[tid], rates[tid], indices[tid], tid
            )
            if tid == 0:
                step[0] = ratio
                selected[3] = index
                if not cute.math.isfinite(ratio):
                    counts[3] = 2
        cute.arch.sync_threads()

    @cute.jit
    def restore_bound_rows(
        self,
        inverse: Addressable,
        basis_rows: Addressable,
        active: Addressable,
        rows: Int32,
        nq: Int32,
    ) -> None:
        row, j = (cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32)
        if row < nq and j < nq:
            rows_active = active[row] >= rows
            if rows_active:
                coordinate = (active[row] - rows) % nq
                sign = 1.0 if active[row] < rows + nq else -1.0
                inverse[coordinate, j] = sign * cutlass.Float32(row == j)
                basis_rows[row, j] = sign * cutlass.Float32(coordinate == j)

    @cute.jit
    def row_coefficient(
        self,
        Local: GMemRead[F32],
        SoftId: GMemRead[I32],
        row: Int32,
        column: Int32,
        rows: Int32,
        nq: Int32,
        w: Int32,
    ) -> Float32:
        result = cutlass.Float32(0.0)
        if row < rows:
            for h in cutlass.range_constexpr(2):
                if SoftId.load((w, row, h)) == column:
                    result += Local.load((w, row >> 5, joint_tile_slot(h, row)))
        elif row < rows + nq:
            result = cutlass.Float32(row - rows == column)
        else:
            result = -cutlass.Float32(row - rows - nq == column)
        return result

    @cute.jit
    def solve(
        self,
        Basis: GMemReadWrite[I32],
        BasisBudget: GMemReadWrite[F32],
        BasisInverse: GMemReadWrite[F32],
        Local: GMemRead[F32],
        SoftId: GMemRead[I32],
        Rows: GMemRead[I32],
        Scale: GMemRead[F32],
        Work: GMemReadWrite[I32],
        candidates_I: GMemRead[I32],
        integration_scalars: GMemRead[F32],
        previous: Addressable,
        updated: Addressable,
        budget: GMemRead[F32],
        counts: Addressable,
        w: Int32,
        nq: Int32,
        save_basis: Boolean,
        scratch: PrimalScratch,
    ) -> None:
        tid = cute.arch.thread_idx()[0]
        rows = cutlass.Int32(Rows.load(w))
        allowance = 8e-07 * cutlass.Float32(
            integration_scalars.load(
                (w, cutlass.Int32(candidates_I.load((w, Field.length_scale))))
            )
        )
        gamma = (
            (nq + 1) * 5.960464477539063e-08 / (1 - (nq + 1) * 5.960464477539063e-08)
        )
        inverse = scratch.inverse
        basis_rows = scratch.basis_rows
        active = scratch.active
        direction = scratch.direction
        transformed = scratch.transformed
        selected = scratch.selected
        full_motion = scratch.full_motion
        step = scratch.step
        best = scratch.best
        closing_columns = scratch.closing_columns
        reduction = scratch.reduction
        reduced = scratch.reduced
        candidate = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        candidate_step = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        candidate_rate = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        acc = cutlass.Float32(0)
        slack = cutlass.Float32(0)
        rate = cutlass.Float32(0)
        magnitude = cutlass.Float32(0)
        row_norm = cutlass.Float32(0)
        direction_norm = scratch.direction_norm
        if tid == 0:
            selected[0], selected[1] = (0, 0)
            closing_columns[0] = 0
        for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
            updated[j] = previous[j]
            active[j] = (
                rows + nq + j
                if cutlass.Int32(Work.load((w, 0))) == 0
                else cutlass.Int32(Basis.load((w, j)))
            )
        i, j = (cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32)
        if i < nq and j < nq:
            inverse[i, j] = (
                -cutlass.Float32(i == j)
                if cutlass.Int32(Work.load((w, 0))) == 0
                else cutlass.Float32(BasisInverse.load((w, i, j)))
            )
            basis_rows[i, j] = self.row_coefficient(
                Local,
                SoftId,
                rows + nq + i
                if cutlass.Int32(Work.load((w, 0))) == 0
                else cutlass.Int32(Basis.load((w, i))),
                j,
                rows,
                nq,
                w,
            )
        cute.arch.sync_threads()
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], BLOCK_THREADS, cute.arch.block_dim()[0]
        ):
            reduction[lane] = cutlass.Float32(0)
            mask = cutlass.Uint32(0)
            for tile in cutlass.range(cute.ceil_div(rows, BLOCK_THREADS)):
                index = tile * BLOCK_THREADS + lane
                if index < rows:
                    row = index
                    acc = -budget.load((w, row))
                    for j in cutlass.range(nq):
                        acc = cute.math.add(
                            acc,
                            self.row_coefficient(Local, SoftId, row, j, rows, nq, w),
                            rounding=cute.math.RoundingMode.UP,
                        )
                        if self.row_coefficient(Local, SoftId, row, j, rows, nq, w) > 0:
                            mask = cutlass.Uint32(mask | cutlass.Uint32(1) << j)
                    reduction[lane] = max(reduction[lane], acc)
            mask = cute.arch.warp_redux_sync(mask, "or")
            if lane % 32 == 0:
                scratch.or_closing(mask)
        cute.arch.sync_threads()
        for level in cutlass.range_constexpr(10):
            half = BLOCK_THREADS >> level + 1
            if tid < half:
                reduction[tid] = max(reduction[tid], reduction[tid + half])
            cute.arch.sync_threads()
        if tid == 0:
            reduced[0] = reduction[0]
        cute.arch.sync_threads()
        if tid == 0:
            full_motion[0] = cutlass.Int32(reduced[0] <= 0)
            if full_motion[0] != 0:
                selected[0] = 1
            else:
                counts[1] += 1
        cute.arch.sync_threads()
        if cutlass.Int32(Work.load((w, 0))) != 0 and full_motion[0] == 0:
            for row in cutlass.range(nq):
                if active[row] < rows:
                    budget_active = budget.load((w, active[row])) != cutlass.Float32(
                        BasisBudget.load((w, row))
                    )
                    if budget_active:
                        if tid == 0:
                            best[0] = cutlass.Float32(-1)
                            selected[4] = 0
                            for i in cutlass.range(nq):
                                if abs(inverse[i, row]) > best[0]:
                                    best[0] = abs(inverse[i, row])
                                    selected[4] = i
                        cute.arch.sync_threads()
                        for j in cutlass.range(
                            cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
                        ):
                            transformed[j] = -inverse[selected[4], j]
                            direction[j] = inverse[j, row]
                        cute.arch.sync_threads()
                        i, j = (
                            cute.arch.thread_idx()[0] // 32,
                            cute.arch.thread_idx()[0] % 32,
                        )
                        if i < nq and j < nq:
                            if j == row:
                                inverse[i, j] = direction[i] / transformed[row]
                            else:
                                inverse[i, j] -= (
                                    direction[i] * transformed[j] / transformed[row]
                                )
                        if tid == 0:
                            active[row] = rows + nq + selected[4]
                        cute.arch.sync_threads()
                        self.restore_bound_rows(inverse, basis_rows, active, rows, nq)
                        cute.arch.sync_threads()
        for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
            if selected[0] != 0:
                updated[j] = cutlass.Float32(1)
            elif (
                cutlass.Int32(Work.load((w, 0))) == 0
                and closing_columns[0] & cutlass.Uint32(1) << j == 0
            ):
                updated[j] = cutlass.Float32(1)
                active[j] = rows + j
                inverse[j, j] = cutlass.Float32(1)
                basis_rows[j, j] = cutlass.Float32(1)
        cute.arch.sync_threads()
        while selected[0] == 0 and selected[1] < 256 and (counts[3] == 0):
            pivot_column = cutlass.Int32(32)
            pivot_score = cutlass.Float32(0)
            if tid < 32:
                score = cutlass.Float32(0)
                row_id = cutlass.Int32(2147483647)
                if tid < nq:
                    acc, rate, magnitude = (
                        cutlass.Float32(0),
                        cutlass.Float32(0),
                        cutlass.Float32(0),
                    )
                    for i in cutlass.range(nq):
                        acc += inverse[i, tid]
                        magnitude += abs(inverse[i, tid])
                        rate += inverse[i, tid] * inverse[i, tid]
                    if acc < -gamma * magnitude:
                        score = -acc / cute.math.sqrt(rate)
                    row_id = active[tid]
                pivot_score = cute.arch.warp_reduction_max(score)
                tie = cutlass.Int32(row_id if score == pivot_score else 2147483647)
                chosen = cute.arch.warp_redux_sync(tie, "min")
                pivot_column = cute.arch.warp_redux_sync(
                    cutlass.Int32(
                        tid if score == pivot_score and row_id == chosen else 32
                    ),
                    "min",
                )
            cute.arch.sync_threads()
            if tid == 0:
                selected[2] = pivot_column
                if pivot_score == 0:
                    selected[0] = 1
            cute.arch.sync_threads()
            if selected[0] == 0:
                for j in cutlass.range(
                    cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
                ):
                    direction[j] = -inverse[j, selected[2]]
                cute.arch.sync_warp()
                for row in cutlass.range(
                    cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
                ):
                    acc = -cutlass.Float32(row == selected[2])
                    for j in cutlass.range(nq):
                        acc = cute.math.fma(-basis_rows[row, j], direction[j], acc)
                    transformed[row] = acc
                cute.arch.sync_warp()
                for j in cutlass.range(
                    cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
                ):
                    acc = direction[j]
                    for row in cutlass.range(nq):
                        acc = cute.math.fma(inverse[j, row], transformed[row], acc)
                    direction[j] = acc
                    inverse[j, selected[2]] = -acc
                if tid < 32:
                    value = abs(acc) if tid < nq else cutlass.Float32(0)
                    norm = cute.arch.warp_reduction_max(value)
                    if tid == 0:
                        direction_norm[0] = norm
                cute.arch.sync_threads()
                for lane in cutlass.range(
                    cute.arch.thread_idx()[0], BLOCK_THREADS, cute.arch.block_dim()[0]
                ):
                    reduction[lane] = cutlass.Float32(float("inf"))
                    candidate[0] = 2147483647
                    candidate_rate[0] = cutlass.Float32(0)
                    for tile in cutlass.range(
                        cute.ceil_div(rows + 2 * nq, BLOCK_THREADS)
                    ):
                        index = tile * BLOCK_THREADS + lane
                        constraint = index
                        eligible = cutlass.Boolean(index < rows + 2 * nq)
                        if eligible:
                            for j in cutlass.range(nq):
                                eligible = eligible and constraint != active[j]
                        if eligible:
                            slack = cutlass.Float32(1)
                            if constraint < rows:
                                slack = budget.load((w, constraint))
                            elif constraint >= rows + nq:
                                slack = -previous[constraint - rows - nq]
                            rate, row_norm = (cutlass.Float32(0), cutlass.Float32(0))
                            magnitude = abs(slack)
                            if constraint < rows:
                                for j in cutlass.range(nq):
                                    coefficient = self.row_coefficient(
                                        Local, SoftId, constraint, j, rows, nq, w
                                    )
                                    slack = cute.math.fma(
                                        -coefficient, updated[j], slack
                                    )
                                    magnitude += abs(coefficient * updated[j])
                                    row_norm += abs(coefficient)
                                    rate = cute.math.fma(
                                        coefficient, direction[j], rate
                                    )
                                if slack <= 0:
                                    high = cutlass.Float32(budget.load((w, constraint)))
                                    correction = cutlass.Float32(0)
                                    for j in cutlass.range(nq):
                                        coefficient = -self.row_coefficient(
                                            Local, SoftId, constraint, j, rows, nq, w
                                        )
                                        product = cute.math.mul(coefficient, updated[j])
                                        product_error = cute.math.fma(
                                            coefficient, updated[j], -product
                                        )
                                        total = cute.math.add(high, product)
                                        z = cute.math.add(total, -high)
                                        addition_error = cute.math.add(
                                            cute.math.add(
                                                high, -cute.math.add(total, -z)
                                            ),
                                            cute.math.add(product, -z),
                                        )
                                        correction = cute.math.add(
                                            correction,
                                            cute.math.add(
                                                product_error, addition_error
                                            ),
                                        )
                                        high = total
                                    slack = cute.math.add(high, correction)
                            else:
                                coordinate = (constraint - rows) % nq
                                sign = 1.0 if constraint < rows + nq else -1.0
                                slack = cute.math.fma(-sign, updated[coordinate], slack)
                                magnitude += abs(updated[coordinate])
                                row_norm = cutlass.Float32(1)
                                rate = sign * direction[coordinate]
                            tolerance = cutlass.Float32(gamma * magnitude)
                            if constraint < rows:
                                tolerance = max(
                                    tolerance,
                                    allowance
                                    * cutlass.Float32(Scale.load((w, constraint, 0))),
                                )
                            if slack < -tolerance:
                                scratch.or_counts(cutlass.Int32(2))
                            if rate > gamma * row_norm * direction_norm[0]:
                                ratio = max(0.0, slack) / rate
                                if ratio < reduction[lane] or (
                                    ratio == reduction[lane]
                                    and (
                                        rate > candidate_rate[0]
                                        or (
                                            rate == candidate_rate[0]
                                            and constraint < candidate[0]
                                        )
                                    )
                                ):
                                    reduction[lane] = ratio
                                    candidate_rate[0] = rate
                                    candidate[0] = constraint
                    candidate_step[0] = reduction[lane]
                self.select_ratio(
                    candidate_step,
                    candidate_rate,
                    candidate,
                    step,
                    selected,
                    counts,
                    scratch,
                )
                if counts[3] == 0:
                    for j in cutlass.range(
                        cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
                    ):
                        basis_rows[selected[2], j] = self.row_coefficient(
                            Local, SoftId, selected[3], j, rows, nq, w
                        )
                    cute.arch.sync_warp()
                    for j in cutlass.range(
                        cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
                    ):
                        acc = cutlass.Float32(0)
                        for i in cutlass.range(nq):
                            acc += basis_rows[selected[2], i] * inverse[i, j]
                        transformed[j] = acc
                        updated[j] = cute.math.fma(step[0], direction[j], updated[j])
                    cute.arch.sync_threads()
                    i, j = (
                        cute.arch.thread_idx()[0] // 32,
                        cute.arch.thread_idx()[0] % 32,
                    )
                    if i < nq and j < nq:
                        if j == selected[2]:
                            inverse[i, j] = -direction[i] / transformed[selected[2]]
                        else:
                            inverse[i, j] += (
                                direction[i] * transformed[j] / transformed[selected[2]]
                            )
                    if tid == 0:
                        active[selected[2]] = selected[3]
                        selected[1] += 1
                        counts[2] += 1
                    cute.arch.sync_threads()
                    self.restore_bound_rows(inverse, basis_rows, active, rows, nq)
                    cute.arch.sync_threads()
                    for i in cutlass.range(
                        cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
                    ):
                        if updated[i] < previous[i] - gamma or updated[i] > 1 + gamma:
                            scratch.or_counts(cutlass.Int32(16))
                        updated[i] = min(1.0, max(previous[i], updated[i]))
                    cute.arch.sync_threads()
        for j in cutlass.range(cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]):
            if updated[j] < previous[j] - gamma or updated[j] > 1 + gamma:
                scratch.or_counts(cutlass.Int32(16))
            updated[j] = min(1.0, max(previous[j], updated[j]))
        cute.arch.sync_threads()
        if tid == 0 and selected[0] == 0 and (counts[3] == 0):
            counts[3] = 4
        cute.arch.sync_threads()
        if save_basis and counts[3] == 0 and (full_motion[0] == 0):
            if tid < 32:
                factor, result = local_arrays(2, (32,))
                pivot = cutlass.Int32(0)
                diagonal = cutlass.Float32(0)
                pivot_factor = cutlass.Float32(0)
                pivot_inverse = cutlass.Float32(0)
                for i in cutlass.range(nq):
                    factor[i] = cutlass.Float32(0)
                    result[i] = cutlass.Float32(i == tid)
                    if tid < nq:
                        factor[i] = basis_rows[i, tid]
                for k in cutlass.range(nq):
                    pivot = k
                    diagonal = abs(factor[k])
                    for i in cutlass.range(nq):
                        if i > k and abs(factor[i]) > diagonal:
                            diagonal = abs(factor[i])
                            pivot = i
                    pivot = cute.arch.shuffle_sync(pivot, k)
                    pivot_factor = factor[k]
                    pivot_inverse = result[k]
                    for i in cutlass.range(nq):
                        if pivot == i:
                            pivot_factor = factor[i]
                            pivot_inverse = result[i]
                    for i in cutlass.range(nq):
                        if pivot == i:
                            factor[i] = factor[k]
                            result[i] = result[k]
                    factor[k] = pivot_factor
                    result[k] = pivot_inverse
                    diagonal = cute.arch.shuffle_sync(factor[k], k)
                    if tid == 0 and diagonal == 0:
                        counts[3] = 2
                    factor[k] /= diagonal
                    result[k] /= diagonal
                    for i in cutlass.range(nq):
                        if i != k:
                            rate = cute.arch.shuffle_sync(factor[i], k)
                            result[i] = cute.math.fma(-rate, result[k], result[i])
                            if tid != k:
                                factor[i] = cute.math.fma(-rate, factor[k], factor[i])
                            else:
                                factor[i] = cutlass.Float32(0)
                if tid < nq:
                    for i in cutlass.range(nq):
                        inverse[i, tid] = result[i]
            cute.arch.sync_threads()
        if save_basis and full_motion[0] == 0:
            for j in cutlass.range(
                cute.arch.thread_idx()[0], nq, cute.arch.block_dim()[0]
            ):
                Basis.store(active[j], (w, j))
                if active[j] < rows:
                    BasisBudget.store(budget.load((w, active[j])), (w, j))
            i, j = (cute.arch.thread_idx()[0] // 32, cute.arch.thread_idx()[0] % 32)
            if i < nq and j < nq:
                BasisInverse.store(inverse[i, j], (w, i, j))
        cute.arch.sync_threads()
