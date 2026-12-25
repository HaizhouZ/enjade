"""Cooperative BSR PCG kernels. Matrix-free iteration lives in pcg.cuh."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import os
import cuda.bindings.driver as cuda
from cutlass.runtime import make_fake_stream

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from enjade.aot.declarations import kernel_exports, kernel_launcher, variants
from enjade.common.views import local_arrays, view
from enjade.common.math import packed_read
from enjade.solver.pcg_step import LOCAL_WORDS, PACKED_COUNTS, PACKED_WORDS, PARTITION_THREADS
from enjade.solver.multihop_step import FULL_FACTOR_SLOTS, PAIRED_FACTOR_SLOTS, PAIRED_LAYOUT


_sync_bc = Path(__file__).with_name("grid_sync.bc")
if not _sync_bc.is_file():
    _sync_bc = Path(__file__).resolve().parents[3] / "build/cmake/generated/grid_sync.bc"


@cute.extern(name="vertex_grid_sync", overloaded=False, source=cute.BitCode(
    os.environ.get("VERTEX_GRID_SYNC_BC", str(_sync_bc))
))
def _grid_sync() -> None:
    ...


# ruff: noqa: E741


@dataclass(frozen=True)
class ReductionData:
    scratch: cute.Tensor
    work: cute.Tensor
    output: cute.Tensor
    generation: cute.Tensor
    block: cutlass.Int32
    blocks: cutlass.Int32
    thread: cutlass.Int32



@dataclass(frozen=True)
class MatrixRowData:
    metadata: cute.Tensor
    coefficients: cute.Tensor
    cached: cute.Tensor
    columns: cute.Tensor
    cache_size: cutlass.Int32
    begin: cutlass.Int32
    end: cutlass.Int32
    base: cutlass.Int32
    row: cutlass.Int32
    active: cutlass.Boolean
    first: cutlass.Int32
    origin: cutlass.Int32
    count: cutlass.Int32
    inverse: cute.Tensor





@cute.jit
def sums(state, count, values, packed: cutlass.Constexpr):
    scalar = state.output.element_type
    lane, warp = state.thread % 32, state.thread // 32
    bank = state.generation[0] % 2
    state.generation[0] = cutlass.Int32(state.generation[0]) + 1
    for k in cutlass.range_constexpr(count):
        value = scalar(values[k])
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
        if lane == 0:
            state.scratch[k, warp] = value
    cute.arch.sync_threads()
    if warp < count:
        value = scalar((state.scratch[warp, lane] if lane < 9 else scalar(0)))
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
        if lane == 0:
            if state.blocks == 1:
                state.output[warp] = value
            else:
                state.work[bank, warp, state.block] = value
    if state.blocks > 1:
        if cutlass.const_expr(packed):
            cute.arch.sync_threads()
        else:
            _grid_sync()
        if warp < count:
            value = scalar(0)
            for j in range(cute.ceil_div(state.blocks, 32)):
                at = j * 32 + lane
                if at < state.blocks:
                    value += state.work[bank, warp, at]
            for level in cutlass.range_constexpr(5):
                value += cute.arch.shuffle_sync_down(value, 16 >> level)
            if lane == 0:
                state.output[warp] = value
    cute.arch.sync_threads()


@cute.jit
def coefficient(coefficients, reference, index, scalar: cutlass.Constexpr):
    value = scalar(0)
    if cutlass.const_expr(scalar == cutlass.Float64):
        if reference < 0:
            doubles = cute.recast_ptr(coefficients.iterator, dtype=cutlass.Float64)
            value = doubles[((reference & 0x7fffffff) >> 2) + index]
        else:
            value = scalar(coefficients[(reference >> 2) + index])
    else:
        value = coefficients[(reference >> 2) + index]
    return value


@cute.jit
def ratio(numerator, denominator, valid, scalar: cutlass.Constexpr):
    quotient = scalar(0)
    if cutlass.const_expr(scalar == cutlass.Float64):
        # All lanes receive the same reduced scalars. Perform one full-precision
        # division per warp and broadcast the correctly rounded result.
        if cute.arch.lane_idx() == 0 and valid:
            quotient = numerator / denominator
        quotient = cute.arch.shuffle_sync(quotient, 0)
    else:
        quotient = numerator / denominator if valid else scalar(0)
    return quotient


@cute.jit
def row_action(state, vector, output, prescaled: cutlass.Constexpr):
    first, count = state.first, state.count
    scalar = state.cached.element_type
    # Only the wide cooperative path benefits from an explicit accumulator
    # and four live column offsets. Compact variants update their output
    # register directly to keep the live register set small.
    if cutlass.const_expr(prescaled):
        acc = scalar(0)
    else:
        output[0] = 0.0
    if state.active:
        row_mod = state.row % 3
        row_off = row_mod * 3
        j = cutlass.Int32(state.begin)
        # Issue independent cached loads in groups without changing the sum order.
        stop = min(state.cache_size, state.end)
        while j + 4 <= stop:
            if cutlass.const_expr(prescaled):
                cols = (state.columns[j], state.columns[j + 1],
                        state.columns[j + 2], state.columns[j + 3])
            for b in cutlass.range_constexpr(4):
                for axis in cutlass.range_constexpr(3):
                    if cutlass.const_expr(prescaled):
                        acc += state.cached[j + b, row_off + axis] * vector[cols[b] + axis]
                    else:
                        output[0] += state.cached[j + b, row_off + axis] * vector[3 * state.columns[j + b] + axis]
            j += 4
        while j < state.end:
            if j < state.cache_size:
                for axis in cutlass.range_constexpr(3):
                    if cutlass.const_expr(prescaled):
                        acc += state.cached[j, row_off + axis] * vector[state.columns[j] + axis]
                    else:
                        output[0] += state.cached[j, row_off + axis] * vector[3 * state.columns[j] + axis]
            else:
                address = state.base + j - state.begin
                column, reference = (
                    state.metadata[address, 0],
                    state.metadata[address, 1],
                )
                col3 = 3 * column
                for axis in cutlass.range_constexpr(3):
                    value = scalar(0)
                    if cutlass.const_expr(scalar == cutlass.Float64):
                        if reference < 0:
                            k = (axis * 3 + row_mod if reference & 1 else row_off + axis)
                            value = coefficient(state.coefficients, reference, k, cutlass.Float64)
                        else:
                            value = cutlass.Float64(packed_read(state.coefficients, reference, row_mod, axis))
                    else:
                        value = packed_read(state.coefficients, reference, row_mod, axis)
                    if cutlass.const_expr(prescaled):
                        acc += value * vector[col3 + axis]
                    else:
                        output[0] += value * vector[col3 + axis]
            j += 1
        if count == 3:
            for axis in cutlass.range_constexpr(3):
                if cutlass.const_expr(prescaled):
                    acc += state.inverse[axis + 3] * vector[state.origin + first + axis]
                else:
                    output[0] += state.inverse[axis + 3] * vector[state.origin + first + axis]
    if cutlass.const_expr(prescaled):
        output[0] = acc

@cute.jit
def row_precondition(state, residuals, result):
    result[0] = 0.0
    if state.count == 3:
        for j in cutlass.range_constexpr(3):
            result[0] += state.inverse[j] * residuals[state.first + j]
    elif state.count > 0:
        for j in cutlass.range_constexpr(cute.size(state.inverse, mode=[0])):
            result[0] += state.inverse[j] * residuals[state.first + j]


@cute.jit
def native_condition(state, residual, residuals, thread, result):
    if state.active:
        residuals[thread] = residual
    cute.arch.sync_threads()
    row_precondition(state, residuals, result)


# Keep the forward row and the short prefix of the transpose in registers.
# Transpose rows can be longer. Read that tail without dropping any links.
_FACTOR_VARIANTS = tuple(
    (dofs, slots, width) for dofs in (6, 12) for slots in (0, FULL_FACTOR_SLOTS) for width in (7, 10)
) + ((PAIRED_LAYOUT[0], PAIRED_FACTOR_SLOTS, PAIRED_LAYOUT[1]),)


@dataclass(frozen=True)
class FactorRow:
    columns: cute.Tensor
    weights: cute.Tensor
    forward_count: cutlass.Int32
    reverse_count: cutlass.Int32
    enabled: cutlass.Boolean


@cute.jit
def load_factor(state, index, values, cache: cutlass.Constexpr, width: cutlass.Constexpr):
    # The streaming specialization has no live cache entries.
    slots = cutlass.const_expr(cache if cache else 1)
    columns = cute.make_rmem_tensor(cute.make_layout((slots,)), cutlass.Int32)
    weights = cute.make_rmem_tensor(cute.make_layout((3 * slots,)), cutlass.Float32)
    enabled = cutlass.Boolean(index[0] == 0)
    base = 1 + (66 + width) * (state.row // 3)
    axis = state.row % 3
    nf = cutlass.Int32(0)
    nr = cutlass.Int32(0)
    if enabled and state.active:
        nf = cutlass.Int32(index[base])
        nr = cutlass.Int32(index[base + 1])
    for j in cutlass.range_constexpr(cache):
        columns[j] = 0
        for k in cutlass.range_constexpr(3):
            weights[3 * j + k] = cutlass.Float32(0)
        if cutlass.const_expr(j < width):
            if j < nf:
                columns[j] = 3 * index[base + 2 + j]
                offset = ((state.row // 3) * width + j) * 9 + axis * 3
                for k in cutlass.range_constexpr(3):
                    weights[3 * j + k] = values[offset + k]
        else:
            if j - width < nr:
                entry = index[base + 2 + j]
                columns[j] = 3 * (entry // width)
                for k in cutlass.range_constexpr(3):
                    weights[3 * j + k] = values[9 * entry + 3 * k + axis]
    return FactorRow(columns, weights, nf, nr, enabled)


@cute.jit
def apply_factor(state, residual, result, exchange, scratch, index, values, factor, cache: cutlass.Constexpr, width: cutlass.Constexpr,
                 alpha, shift):
    prefix = cutlass.const_expr(cache - width if cache else 0)
    # The cached path publishes the three residual operands before the existing
    # reduction barrier. Reconstruct the same FP32 update at each consumer.
    # The streaming path exchanges the finished residual in a separate phase.
    if cutlass.const_expr(cache == 0):
        if state.active:
            exchange[state.row] = residual
        _grid_sync()
    if state.active:
        value = cutlass.Float32(0)
        if cutlass.const_expr(cache > 0):
            for j in cutlass.range_constexpr(width):
                for k in cutlass.range_constexpr(3):
                    addr = cute.size(exchange, mode=[0]) * (3 * width) + 3 * (factor.columns[j] + k)
                    peer = values[addr] - alpha * values[addr + 1]
                    peer -= shift * values[addr + 2]
                    value += factor.weights[3 * j + k] * peer
        else:
            for j in range(factor.forward_count):
                column = index[1 + (66 + width) * (state.row // 3) + 2 + j]
                offset = ((state.row // 3) * width + j) * 9 + (state.row % 3) * 3
                for k in cutlass.range_constexpr(3):
                    value += values[offset + k] * exchange[3 * column + k]
        scratch[state.row] = value
    _grid_sync()
    if state.active:
        value = cutlass.Float32(0)
        for j in cutlass.range_constexpr(width, width + prefix):
            for k in cutlass.range_constexpr(3):
                value += factor.weights[3 * j + k] * scratch[factor.columns[j] + k]
        for j in range(prefix, factor.reverse_count):
            entry = index[1 + (66 + width) * (state.row // 3) + 2 + width + j]
            for k in cutlass.range_constexpr(3):
                value += values[9 * entry + 3 * k + state.row % 3] * scratch[3 * (entry // width) + k]
        result[0] = value


@cute.kernel
def _pcg(precondition_width: cutlass.Constexpr, tiles: cutlass.Constexpr, factor_slots: cutlass.Constexpr, factor_width: cutlass.Constexpr, assembly_bounds: cute.Tensor, assembly_rhs: cute.Tensor, history_data: cute.Tensor, assembly_solution: cute.Tensor, workspace_residual: cute.Tensor, workspace_work: cute.Tensor, assembly_diagnostic: cute.Tensor, assembly_cache_control: cute.Tensor, assembly_rows: cute.Tensor, assembly_unit_start: cute.Tensor, assembly_unit_size: cute.Tensor, assembly_metadata: cute.Tensor, assembly_coefficients: cute.Tensor, assembly_inverse: cute.Tensor, workspace_exchange: cute.Tensor, soft_result: cute.Tensor, assembly_body_basis: Optional[cute.Tensor], assembly_body_direction: Optional[cute.Tensor], inner: cutlass.Int32, residual_forwarding: cutlass.Boolean, solver_soft: cutlass.Int32, cache_blocks: cutlass.Int32, hop_index: Optional[cute.Tensor], hop_values: Optional[cute.Tensor], record: Optional[cute.Tensor], tolerance2: cutlass.Float32):
    scalar = assembly_rhs.element_type
    blocks = cute.size(assembly_bounds, mode=[0]) - 1
    dofs = cute.size(assembly_rhs, mode=[0])
    iterations = inner - cutlass.Int32(residual_forwarding)
    history_buffer = view(history_data, (dofs,))
    solution_buffer = view(assembly_solution, (dofs,))
    residual_buffer = view(workspace_residual, (dofs,))
    # Keep the general 288-thread partitions and both reduction levels.
    # Co-resident partitions communicate through the same CTA.
    # Packed tiles share one block and favor the compact cache-fill path.
    # Cooperative wide solves amortize pre-scaled offsets and rigid row filtering.
    prescaled = cutlass.const_expr(tiles == 0 and precondition_width != 6)
    if cutlass.const_expr(tiles > 0):
        thread = cute.arch.thread_idx()[0] % PARTITION_THREADS
        block = cute.arch.thread_idx()[0] // PARTITION_THREADS
        words = cute.arch.get_dyn_smem(scalar)
        tile_base = LOCAL_WORDS * block
        offsets = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32) + tile_base, cute.make_layout((97,)))
        residuals = cute.make_tensor(words + tile_base + 97, cute.make_layout((288,)))
        scratch = cute.make_tensor(words + tile_base + 385, cute.make_layout((5, 9), stride=(9, 1)))
        output = cute.make_tensor(words + tile_base + 430, cute.make_layout((5,)))
        work = cute.make_tensor(words + LOCAL_WORDS * tiles, cute.make_layout((2, 5, tiles), stride=(5 * tiles, tiles, 1)))
        exchange = cute.make_tensor(words + (LOCAL_WORDS + 16) * tiles, cute.make_layout((PARTITION_THREADS * tiles,)))
        cache_base = PACKED_WORDS * tiles + 10 * block * cache_blocks
    else:
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        offsets = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((97,), order=(0,)))
        residuals = SmemAllocator().allocate_tensor(scalar, cute.make_ordered_layout((288,), order=(0,)))
        scratch = SmemAllocator().allocate_tensor(scalar, cute.make_ordered_layout((5, 9), order=(1, 0)))
        output = SmemAllocator().allocate_tensor(scalar, cute.make_ordered_layout((5,), order=(0,)))
        work = workspace_work
        exchange = workspace_exchange
        cache_base = 512
    terms = cute.make_rmem_tensor(cute.make_layout((5,)), scalar)
    image, action, conditioned = local_arrays(3, (1,), dtype=scalar)
    reduction = ReductionData(
        scratch=scratch,
        work=work,
        output=output,
        generation=cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32),
        block=block,
        blocks=blocks,
        thread=thread,
    )
    if cutlass.Int32(assembly_diagnostic[0, 0]) == 0:
        lo, hi = cutlass.Int32(assembly_bounds[block]), cutlass.Int32(assembly_bounds[block + 1])
        row, extent = lo + thread, hi - lo
        active = row < hi
        cached_entries = cutlass.Int32(assembly_cache_control[0])
        if cutlass.const_expr(tiles > 0):
            cached_entries = min(cache_blocks, cached_entries)
        if thread < 32:
            carry = cutlass.Int32(0)
            for chunk in range(cute.ceil_div(extent // 3, 32)):
                at = chunk * 32 + thread
                vertex = lo // 3 + at
                count = cutlass.Int32(0)
                if at < extent // 3:
                    count = (
                        cutlass.Int32(assembly_rows[4 * vertex + 1])
                        - cutlass.Int32(assembly_rows[4 * vertex])
                    )
                    # Wide solves also skip fixed rigid rows. Use one uniform
                    # diagonal lookup for partitions crossing the soft/body boundary.
                    if cutlass.const_expr(prescaled):
                        diag_col = 3 * vertex - cutlass.Int32(assembly_unit_start[3 * vertex])
                        if (
                            assembly_inverse[3 * vertex, diag_col] == 0
                            and assembly_inverse[3 * vertex + 1, diag_col + 1] == 0
                            and assembly_inverse[3 * vertex + 2, diag_col + 2] == 0
                        ):
                            count = cutlass.Int32(0)
                    elif vertex < solver_soft:
                        if (
                            assembly_inverse[3 * vertex, 0] == 0
                            and assembly_inverse[3 * vertex + 1, 1] == 0
                            and assembly_inverse[3 * vertex + 2, 2] == 0
                        ):
                            count = cutlass.Int32(0)
                total = cutlass.Int32(count)
                for level in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_up(total, 1 << level, mask_and_clamp=0)
                    if thread >= (1 << level):
                        total += other
                if at < extent // 3:
                    offsets[at] = carry + total - count
                carry += cute.arch.shuffle_sync(total, 31)
            if thread == 0:
                offsets[extent // 3] = carry
        cute.arch.sync_threads()
        begin = cutlass.Int32(offsets[thread // 3] if active else 0)
        end = cutlass.Int32(offsets[thread // 3 + 1] if active else 0)
        base = cutlass.Int32(assembly_rows[4 * (row // 3)] if active else 0)
        residual = scalar(0)
        history = scalar(0)
        first = cutlass.Int32(0)
        count = cutlass.Int32(0)
        if active:
            residual, history = scalar(assembly_rhs[row]), scalar(history_buffer[row])
            first = cutlass.Int32(assembly_unit_start[row]) - lo
            count = cutlass.Int32(assembly_unit_size[row])
        row_state = MatrixRowData(
            metadata=assembly_metadata,
            coefficients=assembly_coefficients,
            cached=cute.make_tensor(cute.arch.get_dyn_smem(scalar) + cache_base, cute.make_layout((cache_blocks, 9), stride=(9, 1))),
            columns=cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32) + (cache_base + 9 * cache_blocks) * (scalar.width // 32), cute.make_layout((cache_blocks,))),
            cache_size=cached_entries,
            begin=begin,
            end=end,
            base=base,
            row=row,
            active=active,
            first=first,
            origin=lo,
            count=count,
            inverse=cute.make_rmem_tensor(cute.make_layout((precondition_width,)), scalar),
        )
        for j in cutlass.range_constexpr(precondition_width):
            row_state.inverse[j] = (scalar(assembly_inverse[row, j]) if active else scalar(0))
        r = cutlass.Int32(thread // 32)
        while r < extent // 3:
            cache_first = cutlass.Int32(offsets[r])
            stop = min(cutlass.Int32(offsets[r + 1]), cached_entries)
            address = cutlass.Int32(assembly_rows[4 * (lo // 3 + r)])
            start = cutlass.Int32(cache_first)
            while start < stop:
                j, lane = start + (thread % 32) // 4, thread % 4
                reference = cutlass.Int32(0)
                if lane == 0 and j < stop:
                    reference = cutlass.Int32(assembly_metadata[
                        address + j - cache_first, 1
                    ])
                    scale = 3 if cutlass.const_expr(prescaled) else 1
                    row_state.columns[j] = scale * cutlass.Int32(assembly_metadata[
                        address + j - cache_first, 0
                    ])
                reference = cute.arch.shuffle_sync(reference, 0, mask_and_clamp=0x1c1f)
                if j < stop:
                    if (reference & 2) != 0:
                        if lane < 3:
                            pair = cute.make_rmem_tensor(cute.make_layout((2,)), scalar)
                            for component in cutlass.range_constexpr(2):
                                pair[component] = scalar(assembly_coefficients[
                                    (reference >> 2) + lane * 2 + component
                                ])
                            if lane == 0:
                                (
                                    row_state.cached[j, 0],
                                    row_state.cached[j, 1],
                                    row_state.cached[j, 3],
                                ) = (
                                    pair[0],
                                    pair[1],
                                    pair[1],
                                )
                            elif lane == 1:
                                (
                                    row_state.cached[j, 2],
                                    row_state.cached[j, 6],
                                    row_state.cached[j, 4],
                                ) = (
                                    pair[0],
                                    pair[0],
                                    pair[1],
                                )
                            else:
                                (
                                    row_state.cached[j, 5],
                                    row_state.cached[j, 7],
                                    row_state.cached[j, 8],
                                ) = (
                                    pair[0],
                                    pair[0],
                                    pair[1],
                                )
                    else:
                        for part in cutlass.range_constexpr(3):
                            k = lane + 4 * part
                            if k < 9:
                                at = ((k % 3) * 3 + k // 3 if (reference & 1) != 0 else k)
                                row_state.cached[j, at] = (
                                    coefficient(assembly_coefficients, reference, k, scalar)
                                )
                start += 8
            r += 9
        if active:
            residuals[thread] = residual
        cute.arch.sync_threads()
        free_dof = cutlass.Boolean(False)
        if active:
            if cutlass.const_expr(precondition_width == 9):
                free_dof = assembly_inverse[row, thread - first] > 0
            else:
                free_dof = scalar(row_state.inverse[thread - first]) > 0
        if not free_dof:
            history = scalar(0)
        row_precondition(row_state, residuals, conditioned)
        origz = scalar(conditioned[0])
        row_action(row_state, history_buffer, image, prescaled)
        if not free_dof:
            image[0] = scalar(0)
        terms[0], terms[1], terms[2], terms[3] = (
            history * history,
            history * scalar(image[0]),
            history * residual,
            residual * origz,
        )
        if cutlass.const_expr(factor_slots > 0):
            if active:
                addr = dofs * (3 * factor_width) + row * 3
                hop_values[addr] = residual
                hop_values[addr + 1] = image[0]
                # The history image is invariant through the inner solve.
                hop_values[addr + 2] = image[0]
        reduction.generation[0] = 0
        target = scalar(0)
        norm2 = scalar(0)
        if cutlass.const_expr(record is not None):
            terms[4] = residual * residual
            sums(reduction, 5, terms, tiles > 0)
            target = scalar(scalar(reduction.output[4]) * tolerance2)
        else:
            sums(reduction, 4, terms, tiles > 0)
        h = scalar(reduction.output[1])
        valid = cutlass.Boolean(cute.math.isfinite(scalar(reduction.output[0]))
            and cute.math.isfinite(h)
            and cute.math.isfinite(scalar(reduction.output[2]))
            and (scalar(reduction.output[0]) == 0 or h > 0))
        if (
            (
                not valid
                or not cute.math.isfinite(scalar(reduction.output[3]))
                or scalar(reduction.output[3]) < 0
            )
            and block == 0
            and thread == 0
        ):
            cute.arch.atomic_add(assembly_diagnostic.iterator, 1)
        seed = ratio(scalar(reduction.output[2]), h, valid and scalar(reduction.output[0]) > 0, scalar)
        threshold = (scalar(reduction.output[3]) * 2**-40 if dofs > 3 * solver_soft else scalar(0))
        solution = scalar(seed * history)
        if cutlass.const_expr(hop_index is not None):
            factor = load_factor(row_state, hop_index, hop_values, factor_slots, factor_width)
        residual -= seed * scalar(image[0])
        if cutlass.const_expr(hop_index is not None):
            if factor.enabled:
                apply_factor(row_state, residual, conditioned, workspace_exchange, residual_buffer,
                             hop_index, hop_values, factor, factor_slots, factor_width, seed, scalar(0))
            else:
                native_condition(row_state, residual, residuals, thread, conditioned)
        else:
            native_condition(row_state, residual, residuals, thread, conditioned)
        z = scalar(conditioned[0])
        if active:
            exchange[row] = z
        terms[0], terms[1] = residual * z, scalar(image[0]) * z
        if cutlass.const_expr(record is not None):
            terms[2] = residual * residual
            sums(reduction, 3, terms, tiles > 0)
            norm2 = scalar(reduction.output[2])
        else:
            sums(reduction, 2, terms, tiles > 0)
        rho = scalar((scalar(0) if scalar(reduction.output[0]) <= threshold else scalar(reduction.output[0])))
        if (
            not cute.math.isfinite(scalar(reduction.output[0]))
            or scalar(reduction.output[0]) < 0
            or not cute.math.isfinite(scalar(reduction.output[1]))
            or not valid
        ):
            rho = scalar(0)
        gamma = ratio(scalar(reduction.output[1]), h, valid and h > 0 and rho > 0, scalar)
        direction = scalar(z - gamma * history)
        previous_action = scalar(0)
        beta_image = scalar(0)
        zero_direction = cutlass.Boolean(False)
        iteration = cutlass.Int32(0)
        budget = iterations
        if cutlass.const_expr(record is not None):
            if cute.math.isfinite(norm2) and cute.math.isfinite(target) and norm2 <= target:
                budget = cutlass.Int32(0)
        while iteration < budget:
            iteration += 1
            row_action(row_state, exchange, action, prescaled)
            action[0] = (scalar(0) if zero_direction or not free_dof else scalar(action[0]) + beta_image * previous_action - gamma * scalar(image[0]))
            previous_action = scalar(action[0])
            terms[0] = direction * scalar(action[0])
            if cutlass.const_expr(factor_slots > 0):
                if active:
                    base = dofs * (3 * factor_width) + row * 3
                    hop_values[base] = residual
                    hop_values[base + 1] = action[0]
            # Only the 6-wide mesh entry can have a soft-only system.
            # It has no mixed-system rho floor, so roundoff along history
            # can dominate the residual late in a solve, even with Jacobi.
            if cutlass.const_expr(hop_index is not None or precondition_width == 6):
                terms[1], terms[2] = history * residual, history * scalar(action[0])
                sums(reduction, 3, terms, tiles > 0)
            else:
                sums(reduction, 1, terms, tiles > 0)
            curvature = scalar(reduction.output[0])
            if (
                not cute.math.isfinite(curvature)
                and block == 0
                and thread == 0
            ):
                cute.arch.atomic_add(assembly_diagnostic.iterator, 1)
            alpha = ratio(rho, curvature, rho > 0 and curvature > 0, scalar)
            residual -= alpha * scalar(action[0])
            solution += alpha * direction
            shift = scalar(0)
            if cutlass.const_expr(hop_index is not None or precondition_width == 6):
                reproject = cutlass.Boolean(False)
                if cutlass.const_expr(precondition_width == 6):
                    reproject = dofs == 3 * solver_soft
                if cutlass.const_expr(hop_index is not None):
                    reproject = reproject or factor.enabled
                if reproject:
                    drift = scalar(reduction.output[1]) - alpha * scalar(reduction.output[2])
                    shift = ratio(drift, h, valid and h > 0, scalar)
                    solution += shift * history
                    residual -= shift * scalar(image[0])
            if cutlass.const_expr(hop_index is not None):
                if factor.enabled:
                    apply_factor(row_state, residual, conditioned, workspace_exchange, residual_buffer,
                                 hop_index, hop_values, factor, factor_slots, factor_width, alpha, shift)
                else:
                    native_condition(row_state, residual, residuals, thread, conditioned)
            else:
                native_condition(row_state, residual, residuals, thread, conditioned)
            z = scalar(conditioned[0])
            if active:
                exchange[row] = z
            terms[0], terms[1], terms[2] = (
                residual * z,
                scalar(image[0]) * z,
                scalar(image[0]) * direction,
            )
            if cutlass.const_expr(record is not None):
                terms[3] = residual * residual
                sums(reduction, 4, terms, tiles > 0)
                norm2 = scalar(reduction.output[3])
                if cute.math.isfinite(norm2) and cute.math.isfinite(target) and norm2 <= target:
                    budget = iteration
            else:
                sums(reduction, 3, terms, tiles > 0)
            newrho = (scalar(0) if scalar(reduction.output[0]) <= threshold else scalar(reduction.output[0]))
            beta = ratio(newrho, rho, rho > 0 and curvature > 0, scalar)
            numerator = (scalar(reduction.output[1]) + beta * scalar(reduction.output[2]) if curvature > 0 and valid else scalar(0))
            if (
                not cute.math.isfinite(numerator)
                or not cute.math.isfinite(scalar(reduction.output[0]))
                or scalar(reduction.output[0]) < 0
            ):
                valid = False
            if not valid and block == 0 and thread == 0:
                cute.arch.atomic_add(assembly_diagnostic.iterator, 1)
            gamma = ratio(numerator, h, valid and h > 0 and newrho > 0, scalar)
            direction = z + beta * direction - gamma * history
            if newrho <= 0:
                direction = scalar(0)
            rho, beta_image, zero_direction = newrho, beta, newrho <= 0
        if cutlass.const_expr(record is not None):
            if block == 0 and thread == 0:
                record[0] += 1
                record[1] += iteration
                if iteration < iterations:
                    record[2] += 1
        if active:
            solution_buffer[row] = solution
            history_buffer[row] = (direction * cute.math.rsqrt(rho) if rho > 0 else direction)
            residual_buffer[row] = residual
            if row < 3 * solver_soft:
                soft_result[row // 3, row % 3] = cutlass.Float32(solution)
        if cutlass.const_expr(precondition_width == 12):
            assert assembly_body_basis is not None and assembly_body_direction is not None
            # Body units never straddle a work block. Reuse resident
            # row storage before publishing the physical affine step.
            residuals[thread] = solution
            cute.arch.sync_threads()
            if active and row >= 3 * solver_soft:
                body = (row - 3 * solver_soft) // 12
                component = (row - 3 * solver_soft) % 12
                value = scalar(0.0)
                for j in cutlass.range_constexpr(12):
                    value += (
                        scalar(assembly_body_basis[0, body, component, j])
                        * scalar(residuals[first + j])
                    )
                assembly_body_direction[0, body, component] = value


@variants((6,), (12,), (9,))
@kernel_launcher(_pcg, omit=("tiles", "factor_slots", "factor_width", "hop_index", "hop_values", "record", "tolerance2"))
@cute.jit
def pcg(*args):
    a = pcg.arguments(*args)
    scalar_bytes = a.assembly_rhs.element_type.width // 8
    _pcg(args[0], 0, 0, 0, *args[1:-1], None, None, None, cutlass.Float32(0)).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=512 * scalar_bytes + (9 * scalar_bytes + 4) * a.cache_blocks, cooperative=True, stream=a.stream,
    )


@variants((6,), (12,))
@kernel_launcher(_pcg, omit=("tiles", "factor_slots", "factor_width", "hop_index", "hop_values"))
@cute.jit
def adaptive(*args):
    a = adaptive.arguments(*args)
    scalar_bytes = a.assembly_rhs.element_type.width // 8
    _pcg(args[0], 0, 0, 0, *args[1:-3], None, None, *args[-3:-1]).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=512 * scalar_bytes + (9 * scalar_bytes + 4) * a.cache_blocks, cooperative=True, stream=a.stream,
    )


@variants(*_FACTOR_VARIANTS)
@kernel_launcher(_pcg, omit=("tiles", "record", "tolerance2"))
@cute.jit
def multihop(*args):
    a = multihop.arguments(*args)
    paired = cutlass.const_expr(a.factor_slots == PAIRED_FACTOR_SLOTS)
    _pcg(args[0], 0, *args[1:-1], None, cutlass.Float32(0)).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=2048 + 40 * a.cache_blocks, cooperative=True,
        min_blocks_per_mp=2 if paired else 0,
        preferred_smem_carveout=100 if paired else None, stream=a.stream,
    )


@variants(*_FACTOR_VARIANTS)
@kernel_launcher(_pcg, omit=("tiles",))
@cute.jit
def adaptive_hop(*args):
    a = adaptive_hop.arguments(*args)
    paired = cutlass.const_expr(a.factor_slots == PAIRED_FACTOR_SLOTS)
    _pcg(args[0], 0, *args[1:-1]).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=2048 + 40 * a.cache_blocks, cooperative=True,
        min_blocks_per_mp=2 if paired else 0,
        preferred_smem_carveout=100 if paired else None, stream=a.stream,
    )


# Streaming adaptive solves need a third block per SM on large meshes.
# Bound register use and reserve shared memory for the dynamic BSR cache.
# CuTe cannot infer the carveout from its runtime size. Smaller grids keep
# their higher-register kernels.
@variants((6,), (12,))
@kernel_launcher(_pcg, omit=("tiles", "factor_slots", "factor_width", "hop_index", "hop_values"))
@cute.jit
def adaptive_large(*args):
    a = adaptive_large.arguments(*args)
    _pcg(args[0], 0, 0, 0, *args[1:-3], None, None, *args[-3:-1]).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=2048 + 40 * a.cache_blocks, cooperative=True,
        min_blocks_per_mp=3, preferred_smem_carveout=100, stream=a.stream,
    )


@variants(*((dofs, 0, width) for dofs in (6, 12) for width in (7, 10)))
@kernel_launcher(_pcg, omit=("tiles",))
@cute.jit
def adaptive_hop_large(*args):
    a = adaptive_hop_large.arguments(*args)
    _pcg(args[0], 0, *args[1:-1]).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=2048 + 40 * a.cache_blocks, cooperative=True,
        min_blocks_per_mp=3, preferred_smem_carveout=100, stream=a.stream,
    )


_PACKED_VARIANTS = tuple((width, tiles) for width in (6, 12) for tiles in PACKED_COUNTS)


@variants(*_PACKED_VARIANTS)
@kernel_launcher(_pcg, omit=("factor_slots", "factor_width", "hop_index", "hop_values", "record", "tolerance2"))
@cute.jit
def packed(*args):
    a = packed.arguments(*args)
    _pcg(args[0], args[1], 0, 0, *args[2:-1], None, None, None, cutlass.Float32(0)).launch(
        grid=(1, 1, 1), block=(PARTITION_THREADS * a.tiles, 1, 1),
        smem=a.tiles * (PACKED_WORDS * 4 + 40 * a.cache_blocks), min_blocks_per_mp=1, stream=a.stream,
    )


@variants(*_PACKED_VARIANTS)
@kernel_launcher(_pcg, omit=("factor_slots", "factor_width", "hop_index", "hop_values"))
@cute.jit
def adaptive_packed(*args):
    a = adaptive_packed.arguments(*args)
    _pcg(args[0], args[1], 0, 0, *args[2:-3], None, None, *args[-3:-1]).launch(
        grid=(1, 1, 1), block=(PARTITION_THREADS * a.tiles, 1, 1),
        smem=a.tiles * (PACKED_WORDS * 4 + 40 * a.cache_blocks), min_blocks_per_mp=1, stream=a.stream,
    )


def aot_exports():
    return kernel_exports("solver_pcg", pcg, adaptive, multihop, adaptive_hop, adaptive_large, adaptive_hop_large, packed, adaptive_packed)


def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    if function is packed:
        return (*choices, *aot_arguments(pcg, choices[:1])[1:])
    if function is adaptive_packed:
        return (*choices, *aot_arguments(adaptive, choices[:1])[1:])
    if function is multihop:
        args = aot_arguments(pcg, choices[:1])
        index = cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,))
        values = cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int32(),), (1,))
        return (*choices, *args[1:-1], index, values, args[-1])
    if function in (adaptive, adaptive_hop, adaptive_large, adaptive_hop_large):
        args = aot_arguments(multihop if function in (adaptive_hop, adaptive_hop_large) else pcg, choices)
        counts = cute.runtime.make_fake_tensor(cutlass.Int32, (cute.sym_int32(),), (1,))
        return (*args[:-1], counts, cutlass.Float32(0), args[-1])
    integer_fields = {'assembly_metadata', 'assembly_diagnostic', 'assembly_unit_start', 'assembly_cache_control', 'assembly_unit_size', 'assembly_bounds', 'assembly_rows'}
    ranks = {
        "assembly_bounds": 1,
        "assembly_rhs": 1,
        "history_data": 3,
        "assembly_solution": 3,
        "workspace_residual": 3,
        "workspace_work": 3,
        "assembly_diagnostic": 2,
        "assembly_cache_control": 1,
        "assembly_rows": 1,
        "assembly_unit_start": 1,
        "assembly_unit_size": 1,
        "assembly_metadata": 2,
        "assembly_coefficients": 1,
        "assembly_inverse": 2,
        "workspace_exchange": 1,
        "soft_result": 2,
        "assembly_body_basis": 4,
        "assembly_body_direction": 3,
    }
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[1:]:
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            if choices[0] != 12:
                values.append(None)
                continue
            annotation, = (member for member in members if member is not type(None))
        if annotation is cute.Tensor:
            rank = ranks[name]
            scalar = cutlass.Float64 if choices == (9,) and name not in {"assembly_coefficients", "soft_result"} else cutlass.Float32
            values.append(cute.runtime.make_fake_tensor(
                cutlass.Int32 if name in integer_fields else scalar,
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif annotation in (cutlass.Int32, cutlass.Int64):
            values.append(annotation(0))
        elif annotation is cutlass.Boolean:
            values.append(cutlass.Boolean(False))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            raise TypeError(f"Unknown PCG native argument {name}")
    return tuple(values)
