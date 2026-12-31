"""Numerical scalar operations used by the sparse PCG variants."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Int32
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    SMemProducer,
    SMemReadView,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.common import grid_sync
from enjade.backend.views.common import local_arrays
from enjade.solver.pcg.sparse_solver.components import (
    CoefficientReader,
    CooperativeReduction,
    FactorRow,
    MatrixRow,
    PackedReduction,
    SparseState,
)
from enjade.solver.pcg.sparse_solver.spec import (
    LOCAL_WORDS,
    PACKED_WORDS,
    PARTITION_THREADS,
)
from enjade.solver.pcg.sparse_solver.workspace import (
    PcgFloatWorkspace,
    PcgIndexWorkspace,
)


@common_kernel
@cute.jit
def ratio(
    numerator: float | Float,
    denominator: float | Float,
    valid: bool | Boolean,
    scalar: Constexpr[type[Float]],
) -> float | Float:
    """Preserve full-precision division and warp broadcast where selected."""
    quotient = scalar(0)
    if cutlass.const_expr(scalar == cutlass.Float64):
        if cute.arch.lane_idx() == 0 and valid:
            quotient = numerator / denominator
        quotient = cute.arch.shuffle_sync(quotient, 0)
    else:
        quotient = numerator / denominator if valid else scalar(0)
    return quotient


@common_kernel
@cute.jit
def load_factor(
    state: MatrixRow,
    index: GMemRead[I32],
    values: GMemReadWrite[F32],
    cache: Constexpr[int],
    width: Constexpr[int],
) -> FactorRow:
    slots = cutlass.const_expr(cache if cache else 1)
    columns = cute.make_rmem_tensor(cute.make_layout((slots,)), cutlass.Int32)
    weights = cute.make_rmem_tensor(cute.make_layout((3 * slots,)), cutlass.Float32)
    enabled = cutlass.Boolean(index.load(0) == 0)
    base = 1 + (66 + width) * (state.row // 3)
    axis = state.row % 3
    nf = cutlass.Int32(0)
    nr = cutlass.Int32(0)
    if enabled and state.active:
        nf = cutlass.Int32(index.load(base))
        nr = cutlass.Int32(index.load(base + 1))
    for j in cutlass.range_constexpr(cache):
        columns[j] = 0
        for k in cutlass.range_constexpr(3):
            weights[3 * j + k] = cutlass.Float32(0)
        if cutlass.const_expr(j < width):
            if j < nf:
                columns[j] = 3 * index.load(base + 2 + j)
                offset = (state.row // 3 * width + j) * 9 + axis * 3
                for k in cutlass.range_constexpr(3):
                    weights[3 * j + k] = values.load(offset + k)
        elif j - width < nr:
            entry = index.load(base + 2 + j)
            columns[j] = 3 * (entry // width)
            for k in cutlass.range_constexpr(3):
                weights[3 * j + k] = values.load(9 * entry + 3 * k + axis)
    return FactorRow(state.spec, columns, weights, nf, nr, enabled)


@common_kernel
@cute.jit
def apply_factor(
    state: MatrixRow,
    residual: Float32,
    result: CuteTensorLike,
    exchange: GMemReadWrite[F32],
    scratch: GMemReadWrite[F32],
    index: GMemRead[I32],
    values: GMemReadWrite[F32],
    factor: FactorRow,
    cache: Constexpr[int],
    width: Constexpr[int],
    alpha: float | Float,
    shift: float | Float,
    exchange_count: Int32,
) -> None:
    prefix = cutlass.const_expr(cache - width if cache else 0)
    if cutlass.const_expr(cache == 0):
        if state.active:
            exchange.store(residual, state.row)
        grid_sync()
    if state.active:
        value = cutlass.Float32(0)
        if cutlass.const_expr(cache > 0):
            for j in cutlass.range_constexpr(width):
                for k in cutlass.range_constexpr(3):
                    addr = exchange_count * (3 * width) + 3 * (factor.columns[j] + k)
                    peer = values.load(addr) - alpha * values.load(addr + 1)
                    peer -= shift * values.load(addr + 2)
                    value += factor.weights[3 * j + k] * peer
        else:
            for j in cutlass.range(factor.forward_count):
                column = index.load(1 + (66 + width) * (state.row // 3) + 2 + j)
                offset = (state.row // 3 * width + j) * 9 + state.row % 3 * 3
                for k in cutlass.range_constexpr(3):
                    value += values.load(offset + k) * exchange.load(3 * column + k)
        scratch.store(value, state.row)
    grid_sync()
    if state.active:
        value = cutlass.Float32(0)
        for j in cutlass.range_constexpr(width, width + prefix):
            for k in cutlass.range_constexpr(3):
                value += factor.weights[3 * j + k] * scratch.load(factor.columns[j] + k)
        for j in cutlass.range(prefix, factor.reverse_count):
            entry = index.load(1 + (66 + width) * (state.row // 3) + 2 + width + j)
            for k in cutlass.range_constexpr(3):
                value += values.load(9 * entry + 3 * k + state.row % 3) * scratch.load(
                    3 * (entry // width) + k
                )
        result[0] = value


@common_kernel
@cute.jit
def fill_offsets(
    rows: GMemRead[I32],
    unit_start: GMemRead[I32],
    inverse: GMemRead[F32],
    offsets: SMemProducer[I32],
    lo: Int32,
    extent: Int32,
    thread: Int32,
    solver_soft: Int32,
    prescaled: Constexpr[bool],
) -> None:
    """Compute a partition's cached-entry prefix in the original warp order."""
    if thread < 32:
        carry = cutlass.Int32(0)
        for chunk in cutlass.range(cute.ceil_div(extent // 3, 32)):
            at = chunk * 32 + thread
            vertex = lo // 3 + at
            count = cutlass.Int32(0)
            if at < extent // 3:
                count = cutlass.Int32(rows.load(4 * vertex + 1)) - cutlass.Int32(
                    rows.load(4 * vertex)
                )
                if cutlass.const_expr(prescaled):
                    diag_col = 3 * vertex - cutlass.Int32(unit_start.load(3 * vertex))
                    if (
                        inverse.load((3 * vertex, diag_col)) == 0
                        and inverse.load((3 * vertex + 1, diag_col + 1)) == 0
                        and inverse.load((3 * vertex + 2, diag_col + 2)) == 0
                    ):
                        count = cutlass.Int32(0)
                elif vertex < solver_soft:
                    inactive = (
                        inverse.load((3 * vertex, 0)) == 0
                        and inverse.load((3 * vertex + 1, 1)) == 0
                        and inverse.load((3 * vertex + 2, 2)) == 0
                    )
                    if inactive:
                        count = cutlass.Int32(0)
            total = cutlass.Int32(count)
            for level in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_up(total, 1 << level, mask_and_clamp=0)
                if thread >= 1 << level:
                    total += other
            if at < extent // 3:
                offsets.store(carry + total - count, at)
            carry += cute.arch.shuffle_sync(total, 31)
        if thread == 0:
            offsets.store(carry, extent // 3)


@common_kernel
@cute.jit
def fill_cache(
    rows: GMemRead[I32],
    metadata: GMemRead[I32],
    coefficients: GMemRead[F32],
    reader: CoefficientReader,
    offsets: SMemReadView[I32],
    cached: SMemProducer[F32],
    columns: SMemProducer[I32],
    lo: Int32,
    extent: Int32,
    thread: Int32,
    cached_entries: Int32,
    prescaled: Constexpr[bool],
) -> None:
    """Load each partition's matrix prefix without changing accumulation order."""
    r = cutlass.Int32(thread // 32)
    while r < extent // 3:
        cache_first = cutlass.Int32(offsets.load(r))
        stop = min(cutlass.Int32(offsets.load(r + 1)), cached_entries)
        address = cutlass.Int32(rows.load(4 * (lo // 3 + r)))
        start = cutlass.Int32(cache_first)
        while start < stop:
            j, lane = start + thread % 32 // 4, thread % 4
            reference = cutlass.Int32(0)
            if lane == 0 and j < stop:
                reference = cutlass.Int32(metadata.load((address + j - cache_first, 1)))
                scale = 3 if cutlass.const_expr(prescaled) else 1
                columns.store(
                    scale
                    * cutlass.Int32(metadata.load((address + j - cache_first, 0))),
                    j,
                )
            reference = cute.arch.shuffle_sync(reference, 0, mask_and_clamp=0x1C1F)
            if j < stop:
                if reference & 2 != 0:
                    if lane < 3:
                        pair = cute.make_rmem_tensor(
                            cute.make_layout((2,)), cutlass.Float32
                        )
                        for component in cutlass.range_constexpr(2):
                            pair[component] = cutlass.Float32(
                                coefficients.load(
                                    (reference >> 2) + lane * 2 + component
                                )
                            )
                        if lane == 0:
                            cached.store(pair[0], (j, 0))
                            cached.store(pair[1], (j, 1))
                            cached.store(pair[1], (j, 3))
                        elif lane == 1:
                            cached.store(pair[0], (j, 2))
                            cached.store(pair[0], (j, 6))
                            cached.store(pair[1], (j, 4))
                        else:
                            cached.store(pair[0], (j, 5))
                            cached.store(pair[0], (j, 7))
                            cached.store(pair[1], (j, 8))
                else:
                    for part in cutlass.range_constexpr(3):
                        k = lane + 4 * part
                        if k < 9:
                            at = (k % 3) * 3 + k // 3 if reference & 1 != 0 else k
                            cached.store(
                                reader.read(reference, k, cutlass.Float32), (j, at)
                            )
            start += 8
        r += 9


@common_kernel
@cute.jit
def solve_cooperative(
    a: SparseState,
    precondition_width: Constexpr[int],
    factor_slots: Constexpr[int],
    factor_width: Constexpr[int],
    adaptive: Constexpr[bool],
    hop: Constexpr[bool],
) -> None:
    scalar = cutlass.Float32
    blocks = a.blocks
    dofs = a.dofs
    solver_soft = a.solver_soft
    cache_blocks = a.cache_blocks
    tolerance2 = a.tolerance2
    iterations = a.inner - cutlass.Int32(a.residual_forwarding)
    block = cutlass.Int32(cute.arch.block_idx()[0])
    thread = cutlass.Int32(cute.arch.thread_idx()[0])
    offsets = cutlass.utils.SmemAllocator().allocate_tensor(
        cutlass.Int32, cute.make_ordered_layout((97,), order=(0,)), 4
    )
    residuals = cutlass.utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_ordered_layout((288,), order=(0,)), 4
    )
    scratch = cutlass.utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_ordered_layout((5, 9), order=(1, 0)), 4
    )
    output = cutlass.utils.SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_ordered_layout((5,), order=(0,)), 4
    )
    cache_base = 512
    reduction = CooperativeReduction(a.spec, scratch, output, a.workspace_work)
    prescaled = cutlass.const_expr(precondition_width != 6)
    terms = cute.make_rmem_tensor(cute.make_layout((5,)), scalar)
    reduced = cute.make_rmem_tensor(cute.make_layout((5,)), scalar)
    generation = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    image, action, conditioned = local_arrays(3, (1,), dtype=scalar)
    if cutlass.Int32(a.assembly_diagnostic.load((0, 0))) == 0:
        lo, hi = (
            cutlass.Int32(a.assembly_bounds.load(block)),
            cutlass.Int32(a.assembly_bounds.load(block + 1)),
        )
        row, extent = lo + thread, hi - lo
        active = row < hi
        cached_entries = cutlass.Int32(a.assembly_cache_control.load(0))
        cache = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Float32) + cache_base,
            cute.make_layout((cache_blocks, 9), stride=(9, 1)),
        )
        columns = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Int32) + cache_base + 9 * cache_blocks,
            cute.make_layout((cache_blocks,)),
        )
        reader = CoefficientReader(a.spec, a.assembly_coefficients, a.coefficient_ptr)
        with (
            PcgIndexWorkspace(a.spec, offsets) as offsets_ws,
            PcgFloatWorkspace(a.spec, cache) as cache_ws,
            PcgIndexWorkspace(a.spec, columns) as columns_ws,
        ):
            with offsets_ws.produce_stage() as dst:
                fill_offsets(
                    a.assembly_rows,
                    a.assembly_unit_start,
                    a.assembly_inverse,
                    dst,
                    lo,
                    extent,
                    thread,
                    solver_soft,
                    prescaled,
                )
            cute.arch.sync_threads()
            with offsets_ws.consume_stage() as off:
                offsets_view = off.as_read_view()
                begin = cutlass.Int32(offsets_view.load(thread // 3) if active else 0)
                end = cutlass.Int32(offsets_view.load(thread // 3 + 1) if active else 0)
                base = cutlass.Int32(
                    a.assembly_rows.load(4 * (row // 3)) if active else 0
                )
                residual = scalar(0)
                history = scalar(0)
                first = cutlass.Int32(0)
                count = cutlass.Int32(0)
                if active:
                    residual, history = (
                        scalar(a.assembly_rhs.load(row)),
                        scalar(a.history_data.load(row)),
                    )
                    first = cutlass.Int32(a.assembly_unit_start.load(row)) - lo
                    count = cutlass.Int32(a.assembly_unit_size.load(row))
                inverse_row = cute.make_rmem_tensor(
                    cute.make_layout((precondition_width,)), scalar
                )
                for j in cutlass.range_constexpr(precondition_width):
                    inverse_row[j] = (
                        scalar(a.assembly_inverse.load((row, j)))
                        if active
                        else scalar(0)
                    )
                with (
                    cache_ws.produce_stage() as cache_dst,
                    columns_ws.produce_stage() as columns_dst,
                ):
                    fill_cache(
                        a.assembly_rows,
                        a.assembly_metadata,
                        a.assembly_coefficients,
                        reader,
                        offsets_view,
                        cache_dst,
                        columns_dst,
                        lo,
                        extent,
                        thread,
                        cached_entries,
                        prescaled,
                    )
            with (
                cache_ws.consume_stage() as cache_src,
                columns_ws.consume_stage() as columns_src,
            ):
                row_state = MatrixRow(
                    a.spec,
                    a.assembly_metadata,
                    reader,
                    cache_src.as_read_view(),
                    columns_src.as_read_view(),
                    inverse_row,
                    cached_entries,
                    begin,
                    end,
                    base,
                    row,
                    active,
                    first,
                    lo,
                    count,
                )
                factor: FactorRow | None = None
                free_dof = cutlass.Boolean(False)
                if active:
                    free_dof = scalar(row_state.inverse[thread - first]) > 0
                if not free_dof:
                    history = scalar(0)
                row_state.condition(residual, conditioned, residuals, thread)
                origz = scalar(conditioned[0])
                row_state.action_history(a.history_data, image, prescaled, scalar)
                if not free_dof:
                    image[0] = scalar(0)
                terms[0], terms[1], terms[2], terms[3] = (
                    history * history,
                    history * scalar(image[0]),
                    history * residual,
                    residual * origz,
                )
                if cutlass.const_expr(factor_slots > 0):
                    assert a.hop_values is not None
                    active_active = active
                    if active_active:
                        addr = dofs * (3 * factor_width) + row * 3
                        a.hop_values.store(residual, addr)
                        a.hop_values.store(image[0], addr + 1)
                        a.hop_values.store(image[0], addr + 2)
                generation[0] = 0
                target = scalar(0)
                norm2 = scalar(0)
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    terms[4] = residual * residual
                    reduction.reduce(
                        5, terms, reduced, generation, block, blocks, thread
                    )
                    target = scalar(scalar(reduced[4]) * tolerance2)
                else:
                    reduction.reduce(
                        4, terms, reduced, generation, block, blocks, thread
                    )
                h = scalar(reduced[1])
                valid = cutlass.Boolean(
                    cute.math.isfinite(scalar(reduced[0]))
                    and cute.math.isfinite(h)
                    and cute.math.isfinite(scalar(reduced[2]))
                    and (scalar(reduced[0]) == 0 or h > 0)
                )
                if (
                    (
                        not valid
                        or not cute.math.isfinite(scalar(reduced[3]))
                        or scalar(reduced[3]) < 0
                    )
                    and block == 0
                    and (thread == 0)
                ):
                    a.flag_error()
                seed = ratio(
                    scalar(reduced[2]), h, valid and scalar(reduced[0]) > 0, scalar
                )
                threshold = (
                    scalar(reduced[3]) * 2 ** (-40)
                    if dofs > 3 * solver_soft
                    else scalar(0)
                )
                solution = scalar(seed * history)
                if cutlass.const_expr(hop):
                    assert a.hop_index is not None and a.hop_values is not None
                    factor = load_factor(
                        row_state, a.hop_index, a.hop_values, factor_slots, factor_width
                    )
                residual -= seed * scalar(image[0])
                if cutlass.const_expr(hop):
                    assert a.hop_index is not None and a.hop_values is not None
                    assert factor is not None
                    if factor.enabled:
                        apply_factor(
                            row_state,
                            residual,
                            conditioned,
                            a.workspace_exchange,
                            a.workspace_residual,
                            a.hop_index,
                            a.hop_values,
                            factor,
                            factor_slots,
                            factor_width,
                            seed,
                            scalar(0),
                            a.exchange_count,
                        )
                    else:
                        row_state.condition(residual, conditioned, residuals, thread)
                else:
                    row_state.condition(residual, conditioned, residuals, thread)
                z = scalar(conditioned[0])
                if active:
                    a.workspace_exchange.store(z, row)
                terms[0], terms[1] = (residual * z, scalar(image[0]) * z)
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    terms[2] = residual * residual
                    reduction.reduce(
                        3, terms, reduced, generation, block, blocks, thread
                    )
                    norm2 = scalar(reduced[2])
                else:
                    reduction.reduce(
                        2, terms, reduced, generation, block, blocks, thread
                    )
                rho = scalar(
                    scalar(0) if scalar(reduced[0]) <= threshold else scalar(reduced[0])
                )
                if (
                    not cute.math.isfinite(scalar(reduced[0]))
                    or scalar(reduced[0]) < 0
                    or (not cute.math.isfinite(scalar(reduced[1])))
                    or (not valid)
                ):
                    rho = scalar(0)
                gamma = ratio(
                    scalar(reduced[1]), h, valid and h > 0 and (rho > 0), scalar
                )
                direction = scalar(z - gamma * history)
                previous_action = scalar(0)
                beta_image = scalar(0)
                zero_direction = cutlass.Boolean(False)
                iteration = cutlass.Int32(0)
                budget = iterations
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    norm2_active = (
                        cute.math.isfinite(norm2)
                        and cute.math.isfinite(target)
                        and (norm2 <= target)
                    )
                    if norm2_active:
                        budget = cutlass.Int32(0)
                while iteration < budget:
                    iteration += 1
                    row_state.action_exchange(
                        a.workspace_exchange, action, prescaled, scalar
                    )
                    action[0] = (
                        scalar(0)
                        if zero_direction or not free_dof
                        else scalar(action[0])
                        + beta_image * previous_action
                        - gamma * scalar(image[0])
                    )
                    previous_action = scalar(action[0])
                    terms[0] = direction * scalar(action[0])
                    if cutlass.const_expr(factor_slots > 0):
                        assert a.hop_values is not None
                        active_active = active
                        if active_active:
                            base = dofs * (3 * factor_width) + row * 3
                            a.hop_values.store(residual, base)
                            a.hop_values.store(action[0], base + 1)
                    if cutlass.const_expr(hop or precondition_width == 6):
                        terms[1], terms[2] = (
                            history * residual,
                            history * scalar(action[0]),
                        )
                        reduction.reduce(
                            3, terms, reduced, generation, block, blocks, thread
                        )
                    else:
                        reduction.reduce(
                            1, terms, reduced, generation, block, blocks, thread
                        )
                    curvature = scalar(reduced[0])
                    if (
                        not cute.math.isfinite(curvature)
                        and block == 0
                        and (thread == 0)
                    ):
                        a.flag_error()
                    alpha = ratio(rho, curvature, rho > 0 and curvature > 0, scalar)
                    residual -= alpha * scalar(action[0])
                    solution += alpha * direction
                    shift = scalar(0)
                    if cutlass.const_expr(hop or precondition_width == 6):
                        reproject = cutlass.Boolean(False)
                        if cutlass.const_expr(precondition_width == 6):
                            reproject = dofs == 3 * solver_soft
                        if cutlass.const_expr(hop):
                            assert a.hop_index is not None and a.hop_values is not None
                            assert factor is not None
                            reproject = reproject or factor.enabled
                        if reproject:
                            drift = scalar(reduced[1]) - alpha * scalar(reduced[2])
                            shift = ratio(drift, h, valid and h > 0, scalar)
                            solution += shift * history
                            residual -= shift * scalar(image[0])
                    if cutlass.const_expr(hop):
                        assert a.hop_index is not None and a.hop_values is not None
                        assert factor is not None
                        if factor.enabled:
                            apply_factor(
                                row_state,
                                residual,
                                conditioned,
                                a.workspace_exchange,
                                a.workspace_residual,
                                a.hop_index,
                                a.hop_values,
                                factor,
                                factor_slots,
                                factor_width,
                                alpha,
                                shift,
                                a.exchange_count,
                            )
                        else:
                            row_state.condition(
                                residual, conditioned, residuals, thread
                            )
                    else:
                        row_state.condition(residual, conditioned, residuals, thread)
                    z = scalar(conditioned[0])
                    if active:
                        a.workspace_exchange.store(z, row)
                    terms[0], terms[1], terms[2] = (
                        residual * z,
                        scalar(image[0]) * z,
                        scalar(image[0]) * direction,
                    )
                    if cutlass.const_expr(adaptive):
                        assert a.record is not None
                        terms[3] = residual * residual
                        reduction.reduce(
                            4, terms, reduced, generation, block, blocks, thread
                        )
                        norm2 = scalar(reduced[3])
                        if (
                            cute.math.isfinite(norm2)
                            and cute.math.isfinite(target)
                            and (norm2 <= target)
                        ):
                            budget = iteration
                    else:
                        reduction.reduce(
                            3, terms, reduced, generation, block, blocks, thread
                        )
                    newrho = (
                        scalar(0)
                        if scalar(reduced[0]) <= threshold
                        else scalar(reduced[0])
                    )
                    beta = ratio(newrho, rho, rho > 0 and curvature > 0, scalar)
                    numerator = (
                        scalar(reduced[1]) + beta * scalar(reduced[2])
                        if curvature > 0 and valid
                        else scalar(0)
                    )
                    if (
                        not cute.math.isfinite(numerator)
                        or not cute.math.isfinite(scalar(reduced[0]))
                        or scalar(reduced[0]) < 0
                    ):
                        valid = False
                    if not valid and block == 0 and (thread == 0):
                        a.flag_error()
                    gamma = ratio(
                        numerator, h, valid and h > 0 and (newrho > 0), scalar
                    )
                    direction = z + beta * direction - gamma * history
                    if newrho <= 0:
                        direction = scalar(0)
                    rho, beta_image, zero_direction = (newrho, beta, newrho <= 0)
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    block_active = block == 0 and thread == 0
                    if block_active:
                        a.record.store(a.record.load(0) + 1, 0)
                        a.record.store(a.record.load(1) + iteration, 1)
                        if iteration < iterations:
                            a.record.store(a.record.load(2) + 1, 2)
                if active:
                    a.assembly_solution.store(solution, row)
                    a.history_data.store(
                        direction * cute.math.rsqrt(rho) if rho > 0 else direction, row
                    )
                    a.workspace_residual.store(residual, row)
                    if row < 3 * solver_soft:
                        a.soft_result.store(
                            cutlass.Float32(solution), (row // 3, row % 3)
                        )
                if cutlass.const_expr(precondition_width == 12):
                    assert (
                        a.assembly_body_basis is not None
                        and a.assembly_body_direction is not None
                    )
                    row_state.publish_body(
                        solution,
                        thread,
                        solver_soft,
                        a.assembly_body_basis,
                        a.assembly_body_direction,
                        residuals,
                        scalar,
                    )


@common_kernel
@cute.jit
def solve_packed(
    a: SparseState,
    precondition_width: Constexpr[int],
    factor_slots: Constexpr[int],
    factor_width: Constexpr[int],
    adaptive: Constexpr[bool],
    hop: Constexpr[bool],
    tiles: Constexpr[int],
) -> None:
    scalar = cutlass.Float32
    blocks = a.blocks
    dofs = a.dofs
    solver_soft = a.solver_soft
    cache_blocks = a.cache_blocks
    tolerance2 = a.tolerance2
    iterations = a.inner - cutlass.Int32(a.residual_forwarding)
    thread = cutlass.Int32(cute.arch.thread_idx()[0] % PARTITION_THREADS)
    block = cutlass.Int32(cute.arch.thread_idx()[0] // PARTITION_THREADS)
    words = cute.arch.get_dyn_smem(cutlass.Float32)
    tile_base = LOCAL_WORDS * block
    offsets = cute.make_tensor(
        cute.arch.get_dyn_smem(cutlass.Int32) + tile_base, cute.make_layout((97,))
    )
    residuals = cute.make_tensor(words + tile_base + 97, cute.make_layout((288,)))
    scratch = cute.make_tensor(
        words + tile_base + 385, cute.make_layout((5, 9), stride=(9, 1))
    )
    output = cute.make_tensor(words + tile_base + 430, cute.make_layout((5,)))
    work = cute.make_tensor(
        words + LOCAL_WORDS * tiles,
        cute.make_layout((2, 5, tiles), stride=(5 * tiles, tiles, 1)),
    )
    exchange = cute.make_tensor(
        words + (LOCAL_WORDS + 16) * tiles,
        cute.make_layout((PARTITION_THREADS * tiles,)),
    )
    cache_base = PACKED_WORDS * tiles + 10 * block * cache_blocks
    reduction = PackedReduction(a.spec, scratch, output, work)
    prescaled = cutlass.const_expr(False)
    terms = cute.make_rmem_tensor(cute.make_layout((5,)), scalar)
    reduced = cute.make_rmem_tensor(cute.make_layout((5,)), scalar)
    generation = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    image, action, conditioned = local_arrays(3, (1,), dtype=scalar)
    if cutlass.Int32(a.assembly_diagnostic.load((0, 0))) == 0:
        lo, hi = (
            cutlass.Int32(a.assembly_bounds.load(block)),
            cutlass.Int32(a.assembly_bounds.load(block + 1)),
        )
        row, extent = lo + thread, hi - lo
        active = row < hi
        cached_entries = cutlass.Int32(a.assembly_cache_control.load(0))
        cached_entries = min(cache_blocks, cached_entries)
        cache = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Float32) + cache_base,
            cute.make_layout((cache_blocks, 9), stride=(9, 1)),
        )
        columns = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Int32) + cache_base + 9 * cache_blocks,
            cute.make_layout((cache_blocks,)),
        )
        reader = CoefficientReader(a.spec, a.assembly_coefficients, a.coefficient_ptr)
        with (
            PcgIndexWorkspace(a.spec, offsets) as offsets_ws,
            PcgFloatWorkspace(a.spec, cache) as cache_ws,
            PcgIndexWorkspace(a.spec, columns) as columns_ws,
        ):
            with offsets_ws.produce_stage() as dst:
                fill_offsets(
                    a.assembly_rows,
                    a.assembly_unit_start,
                    a.assembly_inverse,
                    dst,
                    lo,
                    extent,
                    thread,
                    solver_soft,
                    prescaled,
                )
            cute.arch.sync_threads()
            with offsets_ws.consume_stage() as off:
                offsets_view = off.as_read_view()
                begin = cutlass.Int32(offsets_view.load(thread // 3) if active else 0)
                end = cutlass.Int32(offsets_view.load(thread // 3 + 1) if active else 0)
                base = cutlass.Int32(
                    a.assembly_rows.load(4 * (row // 3)) if active else 0
                )
                residual = scalar(0)
                history = scalar(0)
                first = cutlass.Int32(0)
                count = cutlass.Int32(0)
                if active:
                    residual, history = (
                        scalar(a.assembly_rhs.load(row)),
                        scalar(a.history_data.load(row)),
                    )
                    first = cutlass.Int32(a.assembly_unit_start.load(row)) - lo
                    count = cutlass.Int32(a.assembly_unit_size.load(row))
                inverse_row = cute.make_rmem_tensor(
                    cute.make_layout((precondition_width,)), scalar
                )
                for j in cutlass.range_constexpr(precondition_width):
                    inverse_row[j] = (
                        scalar(a.assembly_inverse.load((row, j)))
                        if active
                        else scalar(0)
                    )
                with (
                    cache_ws.produce_stage() as cache_dst,
                    columns_ws.produce_stage() as columns_dst,
                ):
                    fill_cache(
                        a.assembly_rows,
                        a.assembly_metadata,
                        a.assembly_coefficients,
                        reader,
                        offsets_view,
                        cache_dst,
                        columns_dst,
                        lo,
                        extent,
                        thread,
                        cached_entries,
                        prescaled,
                    )
            with (
                cache_ws.consume_stage() as cache_src,
                columns_ws.consume_stage() as columns_src,
            ):
                row_state = MatrixRow(
                    a.spec,
                    a.assembly_metadata,
                    reader,
                    cache_src.as_read_view(),
                    columns_src.as_read_view(),
                    inverse_row,
                    cached_entries,
                    begin,
                    end,
                    base,
                    row,
                    active,
                    first,
                    lo,
                    count,
                )
                factor: FactorRow | None = None
                free_dof = cutlass.Boolean(False)
                if active:
                    free_dof = scalar(row_state.inverse[thread - first]) > 0
                if not free_dof:
                    history = scalar(0)
                row_state.condition(residual, conditioned, residuals, thread)
                origz = scalar(conditioned[0])
                row_state.action_history(a.history_data, image, prescaled, scalar)
                if not free_dof:
                    image[0] = scalar(0)
                terms[0], terms[1], terms[2], terms[3] = (
                    history * history,
                    history * scalar(image[0]),
                    history * residual,
                    residual * origz,
                )
                if cutlass.const_expr(factor_slots > 0):
                    assert a.hop_values is not None
                    active_active = active
                    if active_active:
                        addr = dofs * (3 * factor_width) + row * 3
                        a.hop_values.store(residual, addr)
                        a.hop_values.store(image[0], addr + 1)
                        a.hop_values.store(image[0], addr + 2)
                generation[0] = 0
                target = scalar(0)
                norm2 = scalar(0)
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    terms[4] = residual * residual
                    reduction.reduce(
                        5, terms, reduced, generation, block, blocks, thread
                    )
                    target = scalar(scalar(reduced[4]) * tolerance2)
                else:
                    reduction.reduce(
                        4, terms, reduced, generation, block, blocks, thread
                    )
                h = scalar(reduced[1])
                valid = cutlass.Boolean(
                    cute.math.isfinite(scalar(reduced[0]))
                    and cute.math.isfinite(h)
                    and cute.math.isfinite(scalar(reduced[2]))
                    and (scalar(reduced[0]) == 0 or h > 0)
                )
                if (
                    (
                        not valid
                        or not cute.math.isfinite(scalar(reduced[3]))
                        or scalar(reduced[3]) < 0
                    )
                    and block == 0
                    and (thread == 0)
                ):
                    a.flag_error()
                seed = ratio(
                    scalar(reduced[2]), h, valid and scalar(reduced[0]) > 0, scalar
                )
                threshold = (
                    scalar(reduced[3]) * 2 ** (-40)
                    if dofs > 3 * solver_soft
                    else scalar(0)
                )
                solution = scalar(seed * history)
                if cutlass.const_expr(hop):
                    assert a.hop_index is not None and a.hop_values is not None
                    factor = load_factor(
                        row_state, a.hop_index, a.hop_values, factor_slots, factor_width
                    )
                residual -= seed * scalar(image[0])
                if cutlass.const_expr(hop):
                    assert a.hop_index is not None and a.hop_values is not None
                    assert factor is not None
                    if factor.enabled:
                        apply_factor(
                            row_state,
                            residual,
                            conditioned,
                            a.workspace_exchange,
                            a.workspace_residual,
                            a.hop_index,
                            a.hop_values,
                            factor,
                            factor_slots,
                            factor_width,
                            seed,
                            scalar(0),
                            a.exchange_count,
                        )
                    else:
                        row_state.condition(residual, conditioned, residuals, thread)
                else:
                    row_state.condition(residual, conditioned, residuals, thread)
                z = scalar(conditioned[0])
                terms[0], terms[1] = (residual * z, scalar(image[0]) * z)
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    terms[2] = residual * residual
                    reduction.reduce_and_action(
                        3,
                        terms,
                        reduced,
                        generation,
                        block,
                        blocks,
                        thread,
                        exchange,
                        row_state,
                        z,
                        action,
                        prescaled,
                        cutlass.Int32(0),
                        iterations,
                        True,
                        2,
                        target,
                    )
                    norm2 = scalar(reduced[2])
                else:
                    reduction.reduce_and_action(
                        2,
                        terms,
                        reduced,
                        generation,
                        block,
                        blocks,
                        thread,
                        exchange,
                        row_state,
                        z,
                        action,
                        prescaled,
                        cutlass.Int32(0),
                        iterations,
                        False,
                        0,
                        target,
                    )
                rho = scalar(
                    scalar(0) if scalar(reduced[0]) <= threshold else scalar(reduced[0])
                )
                if (
                    not cute.math.isfinite(scalar(reduced[0]))
                    or scalar(reduced[0]) < 0
                    or (not cute.math.isfinite(scalar(reduced[1])))
                    or (not valid)
                ):
                    rho = scalar(0)
                gamma = ratio(
                    scalar(reduced[1]), h, valid and h > 0 and (rho > 0), scalar
                )
                direction = scalar(z - gamma * history)
                previous_action = scalar(0)
                beta_image = scalar(0)
                zero_direction = cutlass.Boolean(False)
                iteration = cutlass.Int32(0)
                budget = iterations
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    norm2_active = (
                        cute.math.isfinite(norm2)
                        and cute.math.isfinite(target)
                        and (norm2 <= target)
                    )
                    if norm2_active:
                        budget = cutlass.Int32(0)
                while iteration < budget:
                    iteration += 1
                    action[0] = (
                        scalar(0)
                        if zero_direction or not free_dof
                        else scalar(action[0])
                        + beta_image * previous_action
                        - gamma * scalar(image[0])
                    )
                    previous_action = scalar(action[0])
                    terms[0] = direction * scalar(action[0])
                    if cutlass.const_expr(factor_slots > 0):
                        assert a.hop_values is not None
                        active_active = active
                        if active_active:
                            base = dofs * (3 * factor_width) + row * 3
                            a.hop_values.store(residual, base)
                            a.hop_values.store(action[0], base + 1)
                    if cutlass.const_expr(hop or precondition_width == 6):
                        terms[1], terms[2] = (
                            history * residual,
                            history * scalar(action[0]),
                        )
                        reduction.reduce(
                            3, terms, reduced, generation, block, blocks, thread
                        )
                    else:
                        reduction.reduce(
                            1, terms, reduced, generation, block, blocks, thread
                        )
                    curvature = scalar(reduced[0])
                    if (
                        not cute.math.isfinite(curvature)
                        and block == 0
                        and (thread == 0)
                    ):
                        a.flag_error()
                    alpha = ratio(rho, curvature, rho > 0 and curvature > 0, scalar)
                    residual -= alpha * scalar(action[0])
                    solution += alpha * direction
                    shift = scalar(0)
                    if cutlass.const_expr(hop or precondition_width == 6):
                        reproject = cutlass.Boolean(False)
                        if cutlass.const_expr(precondition_width == 6):
                            reproject = dofs == 3 * solver_soft
                        if cutlass.const_expr(hop):
                            assert a.hop_index is not None and a.hop_values is not None
                            assert factor is not None
                            reproject = reproject or factor.enabled
                        if reproject:
                            drift = scalar(reduced[1]) - alpha * scalar(reduced[2])
                            shift = ratio(drift, h, valid and h > 0, scalar)
                            solution += shift * history
                            residual -= shift * scalar(image[0])
                    if cutlass.const_expr(hop):
                        assert a.hop_index is not None and a.hop_values is not None
                        assert factor is not None
                        if factor.enabled:
                            apply_factor(
                                row_state,
                                residual,
                                conditioned,
                                a.workspace_exchange,
                                a.workspace_residual,
                                a.hop_index,
                                a.hop_values,
                                factor,
                                factor_slots,
                                factor_width,
                                alpha,
                                shift,
                                a.exchange_count,
                            )
                        else:
                            row_state.condition(
                                residual, conditioned, residuals, thread
                            )
                    else:
                        row_state.condition(residual, conditioned, residuals, thread)
                    z = scalar(conditioned[0])
                    terms[0], terms[1], terms[2] = (
                        residual * z,
                        scalar(image[0]) * z,
                        scalar(image[0]) * direction,
                    )
                    if cutlass.const_expr(adaptive):
                        assert a.record is not None
                        terms[3] = residual * residual
                        reduction.reduce_and_action(
                            4,
                            terms,
                            reduced,
                            generation,
                            block,
                            blocks,
                            thread,
                            exchange,
                            row_state,
                            z,
                            action,
                            prescaled,
                            iteration,
                            budget,
                            True,
                            3,
                            target,
                        )
                        norm2 = scalar(reduced[3])
                        if (
                            cute.math.isfinite(norm2)
                            and cute.math.isfinite(target)
                            and (norm2 <= target)
                        ):
                            budget = iteration
                    else:
                        reduction.reduce_and_action(
                            3,
                            terms,
                            reduced,
                            generation,
                            block,
                            blocks,
                            thread,
                            exchange,
                            row_state,
                            z,
                            action,
                            prescaled,
                            iteration,
                            budget,
                            False,
                            0,
                            target,
                        )
                    newrho = (
                        scalar(0)
                        if scalar(reduced[0]) <= threshold
                        else scalar(reduced[0])
                    )
                    beta = ratio(newrho, rho, rho > 0 and curvature > 0, scalar)
                    numerator = (
                        scalar(reduced[1]) + beta * scalar(reduced[2])
                        if curvature > 0 and valid
                        else scalar(0)
                    )
                    if (
                        not cute.math.isfinite(numerator)
                        or not cute.math.isfinite(scalar(reduced[0]))
                        or scalar(reduced[0]) < 0
                    ):
                        valid = False
                    if not valid and block == 0 and (thread == 0):
                        a.flag_error()
                    gamma = ratio(
                        numerator, h, valid and h > 0 and (newrho > 0), scalar
                    )
                    direction = z + beta * direction - gamma * history
                    if newrho <= 0:
                        direction = scalar(0)
                    rho, beta_image, zero_direction = (newrho, beta, newrho <= 0)
                if cutlass.const_expr(adaptive):
                    assert a.record is not None
                    block_active = block == 0 and thread == 0
                    if block_active:
                        a.record.store(a.record.load(0) + 1, 0)
                        a.record.store(a.record.load(1) + iteration, 1)
                        if iteration < iterations:
                            a.record.store(a.record.load(2) + 1, 2)
                if active:
                    a.assembly_solution.store(solution, row)
                    a.history_data.store(
                        direction * cute.math.rsqrt(rho) if rho > 0 else direction, row
                    )
                    a.workspace_residual.store(residual, row)
                    if row < 3 * solver_soft:
                        a.soft_result.store(
                            cutlass.Float32(solution), (row // 3, row % 3)
                        )
                if cutlass.const_expr(precondition_width == 12):
                    assert (
                        a.assembly_body_basis is not None
                        and a.assembly_body_direction is not None
                    )
                    row_state.publish_body(
                        solution,
                        thread,
                        solver_soft,
                        a.assembly_body_basis,
                        a.assembly_body_direction,
                        residuals,
                        scalar,
                    )
