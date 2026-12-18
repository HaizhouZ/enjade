"""Sole local solver: current-contact BSR assembly and RF/PCG."""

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

from enjade.aot.declarations import kernel_launcher, variants
from enjade.common.views import local_arrays, view
from enjade.common.math import packed_read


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
def sums(state, count, values):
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
def row_action(state, vector, output):
    first, count = state.first, state.count
    output[0] = 0.0
    if state.active:
        j = cutlass.Int32(state.begin)
        while j < state.end:
            if j < state.cache_size:
                for axis in cutlass.range_constexpr(3):
                    output[0] += (
                        state.cached[j, (state.row % 3) * 3 + axis]
                        * vector[3 * state.columns[j] + axis]
                    )
            else:
                address = state.base + j - state.begin
                column, reference = (
                    state.metadata[address, 0],
                    state.metadata[address, 1],
                )
                for axis in cutlass.range_constexpr(3):
                    value = state.cached.element_type(0)
                    if cutlass.const_expr(state.cached.element_type == cutlass.Float64):
                        if reference < 0:
                            k = (axis * 3 + state.row % 3 if reference & 1 else (state.row % 3) * 3 + axis)
                            value = coefficient(state.coefficients, reference, k, cutlass.Float64)
                        else:
                            value = cutlass.Float64(packed_read(state.coefficients, reference, state.row % 3, axis))
                    else:
                        value = packed_read(state.coefficients, reference, state.row % 3, axis)
                    output[0] += value * vector[3 * column + axis]
            j += 1
        if count == 3:
            for axis in cutlass.range_constexpr(3):
                output[0] += (
                    state.inverse[axis + 3] * vector[state.origin + first + axis]
                )

@cute.jit
def row_precondition(state, residuals, result):
    result[0] = 0.0
    if state.count == 3:
        for j in cutlass.range_constexpr(3):
            result[0] += state.inverse[j] * residuals[state.first + j]
    elif state.count > 0:
        for j in cutlass.range_constexpr(cute.size(state.inverse, mode=[0])):
            result[0] += state.inverse[j] * residuals[state.first + j]





@cute.kernel
def _pcg(precondition_width: cutlass.Constexpr, assembly_bounds: cute.Tensor, assembly_rhs: cute.Tensor, history_data: cute.Tensor, assembly_solution: cute.Tensor, workspace_residual: cute.Tensor, workspace_work: cute.Tensor, assembly_diagnostic: cute.Tensor, assembly_cache_control: cute.Tensor, assembly_rows: cute.Tensor, assembly_unit_start: cute.Tensor, assembly_unit_size: cute.Tensor, assembly_metadata: cute.Tensor, assembly_coefficients: cute.Tensor, assembly_inverse: cute.Tensor, workspace_exchange: cute.Tensor, soft_result: cute.Tensor, assembly_body_basis: Optional[cute.Tensor], assembly_body_direction: Optional[cute.Tensor], inner: cutlass.Int32, residual_forwarding: cutlass.Boolean, solver_soft: cutlass.Int32, cache_blocks: cutlass.Int32, record: Optional[cute.Tensor], tolerance2: cutlass.Float32):
    scalar = assembly_rhs.element_type
    blocks = cute.size(assembly_bounds, mode=[0]) - 1
    dofs = cute.size(assembly_rhs, mode=[0])
    iterations = inner - cutlass.Int32(residual_forwarding)
    history_buffer = view(history_data, (dofs,))
    solution_buffer = view(assembly_solution, (dofs,))
    residual_buffer = view(workspace_residual, (dofs,))
    block = cute.arch.block_idx()[0]

    thread = cute.arch.thread_idx()[0]
    offsets = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((97,), order=(0,)))
    residuals = SmemAllocator().allocate_tensor(scalar, cute.make_ordered_layout((288,), order=(0,)))
    terms = cute.make_rmem_tensor(cute.make_layout((5,)), scalar)
    image, action, conditioned = local_arrays(3, (1,), dtype=scalar)
    reduction = ReductionData(
        scratch=SmemAllocator().allocate_tensor(scalar, cute.make_ordered_layout((5, 9), order=(1, 0))),
        work=workspace_work,
        output=SmemAllocator().allocate_tensor(scalar, cute.make_ordered_layout((5,), order=(0,))),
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
                    # Prescribed soft vertices have a zero inverse block. Omit
                    # their output rows from both the cache and every SpMV.
                    # Keep the assembled rows intact for other consumers.
                    if vertex < solver_soft:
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
            cached=cute.make_tensor(cute.arch.get_dyn_smem(scalar) + 512, cute.make_layout((cache_blocks, 9), stride=(9, 1))),
            columns=cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32) + (512 + 9 * cache_blocks) * (scalar.width // 32), cute.make_layout((cache_blocks,))),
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
                    row_state.columns[j] = cutlass.Int32(assembly_metadata[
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
        row_action(row_state, history_buffer, image)
        if not free_dof:
            image[0] = scalar(0)
        terms[0], terms[1], terms[2], terms[3] = (
            history * history,
            history * scalar(image[0]),
            history * residual,
            residual * origz,
        )
        reduction.generation[0] = 0
        target = scalar(0)
        norm2 = scalar(0)
        if cutlass.const_expr(record is not None):
            terms[4] = residual * residual
            sums(reduction, 5, terms)
            target = scalar(scalar(reduction.output[4]) * tolerance2)
        else:
            sums(reduction, 4, terms)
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
        residual -= seed * scalar(image[0])
        if active:
            residuals[thread] = residual
        cute.arch.sync_threads()
        row_precondition(row_state, residuals, conditioned)
        z = scalar(conditioned[0])
        if active:
            workspace_exchange[row] = z
        terms[0], terms[1] = residual * z, scalar(image[0]) * z
        if cutlass.const_expr(record is not None):
            terms[2] = residual * residual
            sums(reduction, 3, terms)
            norm2 = scalar(reduction.output[2])
        else:
            sums(reduction, 2, terms)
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
            row_action(row_state, workspace_exchange, action)
            action[0] = (scalar(0) if zero_direction or not free_dof else scalar(action[0]) + beta_image * previous_action - gamma * scalar(image[0]))
            previous_action = scalar(action[0])
            terms[0] = direction * scalar(action[0])
            sums(reduction, 1, terms)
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
            if active:
                residuals[thread] = residual
            cute.arch.sync_threads()
            row_precondition(row_state, residuals, conditioned)
            z = scalar(conditioned[0])
            if active:
                workspace_exchange[row] = z
            terms[0], terms[1], terms[2] = (
                residual * z,
                scalar(image[0]) * z,
                scalar(image[0]) * direction,
            )
            if cutlass.const_expr(record is not None):
                terms[3] = residual * residual
                sums(reduction, 4, terms)
                norm2 = scalar(reduction.output[3])
                if cute.math.isfinite(norm2) and cute.math.isfinite(target) and norm2 <= target:
                    budget = iteration
            else:
                sums(reduction, 3, terms)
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
@kernel_launcher(_pcg, omit=("record", "tolerance2"))
@cute.jit
def pcg(*args):
    a = pcg.arguments(*args)
    scalar_bytes = a.assembly_rhs.element_type.width // 8
    _pcg(*args[:-1], None, cutlass.Float32(0)).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=512 * scalar_bytes + (9 * scalar_bytes + 4) * a.cache_blocks, cooperative=True, stream=a.stream,
    )


@variants((6,), (12,))
@kernel_launcher(_pcg)
@cute.jit
def adaptive(*args):
    a = adaptive.arguments(*args)
    scalar_bytes = a.assembly_rhs.element_type.width // 8
    _pcg(*args[:-1]).launch(
        grid=(cute.size(a.assembly_bounds, mode=[0]) - 1, 1, 1), block=(288, 1, 1),
        smem=512 * scalar_bytes + (9 * scalar_bytes + 4) * a.cache_blocks, cooperative=True, stream=a.stream,
    )


def aot_exports():
    for function in (pcg, adaptive):
        for choices in function.aot_choices:
            yield function, choices, f"solver_pcg_{function.__name__}_{choices[0]}"


def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    if function is adaptive:
        args = aot_arguments(pcg, choices)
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
