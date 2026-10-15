"""Cooperative compressed-BSR RF/PCG, with the existing reduction tree."""

from types import SimpleNamespace

import tilelang.language as T
from vertex_lab.aot.declarations import variants
from vertex_lab.aot.backend import pcg_residency
from vertex_lab.common.arguments import arguments
from vertex_lab.solver.data import BsrOperator, PcgWorkspace


@T.macro
def packed_read(values, reference, a, b):
    row = T.if_then_else((reference & 1) != 0, b, a)
    column = T.if_then_else((reference & 1) != 0, a, b)
    low, high = T.min(a, b), T.max(a, b)
    offset = T.if_then_else(
        (reference & 2) != 0, low * 3 - low * (low + 1) // 2 + high, row * 3 + column
    )
    return values[(reference >> 2) + offset]


@T.macro
def sums(count, values, state):
    lane, warp = state.thread % 32, state.thread // 32
    bank = state.generation[0] % 2
    state.generation[0] += 1
    for k in T.unroll(count):
        value = T.alloc_var("float32", init=values[k])
        for level in T.unroll(5):
            value += T.shfl_down(value, 16 >> level)
        if lane == 0:
            state.scratch[k, warp] = value
    T.sync_threads()
    if warp < count:
        value = T.alloc_var(
            "float32", init=T.if_then_else(lane < 9, state.scratch[warp, lane], 0.0)
        )
        for level in T.unroll(5):
            value += T.shfl_down(value, 16 >> level)
        if lane == 0:
            state.work[bank, warp, state.block] = value
    T.sync_grid()
    if warp < count:
        value = T.alloc_var("float32", init=0)
        for j in T.serial(T.ceildiv(state.blocks, 32)):
            at = j * 32 + lane
            if at < state.blocks:
                value += state.work[bank, warp, at]
        for level in T.unroll(5):
            value += T.shfl_down(value, 16 >> level)
        if lane == 0:
            state.output[warp] = value
    T.sync_threads()


@T.macro
def matrix_action(operator, vector, state, output):
    first, count = state.first, state.count
    output[0] = 0
    if state.active:
        j = T.alloc_var("int32", init=state.begin)
        while j < state.end:
            if j < state.cache_size:
                for axis in T.unroll(3):
                    output[0] += (
                        state.cached[j, (state.row % 3) * 3 + axis]
                        * vector[3 * state.columns[j] + axis]
                    )
            else:
                address = state.base + j - state.begin
                column, reference = (
                    operator.metadata[address, 0],
                    operator.metadata[address, 1],
                )
                for axis in T.unroll(3):
                    output[0] += (
                        packed_read(
                            operator.coefficients, reference, state.row % 3, axis
                        )
                        * vector[3 * column + axis]
                    )
            j += 1
        if count == 3:
            for axis in T.unroll(3):
                output[0] += state.inverse[axis + 3] * vector[first + axis]


@variants((), policy="pcg")
def pcg_program():
    nodes, dofs, capacity, coefficient_count, blocks, geometry_n = T.dynamic(
        "nodes dofs capacity coefficient_count blocks geometry_n"
    )
    dimensions = dict(
        nodes=nodes,
        dofs=dofs,
        capacity=capacity,
        coefficient_count=coefficient_count,
        blocks=blocks,
        geometry_n=geometry_n,
    )

    @T.prim_func
    def main():
        operator = BsrOperator.declare(dimensions)
        workspace = PcgWorkspace.declare(dimensions)
        params = arguments(cache_size=T.int32, iterations=T.int32, soft=T.int32)
        with T.Kernel(blocks, threads=288) as block:
            pcg_residency()
            thread = T.get_thread_binding()
            cached = T.alloc_shared((params.cache_size, 9), "float32")
            columns = T.alloc_shared((params.cache_size,), "int32")
            offsets = T.alloc_shared((97,), "int32")
            residuals = T.alloc_shared((288,), "float32")
            scratch = T.alloc_shared((5, 9), "float32")
            output = T.alloc_shared((5,), "float32")
            inverse = T.alloc_local((6,), "float32")
            terms = T.alloc_local((5,), "float32")
            generation = T.alloc_local((1,), "int32")
            image = T.alloc_local((1,), "float32")
            action = T.alloc_local((1,), "float32")
            reduction = SimpleNamespace(
                scratch=scratch,
                work=workspace.work,
                output=output,
                generation=generation,
                block=block,
                blocks=blocks,
                thread=thread,
            )
            if workspace.error[0] == 0:
                lo, hi = operator.bounds[block], operator.bounds[block + 1]
                row, extent = lo + thread, hi - lo
                active = row < hi
                cache_size = operator.cache_control[0]
                if thread < 32:
                    carry = T.alloc_var("int32", init=0)
                    for chunk in T.serial(T.ceildiv(extent // 3, 32)):
                        at = chunk * 32 + thread
                        vertex = lo // 3 + at
                        count = T.alloc_var("int32", init=0)
                        if at < extent // 3:
                            count = (
                                operator.rows[4 * vertex + 1]
                                - operator.rows[4 * vertex]
                            )
                        total = T.alloc_var("int32", init=count)
                        for level in T.unroll(5):
                            other = T.shfl_up(total, 1 << level)
                            if thread >= (1 << level):
                                total += other
                        if at < extent // 3:
                            offsets[at] = carry + total - count
                        carry += T.shfl_sync(total, 31)
                    if thread == 0:
                        offsets[extent // 3] = carry
                T.sync_threads()
                begin = T.if_then_else(active, offsets[thread // 3], 0)
                end = T.if_then_else(active, offsets[thread // 3 + 1], 0)
                base = T.if_then_else(active, operator.rows[4 * (row // 3)], 0)
                r = T.alloc_var("int32", init=thread // 32)
                while r < extent // 3:
                    first = offsets[r]
                    stop = T.min(offsets[r + 1], cache_size)
                    address = operator.rows[4 * (lo // 3 + r)]
                    start = T.alloc_var("int32", init=first)
                    while start < stop:
                        j, lane = start + (thread % 32) // 4, thread % 4
                        reference = T.alloc_var("int32", init=0)
                        if lane == 0 and j < stop:
                            reference = operator.metadata[address + j - first, 1]
                            columns[j] = operator.metadata[address + j - first, 0]
                        reference = T.shfl_sync(reference, 0, width=4)
                        if j < stop:
                            if (reference & 2) != 0:
                                if lane < 3:
                                    pair = T.alloc_local((2,), "float32")
                                    for component in T.vectorized(2):
                                        pair[component] = operator.coefficients[
                                            (reference >> 2) + lane * 2 + component
                                        ]
                                    if lane == 0:
                                        cached[j, 0], cached[j, 1], cached[j, 3] = (
                                            pair[0],
                                            pair[1],
                                            pair[1],
                                        )
                                    elif lane == 1:
                                        cached[j, 2], cached[j, 6], cached[j, 4] = (
                                            pair[0],
                                            pair[0],
                                            pair[1],
                                        )
                                    else:
                                        cached[j, 5], cached[j, 7], cached[j, 8] = (
                                            pair[0],
                                            pair[0],
                                            pair[1],
                                        )
                            else:
                                for part in T.unroll(3):
                                    k = lane + 4 * part
                                    if k < 9:
                                        at = T.if_then_else(
                                            (reference & 1) != 0,
                                            (k % 3) * 3 + k // 3,
                                            k,
                                        )
                                        cached[j, at] = operator.coefficients[
                                            (reference >> 2) + k
                                        ]
                        start += 8
                    r += 9
                residual = T.alloc_var("float32", init=0)
                history = T.alloc_var("float32", init=0)
                first = T.alloc_var("int32", init=0)
                count = T.alloc_var("int32", init=0)
                if active:
                    residual, history = workspace.rhs[row], workspace.history[row]
                    first = operator.unit_start[row] - lo
                    count = operator.unit_size[row]
                for j in T.unroll(6):
                    inverse[j] = T.if_then_else(active, operator.inverse[row, j], 0.0)
                if active:
                    residuals[thread] = residual
                T.sync_threads()
                free_dof = active and inverse[thread - first] > 0
                origz = T.alloc_var("float32", init=0)
                for j in T.serial(count):
                    origz += inverse[j] * residuals[first + j]
                row_state = SimpleNamespace(
                    cached=cached,
                    columns=columns,
                    cache_size=cache_size,
                    begin=begin,
                    end=end,
                    base=base,
                    row=row,
                    active=active,
                    first=lo + first,
                    count=count,
                    inverse=inverse,
                )
                matrix_action(operator, workspace.history, row_state, image)
                if not free_dof:
                    image[0] = 0
                terms[0], terms[1], terms[2], terms[3] = (
                    history * history,
                    history * image[0],
                    history * residual,
                    residual * origz,
                )
                generation[0] = 0
                sums(4, terms, reduction)
                h = output[1]
                valid = T.alloc_var(
                    "bool",
                    init=T.isfinite(output[0])
                    and T.isfinite(h)
                    and T.isfinite(output[2])
                    and (output[0] == 0 or h > 0),
                )
                if (
                    (not valid or not T.isfinite(output[3]) or output[3] < 0)
                    and block == 0
                    and thread == 0
                ):
                    T.atomic_add(workspace.error[0], 1)
                seed = T.if_then_else(valid and output[0] > 0, output[2] / h, 0.0)
                threshold = T.if_then_else(
                    dofs > 3 * params.soft, output[3] * 2**-40, 0.0
                )
                solution = T.alloc_var("float32", init=seed * history)
                residual -= seed * image[0]
                if active:
                    residuals[thread] = residual
                T.sync_threads()
                z = T.alloc_var("float32", init=0)
                for j in T.serial(count):
                    z += inverse[j] * residuals[first + j]
                if active:
                    workspace.exchange[row] = z
                terms[0], terms[1] = residual * z, image[0] * z
                sums(2, terms, reduction)
                rho = T.alloc_var(
                    "float32",
                    init=T.if_then_else(output[0] <= threshold, 0.0, output[0]),
                )
                if (
                    not T.isfinite(output[0])
                    or output[0] < 0
                    or not T.isfinite(output[1])
                    or not valid
                ):
                    rho = 0
                gamma = T.alloc_var(
                    "float32",
                    init=T.if_then_else(
                        valid and h > 0 and rho > 0, output[1] / h, 0.0
                    ),
                )
                direction = T.alloc_var("float32", init=z - gamma * history)
                previous_action = T.alloc_var("float32", init=0)
                beta_image = T.alloc_var("float32", init=0)
                zero_direction = T.alloc_var("bool", init=False)
                for iteration in T.serial(params.iterations):
                    matrix_action(operator, workspace.exchange, row_state, action)
                    action[0] = T.if_then_else(
                        zero_direction or not free_dof,
                        0.0,
                        action[0] + beta_image * previous_action - gamma * image[0],
                    )
                    previous_action = action[0]
                    terms[0] = direction * action[0]
                    sums(1, terms, reduction)
                    curvature = output[0]
                    if (
                        (not T.isfinite(curvature) or (rho > 0 and curvature <= 0))
                        and block == 0
                        and thread == 0
                    ):
                        T.atomic_add(workspace.error[0], 1)
                    alpha = T.if_then_else(
                        rho > 0 and curvature > 0, rho / curvature, 0.0
                    )
                    residual -= alpha * action[0]
                    solution += alpha * direction
                    if active:
                        residuals[thread] = residual
                    T.sync_threads()
                    z = 0
                    for j in T.serial(count):
                        z += inverse[j] * residuals[first + j]
                    if active:
                        workspace.exchange[row] = z
                    terms[0], terms[1], terms[2] = (
                        residual * z,
                        image[0] * z,
                        image[0] * direction,
                    )
                    sums(3, terms, reduction)
                    newrho = T.if_then_else(output[0] <= threshold, 0.0, output[0])
                    beta = T.if_then_else(rho > 0 and curvature > 0, newrho / rho, 0.0)
                    numerator = T.if_then_else(
                        curvature > 0 and valid, output[1] + beta * output[2], 0.0
                    )
                    if (
                        not T.isfinite(numerator)
                        or not T.isfinite(output[0])
                        or output[0] < 0
                    ):
                        valid = False
                    if not valid and block == 0 and thread == 0:
                        T.atomic_add(workspace.error[0], 1)
                    gamma = T.if_then_else(
                        valid and h > 0 and newrho > 0, numerator / h, 0.0
                    )
                    direction = z + beta * direction - gamma * history
                    if newrho <= 0:
                        direction = 0
                    rho, beta_image, zero_direction = newrho, beta, newrho <= 0
                if active:
                    workspace.solution[row] = solution
                    workspace.history[row] = T.if_then_else(
                        rho > 0, direction * T.rsqrt(rho), direction
                    )
                    workspace.residual[row] = residual
                    if row < 3 * params.soft:
                        workspace.soft_solution[row // 3, row % 3] = solution

    return main
