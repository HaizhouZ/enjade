"""Sole local solver: current-contact BSR assembly and RF/PCG."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partialmethod

import tilelang.language as T
from tvm.tirx import Buffer, PrimExpr, Var

from vertex_lab.aot.declarations import export_methods, variants
from vertex_lab.common.views import local_arrays
from vertex_lab.common.math import packed_read


# ruff: noqa: E741
from vertex_lab.solver.data import AssemblyData, PcgWorkspaceData


@dataclass(frozen=True)
class ReductionData:
    scratch: Buffer
    work: Buffer
    output: Buffer
    generation: Buffer
    block: PrimExpr
    blocks: PrimExpr
    thread: PrimExpr



@dataclass(frozen=True)
class MatrixRowData:
    metadata: Buffer
    coefficients: Buffer
    cached: Buffer
    columns: Buffer
    cache_size: PrimExpr
    begin: PrimExpr
    end: PrimExpr
    base: PrimExpr
    row: PrimExpr
    active: PrimExpr
    first: PrimExpr
    origin: PrimExpr
    count: PrimExpr
    inverse: Buffer





class PCGAlgo:

    @partialmethod
    @T.macro
    def sums(self, state, count, values):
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
                if state.blocks == 1:
                    state.output[warp] = value
                else:
                    state.work[bank, warp, state.block] = value
        if state.blocks > 1:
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


    @partialmethod
    @T.macro
    def row_action(self, state, vector, output):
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
                        state.metadata[address, 0],
                        state.metadata[address, 1],
                    )
                    for axis in T.unroll(3):
                        output[0] += (
                            packed_read(
                                state.coefficients, reference, state.row % 3, axis
                            )
                            * vector[3 * column + axis]
                        )
                j += 1
            if count == 3:
                for axis in T.unroll(3):
                    output[0] += (
                        state.inverse[axis + 3] * vector[state.origin + first + axis]
                    )

    @partialmethod
    @T.macro
    def row_precondition(self, state, residuals, result):
        result[0] = 0.0
        if state.count == 3:
            for j in T.unroll(3):
                result[0] += state.inverse[j] * residuals[state.first + j]
        elif state.count > 0:
            for j in T.unroll(state.inverse.shape[0]):
                result[0] += state.inverse[j] * residuals[state.first + j]




    def _pcg_native(self, precondition_width=6):
        nodes, dofs, capacity, coefficient_count, blocks, geometry_n, bodies = (
            T.dynamic("nodes dofs capacity coefficient_count blocks geometry_n bodies")
        )
        self.assembly = AssemblyData.native(
            nodes=nodes,
            capacity=capacity,
            coefficients=coefficient_count,
            dofs=dofs,
            blocks=blocks,
            work=True,
            inverse_width=precondition_width,
            cache=True,
        )
        self.assembly.rhs = T.Tensor((dofs,), "float32")
        self.workspace = PcgWorkspaceData(
            exchange=T.Tensor((dofs,), "float32"),
            work=T.Tensor((2, 5, blocks), "float32"),
            residual=T.Tensor((nodes, 3, 1), "float32"),
        )
        self.assembly.solution = T.Tensor((nodes, 3, 1), "float32")
        self.assembly.solver_soft = Var("soft", "int32")
        self.assembly.diagnostic = T.Tensor((1, 3), "int32")
        self.history = T.Tensor((nodes, 3, 1), "float32")
        self.soft_result = T.Tensor((geometry_n, 3), "float32")
        self.cache_blocks = Var("cache_size", "int32")
        self.inner = Var("inner", "int32")
        self.residual_forwarding = Var("residual_forwarding", "int32")
        if precondition_width == 12:
            from vertex_lab.model.body import RigidBodyStateData

            body = RigidBodyStateData.native_pcg(1, bodies)
            self.assembly.body_basis = body.basis
            self.assembly.body_direction = body.direction

    @variants((6,), (12,), policy="pcg", state=_pcg_native, bind=True, selected=True)
    def pcg(self, precondition_width=6):
        blocks = self.assembly.bounds.shape[0] - 1
        dofs = self.assembly.rhs.shape[0]
        iterations = self.inner - self.residual_forwarding
        history_buffer = T.make_tensor(
            self.history.access_ptr("rw"), (dofs,), "float32"
        )
        solution_buffer = T.make_tensor(
            self.assembly.solution.access_ptr("rw"), (dofs,), "float32"
        )
        residual_buffer = T.make_tensor(
            self.workspace.residual.access_ptr("rw"), (dofs,), "float32"
        )
        with T.Kernel(blocks, threads=288) as block:
            T.annotate_min_blocks_per_sm(3)
            thread = T.get_thread_binding()
            offsets = T.alloc_shared((97,), "int32")
            residuals = T.alloc_shared((288,), "float32")
            terms = T.alloc_local((5,), "float32")
            image, action, conditioned = local_arrays(3, (1,))
            reduction = ReductionData(
                scratch=T.alloc_shared((5, 9), "float32"),
                work=self.workspace.work,
                output=T.alloc_shared((5,), "float32"),
                generation=T.alloc_local((1,), "int32"),
                block=block,
                blocks=blocks,
                thread=thread,
            )
            if self.assembly.diagnostic[0, 0] == 0:
                lo, hi = self.assembly.bounds[block], self.assembly.bounds[block + 1]
                row, extent = lo + thread, hi - lo
                active = row < hi
                cached_entries = self.assembly.cache_control[0]
                if thread < 32:
                    carry = T.alloc_var("int32", init=0)
                    for chunk in T.serial(T.ceildiv(extent // 3, 32)):
                        at = chunk * 32 + thread
                        vertex = lo // 3 + at
                        count = T.alloc_var("int32", init=0)
                        if at < extent // 3:
                            count = (
                                self.assembly.rows[4 * vertex + 1]
                                - self.assembly.rows[4 * vertex]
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
                base = T.if_then_else(active, self.assembly.rows[4 * (row // 3)], 0)
                residual = T.alloc_var("float32", init=0)
                history = T.alloc_var("float32", init=0)
                first = T.alloc_var("int32", init=0)
                count = T.alloc_var("int32", init=0)
                if active:
                    residual, history = self.assembly.rhs[row], history_buffer[row]
                    first = self.assembly.unit_start[row] - lo
                    count = self.assembly.unit_size[row]
                row_state = MatrixRowData(
                    metadata=self.assembly.metadata,
                    coefficients=self.assembly.coefficients,
                    cached=T.alloc_shared((self.cache_blocks, 9), "float32"),
                    columns=T.alloc_shared((self.cache_blocks,), "int32"),
                    cache_size=cached_entries,
                    begin=begin,
                    end=end,
                    base=base,
                    row=row,
                    active=active,
                    first=first,
                    origin=lo,
                    count=count,
                    inverse=T.alloc_local((precondition_width,), "float32"),
                )
                for j in T.unroll(precondition_width):
                    row_state.inverse[j] = T.if_then_else(
                        active, self.assembly.inverse[row, j], 0.0
                    )
                r = T.alloc_var("int32", init=thread // 32)
                while r < extent // 3:
                    cache_first = offsets[r]
                    stop = T.min(offsets[r + 1], cached_entries)
                    address = self.assembly.rows[4 * (lo // 3 + r)]
                    start = T.alloc_var("int32", init=cache_first)
                    while start < stop:
                        j, lane = start + (thread % 32) // 4, thread % 4
                        reference = T.alloc_var("int32", init=0)
                        if lane == 0 and j < stop:
                            reference = self.assembly.metadata[
                                address + j - cache_first, 1
                            ]
                            row_state.columns[j] = self.assembly.metadata[
                                address + j - cache_first, 0
                            ]
                        reference = T.shfl_sync(reference, 0, width=4)
                        if j < stop:
                            if (reference & 2) != 0:
                                if lane < 3:
                                    pair = T.alloc_local((2,), "float32")
                                    for component in T.vectorized(2):
                                        pair[component] = self.assembly.coefficients[
                                            (reference >> 2) + lane * 2 + component
                                        ]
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
                                for part in T.unroll(3):
                                    k = lane + 4 * part
                                    if k < 9:
                                        at = T.if_then_else(
                                            (reference & 1) != 0,
                                            (k % 3) * 3 + k // 3,
                                            k,
                                        )
                                        row_state.cached[j, at] = (
                                            self.assembly.coefficients[
                                                (reference >> 2) + k
                                            ]
                                        )
                        start += 8
                    r += 9
                if active:
                    residuals[thread] = residual
                T.sync_threads()
                free_dof = active and row_state.inverse[thread - first] > 0
                self.row_precondition(row_state, residuals, conditioned)
                origz = conditioned[0]
                self.row_action(row_state, history_buffer, image)
                if not free_dof:
                    image[0] = 0
                terms[0], terms[1], terms[2], terms[3] = (
                    history * history,
                    history * image[0],
                    history * residual,
                    residual * origz,
                )
                reduction.generation[0] = 0
                self.sums(reduction, 4, terms)
                h = reduction.output[1]
                valid = T.alloc_var(
                    "bool",
                    init=T.isfinite(reduction.output[0])
                    and T.isfinite(h)
                    and T.isfinite(reduction.output[2])
                    and (reduction.output[0] == 0 or h > 0),
                )
                if (
                    (
                        not valid
                        or not T.isfinite(reduction.output[3])
                        or reduction.output[3] < 0
                    )
                    and block == 0
                    and thread == 0
                ):
                    T.atomic_add(self.assembly.diagnostic[0, 0], 1)
                seed = T.if_then_else(
                    valid and reduction.output[0] > 0, reduction.output[2] / h, 0.0
                )
                threshold = T.if_then_else(
                    dofs > 3 * self.assembly.solver_soft,
                    reduction.output[3] * 2**-40,
                    0.0,
                )
                solution = T.alloc_var("float32", init=seed * history)
                residual -= seed * image[0]
                if active:
                    residuals[thread] = residual
                T.sync_threads()
                self.row_precondition(row_state, residuals, conditioned)
                z = T.alloc_var("float32", init=conditioned[0])
                if active:
                    self.workspace.exchange[row] = z
                terms[0], terms[1] = residual * z, image[0] * z
                self.sums(reduction, 2, terms)
                rho = T.alloc_var(
                    "float32",
                    init=T.if_then_else(
                        reduction.output[0] <= threshold, 0.0, reduction.output[0]
                    ),
                )
                if (
                    not T.isfinite(reduction.output[0])
                    or reduction.output[0] < 0
                    or not T.isfinite(reduction.output[1])
                    or not valid
                ):
                    rho = 0
                gamma = T.alloc_var(
                    "float32",
                    init=T.if_then_else(
                        valid and h > 0 and rho > 0, reduction.output[1] / h, 0.0
                    ),
                )
                direction = T.alloc_var("float32", init=z - gamma * history)
                previous_action = T.alloc_var("float32", init=0)
                beta_image = T.alloc_var("float32", init=0)
                zero_direction = T.alloc_var("bool", init=False)
                for iteration in T.serial(iterations):
                    self.row_action(row_state, self.workspace.exchange, action)
                    action[0] = T.if_then_else(
                        zero_direction or not free_dof,
                        0.0,
                        action[0] + beta_image * previous_action - gamma * image[0],
                    )
                    previous_action = action[0]
                    terms[0] = direction * action[0]
                    self.sums(reduction, 1, terms)
                    curvature = reduction.output[0]
                    if (
                        not T.isfinite(curvature)
                        and block == 0
                        and thread == 0
                    ):
                        T.atomic_add(self.assembly.diagnostic[0, 0], 1)
                    alpha = T.if_then_else(
                        rho > 0 and curvature > 0, rho / curvature, 0.0
                    )
                    residual -= alpha * action[0]
                    solution += alpha * direction
                    if active:
                        residuals[thread] = residual
                    T.sync_threads()
                    self.row_precondition(row_state, residuals, conditioned)
                    z = conditioned[0]
                    if active:
                        self.workspace.exchange[row] = z
                    terms[0], terms[1], terms[2] = (
                        residual * z,
                        image[0] * z,
                        image[0] * direction,
                    )
                    self.sums(reduction, 3, terms)
                    newrho = T.if_then_else(
                        reduction.output[0] <= threshold, 0.0, reduction.output[0]
                    )
                    beta = T.if_then_else(rho > 0 and curvature > 0, newrho / rho, 0.0)
                    numerator = T.if_then_else(
                        curvature > 0 and valid,
                        reduction.output[1] + beta * reduction.output[2],
                        0.0,
                    )
                    if (
                        not T.isfinite(numerator)
                        or not T.isfinite(reduction.output[0])
                        or reduction.output[0] < 0
                    ):
                        valid = False
                    if not valid and block == 0 and thread == 0:
                        T.atomic_add(self.assembly.diagnostic[0, 0], 1)
                    gamma = T.if_then_else(
                        valid and h > 0 and newrho > 0, numerator / h, 0.0
                    )
                    direction = z + beta * direction - gamma * history
                    if newrho <= 0:
                        direction = 0
                    rho, beta_image, zero_direction = newrho, beta, newrho <= 0
                if active:
                    solution_buffer[row] = solution
                    history_buffer[row] = T.if_then_else(
                        rho > 0, direction * T.rsqrt(rho), direction
                    )
                    residual_buffer[row] = residual
                    if row < 3 * self.assembly.solver_soft:
                        self.soft_result[row // 3, row % 3] = solution
                if precondition_width == 12:
                    # Body units never straddle a work block. Reuse resident
                    # row storage before publishing the physical affine step.
                    residuals[thread] = solution
                    T.sync_threads()
                    if active and row >= 3 * self.assembly.solver_soft:
                        body = (row - 3 * self.assembly.solver_soft) // 12
                        component = (row - 3 * self.assembly.solver_soft) % 12
                        value = T.alloc_var("float32", init=0.0)
                        for j in T.unroll(12):
                            value += (
                                self.assembly.body_basis[0, body, component, j]
                                * residuals[first + j]
                            )
                        self.assembly.body_direction[0, body, component] = value


globals().update(export_methods(PCGAlgo))
