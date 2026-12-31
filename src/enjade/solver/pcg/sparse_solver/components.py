"""Typed readers for the sparse PCG coefficient storage."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Int32, Integer, Pointer
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    KernelComponent,
    SMemReadView,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.device.common import grid_sync
from enjade.solver.pcg.sparse_solver.spec import (
    AdaptiveHopLargeSpec,
    MultihopSpec,
    PackedSpec,
    PcgSpec,
)
from enjade.solver.pcg.sparse_solver.workspace import PcgFloatWorkspace


class CoefficientReader(
    KernelComponent[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec]
):
    """Read ordinary coefficients or the encoded double-precision region."""

    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        values: GMemRead[F32],
        address: Pointer,
    ) -> None:
        super().__init__(spec, values, address)
        self._values = values
        self._address = address

    @cute.jit
    def read(
        self,
        reference: int | Integer,
        index: int | Integer,
        scalar: Constexpr[type[Float]],
    ) -> float | Float:
        value = scalar(0)
        if cutlass.const_expr(scalar == cutlass.Float64):
            if reference < 0:
                doubles = cute.recast_ptr(self._address, dtype=cutlass.Float64)
                value = doubles[((cutlass.Int32(reference) & 0x7FFFFFFF) >> 2) + index]
            else:
                value = scalar(
                    self._values.load((cutlass.Int32(reference) >> 2) + index)
                )
        else:
            value = self._values.load((cutlass.Int32(reference) >> 2) + index)
        return value

    @cute.jit
    def read_packed(
        self, reference: int | Integer, a: int | Integer, b: int | Integer
    ) -> Float:
        row = b if reference & 1 else a
        column = a if reference & 1 else b
        low, high = min(a, b), max(a, b)
        offset = (
            low * 3 - low * (low + 1) // 2 + high if reference & 2 else row * 3 + column
        )
        return self._values.load((cutlass.Int32(reference) >> 2) + offset)


class MatrixRow(
    KernelComponent[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec]
):
    """Borrow one BSR row and its resident read-only cache."""

    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        metadata: GMemRead[I32],
        coefficients: CoefficientReader,
        cached: SMemReadView[F32],
        columns: SMemReadView[I32],
        inverse: CuteTensorLike,
        cache_size: Int32,
        begin: Int32,
        end: Int32,
        base: Int32,
        row: Int32,
        active: Boolean,
        first: Int32,
        origin: Int32,
        count: Int32,
    ) -> None:
        super().__init__(
            spec,
            metadata,
            coefficients,
            cached,
            columns,
            inverse,
            cache_size,
            begin,
            end,
            base,
            row,
            active,
            first,
            origin,
            count,
        )
        self._metadata = metadata
        self._coefficients = coefficients
        self._cached = cached
        self._columns = columns
        self._inverse = inverse
        self._cache_size = cache_size
        self._begin = begin
        self._end = end
        self._base = base
        self._row = row
        self._active = active
        self._first = first
        self._origin = origin
        self._count = count

    @property
    def metadata(self) -> GMemRead[I32]:
        return self._metadata

    @property
    def coefficients(self) -> CoefficientReader:
        return self._coefficients

    @property
    def cached(self) -> SMemReadView[F32]:
        return self._cached

    @property
    def columns(self) -> SMemReadView[I32]:
        return self._columns

    @property
    def inverse(self) -> CuteTensorLike:
        return self._inverse

    @property
    def cache_size(self) -> Int32:
        return self._cache_size

    @property
    def begin(self) -> Int32:
        return self._begin

    @property
    def end(self) -> Int32:
        return self._end

    @property
    def base(self) -> Int32:
        return self._base

    @property
    def row(self) -> Int32:
        return self._row

    @property
    def active(self) -> Boolean:
        return self._active

    @property
    def first(self) -> Int32:
        return self._first

    @property
    def origin(self) -> Int32:
        return self._origin

    @property
    def count(self) -> Int32:
        return self._count

    @cute.jit
    def action_history(
        self,
        vector: GMemReadWrite[F32],
        output: CuteTensorLike,
        prescaled: Constexpr[bool],
        scalar: Constexpr[type[Float]],
    ) -> None:
        first, count = (self.first, self.count)
        acc = scalar(0)
        if cutlass.const_expr(not prescaled):
            output[0] = 0.0
        if self.active:
            row_mod = self.row % 3
            row_off = row_mod * 3
            j = cutlass.Int32(self.begin)
            stop = min(self.cache_size, self.end)
            while j + 4 <= stop:
                cols = (
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                )
                if cutlass.const_expr(prescaled):
                    cols = (
                        self.columns.load(j),
                        self.columns.load(j + 1),
                        self.columns.load(j + 2),
                        self.columns.load(j + 3),
                    )
                for b in cutlass.range_constexpr(4):
                    for axis in cutlass.range_constexpr(3):
                        if cutlass.const_expr(prescaled):
                            acc += self.cached.load(
                                (j + b, row_off + axis)
                            ) * vector.load(cols[b] + axis)
                        else:
                            output[0] += self.cached.load(
                                (j + b, row_off + axis)
                            ) * vector.load(3 * self.columns.load(j + b) + axis)
                j += 4
            while j < self.end:
                if j < self.cache_size:
                    for axis in cutlass.range_constexpr(3):
                        if cutlass.const_expr(prescaled):
                            acc += self.cached.load((j, row_off + axis)) * vector.load(
                                self.columns.load(j) + axis
                            )
                        else:
                            output[0] += self.cached.load(
                                (j, row_off + axis)
                            ) * vector.load(3 * self.columns.load(j) + axis)
                else:
                    address = self.base + j - self.begin
                    column, reference = (
                        self.metadata.load((address, 0)),
                        self.metadata.load((address, 1)),
                    )
                    col3 = 3 * column
                    for axis in cutlass.range_constexpr(3):
                        value = scalar(0)
                        if cutlass.const_expr(scalar == cutlass.Float64):
                            if reference < 0:
                                k = (
                                    axis * 3 + row_mod
                                    if reference & 1
                                    else row_off + axis
                                )
                                value = self.coefficients.read(
                                    reference, k, cutlass.Float64
                                )
                            else:
                                value = cutlass.Float64(
                                    self.coefficients.read_packed(
                                        reference, row_mod, axis
                                    )
                                )
                        else:
                            value = self.coefficients.read_packed(
                                reference, row_mod, axis
                            )
                        if cutlass.const_expr(prescaled):
                            acc += value * vector.load(col3 + axis)
                        else:
                            output[0] += value * vector.load(col3 + axis)
                j += 1
            if count == 3:
                for axis in cutlass.range_constexpr(3):
                    if cutlass.const_expr(prescaled):
                        acc += self.inverse[axis + 3] * vector.load(
                            self.origin + first + axis
                        )
                    else:
                        output[0] += self.inverse[axis + 3] * vector.load(
                            self.origin + first + axis
                        )
        if cutlass.const_expr(prescaled):
            output[0] = acc

    @cute.jit
    def action_exchange(
        self,
        vector: GMemReadWrite[F32],
        output: CuteTensorLike,
        prescaled: Constexpr[bool],
        scalar: Constexpr[type[Float]],
    ) -> None:
        first, count = (self.first, self.count)
        acc = scalar(0)
        if cutlass.const_expr(not prescaled):
            output[0] = 0.0
        if self.active:
            row_mod = self.row % 3
            row_off = row_mod * 3
            j = cutlass.Int32(self.begin)
            stop = min(self.cache_size, self.end)
            while j + 4 <= stop:
                cols = (
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                )
                if cutlass.const_expr(prescaled):
                    cols = (
                        self.columns.load(j),
                        self.columns.load(j + 1),
                        self.columns.load(j + 2),
                        self.columns.load(j + 3),
                    )
                for b in cutlass.range_constexpr(4):
                    for axis in cutlass.range_constexpr(3):
                        if cutlass.const_expr(prescaled):
                            acc += self.cached.load(
                                (j + b, row_off + axis)
                            ) * vector.load(cols[b] + axis)
                        else:
                            output[0] += self.cached.load(
                                (j + b, row_off + axis)
                            ) * vector.load(3 * self.columns.load(j + b) + axis)
                j += 4
            while j < self.end:
                if j < self.cache_size:
                    for axis in cutlass.range_constexpr(3):
                        if cutlass.const_expr(prescaled):
                            acc += self.cached.load((j, row_off + axis)) * vector.load(
                                self.columns.load(j) + axis
                            )
                        else:
                            output[0] += self.cached.load(
                                (j, row_off + axis)
                            ) * vector.load(3 * self.columns.load(j) + axis)
                else:
                    address = self.base + j - self.begin
                    column, reference = (
                        self.metadata.load((address, 0)),
                        self.metadata.load((address, 1)),
                    )
                    col3 = 3 * column
                    for axis in cutlass.range_constexpr(3):
                        value = scalar(0)
                        if cutlass.const_expr(scalar == cutlass.Float64):
                            if reference < 0:
                                k = (
                                    axis * 3 + row_mod
                                    if reference & 1
                                    else row_off + axis
                                )
                                value = self.coefficients.read(
                                    reference, k, cutlass.Float64
                                )
                            else:
                                value = cutlass.Float64(
                                    self.coefficients.read_packed(
                                        reference, row_mod, axis
                                    )
                                )
                        else:
                            value = self.coefficients.read_packed(
                                reference, row_mod, axis
                            )
                        if cutlass.const_expr(prescaled):
                            acc += value * vector.load(col3 + axis)
                        else:
                            output[0] += value * vector.load(col3 + axis)
                j += 1
            if count == 3:
                for axis in cutlass.range_constexpr(3):
                    if cutlass.const_expr(prescaled):
                        acc += self.inverse[axis + 3] * vector.load(
                            self.origin + first + axis
                        )
                    else:
                        output[0] += self.inverse[axis + 3] * vector.load(
                            self.origin + first + axis
                        )
        if cutlass.const_expr(prescaled):
            output[0] = acc

    @cute.jit
    def action_packed(
        self,
        vector: SMemReadView[F32],
        output: CuteTensorLike,
        prescaled: Constexpr[bool],
        scalar: Constexpr[type[Float]],
    ) -> None:
        first, count = (self.first, self.count)
        acc = scalar(0)
        if cutlass.const_expr(not prescaled):
            output[0] = 0.0
        if self.active:
            row_mod = self.row % 3
            row_off = row_mod * 3
            j = cutlass.Int32(self.begin)
            stop = min(self.cache_size, self.end)
            while j + 4 <= stop:
                cols = (
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                )
                if cutlass.const_expr(prescaled):
                    cols = (
                        self.columns.load(j),
                        self.columns.load(j + 1),
                        self.columns.load(j + 2),
                        self.columns.load(j + 3),
                    )
                for b in cutlass.range_constexpr(4):
                    for axis in cutlass.range_constexpr(3):
                        if cutlass.const_expr(prescaled):
                            acc += self.cached.load(
                                (j + b, row_off + axis)
                            ) * vector.load(cols[b] + axis)
                        else:
                            output[0] += self.cached.load(
                                (j + b, row_off + axis)
                            ) * vector.load(3 * self.columns.load(j + b) + axis)
                j += 4
            while j < self.end:
                if j < self.cache_size:
                    for axis in cutlass.range_constexpr(3):
                        if cutlass.const_expr(prescaled):
                            acc += self.cached.load((j, row_off + axis)) * vector.load(
                                self.columns.load(j) + axis
                            )
                        else:
                            output[0] += self.cached.load(
                                (j, row_off + axis)
                            ) * vector.load(3 * self.columns.load(j) + axis)
                else:
                    address = self.base + j - self.begin
                    column, reference = (
                        self.metadata.load((address, 0)),
                        self.metadata.load((address, 1)),
                    )
                    col3 = 3 * column
                    for axis in cutlass.range_constexpr(3):
                        value = scalar(0)
                        if cutlass.const_expr(scalar == cutlass.Float64):
                            if reference < 0:
                                k = (
                                    axis * 3 + row_mod
                                    if reference & 1
                                    else row_off + axis
                                )
                                value = self.coefficients.read(
                                    reference, k, cutlass.Float64
                                )
                            else:
                                value = cutlass.Float64(
                                    self.coefficients.read_packed(
                                        reference, row_mod, axis
                                    )
                                )
                        else:
                            value = self.coefficients.read_packed(
                                reference, row_mod, axis
                            )
                        if cutlass.const_expr(prescaled):
                            acc += value * vector.load(col3 + axis)
                        else:
                            output[0] += value * vector.load(col3 + axis)
                j += 1
            if count == 3:
                for axis in cutlass.range_constexpr(3):
                    if cutlass.const_expr(prescaled):
                        acc += self.inverse[axis + 3] * vector.load(
                            self.origin + first + axis
                        )
                    else:
                        output[0] += self.inverse[axis + 3] * vector.load(
                            self.origin + first + axis
                        )
        if cutlass.const_expr(prescaled):
            output[0] = acc

    @cute.jit
    def precondition(
        self, residuals: SMemReadView[F32], result: CuteTensorLike
    ) -> None:
        result[0] = 0.0
        if self.count == 3:
            for j in cutlass.range_constexpr(3):
                result[0] += self.inverse[j] * residuals.load(self.first + j)
        elif self.count > 0:
            for j in cutlass.range_constexpr(self.spec.precondition_width):
                result[0] += self.inverse[j] * residuals.load(self.first + j)

    @cute.jit
    def condition(
        self,
        residual: Float,
        result: CuteTensorLike,
        scratch: CuteTensorLike,
        thread: int | Integer,
    ) -> None:
        with PcgFloatWorkspace(self.spec, scratch) as workspace:
            with workspace.produce_stage() as dst:
                if self.active:
                    dst.store(residual, thread)
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                self.precondition(src.as_read_view(), result)

    @cute.jit
    def publish_body(
        self,
        solution: Float,
        thread: int | Integer,
        solver_soft: Int32,
        basis: GMemRead[F32],
        direction: GMemWrite[F32],
        scratch: CuteTensorLike,
        scalar: Constexpr[type[Float]],
    ) -> None:
        with PcgFloatWorkspace(self.spec, scratch) as workspace:
            with workspace.produce_stage() as dst:
                dst.store(solution, thread)
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                if self.active and self.row >= 3 * solver_soft:
                    body = (self.row - 3 * solver_soft) // 12
                    component = (self.row - 3 * solver_soft) % 12
                    value = scalar(0.0)
                    for j in cutlass.range_constexpr(12):
                        value += scalar(basis.load((0, body, component, j))) * scalar(
                            src.as_read_view().load(self.first + j)
                        )
                    direction.store(value, (0, body, component))


class FactorRow(
    KernelComponent[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec]
):
    """Borrow a lane's register-cached forward and transpose factor entries."""

    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        columns: CuteTensorLike,
        weights: CuteTensorLike,
        forward_count: Int32,
        reverse_count: Int32,
        enabled: Boolean,
    ) -> None:
        super().__init__(spec, columns, weights, forward_count, reverse_count, enabled)
        self._columns = columns
        self._weights = weights
        self._forward_count = forward_count
        self._reverse_count = reverse_count
        self._enabled = enabled

    @property
    def columns(self) -> CuteTensorLike:
        return self._columns

    @property
    def weights(self) -> CuteTensorLike:
        return self._weights

    @property
    def forward_count(self) -> Int32:
        return self._forward_count

    @property
    def reverse_count(self) -> Int32:
        return self._reverse_count

    @property
    def enabled(self) -> Boolean:
        return self._enabled


class CooperativeReduction(
    KernelComponent[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec]
):
    """Block reduction followed by the cooperative global reduction."""

    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        scratch: CuteTensorLike,
        output: CuteTensorLike,
        work: GMemReadWrite[F32],
    ) -> None:
        super().__init__(spec, scratch, output, work)
        self._scratch = scratch
        self._output = output
        self._work = work

    @cute.jit
    def reduce(
        self,
        count: Constexpr[int],
        values: CuteTensorLike,
        result: CuteTensorLike,
        generation: CuteTensorLike,
        block: int | Integer,
        blocks: Int32,
        thread: int | Integer,
    ) -> None:
        lane, warp = thread % 32, thread // 32
        bank = generation[0] % 2
        generation[0] = cutlass.Int32(generation[0]) + 1
        with (
            PcgFloatWorkspace(self.spec, self._scratch) as scratch_ws,
            PcgFloatWorkspace(self.spec, self._output) as output_ws,
        ):
            with scratch_ws.produce_stage() as dst:
                for k in cutlass.range_constexpr(count):
                    value = cutlass.Float32(values[k])
                    for level in cutlass.range_constexpr(5):
                        value += cute.arch.shuffle_sync_down(value, 16 >> level)
                    if lane == 0:
                        dst.store(value, (k, warp))
            cute.arch.sync_threads()
            with output_ws.produce_stage() as out:
                with scratch_ws.consume_stage() as src:
                    if warp < count:
                        value = cutlass.Float32(
                            src.as_read_view().load((warp, lane))
                            if lane < 9
                            else cutlass.Float32(0)
                        )
                        for level in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_down(value, 16 >> level)
                        if lane == 0:
                            if blocks == 1:
                                out.store(value, warp)
                            else:
                                self._work.store(value, (bank, warp, block))
                if blocks > 1:
                    grid_sync()
                    if warp < count:
                        value = cutlass.Float32(0)
                        for j in cutlass.range(cute.ceil_div(blocks, 32)):
                            at = j * 32 + lane
                            if at < blocks:
                                value += self._work.load((bank, warp, at))
                        for level in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_down(value, 16 >> level)
                        if lane == 0:
                            out.store(value, warp)
            cute.arch.sync_threads()
            with output_ws.consume_stage() as src:
                for k in cutlass.range_constexpr(count):
                    result[k] = src.as_read_view().load(k)


class PackedReduction(
    KernelComponent[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec]
):
    """Reduction across packed partitions sharing one CTA."""

    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        scratch: CuteTensorLike,
        output: CuteTensorLike,
        work: CuteTensorLike,
    ) -> None:
        super().__init__(spec, scratch, output, work)
        self._scratch = scratch
        self._output = output
        self._work = work

    @cute.jit
    def reduce(
        self,
        count: Constexpr[int],
        values: CuteTensorLike,
        result: CuteTensorLike,
        generation: CuteTensorLike,
        block: int | Integer,
        blocks: Int32,
        thread: int | Integer,
    ) -> None:
        lane, warp = thread % 32, thread // 32
        bank = generation[0] % 2
        generation[0] = cutlass.Int32(generation[0]) + 1
        with (
            PcgFloatWorkspace(self.spec, self._scratch) as scratch_ws,
            PcgFloatWorkspace(self.spec, self._output) as output_ws,
            PcgFloatWorkspace(self.spec, self._work) as work_ws,
        ):
            with scratch_ws.produce_stage() as dst:
                for k in cutlass.range_constexpr(count):
                    value = cutlass.Float32(values[k])
                    for level in cutlass.range_constexpr(5):
                        value += cute.arch.shuffle_sync_down(value, 16 >> level)
                    if lane == 0:
                        dst.store(value, (k, warp))
            cute.arch.sync_threads()
            with output_ws.produce_stage() as out:
                with (
                    work_ws.produce_stage() as work_dst,
                    scratch_ws.consume_stage() as src,
                ):
                    if warp < count:
                        value = cutlass.Float32(
                            src.as_read_view().load((warp, lane))
                            if lane < 9
                            else cutlass.Float32(0)
                        )
                        for level in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_down(value, 16 >> level)
                        if lane == 0:
                            if blocks == 1:
                                out.store(value, warp)
                            else:
                                work_dst.store(value, (bank, warp, block))
                if blocks > 1:
                    cute.arch.sync_threads()
                with work_ws.consume_stage() as work_src:
                    if blocks > 1 and warp < count:
                        value = cutlass.Float32(0)
                        for j in cutlass.range(cute.ceil_div(blocks, 32)):
                            at = j * 32 + lane
                            if at < blocks:
                                value += work_src.as_read_view().load((bank, warp, at))
                        for level in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_down(value, 16 >> level)
                        if lane == 0:
                            out.store(value, warp)
            cute.arch.sync_threads()
            with output_ws.consume_stage() as src:
                for k in cutlass.range_constexpr(count):
                    result[k] = src.as_read_view().load(k)

    @cute.jit
    def reduce_and_action(
        self,
        count: Constexpr[int],
        values: CuteTensorLike,
        result: CuteTensorLike,
        generation: CuteTensorLike,
        block: int | Integer,
        blocks: Int32,
        thread: int | Integer,
        exchange: CuteTensorLike,
        row_state: MatrixRow,
        z: Float,
        action: CuteTensorLike,
        prescaled: Constexpr[bool],
        iteration: int | Integer,
        budget: int | Integer,
        adaptive: Constexpr[bool],
        norm_index: Constexpr[int],
        target: Float,
    ) -> None:
        # The reduction's existing CTA barrier publishes the next preconditioned vector.
        with PcgFloatWorkspace(self.spec, exchange) as exchange_ws:
            with exchange_ws.produce_stage() as dst:
                if row_state.active:
                    dst.store(z, row_state.row)
                self.reduce(count, values, result, generation, block, blocks, thread)
            should_act = iteration < budget
            if cutlass.const_expr(adaptive):
                norm2 = cutlass.Float32(result[norm_index])
                if (
                    cute.math.isfinite(norm2)
                    and cute.math.isfinite(target)
                    and norm2 <= target
                ):
                    should_act = False
            with exchange_ws.consume_stage() as src:
                if should_act:
                    row_state.action_packed(
                        src.as_read_view(), action, prescaled, cutlass.Float32
                    )


class SparseState(
    KernelComponent[PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec]
):
    """Typed inputs and outputs borrowed by one sparse PCG launch."""

    def __init__(
        self,
        spec: PcgSpec | MultihopSpec | AdaptiveHopLargeSpec | PackedSpec,
        assembly_bounds: GMemRead[I32],
        assembly_rhs: GMemRead[F32],
        history_data: GMemReadWrite[F32],
        assembly_solution: GMemReadWrite[F32],
        workspace_residual: GMemReadWrite[F32],
        workspace_work: GMemReadWrite[F32],
        assembly_diagnostic: GMemReadWrite[I32],
        assembly_cache_control: GMemRead[I32],
        assembly_rows: GMemRead[I32],
        assembly_unit_start: GMemRead[I32],
        assembly_unit_size: GMemRead[I32],
        assembly_metadata: GMemRead[I32],
        assembly_coefficients: GMemRead[F32],
        assembly_inverse: GMemRead[F32],
        workspace_exchange: GMemReadWrite[F32],
        soft_result: GMemWrite[F32],
        assembly_body_basis: GMemRead[F32] | None,
        assembly_body_direction: GMemWrite[F32] | None,
        hop_index: GMemRead[I32] | None,
        hop_values: GMemReadWrite[F32] | None,
        record: GMemReadWrite[I32] | None,
        inner: Int32,
        residual_forwarding: Boolean,
        solver_soft: Int32,
        cache_blocks: Int32,
        tolerance2: Float32,
        blocks: Int32,
        dofs: Int32,
        exchange_count: Int32,
        coefficient_ptr: Pointer,
        diagnostic_ptr: Pointer,
    ) -> None:
        super().__init__(
            spec,
            assembly_bounds,
            assembly_rhs,
            history_data,
            assembly_solution,
            workspace_residual,
            workspace_work,
            assembly_diagnostic,
            assembly_cache_control,
            assembly_rows,
            assembly_unit_start,
            assembly_unit_size,
            assembly_metadata,
            assembly_coefficients,
            assembly_inverse,
            workspace_exchange,
            soft_result,
            *((assembly_body_basis,) if assembly_body_basis is not None else ()),
            *(
                (assembly_body_direction,)
                if assembly_body_direction is not None
                else ()
            ),
            *((hop_index,) if hop_index is not None else ()),
            *((hop_values,) if hop_values is not None else ()),
            *((record,) if record is not None else ()),
            inner,
            residual_forwarding,
            solver_soft,
            cache_blocks,
            tolerance2,
            blocks,
            dofs,
            exchange_count,
            coefficient_ptr,
            diagnostic_ptr,
        )
        self._assembly_bounds = assembly_bounds
        self._assembly_rhs = assembly_rhs
        self._history_data = history_data
        self._assembly_solution = assembly_solution
        self._workspace_residual = workspace_residual
        self._workspace_work = workspace_work
        self._assembly_diagnostic = assembly_diagnostic
        self._assembly_cache_control = assembly_cache_control
        self._assembly_rows = assembly_rows
        self._assembly_unit_start = assembly_unit_start
        self._assembly_unit_size = assembly_unit_size
        self._assembly_metadata = assembly_metadata
        self._assembly_coefficients = assembly_coefficients
        self._assembly_inverse = assembly_inverse
        self._workspace_exchange = workspace_exchange
        self._soft_result = soft_result
        self._assembly_body_basis = assembly_body_basis
        self._assembly_body_direction = assembly_body_direction
        self._hop_index = hop_index
        self._hop_values = hop_values
        self._record = record
        self._inner = inner
        self._residual_forwarding = residual_forwarding
        self._solver_soft = solver_soft
        self._cache_blocks = cache_blocks
        self._tolerance2 = tolerance2
        self._blocks = blocks
        self._dofs = dofs
        self._exchange_count = exchange_count
        self._coefficient_ptr = coefficient_ptr
        self._diagnostic_ptr = diagnostic_ptr

    @property
    def assembly_bounds(self) -> GMemRead[I32]:
        return self._assembly_bounds

    @property
    def assembly_rhs(self) -> GMemRead[F32]:
        return self._assembly_rhs

    @property
    def history_data(self) -> GMemReadWrite[F32]:
        return self._history_data

    @property
    def assembly_solution(self) -> GMemReadWrite[F32]:
        return self._assembly_solution

    @property
    def workspace_residual(self) -> GMemReadWrite[F32]:
        return self._workspace_residual

    @property
    def workspace_work(self) -> GMemReadWrite[F32]:
        return self._workspace_work

    @property
    def assembly_diagnostic(self) -> GMemReadWrite[I32]:
        return self._assembly_diagnostic

    @property
    def assembly_cache_control(self) -> GMemRead[I32]:
        return self._assembly_cache_control

    @property
    def assembly_rows(self) -> GMemRead[I32]:
        return self._assembly_rows

    @property
    def assembly_unit_start(self) -> GMemRead[I32]:
        return self._assembly_unit_start

    @property
    def assembly_unit_size(self) -> GMemRead[I32]:
        return self._assembly_unit_size

    @property
    def assembly_metadata(self) -> GMemRead[I32]:
        return self._assembly_metadata

    @property
    def assembly_coefficients(self) -> GMemRead[F32]:
        return self._assembly_coefficients

    @property
    def assembly_inverse(self) -> GMemRead[F32]:
        return self._assembly_inverse

    @property
    def workspace_exchange(self) -> GMemReadWrite[F32]:
        return self._workspace_exchange

    @property
    def soft_result(self) -> GMemWrite[F32]:
        return self._soft_result

    @property
    def assembly_body_basis(self) -> GMemRead[F32] | None:
        return self._assembly_body_basis

    @property
    def assembly_body_direction(self) -> GMemWrite[F32] | None:
        return self._assembly_body_direction

    @property
    def hop_index(self) -> GMemRead[I32] | None:
        return self._hop_index

    @property
    def hop_values(self) -> GMemReadWrite[F32] | None:
        return self._hop_values

    @property
    def record(self) -> GMemReadWrite[I32] | None:
        return self._record

    @property
    def inner(self) -> Int32:
        return self._inner

    @property
    def residual_forwarding(self) -> Boolean:
        return self._residual_forwarding

    @property
    def solver_soft(self) -> Int32:
        return self._solver_soft

    @property
    def cache_blocks(self) -> Int32:
        return self._cache_blocks

    @property
    def tolerance2(self) -> Float32:
        return self._tolerance2

    @property
    def blocks(self) -> Int32:
        return self._blocks

    @property
    def dofs(self) -> Int32:
        return self._dofs

    @property
    def exchange_count(self) -> Int32:
        return self._exchange_count

    @property
    def coefficient_ptr(self) -> Pointer:
        return self._coefficient_ptr

    @cute.jit
    def flag_error(self) -> None:
        cute.arch.atomic_add(self._diagnostic_ptr, cutlass.Int32(1))
