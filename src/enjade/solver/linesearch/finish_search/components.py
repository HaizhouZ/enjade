"""Block-wide candidate reduction and Armijo selection."""

from cutlass.cute import Float, Float32, Int32, Integer, Layout, Numeric, Pointer
from kCuteDSL.core import GMemRead, GMemReadWrite, KernelComponent
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32

from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import TRIAL_CONTACT_TILES
from enjade.solver.linesearch.finish_search.common import accepts_work
from enjade.solver.linesearch.finish_search.spec import FinishSpec, TrialSpec
from enjade.solver.linesearch.finish_search.workspace import ScoreWorkspace


class ScoreComponent(KernelComponent[FinishSpec]):
    def __init__(
        self,
        spec: FinishSpec,
        work: GMemRead[F32 | F64],
        stats: GMemReadWrite[F32 | F64],
        status: GMemRead[I32],
        work_rows: Int32,
        adaptive: Int32,
    ) -> None:
        super().__init__(spec, work, stats, status, work_rows, adaptive)
        self._work = work
        self._stats = stats
        self._status = status
        self._work_rows = work_rows
        self._adaptive = adaptive

    @cute.jit
    def contact_tiles(self) -> Int32:
        tiles = cutlass.Int32(TRIAL_CONTACT_TILES)
        if self._adaptive != 0:
            rows = self._status.load((0, 1))
            tiles = cutlass.Int32(1)
            for level in cutlass.range_constexpr(7):
                if rows > (16 << level):
                    tiles = cutlass.Int32(2 << level)
        return tiles

    @cute.jit
    def integral(self) -> Float32:
        dtype = (
            cutlass.Float32 if cutlass.const_expr(self.spec.fp32) else cutlass.Float64
        )
        align = 4 if self.spec.fp32 else 8
        totals = cutlass.utils.SmemAllocator().allocate_tensor(
            dtype, cute.make_ordered_layout((10,), order=(0,)), align
        )
        errors = cutlass.utils.SmemAllocator().allocate_tensor(
            dtype, cute.make_ordered_layout((10,), order=(0,)), align
        )
        amount = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((1,), order=(0,)), 4
        )
        blocks = self._work_rows - TRIAL_CONTACT_TILES + self.contact_tiles()
        tid = cute.arch.thread_idx()[0]
        choice, lane = tid // 32, tid % 32
        value, error = dtype(0), dtype(0)
        for index in cutlass.range(cute.ceil_div(blocks, 32)):
            block = 32 * index + lane
            if block < blocks:
                value += self._work.load((block, choice))
                if choice < 9:
                    error += self._work.load((block, 10 + choice))
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
            error += cute.arch.shuffle_sync_down(error, 16 >> level)
        with (
            ScoreWorkspace(self.spec, totals, align) as totals_ws,
            ScoreWorkspace(self.spec, errors, align) as errors_ws,
            ScoreWorkspace(self.spec, amount, 4) as amount_ws,
        ):
            with (
                totals_ws.produce_stage() as totals_dst,
                errors_ws.produce_stage() as errors_dst,
            ):
                if lane == 0:
                    totals_dst.store(value, choice)
                    errors_dst.store(error, choice)
            cute.arch.sync_threads()
            with (
                totals_ws.consume_stage() as totals_src,
                errors_ws.consume_stage() as errors_src,
                amount_ws.produce_stage() as amount_dst,
            ):
                if tid == 0:
                    totals_view = totals_src.as_read_view()
                    errors_view = errors_src.as_read_view()
                    best = dtype(0)
                    selected_error = dtype(0)
                    chosen = cutlass.Float32(0)
                    for c in cutlass.range_constexpr(9):
                        alpha = dtype(1.0 / (1 << c))
                        candidate = totals_view.load(c)
                        bound = errors_view.load(c)
                        if candidate < best and accepts_work(
                            candidate, totals_view.load(9), alpha, bound
                        ):
                            best, chosen = candidate, cutlass.Float32(alpha)
                            selected_error = bound
                    self._stats.store(dtype(chosen), (0, 0))
                    self._stats.store(totals_view.load(9), (0, 1))
                    self._stats.store(best, (0, 2))
                    self._stats.store(selected_error, (0, 3))
                    self._stats.store(dtype(9), (0, 4))
                    self._stats.store(dtype(self._stats.load((0, 5))) + 1, (0, 5))
                    self._stats.store(
                        self._stats.load((0, 6)) + dtype(chosen < 1), (0, 6)
                    )
                    self._stats.store(
                        self._stats.load((0, 7))
                        + dtype(chosen == 0 and totals_view.load(9) != 0),
                        (0, 7),
                    )
                    amount_dst.store(chosen, 0)
            cute.arch.sync_threads()
            with amount_ws.consume_stage() as src:
                selected = cutlass.Float32(src.as_read_view().load(0))
        return selected

    @cute.jit
    def normalized(self) -> Float32:
        dtype = (
            cutlass.Float32 if cutlass.const_expr(self.spec.fp32) else cutlass.Float64
        )
        align = 4 if self.spec.fp32 else 8
        totals = cutlass.utils.SmemAllocator().allocate_tensor(
            dtype, cute.make_ordered_layout((10,), order=(0,)), align
        )
        amount = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((1,), order=(0,)), 4
        )
        blocks = self._work_rows - TRIAL_CONTACT_TILES + self.contact_tiles()
        tid = cute.arch.thread_idx()[0]
        choice, lane = tid // 32, tid % 32
        value = dtype(0)
        for index in cutlass.range(cute.ceil_div(blocks, 32)):
            block = 32 * index + lane
            if block < blocks:
                value += self._work.load((block, choice))
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
        with (
            ScoreWorkspace(self.spec, totals, align) as totals_ws,
            ScoreWorkspace(self.spec, amount, 4) as amount_ws,
        ):
            with totals_ws.produce_stage() as dst:
                if lane == 0:
                    dst.store(value, choice)
            cute.arch.sync_threads()
            with (
                totals_ws.consume_stage() as totals_src,
                amount_ws.produce_stage() as amount_dst,
            ):
                if tid == 0:
                    totals_view = totals_src.as_read_view()
                    chosen = cutlass.Float32(0)
                    accepted = dtype(0)
                    for k in cutlass.range_constexpr(9):
                        if chosen == 0 and accepts_work(
                            totals_view.load(k), totals_view.load(9), dtype(1), dtype(0)
                        ):
                            chosen = cutlass.Float32(1.0 / (1 << k))
                            accepted = totals_view.load(k) * dtype(chosen)
                    self._stats.store(dtype(chosen), (0, 0))
                    self._stats.store(totals_view.load(9), (0, 1))
                    self._stats.store(accepted, (0, 2))
                    self._stats.store(totals_view.load(0), (0, 3))
                    self._stats.store(dtype(9), (0, 4))
                    self._stats.store(dtype(self._stats.load((0, 5))) + 1, (0, 5))
                    self._stats.store(
                        self._stats.load((0, 6)) + dtype(chosen < 1), (0, 6)
                    )
                    self._stats.store(
                        self._stats.load((0, 7))
                        + dtype(chosen == 0 and totals_view.load(9) != 0),
                        (0, 7),
                    )
                    amount_dst.store(chosen, 0)
            cute.arch.sync_threads()
            with amount_ws.consume_stage() as src:
                selected = cutlass.Float32(src.as_read_view().load(0))
        return selected


# Trial operands
class TrialRead(KernelComponent[TrialSpec]):
    """Read a packed table in native coordinates or a contiguous sublayout."""

    def __init__(
        self,
        spec: TrialSpec,
        data: GMemRead[F32],
        base: Pointer,
        layout: Layout,
    ) -> None:
        super().__init__(spec, data, base, layout)
        self.data = data
        self._base = base
        self.layout = layout

    def __getitem__(self, coord: int | Integer | tuple[int | Integer, ...]) -> Float:
        return self.data.load(coord)

    @cute.jit
    def packed(
        self,
        shape: tuple[int | Integer, ...],
        offset: int | Integer = 0,
        dtype: type[Numeric] | None = None,
    ) -> Addressable:
        return cute.make_tensor(
            (
                self._base + offset
                if cutlass.const_expr(dtype is None)
                else cute.recast_ptr(self._base + offset, dtype=dtype)
            ),
            cute.make_ordered_layout(shape, order=tuple(reversed(range(len(shape))))),
        )


class TrialIndex(KernelComponent[TrialSpec]):
    """Read a packed table in native coordinates or a contiguous sublayout."""

    def __init__(
        self,
        spec: TrialSpec,
        data: GMemRead[I32],
        base: Pointer,
        layout: Layout,
    ) -> None:
        super().__init__(spec, data, base, layout)
        self.data = data
        self._base = base
        self.layout = layout

    def __getitem__(self, coord: int | Integer | tuple[int | Integer, ...]) -> Integer:
        return self.data.load(coord)

    @cute.jit
    def packed(
        self,
        shape: tuple[int | Integer, ...],
        offset: int | Integer = 0,
        dtype: type[Numeric] | None = None,
    ) -> Addressable:
        return cute.make_tensor(
            (
                self._base + offset
                if cutlass.const_expr(dtype is None)
                else cute.recast_ptr(self._base + offset, dtype=dtype)
            ),
            cute.make_ordered_layout(shape, order=tuple(reversed(range(len(shape))))),
        )
