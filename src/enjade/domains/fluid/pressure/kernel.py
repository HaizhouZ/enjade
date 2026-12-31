"""Resident MAC pressure PCG."""

from __future__ import annotations

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.common import grid_sync
from enjade.backend.device.spec import Addressable
from enjade.domains.fluid.pressure.common import (
    initialize,
    polynomial,
    reduce_pressure,
    start_pcg,
    trial,
)
from enjade.domains.fluid.pressure.components import PressureSum
from enjade.domains.fluid.pressure.spec import PressureSpec


@aot_kernel("solver_pressure_pressure")
@variants(
    PressureSpec(False, False),
    PressureSpec(False, True),
    PressureSpec(True, False),
    PressureSpec(True, True),
)
class PressureKernel(CuteKernel[PressureSpec]):
    @classmethod
    def default_spec(cls) -> PressureSpec:
        return PressureSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pressure",
            tensors=(
                SymbolicTensorSpec("faces", "float32", (SymDim("faces0"),), 4, "read"),
                SymbolicTensorSpec(
                    "cells", "float32", (SymDim("cells0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "warm",
                    "float32",
                    (SymDim("warm0"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.warm_start,
                ),
                SymbolicTensorSpec("active", "int32", (SymDim("active0"),), 4, "read"),
                SymbolicTensorSpec("counts", "int32", (SymDim("counts0"),), 4, "read"),
                SymbolicTensorSpec(
                    "stats", "float32", (SymDim("stats0"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        faces: CuteTensorLike,
        cells: CuteTensorLike,
        warm: CuteTensorLike | None,
        active: CuteTensorLike,
        counts: CuteTensorLike,
        stats: Addressable,
        nx: Int32,
        ny: Int32,
        iterations: Int32,
        tolerance: Float32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        faces_view: GMemRead[F32] = GMemRead(faces, alignment_bytes=4)
        cells_view: GMemReadWrite[F32] = GMemReadWrite(cells, alignment_bytes=4)
        if cutlass.const_expr(self.spec.warm_start):
            assert warm is not None
            warm_view: GMemRead[F32] = GMemRead(warm, alignment_bytes=4)
            warm_views = (warm_view,)
        else:
            warm_views = ()
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        counts_view: GMemRead[I32] = GMemRead(counts, alignment_bytes=4)
        stats_view: GMemReadWrite[F32] = GMemReadWrite(stats, alignment_bytes=4)
        stats_sum = PressureSum(self.spec, stats.iterator)
        self.kernel(
            faces_view,
            cells_view,
            warm_views,
            active_view,
            counts_view,
            stats_view,
            nx,
            ny,
            iterations,
            tolerance,
            workers,
            stats_sum,
        ).launch(
            grid=(workers, 1, 1), block=(128, 1, 1), cooperative=True, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        faces: GMemRead[F32],
        cells: GMemReadWrite[F32],
        warm_views: tuple[GMemRead[F32], ...],
        active: GMemRead[I32],
        counts: GMemRead[I32],
        stats: GMemReadWrite[F32],
        nx: Int32,
        ny: Int32,
        iterations: Int32,
        tolerance: Float32,
        workers: Int32,
        stats_sum: PressureSum,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        stride = workers * 128
        count = counts.load(0)
        if cutlass.const_expr(self.spec.warm_start or self.spec.poly):
            accept = cutlass.Boolean(False)
            if cutlass.const_expr(self.spec.warm_start):
                reduce_pressure(
                    trial(
                        faces, cells, active, warm_views[0], count, nx, ny, tid, stride
                    ),
                    stats_sum,
                    6,
                )
                grid_sync()
                accept = stats.load(6) < stats.load(4)
            initialize(
                cells,
                active,
                warm_views,
                count,
                tid,
                stride,
                accept,
                self.spec.warm_start,
            )
            grid_sync()
            if tid == 0:
                start_pcg(stats, accept, self.spec.poly)
            grid_sync()
        if cutlass.const_expr(self.spec.poly):
            reduce_pressure(
                polynomial(faces, cells, active, count, nx, ny, tid, stride, True),
                stats_sum,
                4,
            )
            grid_sync()
        step = cutlass.Int32(0)
        while step < iterations and stats.load(4) > tolerance * tolerance * stats.load(
            7
        ):
            energy = cutlass.Float32(0)
            for k in cutlass.range(tid, count, stride):
                j = active.load(k)
                c = 6 * j
                p = cells.load(c + 3)
                y = cutlass.Float32(0)
                for a in cutlass.range_constexpr(3):
                    d = (1, nx, nx * ny)[a]
                    f = 27 * j + 9 * a + 4
                    y += faces.load(f) * (p - cells.load(c - 6 * d + 3)) + faces.load(
                        f + 27 * d
                    ) * (p - cells.load(c + 6 * d + 3))
                if cells.load(c + 5) == 0.0:
                    cells.store(0.0, c + 1)
                    y = 0.0
                cells.store(y, c + 4)
                energy += p * y
            reduce_pressure(energy, stats_sum, 5)
            grid_sync()
            alpha = stats.load(4) / stats.load(5) if stats.load(5) > 1e-25 else 0.0
            total = cutlass.Float32(0)
            for k in cutlass.range(tid, count, stride):
                c = 6 * active.load(k)
                cells.store(cells.load(c + 1) + alpha * cells.load(c + 3), c + 1)
                r = cells.load(c + 2) - alpha * cells.load(c + 4)
                cells.store(r, c + 2)
                if cutlass.const_expr(not self.spec.poly):
                    total += r * r * cells.load(c + 5)
            if cutlass.const_expr(self.spec.poly):
                grid_sync()
                total = polynomial(
                    faces, cells, active, count, nx, ny, tid, stride, False
                )
            reduce_pressure(total, stats_sum, 6)
            grid_sync()
            if step + 1 < iterations:
                beta = stats.load(6) / stats.load(4) if stats.load(4) > 1e-25 else 0.0
                for k in cutlass.range(tid, count, stride):
                    c = 6 * active.load(k)
                    z = (
                        cells.load(c + 4)
                        if cutlass.const_expr(self.spec.poly)
                        else cells.load(c + 2) * cells.load(c + 5)
                    )
                    cells.store(z + beta * cells.load(c + 3), c + 3)
            grid_sync()
            if tid == 0:
                if step == 0:
                    stats.store(stats.load(4), 7)
                stats.store(stats.load(6), 4)
                stats.store(stats.load(6), 8)
                stats.store(0.0, 6)
                stats.store(0.0, 5)
            grid_sync()
            step += 1
