"""Cooperative resident PCG for grid and section systems."""

from cutlass.cute import Float32, Int32, Pointer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.common import grid_sync
from enjade.backend.device.spec import Addressable
from enjade.core.operators.pcg_vectors import common as vectors
from enjade.core.operators.pcg_vectors.components import ResidentState
from enjade.core.operators.pcg_vectors.spec import ResidentVectorSpec
from enjade.core.operators.rod_pcg import common as rod
from enjade.solver.pcg.grid_product import common as grid_product
from enjade.solver.pcg.resident_ops.common import precondition


@aot_kernel("solver_resident")
@variants(
    ResidentVectorSpec(True, 0, 6, 0),
    ResidentVectorSpec(True, 32, 6, 0),
    ResidentVectorSpec(True, 32, 12, 0),
    ResidentVectorSpec(True, 32, 6, 32),
    ResidentVectorSpec(True, 32, 6, 64),
    ResidentVectorSpec(True, 32, 12, 32),
    ResidentVectorSpec(True, 32, 12, 64),
    ResidentVectorSpec(False, 1, 6, 32),
    ResidentVectorSpec(False, 1, 6, 64),
    ResidentVectorSpec(False, 1, 12, 32),
    ResidentVectorSpec(False, 1, 12, 64),
    ResidentVectorSpec(False, 32, 6, 32),
    ResidentVectorSpec(False, 32, 6, 64),
    ResidentVectorSpec(False, 32, 12, 32),
    ResidentVectorSpec(False, 32, 12, 64),
)
class ResidentKernel(CuteKernel[ResidentVectorSpec]):
    @classmethod
    def default_spec(cls) -> ResidentVectorSpec:
        return ResidentVectorSpec(True, 0, 6, 0)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_resident",
            tensors=(
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "meta",
                    "int32",
                    (SymDim("meta0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coeff",
                    "float32",
                    (SymDim("coeff0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inv",
                    "float32",
                    (SymDim("inv0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "solution",
                    "float32",
                    (SymDim("solution0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "r",
                    "float32",
                    (SymDim("r0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "p",
                    "float32",
                    (SymDim("p0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ap",
                    "float32",
                    (SymDim("ap0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "z",
                    "float32",
                    (SymDim("z0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "sum",
                    "float32",
                    (SymDim("sum0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "stats",
                    "float32",
                    (SymDim("stats0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history",
                    "float32",
                    (SymDim("history0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "image",
                    "float32",
                    (SymDim("image0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "counters",
                    "int32",
                    (SymDim("counters0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.mpm,
                ),
                SymbolicTensorSpec(
                    "basis",
                    "float32",
                    (SymDim("basis0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 12,
                ),
                SymbolicTensorSpec(
                    "body_direction",
                    "float32",
                    (SymDim("body_direction0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 12,
                ),
                SymbolicTensorSpec(
                    "matrix",
                    "float64",
                    (SymDim("matrix0"),),
                    8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precision != 0,
                ),
                SymbolicTensorSpec(
                    "work",
                    ("float64" if self.spec.precision == 64 else "float32"),
                    (SymDim("work0"),),
                    (8 if self.spec.precision == 64 else 4),
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precision != 0,
                ),
                SymbolicTensorSpec(
                    "lever",
                    "float64",
                    (SymDim("lever0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precision != 0,
                ),
                SymbolicTensorSpec(
                    "rod_status",
                    "int32",
                    (SymDim("rod_status0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.precision != 0,
                ),
                SymbolicTensorSpec(
                    "cells",
                    "int32",
                    (SymDim("cells0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mpm,
                ),
                SymbolicTensorSpec(
                    "tangent",
                    "float32",
                    (SymDim("tangent0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mpm,
                ),
                SymbolicTensorSpec(
                    "ints",
                    "int32",
                    (SymDim("ints0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mpm,
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mpm,
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mpm,
                ),
                SymbolicTensorSpec(
                    "pressure",
                    "float32",
                    (SymDim("pressure0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mpm,
                ),
                SymbolicTensorSpec(
                    "pressure_count",
                    "int32",
                    (SymDim("pressure_count0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.mpm,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(workers, 1, 1),
            block=(128, 1, 1),
            smem_bytes=1536 * (self.spec.precision // 8),
        )

    @cute.jit
    def launch(
        self,
        layout: CuteTensorLike,
        diagnostic: Addressable,
        rows: CuteTensorLike,
        meta: CuteTensorLike,
        coeff: CuteTensorLike,
        inv: CuteTensorLike,
        rhs: CuteTensorLike,
        solution: CuteTensorLike,
        r: CuteTensorLike,
        p: CuteTensorLike,
        ap: Addressable,
        z: CuteTensorLike,
        sum: Addressable,
        stats: Addressable,
        history: CuteTensorLike,
        image: CuteTensorLike,
        counters: CuteTensorLike,
        soft_result: CuteTensorLike | None,
        basis: CuteTensorLike | None,
        body_direction: CuteTensorLike | None,
        matrix: CuteTensorLike | None,
        work: CuteTensorLike | None,
        lever: CuteTensorLike | None,
        rod_status: Addressable | None,
        cells: CuteTensorLike | None,
        tangent: CuteTensorLike | None,
        ints: CuteTensorLike | None,
        status: CuteTensorLike | None,
        scalars: CuteTensorLike | None,
        pressure: CuteTensorLike | None,
        pressure_count: CuteTensorLike | None,
        sections: Int32,
        k: Int32,
        cached: Int32,
        longest: Int32,
        split: Int32,
        cap: Int32,
        embedded: Int32,
        grid_only: Int32,
        sparse: Int32,
        shell_rows: Int32,
        dt: Float32,
        inner: Int32,
        forward: Int32,
        record: Int32,
        tolerance2: Float32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        meta_view: GMemRead[I32] = GMemRead(meta, alignment_bytes=4)
        coeff_view: GMemRead[F32] = GMemRead(coeff, alignment_bytes=4)
        inv_view: GMemReadWrite[F32] = GMemReadWrite(inv, alignment_bytes=4)
        rhs_view: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=4)
        solution_view: GMemReadWrite[F32] = GMemReadWrite(solution, alignment_bytes=4)
        r_view: GMemReadWrite[F32] = GMemReadWrite(r, alignment_bytes=4)
        p_view: GMemReadWrite[F32] = GMemReadWrite(p, alignment_bytes=4)
        ap_view: GMemReadWrite[F32] = GMemReadWrite(ap, alignment_bytes=4)
        z_view: GMemReadWrite[F32] = GMemReadWrite(z, alignment_bytes=4)
        sum_view: GMemReadWrite[F32] = GMemReadWrite(sum, alignment_bytes=4)
        stats_view: GMemReadWrite[F32] = GMemReadWrite(stats, alignment_bytes=4)
        history_view: GMemReadWrite[F32] = GMemReadWrite(history, alignment_bytes=4)
        image_view: GMemReadWrite[F32] = GMemReadWrite(image, alignment_bytes=4)
        counters_view: GMemReadWrite[I32] = GMemReadWrite(counters, alignment_bytes=4)
        soft_result_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(not self.spec.mpm):
            assert soft_result is not None
            soft_result_view = GMemWrite(soft_result, alignment_bytes=4)
        basis_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.width == 12):
            assert basis is not None
            basis_view = GMemRead(basis, alignment_bytes=4)
        body_direction_view: GMemWrite[F32] | None = None
        if cutlass.const_expr(self.spec.width == 12):
            assert body_direction is not None
            body_direction_view = GMemWrite(body_direction, alignment_bytes=4)
        matrix_view: GMemReadWrite[F64] | None = None
        if cutlass.const_expr(self.spec.precision != 0):
            assert matrix is not None
            matrix_view = GMemReadWrite(matrix, alignment_bytes=8)
        work_view: GMemReadWrite[F32 | F64] | None = None
        if cutlass.const_expr(self.spec.precision != 0):
            assert work is not None
            work_view = GMemReadWrite(
                work, alignment_bytes=(8 if self.spec.precision == 64 else 4)
            )
        lever_view: GMemRead[F64] | None = None
        if cutlass.const_expr(self.spec.precision != 0):
            assert lever is not None
            lever_view = GMemRead(lever, alignment_bytes=8)
        rod_status_view: GMemWrite[I32] | None = None
        if cutlass.const_expr(self.spec.precision != 0):
            assert rod_status is not None
            rod_status_view = GMemWrite(rod_status, alignment_bytes=4)
        cells_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert cells is not None
            cells_view = GMemRead(cells, alignment_bytes=4)
        tangent_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert tangent is not None
            tangent_view = GMemRead(tangent, alignment_bytes=4)
        ints_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert ints is not None
            ints_view = GMemRead(ints, alignment_bytes=4)
        status_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert status is not None
            status_view = GMemRead(status, alignment_bytes=4)
        scalars_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert scalars is not None
            scalars_view = GMemRead(scalars, alignment_bytes=4)
        pressure_view: GMemRead[F32] | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert pressure is not None
            pressure_view = GMemRead(pressure, alignment_bytes=4)
        pressure_count_view: GMemRead[I32] | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert pressure_count is not None
            pressure_count_view = GMemRead(pressure_count, alignment_bytes=4)
        tangent_count = cutlass.Int32(0)
        pressure_size = cutlass.Int32(0)
        pressure_count_size = cutlass.Int32(0)
        rod_status_ptr: Pointer | None = None
        if cutlass.const_expr(self.spec.mpm):
            assert (
                tangent is not None
                and pressure is not None
                and pressure_count is not None
            )
            tangent_count = cutlass.Int32(cute.size(tangent))
            pressure_size = cutlass.Int32(cute.size(pressure))
            pressure_count_size = cutlass.Int32(cute.size(pressure_count))
        if cutlass.const_expr(self.spec.precision != 0):
            assert rod_status is not None
            rod_status_ptr = rod_status.iterator
        a = ResidentState(
            self.spec,
            layout_view,
            diagnostic_view,
            rows_view,
            meta_view,
            coeff_view,
            inv_view,
            rhs_view,
            solution_view,
            r_view,
            p_view,
            ap_view,
            z_view,
            sum_view,
            stats_view,
            history_view,
            image_view,
            counters_view,
            soft_result_view,
            basis_view,
            body_direction_view,
            matrix_view,
            work_view,
            lever_view,
            rod_status_view,
            cells_view,
            tangent_view,
            ints_view,
            status_view,
            scalars_view,
            pressure_view,
            pressure_count_view,
            sections,
            k,
            cached,
            longest,
            split,
            cap,
            embedded,
            grid_only,
            sparse,
            shell_rows,
            inner,
            forward,
            record,
            workers,
            dt,
            tolerance2,
            tangent_count,
            pressure_size,
            pressure_count_size,
            diagnostic.iterator,
            sum.iterator,
            stats.iterator,
            ap.iterator,
            rod_status_ptr,
        )
        self.kernel(a).launch(
            grid=(workers, 1, 1),
            block=(128, 1, 1),
            smem=1536 * (self.spec.precision // 8),
            cooperative=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(self, a: ResidentState) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        threads = a.workers * 128
        budget = a.inner - a.forward
        for i in cutlass.range(tid, 2 * a.inner + 1, threads):
            a.sum.store(0.0, i)
        if a.forward != 0 or a.record != 0:
            for i in cutlass.range(tid, 2 * a.inner + 6, threads):
                a.stats.store(0.0, i)
        if cutlass.const_expr(a.spec.mpm):
            shell_rows_active = a.shell_rows > 0
            if shell_rows_active:
                for i in cutlass.range(tid, 3 * (a.inner + 3), threads):
                    a.stats.store(0.0, 2 * a.inner + 6 + i)
        grid_sync()
        if cutlass.const_expr(a.spec.mpm):
            shell_rows_active = a.shell_rows > 0
            if shell_rows_active:
                grid_product.translation_diagonal(a, tid, threads)
        if a.forward != 0:
            vectors.seed(a, a.spec.precision != 0)
            grid_sync()
        step = cutlass.Int32(0)
        done = cutlass.Boolean(False)
        while not done:
            if step > 0 or a.forward != 0:
                it = budget if step == 0 else step - 1
                if cutlass.const_expr(a.spec.precision != 0):
                    rod.lift(a, False)
                    grid_sync()
                if cutlass.const_expr(a.spec.mpm):
                    energy = grid_product.product(
                        a, a.spec.lanes == 0, tid, threads, a.spec.width
                    )
                    vectors.reduce_state(energy, a, 2 * it + 1, False)
                else:
                    vectors.mesh_action(a, it, a.spec.width, a.spec.lanes)
                grid_sync()
                if cutlass.const_expr(a.spec.precision != 0):
                    rod.pull(a, it)
                    grid_sync()
            done = step == budget
            if done and a.forward == 0 and (a.record == 0) and (a.shell_rows == 0):
                vectors.finish_solution(a, step - 1)
            else:
                precondition(
                    a,
                    cutlass.Int32(step),
                    budget,
                    a.spec.width,
                    a.spec.mpm,
                    a.spec.precision != 0,
                )
                if cutlass.const_expr(a.spec.mpm):
                    shell_rows_active = a.shell_rows > 0
                    if shell_rows_active:
                        grid_product.translate(a, step, budget, tid, threads)
                        grid_sync()
                if a.record != 0:
                    done = done or (
                        cute.math.isfinite(a.stats.load(3))
                        and a.stats.load(4 + step) <= a.stats.load(3) * a.tolerance2
                    )
                    if done and tid == 0:
                        a.counters.store(a.counters.load(0) + 1, 0)
                        a.counters.store(a.counters.load(1) + step, 1)
                        a.counters.store(
                            a.counters.load(2) + cutlass.Int32(step < budget), 2
                        )
                if step != 0 or a.forward != 0:
                    vectors.direction(a, step, budget, done)
            grid_sync()
            step += 1
        if cutlass.const_expr(a.spec.mpm):
            shell_rows_active = a.shell_rows > 0
            if shell_rows_active:
                grid_product.finish_translation(a, step - 1, tid, threads)
                grid_sync()
        if cutlass.const_expr(a.spec.precision != 0):
            rod.lift(a, True)
            grid_sync()
        if cutlass.const_expr(not a.spec.mpm or a.spec.width == 12):
            vectors.publish_mesh(a, a.spec.width)
