"""MPM constitutive recovery kernels."""

from __future__ import annotations

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import determinant
from enjade.backend.views.common import local_arrays
from enjade.domains.mpm.mpm_constitutive.common import norm2, project, recover
from enjade.domains.mpm.mpm_constitutive.spec import StableReturnSpec


@aot_kernel("solver_mpm_constitutive_stable_return")
@variants(StableReturnSpec(True), StableReturnSpec(False))
class StableReturnKernel(CuteKernel[StableReturnSpec]):
    @classmethod
    def default_spec(cls) -> StableReturnSpec:
        return StableReturnSpec(True)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="stable_return",
            tensors=(
                SymbolicTensorSpec(
                    "history", "float32", (SymDim("history0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("param", "float32", (SymDim("param0"),), 4, "read"),
                SymbolicTensorSpec(
                    "plastic", "float32", (SymDim("plastic0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("skip", "int32", (SymDim("skip0"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "accum", "float32", (SymDim("accum0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        workers: Int32,
        history: CuteTensorLike,
        param: CuteTensorLike,
        plastic: CuteTensorLike,
        skip: CuteTensorLike,
        accum: CuteTensorLike,
        plasticity: Int32,
        limit: Float32,
        tension: Float32,
        slope: Float32,
        hardening: Float32,
        tensile: Float32,
        dilation: Float32,
        cap: Float32,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        history_view: GMemReadWrite[F32] = GMemReadWrite(history, alignment_bytes=4)
        param_view: GMemRead[F32] = GMemRead(param, alignment_bytes=4)
        plastic_view: GMemReadWrite[F32] = GMemReadWrite(plastic, alignment_bytes=4)
        skip_view: GMemReadWrite[I32] = GMemReadWrite(skip, alignment_bytes=4)
        accum_view: GMemReadWrite[F32] = GMemReadWrite(accum, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            workers,
            history_view,
            param_view,
            plastic_view,
            skip_view,
            accum_view,
            plasticity,
            limit,
            tension,
            slope,
            hardening,
            tensile,
            dilation,
            cap,
            status_view,
            cute.size(skip, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        history: GMemReadWrite[F32],
        param: GMemRead[F32],
        plastic: GMemReadWrite[F32],
        skip: GMemReadWrite[I32],
        accum: GMemReadWrite[F32],
        plasticity: Int32,
        limit: Float32,
        tension: Float32,
        slope: Float32,
        hardening: Float32,
        tensile: Float32,
        dilation: Float32,
        cap: Float32,
        status: GMemWrite[I32],
        skip_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for p in cutlass.range(tid, skip_extent0, workers * 128):
            if cutlass.const_expr(self.spec.prepare):
                skip.store(0, p)
            f, out = local_arrays(2, (3, 3))
            for i in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(3):
                    f[i, j] = history.load(9 * p + 3 * i + j)
            jac = cutlass.Float32(determinant(f))
            write = cutlass.Boolean(False)
            if not cute.math.isfinite(norm2(f)) or not abs(jac) < 10000000000.0:
                status.store(cutlass.Int32(4), 0)
            elif jac <= 1e-08:
                if cutlass.const_expr(self.spec.prepare):
                    skip.store(1, p)
                recover(f, out, param.load(0), param.load(0) + param.load(1))
                write = cutlass.Float32(
                    determinant(out)
                ) > 1e-08 and cute.math.isfinite(norm2(out))
                if not write:
                    status.store(cutlass.Int32(4), 0)
            elif cutlass.const_expr(not self.spec.prepare):
                plasticity_active = plasticity != 0 and skip.load(p) == 0
                if plasticity_active:
                    changed, jp, increment = project(
                        f,
                        out,
                        jac,
                        param,
                        plastic.load(p),
                        accum.load(p),
                        limit,
                        tension,
                        slope,
                        hardening,
                        tensile,
                        dilation,
                        cap,
                    )
                    if changed:
                        write = (
                            jp > 0.0
                            and cute.math.isfinite(jp)
                            and (cutlass.Float32(determinant(out)) > 0.0)
                            and cute.math.isfinite(norm2(out))
                        )
                        if write:
                            plastic.store(jp, p)
                            accum.store(accum.load(p) + increment, p)
                        else:
                            status.store(cutlass.Int32(4), 0)
            if write:
                for i in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        history.store(out[i, j], 9 * p + 3 * i + j)
