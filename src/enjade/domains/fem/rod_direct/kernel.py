"""Standalone Cosserat solve sharing the resident preconditioner's PCR stages."""

from __future__ import annotations

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.common import grid_sync
from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.core.operators.rod_pcg.common import factor, solve_levels
from enjade.core.operators.rod_pcg.spec import ChainSpec


@aot_kernel("solver_rod_direct")
@variants(ChainSpec("float32"), ChainSpec("float64"))
class DirectKernel(CuteKernel[ChainSpec]):
    @classmethod
    def default_spec(cls) -> ChainSpec:
        return ChainSpec("float64")

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=f"direct_{self.spec.precision}",
            tensors=(
                SymbolicTensorSpec(
                    "matrix",
                    "float64",
                    (SymDim("matrix_size"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "work",
                    self.spec.precision,
                    (SymDim("work_size"),),
                    4 if self.spec.precision == "float32" else 8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("flags"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        matrix: CuteTensorLike,
        work: CuteTensorLike,
        status: Addressable,
        sections: Int32,
        longest: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        coefficients: GMemRead[F64] = GMemRead(matrix, alignment_bytes=8)
        scratch: GMemReadWrite[F32 | F64] = GMemReadWrite(
            work, alignment_bytes=4 if self.spec.precision == "float32" else 8
        )
        flags: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(coefficients, scratch, flags, sections, longest, workers).launch(
            grid=(workers, 1, 1),
            block=(self.spec.threads, 1, 1),
            cooperative=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        matrix: GMemRead[F64],
        work: GMemReadWrite[F32 | F64],
        status: GMemWrite[I32],
        sections: Int32,
        longest: Int32,
        workers: Int32,
    ) -> None:
        warp = 4 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0] // 32
        scalar = (
            cutlass.Float32
            if cutlass.const_expr(self.spec.precision == "float32")
            else cutlass.Float64
        )
        factor(matrix, work, status, scalar, sections, warp, 4 * workers)
        grid_sync()
        solve_levels(work, status, scalar, sections, workers, longest, cutlass.Int32(0))
