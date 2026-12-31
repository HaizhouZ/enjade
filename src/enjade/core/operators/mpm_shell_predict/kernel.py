"""Predict the shell velocity under its applied load."""

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, CuteStreamLike, CuteTensorLike

from enjade.core.operators.mpm_shell_predict.spec import PredictSpec


@aot_kernel("solver_mpm_shell_predict")
class PredictKernel(CuteKernel[PredictSpec]):
    @classmethod
    def default_spec(cls) -> PredictSpec:
        return PredictSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="predict",
            tensors=(
                SymbolicTensorSpec(
                    "velocity", "float32", (SymDim("v0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("mass", "float32", (SymDim("m0"),), 4, "read"),
                SymbolicTensorSpec("load", "float32", (SymDim("l0"),), 4, "read"),
                SymbolicTensorSpec("residual", "float32", (SymDim("r0"),), 4, "write"),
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
        velocity: CuteTensorLike,
        mass: CuteTensorLike,
        load: CuteTensorLike,
        residual: CuteTensorLike,
        dt: Float32,
        h: Float32,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            workers,
            GMemReadWrite(velocity, alignment_bytes=4),
            GMemRead(mass, alignment_bytes=4),
            GMemRead(load, alignment_bytes=4),
            GMemWrite(residual, alignment_bytes=4),
            dt,
            h,
            cute.size(mass, mode=[0]),
        ).launch(grid=[workers, 1, 1], block=[128, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        velocity: GMemReadWrite[F32],
        mass: GMemRead[F32],
        load: GMemRead[F32],
        residual: GMemWrite[F32],
        dt: Float32,
        h: Float32,
        count: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for p in cutlass.range(tid, count, 128 * workers):
            x = load.load(3 * p)
            y = load.load(3 * p + 1)
            z = load.load(3 * p + 2)
            s = dt * dt / (h * mass.load(p))
            fraction = 1.0 / (1.0 + s * s * (x * x + y * y + z * z))
            for k in cutlass.range_constexpr(3):
                f = load.load(3 * p + k)
                impulse = fraction * f
                velocity.store(
                    velocity.load(3 * p + k) + dt * impulse / mass.load(p), 3 * p + k
                )
                residual.store(f - impulse, 3 * p + k)
