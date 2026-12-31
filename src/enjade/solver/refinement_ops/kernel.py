"""Affine body load for refinement."""

from cutlass.cute import Float32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.solver.refinement_ops.spec import RefinementSpec


@aot_kernel("refinement_body_load")
class BodyLoadKernel(CuteKernel[RefinementSpec]):
    @classmethod
    def default_spec(cls) -> RefinementSpec:
        return RefinementSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="refinement_body_load",
            tensors=(
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (SymDim("pose0"), SymDim("pose1"), SymDim("pose2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "target",
                    "float32",
                    (SymDim("target0"), SymDim("target1"), SymDim("target2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "params",
                    "float32",
                    (SymDim("params0"), SymDim("params1"), SymDim("params2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "basis",
                    "float32",
                    (
                        SymDim("basis0"),
                        SymDim("basis1"),
                        SymDim("basis2"),
                        SymDim("basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mode",
                    "int32",
                    (SymDim("mode0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"), SymDim("rhs1"), SymDim("rhs2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, worlds: int) -> LaunchConfig:
        assert n > 0 and worlds > 0
        return LaunchConfig(grid=(n, worlds, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        pose: CuteTensorLike,
        target: CuteTensorLike,
        params: CuteTensorLike,
        basis: CuteTensorLike,
        mode: CuteTensorLike,
        rhs: CuteTensorLike,
        inv_dt2: Float32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(pose, mode=[1])
        pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
        target_view: GMemRead[F32] = GMemRead(target, alignment_bytes=4)
        params_view: GMemRead[F32] = GMemRead(params, alignment_bytes=4)
        basis_view: GMemRead[F32] = GMemRead(basis, alignment_bytes=4)
        mode_view: GMemRead[I32] = GMemRead(mode, alignment_bytes=4)
        rhs_view: GMemWrite[F32] = GMemWrite(rhs, alignment_bytes=4)
        self.kernel(
            pose_view,
            target_view,
            params_view,
            basis_view,
            mode_view,
            rhs_view,
            inv_dt2,
        ).launch(
            grid=(n, cute.size(pose, mode=[0]), 1), block=(32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        pose: GMemRead[F32],
        target: GMemRead[F32],
        params: GMemRead[F32],
        basis: GMemRead[F32],
        mode: GMemRead[I32],
        rhs: GMemWrite[F32],
        inv_dt2: Float32,
    ) -> None:
        body, w, _ = cute.arch.block_idx()
        col = cute.arch.thread_idx()[0]
        if col < 12 and mode.load(body) == 0:
            load = cutlass.Float64(0)
            trace = (
                params.load((w, body, 1))
                + params.load((w, body, 5))
                + params.load((w, body, 9))
            )
            for i in cutlass.range_constexpr(3):
                load -= (
                    cutlass.Float64(basis.load((w, body, i, col)))
                    * params.load((w, body, 0))
                    * inv_dt2
                    * (pose.load((w, body, i)) - target.load((w, body, i)))
                )
                for j in cutlass.range_constexpr(3):
                    f = cutlass.Float64(0)
                    for k in cutlass.range_constexpr(3):
                        moment = 0.5 * trace * cutlass.Float32(j == k) - params.load(
                            (w, body, 1 + 3 * j + k)
                        )
                        f -= (
                            cutlass.Float64(moment)
                            * inv_dt2
                            * (
                                pose.load((w, body, 3 + 3 * k + i))
                                - target.load((w, body, 3 + 3 * k + i))
                            )
                        )
                        gram = cutlass.Float32(-cutlass.Float32(j == k))
                        for h in cutlass.range_constexpr(3):
                            gram += pose.load((w, body, 3 + 3 * j + h)) * pose.load(
                                (w, body, 3 + 3 * k + h)
                            )
                        f -= (
                            4.0
                            * cutlass.Float64(params.load((w, body, 10)))
                            * pose.load((w, body, 3 + 3 * k + i))
                            * gram
                        )
                    load += (
                        cutlass.Float64(basis.load((w, body, 3 + 3 * j + i, col))) * f
                    )
            rhs.store(cutlass.Float32(load), (w, body, col))
