"""Validate the shear and volumetric eigenvalues, including auxetic materials."""

from __future__ import annotations

from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike, IndexLike

from enjade.domains.fem.elasticity.spec import ElasticitySpec


@aot_kernel("elasticity")
@variants(ElasticitySpec(2), ElasticitySpec(3))
class ElasticityKernel(CuteKernel[ElasticitySpec]):
    @classmethod
    def default_spec(cls) -> ElasticitySpec:
        return ElasticitySpec()

    def aot_signature(self) -> AotSpec:
        n = SymDim("N")
        return AotSpec(
            name="membrane" if self.spec.dimension == 2 else "volume",
            tensors=(
                SymbolicTensorSpec(
                    "material",
                    "float32",
                    (n, SymDim("C")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "invalid",
                    "int32",
                    (n,),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        t = self.spec.threads
        return LaunchConfig(grid=((n + t - 1) // t, 1, 1), block=(t, 1, 1))

    @cute.jit
    def launch(
        self, material: CuteTensorLike, invalid: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        src: GMemRead[F32] = GMemRead(material, alignment_bytes=4)
        dst: GMemWrite[I32] = GMemWrite(invalid, alignment_bytes=4)
        n = material.shape[0]
        t = self.spec.threads
        if n > 0:
            self.kernel(src, dst, n).launch(
                grid=((n + t - 1) // t, 1, 1), block=(t, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(self, src: GMemRead[F32], dst: GMemWrite[I32], n: IndexLike) -> None:
        i = cute.arch.block_idx()[0] * self.spec.threads + cute.arch.thread_idx()[0]
        if i < n:
            mu, lam = src.load((i, 0)), src.load((i, 1))
            valid = cute.math.isfinite(mu) and cute.math.isfinite(lam) and mu >= 0
            valid = valid and lam >= -(2.0 / self.spec.dimension) * mu
            for j in cutlass.range_constexpr(2, 5 if self.spec.dimension == 2 else 3):
                v = src.load((i, j))
                valid = valid and cute.math.isfinite(v) and v >= 0
            dst.store(cutlass.Int32(0 if valid else 1), i)
