"""Local grid bounds for planes and mesh rows."""

from __future__ import annotations

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.domains.mpm.mpm_limits.common import mesh_bound, plane_bound
from enjade.domains.mpm.mpm_limits.components import AlphaMinimum
from enjade.domains.mpm.mpm_limits.spec import LimitsSpec


@aot_kernel("solver_mpm_limits_limits")
@variants(LimitsSpec(0), LimitsSpec(1), LimitsSpec(2), LimitsSpec(3), LimitsSpec(4))
class LimitsKernel(CuteKernel[LimitsSpec]):
    @classmethod
    def default_spec(cls) -> LimitsSpec:
        return LimitsSpec(0)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="limits",
            tensors=(
                SymbolicTensorSpec("mapped", "int32", (SymDim("mapped0"),), 4, "read"),
                SymbolicTensorSpec("ints", "int32", (SymDim("ints0"),), 4, "read"),
                SymbolicTensorSpec("w", "float32", (SymDim("w0"),), 4, "read"),
                SymbolicTensorSpec(
                    "alpha", "uint32", (SymDim("alpha0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("plane", "float32", (SymDim("plane0"),), 4, "read"),
                SymbolicTensorSpec(
                    "scalars", "float32", (SymDim("scalars0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "normal", "float32", (SymDim("normal0"),), 4, "read"
                ),
                SymbolicTensorSpec("coeff", "float32", (SymDim("coeff0"),), 4, "read"),
                SymbolicTensorSpec("q", "float32", (SymDim("q0"),), 4, "read"),
                SymbolicTensorSpec(
                    "delta", "float32", (SymDim("delta0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("state", "int32", (SymDim("state0"),), 4, "read"),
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
        cap: Int32,
        surface: Int32,
        planes: Int32,
        stride: Int32,
        capacity: Int32,
        normal_stride: Int32,
        gamma: Float32,
        mapped: CuteTensorLike,
        ints: CuteTensorLike,
        w: CuteTensorLike,
        alpha: Addressable,
        plane: CuteTensorLike,
        scalars: CuteTensorLike,
        normal: CuteTensorLike,
        coeff: CuteTensorLike,
        q: CuteTensorLike,
        delta: CuteTensorLike,
        state: CuteTensorLike,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        ints_view: GMemRead[I32] = GMemRead(ints, alignment_bytes=4)
        w_view: GMemRead[F32] = GMemRead(w, alignment_bytes=4)
        alpha_view: GMemReadWrite[U32] = GMemReadWrite(alpha, alignment_bytes=4)
        plane_view: GMemRead[F32] = GMemRead(plane, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        normal_view: GMemRead[F32] = GMemRead(normal, alignment_bytes=4)
        coeff_view: GMemRead[F32] = GMemRead(coeff, alignment_bytes=4)
        q_view: GMemRead[F32] = GMemRead(q, alignment_bytes=4)
        delta_view: GMemReadWrite[F32] = GMemReadWrite(delta, alignment_bytes=4)
        state_view: GMemRead[I32] = GMemRead(state, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        minimum = AlphaMinimum(self.spec, alpha.iterator)
        self.kernel(
            workers,
            cap,
            surface,
            planes,
            stride,
            capacity,
            normal_stride,
            gamma,
            mapped_view,
            ints_view,
            w_view,
            alpha_view,
            plane_view,
            scalars_view,
            normal_view,
            coeff_view,
            q_view,
            delta_view,
            state_view,
            status_view,
            minimum,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        cap: Int32,
        surface: Int32,
        planes: Int32,
        stride: Int32,
        capacity: Int32,
        normal_stride: Int32,
        gamma: Float32,
        mapped: GMemRead[I32],
        ints: GMemRead[I32],
        w: GMemRead[F32],
        alpha: GMemReadWrite[U32],
        plane: GMemRead[F32],
        scalars: GMemRead[F32],
        normal: GMemRead[F32],
        coeff: GMemRead[F32],
        q: GMemRead[F32],
        delta: GMemReadWrite[F32],
        state: GMemRead[I32],
        status: GMemWrite[I32],
        minimum: AlphaMinimum[LimitsSpec],
    ) -> None:
        minimum_view: GMemWrite[U32] = GMemWrite(minimum, alignment_bytes=4)
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        step = workers * 128
        if cutlass.const_expr(self.spec.stage == 0):
            for i in cutlass.range(tid, cap, step):
                alpha.store(cutlass.Float32(1.0).bitcast(cutlass.Uint32), i)
        elif cutlass.const_expr(self.spec.stage == 1):
            for i in cutlass.range(tid, surface, step):
                if state.load(state.load(Field.collision_vertex_mask) + cap + i) != 0:
                    plane_bound(
                        i,
                        cap,
                        planes,
                        stride,
                        gamma,
                        mapped,
                        ints,
                        w,
                        plane,
                        scalars,
                        q,
                        delta,
                        minimum_view,
                    )
        elif cutlass.const_expr(self.spec.stage == 2):
            live = ints.load(Field.candidate_count)
            if live < 0 or live > capacity:
                if tid == 0:
                    status.store(cutlass.Int32(32), 2)
            else:
                for i in cutlass.range(tid, live, step):
                    mesh_bound(
                        i,
                        cap,
                        surface,
                        normal_stride,
                        gamma,
                        mapped,
                        ints,
                        w,
                        normal,
                        coeff,
                        delta,
                        minimum_view,
                    )
        elif cutlass.const_expr(self.spec.stage == 3):
            for i in cutlass.range(tid, cap, step):
                for k in cutlass.range_constexpr(3):
                    delta.store(
                        delta.load(3 * i + k) * alpha.load(i).bitcast(cutlass.Float32),
                        3 * i + k,
                    )
        else:
            for i in cutlass.range(tid, surface, step):
                (d,) = local_arrays(1)
                d.fill(0.0)
                for j in cutlass.range_constexpr(4):
                    at = 4 * i + j
                    k = mapped.load(at)
                    if k >= 0:
                        for b in cutlass.range_constexpr(3):
                            d[b] += w.load(at) * delta.load(3 * k + b)
                for b in cutlass.range_constexpr(3):
                    delta.store(d[b], 3 * (cap + i) + b)
