"""Reduce plane time-of-impact and broadcast the accepted step."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, I64, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import Field
from enjade.interactions.contact.global_ccd_ops.components import AlphaMinimum
from enjade.interactions.contact.global_ccd_ops.spec import CcdSpec


@aot_kernel("global_ccd_begin")
class BeginKernel(CuteKernel[CcdSpec]):
    @classmethod
    def default_spec(cls) -> CcdSpec:
        return CcdSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="begin",
            tensors=(
                SymbolicTensorSpec(
                    "counters",
                    "int64",
                    (SymDim("worlds"), SymDim("columns")),
                    8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int) -> LaunchConfig:
        assert worlds > 0
        return LaunchConfig(grid=(worlds, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(self, counters: CuteTensorLike, stream: CuteStreamLike) -> None:
        view: GMemReadWrite[I64] = GMemReadWrite(counters, alignment_bytes=8)
        self.kernel(view).launch(
            grid=(cute.size(counters, mode=[0]), 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, counters: GMemReadWrite[I64]) -> None:
        world = cute.arch.block_idx()[0]
        counters.store(cute.arch.globaltimer(), (world, 6))


@aot_kernel("global_ccd_sweep")
class SweepKernel(CuteKernel[CcdSpec]):
    @classmethod
    def default_spec(cls) -> CcdSpec:
        return CcdSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="sweep",
            tensors=(
                SymbolicTensorSpec(
                    "ints",
                    "int32",
                    (SymDim("ints0"), SymDim("ints1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pos",
                    "float32",
                    (SymDim("pos0"), SymDim("pos1"), SymDim("pos2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "delta",
                    "float32",
                    (SymDim("delta0"), SymDim("delta1"), SymDim("delta2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "planes",
                    "float32",
                    (SymDim("planes0"), SymDim("planes1"), SymDim("planes2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "alpha",
                    "float32",
                    (SymDim("alpha0"), SymDim("alpha1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factors",
                    "float32",
                    (SymDim("factors0"), SymDim("factors1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bodies",
                    "float32",
                    (SymDim("bodies0"), SymDim("bodies1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "counters",
                    "int64",
                    (SymDim("counters0"), SymDim("counters1")),
                    8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, worlds: int = 1) -> LaunchConfig:
        assert n > 0 and worlds > 0
        return LaunchConfig(grid=((n + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        ints: CuteTensorLike,
        scalars: CuteTensorLike,
        pos: CuteTensorLike,
        delta: CuteTensorLike,
        planes: CuteTensorLike,
        alpha: Addressable,
        factors: CuteTensorLike,
        bodies: CuteTensorLike,
        counters: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        ints_view: GMemRead[I32] = GMemRead(ints, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        pos_view: GMemRead[F32] = GMemRead(pos, alignment_bytes=4)
        delta_view: GMemRead[F32] = GMemRead(delta, alignment_bytes=4)
        planes_view: GMemRead[F32] = GMemRead(planes, alignment_bytes=4)
        alpha_view: GMemReadWrite[F32] = GMemReadWrite(alpha, alignment_bytes=4)
        alpha_minimum = AlphaMinimum(self.spec, alpha.iterator)
        factors_view: GMemWrite[F32] = GMemWrite(factors, alignment_bytes=4)
        bodies_view: GMemWrite[F32] = GMemWrite(bodies, alignment_bytes=4)
        counters_view: GMemReadWrite[I64] = GMemReadWrite(counters, alignment_bytes=8)
        if cute.size(planes, mode=[1]) > 0:
            blocks = max(1, min(128, cute.ceil_div(cute.size(pos, mode=[1]), 128)))
            self._sweep(
                alpha_minimum,
                ints_view,
                scalars_view,
                pos_view,
                delta_view,
                planes_view,
                cute.size(pos, mode=[1]),
                cute.size(planes, mode=[1]),
            ).launch(
                grid=(blocks, cute.size(pos, mode=[0]), 1),
                block=(128, 1, 1),
                stream=stream,
            )
        self._broadcast(
            alpha_view,
            factors_view,
            bodies_view,
            counters_view,
            cute.size(counters, mode=[1]),
            cute.size(factors, mode=[1]),
            cute.size(bodies, mode=[1]),
        ).launch(
            grid=(
                cute.ceil_div(
                    max(cute.size(factors, mode=[1]), cute.size(bodies, mode=[1])), 128
                ),
                cute.size(pos, mode=[0]),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )
        if cute.size(counters, mode=[1]) > 0:
            self.kernel(counters_view).launch(
                grid=(cute.size(pos, mode=[0]), 1, 1), block=(1, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(self, counters: GMemReadWrite[I64]) -> None:
        world = cute.arch.block_idx()[0]
        counters.store(
            counters.load((world, 7))
            + (cute.arch.globaltimer() - counters.load((world, 6))),
            (world, 7),
        )

    @cute.kernel
    def _sweep(
        self,
        alpha_minimum: AlphaMinimum,
        ints: GMemRead[I32],
        scalars: GMemRead[F32],
        pos: GMemRead[F32],
        delta: GMemRead[F32],
        planes: GMemRead[F32],
        pos_extent1: Int32,
        planes_extent1: Int32,
    ) -> None:
        block, w, _ = cute.arch.block_idx()
        lane = block * 128 + cute.arch.thread_idx()[0]
        best = cutlass.Float32(1)
        n = pos_extent1
        for v in cutlass.range(lane, n, 128 * cute.arch.grid_dim()[0]):
            if (
                ints.load((w, Field.collision_vertex_mask)) == 0
                or ints.load((w, ints.load((w, Field.collision_vertex_mask)) + v)) != 0
            ):
                for p in cutlass.range(planes_extent1):
                    gap = -cutlass.Float64(planes.load((w, p, 7))) - cutlass.Float64(
                        scalars.load((w, ints.load((w, Field.collision_thickness)) + v))
                    )
                    speed = cutlass.Float64(0)
                    for k in cutlass.range_constexpr(3):
                        gap += cutlass.Float64(planes.load((w, p, k))) * pos.load(
                            (w, v, k)
                        )
                        speed += cutlass.Float64(planes.load((w, p, k))) * delta.load(
                            (w, v, k)
                        )
                    if speed < 0:
                        best = min(
                            best, cutlass.Float32(0.999 * max(0.0, gap / -speed))
                        )
        if best < 1:
            alpha_minimum.apply(3 * w + 2, best)

    @cute.kernel
    def _broadcast(
        self,
        alpha: GMemReadWrite[F32],
        factors: GMemWrite[F32],
        bodies: GMemWrite[F32],
        counters: GMemReadWrite[I64],
        counters_extent1: Int32,
        factors_extent1: Int32,
        bodies_extent1: Int32,
    ) -> None:
        block, w, _ = cute.arch.block_idx()
        j = block * 128 + cute.arch.thread_idx()[0]
        step = min(alpha.load((w, 0)), min(alpha.load((w, 1)), alpha.load((w, 2))))
        if j == 0 and counters_extent1 > 0:
            counters.store(counters.load((w, 0)) + 1, (w, 0))
            if step == 0:
                counters.store(counters.load((w, 1)) + 1, (w, 1))
            if step < 1:
                counters.store(counters.load((w, 2)) + 1, (w, 2))
                for k in cutlass.range_constexpr(3):
                    if alpha.load((w, k)) == step:
                        counters.store(counters.load((w, 3 + k)) + 1, (w, 3 + k))
        if j < factors_extent1:
            factors.store(step, (w, j))
        if j < bodies_extent1:
            bodies.store(step, (w, j))
