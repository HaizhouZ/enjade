"""Sort reverse multihop lists with one warp per row."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, CuteStreamLike, CuteTensorLike

from enjade.solver.preconditioner.multihop_sort.spec import MultihopSortSpec


@aot_kernel("solver_multihop_sort_reverse")
class SortReverseKernel(CuteKernel[MultihopSortSpec]):
    @classmethod
    def default_spec(cls) -> MultihopSortSpec:
        return MultihopSortSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_multihop_sort_reverse",
            tensors=(
                SymbolicTensorSpec(
                    "index",
                    "int32",
                    (SymDim("index0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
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
        index: CuteTensorLike,
        width: Int32,
        n: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        index_view: GMemReadWrite[I32] = GMemReadWrite(index, alignment_bytes=4)
        self.kernel(index_view, width, n, workers).launch(
            grid=(workers, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, index: GMemReadWrite[I32], width: Int32, n: Int32, workers: Int32
    ) -> None:
        thread = cute.arch.thread_idx()[0]
        lane = thread % 32
        for i in cutlass.range(
            4 * cute.arch.block_idx()[0] + thread // 32, n, 4 * workers
        ):
            row = 1 + i * (66 + width)
            count = min(index.load(row + 1), 64)
            if count > 1:
                offset = row + 2 + width
                a = index.load(offset + lane) if lane < count else -1
                b = index.load(offset + lane + 32) if lane + 32 < count else -1
                ra, rb = (cutlass.Int32(0), cutlass.Int32(0))
                for k in cutlass.range(min(count, 32)):
                    x = cute.arch.shuffle_sync(a, k)
                    ra += cutlass.Int32(x < a)
                    rb += cutlass.Int32(x < b)
                for k in cutlass.range(max(0, count - 32)):
                    x = cute.arch.shuffle_sync(b, k)
                    ra += cutlass.Int32(x < a)
                    rb += cutlass.Int32(x < b)
                cute.arch.sync_warp()
                if lane < count:
                    index.store(a, offset + ra)
                if lane + 32 < count:
                    index.store(b, offset + rb)
