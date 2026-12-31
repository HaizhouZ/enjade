"""BVH8 refits and monotone expansion on the existing search schedule."""

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.features.components import MotionBoundsData
from enjade.solver.hybrid_dat.refit.common import (
    dirty_leaf,
    grow_leaf_geometry,
    grow_path,
    refit_leaf,
    wide_parent,
)
from enjade.solver.hybrid_dat.refit.components import AncestorUpdates
from enjade.solver.hybrid_dat.refit.spec import (
    GrowthSpec,
    HierarchySpec,
    LeafSpec,
    WideSpec,
)


@aot_kernel("contact_dat_search_wide_parents")
class WideParentsKernel(CuteKernel[HierarchySpec]):
    @classmethod
    def default_spec(cls) -> HierarchySpec:
        return HierarchySpec(
            128,
        )

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="wide_parents",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Parents",
                    "int32",
                    (
                        SymDim("arg_Parents_d0"),
                        SymDim("arg_Parents_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Levels",
                    "int32",
                    (
                        SymDim("arg_Levels_d0"),
                        SymDim("arg_Levels_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Wide",
                    "int32",
                    (
                        SymDim("arg_Wide_d0"),
                        SymDim("arg_Wide_d1"),
                        SymDim("arg_Wide_d2"),
                        SymDim("arg_Wide_d3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, items: int, worlds: int = 1) -> LaunchConfig:
        assert items > 0 and worlds > 0
        return LaunchConfig(grid=((items + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_Parents: CuteTensorLike,
        arg_Levels: CuteTensorLike,
        arg_Wide: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        arg_Parents_view: GMemWrite[I32] = GMemWrite(arg_Parents, alignment_bytes=4)
        arg_Levels_view: GMemRead[I32] = GMemRead(arg_Levels, alignment_bytes=4)
        arg_Wide_view: GMemRead[I32] = GMemRead(arg_Wide, alignment_bytes=4)
        if (
            cute.ceil_div(cute.size(arg_Levels, mode=[1]), 128) > 0
            and cute.size(arg_Levels, mode=[0]) > 0
        ):
            self.kernel(
                arg_Parents_view,
                arg_Levels_view,
                arg_Wide_view,
                cute.size(arg_Levels, mode=[1]),
            ).launch(
                grid=(
                    cute.ceil_div(cute.size(arg_Levels, mode=[1]), 128),
                    cute.size(arg_Levels, mode=[0]),
                    1,
                ),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_Parents: GMemWrite[I32],
        arg_Levels: GMemRead[I32],
        arg_Wide: GMemRead[I32],
        arg_Levels_d1: Int32,
    ) -> None:
        "Only reachable internal nodes own children in the collapsed topology."
        block, w, _ = cute.arch.block_idx()
        index = block * self.spec.threads + cute.arch.thread_idx()[0]
        if index < arg_Levels_d1:
            node = arg_Levels.load((w, index))
            for lane in cutlass.range_constexpr(8):
                child = arg_Wide.load((w, node, 0, lane))
                if child >= 0:
                    arg_Parents.store(node, (w, child))


@aot_kernel("contact_dat_search_refit_levels")
class RefitLevelsKernel(CuteKernel[HierarchySpec]):
    @classmethod
    def default_spec(cls) -> HierarchySpec:
        return HierarchySpec(
            128,
        )

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="refit_levels",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Bounds",
                    "float32",
                    (
                        SymDim("arg_Bounds_d0"),
                        SymDim("arg_Bounds_d1"),
                        SymDim("arg_Bounds_d2"),
                        SymDim("arg_Bounds_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Wide",
                    "int32",
                    (
                        SymDim("arg_Wide_d0"),
                        SymDim("arg_Wide_d1"),
                        SymDim("arg_Wide_d2"),
                        SymDim("arg_Wide_d3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Levels",
                    "int32",
                    (
                        SymDim("arg_Levels_d0"),
                        SymDim("arg_Levels_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_LevelRanges",
                    "int32",
                    (
                        SymDim("arg_LevelRanges_d0"),
                        SymDim("arg_LevelRanges_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, items: int, worlds: int = 1) -> LaunchConfig:
        assert items > 0 and worlds > 0
        return LaunchConfig(grid=(items, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_Bounds: CuteTensorLike,
        arg_Wide: CuteTensorLike,
        arg_Levels: CuteTensorLike,
        arg_LevelRanges: CuteTensorLike,
        first: Int32,
        end: Int32,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_Bounds_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_Bounds, alignment_bytes=4
        )
        arg_Wide_view: GMemRead[I32] = GMemRead(arg_Wide, alignment_bytes=4)
        arg_Levels_view: GMemRead[I32] = GMemRead(arg_Levels, alignment_bytes=4)
        arg_LevelRanges_view: GMemRead[I32] = GMemRead(
            arg_LevelRanges, alignment_bytes=4
        )
        self.kernel(
            arg_Bounds_view,
            arg_Wide_view,
            arg_Levels_view,
            arg_LevelRanges_view,
            first,
            end,
            jobs,
        ).launch(
            grid=(jobs, cute.size(arg_Bounds, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemReadWrite[F32],
        arg_Wide: GMemRead[I32],
        arg_Levels: GMemRead[I32],
        arg_LevelRanges: GMemRead[I32],
        first: Int32,
        end: Int32,
        jobs: Int32,
    ) -> None:
        "One global level per launch until the remaining levels fit a single block."
        bx, w, _ = cute.arch.block_idx()
        groups = cute.arch.block_dim()[0] // 8
        item = bx * groups + cute.arch.thread_idx()[0] // 8
        bounds = arg_Bounds.slice((w, None, None, None))
        wide = arg_Wide.load((w, None, None, None))

        # One global level per launch until the rest fits in one block.
        for level in cutlass.range(first, end):
            count, start = (
                arg_LevelRanges.load((level, 0)),
                arg_LevelRanges.load((level, 1)),
            )
            for i in cutlass.range(item, count, jobs * groups):
                wide_parent(
                    bounds.load((None, None, None)),
                    None,
                    wide,
                    arg_Levels.load((w, start + i)),
                    bounds,
                    None,
                    0,
                    False,
                )
            cute.arch.sync_threads()


@aot_kernel("contact_dat_search_refit_leaves")
@variants(
    LeafSpec(0, False, False, False),
    LeafSpec(0, True, False, False),
    LeafSpec(0, True, True, False),
    LeafSpec(1, False, False, False),
    LeafSpec(1, True, False, False),
    LeafSpec(1, True, True, False),
    LeafSpec(0, True, False, True),
    LeafSpec(1, True, False, True),
)
class RefitLeavesKernel(CuteKernel[LeafSpec]):
    @classmethod
    def default_spec(cls) -> LeafSpec:
        return LeafSpec(0, False, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="refit_leaves",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Bounds",
                    "float32",
                    (
                        SymDim("arg_Bounds_d0"),
                        SymDim("arg_Bounds_d1"),
                        SymDim("arg_Bounds_d2"),
                        SymDim("arg_Bounds_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Dop",
                    "float32",
                    (
                        SymDim("arg_Dop_d0"),
                        SymDim("arg_Dop_d1"),
                        SymDim("arg_Dop_d2"),
                        SymDim("arg_Dop_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Leaf",
                    "int32",
                    (
                        SymDim("arg_Leaf_d0"),
                        SymDim("arg_Leaf_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Tree",
                    "int32",
                    (
                        SymDim("arg_Tree_d0"),
                        SymDim("arg_Tree_d1"),
                        SymDim("arg_Tree_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_query_sizes",
                    "int32",
                    (SymDim("arg_data_query_sizes_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_search_delta",
                    "float32",
                    (
                        SymDim("arg_data_search_delta_d0"),
                        SymDim("arg_data_search_delta_d1"),
                        SymDim("arg_data_search_delta_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions_d0"),
                        SymDim("arg_integration_positions_d1"),
                        SymDim("arg_integration_positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars_d0"),
                        SymDim("arg_integration_scalars_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, items: int, worlds: int = 1) -> LaunchConfig:
        assert items > 0 and worlds > 0
        return LaunchConfig(grid=((items + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_Bounds: CuteTensorLike,
        arg_Dop: CuteTensorLike,
        arg_Leaf: CuteTensorLike,
        arg_Tree: CuteTensorLike,
        arg_data_query_sizes: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        predict: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_Bounds_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_Bounds, alignment_bytes=4
        )
        arg_Dop_view: GMemReadWrite[F32] = GMemReadWrite(arg_Dop, alignment_bytes=4)
        arg_Leaf_view: GMemRead[I32] = GMemRead(arg_Leaf, alignment_bytes=4)
        arg_Tree_view: GMemRead[I32] = GMemRead(arg_Tree, alignment_bytes=4)
        arg_data_query_sizes_view: GMemWrite[I32] = GMemWrite(
            arg_data_query_sizes, alignment_bytes=4
        )
        arg_data_search_delta_view: GMemRead[F32] = GMemRead(
            arg_data_search_delta, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        self.kernel(
            arg_Bounds_view,
            arg_Dop_view,
            arg_Leaf_view,
            arg_Tree_view,
            arg_data_query_sizes_view,
            arg_data_search_delta_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            predict,
            cute.size(arg_Leaf, mode=[1]),
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_Leaf, mode=[1]), 128),
                cute.size(arg_Leaf, mode=[0]),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemReadWrite[F32],
        arg_Dop: GMemReadWrite[F32],
        arg_Leaf: GMemRead[I32],
        arg_Tree: GMemRead[I32],
        arg_data_query_sizes: GMemWrite[I32],
        arg_data_search_delta: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        predict: Int32,
        arg_Leaf_d1: Int32,
    ) -> None:
        kind = cutlass.const_expr(self.spec.kind)
        curved = cutlass.const_expr(self.spec.curved)
        analytic = cutlass.const_expr(self.spec.analytic)
        body_box = cutlass.const_expr(self.spec.body_box)
        bx, w, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        if bx == 0 and tid == 0:
            arg_data_query_sizes.store(0, w)
        item = bx * cute.arch.block_dim()[0] + tid
        if item < arg_Leaf_d1:
            node = arg_Leaf.load((w, item))
            state = MotionBoundsData(
                arg_integration_integers.load((w, None)),
                arg_data_search_delta.load((None, None, None)),
                w,
                curved,
                analytic,
            )
            refit_leaf(
                state,
                node,
                kind,
                arg_Tree.load((w, node, 3)),
                arg_Bounds.load((w, None, None, None)),
                arg_Dop,
                arg_integration_positions.load((w, None, None)),
                arg_integration_scalars.load((w, None)),
                predict,
                body_box,
            )


@aot_kernel("contact_dat_search_refit_wide")
@variants(
    WideSpec(0, False, False, True, False),
    WideSpec(0, False, False, False, False),
    WideSpec(0, True, False, True, False),
    WideSpec(0, True, False, False, False),
    WideSpec(0, True, True, True, False),
    WideSpec(0, True, True, False, False),
    WideSpec(1, False, False, True, False),
    WideSpec(1, False, False, False, False),
    WideSpec(1, True, False, True, False),
    WideSpec(1, True, False, False, False),
    WideSpec(1, True, True, True, False),
    WideSpec(1, True, True, False, False),
    WideSpec(0, True, False, True, True),
    WideSpec(1, True, False, True, True),
)
class RefitWideKernel(CuteKernel[WideSpec]):
    @classmethod
    def default_spec(cls) -> WideSpec:
        return WideSpec(0, False, False, True, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="refit_wide",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Bounds",
                    "float32",
                    (
                        SymDim("arg_Bounds_d0"),
                        SymDim("arg_Bounds_d1"),
                        SymDim("arg_Bounds_d2"),
                        SymDim("arg_Bounds_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Dop",
                    "float32",
                    (
                        SymDim("arg_Dop_d0"),
                        SymDim("arg_Dop_d1"),
                        SymDim("arg_Dop_d2"),
                        SymDim("arg_Dop_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Leaf",
                    "int32",
                    (
                        SymDim("arg_Leaf_d0"),
                        SymDim("arg_Leaf_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_LevelRanges",
                    "int32",
                    (
                        SymDim("arg_LevelRanges_d0"),
                        SymDim("arg_LevelRanges_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Levels",
                    "int32",
                    (
                        SymDim("arg_Levels_d0"),
                        SymDim("arg_Levels_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Tree",
                    "int32",
                    (
                        SymDim("arg_Tree_d0"),
                        SymDim("arg_Tree_d1"),
                        SymDim("arg_Tree_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Wide",
                    "int32",
                    (
                        SymDim("arg_Wide_d0"),
                        SymDim("arg_Wide_d1"),
                        SymDim("arg_Wide_d2"),
                        SymDim("arg_Wide_d3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_control",
                    "int32",
                    (
                        SymDim("arg_data_control_d0"),
                        SymDim("arg_data_control_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_node_dirty",
                    "int32",
                    (
                        SymDim("arg_data_node_dirty_d0"),
                        SymDim("arg_data_node_dirty_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_query_sizes",
                    "int32",
                    (SymDim("arg_data_query_sizes_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_search_delta",
                    "float32",
                    (
                        SymDim("arg_data_search_delta_d0"),
                        SymDim("arg_data_search_delta_d1"),
                        SymDim("arg_data_search_delta_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_vertex_dirty",
                    "int32",
                    (
                        SymDim("arg_data_vertex_dirty_d0"),
                        SymDim("arg_data_vertex_dirty_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions_d0"),
                        SymDim("arg_integration_positions_d1"),
                        SymDim("arg_integration_positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_scalars",
                    "float32",
                    (
                        SymDim("arg_integration_scalars_d0"),
                        SymDim("arg_integration_scalars_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, items: int, worlds: int = 1) -> LaunchConfig:
        assert items > 0 and worlds > 0
        return LaunchConfig(
            grid=(worlds, 1, 1), block=(128, 1, 1), smem_bytes=28 * items
        )

    @cute.jit
    def launch(
        self,
        arg_Bounds: CuteTensorLike,
        arg_Dop: CuteTensorLike,
        arg_Leaf: CuteTensorLike,
        arg_LevelRanges: CuteTensorLike,
        arg_Levels: CuteTensorLike,
        arg_Tree: CuteTensorLike,
        arg_Wide: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_node_dirty: CuteTensorLike,
        arg_data_query_sizes: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        node_offset: Int32,
        slack: Float32,
        predict: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_Bounds_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_Bounds, alignment_bytes=4
        )
        arg_Dop_view: GMemReadWrite[F32] = GMemReadWrite(arg_Dop, alignment_bytes=4)
        arg_Leaf_view: GMemRead[I32] = GMemRead(arg_Leaf, alignment_bytes=4)
        arg_LevelRanges_view: GMemRead[I32] = GMemRead(
            arg_LevelRanges, alignment_bytes=4
        )
        arg_Levels_view: GMemRead[I32] = GMemRead(arg_Levels, alignment_bytes=4)
        arg_Tree_view: GMemRead[I32] = GMemRead(arg_Tree, alignment_bytes=4)
        arg_Wide_view: GMemRead[I32] = GMemRead(arg_Wide, alignment_bytes=4)
        arg_data_control_view: GMemRead[I32] = GMemRead(
            arg_data_control, alignment_bytes=4
        )
        arg_data_node_dirty_view: GMemWrite[I32] = GMemWrite(
            arg_data_node_dirty, alignment_bytes=4
        )
        arg_data_query_sizes_view: GMemWrite[I32] = GMemWrite(
            arg_data_query_sizes, alignment_bytes=4
        )
        arg_data_search_delta_view: GMemRead[F32] = GMemRead(
            arg_data_search_delta, alignment_bytes=4
        )
        arg_data_vertex_dirty_view: GMemRead[I32] = GMemRead(
            arg_data_vertex_dirty, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        self.kernel(
            arg_Bounds_view,
            arg_Dop_view,
            arg_Leaf_view,
            arg_LevelRanges_view,
            arg_Levels_view,
            arg_Tree_view,
            arg_Wide_view,
            arg_data_control_view,
            arg_data_node_dirty_view,
            arg_data_query_sizes_view,
            arg_data_search_delta_view,
            arg_data_vertex_dirty_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            node_offset,
            slack,
            predict,
            cute.size(arg_Tree, mode=[1]),
            cute.size(arg_Leaf, mode=[1]),
            cute.size(arg_LevelRanges, mode=[0]),
        ).launch(
            grid=(cute.size(arg_Tree, mode=[0]), 1, 1),
            block=(128, 1, 1),
            smem=cute.size(arg_Tree, mode=[1]) * 28,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemReadWrite[F32],
        arg_Dop: GMemReadWrite[F32],
        arg_Leaf: GMemRead[I32],
        arg_LevelRanges: GMemRead[I32],
        arg_Levels: GMemRead[I32],
        arg_Tree: GMemRead[I32],
        arg_Wide: GMemRead[I32],
        arg_data_control: GMemRead[I32],
        arg_data_node_dirty: GMemWrite[I32],
        arg_data_query_sizes: GMemWrite[I32],
        arg_data_search_delta: GMemRead[F32],
        arg_data_vertex_dirty: GMemRead[I32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        node_offset: Int32,
        slack: Float32,
        predict: Int32,
        arg_Tree_d1: Int32,
        arg_Leaf_d1: Int32,
        arg_LevelRanges_d0: Int32,
    ) -> None:
        kind = cutlass.const_expr(self.spec.kind)
        curved = cutlass.const_expr(self.spec.curved)
        analytic = cutlass.const_expr(self.spec.analytic)
        reset = cutlass.const_expr(self.spec.reset)
        body_box = cutlass.const_expr(self.spec.body_box)
        "Fuse leaf geometry and all BVH8 levels when one block can hold the tree."
        w = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        threads = cute.arch.block_dim()[0]
        nodes = arg_Tree_d1

        # One in-place tree per CTA. Parent and child slots are disjoint.
        base = cute.arch.get_dyn_smem(cutlass.Float32)
        box = cute.make_tensor(base, cute.make_layout((nodes, 2, 3), stride=(6, 3, 1)))
        flags = cute.make_tensor(
            cute.arch.get_dyn_smem(cutlass.Int32) + 6 * nodes,
            cute.make_layout((nodes,)),
        )
        bounds = arg_Bounds.slice((w, None, None, None))
        dirty_nodes = arg_data_node_dirty.slice((w, None))
        wide = arg_Wide.load((w, None, None, None))
        I = arg_integration_integers.load((w, None))
        Q = arg_integration_positions.load((w, None, None))
        F = arg_integration_scalars.load((w, None))
        state = MotionBoundsData(
            I, arg_data_search_delta.load((None, None, None)), w, curved, analytic
        )
        if tid == 0:
            arg_data_query_sizes.store(0, w)
        if reset or arg_data_control.load((w, 0)) != 0:
            for item in cutlass.range(tid, arg_Leaf_d1, threads):
                node = arg_Leaf.load((w, item))
                primitive = arg_Tree.load((w, node, 3))
                dirty = cutlass.Int32(0)
                if cutlass.const_expr(reset):
                    refit_leaf(
                        state,
                        node,
                        kind,
                        primitive,
                        box,
                        arg_Dop,
                        Q,
                        F,
                        predict,
                        body_box,
                    )
                else:
                    for k in cutlass.range_constexpr(3):
                        box[node, 0, k] = bounds.load((node, 0, k))
                        box[node, 1, k] = bounds.load((node, 1, k))
                    dirty = dirty_leaf(
                        state,
                        kind,
                        primitive,
                        arg_data_vertex_dirty=arg_data_vertex_dirty,
                    )
                    if dirty != 0:
                        lo, hi = local_arrays(2)
                        grow_leaf_geometry(
                            state,
                            node,
                            kind,
                            primitive,
                            lo,
                            hi,
                            slack,
                            body_box,
                            box,
                            arg_Dop,
                            arg_integration_positions.load((None, None, None)),
                        )
                        dirty_nodes.store(dirty, node_offset + node)
                    flags[node] = dirty
                if reset or dirty != 0:
                    for k in cutlass.range_constexpr(3):
                        bounds.store(box[node, 0, k], (node, 0, k))
                        bounds.store(box[node, 1, k], (node, 1, k))

            # Each level reads completed children and writes only its own nodes.
            for level in cutlass.range(arg_LevelRanges_d0):
                cute.arch.sync_threads()
                count, start = (
                    arg_LevelRanges.load((level, 0)),
                    arg_LevelRanges.load((level, 1)),
                )
                for group in cutlass.range(tid // 8, count, threads // 8):
                    node = arg_Levels.load((w, start + group))
                    wide_parent(
                        box,
                        None if reset else flags,
                        wide,
                        node,
                        bounds,
                        dirty_nodes,
                        node_offset,
                        True,
                    )


@aot_kernel("contact_dat_search_grow_leaves")
@variants(
    GrowthSpec(0, False, False),
    GrowthSpec(0, True, False),
    GrowthSpec(0, True, True),
    GrowthSpec(1, False, False),
    GrowthSpec(1, True, False),
    GrowthSpec(1, True, True),
)
class GrowLeavesKernel(CuteKernel[GrowthSpec]):
    @classmethod
    def default_spec(cls) -> GrowthSpec:
        return GrowthSpec(0, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="grow_leaves",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Bounds",
                    "float32",
                    (
                        SymDim("arg_Bounds_d0"),
                        SymDim("arg_Bounds_d1"),
                        SymDim("arg_Bounds_d2"),
                        SymDim("arg_Bounds_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Dop",
                    "float32",
                    (
                        SymDim("arg_Dop_d0"),
                        SymDim("arg_Dop_d1"),
                        SymDim("arg_Dop_d2"),
                        SymDim("arg_Dop_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Leaf",
                    "int32",
                    (
                        SymDim("arg_Leaf_d0"),
                        SymDim("arg_Leaf_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Tree",
                    "int32",
                    (
                        SymDim("arg_Tree_d0"),
                        SymDim("arg_Tree_d1"),
                        SymDim("arg_Tree_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_control",
                    "int32",
                    (
                        SymDim("arg_data_control_d0"),
                        SymDim("arg_data_control_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_node_dirty",
                    "int32",
                    (
                        SymDim("arg_data_node_dirty_d0"),
                        SymDim("arg_data_node_dirty_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_query_sizes",
                    "int32",
                    (SymDim("arg_data_query_sizes_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_search_delta",
                    "float32",
                    (
                        SymDim("arg_data_search_delta_d0"),
                        SymDim("arg_data_search_delta_d1"),
                        SymDim("arg_data_search_delta_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_vertex_dirty",
                    "int32",
                    (
                        SymDim("arg_data_vertex_dirty_d0"),
                        SymDim("arg_data_vertex_dirty_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions_d0"),
                        SymDim("arg_integration_positions_d1"),
                        SymDim("arg_integration_positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, items: int, worlds: int = 1) -> LaunchConfig:
        assert items > 0 and worlds > 0
        return LaunchConfig(grid=((items + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_Bounds: Addressable,
        arg_Dop: CuteTensorLike,
        arg_Leaf: CuteTensorLike,
        arg_Tree: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_node_dirty: Addressable,
        arg_data_query_sizes: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        node_offset: Int32,
        slack: Float32,
        stream: CuteStreamLike,
    ) -> None:
        arg_Bounds_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_Bounds, alignment_bytes=4
        )
        arg_Dop_view: GMemReadWrite[F32] = GMemReadWrite(arg_Dop, alignment_bytes=4)
        arg_Leaf_view: GMemRead[I32] = GMemRead(arg_Leaf, alignment_bytes=4)
        arg_Tree_view: GMemRead[I32] = GMemRead(arg_Tree, alignment_bytes=4)
        arg_data_control_view: GMemRead[I32] = GMemRead(
            arg_data_control, alignment_bytes=4
        )
        arg_data_node_dirty_view: GMemWrite[I32] = GMemWrite(
            arg_data_node_dirty, alignment_bytes=4
        )
        arg_data_query_sizes_view: GMemWrite[I32] = GMemWrite(
            arg_data_query_sizes, alignment_bytes=4
        )
        arg_data_search_delta_view: GMemRead[F32] = GMemRead(
            arg_data_search_delta, alignment_bytes=4
        )
        arg_data_vertex_dirty_view: GMemRead[I32] = GMemRead(
            arg_data_vertex_dirty, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        self.kernel(
            arg_Bounds_view,
            arg_Dop_view,
            arg_Leaf_view,
            arg_Tree_view,
            arg_data_control_view,
            arg_data_node_dirty_view,
            arg_data_query_sizes_view,
            arg_data_search_delta_view,
            arg_data_vertex_dirty_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            node_offset,
            slack,
            cute.size(arg_Leaf, mode=[1]),
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_Leaf, mode=[1]), 128),
                cute.size(arg_Leaf, mode=[0]),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemReadWrite[F32],
        arg_Dop: GMemReadWrite[F32],
        arg_Leaf: GMemRead[I32],
        arg_Tree: GMemRead[I32],
        arg_data_control: GMemRead[I32],
        arg_data_node_dirty: GMemWrite[I32],
        arg_data_query_sizes: GMemWrite[I32],
        arg_data_search_delta: GMemRead[F32],
        arg_data_vertex_dirty: GMemRead[I32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        node_offset: Int32,
        slack: Float32,
        arg_Leaf_d1: Int32,
    ) -> None:
        kind = cutlass.const_expr(self.spec.kind)
        curved = cutlass.const_expr(self.spec.curved)
        analytic = cutlass.const_expr(self.spec.analytic)
        grow_path(
            kind,
            curved,
            analytic,
            arg_Bounds,
            arg_Dop,
            arg_Leaf,
            arg_Tree,
            arg_data_control,
            arg_data_node_dirty,
            arg_data_query_sizes,
            arg_data_search_delta,
            arg_data_vertex_dirty,
            arg_integration_integers,
            arg_integration_positions,
            None,
            node_offset,
            slack,
            arg_Leaf_d1,
            None,
        )


@aot_kernel("contact_dat_search_grow_ancestors")
@variants(
    GrowthSpec(0, False, False),
    GrowthSpec(0, True, False),
    GrowthSpec(0, True, True),
    GrowthSpec(1, False, False),
    GrowthSpec(1, True, False),
    GrowthSpec(1, True, True),
)
class GrowAncestorsKernel(CuteKernel[GrowthSpec]):
    @classmethod
    def default_spec(cls) -> GrowthSpec:
        return GrowthSpec(0, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="grow_ancestors",
            tensors=(
                SymbolicTensorSpec(
                    "arg_Bounds",
                    "float32",
                    (
                        SymDim("arg_Bounds_d0"),
                        SymDim("arg_Bounds_d1"),
                        SymDim("arg_Bounds_d2"),
                        SymDim("arg_Bounds_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Dop",
                    "float32",
                    (
                        SymDim("arg_Dop_d0"),
                        SymDim("arg_Dop_d1"),
                        SymDim("arg_Dop_d2"),
                        SymDim("arg_Dop_d3"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Leaf",
                    "int32",
                    (
                        SymDim("arg_Leaf_d0"),
                        SymDim("arg_Leaf_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Tree",
                    "int32",
                    (
                        SymDim("arg_Tree_d0"),
                        SymDim("arg_Tree_d1"),
                        SymDim("arg_Tree_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_control",
                    "int32",
                    (
                        SymDim("arg_data_control_d0"),
                        SymDim("arg_data_control_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_node_dirty",
                    "int32",
                    (
                        SymDim("arg_data_node_dirty_d0"),
                        SymDim("arg_data_node_dirty_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_query_sizes",
                    "int32",
                    (SymDim("arg_data_query_sizes_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_search_delta",
                    "float32",
                    (
                        SymDim("arg_data_search_delta_d0"),
                        SymDim("arg_data_search_delta_d1"),
                        SymDim("arg_data_search_delta_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_vertex_dirty",
                    "int32",
                    (
                        SymDim("arg_data_vertex_dirty_d0"),
                        SymDim("arg_data_vertex_dirty_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers_d0"),
                        SymDim("arg_integration_integers_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_positions",
                    "float32",
                    (
                        SymDim("arg_integration_positions_d0"),
                        SymDim("arg_integration_positions_d1"),
                        SymDim("arg_integration_positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_Parents",
                    "int32",
                    (
                        SymDim("arg_Parents_d0"),
                        SymDim("arg_Parents_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, items: int, worlds: int = 1) -> LaunchConfig:
        assert items > 0 and worlds > 0
        return LaunchConfig(grid=((items + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_Bounds: Addressable,
        arg_Dop: CuteTensorLike,
        arg_Leaf: CuteTensorLike,
        arg_Tree: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_node_dirty: Addressable,
        arg_data_query_sizes: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_Parents: CuteTensorLike,
        node_offset: Int32,
        slack: Float32,
        stream: CuteStreamLike,
    ) -> None:
        arg_Bounds_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_Bounds, alignment_bytes=4
        )
        arg_Dop_view: GMemReadWrite[F32] = GMemReadWrite(arg_Dop, alignment_bytes=4)
        arg_Leaf_view: GMemRead[I32] = GMemRead(arg_Leaf, alignment_bytes=4)
        arg_Tree_view: GMemRead[I32] = GMemRead(arg_Tree, alignment_bytes=4)
        arg_data_control_view: GMemRead[I32] = GMemRead(
            arg_data_control, alignment_bytes=4
        )
        arg_data_node_dirty_view: GMemWrite[I32] = GMemWrite(
            arg_data_node_dirty, alignment_bytes=4
        )
        arg_data_query_sizes_view: GMemWrite[I32] = GMemWrite(
            arg_data_query_sizes, alignment_bytes=4
        )
        arg_data_search_delta_view: GMemRead[F32] = GMemRead(
            arg_data_search_delta, alignment_bytes=4
        )
        arg_data_vertex_dirty_view: GMemRead[I32] = GMemRead(
            arg_data_vertex_dirty, alignment_bytes=4
        )
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_Parents_view: GMemRead[I32] = GMemRead(arg_Parents, alignment_bytes=4)
        updates = AncestorUpdates(self.spec, arg_Bounds, arg_data_node_dirty)
        self.kernel(
            arg_Bounds_view,
            arg_Dop_view,
            arg_Leaf_view,
            arg_Tree_view,
            arg_data_control_view,
            arg_data_node_dirty_view,
            arg_data_query_sizes_view,
            arg_data_search_delta_view,
            arg_data_vertex_dirty_view,
            arg_integration_integers_view,
            arg_integration_positions_view,
            arg_Parents_view,
            node_offset,
            slack,
            cute.size(arg_Leaf, mode=[1]),
            updates,
        ).launch(
            grid=(
                cute.ceil_div(cute.size(arg_Leaf, mode=[1]), 128),
                cute.size(arg_Leaf, mode=[0]),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemReadWrite[F32],
        arg_Dop: GMemReadWrite[F32],
        arg_Leaf: GMemRead[I32],
        arg_Tree: GMemRead[I32],
        arg_data_control: GMemRead[I32],
        arg_data_node_dirty: GMemWrite[I32],
        arg_data_query_sizes: GMemWrite[I32],
        arg_data_search_delta: GMemRead[F32],
        arg_data_vertex_dirty: GMemRead[I32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_Parents: GMemRead[I32],
        node_offset: Int32,
        slack: Float32,
        arg_Leaf_d1: Int32,
        updates: AncestorUpdates,
    ) -> None:
        kind = cutlass.const_expr(self.spec.kind)
        curved = cutlass.const_expr(self.spec.curved)
        analytic = cutlass.const_expr(self.spec.analytic)
        grow_path(
            kind,
            curved,
            analytic,
            arg_Bounds,
            arg_Dop,
            arg_Leaf,
            arg_Tree,
            arg_data_control,
            arg_data_node_dirty,
            arg_data_query_sizes,
            arg_data_search_delta,
            arg_data_vertex_dirty,
            arg_integration_integers,
            arg_integration_positions,
            arg_Parents,
            node_offset,
            slack,
            arg_Leaf_d1,
            updates,
        )
