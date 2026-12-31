"""Traverse one candidate page per half warp without a block barrier."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.distance.common import local_pair_radius
from enjade.core.geometry.simplex.common import mesh_ids
from enjade.solver.hybrid_dat.page_filter.components import PairSlots
from enjade.solver.hybrid_dat.page_filter.spec import FilterSpec
from enjade.solver.hybrid_dat.pages.common import page_pair
from enjade.solver.hybrid_dat.traversal.common import segment_separated, separated


@aot_kernel("contact_dat_search_group_filter")
@variants(
    FilterSpec(
        False,
    ),
    FilterSpec(
        True,
    ),
)
class PageFilterKernel(CuteKernel[FilterSpec]):
    @classmethod
    def default_spec(cls) -> FilterSpec:
        return FilterSpec(
            False,
        )

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="group_filter",
            tensors=(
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
                    "arg_pages_point_motion",
                    "float32",
                    (
                        SymDim("arg_pages_point_motion_d0"),
                        SymDim("arg_pages_point_motion_d1"),
                        SymDim("arg_pages_point_motion_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_settings",
                    "float32",
                    (
                        SymDim("arg_integration_settings_d0"),
                        SymDim("arg_integration_settings_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Canonical",
                    "int32",
                    (
                        SymDim("arg_pages_Canonical_d0"),
                        SymDim("arg_pages_Canonical_d1"),
                        SymDim("arg_pages_Canonical_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Pages",
                    "int32",
                    (
                        SymDim("arg_pages_Pages_d0"),
                        SymDim("arg_pages_Pages_d1"),
                        SymDim("arg_pages_Pages_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Queue",
                    "int32",
                    (
                        SymDim("arg_pages_Queue_d0"),
                        SymDim("arg_pages_Queue_d1"),
                        SymDim("arg_pages_Queue_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Raw",
                    "int32",
                    (
                        SymDim("arg_pages_Raw_d0"),
                        SymDim("arg_pages_Raw_d1"),
                        SymDim("arg_pages_Raw_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_State",
                    "int32",
                    (
                        SymDim("arg_pages_State_d0"),
                        SymDim("arg_pages_State_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_control",
                    "int32",
                    (
                        SymDim("arg_pages_control_d0"),
                        SymDim("arg_pages_control_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_search_motion",
                    "float32",
                    (
                        SymDim("arg_pages_search_motion_d0"),
                        SymDim("arg_pages_search_motion_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_pages_Sizes",
                    "int32",
                    (
                        SymDim("arg_pages_Sizes_d0"),
                        SymDim("arg_pages_Sizes_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_integration_integers: CuteTensorLike,
        arg_pages_point_motion: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_pages_Canonical: CuteTensorLike,
        arg_pages_Pages: CuteTensorLike,
        arg_pages_Queue: CuteTensorLike,
        arg_pages_Raw: CuteTensorLike,
        arg_pages_State: CuteTensorLike,
        arg_pages_control: CuteTensorLike,
        arg_pages_search_motion: CuteTensorLike,
        arg_pages_Sizes: Addressable,
        jobs: Int32,
        triangles: Int32,
        predict: Int32,
        segments: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_integration_integers_view: GMemRead[I32] = GMemRead(
            arg_integration_integers, alignment_bytes=4
        )
        arg_pages_point_motion_view: GMemRead[F32] = GMemRead(
            arg_pages_point_motion, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_pages_Canonical_view: GMemRead[I32] = GMemRead(
            arg_pages_Canonical, alignment_bytes=4
        )
        arg_pages_Pages_view: GMemRead[I32] = GMemRead(
            arg_pages_Pages, alignment_bytes=4
        )
        arg_pages_Queue_view: GMemWrite[I32] = GMemWrite(
            arg_pages_Queue, alignment_bytes=4
        )
        arg_pages_Raw_view: GMemRead[I32] = GMemRead(arg_pages_Raw, alignment_bytes=4)
        arg_pages_State_view: GMemRead[I32] = GMemRead(
            arg_pages_State, alignment_bytes=4
        )
        arg_pages_control_view: GMemWrite[I32] = GMemWrite(
            arg_pages_control, alignment_bytes=4
        )
        arg_pages_search_motion_view: GMemRead[F32] = GMemRead(
            arg_pages_search_motion, alignment_bytes=4
        )
        arg_pages_Sizes_view: GMemReadWrite[I32] = GMemReadWrite(
            PairSlots(self.spec, arg_pages_Sizes), alignment_bytes=4
        )
        worlds = cute.size(arg_pages_control, mode=[0])
        if jobs > 0 and worlds > 0:
            self.kernel(
                arg_integration_integers_view,
                arg_pages_point_motion_view,
                arg_integration_settings_view,
                arg_pages_Canonical_view,
                arg_pages_Pages_view,
                arg_pages_Queue_view,
                arg_pages_Raw_view,
                arg_pages_State_view,
                arg_pages_control_view,
                arg_pages_search_motion_view,
                arg_pages_Sizes_view,
                jobs,
                triangles,
                predict,
                segments,
                cute.size(arg_pages_Raw, mode=[1]),
            ).launch(grid=(jobs, worlds, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        arg_integration_integers: GMemRead[I32],
        arg_pages_point_motion: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_pages_Canonical: GMemRead[I32],
        arg_pages_Pages: GMemRead[I32],
        arg_pages_Queue: GMemWrite[I32],
        arg_pages_Raw: GMemRead[I32],
        arg_pages_State: GMemRead[I32],
        arg_pages_control: GMemWrite[I32],
        arg_pages_search_motion: GMemRead[F32],
        arg_pages_Sizes: GMemReadWrite[I32],
        jobs: Int32,
        triangles: Int32,
        predict: Int32,
        segments: Int32,
        arg_pages_raw_extent1: Int32,
    ) -> None:
        tile = cutlass.const_expr(128)
        analytic = cutlass.const_expr(self.spec.analytic)
        _cap = arg_pages_raw_extent1
        bx = cute.arch.block_idx()[0]
        w = cute.arch.block_idx()[1]
        I = arg_integration_integers.load((w, None))
        t = cute.arch.thread_idx()[0]
        if bx == 0 and t == 0:
            arg_pages_control.store(arg_pages_State.load((w, 2)), (w, 1))
        pages = arg_pages_State.load((w, 1))
        for page in cutlass.range(
            bx * (tile // 16) + t // 16, pages, jobs * (tile // 16)
        ):
            if t % 16 < arg_pages_Pages.load((w, page, 2)):
                p = arg_pages_Pages.load((w, page, 1))
                e = page * 16 + t % 16
                secondary = arg_pages_Canonical.load((w, e, 3))
                kind, left, right = page_pair(p, secondary, triangles)
                (axis,) = local_arrays(1, (3,), cutlass.Float32)
                (values,) = local_arrays(1, (4,), cutlass.Float32)
                scale = cutlass.Float32(1.0)
                for k in cutlass.range_constexpr(3):
                    raw_axis = arg_pages_Canonical.load((w, e, k)).bitcast(
                        cutlass.Float32
                    )
                    axis[k] = (
                        raw_axis
                        if abs(raw_axis) < cutlass.Float32(float("inf"))
                        else 0.0
                    )
                (ids,) = local_arrays(1, (4,), cutlass.Int32)
                mesh_ids(GMemRead(I, alignment_bytes=4), kind, left, right, ids)
                for h in cutlass.range_constexpr(4):
                    values[h] = 0.0
                    for k in cutlass.range_constexpr(3):
                        coord = cutlass.Float32(
                            arg_pages_point_motion.load((w, ids[h], k))
                        )
                        values[h] += coord * cutlass.Float32(axis[k])
                        scale = max(scale, abs(coord))
                margin = arg_integration_settings.load((w, 1))
                if cutlass.const_expr(analytic):
                    radius = local_pair_radius(
                        kind,
                        left,
                        right,
                        GMemRead(I, alignment_bytes=4),
                        arg_pages_search_motion,
                        w,
                        margin,
                        analytic=True,
                    )
                else:
                    a = arg_pages_point_motion.load((w, ids[0], 3))
                    b = arg_pages_point_motion.load((w, ids[1], 3))
                    c = arg_pages_point_motion.load((w, ids[2], 3))
                    d = arg_pages_point_motion.load((w, ids[3], 3))
                    high = max(max(0.0, c), d)
                    radius = (
                        margin + a + max(b, high)
                        if kind == 0
                        else margin + max(max(0.0, a), b) + high
                    )
                keep = predict != 0 or not separated(
                    kind, values, axis, scale, radius, 0.0
                )
                if cutlass.const_expr(analytic):
                    keep_active = keep and predict == 0 and (segments != 0)
                    if keep_active:
                        margin = max(
                            arg_integration_settings.load((w, 0)),
                            arg_integration_settings.load((w, 1)),
                        )
                        keep = not segment_separated(
                            arg_pages_point_motion.load((w, None, None)),
                            ids[0],
                            ids[1],
                            margin,
                            0.0,
                            4,
                        )
                if keep:
                    index = arg_pages_Sizes.load((w, kind))
                    target = index if kind == 0 else _cap - 1 - index
                    arg_pages_Queue.store(left, (w, target, 0))
                    arg_pages_Queue.store(right, (w, target, 1))
