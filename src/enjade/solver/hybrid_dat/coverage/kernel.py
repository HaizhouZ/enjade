"""Check a 256-vertex tile against its last conservative coverage."""

from cutlass.cute import Float32, Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.common import block_any
from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import (
    shape_pair_eligible,
    swept_shape_bounds,
    vertex_shape,
)
from enjade.core.geometry.features.components import ShapeStateData
from enjade.core.geometry.queries.common import mesh_eligible
from enjade.core.geometry.simplex.common import mesh_ids, shape_segment
from enjade.core.geometry.wide_bvh.spec import (
    SEGMENT_END,
    SEGMENT_RADIUS,
    SEGMENT_START,
)
from enjade.solver.hybrid_dat.coverage.common import (
    affine_sweep,
    proxy_motion,
    publish_coverage,
)
from enjade.solver.hybrid_dat.coverage.spec import GuardSpec, PublishSpec
from enjade.solver.hybrid_dat.page_filter.components import PairSlots
from enjade.solver.hybrid_dat.refinement.common import (
    initialize_vertex,
    plane_accept_point,
    publish_factors,
)
from enjade.solver.hybrid_dat.refinement.components import StepMinimum
from enjade.solver.hybrid_dat.traversal.common import segment_separated


@aot_kernel("contact_dat_search_dat_guard_tiles")
@variants(GuardSpec(False, False), GuardSpec(True, False), GuardSpec(True, True))
class GuardKernel(CuteKernel[GuardSpec]):
    @classmethod
    def default_spec(cls) -> GuardSpec:
        return GuardSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="dat_guard_tiles",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor_d0"),
                        SymDim("arg_body_anchor_d1"),
                        SymDim("arg_body_anchor_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_motion",
                    "float32",
                    (
                        SymDim("arg_body_motion_d0"),
                        SymDim("arg_body_motion_d1"),
                        SymDim("arg_body_motion_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_anchor",
                    "float32",
                    (
                        SymDim("arg_data_anchor_d0"),
                        SymDim("arg_data_anchor_d1"),
                        SymDim("arg_data_anchor_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_cache_motion",
                    "float32",
                    (
                        SymDim("arg_data_cache_motion_d0"),
                        SymDim("arg_data_cache_motion_d1"),
                    ),
                    4,
                    "write",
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
                    "arg_data_coverage",
                    "float32",
                    (
                        SymDim("arg_data_coverage_d0"),
                        SymDim("arg_data_coverage_d1"),
                        SymDim("arg_data_coverage_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_guard_partial",
                    "int32",
                    (
                        SymDim("arg_data_guard_partial_d0"),
                        SymDim("arg_data_guard_partial_d1"),
                        SymDim("arg_data_guard_partial_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_saved_settings",
                    "float32",
                    (
                        SymDim("arg_data_saved_settings_d0"),
                        SymDim("arg_data_saved_settings_d1"),
                    ),
                    4,
                    "read",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_search_motion",
                    "float32",
                    (
                        SymDim("arg_data_search_motion_d0"),
                        SymDim("arg_data_search_motion_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_point_motion",
                    "float32",
                    (
                        SymDim("arg_data_point_motion_d0"),
                        SymDim("arg_data_point_motion_d1"),
                        SymDim("arg_data_point_motion_d2"),
                    ),
                    4,
                    "write",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_displacement",
                    "float32",
                    (
                        SymDim("arg_integration_displacement_d0"),
                        SymDim("arg_integration_displacement_d1"),
                        SymDim("arg_integration_displacement_d2"),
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
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=((jobs + 255) // 256, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_body_anchor: CuteTensorLike,
        arg_body_motion: CuteTensorLike,
        arg_data_anchor: CuteTensorLike,
        arg_data_cache_motion: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_coverage: CuteTensorLike,
        arg_data_guard_partial: CuteTensorLike,
        arg_data_saved_settings: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_data_search_motion: CuteTensorLike,
        arg_data_point_motion: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        slack: Float32,
        force: Int32,
        dynamic_radius: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_anchor_view: GMemRead[F32] = GMemRead(
            arg_body_anchor, alignment_bytes=4
        )
        arg_body_motion_view: GMemRead[F32] = GMemRead(
            arg_body_motion, alignment_bytes=4
        )
        arg_data_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_anchor, alignment_bytes=4
        )
        arg_data_cache_motion_view: GMemWrite[F32] = GMemWrite(
            arg_data_cache_motion, alignment_bytes=4
        )
        arg_data_control_view: GMemRead[I32] = GMemRead(
            arg_data_control, alignment_bytes=4
        )
        arg_data_coverage_view: GMemRead[F32] = GMemRead(
            arg_data_coverage, alignment_bytes=4
        )
        arg_data_guard_partial_view: GMemWrite[I32] = GMemWrite(
            arg_data_guard_partial, alignment_bytes=4
        )
        arg_data_saved_settings_view: GMemRead[F32] = GMemRead(
            arg_data_saved_settings, alignment_bytes=4
        )
        arg_data_search_delta_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_search_delta, alignment_bytes=4
        )
        arg_data_search_motion_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_search_motion, alignment_bytes=4
        )
        arg_data_point_motion_view: GMemWrite[F32] = GMemWrite(
            arg_data_point_motion, alignment_bytes=4
        )
        arg_data_vertex_dirty_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_vertex_dirty, alignment_bytes=4
        )
        arg_integration_displacement_view: GMemRead[F32] = GMemRead(
            arg_integration_displacement, alignment_bytes=4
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
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        worlds = cute.size(arg_integration_positions, mode=[0])
        jobs = cute.size(arg_integration_positions, mode=[1])
        if jobs > 0 and worlds > 0:
            self.kernel(
                arg_body_anchor_view,
                arg_body_motion_view,
                arg_data_anchor_view,
                arg_data_cache_motion_view,
                arg_data_control_view,
                arg_data_coverage_view,
                arg_data_guard_partial_view,
                arg_data_saved_settings_view,
                arg_data_search_delta_view,
                arg_data_search_motion_view,
                arg_data_point_motion_view,
                arg_data_vertex_dirty_view,
                arg_integration_displacement_view,
                arg_integration_integers_view,
                arg_integration_positions_view,
                arg_integration_scalars_view,
                arg_integration_settings_view,
                slack,
                force,
                dynamic_radius,
                cute.size(arg_integration_positions, mode=[1]),
                cute.size(arg_body_anchor, mode=[2]),
            ).launch(
                grid=(cute.ceil_div(jobs, 256), worlds, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_body_anchor: GMemRead[F32],
        arg_body_motion: GMemRead[F32],
        arg_data_anchor: GMemReadWrite[F32],
        arg_data_cache_motion: GMemWrite[F32],
        arg_data_control: GMemRead[I32],
        arg_data_coverage: GMemRead[F32],
        arg_data_guard_partial: GMemWrite[I32],
        arg_data_saved_settings: GMemRead[F32],
        arg_data_search_delta: GMemReadWrite[F32],
        arg_data_search_motion: GMemReadWrite[F32],
        arg_data_point_motion: GMemWrite[F32],
        arg_data_vertex_dirty: GMemReadWrite[I32],
        arg_integration_displacement: GMemRead[F32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        slack: Float32,
        force: Int32,
        dynamic_radius: Int32,
        arg_integration_positions_extent1: Int32,
        arg_body_anchor_extent2: Int32,
    ) -> None:
        tile = cutlass.const_expr(256)
        curved = cutlass.const_expr(self.spec.curved)
        analytic = cutlass.const_expr(self.spec.analytic)
        block, world, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        _n = arg_integration_positions_extent1
        settings_changed = force != 0 or arg_data_control.load((world, 2)) == 0
        if tid < 14:
            settings_changed |= arg_integration_settings.load(
                (world, tid)
            ) != arg_data_saved_settings.load((world, tid))
        forced = cutlass.Int32(block_any(settings_changed))
        thread_changed = cutlass.Int32(0)
        for j in cutlass.range(
            cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]
        ):
            v = block * tile + j
            if cutlass.const_expr(analytic):
                packed = arg_integration_integers.load(
                    (world, Field.collision_vertices)
                )
                if packed != 0 and v < _n:
                    v = arg_integration_integers.load((world, packed + v))
            vertex_changed = cutlass.Int32(0)
            enabled = cutlass.Boolean(False)
            if v < _n:
                vertex_changed = cutlass.Int32(
                    arg_data_vertex_dirty.load((world, v)) < 0
                )
                arg_data_vertex_dirty.store(0, (world, v))
                mask = cutlass.Int32(
                    arg_integration_integers.load((world, Field.collision_vertex_mask))
                )
                enabled = True
                if mask != 0:
                    enabled = (
                        cutlass.Int32(arg_integration_integers.load((world, mask + v)))
                        != 0
                    )
            if enabled:
                vertex_changed |= forced
                shape_bounds = cute.make_rmem_tensor(
                    cute.make_layout((2, 3)), cutlass.Float32
                )
                shape = cutlass.Int32(-1)
                ii = arg_integration_integers.load((world, None))
                shape_motion = cutlass.Float32(0)
                stretch = cutlass.Float32(1)
                if cutlass.const_expr(analytic):
                    ff = arg_integration_scalars.load((world, None))
                    shape = vertex_shape(GMemRead(ii, alignment_bytes=4), v)
                    if shape >= 0:
                        if arg_body_anchor_extent2 == 12:
                            state = ShapeStateData.from_packed(
                                GMemRead(ii, alignment_bytes=4),
                                GMemRead(ff, alignment_bytes=4),
                                arg_body_anchor,
                                arg_body_anchor_extent2,
                                motion=arg_body_motion,
                            )
                            body = state.shapes.load(shape, 1)
                            stretch, sweep = affine_sweep(state, world, body, shape)
                            (translation,) = local_arrays(1)
                            for k in cutlass.range_constexpr(3):
                                translation[k] = arg_body_motion.load((world, body, k))
                            shape_motion = (
                                cute.math.sqrt(dot(translation, translation)) + sweep
                            )
                        swept_shape_bounds(
                            ii,
                            ff,
                            arg_body_anchor.load((None, None, None)),
                            arg_body_motion.load((None, None, None)),
                            world,
                            shape,
                            shape_bounds,
                        )
                        for k in cutlass.range_constexpr(3):
                            if (
                                shape_bounds[0, k]
                                < arg_data_search_delta.load((world, v, 4 + k)) - slack
                                or shape_bounds[1, k]
                                > arg_data_search_delta.load((world, v, 7 + k)) + slack
                            ):
                                vertex_changed = 1
                length2 = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    step = (
                        arg_integration_displacement.load((world, v, k))
                        if dynamic_radius != 0
                        else 0.0
                    )
                    if (
                        abs(
                            arg_integration_positions.load((world, v, k))
                            - arg_data_anchor.load((world, v, k))
                        )
                        > slack
                        or abs(
                            arg_integration_positions.load((world, v, k))
                            + step
                            - arg_data_anchor.load((world, v, k))
                            - arg_data_search_delta.load((world, v, k))
                        )
                        > slack
                    ):
                        vertex_changed = 1
                    length2 += step * step
                length = cute.math.sqrt(length2)
                if curved:
                    length = max(length, arg_data_coverage.load((world, v, 4)))
                    curvature = arg_data_coverage.load((world, v, 3)) / 8
                    if curvature > arg_data_search_delta.load((world, v, 3)):
                        vertex_changed = 1
                    if vertex_changed != 0:
                        arg_data_search_delta.store(curvature, (world, v, 3))
                if cutlass.const_expr(analytic):
                    shape_active = shape >= 0 and arg_body_anchor_extent2 == 12
                    if shape_active:
                        length = proxy_motion(ii, v, max(length, shape_motion), stretch)
                arg_data_search_motion.store(length, (world, v))
                arg_data_vertex_dirty.store(cutlass.Int32(vertex_changed), (world, v))
                if cutlass.Int32(vertex_changed) != 0:
                    arg_data_cache_motion.store(length, (world, v))
                    if analytic and shape >= 0:
                        for side in cutlass.range_constexpr(2):
                            for k in cutlass.range_constexpr(3):
                                arg_data_search_delta.store(
                                    shape_bounds[side, k], (world, v, 4 + 3 * side + k)
                                )
                    for k in cutlass.range_constexpr(3):
                        arg_data_anchor.store(
                            arg_integration_positions.load((world, v, k)), (world, v, k)
                        )
                        arg_data_search_delta.store(
                            arg_integration_displacement.load((world, v, k))
                            if dynamic_radius != 0
                            else 0.0,
                            (world, v, k),
                        )
            if v < _n:
                for k in cutlass.range_constexpr(3):
                    arg_data_point_motion.store(
                        arg_integration_positions.load((world, v, k)), (world, v, k)
                    )
                arg_data_point_motion.store(
                    arg_data_search_motion.load((world, v)), (world, v, 3)
                )
            thread_changed = max(thread_changed, vertex_changed)
        any_changed = cutlass.Int32(block_any(thread_changed != 0))
        if tid == 0:
            arg_data_guard_partial.store(any_changed, (world, block, 0))
            arg_data_guard_partial.store(forced, (world, block, 1))


@aot_kernel("contact_dat_search_coverage_publish")
class CoveragePublishKernel(CuteKernel[PublishSpec]):
    @classmethod
    def default_spec(cls) -> PublishSpec:
        return PublishSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="coverage_publish",
            tensors=(
                SymbolicTensorSpec(
                    "arg_data_Counts",
                    "int32",
                    (
                        SymDim("arg_data_Counts_d0"),
                        SymDim("arg_data_Counts_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_DependencyMask",
                    "int32",
                    (
                        SymDim("arg_data_DependencyMask_d0"),
                        SymDim("arg_data_DependencyMask_d1"),
                    ),
                    4,
                    "write",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_guard_partial",
                    "int32",
                    (
                        SymDim("arg_data_guard_partial_d0"),
                        SymDim("arg_data_guard_partial_d1"),
                        SymDim("arg_data_guard_partial_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_saved_settings",
                    "float32",
                    (
                        SymDim("arg_data_saved_settings_d0"),
                        SymDim("arg_data_saved_settings_d1"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (
                        SymDim("arg_history_control_d0"),
                        SymDim("arg_history_control_d1"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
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
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status_d0"),
                        SymDim("arg_integration_status_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int = 1) -> LaunchConfig:
        assert worlds > 0
        return LaunchConfig(grid=(worlds, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_data_Counts: CuteTensorLike,
        arg_data_DependencyMask: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_guard_partial: CuteTensorLike,
        arg_data_saved_settings: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        force: Int32,
        prepared: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_data_Counts_view: GMemWrite[I32] = GMemWrite(
            arg_data_Counts, alignment_bytes=4
        )
        arg_data_DependencyMask_view: GMemWrite[I32] = GMemWrite(
            arg_data_DependencyMask, alignment_bytes=4
        )
        arg_data_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_control, alignment_bytes=4
        )
        arg_data_guard_partial_view: GMemRead[I32] = GMemRead(
            arg_data_guard_partial, alignment_bytes=4
        )
        arg_data_saved_settings_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_saved_settings, alignment_bytes=4
        )
        arg_data_vertex_dirty_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_vertex_dirty, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_integration_integers_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        flags = StatusFlags(
            self.spec,
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_data_Counts_view,
            arg_data_DependencyMask_view,
            arg_data_control_view,
            arg_data_guard_partial_view,
            arg_data_saved_settings_view,
            arg_data_vertex_dirty_view,
            arg_history_control_view,
            arg_integration_integers_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            force,
            prepared,
            flags,
            cute.size(arg_data_guard_partial, mode=[1]),
            cute.size(arg_data_vertex_dirty, mode=[1]),
            cute.size(arg_data_Counts, mode=[1]),
        ).launch(
            grid=(cute.size(arg_integration_integers, mode=[0]), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_data_Counts: GMemWrite[I32],
        arg_data_DependencyMask: GMemWrite[I32],
        arg_data_control: GMemReadWrite[I32],
        arg_data_guard_partial: GMemRead[I32],
        arg_data_saved_settings: GMemReadWrite[F32],
        arg_data_vertex_dirty: GMemReadWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_integration_integers: GMemReadWrite[I32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemWrite[I32],
        force: Int32,
        prepared: Int32,
        flags: StatusFlags[PublishSpec],
        arg_data_guard_partial_extent1: Int32,
        arg_data_vertex_dirty_extent1: Int32,
        arg_data_counts_extent1: Int32,
    ) -> None:
        world = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        changed = cutlass.Boolean(False)
        for part in cutlass.range(tid, arg_data_guard_partial_extent1, 128):
            changed |= arg_data_guard_partial.load((world, part, 0)) != 0
        any_changed = cutlass.Int32(block_any(changed))
        forced = arg_data_guard_partial.load((world, 0, 1))
        publish_coverage(
            world,
            tid,
            any_changed,
            forced,
            arg_data_Counts,
            arg_data_DependencyMask,
            arg_data_control,
            arg_data_saved_settings,
            arg_data_vertex_dirty,
            arg_history_control,
            arg_integration_integers,
            arg_integration_settings,
            arg_integration_status,
            force,
            prepared,
            None,
            None,
            None,
            None,
            cutlass.Int32(0),
            cutlass.Int64(0),
            False,
            flags,
            arg_data_vertex_dirty_extent1,
            arg_data_counts_extent1,
        )


@aot_kernel("contact_dat_search_publish_incremental")
class PublishIncrementalKernel(CuteKernel[PublishSpec]):
    @classmethod
    def default_spec(cls) -> PublishSpec:
        return PublishSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="publish_incremental",
            tensors=(
                SymbolicTensorSpec(
                    "arg_data_Counts",
                    "int32",
                    (
                        SymDim("arg_data_Counts_d0"),
                        SymDim("arg_data_Counts_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_DependencyMask",
                    "int32",
                    (
                        SymDim("arg_data_DependencyMask_d0"),
                        SymDim("arg_data_DependencyMask_d1"),
                    ),
                    4,
                    "write",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_guard_partial",
                    "int32",
                    (
                        SymDim("arg_data_guard_partial_d0"),
                        SymDim("arg_data_guard_partial_d1"),
                        SymDim("arg_data_guard_partial_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_saved_settings",
                    "float32",
                    (
                        SymDim("arg_data_saved_settings_d0"),
                        SymDim("arg_data_saved_settings_d1"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (
                        SymDim("arg_history_control_d0"),
                        SymDim("arg_history_control_d1"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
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
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status_d0"),
                        SymDim("arg_integration_status_d1"),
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
                    "arg_data_rebuild_stats",
                    "int32",
                    (
                        SymDim("arg_data_rebuild_stats_d0"),
                        SymDim("arg_data_rebuild_stats_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_State",
                    "int32",
                    (
                        SymDim("arg_data_State_d0"),
                        SymDim("arg_data_State_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_Sizes",
                    "int32",
                    (
                        SymDim("arg_data_Sizes_d0"),
                        SymDim("arg_data_Sizes_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int = 1) -> LaunchConfig:
        assert worlds > 0
        return LaunchConfig(grid=(1, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_data_Counts: CuteTensorLike,
        arg_data_DependencyMask: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_guard_partial: CuteTensorLike,
        arg_data_saved_settings: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_data_query_sizes: CuteTensorLike,
        arg_data_rebuild_stats: CuteTensorLike,
        arg_data_State: Addressable,
        arg_data_Sizes: Addressable,
        page_limit: Int32,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        arg_data_Counts_view: GMemWrite[I32] = GMemWrite(
            arg_data_Counts, alignment_bytes=4
        )
        arg_data_DependencyMask_view: GMemWrite[I32] = GMemWrite(
            arg_data_DependencyMask, alignment_bytes=4
        )
        arg_data_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_control, alignment_bytes=4
        )
        arg_data_guard_partial_view: GMemRead[I32] = GMemRead(
            arg_data_guard_partial, alignment_bytes=4
        )
        arg_data_saved_settings_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_saved_settings, alignment_bytes=4
        )
        arg_data_vertex_dirty_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_vertex_dirty, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_integration_integers_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_data_query_sizes_view: GMemWrite[I32] = GMemWrite(
            arg_data_query_sizes, alignment_bytes=4
        )
        arg_data_rebuild_stats_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_rebuild_stats, alignment_bytes=4
        )
        arg_data_State_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_State, alignment_bytes=4
        )
        arg_data_Sizes_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_Sizes, alignment_bytes=4
        )
        flags = StatusFlags(
            self.spec,
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_data_Counts_view,
            arg_data_DependencyMask_view,
            arg_data_control_view,
            arg_data_guard_partial_view,
            arg_data_saved_settings_view,
            arg_data_vertex_dirty_view,
            arg_history_control_view,
            arg_integration_integers_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            arg_data_query_sizes_view,
            arg_data_rebuild_stats_view,
            arg_data_State_view,
            arg_data_Sizes_view,
            page_limit,
            handle,
            flags,
            cute.size(arg_data_guard_partial, mode=[1]),
            cute.size(arg_data_vertex_dirty, mode=[1]),
            cute.size(arg_data_Counts, mode=[1]),
        ).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        arg_data_Counts: GMemWrite[I32],
        arg_data_DependencyMask: GMemWrite[I32],
        arg_data_control: GMemReadWrite[I32],
        arg_data_guard_partial: GMemRead[I32],
        arg_data_saved_settings: GMemReadWrite[F32],
        arg_data_vertex_dirty: GMemReadWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_integration_integers: GMemReadWrite[I32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemWrite[I32],
        arg_data_query_sizes: GMemWrite[I32],
        arg_data_rebuild_stats: GMemReadWrite[I32],
        arg_data_State: GMemReadWrite[I32],
        arg_data_Sizes: GMemReadWrite[I32],
        page_limit: Int32,
        handle: Int64,
        flags: StatusFlags[PublishSpec],
        arg_data_guard_partial_extent1: Int32,
        arg_data_vertex_dirty_extent1: Int32,
        arg_data_counts_extent1: Int32,
    ) -> None:
        world = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        changed = cutlass.Boolean(False)
        for part in cutlass.range(tid, arg_data_guard_partial_extent1, 128):
            changed |= arg_data_guard_partial.load((world, part, 0)) != 0
        any_changed = cutlass.Int32(block_any(changed))
        forced = arg_data_guard_partial.load((world, 0, 1))
        publish_coverage(
            world,
            tid,
            any_changed,
            forced,
            arg_data_Counts,
            arg_data_DependencyMask,
            arg_data_control,
            arg_data_saved_settings,
            arg_data_vertex_dirty,
            arg_history_control,
            arg_integration_integers,
            arg_integration_settings,
            arg_integration_status,
            cutlass.Int32(0),
            cutlass.Int32(0),
            arg_data_query_sizes,
            arg_data_rebuild_stats,
            arg_data_State,
            arg_data_Sizes,
            page_limit,
            handle,
            False,
            flags,
            arg_data_vertex_dirty_extent1,
            arg_data_counts_extent1,
        )


@aot_kernel("contact_dat_search_segment_coverage")
class SegmentCoverageKernel(CuteKernel[PublishSpec]):
    @classmethod
    def default_spec(cls) -> PublishSpec:
        return PublishSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="segment_coverage",
            tensors=(
                SymbolicTensorSpec(
                    "arg_body_anchor",
                    "float32",
                    (
                        SymDim("arg_body_anchor_d0"),
                        SymDim("arg_body_anchor_d1"),
                        SymDim("arg_body_anchor_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_motion",
                    "float32",
                    (
                        SymDim("arg_body_motion_d0"),
                        SymDim("arg_body_motion_d1"),
                        SymDim("arg_body_motion_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_anchor",
                    "float32",
                    (
                        SymDim("arg_data_anchor_d0"),
                        SymDim("arg_data_anchor_d1"),
                        SymDim("arg_data_anchor_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_cache_motion",
                    "float32",
                    (
                        SymDim("arg_data_cache_motion_d0"),
                        SymDim("arg_data_cache_motion_d1"),
                    ),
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_search_motion",
                    "float32",
                    (
                        SymDim("arg_data_search_motion_d0"),
                        SymDim("arg_data_search_motion_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_point_motion",
                    "float32",
                    (
                        SymDim("arg_data_point_motion_d0"),
                        SymDim("arg_data_point_motion_d1"),
                        SymDim("arg_data_point_motion_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_displacement",
                    "float32",
                    (
                        SymDim("arg_integration_displacement_d0"),
                        SymDim("arg_integration_displacement_d1"),
                        SymDim("arg_integration_displacement_d2"),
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
                SymbolicTensorSpec(
                    "arg_data_Counts",
                    "int32",
                    (
                        SymDim("arg_data_Counts_d0"),
                        SymDim("arg_data_Counts_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_DependencyMask",
                    "int32",
                    (
                        SymDim("arg_data_DependencyMask_d0"),
                        SymDim("arg_data_DependencyMask_d1"),
                    ),
                    4,
                    "write",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_saved_settings",
                    "float32",
                    (
                        SymDim("arg_data_saved_settings_d0"),
                        SymDim("arg_data_saved_settings_d1"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (
                        SymDim("arg_history_control_d0"),
                        SymDim("arg_history_control_d1"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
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
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status_d0"),
                        SymDim("arg_integration_status_d1"),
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
                    "arg_data_rebuild_stats",
                    "int32",
                    (
                        SymDim("arg_data_rebuild_stats_d0"),
                        SymDim("arg_data_rebuild_stats_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_State",
                    "int32",
                    (
                        SymDim("arg_data_State_d0"),
                        SymDim("arg_data_State_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_factor",
                    "float32",
                    (
                        SymDim("arg_body_factor_d0"),
                        SymDim("arg_body_factor_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_body_curve",
                    "float32",
                    (
                        SymDim("arg_body_curve_d0"),
                        SymDim("arg_body_curve_d1"),
                        SymDim("arg_body_curve_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_I",
                    "int32",
                    (
                        SymDim("arg_candidates_I_d0"),
                        SymDim("arg_candidates_I_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_candidates_ActiveCount",
                    "int32",
                    (SymDim("arg_candidates_ActiveCount_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_plane_data_table",
                    "float32",
                    (
                        SymDim("arg_plane_data_table_d0"),
                        SymDim("arg_plane_data_table_d1"),
                        SymDim("arg_plane_data_table_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_factors",
                    "float32",
                    (
                        SymDim("arg_integration_factors_d0"),
                        SymDim("arg_integration_factors_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Caps",
                    "float32",
                    (
                        SymDim("arg_iteration_Caps_d0"),
                        SymDim("arg_iteration_Caps_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Next",
                    "float32",
                    (
                        SymDim("arg_iteration_Next_d0"),
                        SymDim("arg_iteration_Next_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_iteration_Previous",
                    "float32",
                    (
                        SymDim("arg_iteration_Previous_d0"),
                        SymDim("arg_iteration_Previous_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_query_rows",
                    "int32",
                    (
                        SymDim("arg_data_query_rows_d0"),
                        SymDim("arg_data_query_rows_d1"),
                        SymDim("arg_data_query_rows_d2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_Queue",
                    "int32",
                    (
                        SymDim("arg_data_Queue_d0"),
                        SymDim("arg_data_Queue_d1"),
                        SymDim("arg_data_Queue_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_Sizes",
                    "int32",
                    (
                        SymDim("arg_data_Sizes_d0"),
                        SymDim("arg_data_Sizes_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int = 1) -> LaunchConfig:
        assert worlds > 0
        return LaunchConfig(grid=(worlds, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_body_anchor: CuteTensorLike,
        arg_body_motion: CuteTensorLike,
        arg_data_anchor: CuteTensorLike,
        arg_data_cache_motion: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_data_search_motion: CuteTensorLike,
        arg_data_point_motion: CuteTensorLike,
        arg_integration_displacement: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_data_Counts: CuteTensorLike,
        arg_data_DependencyMask: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_saved_settings: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_data_query_sizes: CuteTensorLike,
        arg_data_rebuild_stats: CuteTensorLike,
        arg_data_State: Addressable,
        arg_body_factor: CuteTensorLike,
        arg_body_curve: CuteTensorLike,
        arg_candidates_I: CuteTensorLike,
        arg_candidates_ActiveCount: CuteTensorLike,
        arg_plane_data_table: CuteTensorLike,
        arg_integration_factors: CuteTensorLike,
        arg_iteration_Caps: Addressable,
        arg_iteration_Next: Addressable,
        arg_iteration_Previous: CuteTensorLike,
        arg_data_query_rows: CuteTensorLike,
        arg_data_Queue: CuteTensorLike,
        arg_data_Sizes: Addressable,
        triangles: Int32,
        plane_count: Int32,
        slack: Float32,
        force: Int32,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        arg_body_anchor_view: GMemRead[F32] = GMemRead(
            arg_body_anchor, alignment_bytes=4
        )
        arg_body_motion_view: GMemRead[F32] = GMemRead(
            arg_body_motion, alignment_bytes=4
        )
        arg_data_anchor_view: GMemWrite[F32] = GMemWrite(
            arg_data_anchor, alignment_bytes=4
        )
        arg_data_cache_motion_view: GMemWrite[F32] = GMemWrite(
            arg_data_cache_motion, alignment_bytes=4
        )
        arg_data_search_delta_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_search_delta, alignment_bytes=4
        )
        arg_data_search_motion_view: GMemWrite[F32] = GMemWrite(
            arg_data_search_motion, alignment_bytes=4
        )
        arg_data_point_motion_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_point_motion, alignment_bytes=4
        )
        arg_integration_displacement_view: GMemRead[F32] = GMemRead(
            arg_integration_displacement, alignment_bytes=4
        )
        arg_integration_positions_view: GMemRead[F32] = GMemRead(
            arg_integration_positions, alignment_bytes=4
        )
        arg_integration_scalars_view: GMemRead[F32] = GMemRead(
            arg_integration_scalars, alignment_bytes=4
        )
        arg_data_Counts_view: GMemWrite[I32] = GMemWrite(
            arg_data_Counts, alignment_bytes=4
        )
        arg_data_DependencyMask_view: GMemWrite[I32] = GMemWrite(
            arg_data_DependencyMask, alignment_bytes=4
        )
        arg_data_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_control, alignment_bytes=4
        )
        arg_data_saved_settings_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_data_saved_settings, alignment_bytes=4
        )
        arg_data_vertex_dirty_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_vertex_dirty, alignment_bytes=4
        )
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_integration_integers_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_data_query_sizes_view: GMemWrite[I32] = GMemWrite(
            arg_data_query_sizes, alignment_bytes=4
        )
        arg_data_rebuild_stats_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_rebuild_stats, alignment_bytes=4
        )
        arg_data_State_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_State, alignment_bytes=4
        )
        arg_body_factor_view: GMemWrite[F32] = GMemWrite(
            arg_body_factor, alignment_bytes=4
        )
        arg_body_curve_view: GMemRead[F32] = GMemRead(arg_body_curve, alignment_bytes=4)
        arg_candidates_I_view: GMemWrite[I32] = GMemWrite(
            arg_candidates_I, alignment_bytes=4
        )
        arg_candidates_ActiveCount_view: GMemWrite[I32] = GMemWrite(
            arg_candidates_ActiveCount, alignment_bytes=4
        )
        arg_plane_data_table_view: GMemRead[F32] = GMemRead(
            arg_plane_data_table, alignment_bytes=4
        )
        arg_integration_factors_view: GMemWrite[F32] = GMemWrite(
            arg_integration_factors, alignment_bytes=4
        )
        arg_iteration_Caps_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Caps, alignment_bytes=4
        )
        arg_iteration_Next_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_iteration_Next, alignment_bytes=4
        )
        arg_iteration_Previous_view: GMemWrite[F32] = GMemWrite(
            arg_iteration_Previous, alignment_bytes=4
        )
        arg_data_query_rows_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_query_rows, alignment_bytes=4
        )
        arg_data_Queue_view: GMemWrite[I32] = GMemWrite(
            arg_data_Queue, alignment_bytes=4
        )
        arg_data_Sizes_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_data_Sizes, alignment_bytes=4
        )
        flags = StatusFlags(
            self.spec,
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        arg_iteration_Next_atomic = StepMinimum(self.spec, arg_iteration_Next)
        arg_iteration_Caps_atomic = StepMinimum(self.spec, arg_iteration_Caps)
        arg_data_State_atomic = PairSlots(self.spec, arg_data_State)
        arg_data_Sizes_atomic = PairSlots(self.spec, arg_data_Sizes)
        self.kernel(
            arg_body_anchor_view,
            arg_body_motion_view,
            arg_data_anchor_view,
            arg_data_cache_motion_view,
            arg_data_search_delta_view,
            arg_data_search_motion_view,
            arg_data_point_motion_view,
            arg_integration_displacement_view,
            arg_integration_positions_view,
            arg_integration_scalars_view,
            arg_data_Counts_view,
            arg_data_DependencyMask_view,
            arg_data_control_view,
            arg_data_saved_settings_view,
            arg_data_vertex_dirty_view,
            arg_history_control_view,
            arg_integration_integers_view,
            arg_integration_settings_view,
            arg_integration_status_view,
            arg_data_query_sizes_view,
            arg_data_rebuild_stats_view,
            arg_data_State_view,
            arg_body_factor_view,
            arg_body_curve_view,
            arg_candidates_I_view,
            arg_candidates_ActiveCount_view,
            arg_plane_data_table_view,
            arg_integration_factors_view,
            arg_iteration_Caps_view,
            arg_iteration_Next_view,
            arg_iteration_Previous_view,
            arg_data_query_rows_view,
            arg_data_Queue_view,
            arg_data_Sizes_view,
            triangles,
            plane_count,
            slack,
            force,
            handle,
            flags,
            arg_iteration_Next_atomic,
            arg_iteration_Caps_atomic,
            arg_data_State_atomic,
            arg_data_Sizes_atomic,
            cute.size(arg_iteration_Next, mode=[1]),
            cute.size(arg_integration_factors, mode=[1]),
            cute.size(arg_body_anchor, mode=[2]),
            cute.size(arg_data_vertex_dirty, mode=[1]),
            cute.size(arg_data_Counts, mode=[1]),
        ).launch(
            grid=(cute.size(arg_integration_integers, mode=[0]), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_body_anchor: GMemRead[F32],
        arg_body_motion: GMemRead[F32],
        arg_data_anchor: GMemWrite[F32],
        arg_data_cache_motion: GMemWrite[F32],
        arg_data_search_delta: GMemReadWrite[F32],
        arg_data_search_motion: GMemWrite[F32],
        arg_data_point_motion: GMemReadWrite[F32],
        arg_integration_displacement: GMemRead[F32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_data_Counts: GMemWrite[I32],
        arg_data_DependencyMask: GMemWrite[I32],
        arg_data_control: GMemReadWrite[I32],
        arg_data_saved_settings: GMemReadWrite[F32],
        arg_data_vertex_dirty: GMemReadWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_integration_integers: GMemReadWrite[I32],
        arg_integration_settings: GMemRead[F32],
        arg_integration_status: GMemWrite[I32],
        arg_data_query_sizes: GMemWrite[I32],
        arg_data_rebuild_stats: GMemReadWrite[I32],
        arg_data_State: GMemReadWrite[I32],
        arg_body_factor: GMemWrite[F32],
        arg_body_curve: GMemRead[F32],
        arg_candidates_I: GMemWrite[I32],
        arg_candidates_ActiveCount: GMemWrite[I32],
        arg_plane_data_table: GMemRead[F32],
        arg_integration_factors: GMemWrite[F32],
        arg_iteration_Caps: GMemWrite[F32],
        arg_iteration_Next: GMemReadWrite[F32],
        arg_iteration_Previous: GMemWrite[F32],
        arg_data_query_rows: GMemReadWrite[I32],
        arg_data_Queue: GMemWrite[I32],
        arg_data_Sizes: GMemReadWrite[I32],
        triangles: Int32,
        plane_count: Int32,
        slack: Float32,
        force: Int32,
        handle: Int64,
        flags: StatusFlags[PublishSpec],
        arg_iteration_Next_atomic: StepMinimum[PublishSpec],
        arg_iteration_Caps_atomic: StepMinimum[PublishSpec],
        arg_data_State_atomic: PairSlots[PublishSpec],
        arg_data_Sizes_atomic: PairSlots[PublishSpec],
        arg_iteration_next_extent1: Int32,
        arg_integration_factors_extent1: Int32,
        arg_body_anchor_extent2: Int32,
        arg_data_vertex_dirty_extent1: Int32,
        arg_data_counts_extent1: Int32,
    ) -> None:
        "Check packed proxy coverage and publish the normal page-cache decision."
        world = cute.arch.block_idx()[0]
        tid, stride = (cute.arch.thread_idx()[0], cute.arch.block_dim()[0])
        I = arg_integration_integers.load((world, None))
        Q = arg_integration_positions.load((world, None, None))
        D = arg_integration_displacement.load((world, None, None))
        size = arg_iteration_next_extent1
        start = arg_integration_factors_extent1
        for index in cutlass.range(tid, 2 + size - start, stride):
            v = index if index < 2 else start + index - 2
            initialize_vertex(
                world,
                v,
                arg_candidates_ActiveCount=arg_candidates_ActiveCount,
                arg_integration_integers=arg_integration_integers,
                arg_integration_status=arg_integration_status,
                arg_iteration_Caps=arg_iteration_Caps,
                arg_iteration_Next=arg_iteration_Next,
                arg_iteration_Previous=arg_iteration_Previous,
                arg_search_data_Sizes=arg_data_Sizes,
                extent=arg_iteration_next_extent1,
            )
        if triangles > 0 and tid == 0:
            arg_candidates_I.store(0, (world, Field.candidate_count))
        settings_changed = arg_data_control.load((world, 2)) == 0
        if tid < 14:
            settings_changed |= arg_integration_settings.load(
                (world, tid)
            ) != arg_data_saved_settings.load((world, tid))
        forced = cutlass.Int32(block_any(settings_changed))
        changed = cutlass.Boolean(False)
        half = stride // 2
        count = I[Field.collision_vertex_count]
        for j in cutlass.range(tid if tid < half else count, count, half):
            v = I[I[Field.collision_vertices] + j]
            plane_accept_point(
                world,
                v,
                True,
                plane_count,
                I[Field.body_count],
                arg_body_anchor=arg_body_anchor,
                arg_body_curve=arg_body_curve,
                arg_body_motion=arg_body_motion,
                arg_candidates_I=arg_integration_integers,
                arg_integration_displacement=arg_integration_displacement,
                arg_integration_scalars=arg_integration_scalars,
                arg_iteration_Caps=GMemWrite(
                    arg_iteration_Caps_atomic, alignment_bytes=4
                ),
                arg_iteration_Next=GMemWrite(
                    arg_iteration_Next_atomic, alignment_bytes=4
                ),
                arg_plane_data_table=arg_plane_data_table,
                n=arg_integration_factors_extent1,
                total=arg_iteration_next_extent1,
                pose_extent=arg_body_anchor_extent2,
            )
        for j in cutlass.range(tid - half if tid >= half else count, count, half):
            v = I[I[Field.collision_vertices] + j]
            vertex_changed = forced
            F = arg_integration_scalars.load((world, None))
            state = ShapeStateData.from_packed(
                GMemRead(I, alignment_bytes=4),
                GMemRead(F, alignment_bytes=4),
                arg_body_anchor,
                arg_body_anchor_extent2,
                motion=arg_body_motion,
            )
            shape = vertex_shape(GMemRead(I, alignment_bytes=4), v)
            assert state.radii is not None
            body = state.shapes.load(shape, 1)
            origin, center, axis, p, q, linear, angular = local_arrays(7)
            scale = max(cutlass.Float32(1), F[I[Field.length_scale]])
            for k in cutlass.range_constexpr(3):
                origin[k] = arg_body_anchor.load((world, 0, k))
                linear[k], angular[k] = (
                    arg_body_motion.load((world, body, k)),
                    arg_body_motion.load((world, body, k + 3)),
                )
                scale = max(
                    scale, abs(origin[k]), abs(arg_body_anchor.load((world, body, k)))
                )
            shape_segment(state, world, shape, origin, center, axis, p, q)
            affine = arg_body_anchor_extent2 == 12
            theta = cutlass.Float32(0)
            stretch = cutlass.Float32(1)
            sweep_bound = cutlass.Float32(0)
            if affine:
                stretch, sweep_bound = affine_sweep(state, world, body, shape)
            else:
                theta = cute.math.sqrt(dot(angular, angular))
                sweep_bound = state.radii.load(shape) * theta * (1 + 0.5 * theta)
            length = cute.math.sqrt(dot(linear, linear)) + sweep_bound
            pad = (
                256
                * 2 ** (-23)
                * (scale + state.radii.load(shape) * max(1.0, stretch) + length)
            )
            radius = (
                state.data.load(shape, 12) * stretch
                + F[I[Field.collision_thickness] + v]
            )
            gamma = F[I[Field.dat_gamma]]
            lo, hi = local_arrays(2)
            for k in cutlass.range_constexpr(3):
                sweep = sweep_bound
                if not affine:
                    u, v_angle = (angular[(k + 1) % 3], angular[(k + 2) % 3])
                    sweep = state.radii.load(shape) * (
                        cute.math.sqrt(u * u + v_angle * v_angle) + 0.5 * theta * theta
                    )
                extent = radius + (sweep + pad) / gamma
                lo[k] = min(p[k], q[k]) - extent + min(0.0, linear[k]) / gamma
                hi[k] = max(p[k], q[k]) + extent + max(0.0, linear[k]) / gamma
                if (
                    lo[k] < arg_data_search_delta.load((world, v, 4 + k)) - slack
                    or hi[k] > arg_data_search_delta.load((world, v, 7 + k)) + slack
                ):
                    vertex_changed = 1
            radius += (length + pad) / gamma
            extra = max(
                0.0, radius - arg_data_search_delta.load((world, v, SEGMENT_RADIUS))
            )
            spare = max(
                0.0, arg_data_search_delta.load((world, v, SEGMENT_RADIUS)) - radius
            )
            dp, dq = local_arrays(2)
            for k in cutlass.range_constexpr(3):
                dp[k] = max(
                    0.0,
                    abs(
                        p[k] - arg_data_search_delta.load((world, v, SEGMENT_START + k))
                    )
                    - slack
                    + extra,
                )
                dq[k] = max(
                    0.0,
                    abs(q[k] - arg_data_search_delta.load((world, v, SEGMENT_END + k)))
                    - slack
                    + extra,
                )
            if not max(dot(dp, dp), dot(dq, dq)) <= spare * spare:
                vertex_changed = 1
            if affine:
                length = proxy_motion(I, v, length, stretch)
            if vertex_changed != 0:
                arg_data_cache_motion.store(length, (world, v))
                arg_data_search_delta.store(radius, (world, v, SEGMENT_RADIUS))
                for k in cutlass.range_constexpr(3):
                    arg_data_search_delta.store(p[k], (world, v, SEGMENT_START + k))
                    arg_data_search_delta.store(q[k], (world, v, SEGMENT_END + k))
                    arg_data_search_delta.store(lo[k], (world, v, 4 + k))
                    arg_data_search_delta.store(hi[k], (world, v, 7 + k))
                    arg_data_anchor.store(Q[v, k], (world, v, k))
                    arg_data_search_delta.store(D[v, k], (world, v, k))
            arg_data_search_motion.store(length, (world, v))
            arg_data_vertex_dirty.store(vertex_changed, (world, v))
            for k in cutlass.range_constexpr(3):
                arg_data_point_motion.store(Q[v, k], (world, v, k))
                arg_data_point_motion.store(p[k], (world, v, 4 + k))
                arg_data_point_motion.store(q[k], (world, v, 7 + k))
            arg_data_point_motion.store(radius, (world, v, 10))
            arg_data_point_motion.store(length, (world, v, 3))
            changed |= vertex_changed != 0
        any_changed = cutlass.Int32(block_any(changed))
        if arg_data_State.load((world, 2)) == 0 or any_changed:
            for v in cutlass.range(start + tid, size, stride):
                publish_factors(
                    world,
                    v,
                    arg_body_factor=arg_body_factor,
                    arg_candidates_I=arg_integration_integers,
                    arg_integration_factors=arg_integration_factors,
                    arg_iteration_Next=arg_iteration_Next,
                    extent=arg_integration_factors_extent1,
                )
        publish_coverage(
            world,
            tid,
            any_changed,
            forced,
            arg_data_Counts,
            arg_data_DependencyMask,
            arg_data_control,
            arg_data_saved_settings,
            arg_data_vertex_dirty,
            arg_history_control,
            arg_integration_integers,
            arg_integration_settings,
            arg_integration_status,
            force,
            cutlass.Int32(0),
            arg_data_query_sizes,
            arg_data_rebuild_stats,
            arg_data_State,
            arg_data_Sizes,
            cutlass.Int32(0),
            handle,
            True,
            flags,
            arg_data_vertex_dirty_extent1,
            arg_data_counts_extent1,
        )
        if triangles > 0:
            cute.arch.sync_threads()
            state_slots: GMemReadWrite[I32] = GMemReadWrite(
                arg_data_State_atomic, alignment_bytes=4
            )
            queue_slots: GMemReadWrite[I32] = GMemReadWrite(
                arg_data_Sizes_atomic, alignment_bytes=4
            )
            faces = I[Field.surface_tri_indices]
            margin = max(
                arg_integration_settings.load((world, 0)),
                arg_integration_settings.load((world, 1)),
            )
            if arg_data_control.load((world, 0)) != 0:
                if tid == 0:
                    arg_data_State.store(0, (world, 2))
                cute.arch.sync_threads()
                for slot in cutlass.range(tid, triangles * triangles, 128):
                    i, j = (slot // triangles, slot % triangles)
                    a, b = (I[faces + 3 * i], I[faces + 3 * j])
                    if shape_pair_eligible(0, a, j, I):
                        overlap = cutlass.Boolean(True)
                        for k in cutlass.range_constexpr(3):
                            if (
                                arg_data_search_delta.load((world, a, 4 + k))
                                > arg_data_search_delta.load((world, b, 7 + k))
                                + margin
                                + 2 * slack
                                or arg_data_search_delta.load((world, b, 4 + k))
                                > arg_data_search_delta.load((world, a, 7 + k))
                                + margin
                                + 2 * slack
                            ):
                                overlap = False
                        if overlap:
                            (ids,) = local_arrays(1, (4,), cutlass.Int32)
                            (ownership,) = local_arrays(1, (2,), cutlass.Int32)
                            mesh_ids(GMemRead(I, alignment_bytes=4), 0, a, j, ids)
                            if mesh_eligible(
                                GMemRead(I, alignment_bytes=4), 0, ids, ownership
                            ):
                                cached_active = not segment_separated(
                                    arg_data_search_delta.load((world, None, None)),
                                    a,
                                    b,
                                    margin,
                                    slack,
                                )
                                if cached_active:
                                    pos = state_slots.load((world, 2))
                                    arg_data_query_rows.store(a, (world, pos, 0))
                                    arg_data_query_rows.store(j, (world, pos, 1))
                cute.arch.sync_threads()
            for slot in cutlass.range(tid, arg_data_State.load((world, 2)), 128):
                a, j = (
                    arg_data_query_rows.load((world, slot, 0)),
                    arg_data_query_rows.load((world, slot, 1)),
                )
                b = I[faces + 3 * j]
                if not segment_separated(
                    arg_data_point_motion.load((world, None, None)),
                    a,
                    b,
                    margin,
                    0.0,
                    4,
                ):
                    pos = queue_slots.load((world, 0))
                    arg_data_Queue.store(a, (world, pos, 0))
                    arg_data_Queue.store(j, (world, pos, 1))
