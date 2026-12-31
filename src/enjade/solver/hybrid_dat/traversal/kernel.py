"""One BVH8 traversal group per moving feature."""

from cutlass.cute import Float32, Int32
from cutlass.utils import SmemAllocator
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import shape_pair_eligible
from enjade.core.geometry.features.components import MotionBoundsData
from enjade.core.geometry.queries.common import mesh_eligible
from enjade.core.geometry.simplex.common import mesh_ids
from enjade.core.geometry.wide_bvh.common import diagonal_bounds, outside_root
from enjade.core.geometry.wide_bvh.spec import SEGMENT_WIDTH
from enjade.solver.hybrid_dat.pages.components import PageFlags
from enjade.solver.hybrid_dat.refit.common import dirty_leaf, vertex_interval
from enjade.solver.hybrid_dat.traversal.common import segment_separated
from enjade.solver.hybrid_dat.traversal.components import QueryReservations
from enjade.solver.hybrid_dat.traversal.spec import QuerySpec
from enjade.solver.hybrid_dat.traversal.workspace import ProjectionWorkspace


@aot_kernel("contact_dat_search_group_query")
@variants(
    QuerySpec(0, False, False, False),
    QuerySpec(0, True, False, False),
    QuerySpec(0, True, True, False),
    QuerySpec(1, False, False, False),
    QuerySpec(0, True, False, True),
)
class QueryKernel(CuteKernel[QuerySpec]):
    @classmethod
    def default_spec(cls) -> QuerySpec:
        return QuerySpec(0, False, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="group_query",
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
                    "read",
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_QueryPlan",
                    "int32",
                    (
                        SymDim("arg_QueryPlan_d0"),
                        SymDim("arg_QueryPlan_d1"),
                        SymDim("arg_QueryPlan_d2"),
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
                    "read",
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
                    "arg_data_query_sizes",
                    "int32",
                    (SymDim("arg_data_query_sizes_d0"),),
                    4,
                    "readwrite",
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

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=((jobs + 15) // 16, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_Bounds: CuteTensorLike,
        arg_Dop: CuteTensorLike,
        arg_QueryPlan: CuteTensorLike,
        arg_Wide: CuteTensorLike,
        arg_data_control: CuteTensorLike,
        arg_data_node_dirty: CuteTensorLike,
        arg_data_query_rows: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_data_query_sizes: Addressable,
        arg_integration_status: Addressable,
        jobs: Int32,
        node_offset: Int32,
        slack: Float32,
        predict: Int32,
        frontier: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_Bounds_view: GMemRead[F32] = GMemRead(arg_Bounds, alignment_bytes=4)
        arg_Dop_view: GMemRead[F32] = GMemRead(arg_Dop, alignment_bytes=4)
        arg_QueryPlan_view: GMemRead[I32] = GMemRead(arg_QueryPlan, alignment_bytes=4)
        arg_Wide_view: GMemRead[I32] = GMemRead(arg_Wide, alignment_bytes=4)
        arg_data_control_view: GMemRead[I32] = GMemRead(
            arg_data_control, alignment_bytes=4
        )
        arg_data_node_dirty_view: GMemRead[I32] = GMemRead(
            arg_data_node_dirty, alignment_bytes=4
        )
        arg_data_query_rows_view: GMemWrite[I32] = GMemWrite(
            arg_data_query_rows, alignment_bytes=4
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
        arg_integration_settings_view: GMemRead[F32] = GMemRead(
            arg_integration_settings, alignment_bytes=4
        )
        arg_data_query_sizes_view: GMemReadWrite[I32] = GMemReadWrite(
            QueryReservations(self.spec, arg_data_query_sizes), alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            PageFlags(self.spec, arg_integration_status), alignment_bytes=4
        )
        worlds = cute.size(arg_integration_integers, mode=[0])
        if jobs > 0 and worlds > 0:
            self.kernel(
                arg_Bounds_view,
                arg_Dop_view,
                arg_QueryPlan_view,
                arg_Wide_view,
                arg_data_control_view,
                arg_data_node_dirty_view,
                arg_data_query_rows_view,
                arg_data_search_delta_view,
                arg_data_vertex_dirty_view,
                arg_integration_integers_view,
                arg_integration_positions_view,
                arg_integration_scalars_view,
                arg_integration_settings_view,
                arg_data_query_sizes_view,
                arg_integration_status_view,
                jobs,
                node_offset,
                slack,
                predict,
                frontier,
                cute.size(arg_data_query_rows, mode=[1]),
                cute.size(arg_data_search_delta, mode=[2]),
            ).launch(
                grid=(cute.ceil_div(jobs, 16), worlds, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemRead[F32],
        arg_Dop: GMemRead[F32],
        arg_QueryPlan: GMemRead[I32],
        arg_Wide: GMemRead[I32],
        arg_data_control: GMemRead[I32],
        arg_data_node_dirty: GMemRead[I32],
        arg_data_query_rows: GMemWrite[I32],
        arg_data_search_delta: GMemRead[F32],
        arg_data_vertex_dirty: GMemRead[I32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_data_query_sizes: GMemReadWrite[I32],
        arg_integration_status: GMemWrite[I32],
        jobs: Int32,
        node_offset: Int32,
        slack: Float32,
        predict: Int32,
        frontier: Int32,
        arg_data_query_rows_extent1: Int32,
        arg_data_search_delta_extent2: Int32,
    ) -> None:
        kind = cutlass.const_expr(self.spec.kind)
        curved = cutlass.const_expr(self.spec.curved)
        analytic = cutlass.const_expr(self.spec.analytic)
        body_box = cutlass.const_expr(self.spec.body_box)
        _cache_cap = arg_data_query_rows_extent1
        bx, world, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        lane, group = (tid % 8, tid // 8)
        query = bx * 16 + group
        mask = cutlass.Uint32(255) << tid % 32 // 8 * 8
        Stack = SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((16, 80), order=(1, 0)), 4
        )
        Projection = SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((16, 6, 2), order=(2, 1, 0)), 4
        )
        I = arg_integration_integers.load((world, None))
        limit = min(jobs, I[Field.collision_vertex_count]) if kind == 0 else jobs
        if query < limit and arg_data_control.load((world, 0)) != 0:
            padding = arg_integration_settings.load((world, 1)) + 2 * slack
            F = arg_integration_scalars.load((world, None))
            Q = arg_integration_positions.load((world, None, None))
            motion = MotionBoundsData(
                I,
                arg_data_search_delta.load((None, None, None)),
                world,
                curved,
                analytic,
            )
            left = cutlass.Int32(arg_QueryPlan.load((world, query, 0)))
            own = (
                cutlass.Int32(arg_QueryPlan.load((world, query, 1))) - 1
                if kind == 1
                else -1
            )
            if cutlass.const_expr(kind == 0):
                dirty = max(
                    arg_data_vertex_dirty.load((world, left)),
                    arg_data_control.load((world, 5)),
                )
            else:
                dirty = dirty_leaf(
                    motion, kind, left, arg_data_vertex_dirty=arg_data_vertex_dirty
                )
                dirty = max(dirty, arg_data_node_dirty.load((world, node_offset + own)))
            low = cutlass.Float32(cutlass.Float32(float("inf")))
            high = cutlass.Float32(-cutlass.Float32(float("inf")))
            if lane < 3:
                if kind == 0:
                    low, high = vertex_interval(
                        motion, left, lane, Q, F, predict, body_box
                    )
                else:
                    low = cutlass.Float32(arg_Bounds.load((world, own, 0, lane)))
                    high = cutlass.Float32(arg_Bounds.load((world, own, 1, lane)))
            active = cutlass.Boolean(True)
            if cutlass.const_expr(kind == 0):
                frontier_active = frontier != 0
                if frontier_active:
                    outside = cutlass.Boolean(False)
                    if lane < 3:
                        outside = outside_root(
                            low,
                            high,
                            arg_Bounds.load((world, 0, 0, lane)),
                            arg_Bounds.load((world, 0, 1, lane)),
                            padding,
                        )
                    active = cute.arch.vote_ballot_sync(outside, mask) & mask == 0
            with ProjectionWorkspace(self.spec, Projection) as workspace:
                with workspace.produce_stage() as projection_write:
                    if active and lane < 6:
                        (extent,) = local_arrays(1, (2,), cutlass.Float32)
                        if kind == 0:
                            diagonal_bounds(
                                motion, Q, F, left, lane, predict, extent, body_box
                            )
                        else:
                            extent[0] = cutlass.Float32(
                                arg_Dop.load((world, left, lane, 0))
                            )
                            extent[1] = cutlass.Float32(
                                arg_Dop.load((world, left, lane, 1))
                            )
                        projection_write.store(
                            extent[0] - 2 * padding, (group, lane, 0)
                        )
                        projection_write.store(
                            extent[1] + 2 * padding, (group, lane, 1)
                        )
                cute.arch.sync_warp(mask)
                with workspace.consume_stage() as stage:
                    projected = stage.as_read_view()
                    bounds = cute.make_rmem_tensor(
                        cute.make_layout((3, 2)), cutlass.Float32
                    )
                    for k in cutlass.range_constexpr(3):
                        bounds[k, 0] = cute.arch.shuffle_sync(
                            low, k, mask=mask, mask_and_clamp=6175
                        )
                        bounds[k, 1] = cute.arch.shuffle_sync(
                            high, k, mask=mask, mask_and_clamp=6175
                        )
                    top = cutlass.Int32(0)
                    node = cutlass.Int32(0) if active else cutlass.Int32(-1)
                    # The last accepted child is visited directly. Only deferred siblings use the stack.
                    while node >= 0:
                        child = cutlass.Int32(arg_Wide.load((world, node, 0, lane)))
                        hit = cutlass.Boolean(child >= 0)
                        right = cutlass.Int32(-1)
                        if child >= 0:
                            if dirty == 0:
                                hit = (
                                    arg_data_node_dirty.load(
                                        (world, node_offset + child)
                                    )
                                    != 0
                                )
                            if kind == 1:
                                right = cutlass.Int32(
                                    arg_Wide.load((world, node, 1, lane))
                                )
                                escape = child + 1 if right >= 0 else -right - 1
                                if escape <= own + 1:
                                    hit = False
                        for k in cutlass.range_constexpr(3):
                            lo, hi = (bounds[k, 0], bounds[k, 1])
                            if hit:
                                lower = cutlass.Float32(
                                    arg_Bounds.load((world, child, 0, k))
                                )
                                upper = cutlass.Float32(
                                    arg_Bounds.load((world, child, 1, k))
                                )
                                scale = max(1.0, max(abs(lo), abs(hi)))
                                if kind == 1:
                                    scale = max(scale, max(abs(lower), abs(upper)))
                                pad = padding + 1e-06 * scale
                                if lo > upper + pad or hi < lower - pad:
                                    hit = False
                        if kind == 0 and hit:
                            right = cutlass.Int32(arg_Wide.load((world, node, 1, lane)))
                        valid = cutlass.Boolean(hit and right >= 0)
                        if valid:
                            (ids,) = local_arrays(1, (4,), cutlass.Int32)
                            mesh_ids(
                                GMemRead(I, alignment_bytes=4), kind, left, right, ids
                            )
                            (ownership,) = local_arrays(1, (2,), cutlass.Int32)
                            valid = mesh_eligible(
                                GMemRead(I, alignment_bytes=4), kind, ids, ownership
                            )
                            if analytic:
                                valid = valid and shape_pair_eligible(
                                    kind, left, right, I
                                )
                            if valid:
                                for axis in cutlass.range_constexpr(6):
                                    if projected.load((group, axis, 0)) > arg_Dop.load(
                                        (world, right, axis, 1)
                                    ) or projected.load(
                                        (group, axis, 1)
                                    ) < arg_Dop.load((world, right, axis, 0)):
                                        valid = False
                            if cutlass.const_expr(kind == 0 and analytic):
                                valid_active = (
                                    valid
                                    and predict == 0
                                    and (arg_data_search_delta_extent2 == SEGMENT_WIDTH)
                                )
                                if valid_active:
                                    margin = max(
                                        arg_integration_settings.load((world, 0)),
                                        arg_integration_settings.load((world, 1)),
                                    )
                                    valid = not segment_separated(
                                        arg_data_search_delta.load((world, None, None)),
                                        ids[0],
                                        ids[1],
                                        margin,
                                        slack,
                                    )
                        bits = cute.arch.vote_ballot_sync(
                            cutlass.Boolean(valid), mask
                        ) >> tid % 32 // 8 * 8 & cutlass.Uint32(255)
                        rank = cutlass.Int32(
                            cute.arch.popc(
                                bits & (cutlass.Uint32(1) << lane) - cutlass.Uint32(1)
                            )
                        )
                        if bits != 0:
                            start = cutlass.Int32(0)
                            if lane == 0:
                                start = arg_data_query_sizes.load(
                                    (world, cutlass.Int32(cute.arch.popc(bits)))
                                )
                            start = cute.arch.shuffle_sync(
                                start, 0, mask=mask, mask_and_clamp=6175
                            )
                            if valid:
                                if start + rank < _cache_cap:
                                    arg_data_query_rows.store(
                                        left if kind == 0 else own,
                                        (world, start + rank, 0),
                                    )
                                    arg_data_query_rows.store(
                                        right if kind == 0 else child,
                                        (world, start + rank, 1),
                                    )
                                else:
                                    arg_integration_status.store(
                                        cutlass.Int32(5), (world, 2)
                                    )
                        branch = hit and right < 0
                        branches = cute.arch.vote_ballot_sync(
                            cutlass.Boolean(branch), mask
                        ) >> tid % 32 // 8 * 8 & cutlass.Uint32(255)
                        rank = cutlass.Int32(
                            cute.arch.popc(
                                branches
                                & (cutlass.Uint32(1) << lane) - cutlass.Uint32(1)
                            )
                        )
                        if branches != 0:
                            last = cutlass.Int32(31 - cute.arch.clz(branches))
                            pending = cutlass.Int32(cute.arch.popc(branches)) - 1
                            if top + pending >= 80:
                                if lane == 0:
                                    arg_integration_status.store(
                                        cutlass.Int32(5), (world, 2)
                                    )
                                node = -1
                            else:
                                if branch and lane != last:
                                    Stack[group, top + rank] = child
                                top += pending
                                node = cute.arch.shuffle_sync(
                                    child, last, mask=mask, mask_and_clamp=6175
                                )
                        elif top > 0:
                            top -= 1
                            cute.arch.sync_warp(mask)
                            node = cutlass.Int32(Stack[group, top])
                            cute.arch.sync_warp(mask)
                        else:
                            node = -1
