"""Filter both edge orientations and emit either grouped pages or terminal rows."""

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import (
    local_pair_radius,
    shape_pair_eligible,
    vertex_shape,
)
from enjade.core.geometry.queries.common import mesh_eligible
from enjade.core.geometry.simplex.common import mesh_ids, pair_geometry
from enjade.solver.hybrid_dat.page_filter.components import PairSlots
from enjade.solver.hybrid_dat.pages.components import PageCounters, PageFlags
from enjade.solver.hybrid_dat.pair_filter.spec import PairSpec
from enjade.solver.hybrid_dat.traversal.common import separated


@aot_kernel("contact_dat_search_group_pair_filter")
@variants(
    PairSpec(0, False, False),
    PairSpec(1, False, False),
    PairSpec(0, True, False),
    PairSpec(0, False, True),
    PairSpec(1, False, True),
)
class PairFilterKernel(CuteKernel[PairSpec]):
    @classmethod
    def default_spec(cls) -> PairSpec:
        return PairSpec(0, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="group_pair_filter",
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
                    "arg_data_Raw",
                    "int32",
                    (
                        SymDim("arg_data_Raw_d0"),
                        SymDim("arg_data_Raw_d1"),
                        SymDim("arg_data_Raw_d2"),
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_query_sizes",
                    "int32",
                    (SymDim("arg_data_query_sizes_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_data_rest",
                    "float32",
                    (
                        SymDim("arg_data_rest_d0"),
                        SymDim("arg_data_rest_d1"),
                        SymDim("arg_data_rest_d2"),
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
                    "arg_data_search_motion",
                    "float32",
                    (
                        SymDim("arg_data_search_motion_d0"),
                        SymDim("arg_data_search_motion_d1"),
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
                    "readwrite",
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

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_Bounds: CuteTensorLike,
        arg_Tree: CuteTensorLike,
        arg_data_Queue: CuteTensorLike,
        arg_data_Raw: CuteTensorLike,
        arg_data_cache_motion: CuteTensorLike,
        arg_data_node_dirty: CuteTensorLike,
        arg_data_query_rows: CuteTensorLike,
        arg_data_query_sizes: CuteTensorLike,
        arg_data_rest: CuteTensorLike,
        arg_data_search_delta: CuteTensorLike,
        arg_data_vertex_dirty: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_positions: CuteTensorLike,
        arg_integration_scalars: CuteTensorLike,
        arg_integration_settings: CuteTensorLike,
        arg_data_search_motion: CuteTensorLike,
        arg_data_Counts: Addressable,
        arg_data_control: Addressable,
        arg_integration_status: Addressable,
        arg_data_Sizes: Addressable,
        jobs: Int32,
        slack: Float32,
        triangles: Int32,
        predict: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_Bounds_view: GMemRead[F32] = GMemRead(arg_Bounds, alignment_bytes=4)
        arg_Tree_view: GMemRead[I32] = GMemRead(arg_Tree, alignment_bytes=4)
        arg_data_Queue_view: GMemWrite[I32] = GMemWrite(
            arg_data_Queue, alignment_bytes=4
        )
        arg_data_Raw_view: GMemWrite[I32] = GMemWrite(arg_data_Raw, alignment_bytes=4)
        arg_data_cache_motion_view: GMemRead[F32] = GMemRead(
            arg_data_cache_motion, alignment_bytes=4
        )
        arg_data_node_dirty_view: GMemRead[I32] = GMemRead(
            arg_data_node_dirty, alignment_bytes=4
        )
        arg_data_query_rows_view: GMemRead[I32] = GMemRead(
            arg_data_query_rows, alignment_bytes=4
        )
        arg_data_query_sizes_view: GMemRead[I32] = GMemRead(
            arg_data_query_sizes, alignment_bytes=4
        )
        arg_data_rest_view: GMemRead[F32] = GMemRead(arg_data_rest, alignment_bytes=4)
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
        arg_data_search_motion_view: GMemRead[F32] = GMemRead(
            arg_data_search_motion, alignment_bytes=4
        )
        arg_data_Counts_view: GMemReadWrite[I32] = GMemReadWrite(
            PageCounters(self.spec, arg_data_Counts), alignment_bytes=4
        )
        arg_data_control_view: GMemReadWrite[I32] = GMemReadWrite(
            PairSlots(self.spec, arg_data_control), alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            PageFlags(self.spec, arg_integration_status), alignment_bytes=4
        )
        arg_data_Sizes_view: GMemReadWrite[I32] = GMemReadWrite(
            PairSlots(self.spec, arg_data_Sizes), alignment_bytes=4
        )
        worlds = cute.size(arg_integration_integers, mode=[0])
        if jobs > 0 and worlds > 0:
            self.kernel(
                arg_Bounds_view,
                arg_Tree_view,
                arg_data_Queue_view,
                arg_data_Raw_view,
                arg_data_cache_motion_view,
                arg_data_node_dirty_view,
                arg_data_query_rows_view,
                arg_data_query_sizes_view,
                arg_data_rest_view,
                arg_data_search_delta_view,
                arg_data_vertex_dirty_view,
                arg_integration_integers_view,
                arg_integration_positions_view,
                arg_integration_scalars_view,
                arg_integration_settings_view,
                arg_data_search_motion_view,
                arg_data_Counts_view,
                arg_data_control_view,
                arg_integration_status_view,
                arg_data_Sizes_view,
                jobs,
                slack,
                triangles,
                predict,
                cute.size(arg_data_query_rows, mode=[1]),
                cute.size(arg_Tree, mode=[1]),
                cute.size(arg_data_node_dirty, mode=[1]),
                cute.size(arg_data_search_delta, mode=[2]),
                cute.size(arg_data_Raw, mode=[1]),
            ).launch(grid=(jobs, worlds, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        arg_Bounds: GMemRead[F32],
        arg_Tree: GMemRead[I32],
        arg_data_Queue: GMemWrite[I32],
        arg_data_Raw: GMemWrite[I32],
        arg_data_cache_motion: GMemRead[F32],
        arg_data_node_dirty: GMemRead[I32],
        arg_data_query_rows: GMemRead[I32],
        arg_data_query_sizes: GMemRead[I32],
        arg_data_rest: GMemRead[F32],
        arg_data_search_delta: GMemRead[F32],
        arg_data_vertex_dirty: GMemRead[I32],
        arg_integration_integers: GMemRead[I32],
        arg_integration_positions: GMemRead[F32],
        arg_integration_scalars: GMemRead[F32],
        arg_integration_settings: GMemRead[F32],
        arg_data_search_motion: GMemRead[F32],
        arg_data_Counts: GMemReadWrite[I32],
        arg_data_control: GMemReadWrite[I32],
        arg_integration_status: GMemWrite[I32],
        arg_data_Sizes: GMemReadWrite[I32],
        jobs: Int32,
        slack: Float32,
        triangles: Int32,
        predict: Int32,
        arg_data_query_rows_extent1: Int32,
        arg_tree_extent1: Int32,
        arg_data_node_dirty_extent1: Int32,
        arg_data_search_delta_extent2: Int32,
        arg_data_raw_extent1: Int32,
    ) -> None:
        tile = cutlass.const_expr(128)
        kind = cutlass.const_expr(self.spec.kind)
        analytic = cutlass.const_expr(self.spec.analytic)
        terminal = cutlass.const_expr(self.spec.terminal)
        bx, world, _ = cute.arch.block_idx()
        I = arg_integration_integers.load((world, None))
        Tree = arg_Tree.load((world, None, None))
        count = min(arg_data_query_sizes.load(world), arg_data_query_rows_extent1)
        for row in cutlass.range(
            bx * tile + cute.arch.thread_idx()[0], count, jobs * tile
        ):
            left, right = (
                arg_data_query_rows.load((world, row, 0)),
                arg_data_query_rows.load((world, row, 1)),
            )
            accepted = cutlass.Boolean(True)
            if cutlass.const_expr(kind == 1):
                own_node, node = (left, right)
                left, right = (Tree[own_node, 3], Tree[node, 3])
                (edge_ids,) = local_arrays(1, (4,), cutlass.Int32)
                mesh_ids(GMemRead(I, alignment_bytes=4), kind, left, right, edge_ids)
                accepted = cutlass.Boolean(False)
                for direction in cutlass.range_constexpr(2):
                    if not accepted:
                        _nn = arg_tree_extent1
                        _total_nodes = arg_data_node_dirty_extent1
                        F = arg_integration_scalars.load((world, None))
                        Q = arg_integration_positions.load((world, None, None))
                        target_node = node if direction == 0 else own_node
                        dirty = cutlass.Int32(
                            arg_data_node_dirty.load(
                                (world, _total_nodes - _nn + target_node)
                            )
                        )
                        for h in cutlass.range_constexpr(2):
                            v = cutlass.Int32(edge_ids[2 * direction + h])
                            dirty = max(
                                dirty,
                                cutlass.Int32(arg_data_vertex_dirty.load((world, v))),
                            )
                        accepted = dirty != 0
                        for k in cutlass.range_constexpr(3):
                            lower = cutlass.Float32(cutlass.Float32(float("inf")))
                            upper = cutlass.Float32(-cutlass.Float32(float("inf")))
                            for h in cutlass.range_constexpr(2):
                                v = cutlass.Int32(edge_ids[2 * direction + h])
                                future = (
                                    cutlass.Float32(
                                        F[cutlass.Int32(I[Field.inertia]) + v * 3 + k]
                                    )
                                    if predict != 0
                                    else cutlass.Float32(Q[v, k])
                                    + arg_data_search_delta.load((world, v, k))
                                )
                                bend = (
                                    arg_data_search_delta.load((world, v, 3))
                                    if arg_data_search_delta_extent2 >= 4
                                    else 0.0
                                )
                                lower = min(
                                    lower, min(cutlass.Float32(Q[v, k]), future) - bend
                                )
                                upper = max(
                                    upper, max(cutlass.Float32(Q[v, k]), future) + bend
                                )
                            margin = cutlass.Float32(
                                arg_integration_settings.load((world, 1))
                            )
                            hi = (
                                arg_Bounds.load((world, target_node, 1, k))
                                + margin
                                + 2 * slack
                            )
                            lo = (
                                arg_Bounds.load((world, target_node, 0, k))
                                - margin
                                - 2 * slack
                            )
                            if lower > hi + 1e-06 * max(
                                1.0, abs(lower)
                            ) or upper < lo - 1e-06 * max(1.0, abs(upper)):
                                accepted = False
                left, right = (min(left, right), max(left, right))
            if accepted:
                integers = I
                scalars = arg_integration_scalars.load((world, None))
                positions = arg_integration_positions.load((world, None, None))
                rest = arg_data_rest.load((world, None, None))
                settings = arg_integration_settings.load((world, None))
                (ids,) = local_arrays(1, (4,), cutlass.Int32)
                mesh_ids(GMemRead(integers, alignment_bytes=4), kind, left, right, ids)
                radius = local_pair_radius(
                    kind,
                    left,
                    right,
                    GMemRead(integers, alignment_bytes=4),
                    arg_data_cache_motion,
                    world,
                    cutlass.Float32(settings[1]),
                    analytic=analytic,
                )
                (ownership,) = local_arrays(1, (2,), cutlass.Int32)
                eligible = (
                    shape_pair_eligible(kind, left, right, integers)
                    if analytic
                    else True
                )
                valid = cutlass.Int32(
                    mesh_eligible(
                        GMemRead(integers, alignment_bytes=4), kind, ids, ownership
                    )
                    and eligible
                )
                (x,) = local_arrays(1, (4, 3))
                (weights,) = local_arrays(1, (4,))
                (axis,) = local_arrays(1)
                (distance,) = local_arrays(1, (1,))
                (values,) = local_arrays(1, (4,))
                scale = cutlass.Float32(1)
                eps = scalars[integers[Field.dat_eps]]
                if valid != 0 and ownership[1] != 0 and (settings[8] > 0):
                    for h in cutlass.range_constexpr(4):
                        for k in cutlass.range_constexpr(3):
                            x[h, k] = rest[ids[h], k]
                    pair_geometry(kind, x, weights, axis, distance, eps)
                    if distance[0] < settings[8]:
                        valid = 0
                if valid != 0:
                    for h in cutlass.range_constexpr(4):
                        for k in cutlass.range_constexpr(3):
                            x[h, k] = positions[ids[h], k]
                    sa = (
                        vertex_shape(
                            GMemRead(integers, alignment_bytes=4), cutlass.Int32(ids[0])
                        )
                        if analytic
                        else -1
                    )
                    sb = (
                        vertex_shape(
                            GMemRead(integers, alignment_bytes=4), cutlass.Int32(ids[1])
                        )
                        if analytic
                        else -1
                    )
                    if analytic and kind == 0 and (sa >= 0 or sb >= 0):
                        for k in cutlass.range_constexpr(3):
                            axis[k] = x[0, k] - x[1, k]
                        norm2 = dot(axis, axis)
                        for k in cutlass.range_constexpr(3):
                            axis[k] /= max(cute.math.sqrt(norm2), 1e-30)
                    else:
                        pair_geometry(kind, x, weights, axis, distance, eps)
                    for k in cutlass.range_constexpr(3):
                        axis[k] = axis[k] if cute.math.isfinite(axis[k]) else 0.0
                    for h in cutlass.range_constexpr(4):
                        values[h] = 0.0
                        for k in cutlass.range_constexpr(3):
                            values[h] += x[h, k] * axis[k]
                            scale = max(scale, abs(x[h, k]))
                    if predict == 0 and separated(
                        kind, values, axis, scale, radius, slack
                    ):
                        valid = 0
                if valid != 0:
                    row = arg_data_control.load((world, 1))
                    if row < arg_data_raw_extent1:
                        if cutlass.const_expr(terminal):
                            live = local_pair_radius(
                                kind,
                                left,
                                right,
                                GMemRead(integers, alignment_bytes=4),
                                arg_data_search_motion,
                                world,
                                cutlass.Float32(settings[1]),
                                analytic=analytic,
                            )
                            if not separated(kind, values, axis, scale, live, 0.0):
                                off = arg_data_Sizes.load((world, kind))
                                dest = (
                                    off if kind == 0 else arg_data_raw_extent1 - 1 - off
                                )
                                arg_data_Queue.store(left, (world, dest, 0))
                                arg_data_Queue.store(right, (world, dest, 1))
                        else:
                            primary = right if kind == 0 else triangles + left
                            arg_data_Raw.store(
                                left if kind == 0 else right, (world, row, 3)
                            )
                            arg_data_Queue.store(primary, (world, row, 0))
                            arg_data_Queue.store(
                                arg_data_Counts.load(
                                    (world, primary, cutlass.Int32(1))
                                ),
                                (world, row, 1),
                            )
                            for k in cutlass.range_constexpr(3):
                                arg_data_Raw.store(
                                    cutlass.Float32(axis[k]).bitcast(cutlass.Int32),
                                    (world, row, k),
                                )
                    else:
                        arg_integration_status.store(cutlass.Int32(5), (world, 2))
