"""Joint source row construction and objective preparation."""

from cutlass.cute import Boolean, Float32, Float64, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.features.common import grid_stride
from enjade.solver.hybrid_dat.admission.common import column, joint_tolerance
from enjade.solver.hybrid_dat.joint_sources.common import (
    attachment_at,
    inverse_shared,
    motion_at,
    scan_segments,
    words_per_warp,
    write_box_cost,
    write_velocity_endpoints,
    write_velocity_rows,
)
from enjade.solver.hybrid_dat.joint_sources.components import SourceRows, SourceStatus
from enjade.solver.hybrid_dat.joint_sources.spec import JointSourceSpec
from enjade.solver.hybrid_dat.joint_sources.workspace import (
    EndpointScanWorkspace,
    EndpointValueWorkspace,
)


@aot_kernel("hybrid_prepare_objective")
class ObjectiveKernel(CuteKernel[JointSourceSpec]):
    @classmethod
    def default_spec(cls) -> JointSourceSpec:
        return JointSourceSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="prepare_objective",
            tensors=(
                SymbolicTensorSpec(
                    "a",
                    "float32",
                    (SymDim("a0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "t",
                    "float32",
                    (SymDim("t0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cache",
                    "float64",
                    (SymDim("cache0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ranges",
                    "int32",
                    (SymDim("ranges0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "delta",
                    "float32",
                    (SymDim("delta0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cap",
                    "float64",
                    (SymDim("cap0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "upper",
                    "float64",
                    (SymDim("upper0"),),
                    8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flip",
                    "int32",
                    (SymDim("flip0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "packed",
                    "float32",
                    (SymDim("packed0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "count",
                    "int32",
                    (SymDim("count0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "owner",
                    "int32",
                    (SymDim("owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "values",
                    "float64",
                    (SymDim("values0"),),
                    8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float64",
                    (SymDim("rhs0"),),
                    8,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalar_cloth",
                    "int32",
                    (SymDim("scalar_cloth0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        a: CuteTensorLike,
        t: CuteTensorLike,
        cache: CuteTensorLike,
        ranges: CuteTensorLike,
        delta: CuteTensorLike,
        cap: CuteTensorLike,
        ns: Int32,
        nb: Int32,
        upper: CuteTensorLike,
        flip: CuteTensorLike,
        packed: CuteTensorLike,
        count: CuteTensorLike,
        owner: CuteTensorLike,
        values: CuteTensorLike,
        rhs: CuteTensorLike,
        selection: Int32,
        scalar_cloth: CuteTensorLike,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        a_view: GMemRead[F32] = GMemRead(a, alignment_bytes=4)
        t_view: GMemRead[F32] = GMemRead(t, alignment_bytes=4)
        cache_view: GMemRead[F64] = GMemRead(cache, alignment_bytes=8)
        ranges_view: GMemRead[I32] = GMemRead(ranges, alignment_bytes=4)
        delta_view: GMemRead[F32] = GMemRead(delta, alignment_bytes=4)
        cap_view: GMemRead[F64] = GMemRead(cap, alignment_bytes=8)
        upper_view: GMemReadWrite[F64] = GMemReadWrite(upper, alignment_bytes=8)
        flip_view: GMemReadWrite[I32] = GMemReadWrite(flip, alignment_bytes=4)
        packed_view: GMemWrite[F32] = GMemWrite(packed, alignment_bytes=4)
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        owner_view: GMemRead[I32] = GMemRead(owner, alignment_bytes=4)
        values_view: GMemReadWrite[F64] = GMemReadWrite(values, alignment_bytes=8)
        rhs_view: GMemReadWrite[F64] = GMemReadWrite(rhs, alignment_bytes=8)
        scalar_cloth_view: GMemRead[I32] = GMemRead(scalar_cloth, alignment_bytes=4)
        threads = (cute.ceil_div(3 * ns, 32) + nb) * 32
        self.kernel(
            a_view,
            t_view,
            cache_view,
            ranges_view,
            delta_view,
            cap_view,
            ns,
            nb,
            upper_view,
            flip_view,
            packed_view,
            selection,
            scalar_cloth_view,
        ).launch(
            grid=(min(workers, cute.ceil_div(threads, 128)), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )
        self.rows(
            count_view, owner_view, values_view, rhs_view, upper_view, flip_view
        ).launch(grid=(min(workers, 128), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        a: GMemRead[F32],
        t: GMemRead[F32],
        cache: GMemRead[F64],
        ranges: GMemRead[I32],
        delta: GMemRead[F32],
        cap: GMemRead[F64],
        ns: Int32,
        nb: Int32,
        upper: GMemReadWrite[F64],
        flip: GMemReadWrite[I32],
        packed: GMemWrite[F32],
        selection: Int32,
        scalar_cloth: GMemRead[I32],
    ) -> None:
        start, step = grid_stride()
        for thread in cutlass.range(start, (cute.ceil_div(3 * ns, 32) + nb) * 32, step):
            n = 3 * ns + 7 * nb
            slot = thread - cute.ceil_div(3 * ns, 32) * 32
            body, mode = (slot // 32, slot % 32)
            if thread < 3 * ns or (slot >= 0 and body < nb and (mode < 7)):
                j = thread
                extent, price = (cutlass.Float64(0.0), cutlass.Float64(1.0))
                if thread < 3 * ns:
                    extent = abs(cutlass.Float64(delta.load(j)))
                    if scalar_cloth.load(j // 3) and j % 3 == 0:
                        extent += abs(cutlass.Float64(delta.load(j + 1))) + abs(
                            cutlass.Float64(delta.load(j + 2))
                        )
                else:
                    j = 3 * ns + 7 * body + mode
                    total = cutlass.Float64(0.0)
                    for v in cutlass.range(ranges.load(body), ranges.load(body + 1)):
                        squared = cutlass.Float64(0.0)
                        for k in cutlass.range_constexpr(3):
                            chord = cutlass.Float64(t.load(12 * body + k)) - a.load(
                                12 * body + k
                            )
                            value = chord if mode == k else cutlass.Float64(0.0)
                            for m in cutlass.range_constexpr(4):
                                part = cache.load(12 * v + 4 * k + m)
                                chord += part
                                if mode == 3 + m:
                                    value = part
                            squared += value * value
                            total += (
                                cutlass.Int32(chord > 0.0) - cutlass.Int32(chord < 0.0)
                            ) * value
                        extent = max(extent, cute.math.sqrt(squared))
                    price = cutlass.Float64(0.0)
                    if extent != 0.0:
                        price = total / (
                            (ranges.load(body + 1) - ranges.load(body)) * extent
                        )
                if selection == 3:
                    signed_price = price * (1000.0 * extent * cap.load(j))
                    upper.store(1.0, j)
                    packed.store(1.0, j)
                    flip.store(cutlass.Int32(signed_price < 0.0), j)
                    packed.store(cutlass.Float32(abs(signed_price)), n + 9 + j)
                else:
                    extent_cap = 1000.0 * extent * cap.load(j)
                    upper.store(extent_cap, j)
                    packed.store(cutlass.Float32(extent_cap), j)
                    flip.store(cutlass.Int32(price < 0.0), j)
                    packed.store(cutlass.Float32(abs(price)), n + 9 + j)

    @cute.kernel
    def rows(
        self,
        count: GMemRead[I32],
        owner: GMemRead[I32],
        values: GMemReadWrite[F64],
        rhs: GMemReadWrite[F64],
        upper: GMemReadWrite[F64],
        flip: GMemReadWrite[I32],
    ) -> None:
        rows = count.load(0)
        start, step = grid_stride()
        for r in cutlass.range(start, rows, step):
            shift = cutlass.Float64(0.0)
            for k in cutlass.range_constexpr(14):
                val = values.load(k * rows + r)
                if val != 0.0:
                    j = column(owner, r, k)
                    if flip.load(j) and upper.load(j) > 0.0:
                        shift += val
                    values.store(
                        val * (-1.0 if flip.load(j) else 1.0) / upper.load(j)
                        if upper.load(j) > 0.0
                        else cutlass.Float64(0.0),
                        k * rows + r,
                    )
            rhs.store(rhs.load(r) - shift, r)


@aot_kernel("hybrid_spatial_select_prepared")
class SelectKernel(CuteKernel[JointSourceSpec]):
    @classmethod
    def default_spec(cls) -> JointSourceSpec:
        return JointSourceSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="spatial_select_prepared",
            tensors=(
                SymbolicTensorSpec(
                    "src_box",
                    "int32",
                    (SymDim("src_box0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_owner",
                    "int32",
                    (SymDim("src_owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_cols",
                    "int32",
                    (SymDim("src_joint_cols0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_mesh_ids",
                    "int32",
                    (SymDim("src_mesh_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_mesh_count",
                    "int32",
                    (SymDim("src_mesh_count0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_pairs",
                    "int32",
                    (SymDim("src_pairs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_points",
                    "float64",
                    (SymDim("src_points0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_modes",
                    "float64",
                    (SymDim("src_modes0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_values",
                    "float64",
                    (SymDim("src_joint_values0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_bounds",
                    "float64",
                    (SymDim("src_joint_bounds0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_caps",
                    "float64",
                    (SymDim("src_caps0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_anchor",
                    "float32",
                    (SymDim("src_anchor0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_trial",
                    "float32",
                    (SymDim("src_trial0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_geometry",
                    "float32",
                    (SymDim("src_geometry0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_coeff",
                    "float32",
                    (SymDim("src_coeff0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_soft",
                    "float32",
                    (SymDim("src_soft0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_xyz",
                    "float32",
                    (SymDim("src_xyz0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_thickness",
                    "float32",
                    (SymDim("src_thickness0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_plane_mask",
                    "int32",
                    (SymDim("src_plane_mask0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_status",
                    "int32",
                    (SymDim("src_status0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_scalar_cloth",
                    "int32",
                    (SymDim("src_scalar_cloth0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "chord",
                    "float64",
                    (SymDim("chord0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "live",
                    "int32",
                    (SymDim("live0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "masks",
                    "uint32",
                    (SymDim("masks0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prefix",
                    "int32",
                    (SymDim("prefix0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "totals",
                    "int32",
                    (SymDim("totals0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        src_box: CuteTensorLike,
        src_owner: CuteTensorLike,
        src_joint_cols: CuteTensorLike,
        src_mesh_ids: CuteTensorLike,
        src_mesh_count: CuteTensorLike,
        src_pairs: CuteTensorLike,
        src_points: CuteTensorLike,
        src_modes: CuteTensorLike,
        src_joint_values: CuteTensorLike,
        src_joint_bounds: CuteTensorLike,
        src_caps: CuteTensorLike,
        src_anchor: CuteTensorLike,
        src_trial: CuteTensorLike,
        src_geometry: CuteTensorLike,
        src_coeff: CuteTensorLike,
        src_soft: CuteTensorLike,
        src_xyz: CuteTensorLike,
        src_thickness: CuteTensorLike,
        src_plane_mask: CuteTensorLike,
        src_status: Addressable,
        src_boxes: Int32,
        src_joints: Int32,
        src_capacity: Int32,
        src_ns: Int32,
        src_stride: Int32,
        src_gamma: Float64,
        src_allowance: Float32,
        src_push: Float32,
        src_has_plane_mask: Boolean,
        src_scalar_cloth: CuteTensorLike,
        chord: CuteTensorLike,
        live: CuteTensorLike,
        capacity: Int32,
        masks: CuteTensorLike,
        prefix: CuteTensorLike,
        totals: CuteTensorLike,
        ids: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        src_box_view: GMemRead[I32] = GMemRead(src_box, alignment_bytes=4)
        src_owner_view: GMemRead[I32] = GMemRead(src_owner, alignment_bytes=4)
        src_joint_cols_view: GMemRead[I32] = GMemRead(src_joint_cols, alignment_bytes=4)
        src_mesh_ids_view: GMemRead[I32] = GMemRead(src_mesh_ids, alignment_bytes=4)
        src_mesh_count_view: GMemRead[I32] = GMemRead(src_mesh_count, alignment_bytes=4)
        src_pairs_view: GMemRead[I32] = GMemRead(src_pairs, alignment_bytes=4)
        src_points_view: GMemRead[F64] = GMemRead(src_points, alignment_bytes=8)
        src_modes_view: GMemRead[F64] = GMemRead(src_modes, alignment_bytes=8)
        src_joint_values_view: GMemRead[F64] = GMemRead(
            src_joint_values, alignment_bytes=8
        )
        src_joint_bounds_view: GMemRead[F64] = GMemRead(
            src_joint_bounds, alignment_bytes=8
        )
        src_caps_view: GMemRead[F64] = GMemRead(src_caps, alignment_bytes=8)
        src_anchor_view: GMemRead[F32] = GMemRead(src_anchor, alignment_bytes=4)
        src_trial_view: GMemRead[F32] = GMemRead(src_trial, alignment_bytes=4)
        src_geometry_view: GMemRead[F32] = GMemRead(src_geometry, alignment_bytes=4)
        src_coeff_view: GMemRead[F32] = GMemRead(src_coeff, alignment_bytes=4)
        src_soft_view: GMemRead[F32] = GMemRead(src_soft, alignment_bytes=4)
        src_xyz_view: GMemRead[F32] = GMemRead(src_xyz, alignment_bytes=4)
        src_thickness_view: GMemRead[F32] = GMemRead(src_thickness, alignment_bytes=4)
        src_plane_mask_view: GMemRead[I32] = GMemRead(src_plane_mask, alignment_bytes=4)
        src_status_view: GMemWrite[I32] = GMemWrite(src_status, alignment_bytes=4)
        src_scalar_cloth_view: GMemRead[I32] = GMemRead(
            src_scalar_cloth, alignment_bytes=4
        )
        chord_view: GMemRead[F64] = GMemRead(chord, alignment_bytes=8)
        live_view: GMemRead[I32] = GMemRead(live, alignment_bytes=4)
        masks_view: GMemReadWrite[U32] = GMemReadWrite(masks, alignment_bytes=4)
        prefix_view: GMemReadWrite[I32] = GMemReadWrite(prefix, alignment_bytes=4)
        totals_view: GMemReadWrite[I32] = GMemReadWrite(totals, alignment_bytes=4)
        ids_view: GMemWrite[I32] = GMemWrite(ids, alignment_bytes=4)
        words = cute.ceil_div(capacity, 8)
        blocks = min(128, max(1, cute.ceil_div(words, 4)))
        source_status = SourceStatus(self.spec, src_status.iterator)
        self.kernel(
            src_box_view,
            src_owner_view,
            src_joint_cols_view,
            src_mesh_ids_view,
            src_mesh_count_view,
            src_pairs_view,
            src_points_view,
            src_modes_view,
            src_joint_values_view,
            src_joint_bounds_view,
            src_caps_view,
            src_anchor_view,
            src_trial_view,
            src_geometry_view,
            src_coeff_view,
            src_soft_view,
            src_xyz_view,
            src_thickness_view,
            src_plane_mask_view,
            src_status_view,
            src_boxes,
            src_joints,
            src_capacity,
            src_ns,
            src_stride,
            src_gamma,
            src_allowance,
            src_push,
            src_has_plane_mask,
            src_scalar_cloth_view,
            chord_view,
            live_view,
            capacity,
            masks_view,
            prefix_view,
            totals_view,
            ids_view,
            source_status,
        ).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)
        self.scan(totals_view, prefix_view, cutlass.Int32(blocks * 4), words).launch(
            grid=(1, 1, 1), block=(128, 1, 1), stream=stream
        )
        if capacity > 0:
            self.write(
                masks_view,
                prefix_view,
                totals_view,
                live_view,
                capacity,
                src_capacity,
                ids_view,
                source_status,
            ).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        src_box: GMemRead[I32],
        src_owner: GMemRead[I32],
        src_joint_cols: GMemRead[I32],
        src_mesh_ids: GMemRead[I32],
        src_mesh_count: GMemRead[I32],
        src_pairs: GMemRead[I32],
        src_points: GMemRead[F64],
        src_modes: GMemRead[F64],
        src_joint_values: GMemRead[F64],
        src_joint_bounds: GMemRead[F64],
        src_caps: GMemRead[F64],
        src_anchor: GMemRead[F32],
        src_trial: GMemRead[F32],
        src_geometry: GMemRead[F32],
        src_coeff: GMemRead[F32],
        src_soft: GMemRead[F32],
        src_xyz: GMemRead[F32],
        src_thickness: GMemRead[F32],
        src_plane_mask: GMemRead[I32],
        src_status: GMemWrite[I32],
        src_boxes: Int32,
        src_joints: Int32,
        src_capacity: Int32,
        src_ns: Int32,
        src_stride: Int32,
        src_gamma: Float64,
        src_allowance: Float32,
        src_push: Float32,
        src_has_plane_mask: Boolean,
        src_scalar_cloth: GMemRead[I32],
        chord: GMemRead[F64],
        live: GMemRead[I32],
        capacity: Int32,
        masks: GMemReadWrite[U32],
        prefix: GMemReadWrite[I32],
        totals: GMemReadWrite[I32],
        ids: GMemWrite[I32],
        source_status: SourceStatus,
    ) -> None:
        thread = grid_stride()[0]
        warp, lane = (thread // 32, thread % 32)
        count = live.load(0)
        if thread == 0 and (count < 0 or count > capacity):
            source_status.overflow()
        count = min(max(count, 0), capacity)
        span, total = (words_per_warp(count, capacity), 0)
        end = min((warp + 1) * span, (count + 7) // 8)
        for word in cutlass.range(warp * span, end):
            i, h = (8 * word + lane // 4, lane % 4)
            keep = False
            if i < count:
                edge = src_pairs.load(5 * i) != 0
                if edge or h < 3:
                    a = src_pairs.load(5 * i + 1 + (h // 2 if edge else 0))
                    b = src_pairs.load(5 * i + 1 + (2 + h % 2 if edge else h + 1))
                    limit = src_gamma * src_coeff.load(8 * i + h)
                    if a >= src_ns or b >= src_ns:
                        limit = max(0.0, limit - 8e-07)
                    top = cutlass.Float64(0.0)
                    for k in cutlass.range_constexpr(3):
                        normal = cutlass.Float64(src_geometry.load(src_stride * i + k))
                        da, db = (
                            cutlass.Float64(chord.load(3 * a + k)),
                            cutlass.Float64(chord.load(3 * b + k)),
                        )
                        left = max(
                            0.0,
                            cute.math.mul(
                                -normal, da, rounding=cute.math.RoundingMode.UP
                            ),
                        )
                        right = max(
                            0.0,
                            cute.math.mul(
                                normal, db, rounding=cute.math.RoundingMode.UP
                            ),
                        )
                        term = cute.math.add(
                            left, right, rounding=cute.math.RoundingMode.UP
                        )
                        top = cute.math.add(
                            top, term, rounding=cute.math.RoundingMode.UP
                        )
                    keep = top > limit - 1e-14
            bits = cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
            if lane == 0:
                masks.store(bits, word)
                prefix.store(total, word)
            total += cutlass.Int32(cute.arch.popc(bits))
        if lane == 0:
            totals.store(total, warp)

    @cute.kernel
    def scan(
        self,
        totals: GMemReadWrite[I32],
        selected: GMemReadWrite[I32],
        warps: Int32,
        offset: Int32,
    ) -> None:
        scratch = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout((128,)), byte_alignment=4
        )
        scan_segments(totals, warps, selected, offset, scratch)

    @cute.kernel
    def write(
        self,
        masks: GMemReadWrite[U32],
        prefix: GMemReadWrite[I32],
        totals: GMemReadWrite[I32],
        live: GMemRead[I32],
        capacity: Int32,
        src_capacity: Int32,
        ids: GMemWrite[I32],
        source_status: SourceStatus,
    ) -> None:
        thread = grid_stride()[0]
        warp, lane = (thread // 32, thread % 32)
        count = min(max(0, live.load(0)), capacity)
        span = words_per_warp(count, capacity)
        end = min((warp + 1) * span, (count + 7) // 8)
        for word in cutlass.range(warp * span, end):
            bits, bit = (cutlass.Uint32(masks.load(word)), cutlass.Uint32(1) << lane)
            if bits & bit:
                index = (
                    totals.load(warp)
                    + prefix.load(word)
                    + cutlass.Int32(cute.arch.popc(bits & bit - cutlass.Uint32(1)))
                )
                if index < src_capacity:
                    ids.store(32 * word + lane, index)
                else:
                    source_status.overflow()


@aot_kernel("hybrid_prepare_point_modes")
class PointModesKernel(CuteKernel[JointSourceSpec]):
    @classmethod
    def default_spec(cls) -> JointSourceSpec:
        return JointSourceSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="prepare_point_modes",
            tensors=(
                SymbolicTensorSpec(
                    "src_box",
                    "int32",
                    (SymDim("src_box0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_owner",
                    "int32",
                    (SymDim("src_owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_cols",
                    "int32",
                    (SymDim("src_joint_cols0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_mesh_ids",
                    "int32",
                    (SymDim("src_mesh_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_mesh_count",
                    "int32",
                    (SymDim("src_mesh_count0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_pairs",
                    "int32",
                    (SymDim("src_pairs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_points",
                    "float64",
                    (SymDim("src_points0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_modes",
                    "float64",
                    (SymDim("src_modes0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_values",
                    "float64",
                    (SymDim("src_joint_values0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_bounds",
                    "float64",
                    (SymDim("src_joint_bounds0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_caps",
                    "float64",
                    (SymDim("src_caps0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_anchor",
                    "float32",
                    (SymDim("src_anchor0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_trial",
                    "float32",
                    (SymDim("src_trial0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_geometry",
                    "float32",
                    (SymDim("src_geometry0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_coeff",
                    "float32",
                    (SymDim("src_coeff0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_soft",
                    "float32",
                    (SymDim("src_soft0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_xyz",
                    "float32",
                    (SymDim("src_xyz0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_thickness",
                    "float32",
                    (SymDim("src_thickness0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_plane_mask",
                    "int32",
                    (SymDim("src_plane_mask0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_status",
                    "int32",
                    (SymDim("src_status0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_scalar_cloth",
                    "int32",
                    (SymDim("src_scalar_cloth0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane",
                    "float32",
                    (SymDim("plane0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "fixed",
                    "int32",
                    (SymDim("fixed0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "caps",
                    "float64",
                    (SymDim("caps0"),),
                    8,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "packed",
                    "float32",
                    (SymDim("packed0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cache",
                    "float64",
                    (SymDim("cache0"),),
                    8,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "chords",
                    "float64",
                    (SymDim("chords0"),),
                    8,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        src_box: CuteTensorLike,
        src_owner: CuteTensorLike,
        src_joint_cols: CuteTensorLike,
        src_mesh_ids: CuteTensorLike,
        src_mesh_count: CuteTensorLike,
        src_pairs: CuteTensorLike,
        src_points: CuteTensorLike,
        src_modes: CuteTensorLike,
        src_joint_values: CuteTensorLike,
        src_joint_bounds: CuteTensorLike,
        src_caps: CuteTensorLike,
        src_anchor: CuteTensorLike,
        src_trial: CuteTensorLike,
        src_geometry: CuteTensorLike,
        src_coeff: CuteTensorLike,
        src_soft: CuteTensorLike,
        src_xyz: CuteTensorLike,
        src_thickness: CuteTensorLike,
        src_plane_mask: CuteTensorLike,
        src_status: CuteTensorLike,
        src_boxes: Int32,
        src_joints: Int32,
        src_capacity: Int32,
        src_ns: Int32,
        src_stride: Int32,
        src_gamma: Float64,
        src_allowance: Float32,
        src_push: Float32,
        src_has_plane_mask: Boolean,
        src_scalar_cloth: CuteTensorLike,
        plane: CuteTensorLike,
        fixed: CuteTensorLike,
        bodies: Int32,
        rigid_points: Int32,
        caps: CuteTensorLike,
        packed: CuteTensorLike,
        cache: CuteTensorLike,
        chords: CuteTensorLike,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        src_box_view: GMemRead[I32] = GMemRead(src_box, alignment_bytes=4)
        src_owner_view: GMemRead[I32] = GMemRead(src_owner, alignment_bytes=4)
        src_joint_cols_view: GMemRead[I32] = GMemRead(src_joint_cols, alignment_bytes=4)
        src_mesh_ids_view: GMemRead[I32] = GMemRead(src_mesh_ids, alignment_bytes=4)
        src_mesh_count_view: GMemRead[I32] = GMemRead(src_mesh_count, alignment_bytes=4)
        src_pairs_view: GMemRead[I32] = GMemRead(src_pairs, alignment_bytes=4)
        src_points_view: GMemRead[F64] = GMemRead(src_points, alignment_bytes=8)
        src_modes_view: GMemRead[F64] = GMemRead(src_modes, alignment_bytes=8)
        src_joint_values_view: GMemRead[F64] = GMemRead(
            src_joint_values, alignment_bytes=8
        )
        src_joint_bounds_view: GMemRead[F64] = GMemRead(
            src_joint_bounds, alignment_bytes=8
        )
        src_caps_view: GMemRead[F64] = GMemRead(src_caps, alignment_bytes=8)
        src_anchor_view: GMemRead[F32] = GMemRead(src_anchor, alignment_bytes=4)
        src_trial_view: GMemRead[F32] = GMemRead(src_trial, alignment_bytes=4)
        src_geometry_view: GMemRead[F32] = GMemRead(src_geometry, alignment_bytes=4)
        src_coeff_view: GMemRead[F32] = GMemRead(src_coeff, alignment_bytes=4)
        src_soft_view: GMemRead[F32] = GMemRead(src_soft, alignment_bytes=4)
        src_xyz_view: GMemRead[F32] = GMemRead(src_xyz, alignment_bytes=4)
        src_thickness_view: GMemRead[F32] = GMemRead(src_thickness, alignment_bytes=4)
        src_plane_mask_view: GMemRead[I32] = GMemRead(src_plane_mask, alignment_bytes=4)
        src_status_view: GMemRead[I32] = GMemRead(src_status, alignment_bytes=4)
        src_scalar_cloth_view: GMemRead[I32] = GMemRead(
            src_scalar_cloth, alignment_bytes=4
        )
        plane_view: GMemRead[F32] = GMemRead(plane, alignment_bytes=4)
        fixed_view: GMemRead[I32] = GMemRead(fixed, alignment_bytes=4)
        caps_view: GMemWrite[F64] = GMemWrite(caps, alignment_bytes=8)
        packed_view: GMemWrite[F32] = GMemWrite(packed, alignment_bytes=4)
        cache_view: GMemWrite[F64] = GMemWrite(cache, alignment_bytes=8)
        chords_view: GMemWrite[F64] = GMemWrite(chords, alignment_bytes=8)
        self.kernel(
            src_box_view,
            src_owner_view,
            src_joint_cols_view,
            src_mesh_ids_view,
            src_mesh_count_view,
            src_pairs_view,
            src_points_view,
            src_modes_view,
            src_joint_values_view,
            src_joint_bounds_view,
            src_caps_view,
            src_anchor_view,
            src_trial_view,
            src_geometry_view,
            src_coeff_view,
            src_soft_view,
            src_xyz_view,
            src_thickness_view,
            src_plane_mask_view,
            src_status_view,
            src_boxes,
            src_joints,
            src_capacity,
            src_ns,
            src_stride,
            src_gamma,
            src_allowance,
            src_push,
            src_has_plane_mask,
            src_scalar_cloth_view,
            plane_view,
            fixed_view,
            bodies,
            rigid_points,
            caps_view,
            packed_view,
            cache_view,
            chords_view,
        ).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        src_box: GMemRead[I32],
        src_owner: GMemRead[I32],
        src_joint_cols: GMemRead[I32],
        src_mesh_ids: GMemRead[I32],
        src_mesh_count: GMemRead[I32],
        src_pairs: GMemRead[I32],
        src_points: GMemRead[F64],
        src_modes: GMemRead[F64],
        src_joint_values: GMemRead[F64],
        src_joint_bounds: GMemRead[F64],
        src_caps: GMemRead[F64],
        src_anchor: GMemRead[F32],
        src_trial: GMemRead[F32],
        src_geometry: GMemRead[F32],
        src_coeff: GMemRead[F32],
        src_soft: GMemRead[F32],
        src_xyz: GMemRead[F32],
        src_thickness: GMemRead[F32],
        src_plane_mask: GMemRead[I32],
        src_status: GMemRead[I32],
        src_boxes: Int32,
        src_joints: Int32,
        src_capacity: Int32,
        src_ns: Int32,
        src_stride: Int32,
        src_gamma: Float64,
        src_allowance: Float32,
        src_push: Float32,
        src_has_plane_mask: Boolean,
        src_scalar_cloth: GMemRead[I32],
        plane: GMemRead[F32],
        fixed: GMemRead[I32],
        bodies: Int32,
        rigid_points: Int32,
        caps: GMemWrite[F64],
        packed: GMemWrite[F32],
        cache: GMemWrite[F64],
        chords: GMemWrite[F64],
    ) -> None:
        t = grid_stride()[0]
        count = src_ns + bodies
        if t < count:
            write_box_cost(
                t,
                src_soft,
                plane,
                fixed,
                src_ns,
                bodies,
                caps,
                packed,
                src_scalar_cloth,
            )
        if t < src_ns:
            for axis in cutlass.range_constexpr(3):
                chords.store(src_soft.load(3 * t + axis), 3 * t + axis)
        slot = t - cute.ceil_div(count, 32) * 32
        valid = slot >= 0 and slot < 12 * rigid_points
        mask = cute.arch.vote_ballot_sync(valid)
        if valid:
            axis, k, point = (slot // 4 % 3, slot % 4, slot // 12)
            b = src_owner.load(src_ns + point)
            value = cutlass.Float64(0.0)
            for j in cutlass.range_constexpr(3):
                value += src_modes.load(
                    36 * b + 9 * k + 3 * axis + j
                ) * src_points.load(3 * point + j)
            cache.store(value, slot)
            chord = cutlass.Float64(src_trial.load(12 * b + axis)) - src_anchor.load(
                12 * b + axis
            )
            for j in cutlass.range_constexpr(4):
                chord += cute.arch.shuffle_sync(
                    value, j, mask=mask, mask_and_clamp=7199
                )
            if k == 0:
                chords.store(chord, 3 * src_ns + slot // 4)


@aot_kernel("hybrid_spatial_pack_cached_velocity")
class PackKernel(CuteKernel[JointSourceSpec]):
    @classmethod
    def default_spec(cls) -> JointSourceSpec:
        return JointSourceSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="spatial_pack_cached_velocity",
            tensors=(
                SymbolicTensorSpec(
                    "src_box",
                    "int32",
                    (SymDim("src_box0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_owner",
                    "int32",
                    (SymDim("src_owner0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_cols",
                    "int32",
                    (SymDim("src_joint_cols0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_mesh_ids",
                    "int32",
                    (SymDim("src_mesh_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_mesh_count",
                    "int32",
                    (SymDim("src_mesh_count0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_pairs",
                    "int32",
                    (SymDim("src_pairs0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_points",
                    "float64",
                    (SymDim("src_points0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_modes",
                    "float64",
                    (SymDim("src_modes0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_values",
                    "float64",
                    (SymDim("src_joint_values0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_joint_bounds",
                    "float64",
                    (SymDim("src_joint_bounds0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_caps",
                    "float64",
                    (SymDim("src_caps0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_anchor",
                    "float32",
                    (SymDim("src_anchor0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_trial",
                    "float32",
                    (SymDim("src_trial0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_geometry",
                    "float32",
                    (SymDim("src_geometry0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_coeff",
                    "float32",
                    (SymDim("src_coeff0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_soft",
                    "float32",
                    (SymDim("src_soft0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_xyz",
                    "float32",
                    (SymDim("src_xyz0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_thickness",
                    "float32",
                    (SymDim("src_thickness0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_plane_mask",
                    "int32",
                    (SymDim("src_plane_mask0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_status",
                    "int32",
                    (SymDim("src_status0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "src_scalar_cloth",
                    "int32",
                    (SymDim("src_scalar_cloth0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "count",
                    "int32",
                    (SymDim("count0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "columns",
                    "int32",
                    (SymDim("columns0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "values",
                    "float64",
                    (SymDim("values0"),),
                    8,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bounds",
                    "float64",
                    (SymDim("bounds0"),),
                    8,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "point_modes",
                    "float64",
                    (SymDim("point_modes0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        src_box: CuteTensorLike,
        src_owner: CuteTensorLike,
        src_joint_cols: CuteTensorLike,
        src_mesh_ids: CuteTensorLike,
        src_mesh_count: CuteTensorLike,
        src_pairs: CuteTensorLike,
        src_points: CuteTensorLike,
        src_modes: CuteTensorLike,
        src_joint_values: CuteTensorLike,
        src_joint_bounds: CuteTensorLike,
        src_caps: CuteTensorLike,
        src_anchor: CuteTensorLike,
        src_trial: CuteTensorLike,
        src_geometry: CuteTensorLike,
        src_coeff: CuteTensorLike,
        src_soft: CuteTensorLike,
        src_xyz: CuteTensorLike,
        src_thickness: CuteTensorLike,
        src_plane_mask: CuteTensorLike,
        src_status: Addressable,
        src_boxes: Int32,
        src_joints: Int32,
        src_capacity: Int32,
        src_ns: Int32,
        src_stride: Int32,
        src_gamma: Float64,
        src_allowance: Float32,
        src_push: Float32,
        src_has_plane_mask: Boolean,
        src_scalar_cloth: CuteTensorLike,
        count: CuteTensorLike,
        columns: CuteTensorLike,
        values: CuteTensorLike,
        bounds: CuteTensorLike,
        point_modes: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        src_box_view: GMemRead[I32] = GMemRead(src_box, alignment_bytes=4)
        src_owner_view: GMemRead[I32] = GMemRead(src_owner, alignment_bytes=4)
        src_joint_cols_view: GMemRead[I32] = GMemRead(src_joint_cols, alignment_bytes=4)
        src_mesh_ids_view: GMemRead[I32] = GMemRead(src_mesh_ids, alignment_bytes=4)
        src_mesh_count_view: GMemRead[I32] = GMemRead(src_mesh_count, alignment_bytes=4)
        src_pairs_view: GMemRead[I32] = GMemRead(src_pairs, alignment_bytes=4)
        src_points_view: GMemRead[F64] = GMemRead(src_points, alignment_bytes=8)
        src_modes_view: GMemRead[F64] = GMemRead(src_modes, alignment_bytes=8)
        src_joint_values_view: GMemRead[F64] = GMemRead(
            src_joint_values, alignment_bytes=8
        )
        src_joint_bounds_view: GMemRead[F64] = GMemRead(
            src_joint_bounds, alignment_bytes=8
        )
        src_caps_view: GMemRead[F64] = GMemRead(src_caps, alignment_bytes=8)
        src_anchor_view: GMemRead[F32] = GMemRead(src_anchor, alignment_bytes=4)
        src_trial_view: GMemRead[F32] = GMemRead(src_trial, alignment_bytes=4)
        src_geometry_view: GMemRead[F32] = GMemRead(src_geometry, alignment_bytes=4)
        src_coeff_view: GMemRead[F32] = GMemRead(src_coeff, alignment_bytes=4)
        src_soft_view: GMemRead[F32] = GMemRead(src_soft, alignment_bytes=4)
        src_xyz_view: GMemRead[F32] = GMemRead(src_xyz, alignment_bytes=4)
        src_thickness_view: GMemRead[F32] = GMemRead(src_thickness, alignment_bytes=4)
        src_plane_mask_view: GMemRead[I32] = GMemRead(src_plane_mask, alignment_bytes=4)
        src_status_view: GMemWrite[I32] = GMemWrite(src_status, alignment_bytes=4)
        src_scalar_cloth_view: GMemRead[I32] = GMemRead(
            src_scalar_cloth, alignment_bytes=4
        )
        count_view: GMemWrite[I32] = GMemWrite(count, alignment_bytes=4)
        columns_view: GMemWrite[I32] = GMemWrite(columns, alignment_bytes=4)
        values_view: GMemWrite[F64] = GMemWrite(values, alignment_bytes=8)
        bounds_view: GMemWrite[F64] = GMemWrite(bounds, alignment_bytes=8)
        point_modes_view: GMemRead[F64] = GMemRead(point_modes, alignment_bytes=8)
        source_status = SourceStatus(self.spec, src_status.iterator)
        base_blocks = max(1, cute.ceil_div(src_boxes + src_joints, 32))
        mesh_blocks = min(256, cute.ceil_div(src_capacity, 128))
        self.kernel(
            src_box_view,
            src_owner_view,
            src_joint_cols_view,
            src_mesh_ids_view,
            src_mesh_count_view,
            src_pairs_view,
            src_points_view,
            src_modes_view,
            src_joint_values_view,
            src_joint_bounds_view,
            src_caps_view,
            src_anchor_view,
            src_trial_view,
            src_geometry_view,
            src_coeff_view,
            src_soft_view,
            src_xyz_view,
            src_thickness_view,
            src_plane_mask_view,
            src_status_view,
            src_boxes,
            src_joints,
            src_capacity,
            src_ns,
            src_stride,
            src_gamma,
            src_allowance,
            src_push,
            src_has_plane_mask,
            src_scalar_cloth_view,
            count_view,
            columns_view,
            values_view,
            bounds_view,
            point_modes_view,
            cutlass.Int32(base_blocks),
            source_status,
        ).launch(
            grid=(base_blocks + mesh_blocks, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        src_box: GMemRead[I32],
        src_owner: GMemRead[I32],
        src_joint_cols: GMemRead[I32],
        src_mesh_ids: GMemRead[I32],
        src_mesh_count: GMemRead[I32],
        src_pairs: GMemRead[I32],
        src_points: GMemRead[F64],
        src_modes: GMemRead[F64],
        src_joint_values: GMemRead[F64],
        src_joint_bounds: GMemRead[F64],
        src_caps: GMemRead[F64],
        src_anchor: GMemRead[F32],
        src_trial: GMemRead[F32],
        src_geometry: GMemRead[F32],
        src_coeff: GMemRead[F32],
        src_soft: GMemRead[F32],
        src_xyz: GMemRead[F32],
        src_thickness: GMemRead[F32],
        src_plane_mask: GMemRead[I32],
        src_status: GMemWrite[I32],
        src_boxes: Int32,
        src_joints: Int32,
        src_capacity: Int32,
        src_ns: Int32,
        src_stride: Int32,
        src_gamma: Float64,
        src_allowance: Float32,
        src_push: Float32,
        src_has_plane_mask: Boolean,
        src_scalar_cloth: GMemRead[I32],
        count: GMemWrite[I32],
        columns: GMemWrite[I32],
        values: GMemWrite[F64],
        bounds: GMemWrite[F64],
        point_modes: GMemRead[F64],
        base_blocks: Int32,
        source_status: SourceStatus,
    ) -> None:
        source = SourceRows(
            src_box,
            src_owner,
            src_joint_cols,
            src_mesh_ids,
            src_mesh_count,
            src_pairs,
            src_points,
            src_modes,
            src_joint_values,
            src_joint_bounds,
            src_caps,
            src_anchor,
            src_trial,
            src_geometry,
            src_coeff,
            src_soft,
            src_xyz,
            src_thickness,
            src_plane_mask,
            source_status,
            src_boxes,
            src_joints,
            src_capacity,
            src_ns,
            src_stride,
            src_gamma,
            src_allowance,
            src_push,
            src_has_plane_mask,
            src_scalar_cloth,
        )
        block = cute.arch.block_idx()[0]
        if block < base_blocks:
            allocator = cutlass.utils.SmemAllocator()
            planes = allocator.allocate_tensor(
                cutlass.Float64,
                cute.make_ordered_layout((14, 32), order=(1, 0)),
                byte_alignment=8,
            )
            scales = allocator.allocate_tensor(
                cutlass.Float64, cute.make_layout((32,)), byte_alignment=8
            )
            redundant = allocator.allocate_tensor(
                cutlass.Int32, cute.make_layout((32,)), byte_alignment=4
            )
            write_velocity_rows(
                source,
                count,
                columns,
                values,
                bounds,
                point_modes,
                planes,
                scales,
                redundant,
            )
        else:
            write_velocity_endpoints(
                block - base_blocks,
                cute.arch.grid_dim()[0] - base_blocks,
                source,
                columns,
                values,
                bounds,
                point_modes,
            )


@aot_kernel("hybrid_joint_rows")
class JointRowsKernel(CuteKernel[JointSourceSpec]):
    @classmethod
    def default_spec(cls) -> JointSourceSpec:
        return JointSourceSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="joint_rows",
            tensors=(
                SymbolicTensorSpec(
                    "anchor", "float32", (SymDim("anchor0"),), 4, "read"
                ),
                SymbolicTensorSpec("trial", "float32", (SymDim("trial0"),), 4, "read"),
                SymbolicTensorSpec(
                    "all_modes", "float64", (SymDim("all_modes0"),), 8, "read"
                ),
                SymbolicTensorSpec("joint", "int32", (SymDim("joint0"),), 4, "read"),
                SymbolicTensorSpec(
                    "frames", "float64", (SymDim("frames0"),), 8, "read"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
                SymbolicTensorSpec(
                    "values", "float64", (SymDim("values0"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "bounds", "float64", (SymDim("bounds0"),), 8, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        return LaunchConfig(grid=(blocks, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        anchor: CuteTensorLike,
        trial: CuteTensorLike,
        all_modes: CuteTensorLike,
        joint: CuteTensorLike,
        frames: CuteTensorLike,
        status: Addressable,
        values: CuteTensorLike,
        bounds: CuteTensorLike,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemRead(anchor, alignment_bytes=4),
            GMemRead(trial, alignment_bytes=4),
            GMemRead(all_modes, alignment_bytes=8),
            GMemRead(joint, alignment_bytes=4),
            GMemRead(frames, alignment_bytes=8),
            GMemWrite(status, alignment_bytes=4),
            GMemWrite(values, alignment_bytes=8),
            GMemWrite(bounds, alignment_bytes=8),
            SourceStatus(self.spec, status.iterator),
        ).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        anchor: GMemRead[F32],
        trial: GMemRead[F32],
        all_modes: GMemRead[F64],
        joint: GMemRead[I32],
        frames: GMemRead[F64],
        status: GMemWrite[I32],
        values: GMemWrite[F64],
        bounds: GMemWrite[F64],
        source_status: SourceStatus,
    ) -> None:
        t, j = (cute.arch.thread_idx()[0], cute.arch.block_idx()[0])
        parent, child = (joint.load(6 * j), joint.load(6 * j + 1))
        slide, first = (joint.load(6 * j + 2) != 0, joint.load(6 * j + 3))
        pf, cf = local_arrays(2, (12,), cutlass.Float64)
        for k in cutlass.range_constexpr(12):
            pf[k], cf[k] = (frames.load(24 * j + k), frames.load(24 * j + 12 + k))
        allocator = cutlass.utils.SmemAllocator()
        prep_buf = allocator.allocate_tensor(
            cutlass.Float64, cute.make_layout((21,)), byte_alignment=8
        )
        inv_buf = allocator.allocate_tensor(
            cutlass.Float64,
            cute.make_ordered_layout((3, 3), order=(1, 0)),
            byte_alignment=8,
        )
        mid_buf = allocator.allocate_tensor(
            cutlass.Float64, cute.make_layout((21,)), byte_alignment=8
        )
        result_buf = allocator.allocate_tensor(
            cutlass.Float64, cute.make_layout((6,)), byte_alignment=8
        )
        corr2_buf = allocator.allocate_tensor(
            cutlass.Float64,
            cute.make_ordered_layout((3, 3), order=(1, 0)),
            byte_alignment=8,
        )
        gain_buf = allocator.allocate_tensor(
            cutlass.Float64, cute.make_layout((3,)), byte_alignment=8
        )
        transverse_buf = allocator.allocate_tensor(
            cutlass.Float64,
            cute.make_ordered_layout((3, 14), order=(1, 0)),
            byte_alignment=8,
        )
        valid0_buf = allocator.allocate_tensor(
            cutlass.Int32, cute.make_layout((1,)), byte_alignment=4
        )
        valid1_buf = allocator.allocate_tensor(
            cutlass.Int32, cute.make_layout((1,)), byte_alignment=4
        )
        with (
            EndpointValueWorkspace(self.spec, prep_buf) as prep_ws,
            EndpointValueWorkspace(self.spec, inv_buf) as inv_ws,
            EndpointValueWorkspace(self.spec, mid_buf) as mid_ws,
            EndpointValueWorkspace(self.spec, result_buf) as result_ws,
            EndpointValueWorkspace(self.spec, corr2_buf) as corr2_ws,
            EndpointValueWorkspace(self.spec, gain_buf) as gain_ws,
            EndpointValueWorkspace(self.spec, transverse_buf) as transverse_ws,
            EndpointScanWorkspace(self.spec, valid0_buf) as valid0_ws,
            EndpointScanWorkspace(self.spec, valid1_buf) as valid1_ws,
        ):
            with prep_ws.produce_stage() as prep_out:
                if t < 3:
                    prep_out.store(
                        attachment_at(anchor, 12 * child, cf, 0, t, True)
                        - attachment_at(anchor, 12 * parent, pf, 0, t, True),
                        t,
                    )
                if slide and t < 9:
                    i, k = (t // 3, t % 3)
                    prep_out.store(
                        attachment_at(anchor, 12 * parent, pf, 3 + 3 * k, i, False),
                        3 + (3 * i + k),
                    )
                    r = cutlass.Float64(0.0)
                    for m in cutlass.range_constexpr(4):
                        r += abs(all_modes.load(36 * parent + 9 * m + 3 * i + k))
                    prep_out.store(r, 12 + (3 * i + k))
            cute.arch.sync_threads()
            with prep_ws.consume_stage() as prep:
                with (
                    inv_ws.produce_stage() as inv_out,
                    valid0_ws.produce_stage() as valid0_out,
                ):
                    ok = cutlass.Boolean(True)
                    if slide and t < 32:
                        ok = inverse_shared(prep.as_read_view(), 3, inv_out)
                    if t == 0:
                        valid0_out.store(cutlass.Int32(ok), 0)
                cute.arch.sync_threads()
                with inv_ws.consume_stage() as inv, valid0_ws.consume_stage() as valid0:
                    initial_ok = valid0.as_read_view().load(0) != 0
                    with mid_ws.produce_stage() as mid_out:
                        if slide and initial_ok:
                            if t < 3:
                                mid_out.store(
                                    inv.as_read_view().load((t, 0))
                                    * prep.as_read_view().load(0)
                                    + inv.as_read_view().load((t, 1))
                                    * prep.as_read_view().load(1)
                                    + inv.as_read_view().load((t, 2))
                                    * prep.as_read_view().load(2),
                                    t,
                                )
                            if t < 9:
                                i, k = (t // 3, t % 3)
                                g = cutlass.Float64(0.0)
                                for q in cutlass.range_constexpr(3):
                                    for h in cutlass.range_constexpr(3):
                                        g += (
                                            abs(inv.as_read_view().load((i, q)))
                                            * prep.as_read_view().load(12 + (3 * q + h))
                                            * abs(pf[3 + 3 * k + h])
                                        )
                                mid_out.store(g, 3 + (3 * i + k))
                                mid_out.store(
                                    cutlass.Float64(i == k) - g, 12 + (3 * i + k)
                                )
                    cute.arch.sync_threads()
                    with mid_ws.consume_stage() as mid:
                        with result_ws.produce_stage() as result_out:
                            if slide and initial_ok and (t < 3):
                                a, r = (cutlass.Float64(0.0), cutlass.Float64(0.0))
                                for k in cutlass.range_constexpr(3):
                                    a += pf[3 + 3 * k + t] * mid.as_read_view().load(k)
                                    r += mid.as_read_view().load(3 + (3 * t + k))
                                result_out.store(a, t)
                                result_out.store(r, 3 + t)
                        cute.arch.sync_threads()
                        with result_ws.consume_stage() as result:
                            with (
                                corr2_ws.produce_stage() as corr2_out,
                                valid1_ws.produce_stage() as valid1_out,
                            ):
                                ok = initial_ok
                                if slide and initial_ok:
                                    ok = (
                                        result.as_read_view().load(3 + 0) < 1.0
                                        and result.as_read_view().load(3 + 1) < 1.0
                                        and (result.as_read_view().load(3 + 2) < 1.0)
                                    )
                                    if ok and t < 32:
                                        ok = inverse_shared(
                                            mid.as_read_view(), 12, corr2_out
                                        )
                                if t == 0:
                                    valid1_out.store(cutlass.Int32(ok), 0)
                                    if not ok:
                                        source_status.overflow()
                            cute.arch.sync_threads()
                            with (
                                corr2_ws.consume_stage() as corr2,
                                valid1_ws.consume_stage() as valid1,
                            ):
                                valid = valid1.as_read_view().load(0) != 0
                                with gain_ws.produce_stage() as gain_out:
                                    if slide and valid and (t < 3):
                                        gain_out.store(
                                            corr2.as_read_view().load((t, 0))
                                            * result.as_read_view().load(3 + 0)
                                            + corr2.as_read_view().load((t, 1))
                                            * result.as_read_view().load(3 + 1)
                                            + corr2.as_read_view().load((t, 2))
                                            * result.as_read_view().load(3 + 2),
                                            t,
                                        )
                                cute.arch.sync_threads()
                                with gain_ws.consume_stage() as gain:
                                    with (
                                        transverse_ws.produce_stage() as transverse_out
                                    ):
                                        if valid and slide and (t < 14):
                                            net, local_material = local_arrays(
                                                2, (3,), cutlass.Float64
                                            )
                                            for axis in cutlass.range_constexpr(3):
                                                local_material[axis] = (
                                                    result.as_read_view().load(axis)
                                                )
                                            for axis in cutlass.range_constexpr(3):
                                                if t >= 7:
                                                    net[axis] = motion_at(
                                                        anchor,
                                                        trial,
                                                        all_modes,
                                                        12 * child,
                                                        36 * child,
                                                        cf,
                                                        0,
                                                        axis,
                                                        t - 7,
                                                        True,
                                                    )
                                                else:
                                                    net[axis] = -motion_at(
                                                        anchor,
                                                        trial,
                                                        all_modes,
                                                        12 * parent,
                                                        36 * parent,
                                                        pf,
                                                        0,
                                                        axis,
                                                        t,
                                                        True,
                                                    ) - motion_at(
                                                        anchor,
                                                        trial,
                                                        all_modes,
                                                        12 * parent,
                                                        36 * parent,
                                                        local_material,
                                                        0,
                                                        axis,
                                                        t,
                                                        False,
                                                    )
                                            for i in cutlass.range_constexpr(3):
                                                transverse_out.store(
                                                    inv.as_read_view().load((i, 0))
                                                    * net[0]
                                                    + inv.as_read_view().load((i, 1))
                                                    * net[1]
                                                    + inv.as_read_view().load((i, 2))
                                                    * net[2],
                                                    (i, t),
                                                )
                                    cute.arch.sync_threads()
                                    with transverse_ws.consume_stage() as transverse:
                                        if valid:
                                            rows = joint.load(6 * j + 5)
                                            for entry in cutlass.range(
                                                t, rows * 14, cute.arch.block_dim()[0]
                                            ):
                                                row, col = (entry // 14, entry % 14)
                                                a, rhs = (
                                                    cutlass.Float64(0.0),
                                                    cutlass.Float64(0.0),
                                                )
                                                if slide and row < 24:
                                                    i, k = (row // 12, row % 6 // 2)
                                                    sign, other = (
                                                        1 if row // 6 % 2 else -1,
                                                        1 if row % 2 else -1,
                                                    )
                                                    a = (
                                                        sign
                                                        * transverse.as_read_view().load(
                                                            (i, col)
                                                        )
                                                        + other
                                                        * gain.as_read_view().load(i)
                                                        * transverse.as_read_view().load(
                                                            (k, col)
                                                        )
                                                    )
                                                    rhs = max(
                                                        abs(mid.as_read_view().load(i)),
                                                        cutlass.Float64(
                                                            0.0001 / 1.4142135623730951
                                                        ),
                                                    ) - sign * mid.as_read_view().load(
                                                        i
                                                    )
                                                else:
                                                    r = row - 24 if slide else row
                                                    axis, sign = (
                                                        r % 3,
                                                        1 if r % 6 < 3 else -1,
                                                    )
                                                    point = not slide and r < 6
                                                    off = (
                                                        3 * (r // 6)
                                                        if rows == 24
                                                        else 0
                                                        if point
                                                        else 3
                                                        + 3 * (r // 6 if slide else 2)
                                                    )
                                                    error = (
                                                        prep.as_read_view().load(axis)
                                                        if point
                                                        else attachment_at(
                                                            anchor,
                                                            12 * child,
                                                            cf,
                                                            off,
                                                            axis,
                                                            False,
                                                        )
                                                        - attachment_at(
                                                            anchor,
                                                            12 * parent,
                                                            pf,
                                                            off,
                                                            axis,
                                                            False,
                                                        )
                                                    )
                                                    if col >= 7:
                                                        a = sign * motion_at(
                                                            anchor,
                                                            trial,
                                                            all_modes,
                                                            12 * child,
                                                            36 * child,
                                                            cf,
                                                            off,
                                                            axis,
                                                            col - 7,
                                                            point,
                                                        )
                                                    else:
                                                        a = -sign * motion_at(
                                                            anchor,
                                                            trial,
                                                            all_modes,
                                                            12 * parent,
                                                            36 * parent,
                                                            pf,
                                                            off,
                                                            axis,
                                                            col,
                                                            point,
                                                        )
                                                    limit = max(
                                                        abs(error),
                                                        joint_tolerance(point),
                                                    )
                                                    if not slide:
                                                        trial_error = attachment_at(
                                                            trial,
                                                            12 * child,
                                                            cf,
                                                            off,
                                                            axis,
                                                            point,
                                                        ) - attachment_at(
                                                            trial,
                                                            12 * parent,
                                                            pf,
                                                            off,
                                                            axis,
                                                            point,
                                                        )
                                                        limit = max(
                                                            limit, abs(trial_error)
                                                        )
                                                    rhs = limit - sign * error
                                                values.store(a, 14 * first + entry)
                                                if col == 0:
                                                    bounds.store(rhs, first + row)
