"""Ordered nomination, compaction and bounded component admission."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float64, Int32
from cutlass.utils import SmemAllocator
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, U8, U32, U64, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import nextafter
from enjade.core.geometry.features.common import grid_stride
from enjade.solver.hybrid_dat.admission.common import column
from enjade.solver.hybrid_dat.joint_sources.common import scan_segments
from enjade.solver.hybrid_dat.selection.common import (
    before_lane,
    first_lane,
    label_root,
    merge_labels,
)
from enjade.solver.hybrid_dat.selection.components import FailureFlag, SelectionCounters
from enjade.solver.hybrid_dat.selection.spec import SelectionSpec


@aot_kernel("hybrid_live_select")
@variants(
    SelectionSpec(1024),
    SelectionSpec(4096),
    SelectionSpec(6144),
    SelectionSpec(11264),
    SelectionSpec(0),
)
class LiveSelectKernel(CuteKernel[SelectionSpec]):
    @classmethod
    def default_spec(cls) -> SelectionSpec:
        return SelectionSpec(1024)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="live_select",
            tensors=(
                SymbolicTensorSpec(
                    "bases", "int32", (SymDim("bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "matrix", "float64", (SymDim("matrix_size"),), 8, "read"
                ),
                SymbolicTensorSpec("rhs", "float64", (SymDim("rhs_size"),), 8, "read"),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "upper", "float32", (SymDim("upper_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "precise", "float64", (SymDim("precise_size"),), 8, "read"
                ),
                SymbolicTensorSpec("live", "int32", (SymDim("live_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "round_", "int32", (SymDim("round__size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "keep", "uint8", (SymDim("keep_size"),), 1, "readwrite"
                ),
                SymbolicTensorSpec(
                    "pattern", "uint32", (SymDim("pattern_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "scale", "float64", (SymDim("scale_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "endpoint", "float64", (SymDim("endpoint_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "dual", "float32", (SymDim("dual_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "pred_x", "float32", (SymDim("pred_x_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "best", "uint64", (SymDim("best_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "keys", "uint64", (SymDim("keys_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "missing", "int32", (SymDim("missing_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "rows", "int32", (SymDim("rows_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "count", "int32", (SymDim("count_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "pair_keys", "int32", (SymDim("pair_keys_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "out_bases", "int32", (SymDim("out_bases_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "out_matrix", "float64", (SymDim("out_matrix_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "out_rhs", "float64", (SymDim("out_rhs_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "subset_mask", "uint32", (SymDim("subset_mask_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "seed", "int32", (SymDim("seed_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "totals", "int32", (SymDim("totals_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(min(workers, 32), 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        bases: CuteTensorLike,
        matrix: CuteTensorLike,
        rhs: CuteTensorLike,
        x: CuteTensorLike,
        upper: CuteTensorLike,
        precise: CuteTensorLike,
        live: CuteTensorLike,
        round_: CuteTensorLike,
        keep: CuteTensorLike,
        pattern: CuteTensorLike,
        scale: CuteTensorLike,
        endpoint: CuteTensorLike,
        dual: CuteTensorLike,
        pred_x: CuteTensorLike,
        best: Addressable,
        keys: CuteTensorLike,
        missing: Addressable,
        rows: CuteTensorLike,
        count: CuteTensorLike,
        pair_keys: CuteTensorLike,
        out_bases: CuteTensorLike,
        out_matrix: CuteTensorLike,
        out_rhs: CuteTensorLike,
        subset_mask: CuteTensorLike,
        seed: Addressable,
        totals: CuteTensorLike,
        status: Addressable,
        n: Int32,
        maximum: Int32,
        component_limit: Int32,
        tolerance: Float64,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        bases_view: GMemRead[I32] = GMemRead(bases, alignment_bytes=4)
        matrix_view: GMemRead[F64] = GMemRead(matrix, alignment_bytes=8)
        rhs_view: GMemRead[F64] = GMemRead(rhs, alignment_bytes=8)
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        upper_view: GMemRead[F32] = GMemRead(upper, alignment_bytes=4)
        precise_view: GMemRead[F64] = GMemRead(precise, alignment_bytes=8)
        live_view: GMemRead[I32] = GMemRead(live, alignment_bytes=4)
        round__view: GMemRead[I32] = GMemRead(round_, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            FailureFlag(self.spec, status.iterator), alignment_bytes=4
        )
        keep_view: GMemReadWrite[U8] = GMemReadWrite(keep, alignment_bytes=1)
        pattern_view: GMemRead[U32] = GMemRead(pattern, alignment_bytes=4)
        scale_view: GMemRead[F64] = GMemRead(scale, alignment_bytes=8)
        endpoint_view: GMemRead[F64] = GMemRead(endpoint, alignment_bytes=8)
        dual_view: GMemRead[F32] = GMemRead(dual, alignment_bytes=4)
        pred_x_view: GMemRead[F32] = GMemRead(pred_x, alignment_bytes=4)
        best_view: GMemReadWrite[U64] = GMemReadWrite(best, alignment_bytes=8)
        keys_view: GMemReadWrite[U64] = GMemReadWrite(keys, alignment_bytes=8)
        missing_view: GMemReadWrite[I32] = GMemReadWrite(missing, alignment_bytes=4)
        rows_view: GMemReadWrite[I32] = GMemReadWrite(rows, alignment_bytes=4)
        count_view: GMemReadWrite[I32] = GMemReadWrite(count, alignment_bytes=4)
        pair_keys_view: GMemReadWrite[I32] = GMemReadWrite(pair_keys, alignment_bytes=4)
        out_bases_view: GMemWrite[I32] = GMemWrite(out_bases, alignment_bytes=4)
        out_matrix_view: GMemWrite[F64] = GMemWrite(out_matrix, alignment_bytes=8)
        out_rhs_view: GMemWrite[F64] = GMemWrite(out_rhs, alignment_bytes=8)
        subset_mask_view: GMemWrite[U32] = GMemWrite(subset_mask, alignment_bytes=4)
        seed_view: GMemReadWrite[I32] = GMemReadWrite(seed, alignment_bytes=4)
        totals_view: GMemReadWrite[I32] = GMemReadWrite(totals, alignment_bytes=4)
        counters = SelectionCounters(
            self.spec, missing.iterator, best.iterator, seed.iterator
        )
        block = [128, 1, 1]
        self.clear_selection(best_view, missing_view, seed_view, n, False).launch(
            grid=[min(workers, 32), 1, 1], block=block, stream=stream
        )
        self.kernel(
            bases_view,
            matrix_view,
            rhs_view,
            x_view,
            upper_view,
            precise_view,
            live_view,
            round__view,
            status_view,
            keep_view,
            pattern_view,
            scale_view,
            endpoint_view,
            dual_view,
            pred_x_view,
            best_view,
            keys_view,
            tolerance,
            counters,
        ).launch(grid=[min(workers, 192), 1, 1], block=block, stream=stream)
        self.live_nominate(
            live_view, bases_view, pattern_view, best_view, keys_view, keep_view
        ).launch(grid=[min(workers, 192), 1, 1], block=block, stream=stream)
        capacity = cute.size(keep)
        self.compact_flags(keep_view, rows_view, totals_view, capacity, False).launch(
            grid=[min(workers, 128), 1, 1], block=block, stream=stream
        )
        self.scan_endpoint_segments(
            totals_view, 4 * min(workers, 128), count_view
        ).launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)
        self.compact_flags(keep_view, rows_view, totals_view, capacity, True).launch(
            grid=[min(workers, 128), 1, 1], block=block, stream=stream
        )
        self.live_pairs(
            count_view, rows_view, pattern_view, bases_view, pair_keys_view
        ).launch(grid=[min(workers, 32), 1, 1], block=block, stream=stream)
        self.restrict_components(
            rows_view,
            count_view,
            keep_view,
            pair_keys_view,
            component_limit,
            n,
            counters,
        ).launch(grid=[1, 1, 1], block=block, stream=stream)
        self.clear_selection(best_view, missing_view, seed_view, n, True).launch(
            grid=[min(workers, 32), 1, 1], block=block, stream=stream
        )
        self.live_pack(
            live_view,
            count_view,
            rows_view,
            bases_view,
            matrix_view,
            rhs_view,
            pattern_view,
            endpoint_view,
            scale_view,
            upper_view,
            out_bases_view,
            out_matrix_view,
            out_rhs_view,
            subset_mask_view,
            n,
            maximum,
            counters,
        ).launch(grid=[min(workers, 64), 1, 1], block=block, stream=stream)

    @cute.kernel
    def scan_endpoint_segments(
        self, totals: GMemReadWrite[I32], warps: int | Int32, count: GMemReadWrite[I32]
    ) -> None:
        smem = SmemAllocator()
        scratch = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 4)
        scan_segments(totals, warps, count, 0, scratch)

    @cute.kernel
    def kernel(
        self,
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        x: GMemRead[F32],
        upper: GMemRead[F32],
        precise: GMemRead[F64],
        live: GMemRead[I32],
        round_: GMemRead[I32],
        status: GMemWrite[I32],
        keep: GMemReadWrite[U8],
        pattern: GMemRead[U32],
        scale: GMemRead[F64],
        endpoint: GMemRead[F64],
        dual: GMemRead[F32],
        pred_x: GMemRead[F32],
        best: GMemReadWrite[U64],
        keys: GMemReadWrite[U64],
        tolerance: Float64,
        counters: SelectionCounters,
    ) -> None:
        m = live.load(0)
        t, step = grid_stride()
        for i in cutlass.range(t, m, step):
            if not cute.math.isfinite(rhs.load(i)):
                status.store(cutlass.Int32(1), 0)
            before_rounding = -rhs.load(i)
            gap = -rhs.load(i)
            roundoff = cutlass.Float64(0.0)
            packed = pattern.load(i)
            seed = round_.load(0) == 0
            retained = keep.load(i) != 0
            row_scale = scale.load(i)
            if seed:
                gap = endpoint.load(i)
                before_rounding = gap
            else:
                for k in cutlass.range_constexpr(14):
                    if packed & cutlass.Uint32(1) << k:
                        v = matrix.load(k * m + i)
                        j = column(bases, i, k)
                        value = x.load(j)
                        if not retained:
                            y = precise.load(9 + j)
                            if cutlass.Float32(y) != value:
                                y = cutlass.Float64(value)
                            before_rounding = cute.math.fma(v, y, before_rounding)
                        gap = cute.math.fma(v, cutlass.Float64(value), gap)
                        if retained and value > 0.0 and (value < upper.load(j)):
                            roundoff += abs(v) * cutlass.Float64(
                                nextafter(value, cutlass.Float32(float("inf"))) - value
                            )
            if not cute.math.isfinite(gap) or (retained and gap > tolerance):
                status.store(cutlass.Int32(1), 0)
            retain = retained and gap >= -max(1e-10 * row_scale, 2.0 * roundoff)
            miss = not retained and (
                before_rounding > 1e-10 * row_scale or gap > tolerance
            )
            complete = round_.load(0) >= 12
            if complete:
                keep.store(cutlass.Uint8(retained or miss), i)
            else:
                keep.store(cutlass.Uint8(retain), i)
            key = cutlass.Uint64(0)
            if (seed and dual.load(i) > 0.0 or miss) and row_scale > 0.0:
                if miss:
                    counters.miss()
                if not complete and (not seed or dual.load(i) != 0.0):
                    score = dual.load(i)
                    if not seed:
                        exceeded = cutlass.Float64(0.0)
                        if gap > tolerance:
                            exceeded = gap
                        score = cutlass.Float32(
                            max(before_rounding, exceeded) / row_scale
                        )
                    key = cutlass.Uint64(
                        score.bitcast(cutlass.Uint32)
                    ) << 32 | cutlass.Uint64(~cutlass.Uint32(i))
                    for k in cutlass.range_constexpr(14):
                        if packed & cutlass.Uint32(1) << k:
                            positive = packed & cutlass.Uint32(1) << 16 + k != 0
                            j = column(bases, i, k)
                            value = x.load(j)
                            if seed:
                                value = pred_x.load(j)
                            if (
                                positive
                                and value > 0.0
                                or (not positive and value < upper.load(j))
                            ) and key > best.load(j):
                                counters.nominate(j, key)
            keys.store(key, i)

    @cute.kernel
    def live_nominate(
        self,
        live: GMemRead[I32],
        bases: GMemRead[I32],
        pattern: GMemRead[U32],
        best: GMemReadWrite[U64],
        keys: GMemReadWrite[U64],
        keep: GMemReadWrite[U8],
    ) -> None:
        t, step = grid_stride()
        for i in cutlass.range(t, live.load(0), step):
            if keys.load(i) != 0:
                for k in cutlass.range_constexpr(14):
                    if pattern.load(i) & cutlass.Uint32(1) << k:
                        best_active = best.load(column(bases, i, k)) == keys.load(i)
                        if best_active:
                            keep.store(cutlass.Uint8(2), i)

    @cute.kernel
    def live_pairs(
        self,
        count: GMemReadWrite[I32],
        rows: GMemReadWrite[I32],
        pattern: GMemRead[U32],
        bases: GMemRead[I32],
        pair_keys: GMemReadWrite[I32],
    ) -> None:
        t, step = grid_stride()
        for p in cutlass.range(t, count.load(0), step):
            i = rows.load(p)
            for side in cutlass.range_constexpr(2):
                value = cutlass.Int32(-1)
                if pattern.load(i) & cutlass.Uint32(127) << 7 * side:
                    value = column(bases, i, 7 * side)
                pair_keys.store(value, 2 * p + side)

    @cute.kernel
    def live_pack(
        self,
        live: GMemRead[I32],
        count: GMemReadWrite[I32],
        rows: GMemReadWrite[I32],
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        pattern: GMemRead[U32],
        endpoint: GMemRead[F64],
        scale: GMemRead[F64],
        upper: GMemRead[F32],
        out_bases: GMemWrite[I32],
        out_matrix: GMemWrite[F64],
        out_rhs: GMemWrite[F64],
        subset_mask: GMemWrite[U32],
        n: Int32,
        maximum: Int32,
        counters: SelectionCounters,
    ) -> None:
        m = count.load(0)
        t, step = grid_stride()
        if m <= maximum:
            for i in cutlass.range(t, m, step):
                j = rows.load(i)
                for side in cutlass.range_constexpr(2):
                    base = cutlass.Int32(bases.load(2 * j + side))
                    if base < -1:
                        offset = 2 * maximum + 14 * i + 7 * side
                        for h in cutlass.range_constexpr(7):
                            out_bases.store(bases.load(-1 - base + h), offset + h)
                        base = -1 - offset
                    out_bases.store(base, 2 * i + side)
                out_rhs.store(rhs.load(j), i)
                packed = pattern.load(j)
                subset_mask.store(packed, i)
                for h in cutlass.range_constexpr(14):
                    out_matrix.store(matrix.load(h * live.load(0) + j), h * m + i)
                if endpoint.load(j) > 1e-10 * scale.load(j):
                    unit = True
                    for k in cutlass.range_constexpr(14):
                        if packed & cutlass.Uint32(1) << k:
                            unit = unit and upper.load(column(bases, j, k)) == 1.0
                    if unit:
                        added = cutlass.Int32(0)
                        for k in cutlass.range_constexpr(14):
                            if packed & cutlass.Uint32(1) << 16 + k:
                                col = column(bases, j, k)
                                old = counters.mark(col)
                                if old == 0:
                                    added += 1
                        if added:
                            counters.add(n, added)

    @cute.kernel
    def restrict_components(
        self,
        rows: GMemReadWrite[I32],
        count: GMemReadWrite[I32],
        keep: GMemReadWrite[U8],
        pair_keys: GMemReadWrite[I32],
        component_limit: Int32,
        n: Int32,
        counters: SelectionCounters,
    ) -> None:
        "Bound component width while preserving the selected-row order."
        smem = SmemAllocator()
        index_type = cutlass.Uint16 if self.spec.width else cutlass.Int32
        size_type = cutlass.Int32 if self.spec.width <= 6144 else cutlass.Uint16
        if cutlass.const_expr(self.spec.width == 0):
            ptr = cute.recast_ptr(counters.best, dtype=cutlass.Int32)
            parent = cute.make_tensor(ptr, cute.make_layout((n,)))
            size = cute.make_tensor(ptr + n, cute.make_layout((n,)))
        else:
            parent = smem.allocate_tensor(
                index_type, cute.make_layout((self.spec.width,)), 4
            )
            size = smem.allocate_tensor(
                size_type, cute.make_layout((self.spec.width,)), 4
            )
        aa = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 4)
        bb = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 4)
        tags = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128,)), 4)
        edge_bits = smem.allocate_tensor(cutlass.Uint32, cute.make_layout((4,)), 4)
        lengths = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 4)
        t = cute.arch.thread_idx()[0]
        count_value = count.load(0)
        if cutlass.const_expr(self.spec.width <= 6144):
            for j in cutlass.range(t, n, 128):
                size[j] = j
            cute.arch.sync_threads()
            for k in cutlass.range(t, count_value, 128):
                if keep.load(rows.load(k)) == 1:
                    a, b = (pair_keys.load(2 * k), pair_keys.load(2 * k + 1))
                    if a >= 0 and b >= 0:
                        merge_labels(size, a, b)
            cute.arch.sync_threads()
            for j in cutlass.range(t, n, 128):
                parent[j] = index_type(label_root(size, j))
            cute.arch.sync_threads()
            for j in cutlass.range(t, n, 128):
                size[j] = 0
            cute.arch.sync_threads()
            for j in cutlass.range(t, n, 128):
                cute.arch.atomic_add(
                    size.iterator + cutlass.Int32(parent[j]), cutlass.Int32(1)
                )
        else:
            for j in cutlass.range(t, n, 128):
                parent[j], size[j] = (index_type(j), index_type(1))
        cute.arch.sync_threads()
        dest = cutlass.Int32(0)
        first_pass = 2 if self.spec.width <= 6144 else 1
        for phase in cutlass.range(first_pass, 3):
            for first in cutlass.range(0, count_value, 128):
                k = first + t
                row, a, b, tag = (
                    cutlass.Int32(0),
                    cutlass.Int32(-1),
                    cutlass.Int32(-1),
                    cutlass.Int32(0),
                )
                if k < count_value:
                    row = rows.load(k)
                    a, b = (pair_keys.load(2 * k), pair_keys.load(2 * k + 1))
                    tag = cutlass.Int32(keep.load(row))
                aa[t], bb[t], tags[t] = (a, b, tag)
                cute.arch.sync_threads()
                join = False
                if tag == phase and a >= 0 and (b >= 0) and (a != b):
                    a, b = (label_root(parent, a), label_root(parent, b))
                    if a != b:
                        if (
                            phase == 2
                            and cutlass.Int32(size[a]) + cutlass.Int32(size[b])
                            > component_limit
                        ):
                            tags[t] = -1
                        else:
                            aa[t], bb[t] = (a, b)
                            join = True
                mask = cute.arch.vote_ballot_sync(join)
                if t % 32 == 0:
                    edge_bits[t // 32] = mask
                cute.arch.sync_threads()
                if t == 0:
                    for w in cutlass.range(4):
                        bits = edge_bits[w]
                        while bits != 0:
                            i = 32 * w + first_lane(bits)
                            bits &= bits - cutlass.Uint32(1)
                            a, b = (
                                label_root(parent, aa[i], True),
                                label_root(parent, bb[i], True),
                            )
                            if a != b:
                                total = cutlass.Int32(size[a]) + cutlass.Int32(size[b])
                                if phase == 2 and total > component_limit:
                                    tags[i] = -1
                                else:
                                    if size[a] < size[b]:
                                        a, b = (b, a)
                                    parent[b], size[a] = (
                                        index_type(a),
                                        size_type(total),
                                    )
                cute.arch.sync_threads()
                if phase == 2:
                    if k < count_value and tags[t] < 0:
                        keep.store(cutlass.Uint8(0), row)
                    mask = cute.arch.vote_ballot_sync(k < count_value and tags[t] > 0)
                    warp, lane = (t // 32, t % 32)
                    if lane == 0:
                        lengths[warp] = cute.arch.popc(mask)
                    cute.arch.sync_threads()
                    prefix, total = (cutlass.Int32(0), cutlass.Int32(0))
                    for w in cutlass.range_constexpr(4):
                        if w < warp:
                            prefix += lengths[w]
                        total += lengths[w]
                    if mask & cutlass.Uint32(1) << lane:
                        rows.store(row, dest + prefix + before_lane(mask, lane))
                    dest += total
                cute.arch.sync_threads()
        if t == 0:
            count.store(dest, 0)

    @cute.kernel
    def compact_flags(
        self,
        keep: GMemReadWrite[U8],
        rows: GMemReadWrite[I32],
        totals: GMemReadWrite[I32],
        capacity: Int32,
        scatter: Constexpr[bool],
    ) -> None:
        "Assign consecutive ranges to warps so compaction preserves original row IDs."
        t = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        warp, lane = (t // 32, t % 32)
        span = cute.ceil_div(capacity, 32 * 4 * cute.arch.grid_dim()[0]) * 32
        offset = cutlass.Int32(0)
        if cutlass.const_expr(scatter):
            offset = totals.load(warp)
        for base in cutlass.range(warp * span, min(capacity, (warp + 1) * span), 32):
            i = base + lane
            selected = cutlass.Boolean(False)
            if i < capacity:
                selected = keep.load(i) != 0
            flags = cute.arch.vote_ballot_sync(selected)
            if cutlass.const_expr(scatter):
                selected_active = selected
                if selected_active:
                    rows.store(i, offset + before_lane(flags, lane))
            offset += cutlass.Int32(cute.arch.popc(flags))
        if cutlass.const_expr(not scatter):
            lane_active = lane == 0
            if lane_active:
                totals.store(offset, warp)

    @cute.kernel
    def clear_selection(
        self,
        best: GMemReadWrite[U64],
        missing: GMemReadWrite[I32],
        seed: GMemReadWrite[I32],
        n: Int32,
        pack: Constexpr[bool],
    ) -> None:
        t, step = grid_stride()
        if cutlass.const_expr(pack):
            for j in cutlass.range(t, n + 10, step):
                seed.store(0, j)
        else:
            if t == 0:
                missing.store(0, 0)
            for j in cutlass.range(t, n, step):
                best.store(cutlass.Uint64(0), j)
