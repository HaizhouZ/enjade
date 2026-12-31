"""Upper-bound propagation, component width screening and direct dispatch."""

from cutlass.cute import Boolean, Float, Float64, Int32, Integer, Pointer, Uint64
from cutlass.utils import SmemAllocator
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, U64, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.common import block_any
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import eliminate_pair
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.features.common import grid_stride
from enjade.solver.hybrid_dat.admission.common import column, float_up, propagate_bounds
from enjade.solver.hybrid_dat.admission.components import BoundMinimum
from enjade.solver.hybrid_dat.admission.spec import AdmissionSpec
from enjade.solver.hybrid_dat.joint_sources.common import (
    normalized_bound,
)
from enjade.solver.hybrid_dat.screening.components import Reductions
from enjade.solver.hybrid_dat.screening.spec import EntrySpec, ScreenSpec
from enjade.solver.hybrid_dat.selection.common import label_root, merge_labels


@common_kernel
@cute.jit
def pair_caps(
    m: Integer,
    bases: GMemRead[I32],
    matrix: GMemRead[F64],
    rhs: GMemRead[F64],
    parent: Addressable,
    gain: Addressable,
    bias: Addressable,
    upper: Addressable,
    leader: Addressable | None = None,
) -> None:
    """Intersect each shared budget with the selected implication in either direction."""
    cute.arch.sync_threads()
    for i in cutlass.range(cute.arch.thread_idx()[0], m, cute.arch.block_dim()[0]):
        x, y, nnz = (cutlass.Int32(-1), cutlass.Int32(-1), cutlass.Int32(0))
        e, c = (cutlass.Float64(0), cutlass.Float64(0))
        for k in cutlass.range_constexpr(14):
            v = matrix.load(k * m + i)
            if v != 0:
                nnz += 1
                x, e = (y, c)
                y, c = (column(bases, i, k), v)
        if nnz == 2 and e > 0 and (c > 0) and (x != y):
            for side in cutlass.range_constexpr(2):
                j, other, u, v = (x, y, e, c) if side == 0 else (y, x, c, e)
                slot = j
                if cutlass.const_expr(leader is not None):
                    assert leader is not None
                    slot = leader[j]
                if slot != 2147483647:
                    other_active = parent[slot] == other
                    if other_active:
                        bound = eliminate_pair(
                            cutlass.Float64(1),
                            gain[slot],
                            bias[slot],
                            v,
                            -u,
                            rhs.load(i),
                            False,
                        )
                        ptr = cute.recast_ptr(
                            upper.iterator + slot, dtype=cutlass.Uint64
                        )
                        cute.arch.atomic_min(
                            ptr, max(cutlass.Float64(0), bound).bitcast(cutlass.Uint64)
                        )
    cute.arch.sync_threads()


@common_kernel
@cute.jit
def compose_upper(
    hi: Float, g: Float, d: Float, parent_hi: Float, parent_g: Float, parent_d: Float
) -> tuple[Float, Float, Float]:
    up = cute.math.RoundingMode.UP
    return (
        min(hi, cute.math.fma(g, parent_hi, d, rounding=up)),
        cute.math.mul(g, parent_g, rounding=up),
        cute.math.fma(g, parent_d, d, rounding=up),
    )


@common_kernel
@cute.jit
def eliminate_upper_corner(
    m: Integer,
    n: Integer,
    bases: GMemRead[I32],
    matrix: GMemRead[F64],
    rhs: GMemRead[F64],
    cap: GMemRead[F32],
    cost: GMemRead[F32],
    output: GMemWrite[F32],
    tolerance: Float64,
    capacity: Integer,
    leader: Addressable,
    parent: Addressable,
    upper: Addressable,
    gain: Addressable,
    bias: Addressable,
) -> tuple[bool | Boolean, Integer]:
    """Compose selected upper inequalities and certify against every row."""
    t = cute.arch.thread_idx()[0]
    passes = cutlass.Int32(0)
    success = False
    (predecessors,) = local_arrays(1, (4,), cutlass.Int32)
    valid_shape = m > 0 and m <= 1024 and (m <= capacity) and (n >= 1) and (n <= 4096)
    if valid_shape:
        bad, miss, shrinks = (False, False, False)
        for j in cutlass.range(t, n, 256):
            leader[j] = 2147483647
            bad = bad or not (
                cap.load(j) >= 0.0
                and cute.math.isfinite(cap.load(j))
                and (cost.load(j) >= 0.0)
                and cute.math.isfinite(cost.load(j))
            )
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(4):
            i = t + 256 * k
            predecessors[k] = -1
            if i < m:
                j, p = (cutlass.Int32(-1), cutlass.Int32(-1))
                positive, negative = (cutlass.Int32(0), cutlass.Int32(0))
                a, b = (cutlass.Float64(0.0), cutlass.Float64(0.0))
                bound = rhs.load(i)
                excess = -bound
                bad = bad or not cute.math.isfinite(bound)
                for h in cutlass.range_constexpr(14):
                    v = matrix.load(h * m + i)
                    if v != 0.0:
                        c = column(bases, i, h)
                        bad = bad or c < 0 or c >= n or (not cute.math.isfinite(v))
                        if c >= 0 and c < n:
                            term = cute.math.mul(
                                v,
                                cutlass.Float64(cap.load(c)),
                                rounding=cute.math.RoundingMode.UP,
                            )
                            excess = cute.math.add(
                                excess, term, rounding=cute.math.RoundingMode.UP
                            )
                        if v > 0.0:
                            positive += 1
                            a, j = (v, c)
                        else:
                            negative += 1
                            b, p = (-v, c)
                miss = miss or not excess <= tolerance
                upper[i], bias[i], gain[i] = (0.0, 0.0, 0.0)
                parent[i] = -1
                if (
                    positive == 1
                    and negative <= 1
                    and (j >= 0)
                    and (j < n)
                    and (p < n)
                    and (p != j)
                ):
                    cute.arch.atomic_min(leader.iterator + j, i)
                    pc = cutlass.Float64(0.0)
                    if p >= 0:
                        pc = cutlass.Float64(cap.load(p))
                    implied, g, d = normalized_bound(a, b, bound, pc)
                    bound_hi = min(cutlass.Float64(cap.load(j)), implied)
                    bias[i], gain[i] = (d, g)
                    bad = (
                        bad or not cute.math.isfinite(g) or (not cute.math.isfinite(d))
                    )
                    upper[i] = bound_hi
                    shrinks = shrinks or bound_hi < cap.load(j)
                    parent[i] = p
                    predecessors[k] = p
                if positive == 2 and negative == 0:
                    shrinks = True
        any_bad = block_any(bad)
        any_miss = block_any(miss)
        any_shrinks = block_any(shrinks)
        if not any_bad and (not any_miss):
            for j in cutlass.range(t, n, 256):
                output.store(cap.load(j), j)
            success = True
        elif not any_bad and any_shrinks:
            pair_caps(m, bases, matrix, rhs, parent, gain, bias, upper, leader)
            for k in cutlass.range_constexpr(4):
                i, p = (t + 256 * k, predecessors[k])
                if i < m and p >= 0:
                    parent[i] = -1
                    if leader[p] != 2147483647:
                        parent[i] = leader[p]
            cute.arch.sync_threads()
            span = cutlass.Int32(1)
            hi, ga, bi = local_arrays(3, (4,), cutlass.Float64)
            next_parent = local_arrays(1, (4,), cutlass.Int32)[0]
            active = True
            while span < m and active:
                active = False
                for k in cutlass.range_constexpr(4):
                    i = t + 256 * k
                    p = cutlass.Int32(-1)
                    if i < m:
                        p = parent[i]
                    next_parent[k] = -2
                    if p >= 0:
                        active = True
                        hi[k], ga[k], bi[k] = compose_upper(
                            upper[i], gain[i], bias[i], upper[p], gain[p], bias[p]
                        )
                        next_parent[k] = parent[p]
                        bad = (
                            bad
                            or not cute.math.isfinite(hi[k])
                            or (not cute.math.isfinite(ga[k]))
                            or (not cute.math.isfinite(bi[k]))
                            or (hi[k] < 0.0)
                        )
                active = block_any(active)
                if active:
                    for k in cutlass.range_constexpr(4):
                        if next_parent[k] != -2:
                            i = t + 256 * k
                            upper[i], gain[i], bias[i], parent[i] = (
                                hi[k],
                                ga[k],
                                bi[k],
                                next_parent[k],
                            )
                    cute.arch.sync_threads()
                    passes += 1
                    span *= 2
            for i in cutlass.range(t, m, 256):
                excess = -rhs.load(i)
                for h in cutlass.range_constexpr(14):
                    v = matrix.load(h * m + i)
                    if v != 0.0:
                        j = column(bases, i, h)
                        l = leader[j]
                        x = cap.load(j)
                        if l != 2147483647:
                            x = float_up(upper[l])
                        bad = bad or not (x >= 0.0 and x <= cap.load(j))
                        term = cute.math.mul(
                            v, cutlass.Float64(x), rounding=cute.math.RoundingMode.UP
                        )
                        excess = cute.math.add(
                            excess, term, rounding=cute.math.RoundingMode.UP
                        )
                bad = bad or not excess <= tolerance
            any_bad = block_any(bad)
            if not any_bad:
                for j in cutlass.range(t, n, 256):
                    value = cap.load(j)
                    if leader[j] != 2147483647:
                        value = float_up(upper[leader[j]])
                    output.store(value, j)
                success = True
    return (success, passes)


@aot_kernel("hybrid_dat_dispatch_entry")
class EntryKernel(CuteKernel[EntrySpec]):
    @classmethod
    def default_spec(cls) -> EntrySpec:
        return EntrySpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="dat_dispatch_entry",
            tensors=(
                SymbolicTensorSpec(
                    "bases", "int32", (SymDim("bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "matrix", "float64", (SymDim("matrix_size"),), 8, "read"
                ),
                SymbolicTensorSpec("rhs", "float64", (SymDim("rhs_size"),), 8, "read"),
                SymbolicTensorSpec("cap", "float32", (SymDim("cap_size"),), 4, "read"),
                SymbolicTensorSpec("live", "int32", (SymDim("live_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "cost", "float32", (SymDim("cost_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "output", "float32", (SymDim("output_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "state", "int32", (SymDim("state_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1))

    @cute.jit
    def launch(
        self,
        bases: CuteTensorLike,
        matrix: CuteTensorLike,
        rhs: CuteTensorLike,
        cap: CuteTensorLike,
        live: CuteTensorLike,
        cost: CuteTensorLike,
        output: CuteTensorLike,
        status: Addressable,
        state: Addressable,
        n: Int32,
        capacity: Int32,
        tolerance: Float64,
        handle: Uint64,
        stream: CuteStreamLike,
    ) -> None:
        bases_view: GMemRead[I32] = GMemRead(bases, alignment_bytes=4)
        matrix_view: GMemRead[F64] = GMemRead(matrix, alignment_bytes=8)
        rhs_view: GMemRead[F64] = GMemRead(rhs, alignment_bytes=8)
        cap_view: GMemRead[F32] = GMemRead(cap, alignment_bytes=4)
        live_view: GMemRead[I32] = GMemRead(live, alignment_bytes=4)
        cost_view: GMemRead[F32] = GMemRead(cost, alignment_bytes=4)
        output_view: GMemWrite[F32] = GMemWrite(output, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        state_view: GMemReadWrite[I32] = GMemReadWrite(state, alignment_bytes=4)
        self.kernel(
            bases_view,
            matrix_view,
            rhs_view,
            cap_view,
            live_view,
            cost_view,
            output_view,
            status_view,
            state_view,
            n,
            capacity,
            tolerance,
            handle,
            status.iterator,
        ).launch(grid=(1, 1, 1), block=(self.spec.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        cap: GMemRead[F32],
        live: GMemRead[I32],
        cost: GMemRead[F32],
        output: GMemWrite[F32],
        status: GMemReadWrite[I32],
        state: GMemReadWrite[I32],
        n: Int32,
        capacity: Int32,
        tolerance: Float64,
        handle: Uint64,
        flags: Pointer,
    ) -> None:
        """Dispatch the packed spatial problem, certifying small inputs in place."""
        smem = SmemAllocator()
        leader = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4096,)), 4)
        parent = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)), 4)
        upper = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 8)
        gain = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 8)
        bias = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 8)
        t = cute.arch.thread_idx()[0]
        rows = live.load(0)
        packed = status.load(2) == 0 and rows >= 0 and (rows <= capacity)
        corner, passes = (False, cutlass.Int32(0))
        if packed and rows == 0:
            bad = cutlass.Boolean(False)
            for j in cutlass.range(t, n, cute.arch.block_dim()[0]):
                value = cap.load(j)
                bad = bad or not (
                    value >= 0.0
                    and cute.math.isfinite(value)
                    and (cost.load(j) >= 0.0)
                    and cute.math.isfinite(cost.load(j))
                )
                output.store(value, j)
            failed = block_any(bad)
            if t == 0 and failed:
                cute.arch.atomic_or(flags + 2, cutlass.Int32(32))
            corner = True
        elif packed and n <= 4096 and (rows <= 1024):
            corner, passes = eliminate_upper_corner(
                rows,
                n,
                bases,
                matrix,
                rhs,
                cap,
                cost,
                output,
                tolerance,
                capacity,
                leader,
                parent,
                upper,
                gain,
                bias,
            )
        if t == 0:
            native = packed and rows < 4096 and (not (rows <= 1024 and n <= 4096))
            decision = cutlass.Int32(0)
            if corner:
                decision = 2
            elif native:
                decision = 4
            elif packed and rows >= 4096:
                decision = 5
            state.store(decision, 0)
            state.store(0, 1)
            state.store(0, 2)
            state.store(0, 4)
            state.store(passes, 3)
            set_conditional(handle, cutlass.Uint32(not corner and (not native)))


@aot_kernel("hybrid_dat_screen_and_certify_batch")
@variants(ScreenSpec(False), ScreenSpec(True))
class ScreenKernel(CuteKernel[ScreenSpec]):
    @classmethod
    def default_spec(cls) -> ScreenSpec:
        return ScreenSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="dat_screen_and_certify_batch",
            tensors=(
                SymbolicTensorSpec("live", "int32", (SymDim("live_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "bases", "int32", (SymDim("bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "matrix", "float64", (SymDim("matrix_size"),), 8, "read"
                ),
                SymbolicTensorSpec("rhs", "float64", (SymDim("rhs_size"),), 8, "read"),
                SymbolicTensorSpec(
                    "source", "float32", (SymDim("source_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "cost", "float32", (SymDim("cost_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "working", "float32", (SymDim("working_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "parents", "int32", (SymDim("parents_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "counts", "int32", (SymDim("counts_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "leaders", "uint64", (SymDim("leaders_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "corner", "float32", (SymDim("corner_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "write"),
                SymbolicTensorSpec(
                    "state", "int32", (SymDim("state_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        return LaunchConfig(grid=(min(workers, 32), 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        live: CuteTensorLike,
        bases: CuteTensorLike,
        matrix: CuteTensorLike,
        rhs: CuteTensorLike,
        source: CuteTensorLike,
        cost: CuteTensorLike,
        working: Addressable,
        parents: Addressable,
        counts: Addressable,
        leaders: Addressable,
        corner: CuteTensorLike,
        x: CuteTensorLike,
        state: Addressable,
        n: Int32,
        limit: Int32,
        tolerance: Float64,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        live_view: GMemRead[I32] = GMemRead(live, alignment_bytes=4)
        bases_view: GMemRead[I32] = GMemRead(bases, alignment_bytes=4)
        matrix_view: GMemRead[F64] = GMemRead(matrix, alignment_bytes=8)
        rhs_view: GMemRead[F64] = GMemRead(rhs, alignment_bytes=8)
        source_view: GMemRead[F32] = GMemRead(source, alignment_bytes=4)
        cost_view: GMemRead[F32] = GMemRead(cost, alignment_bytes=4)
        working_view: GMemReadWrite[F32] = GMemReadWrite(working, alignment_bytes=4)
        parents_view: GMemReadWrite[I32] = GMemReadWrite(parents, alignment_bytes=4)
        counts_view: GMemReadWrite[I32] = GMemReadWrite(counts, alignment_bytes=4)
        leaders_view: GMemReadWrite[U64] = GMemReadWrite(leaders, alignment_bytes=8)
        corner_view: GMemReadWrite[F32] = GMemReadWrite(corner, alignment_bytes=4)
        x_view: GMemWrite[F32] = GMemWrite(x, alignment_bytes=4)
        state_view: GMemReadWrite[I32] = GMemReadWrite(state, alignment_bytes=4)
        reductions = Reductions(self.spec, parents, counts.iterator, state.iterator)
        minimum = BoundMinimum(
            AdmissionSpec(), cute.recast_ptr(working.iterator, dtype=cutlass.Uint32)
        )
        nominations = BoundMinimum(AdmissionSpec(), leaders.iterator)
        self.kernel(n, parents_view, counts_view, leaders_view).launch(
            grid=(min(workers, 32), 1, 1), block=(128, 1, 1), stream=stream
        )
        self.screen_bounds(
            live_view,
            bases_view,
            matrix_view,
            rhs_view,
            source_view,
            minimum,
            nominations,
        ).launch(grid=(min(workers, 128), 1, 1), block=(128, 1, 1), stream=stream)
        if cutlass.const_expr(self.spec.has_corner):
            self.compose_selected(
                live_view,
                bases_view,
                matrix_view,
                rhs_view,
                source_view,
                cost_view,
                leaders_view,
                corner_view,
                state_view,
                n,
            ).launch(grid=(1, 1, 1), block=(n, 1, 1), stream=stream)
        self.positive_edges(
            live_view,
            bases_view,
            matrix_view,
            rhs_view,
            working_view,
            corner_view,
            tolerance,
            reductions,
        ).launch(grid=(min(workers, 128), 1, 1), block=(128, 1, 1), stream=stream)
        self.count_roots(n, reductions).launch(
            grid=(min(workers, 32), 1, 1), block=(128, 1, 1), stream=stream
        )
        self.check_width(n, counts_view, limit, state_view, corner_view, x_view).launch(
            grid=(1, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def screen_bounds(
        self,
        live: GMemRead[I32],
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        source: GMemRead[F32],
        minimum: BoundMinimum,
        nominations: BoundMinimum,
    ) -> None:
        propagate_bounds(
            live, bases, matrix, rhs, source, minimum, nominations, self.spec.has_corner
        )

    @cute.kernel
    def kernel(
        self,
        n: Int32,
        parents: GMemReadWrite[I32],
        counts: GMemReadWrite[I32],
        leaders: GMemReadWrite[U64],
    ) -> None:
        t, step = grid_stride()
        for j in cutlass.range(t, n, step):
            parents.store(j, j)
            counts.store(0, j)
            if cutlass.const_expr(self.spec.has_corner):
                leaders.store(cutlass.Uint64(18446744073709551615), j)

    @cute.kernel
    def positive_edges(
        self,
        live: GMemRead[I32],
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        working: GMemReadWrite[F32],
        corner: GMemReadWrite[F32],
        tolerance: Float64,
        reductions: Reductions,
    ) -> None:
        """Join positive columns of rows violated even at the supplied bound."""
        m = live.load(0)
        t, step = grid_stride()
        for i in cutlass.range(t, m, step):
            lower = -rhs.load(i)
            excess = lower
            first = cutlass.Int32(-1)
            for k in cutlass.range_constexpr(14):
                a = matrix.load(k * m + i)
                if a != 0.0:
                    j = column(bases, i, k)
                    if cutlass.const_expr(self.spec.has_corner):
                        term = cute.math.mul(
                            a,
                            cutlass.Float64(corner.load(j)),
                            rounding=cute.math.RoundingMode.UP,
                        )
                        excess = cute.math.add(
                            excess, term, rounding=cute.math.RoundingMode.UP
                        )
                    term = cute.math.mul(
                        a,
                        cutlass.Float64(working.load(j)),
                        rounding=cute.math.RoundingMode.DOWN,
                    )
                    lower = cute.math.add(
                        lower, term, rounding=cute.math.RoundingMode.DOWN
                    )
                    if a > 0.0 and working.load(j) > 0.0 and (first < 0):
                        first = j
            if cutlass.const_expr(self.spec.has_corner):
                excess_active = not excess <= tolerance
                if excess_active:
                    reductions.invalidate()
            if lower > 0.0 and first >= 0:
                for k in cutlass.range_constexpr(14):
                    v = matrix.load(k * m + i)
                    if v > 0.0:
                        j = column(bases, i, k)
                        if working.load(j) > 0.0:
                            merge_labels(reductions.parents, first, j)

    @cute.kernel
    def count_roots(self, n: Int32, reductions: Reductions) -> None:
        t, step = grid_stride()
        for j in cutlass.range(t, n, step):
            root = label_root(reductions.parents, j)
            reductions.count(root)

    @cute.kernel
    def compose_selected(
        self,
        live: GMemRead[I32],
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        cap: GMemRead[F32],
        cost: GMemRead[F32],
        leaders: GMemReadWrite[U64],
        corner: GMemReadWrite[F32],
        state: GMemReadWrite[I32],
        n: Int32,
    ) -> None:
        """Compose the selected single-positive inequalities by pointer doubling."""
        smem = SmemAllocator()
        parent = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1024,)), 4)
        gain = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 8)
        bias = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 8)
        upper = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 8)
        j = cute.arch.thread_idx()[0]
        m = live.load(0)
        p = cutlass.Int32(-1)
        g, d, hi = (cutlass.Float64(0.0), cutlass.Float64(0.0), cutlass.Float64(0.0))
        bad = False
        if j < n:
            hi = cutlass.Float64(cap.load(j))
            bad = not (
                hi >= 0.0
                and cute.math.isfinite(hi)
                and (cost.load(j) >= 0.0)
                and cute.math.isfinite(cost.load(j))
            )
            if leaders.load(j) != cutlass.Uint64(18446744073709551615):
                i = cutlass.Int32(cutlass.Uint32(leaders.load(j)))
                a, b = (cutlass.Float64(0.0), cutlass.Float64(0.0))
                for h in cutlass.range_constexpr(14):
                    v = matrix.load(h * m + i)
                    if v > 0.0:
                        a = v
                    if v < 0.0:
                        b = -v
                        p = column(bases, i, h)
                pc = cutlass.Float64(0.0)
                if p >= 0:
                    pc = cutlass.Float64(cap.load(p))
                implied, g, d = normalized_bound(a, b, rhs.load(i), pc)
                hi = min(hi, implied)
            parent[j], gain[j], bias[j], upper[j] = (p, g, d, hi)
        pair_caps(m, bases, matrix, rhs, parent, gain, bias, upper)
        if j < n:
            hi = upper[j]
        passes = cutlass.Int32(0)
        span = cutlass.Int32(1)
        active = True
        while span < n and active:
            active = block_any(p >= 0)
            if active:
                if p >= 0:
                    hi, g, d = compose_upper(hi, g, d, upper[p], gain[p], bias[p])
                    p = parent[p]
                cute.arch.sync_threads()
                if j < n:
                    upper[j], parent[j], gain[j], bias[j] = (hi, p, g, d)
                passes += 1
                span *= 2
        if j < n:
            value = float_up(hi)
            corner.store(value, j)
            bad = bad or not (
                value >= 0.0
                and value <= cap.load(j)
                and cute.math.isfinite(d)
                and cute.math.isfinite(g)
            )
        invalid = block_any(bad)
        if j == 0:
            state.store(cutlass.Int32(0 if invalid else 2), 0)
            state.store(passes, 3)

    @cute.kernel
    def check_width(
        self,
        n: Int32,
        counts: GMemReadWrite[I32],
        threshold: Int32,
        state: GMemReadWrite[I32],
        corner: GMemReadWrite[F32],
        x: GMemWrite[F32],
    ) -> None:
        smem = SmemAllocator()
        largest = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
        t = cute.arch.thread_idx()[0]
        certified = False
        if cutlass.const_expr(self.spec.has_corner):
            certified = state.load(0) == 2
        if certified:
            for j in cutlass.range(t, n, cute.arch.block_dim()[0]):
                x.store(corner.load(j), j)
        else:
            w = cutlass.Int32(0)
            for j in cutlass.range(t, n, cute.arch.block_dim()[0]):
                w = max(w, counts.load(j))
            if t == 0:
                largest[0] = 0
            cute.arch.sync_threads()
            cute.arch.atomic_max(largest.iterator, w)
            cute.arch.sync_threads()
            if t == 0:
                state.store(largest[0], 4)
                state.store(cutlass.Int32(0 if largest[0] > threshold else 3), 0)
