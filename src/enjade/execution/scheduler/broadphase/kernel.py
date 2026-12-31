from __future__ import annotations

from cutlass.cute import Float32, Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    LaunchConfig,
)
from kCuteDSL.dsl import cute
from kCuteDSL.dsl import cutlass as c
from kCuteDSL.types import F32, I32, I64, CuteStreamLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.common import block_any
from enjade.backend.device.components import AtomicCounts, AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.accd.common import triangle_interval
from enjade.core.geometry.wide_bvh.common import outside_root
from enjade.execution.scheduler.broadphase.common import (
    eligible,
    first_lane,
    grid_addresses,
    grid_emit,
    grid_group,
    grid_inside,
    grid_key,
    grid_overlaps,
    grid_store,
    grid_traverse,
    inspect,
    query_bounds,
    read_bounds,
    support,
)
from enjade.execution.scheduler.broadphase.components import (
    BucketReader,
    BucketWriter,
    CellHeads,
    CounterBank,
    Scene,
)
from enjade.execution.scheduler.broadphase.spec import (
    BuildSpec,
    GuardSpec,
    LocalSpec,
    PairsSpec,
    SearchSpec,
    TileSpec,
)
from enjade.execution.scheduler.broadphase.workspace import ChangeWorkspace


@aot_kernel("broadphase_pairs")
@variants(PairsSpec(False, False), PairsSpec(False, True), PairsSpec(True, False))
class PairsKernel(CuteKernel[PairsSpec]):
    @classmethod
    def default_spec(cls) -> PairsSpec:
        return PairsSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pairs",
            tensors=(
                SymbolicTensorSpec(
                    "bounds", "float32", (SymDim("bounds_size"),), 4, "read"
                ),
                SymbolicTensorSpec("dop", "float32", (SymDim("dop_size"),), 4, "read"),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "step", "float32", (SymDim("step_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "settings", "float32", (SymDim("settings_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "size", "int32", (SymDim("size_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("rows", "int32", (SymDim("rows_size"),), 4, "write"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "pairs", "int32", (SymDim("pairs_size"),), 4, "read"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        bounds: Addressable,
        dop: Addressable,
        x: Addressable,
        step: Addressable,
        settings: Addressable,
        control: Addressable,
        size: Addressable,
        rows: Addressable,
        status: Addressable,
        cap: Int32,
        slack: Float32,
        pairs: Addressable,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        bounds_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(bounds.iterator, bounds.layout), alignment_bytes=4
        )
        dop_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(dop.iterator, dop.layout), alignment_bytes=4
        )
        x_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(x.iterator, x.layout), alignment_bytes=4
        )
        step_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(step.iterator, step.layout), alignment_bytes=4
        )
        settings_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(settings.iterator, settings.layout), alignment_bytes=4
        )
        control_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(control.iterator, control.layout), alignment_bytes=4
        )
        size_view: GMemReadWrite[I32] = GMemReadWrite(
            CounterBank(self.spec, size.iterator), alignment_bytes=4
        )
        rows_view: GMemWrite[I32] = GMemWrite(
            cute.make_tensor(rows.iterator, rows.layout), alignment_bytes=4
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        pairs_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(pairs.iterator, pairs.layout), alignment_bytes=4
        )
        self.kernel(
            bounds_view,
            dop_view,
            x_view,
            step_view,
            settings_view,
            control_view,
            size_view,
            rows_view,
            status_view,
            cap,
            slack,
            pairs_view,
            workers,
            cute.size(pairs, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), smem=0, stream=stream)

    @cute.kernel
    def kernel(
        self,
        bounds: GMemRead[F32],
        dop: GMemRead[F32],
        x: GMemRead[F32],
        step: GMemRead[F32],
        settings: GMemRead[F32],
        control: GMemRead[I32],
        size: GMemReadWrite[I32],
        rows: GMemWrite[I32],
        status: GMemWrite[I32],
        cap: Int32,
        slack: Float32,
        pairs: GMemRead[I32],
        workers: Int32,
        pairs_extent0: Int32,
    ) -> None:
        s = Scene(
            bounds, dop, x, step, settings, control, size, rows, status, cap, slack
        )
        tid = 128 * cute.arch.block_idx()[0] + cute.arch.thread_idx()[0]
        if control.load(0) != 0:
            for row in c.range(tid, pairs_extent0 // 4, 128 * workers):
                i = 4 * row
                inspect(
                    s,
                    pairs.load(i),
                    pairs.load(i + 1),
                    pairs.load(i + 2),
                    pairs.load(i + 3),
                    self.spec.ee,
                    self.spec.box,
                )


@aot_kernel("broadphase_guard")
@variants(
    GuardSpec(
        False,
    ),
    GuardSpec(
        True,
    ),
)
class GuardKernel(CuteKernel[GuardSpec]):
    @classmethod
    def default_spec(cls) -> GuardSpec:
        return GuardSpec(
            False,
        )

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="guard",
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "step", "float32", (SymDim("step_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "settings", "float32", (SymDim("settings_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "limits", "float32", (SymDim("limits_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "outcomes", "int32", (SymDim("outcomes_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1), smem_bytes=4)

    @cute.jit
    def launch(
        self,
        x: Addressable,
        step: Addressable,
        settings: Addressable,
        control: Addressable,
        limits: Addressable,
        nv: Int32,
        outcomes: Addressable,
        pad: Float32,
        slack: Float32,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(x.iterator, x.layout), alignment_bytes=4
        )
        step_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(step.iterator, step.layout), alignment_bytes=4
        )
        settings_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(settings.iterator, settings.layout), alignment_bytes=4
        )
        control_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(control.iterator, control.layout), alignment_bytes=4
        )
        limits_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(limits.iterator, limits.layout), alignment_bytes=4
        )
        outcomes_view: GMemReadWrite[I32] = GMemReadWrite(
            cute.make_tensor(outcomes.iterator, outcomes.layout), alignment_bytes=4
        )
        self.kernel(
            x_view,
            step_view,
            settings_view,
            control_view,
            limits_view,
            nv,
            outcomes_view,
            pad,
            slack,
            handle,
        ).launch(grid=(1, 1, 1), block=(256, 1, 1), smem=4, stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: GMemRead[F32],
        step: GMemRead[F32],
        settings: GMemRead[F32],
        control: GMemRead[I32],
        limits: GMemRead[F32],
        nv: Int32,
        outcomes: GMemReadWrite[I32],
        pad: Float32,
        slack: Float32,
        handle: Int64,
    ) -> None:
        tid = cute.arch.thread_idx()[0]
        cursor = c.utils.SmemAllocator().allocate_tensor(
            c.Int32, cute.make_layout((1,)), 4
        )
        if tid == 0:
            cursor[0] = outcomes.load(2)
        cute.arch.sync_threads()
        tile = cursor[0]
        failed = not settings.load(1) + 2.0 * slack <= pad or control.load(5) == 0
        visited = c.Int32(0)
        while not failed and visited < nv:
            i = tile + tid
            outside = c.Boolean(False)
            if i < nv:
                bend = step.load(4 * i + 3)
                for k in c.range_constexpr(3):
                    p, d = (x.load(3 * i + k), step.load(4 * i + k))
                    lo, hi = support(p, p + d, d, 0.0, bend, self.spec.box)
                    outside = outside or not (
                        cute.math.isfinite(p)
                        and cute.math.isfinite(d)
                        and cute.math.isfinite(bend)
                        and (lo >= limits.load(6 * i + k))
                        and (hi <= limits.load(6 * i + 3 + k))
                    )
            failed = block_any(outside)
            visited += 256
            if not failed:
                tile += 256
                if tile >= nv:
                    tile = 0
        if tid == 0:
            outcomes.store(outcomes.load(c.Int32(failed)) + 1, c.Int32(failed))
            outcomes.store(tile, 2)
            if failed and visited == 256 and (nv > 256):
                outcomes.store(outcomes.load(3) + 1, 3)
            set_conditional(c.Uint64(handle), c.Uint32(failed))


@aot_kernel("broadphase_changed")
class ChangedKernel(CuteKernel[TileSpec]):
    @classmethod
    def default_spec(cls) -> TileSpec:
        return TileSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="changed",
            tensors=(
                SymbolicTensorSpec(
                    "bounds", "float32", (SymDim("bounds_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "leaves", "int32", (SymDim("leaves_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "previous", "float32", (SymDim("previous_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "changes", "float32", (SymDim("changes_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1), smem_bytes=96)

    @cute.jit
    def launch(
        self,
        bounds: Addressable,
        leaves: Addressable,
        previous: Addressable,
        changes: Addressable,
        nl: Int32,
        groups: Int32,
        slack: Float32,
        stream: CuteStreamLike,
    ) -> None:
        bounds_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(bounds.iterator, bounds.layout), alignment_bytes=4
        )
        leaves_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(leaves.iterator, leaves.layout), alignment_bytes=4
        )
        previous_view: GMemReadWrite[F32] = GMemReadWrite(
            cute.make_tensor(previous.iterator, previous.layout), alignment_bytes=4
        )
        changes_view: GMemWrite[F32] = GMemWrite(
            cute.make_tensor(changes.iterator, changes.layout), alignment_bytes=4
        )
        self.kernel(
            bounds_view, leaves_view, previous_view, changes_view, nl, groups, slack
        ).launch(grid=(groups, 1, 1), block=(128, 1, 1), smem=96, stream=stream)

    @cute.kernel
    def kernel(
        self,
        bounds: GMemRead[F32],
        leaves: GMemRead[I32],
        previous: GMemReadWrite[F32],
        changes: GMemWrite[F32],
        nl: Int32,
        groups: Int32,
        slack: Float32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        first = c.Int32(c.Int64(block) * nl // groups)
        end = c.Int32(c.Int64(block + 1) * nl // groups)
        moved = c.Boolean(False)
        (box,) = local_arrays(1, (6,))
        box.fill(c.Float32(float("inf")))
        for i in c.range(first + tid, end, 128):
            live = read_bounds(bounds, 6 * leaves.load(i))
            if not grid_inside(live, read_bounds(previous, 6 * i), slack):
                for j in c.range_constexpr(6):
                    previous.store(live[j], 6 * i + j)
                    v = live[j] if c.const_expr(j < 3) else -live[j]
                    box[j] = min(box[j], v)
                moved = c.Boolean(True)
        partial = c.utils.SmemAllocator().allocate_tensor(
            c.Float32, cute.make_layout((24,)), 4
        )
        if block_any(moved):
            with ChangeWorkspace(self.spec, partial) as workspace:
                with workspace.produce_stage() as dst:
                    for j in c.range_constexpr(6):
                        v = box[j]
                        for k in c.range_constexpr(5):
                            v = min(v, cute.arch.shuffle_sync_down(v, 16 >> k))
                        if tid % 32 == 0:
                            dst.store(v, 4 * j + tid // 32)
                cute.arch.sync_threads()
                with workspace.consume_stage() as src:
                    if tid < 6:
                        v = src.as_read_view().load(4 * tid)
                        for j in c.range_constexpr(1, 4):
                            v = min(v, src.as_read_view().load(4 * tid + j))
                        changes.store(v if tid < 3 else -v, 6 * block + tid)
        elif tid == 0:
            changes.store(c.Float32(float("inf")), 6 * block)


@aot_kernel("broadphase_local")
@variants(
    LocalSpec(False, False, False),
    LocalSpec(True, False, False),
    LocalSpec(False, True, False),
    LocalSpec(False, False, True),
    LocalSpec(True, False, True),
)
class LocalKernel(CuteKernel[LocalSpec]):
    @classmethod
    def default_spec(cls) -> LocalSpec:
        return LocalSpec(False, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="local",
            tensors=(
                SymbolicTensorSpec(
                    "bounds", "float32", (SymDim("bounds_size"),), 4, "read"
                ),
                SymbolicTensorSpec("dop", "float32", (SymDim("dop_size"),), 4, "read"),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "step", "float32", (SymDim("step_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "settings", "float32", (SymDim("settings_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "size", "int32", (SymDim("size_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("rows", "int32", (SymDim("rows_size"),), 4, "write"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
                SymbolicTensorSpec("plan", "int32", (SymDim("plan_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "items", "int32", (SymDim("items_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "integers", "int32", (SymDim("integers_size"),), 4, "read"
                ),
                SymbolicTensorSpec("wide", "int32", (SymDim("wide_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "changes", "float32", (SymDim("changes_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "cache", "float32", (SymDim("cache_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "candidates", "int32", (SymDim("candidates_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "stats", "int64", (SymDim("stats_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "vertices",
                    "int32",
                    (SymDim("vertices_size"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.incremental,
                ),
                SymbolicTensorSpec(
                    "nodes",
                    "int32",
                    (SymDim("nodes_size"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.incremental,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1), smem_bytes=5120)

    @cute.jit
    def launch(
        self,
        bounds: Addressable,
        dop: Addressable,
        x: Addressable,
        step: Addressable,
        settings: Addressable,
        control: Addressable,
        size: Addressable,
        rows: Addressable,
        status: Addressable,
        cap: Int32,
        slack: Float32,
        plan: Addressable,
        items: Addressable,
        integers: Addressable,
        nl: Int32,
        wide: Addressable,
        changes: Addressable,
        cache: Addressable,
        candidates: Addressable,
        stats: Addressable,
        width: Int32,
        frontier: Int32,
        workers: Int32,
        vertices: Addressable | None,
        nodes: Addressable | None,
        stream: CuteStreamLike,
    ) -> None:
        bounds_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(bounds.iterator, bounds.layout), alignment_bytes=4
        )
        dop_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(dop.iterator, dop.layout), alignment_bytes=4
        )
        x_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(x.iterator, x.layout), alignment_bytes=4
        )
        step_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(step.iterator, step.layout), alignment_bytes=4
        )
        settings_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(settings.iterator, settings.layout), alignment_bytes=4
        )
        control_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(control.iterator, control.layout), alignment_bytes=4
        )
        size_view: GMemReadWrite[I32] = GMemReadWrite(
            CounterBank(self.spec, size.iterator), alignment_bytes=4
        )
        rows_view: GMemWrite[I32] = GMemWrite(
            cute.make_tensor(rows.iterator, rows.layout), alignment_bytes=4
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        plan_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(plan.iterator, plan.layout), alignment_bytes=4
        )
        items_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(items.iterator, items.layout), alignment_bytes=4
        )
        integers_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(integers.iterator, integers.layout), alignment_bytes=4
        )
        wide_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(wide.iterator, wide.layout), alignment_bytes=4
        )
        changes_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(changes.iterator, changes.layout), alignment_bytes=4
        )
        cache_view: GMemReadWrite[F32] = GMemReadWrite(
            cute.make_tensor(cache.iterator, cache.layout), alignment_bytes=4
        )
        candidates_view: GMemReadWrite[I32] = GMemReadWrite(
            cute.make_tensor(candidates.iterator, candidates.layout), alignment_bytes=4
        )
        stats_view: GMemWrite[I64] = GMemWrite(
            AtomicCounts(self.spec, stats.iterator, c.Int32(1)), alignment_bytes=8
        )
        vertices_view: GMemRead[I32] | None = (
            None
            if vertices is None
            else GMemRead(
                cute.make_tensor(vertices.iterator, vertices.layout), alignment_bytes=4
            )
        )
        nodes_view: GMemRead[I32] | None = (
            None
            if nodes is None
            else GMemRead(
                cute.make_tensor(nodes.iterator, nodes.layout), alignment_bytes=4
            )
        )
        self.kernel(
            bounds_view,
            dop_view,
            x_view,
            step_view,
            settings_view,
            control_view,
            size_view,
            rows_view,
            status_view,
            cap,
            slack,
            plan_view,
            items_view,
            integers_view,
            nl,
            wide_view,
            changes_view,
            cache_view,
            candidates_view,
            stats_view,
            width,
            frontier,
            workers,
            () if vertices_view is None else (vertices_view,),
            () if nodes_view is None else (nodes_view,),
            cute.size(plan, mode=[0]),
            cute.size(changes, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), smem=5120, stream=stream)

    @cute.kernel
    def kernel(
        self,
        bounds: GMemRead[F32],
        dop: GMemRead[F32],
        x: GMemRead[F32],
        step: GMemRead[F32],
        settings: GMemRead[F32],
        control: GMemRead[I32],
        size: GMemReadWrite[I32],
        rows: GMemWrite[I32],
        status: GMemWrite[I32],
        cap: Int32,
        slack: Float32,
        plan: GMemRead[I32],
        items: GMemRead[I32],
        integers: GMemRead[I32],
        nl: Int32,
        wide: GMemRead[I32],
        changes: GMemRead[F32],
        cache: GMemReadWrite[F32],
        candidates: GMemReadWrite[I32],
        stats: GMemWrite[I64],
        width: Int32,
        frontier: Int32,
        workers: Int32,
        vertices_views: tuple[GMemRead[I32], ...],
        nodes_views: tuple[GMemRead[I32], ...],
        plan_extent0: Int32,
        changes_extent0: Int32,
    ) -> None:
        nodes = nodes_views[0] if c.const_expr(len(nodes_views) > 0) else None
        vertices = vertices_views[0] if c.const_expr(len(vertices_views) > 0) else None
        s = Scene(
            bounds, dop, x, step, settings, control, size, rows, status, cap, slack
        )
        tid = cute.arch.thread_idx()[0]
        lane = tid % 8
        mask = c.Uint32(255) << (tid % 32 & ~7)
        lower = (c.Uint32(1) << tid % 32) - c.Uint32(1)
        stack = c.utils.SmemAllocator().allocate_tensor(
            c.Int32, cute.make_layout((1280,)), 4
        )
        nq = plan_extent0 // 2
        for tile in c.range(cute.arch.block_idx()[0], (nq + 15) // 16, workers):
            q = tile * 16 + tid // 8
            active = q < nq and control.load(0) != 0
            left, own = (c.Int32(0), c.Int32(0))
            pad = settings.load(1) + 2.0 * slack
            (b,) = local_arrays(1, (6,))
            if active:
                left, own = (plan.load(2 * q), plan.load(2 * q + 1))
                b.store(query_bounds(s, left, own, self.spec.ee, self.spec.box).load())
                if c.const_expr(not self.spec.ee):
                    frontier_active = frontier != 0
                    if frontier_active:
                        outside = c.Boolean(False)
                        for k in c.range_constexpr(3):
                            outside = outside or outside_root(
                                b[k], b[3 + k], bounds.load(k), bounds.load(3 + k), pad
                            )
                        if outside:
                            if lane == 0:
                                cache.store(0.0, 8 * q + 7)
                            active = c.Boolean(False)
            live = cute.arch.vote_ballot_sync(active)
            if active:
                dirty = c.Boolean(True)
                if c.const_expr(self.spec.incremental):
                    assert vertices is not None and nodes is not None
                    if c.const_expr(self.spec.ee):
                        dirty = (
                            vertices.load(items.load(4 * left)) != 0
                            or vertices.load(items.load(4 * left + 1)) != 0
                            or nodes.load(own) != 0
                        )
                    else:
                        dirty = vertices.load(left) != 0
                row = read_bounds(cache, 8 * q)
                count = cache.load(8 * q + 7).bitcast(c.Int32) - 1
                radius = cache.load(8 * q + 6)
                valid = count >= 0 and pad <= radius and grid_inside(b, row, slack)
                offset = c.Int64(q) * width * 2
                if valid:
                    stale = c.Boolean(False)
                    for i in c.range(lane, changes_extent0 // 6, 8):
                        if changes.load(6 * i) != c.Float32(float("inf")):
                            stale = stale or grid_overlaps(
                                row, read_bounds(changes, 6 * i), radius + 2.0 * slack
                            )
                    valid = cute.arch.vote_ballot_sync(stale, mask) & mask == 0
                hits = cute.arch.vote_ballot_sync(valid and lane == 0, live)
                misses = cute.arch.vote_ballot_sync(not valid and lane == 0, live)
                if tid % 32 == first_lane(live):
                    if hits != 0:
                        stats.store(c.Int64(cute.arch.popc(hits)), 0)
                    if misses != 0:
                        stats.store(c.Int64(cute.arch.popc(misses)), 1)
                if valid:
                    for i in c.range(lane, count, 8):
                        prim = candidates.load(offset + 2 * i)
                        child = candidates.load(offset + 2 * i + 1)
                        grid_emit(
                            s,
                            left,
                            own,
                            prim,
                            child,
                            nodes,
                            dirty,
                            self.spec.ee,
                            self.spec.box,
                        )
                else:
                    item = left if c.const_expr(self.spec.ee) else nl + left
                    node, top, n = (c.Int32(0), c.Int32(0), c.Int32(0))
                    while node >= 0:
                        child = wide.load(16 * node + lane)
                        prim = wide.load(16 * node + 8 + lane)
                        hit = child >= 0
                        if c.const_expr(self.spec.ee):
                            own_active = (
                                child + 1 if prim >= 0 else -prim - 1
                            ) <= own + 1
                            if own_active:
                                hit = c.Boolean(False)
                        if hit:
                            hit = grid_overlaps(
                                b, read_bounds(bounds, 6 * child), pad + 3.0 * slack
                            )
                        candidate = c.Boolean(False)
                        if hit and prim >= 0:
                            candidate = eligible(
                                items, item, prim, integers, self.spec.ee
                            )
                        bits = cute.arch.vote_ballot_sync(candidate, mask) & mask
                        if candidate:
                            index = n + c.Int32(cute.arch.popc(bits & lower))
                            if index < width:
                                candidates.store(prim, offset + 2 * index)
                                candidates.store(child, offset + 2 * index + 1)
                            grid_emit(
                                s,
                                left,
                                own,
                                prim,
                                child,
                                nodes,
                                dirty,
                                self.spec.ee,
                                self.spec.box,
                            )
                        n += c.Int32(cute.arch.popc(bits))
                        sub = cute.arch.vote_ballot_sync(hit and prim < 0, mask) & mask
                        if sub != 0:
                            last = (31 - c.Int32(cute.arch.clz(sub))) % 8
                            pending = c.Int32(cute.arch.popc(sub)) - 1
                            if top + pending >= 80:
                                if lane == 0:
                                    s.status.store(c.Int32(5), 2)
                                    cache.store(0.0, 8 * q + 7)
                                node = -1
                                n = -1
                            else:
                                if hit and prim < 0 and (lane != last):
                                    stack[
                                        80 * (tid // 8)
                                        + top
                                        + c.Int32(cute.arch.popc(sub & lower))
                                    ] = child
                                top += pending
                                node = cute.arch.shuffle_sync(
                                    child, last, mask=mask, mask_and_clamp=6175
                                )
                        elif top > 0:
                            top -= 1
                            cute.arch.sync_warp(mask)
                            node = stack[80 * (tid // 8) + top]
                            cute.arch.sync_warp(mask)
                        else:
                            node = -1
                    if lane == 0 and n >= 0:
                        for j in c.range_constexpr(6):
                            cache.store(b[j], 8 * q + j)
                        cache.store(pad, 8 * q + 6)
                        length = n + 1 if n <= width else 0
                        cache.store(c.Int32(length).bitcast(c.Float32), 8 * q + 7)
                        if n > width:
                            stats.store(c.Int64(1), 2)


@aot_kernel("broadphase_build")
@variants(
    BuildSpec(False, False),
    BuildSpec(False, True),
    BuildSpec(True, False),
    BuildSpec(True, True),
)
class BuildKernel(CuteKernel[BuildSpec]):
    @classmethod
    def default_spec(cls) -> BuildSpec:
        return BuildSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="build",
            tensors=(
                SymbolicTensorSpec(
                    "bounds", "float32", (SymDim("bounds_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "order", "int32", (SymDim("order_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "work", "int32", (SymDim("work_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "nodes",
                    "int32",
                    (SymDim("nodes_size"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.track,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        bounds: Addressable,
        control: Addressable,
        order: Addressable,
        work: Addressable,
        bins: Int32,
        cell: Float32,
        nodes: Addressable | None,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        bounds_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(bounds.iterator, bounds.layout), alignment_bytes=4
        )
        control_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(control.iterator, control.layout), alignment_bytes=4
        )
        order_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(order.iterator, order.layout), alignment_bytes=4
        )
        work_view: GMemReadWrite[I32] = GMemReadWrite(
            BucketWriter(self.spec, work.iterator), alignment_bytes=4
        )
        nodes_view: GMemRead[I32] | None = (
            None
            if nodes is None
            else GMemRead(
                cute.make_tensor(nodes.iterator, nodes.layout), alignment_bytes=4
            )
        )
        self.kernel(
            bounds_view,
            control_view,
            order_view,
            work_view,
            bins,
            cell,
            () if nodes_view is None else (nodes_view,),
            workers,
            cute.size(order, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), smem=0, stream=stream)

    @cute.kernel
    def kernel(
        self,
        bounds: GMemRead[F32],
        control: GMemRead[I32],
        order: GMemRead[I32],
        work: GMemReadWrite[I32],
        bins: Int32,
        cell: Float32,
        nodes_views: tuple[GMemRead[I32], ...],
        workers: Int32,
        order_extent0: Int32,
    ) -> None:
        nodes = nodes_views[0] if c.const_expr(len(nodes_views) > 0) else None
        nl = order_extent0 // 2
        full, spill, leaves, changed = grid_addresses(nl, bins)
        tid = cute.arch.thread_idx()[0]
        if control.load(0) != 0:
            for tile in c.range(cute.arch.block_idx()[0], (nl + 127) // 128, workers):
                i = tile * 128 + tid
                base = i & ~31
                if base < nl:
                    (b,) = local_arrays(1, (6,))
                    b.fill(0.0)
                    moved, overflow = (c.Boolean(False), c.Boolean(False))
                    if i < nl:
                        prim, node = (order.load(2 * i), order.load(2 * i + 1))
                        if c.const_expr(self.spec.track):
                            assert nodes is not None
                            moved = nodes.load(node) != 0
                        for j in c.range_constexpr(6):
                            b[j] = bounds.load(6 * node + j)
                        grid_store(work, leaves + 8 * i, b, prim, node)
                        if c.const_expr(not self.spec.group_only):
                            overflow = (
                                max(b[3] - b[0], max(b[4] - b[1], b[5] - b[2])) > cell
                            )
                            if not overflow:
                                r = 0.5 / cell
                                x = c.Int32(cute.math.floor((b[0] + b[3]) * r))
                                y = c.Int32(cute.math.floor((b[1] + b[4]) * r))
                                z = c.Int32(cute.math.floor((b[2] + b[5]) * r))
                                h = grid_key(x, y, z, bins - 1)
                                n = work.load(h)
                                if n < 64:
                                    idx = 64 * h + n
                                    if nl <= 65536:
                                        work.store(c.Uint16(i), (bins + 4, idx))
                                    else:
                                        work.store(i, bins + 4 + idx)
                                else:
                                    overflow = c.Boolean(True)
                    grid_group(
                        work,
                        full,
                        b,
                        cute.arch.vote_ballot_sync(i < nl),
                        base,
                        bins,
                        False,
                    )
                    if c.const_expr(self.spec.track):
                        assert nodes is not None
                        mask = cute.arch.vote_ballot_sync(moved)
                        if mask != 0 and tid % 32 == 0:
                            pos = work.load(bins + 1)
                            if pos < 32:
                                work.store(base // 32, changed + 2 * pos)
                                work.store(c.Int32(mask), changed + 2 * pos + 1)
                    if c.const_expr(not self.spec.group_only):
                        live = cute.arch.vote_ballot_sync(overflow)
                        if live != 0:
                            grid_group(work, spill, b, live, base, bins, True)


@aot_kernel("broadphase_swept")
class SweptKernel(CuteKernel[TileSpec]):
    @classmethod
    def default_spec(cls) -> TileSpec:
        return TileSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="swept",
            tensors=(
                SymbolicTensorSpec(
                    "prev", "float32", (SymDim("prev_size"),), 4, "read"
                ),
                SymbolicTensorSpec("now", "float32", (SymDim("now_size"),), 4, "read"),
                SymbolicTensorSpec("tri", "int32", (SymDim("tri_size"),), 4, "read"),
                SymbolicTensorSpec("tree", "int32", (SymDim("tree_size"),), 4, "read"),
                SymbolicTensorSpec("leaf", "int32", (SymDim("leaf_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "bounds", "float32", (SymDim("bounds_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "order", "int32", (SymDim("order_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        prev: Addressable,
        now: Addressable,
        tri: Addressable,
        tree: Addressable,
        leaf: Addressable,
        control: Addressable,
        bounds: Addressable,
        order: Addressable,
        nx: Int32,
        ny: Int32,
        nz: Int32,
        h: Float32,
        margin: Float32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        prev_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(prev.iterator, prev.layout), alignment_bytes=4
        )
        now_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(now.iterator, now.layout), alignment_bytes=4
        )
        tri_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(tri.iterator, tri.layout), alignment_bytes=4
        )
        tree_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(tree.iterator, tree.layout), alignment_bytes=4
        )
        leaf_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(leaf.iterator, leaf.layout), alignment_bytes=4
        )
        control_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(control.iterator, control.layout), alignment_bytes=4
        )
        bounds_view: GMemWrite[F32] = GMemWrite(
            cute.make_tensor(bounds.iterator, bounds.layout), alignment_bytes=4
        )
        order_view: GMemWrite[I32] = GMemWrite(
            cute.make_tensor(order.iterator, order.layout), alignment_bytes=4
        )
        self.kernel(
            prev_view,
            now_view,
            tri_view,
            tree_view,
            leaf_view,
            control_view,
            bounds_view,
            order_view,
            nx,
            ny,
            nz,
            h,
            margin,
            workers,
            cute.size(leaf, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), smem=0, stream=stream)

    @cute.kernel
    def kernel(
        self,
        prev: GMemRead[F32],
        now: GMemRead[F32],
        tri: GMemRead[I32],
        tree: GMemRead[I32],
        leaf: GMemRead[I32],
        control: GMemRead[I32],
        bounds: GMemWrite[F32],
        order: GMemWrite[I32],
        nx: Int32,
        ny: Int32,
        nz: Int32,
        h: Float32,
        margin: Float32,
        workers: Int32,
        leaf_extent0: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if control.load(0) != 0:
            for i in c.range(tid, leaf_extent0, workers * 128):
                prim = tree.load(4 * leaf.load(i) + 3)
                face = prim
                if tri.load(3 * prim + 1) == tri.load(3 * prim + 2):
                    face = c.Int32(-1)
                order.store(face, 2 * i)
                order.store(i, 2 * i + 1)
                for k in c.range_constexpr(3):
                    lo, hi = triangle_interval(prev, now, tri, prim, k)
                    last = c.Float32((nx, ny, nz)[k] - 1)
                    bounds.store(
                        min(last, max(0.0, cute.math.floor((lo - margin) / h) + 1.0)),
                        6 * i + k,
                    )
                    bounds.store(
                        min(last, max(0.0, cute.math.floor((hi + margin) / h) + 1.0)),
                        6 * i + 3 + k,
                    )


@aot_kernel("broadphase_cells")
class CellsKernel(CuteKernel[TileSpec]):
    @classmethod
    def default_spec(cls) -> TileSpec:
        return TileSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="cells",
            tensors=(
                SymbolicTensorSpec("work", "int32", (SymDim("work_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "head", "int32", (SymDim("head_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "links", "int32", (SymDim("links_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "counters", "int32", (SymDim("counters_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        work: Addressable,
        control: Addressable,
        head: Addressable,
        links: Addressable,
        counters: Addressable,
        nx: Int32,
        ny: Int32,
        nz: Int32,
        nl: Int32,
        bins: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        work_view: GMemRead[I32] = GMemRead(
            BucketReader(self.spec, work.iterator), alignment_bytes=4
        )
        control_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(control.iterator, control.layout), alignment_bytes=4
        )
        head_view: GMemReadWrite[I32] = GMemReadWrite(
            CellHeads(self.spec, head.iterator), alignment_bytes=4
        )
        links_view: GMemWrite[I32] = GMemWrite(
            cute.make_tensor(links.iterator, links.layout), alignment_bytes=4
        )
        counters_view: GMemReadWrite[I32] = GMemReadWrite(
            CounterBank(self.spec, counters.iterator), alignment_bytes=4
        )
        self.kernel(
            work_view,
            control_view,
            head_view,
            links_view,
            counters_view,
            nx,
            ny,
            nz,
            nl,
            bins,
            workers,
            cute.size(links, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), smem=0, stream=stream)

    @cute.kernel
    def kernel(
        self,
        work: GMemRead[I32],
        control: GMemRead[I32],
        head: GMemReadWrite[I32],
        links: GMemWrite[I32],
        counters: GMemReadWrite[I32],
        nx: Int32,
        ny: Int32,
        nz: Int32,
        nl: Int32,
        bins: Int32,
        workers: Int32,
        links_extent0: Int32,
    ) -> None:
        lane = cute.arch.thread_idx()[0] % 32
        warp = cute.arch.block_idx()[0] * 4 + cute.arch.thread_idx()[0] // 32
        tx, ty, tz = ((nx + 3) // 4, (ny + 3) // 4, (nz + 3) // 4)
        s = (head, links, counters, nx, ny, links_extent0)
        if control.load(0) != 0:
            for tile in c.range(warp, tx * ty * tz, workers * 4):
                (win,) = local_arrays(1, (6,))
                win[0] = c.Float32(4 * (tile % tx))
                win[1] = c.Float32(4 * (tile // tx % ty))
                win[2] = c.Float32(4 * (tile // (tx * ty)))
                for k in c.range_constexpr(3):
                    win[3 + k] = win[k] + 3.0
                grid_traverse(
                    s,
                    work,
                    bins,
                    4.0,
                    nl,
                    None,
                    win,
                    0,
                    lane,
                    False,
                    False,
                    False,
                    1,
                    False,
                )


@aot_kernel("broadphase_search")
@variants(
    SearchSpec(True, False, False, 1, False),
    SearchSpec(True, False, False, 2, False),
    SearchSpec(True, False, False, 4, False),
    SearchSpec(True, False, False, 8, False),
    SearchSpec(True, False, False, 1, True),
    SearchSpec(True, False, False, 8, True),
    SearchSpec(True, False, True, 1, False),
    SearchSpec(True, False, True, 2, False),
    SearchSpec(True, False, True, 4, False),
    SearchSpec(True, False, True, 8, False),
    SearchSpec(True, False, True, 1, True),
    SearchSpec(True, False, True, 8, True),
    SearchSpec(False, False, False, 1, False),
    SearchSpec(False, False, False, 2, False),
    SearchSpec(False, False, False, 4, False),
    SearchSpec(False, False, False, 8, False),
    SearchSpec(False, False, False, 1, True),
    SearchSpec(False, False, False, 8, True),
    SearchSpec(False, False, True, 1, False),
    SearchSpec(False, False, True, 2, False),
    SearchSpec(False, False, True, 4, False),
    SearchSpec(False, False, True, 8, False),
    SearchSpec(False, False, True, 1, True),
    SearchSpec(False, False, True, 8, True),
    SearchSpec(False, True, False, 1, False),
    SearchSpec(False, True, False, 2, False),
    SearchSpec(False, True, False, 4, False),
    SearchSpec(False, True, False, 8, False),
    SearchSpec(False, True, False, 1, True),
    SearchSpec(False, True, False, 8, True),
)
class SearchKernel(CuteKernel[SearchSpec]):
    @classmethod
    def default_spec(cls) -> SearchSpec:
        return SearchSpec(True, False, False, 1, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="search",
            tensors=(
                SymbolicTensorSpec(
                    "bounds", "float32", (SymDim("bounds_size"),), 4, "read"
                ),
                SymbolicTensorSpec("dop", "float32", (SymDim("dop_size"),), 4, "read"),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "step", "float32", (SymDim("step_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "settings", "float32", (SymDim("settings_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "size", "int32", (SymDim("size_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("rows", "int32", (SymDim("rows_size"),), 4, "write"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
                SymbolicTensorSpec("plan", "int32", (SymDim("plan_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "items", "int32", (SymDim("items_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "integers", "int32", (SymDim("integers_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "vertices",
                    "int32",
                    (SymDim("vertices_size"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.incremental,
                ),
                SymbolicTensorSpec(
                    "nodes",
                    "int32",
                    (SymDim("nodes_size"),),
                    4,
                    "read",
                    optional=True,
                    enabled=self.spec.incremental,
                ),
                SymbolicTensorSpec("work", "int32", (SymDim("work_size"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        bounds: Addressable,
        dop: Addressable,
        x: Addressable,
        step: Addressable,
        settings: Addressable,
        control: Addressable,
        size: Addressable,
        rows: Addressable,
        status: Addressable,
        cap: Int32,
        slack: Float32,
        plan: Addressable,
        items: Addressable,
        integers: Addressable,
        nl: Int32,
        vertices: Addressable | None,
        nodes: Addressable | None,
        work: Addressable,
        bins: Int32,
        cell: Float32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        bounds_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(bounds.iterator, bounds.layout), alignment_bytes=4
        )
        dop_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(dop.iterator, dop.layout), alignment_bytes=4
        )
        x_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(x.iterator, x.layout), alignment_bytes=4
        )
        step_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(step.iterator, step.layout), alignment_bytes=4
        )
        settings_view: GMemRead[F32] = GMemRead(
            cute.make_tensor(settings.iterator, settings.layout), alignment_bytes=4
        )
        control_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(control.iterator, control.layout), alignment_bytes=4
        )
        size_view: GMemReadWrite[I32] = GMemReadWrite(
            CounterBank(self.spec, size.iterator), alignment_bytes=4
        )
        rows_view: GMemWrite[I32] = GMemWrite(
            cute.make_tensor(rows.iterator, rows.layout), alignment_bytes=4
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        plan_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(plan.iterator, plan.layout), alignment_bytes=4
        )
        items_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(items.iterator, items.layout), alignment_bytes=4
        )
        integers_view: GMemRead[I32] = GMemRead(
            cute.make_tensor(integers.iterator, integers.layout), alignment_bytes=4
        )
        vertices_view: GMemRead[I32] | None = (
            None
            if vertices is None
            else GMemRead(
                cute.make_tensor(vertices.iterator, vertices.layout), alignment_bytes=4
            )
        )
        nodes_view: GMemRead[I32] | None = (
            None
            if nodes is None
            else GMemRead(
                cute.make_tensor(nodes.iterator, nodes.layout), alignment_bytes=4
            )
        )
        work_view: GMemRead[I32] = GMemRead(
            BucketReader(self.spec, work.iterator), alignment_bytes=4
        )
        self.kernel(
            bounds_view,
            dop_view,
            x_view,
            step_view,
            settings_view,
            control_view,
            size_view,
            rows_view,
            status_view,
            cap,
            slack,
            plan_view,
            items_view,
            integers_view,
            nl,
            () if vertices_view is None else (vertices_view,),
            () if nodes_view is None else (nodes_view,),
            work_view,
            bins,
            cell,
            workers,
            cute.size(plan, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), smem=0, stream=stream)

    @cute.kernel
    def kernel(
        self,
        bounds: GMemRead[F32],
        dop: GMemRead[F32],
        x: GMemRead[F32],
        step: GMemRead[F32],
        settings: GMemRead[F32],
        control: GMemRead[I32],
        size: GMemReadWrite[I32],
        rows: GMemWrite[I32],
        status: GMemWrite[I32],
        cap: Int32,
        slack: Float32,
        plan: GMemRead[I32],
        items: GMemRead[I32],
        integers: GMemRead[I32],
        nl: Int32,
        vertices_views: tuple[GMemRead[I32], ...],
        nodes_views: tuple[GMemRead[I32], ...],
        work: GMemRead[I32],
        bins: Int32,
        cell: Float32,
        workers: Int32,
        plan_extent0: Int32,
    ) -> None:
        nodes = nodes_views[0] if c.const_expr(len(nodes_views) > 0) else None
        vertices = vertices_views[0] if c.const_expr(len(vertices_views) > 0) else None
        s = Scene(
            bounds, dop, x, step, settings, control, size, rows, status, cap, slack
        )
        nq = plan_extent0 // 2
        lane = cute.arch.thread_idx()[0] % 32
        for tile in c.range(
            cute.arch.block_idx()[0], (nq * self.spec.warps + 3) // 4, workers
        ):
            warp = tile * 4 + cute.arch.thread_idx()[0] // 32
            q, part = (warp // self.spec.warps, warp % self.spec.warps)
            if q < nq and control.load(0) != 0:
                left, own = (plan.load(2 * q), plan.load(2 * q + 1))
                item = left if c.const_expr(self.spec.ee) else nl + left
                dirty, active = (c.Boolean(True), c.Boolean(True))
                if c.const_expr(self.spec.incremental):
                    assert vertices is not None and nodes is not None
                    if c.const_expr(self.spec.ee):
                        active = nodes.load(own) != 0
                    else:
                        dirty = vertices.load(left) != 0
                if active:
                    b = query_bounds(s, left, own, self.spec.ee, self.spec.box)
                    scale = c.Float32(1)
                    for k in c.range_constexpr(6):
                        scale = max(scale, abs(b[k]))
                    pad = settings.load(1) + 2.0 * slack + 8e-06 * scale + 1e-06
                    (win,) = local_arrays(1, (6,))
                    for k in c.range_constexpr(3):
                        win[k], win[k + 3] = (b[k] - pad, b[k + 3] + pad)
                    mesh = (items, integers, left, own, item, b, dirty, nodes)
                    grid_traverse(
                        s,
                        work,
                        bins,
                        cell,
                        nl,
                        mesh,
                        win,
                        part,
                        lane,
                        self.spec.ee,
                        self.spec.box,
                        self.spec.incremental,
                        self.spec.warps,
                        self.spec.group_only,
                    )
