"""Fixed-budget queue construction, coverage and graph termination."""

from __future__ import annotations

from cutlass.cute import Float32, Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, I64, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.components import AtomicCounts, AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.spec import RealLike
from enjade.core.geometry.indices.common import primary_vertex
from enjade.execution.scheduler.queues.common import block_max, max_abs
from enjade.execution.scheduler.queues.components import AuditSlots, PageCounters
from enjade.execution.scheduler.queues.spec import ConvergenceSpec, QueueSpec


@aot_kernel("queue_clear")
class ClearKernel(CuteKernel[QueueSpec]):
    @classmethod
    def default_spec(cls) -> QueueSpec:
        return QueueSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="clear",
            tensors=(
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "dirty", "int32", (SymDim("dirty_size"),), 4, "write"
                ),
                SymbolicTensorSpec("free", "int32", (SymDim("free_size"),), 4, "write"),
                SymbolicTensorSpec(
                    "pages", "int32", (SymDim("pages_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "state", "int32", (SymDim("state_size"),), 4, "write"
                ),
                SymbolicTensorSpec("mask", "int32", (SymDim("mask_size"),), 4, "write"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(workers, 1, 1), block=(self.spec.threads, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        control: CuteTensorLike,
        dirty: CuteTensorLike,
        free: CuteTensorLike,
        pages: CuteTensorLike,
        state: CuteTensorLike,
        mask: CuteTensorLike,
        status: Addressable,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        dirty_view: GMemWrite[I32] = GMemWrite(dirty, alignment_bytes=4)
        free_view: GMemWrite[I32] = GMemWrite(free, alignment_bytes=4)
        pages_view: GMemWrite[I32] = GMemWrite(pages, alignment_bytes=4)
        state_view: GMemWrite[I32] = GMemWrite(state, alignment_bytes=4)
        mask_view: GMemWrite[I32] = GMemWrite(mask, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            control_view,
            dirty_view,
            free_view,
            pages_view,
            state_view,
            mask_view,
            status_view,
            workers,
            cute.size(free, mode=[0]),
            cute.size(dirty, mode=[0]),
            cute.size(mask, mode=[0]),
        ).launch(
            grid=(workers, 1, 1), block=(self.spec.threads, 1, 1), smem=0, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        control: GMemRead[I32],
        dirty: GMemWrite[I32],
        free: GMemWrite[I32],
        pages: GMemWrite[I32],
        state: GMemWrite[I32],
        mask: GMemWrite[I32],
        status: GMemWrite[I32],
        workers: Int32,
        free_extent0: Int32,
        dirty_extent0: Int32,
        mask_extent0: Int32,
    ) -> None:
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        stride = workers * 128
        if control.load(0) != 0:
            if control.load(5) == 0:
                if i == 0:
                    status.store(cutlass.Int32(5), 2)
            else:
                n = free_extent0
                for j in cutlass.range(i, dirty_extent0, stride):
                    dirty.store(0, j)
                for j in cutlass.range(i, n, stride):
                    free.store(n - 1 - j, j)
                    pages.store(-1, 3 * j)
                    pages.store(-1, 3 * j + 1)
                    pages.store(0, 3 * j + 2)
                for j in cutlass.range(i, mask_extent0 // 4, stride):
                    for k in cutlass.range_constexpr(4):
                        mask.store(0, 4 * j + k)
                if i == 0:
                    state.store(n, 0)
                    state.store(0, 1)
                    state.store(0, 2)


@aot_kernel("queue_allocate")
class AllocateKernel(CuteKernel[QueueSpec]):
    @classmethod
    def default_spec(cls) -> QueueSpec:
        return QueueSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="allocate",
            tensors=(
                SymbolicTensorSpec(
                    "control", "int32", (SymDim("control_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "pages", "int32", (SymDim("pages_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "heads", "int32", (SymDim("heads_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "lengths", "int32", (SymDim("lengths_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "changed", "int32", (SymDim("changed_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "mask", "int32", (SymDim("mask_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "counts", "int32", (SymDim("counts_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "integers", "int32", (SymDim("integers_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "state", "int32", (SymDim("state_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(workers, 1, 1), block=(self.spec.threads, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        control: CuteTensorLike,
        pages: CuteTensorLike,
        heads: CuteTensorLike,
        lengths: CuteTensorLike,
        changed: CuteTensorLike,
        mask: CuteTensorLike,
        counts: CuteTensorLike,
        integers: CuteTensorLike,
        state: Addressable,
        status: Addressable,
        nt: Int32,
        nv: Int32,
        cap: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        pages_view: GMemWrite[I32] = GMemWrite(pages, alignment_bytes=4)
        heads_view: GMemWrite[I32] = GMemWrite(heads, alignment_bytes=4)
        lengths_view: GMemWrite[I32] = GMemWrite(lengths, alignment_bytes=4)
        changed_view: GMemWrite[I32] = GMemWrite(changed, alignment_bytes=4)
        mask_view: GMemReadWrite[I32] = GMemReadWrite(mask, alignment_bytes=4)
        counts_view: GMemRead[I32] = GMemRead(counts, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        state_view: GMemReadWrite[I32] = GMemReadWrite(
            PageCounters(self.spec, state.iterator), alignment_bytes=4
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            control_view,
            pages_view,
            heads_view,
            lengths_view,
            changed_view,
            mask_view,
            counts_view,
            integers_view,
            state_view,
            status_view,
            nt,
            nv,
            cap,
            workers,
            cute.size(pages, mode=[0]),
            cute.size(counts, mode=[0]),
        ).launch(
            grid=(workers, 1, 1), block=(self.spec.threads, 1, 1), smem=0, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        control: GMemRead[I32],
        pages: GMemWrite[I32],
        heads: GMemWrite[I32],
        lengths: GMemWrite[I32],
        changed: GMemWrite[I32],
        mask: GMemReadWrite[I32],
        counts: GMemRead[I32],
        integers: GMemRead[I32],
        state: GMemReadWrite[I32],
        status: GMemWrite[I32],
        nt: Int32,
        nv: Int32,
        cap: Int32,
        workers: Int32,
        pages_extent0: Int32,
        counts_extent0: Int32,
    ) -> None:
        lane = cute.arch.thread_idx()[0] % 32
        npages = pages_extent0 // 3
        groups = counts_extent0
        if control.load(0) != 0 and control.load(5) != 0:
            for tile in cutlass.range(
                cute.arch.block_idx()[0], (groups + 127) // 128, workers
            ):
                i = tile * 128 + cute.arch.thread_idx()[0]
                if i == 0:
                    state.store(min(control.load(1), cap), 2)
                n = counts.load(i) if i < groups else 0
                k = (n + 15) // 16
                scan = k
                for level in cutlass.range_constexpr(5):
                    v = cute.arch.shuffle_sync_up(scan, 1 << level, mask_and_clamp=0)
                    if lane >= 1 << level:
                        scan += v
                total = cute.arch.shuffle_sync(scan, 31)
                start = cutlass.Int32(0)
                if lane == 0 and total != 0:
                    start = state.load((npages, total))
                first = cute.arch.shuffle_sync(start, 0) + scan - k
                if i < groups:
                    changed.store(1, i)
                    lengths.store(n, i)
                    heads.store(first if n > 0 else -1, i)
                    if n > 0:
                        if first + k > npages:
                            status.store(cutlass.Int32(5), 2)
                        else:
                            for j in cutlass.range(k):
                                at = 3 * (first + j)
                                pages.store(first + j + 1 if j + 1 < k else -1, at)
                                pages.store(i, at + 1)
                                pages.store(min(16, n - 16 * j), at + 2)
                            for j in cutlass.range_constexpr(3):
                                if j < 2 or i < nt:
                                    bucket = (
                                        primary_vertex(integers, i, nt, j) * 1024 // nv
                                    )
                                    pos = 32 * i + bucket // 32
                                    mask.store(
                                        mask.load(pos)
                                        | cutlass.Int32(1) << bucket % 32,
                                        pos,
                                    )


@aot_kernel("queue_visit")
class VisitKernel(CuteKernel[QueueSpec]):
    @classmethod
    def default_spec(cls) -> QueueSpec:
        return QueueSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="visit",
            tensors=(
                SymbolicTensorSpec(
                    "queue", "int32", (SymDim("queue_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "sizes", "int32", (SymDim("sizes_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "table", "int64", (SymDim("table_size"),), 8, "readwrite"
                ),
                SymbolicTensorSpec(
                    "counts", "int32", (SymDim("counts_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(workers, 2, 1), block=(self.spec.threads, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        queue: CuteTensorLike,
        sizes: CuteTensorLike,
        cap: Int32,
        table: Addressable,
        counts: Addressable,
        phase: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        queue_view: GMemRead[I32] = GMemRead(queue, alignment_bytes=4)
        sizes_view: GMemRead[I32] = GMemRead(sizes, alignment_bytes=4)
        table_view: GMemReadWrite[I64] = GMemReadWrite(
            AuditSlots(self.spec, table.iterator), alignment_bytes=8
        )
        counts_view: GMemWrite[I32] = GMemWrite(
            AtomicCounts(self.spec, counts.iterator, cutlass.Int32(1)),
            alignment_bytes=4,
        )
        self.kernel(
            queue_view,
            sizes_view,
            cap,
            table_view,
            counts_view,
            phase,
            workers,
            cute.size(table, mode=[0]),
        ).launch(
            grid=(workers, 2, 1), block=(self.spec.threads, 1, 1), smem=0, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        queue: GMemRead[I32],
        sizes: GMemRead[I32],
        cap: Int32,
        table: GMemReadWrite[I64],
        counts: GMemWrite[I32],
        phase: Int32,
        workers: Int32,
        table_extent0: Int32,
    ) -> None:
        bx, kind, _ = cute.arch.block_idx()
        tid = 128 * bx + cute.arch.thread_idx()[0]
        n = sizes.load(kind)
        slots = table_extent0 // 2
        if tid == 0:
            counts.store(n, 3 * kind + phase)
            if n < 0 or n > cap or sizes.load(0) + sizes.load(1) > cap:
                counts.store(cutlass.Int32(1), 3 * kind + 2)
        for i in cutlass.range(tid, min(n, cap), workers * 128):
            idx = i if kind == 0 else cap - 1 - i
            x = queue.load(2 * idx)
            y = queue.load(2 * idx + 1)
            key = cutlass.Int64(x + 1) << 32 | cutlass.Int64(cutlass.Uint32(y))
            h = cutlass.Uint32(x) * cutlass.Uint32(2246822519) + cutlass.Uint32(
                y
            ) * cutlass.Uint32(2654435761)
            p = cutlass.Int32(h) & slots - 1
            attempt = cutlass.Int32(0)
            done = cutlass.Boolean(False)
            while not done:
                slot = kind * slots + p
                expected = cutlass.Int64(0) if phase == 0 else key
                value = key if phase == 0 else cutlass.Int64(-1)
                prior = table.load((slot, expected, value))
                done = prior == expected
                if not done and (prior == 0 or prior == key or attempt == slots - 1):
                    counts.store(cutlass.Int32(1), 3 * kind + 2)
                    done = cutlass.Boolean(True)
                attempt += 1
                p = p + 1 & slots - 1


@aot_kernel("queue_maxima")
class MaximaKernel(CuteKernel[ConvergenceSpec]):
    @classmethod
    def default_spec(cls) -> ConvergenceSpec:
        return ConvergenceSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="maxima",
            tensors=(
                SymbolicTensorSpec(
                    "values", "float32", (SymDim("values_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "maxima", "float32", (SymDim("maxima_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(workers, 1, 1), block=(self.spec.threads, 1, 1), smem_bytes=32
        )

    @cute.jit
    def launch(
        self,
        values: CuteTensorLike,
        n: Int32,
        maxima: CuteTensorLike,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        values_view: GMemRead[F32] = GMemRead(values, alignment_bytes=4)
        maxima_view: GMemWrite[F32] = GMemWrite(maxima, alignment_bytes=4)
        self.kernel(values_view, n, maxima_view, workers).launch(
            grid=(workers, 1, 1),
            block=(self.spec.threads, 1, 1),
            smem=32,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self, values: GMemRead[F32], n: Int32, maxima: GMemWrite[F32], workers: Int32
    ) -> None:
        bx = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        x = block_max(max_abs(values, n, 256 * bx + tid, 256 * workers))
        if tid == 0:
            maxima.store(x, bx)


@aot_kernel("queue_decide")
class DecideKernel(CuteKernel[ConvergenceSpec]):
    @classmethod
    def default_spec(cls) -> ConvergenceSpec:
        return ConvergenceSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="decide",
            tensors=(
                SymbolicTensorSpec(
                    "values", "float32", (SymDim("values_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "body", "float32", (SymDim("body_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "counter", "int32", (SymDim("counter_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int = 1) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(1, 1, 1), block=(self.spec.threads, 1, 1), smem_bytes=32
        )

    @cute.jit
    def launch(
        self,
        values: CuteTensorLike,
        n: Int32,
        body: CuteTensorLike,
        nb: Int32,
        radius: RealLike,
        counter: CuteTensorLike,
        stats: CuteTensorLike,
        budget: Int32,
        eps: RealLike,
        repeat: Int64,
        middle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        values_view: GMemRead[F32] = GMemRead(values, alignment_bytes=4)
        body_view: GMemRead[F32] = GMemRead(body, alignment_bytes=4)
        counter_view: GMemReadWrite[I32] = GMemReadWrite(counter, alignment_bytes=4)
        stats_view: GMemReadWrite[I32] = GMemReadWrite(stats, alignment_bytes=4)
        self.kernel(
            values_view,
            n,
            body_view,
            nb,
            cutlass.Float32(radius),
            counter_view,
            stats_view,
            budget,
            cutlass.Float32(eps),
            repeat,
            middle,
        ).launch(
            grid=(1, 1, 1), block=(self.spec.threads, 1, 1), smem=32, stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        values: GMemRead[F32],
        n: Int32,
        body: GMemRead[F32],
        nb: Int32,
        radius: Float32,
        counter: GMemReadWrite[I32],
        stats: GMemReadWrite[I32],
        budget: Int32,
        eps: Float32,
        repeat: Int64,
        middle: Int64,
    ) -> None:
        tid = cute.arch.thread_idx()[0]
        peak = max_abs(values, n, tid, 256)
        for i in cutlass.range(tid, 12 * nb, 256):
            x = abs(body.load(i)) * (1.0 if i % 12 < 3 else radius)
            peak = (
                max(peak, 2.0 * x)
                if cute.math.isfinite(x)
                else cutlass.Float32(float("inf"))
            )
        peak = block_max(peak)
        if tid == 0:
            k = budget - counter.load(0) + 1
            go = k < budget and (not peak < eps)
            if not go:
                stats.store(stats.load(0) + 1, 0)
                stats.store(stats.load(1) + k, 1)
                stats.store(stats.load(2) + cutlass.Int32(k < budget), 2)
            counter.store(counter.load(0) - 1, 0)
            set_conditional(cutlass.Uint64(repeat), cutlass.Uint32(go))
            set_conditional(cutlass.Uint64(middle), cutlass.Uint32(go))
