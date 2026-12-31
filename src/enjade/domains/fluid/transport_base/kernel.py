"""Independent transport scheduling and particle-bin operations."""

from cutlass.cute import Float32, Int32
from cutlass.utils import SmemAllocator
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.domains.fluid.transport_base.components import IntegerAtomic
from enjade.domains.fluid.transport_base.spec import STAGES, BaseSpec
from enjade.domains.fluid.transport_base.workspace import PrefixWorkspace


@aot_kernel("solver_stflip_transport_transport")
@variants(*(BaseSpec(s) for s in STAGES))
class BaseKernel(CuteKernel[BaseSpec]):
    @classmethod
    def default_spec(cls) -> BaseSpec:
        return BaseSpec("begin")

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name=self.spec.stage,
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x0"),), 4, "read"),
                SymbolicTensorSpec("v", "float32", (SymDim("v0"),), 4, "read"),
                SymbolicTensorSpec(
                    "render", "float32", (SymDim("render0"),), 4, "read"
                ),
                SymbolicTensorSpec("lag", "float32", (SymDim("lag0"),), 4, "read"),
                SymbolicTensorSpec("prev", "float32", (SymDim("prev0"),), 4, "read"),
                SymbolicTensorSpec("now", "float32", (SymDim("now0"),), 4, "read"),
                SymbolicTensorSpec(
                    "impulse", "float32", (SymDim("impulse0"),), 4, "read"
                ),
                SymbolicTensorSpec("tri", "int32", (SymDim("tri0"),), 4, "read"),
                SymbolicTensorSpec("faces", "float32", (SymDim("faces0"),), 4, "read"),
                SymbolicTensorSpec(
                    "face_ids", "int32", (SymDim("face_ids0"),), 4, "read"
                ),
                SymbolicTensorSpec("cells", "float32", (SymDim("cells0"),), 4, "read"),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "sums", "float32", (SymDim("sums0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("active", "int32", (SymDim("active0"),), 4, "read"),
                SymbolicTensorSpec("head", "int32", (SymDim("head0"),), 4, "readwrite"),
                SymbolicTensorSpec("links", "int32", (SymDim("links0"),), 4, "read"),
                SymbolicTensorSpec("air", "float32", (SymDim("air0"),), 4, "read"),
                SymbolicTensorSpec("tmp", "float32", (SymDim("tmp0"),), 4, "read"),
                SymbolicTensorSpec(
                    "normal", "float32", (SymDim("normal0"),), 4, "read"
                ),
                SymbolicTensorSpec("color", "float32", (SymDim("color0"),), 4, "read"),
                SymbolicTensorSpec(
                    "curvature", "float32", (SymDim("curvature0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "tiles", "int32", (SymDim("tiles0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "ledger", "float32", (SymDim("ledger0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "moments", "float32", (SymDim("moments0"),), 4, "read"
                ),
                SymbolicTensorSpec("field", "float32", (SymDim("field0"),), 4, "read"),
                SymbolicTensorSpec("warm", "float32", (SymDim("warm0"),), 4, "read"),
                SymbolicTensorSpec(
                    "cached", "float32", (SymDim("cached0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "dirty", "int32", (SymDim("dirty0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "order", "int32", (SymDim("order0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "multiplier", "float32", (SymDim("multiplier0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status0"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        threads = (
            1024
            if self.spec.stage == "prefix"
            else 1
            if self.spec.stage in ("begin", "latch", "remember")
            else 128
        )
        return LaunchConfig(grid=(workers, 1, 1), block=(threads, 1, 1))

    @cute.jit
    def launch(
        self,
        x: CuteTensorLike,
        v: CuteTensorLike,
        render: CuteTensorLike,
        lag: CuteTensorLike,
        prev: CuteTensorLike,
        now: CuteTensorLike,
        impulse: CuteTensorLike,
        tri: CuteTensorLike,
        faces: CuteTensorLike,
        face_ids: CuteTensorLike,
        cells: CuteTensorLike,
        stats: CuteTensorLike,
        sums: CuteTensorLike,
        active: CuteTensorLike,
        head: CuteTensorLike,
        links: CuteTensorLike,
        air: CuteTensorLike,
        tmp: CuteTensorLike,
        normal: CuteTensorLike,
        color: CuteTensorLike,
        curvature: CuteTensorLike,
        tiles: Addressable,
        ledger: CuteTensorLike,
        moments: CuteTensorLike,
        field: CuteTensorLike,
        warm: CuteTensorLike,
        cached: CuteTensorLike,
        dirty: Addressable,
        order: Addressable,
        multiplier: CuteTensorLike,
        status: Addressable,
        n: Int32,
        nx: Int32,
        ny: Int32,
        nz: Int32,
        nt: Int32,
        nv: Int32,
        seed: Int32,
        sparse: Int32,
        sorted_ids: Int32,
        vertical: Int32,
        balanced: Int32,
        cache: Int32,
        warm_start: Int32,
        dt: Float32,
        h: Float32,
        dp: Float32,
        radius: Float32,
        flip: Float32,
        gamma: Float32,
        eta: Float32,
        bx: Float32,
        by: Float32,
        bz: Float32,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        nu: Float32,
        sigma: Float32,
        theta: Float32,
        hysteresis: Float32,
        wet_speed: Float32,
        air_density: Float32,
        slip: Float32,
        k: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemRead[F32] = GMemRead(x, alignment_bytes=4)
        v_view: GMemRead[F32] = GMemRead(v, alignment_bytes=4)
        render_view: GMemRead[F32] = GMemRead(render, alignment_bytes=4)
        lag_view: GMemRead[F32] = GMemRead(lag, alignment_bytes=4)
        prev_view: GMemRead[F32] = GMemRead(prev, alignment_bytes=4)
        now_view: GMemRead[F32] = GMemRead(now, alignment_bytes=4)
        impulse_view: GMemRead[F32] = GMemRead(impulse, alignment_bytes=4)
        tri_view: GMemRead[I32] = GMemRead(tri, alignment_bytes=4)
        faces_view: GMemRead[F32] = GMemRead(faces, alignment_bytes=4)
        face_ids_view: GMemRead[I32] = GMemRead(face_ids, alignment_bytes=4)
        cells_view: GMemRead[F32] = GMemRead(cells, alignment_bytes=4)
        stats_view: GMemReadWrite[I32] = GMemReadWrite(stats, alignment_bytes=4)
        sums_view: GMemReadWrite[F32] = GMemReadWrite(sums, alignment_bytes=4)
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        head_view: GMemReadWrite[I32] = GMemReadWrite(head, alignment_bytes=4)
        links_view: GMemRead[I32] = GMemRead(links, alignment_bytes=4)
        air_view: GMemRead[F32] = GMemRead(air, alignment_bytes=4)
        tmp_view: GMemRead[F32] = GMemRead(tmp, alignment_bytes=4)
        normal_view: GMemRead[F32] = GMemRead(normal, alignment_bytes=4)
        color_view: GMemRead[F32] = GMemRead(color, alignment_bytes=4)
        curvature_view: GMemRead[F32] = GMemRead(curvature, alignment_bytes=4)
        tiles_view: GMemReadWrite[I32] = GMemReadWrite(tiles, alignment_bytes=4)
        ledger_view: GMemRead[F32] = GMemRead(ledger, alignment_bytes=4)
        moments_view: GMemRead[F32] = GMemRead(moments, alignment_bytes=4)
        field_view: GMemRead[F32] = GMemRead(field, alignment_bytes=4)
        warm_view: GMemRead[F32] = GMemRead(warm, alignment_bytes=4)
        cached_view: GMemReadWrite[F32] = GMemReadWrite(cached, alignment_bytes=4)
        dirty_view: GMemReadWrite[I32] = GMemReadWrite(dirty, alignment_bytes=4)
        order_view: GMemReadWrite[I32] = GMemReadWrite(order, alignment_bytes=4)
        multiplier_view: GMemRead[F32] = GMemRead(multiplier, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        dirty_component = IntegerAtomic(self.spec, dirty.iterator)
        status_component = AtomicFlags(self.spec, status.iterator)
        order_component = IntegerAtomic(self.spec, order.iterator)
        tiles_component = IntegerAtomic(self.spec, tiles.iterator)
        threads = (
            1024
            if cutlass.const_expr(self.spec.stage == "prefix")
            else 1
            if cutlass.const_expr(self.spec.stage in ("begin", "latch", "remember"))
            else 128
        )
        self.kernel(
            x_view,
            v_view,
            render_view,
            lag_view,
            prev_view,
            now_view,
            impulse_view,
            tri_view,
            faces_view,
            face_ids_view,
            cells_view,
            stats_view,
            sums_view,
            active_view,
            head_view,
            links_view,
            air_view,
            tmp_view,
            normal_view,
            color_view,
            curvature_view,
            tiles_view,
            ledger_view,
            moments_view,
            field_view,
            warm_view,
            cached_view,
            dirty_view,
            order_view,
            multiplier_view,
            status_view,
            n,
            nx,
            ny,
            nz,
            nt,
            nv,
            seed,
            sparse,
            sorted_ids,
            vertical,
            balanced,
            cache,
            warm_start,
            dt,
            h,
            dp,
            radius,
            flip,
            gamma,
            eta,
            bx,
            by,
            bz,
            gx,
            gy,
            gz,
            nu,
            sigma,
            theta,
            hysteresis,
            wet_speed,
            air_density,
            slip,
            k,
            workers,
            dirty_component,
            status_component,
            order_component,
            tiles_component,
        ).launch(grid=(workers, 1, 1), block=(threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: GMemRead[F32],
        v: GMemRead[F32],
        render: GMemRead[F32],
        lag: GMemRead[F32],
        prev: GMemRead[F32],
        now: GMemRead[F32],
        impulse: GMemRead[F32],
        tri: GMemRead[I32],
        faces: GMemRead[F32],
        face_ids: GMemRead[I32],
        cells: GMemRead[F32],
        stats: GMemReadWrite[I32],
        sums: GMemReadWrite[F32],
        active: GMemRead[I32],
        head: GMemReadWrite[I32],
        links: GMemRead[I32],
        air: GMemRead[F32],
        tmp: GMemRead[F32],
        normal: GMemRead[F32],
        color: GMemRead[F32],
        curvature: GMemRead[F32],
        tiles: GMemReadWrite[I32],
        ledger: GMemRead[F32],
        moments: GMemRead[F32],
        field: GMemRead[F32],
        warm: GMemRead[F32],
        cached: GMemReadWrite[F32],
        dirty: GMemReadWrite[I32],
        order: GMemReadWrite[I32],
        multiplier: GMemRead[F32],
        status: GMemReadWrite[I32],
        n: Int32,
        nx: Int32,
        ny: Int32,
        nz: Int32,
        nt: Int32,
        nv: Int32,
        seed: Int32,
        sparse: Int32,
        sorted_ids: Int32,
        vertical: Int32,
        balanced: Int32,
        cache: Int32,
        warm_start: Int32,
        dt: Float32,
        h: Float32,
        dp: Float32,
        radius: Float32,
        flip: Float32,
        gamma: Float32,
        eta: Float32,
        bx: Float32,
        by: Float32,
        bz: Float32,
        gx: Float32,
        gy: Float32,
        gz: Float32,
        nu: Float32,
        sigma: Float32,
        theta: Float32,
        hysteresis: Float32,
        wet_speed: Float32,
        air_density: Float32,
        slip: Float32,
        k: Int32,
        workers: Int32,
        dirty_component: IntegerAtomic,
        status_component: AtomicFlags[BaseSpec],
        order_component: IntegerAtomic,
        tiles_component: IntegerAtomic,
    ) -> None:
        dirty_atomic: GMemRead[I32] = GMemRead(dirty_component, alignment_bytes=4)
        status_flag: GMemWrite[I32] = GMemWrite(status_component, alignment_bytes=4)
        order_atomic: GMemRead[I32] = GMemRead(order_component, alignment_bytes=4)
        tiles_atomic: GMemRead[I32] = GMemRead(tiles_component, alignment_bytes=4)
        op = cutlass.const_expr(self.spec.stage)
        lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        tid, threads = block * 128 + lane, workers * 128
        if cutlass.const_expr(op == "begin"):
            stats.store(0, 0)
            stats.store(0, 1)
            stats.store(stats.load(3) + 1, 3)
            for i in cutlass.range_constexpr(4, 9):
                sums.store(0.0, i)
        if cutlass.const_expr(op == "latch"):
            failed = stats.load(2) != 0
            for i in cutlass.range_constexpr(4, 9):
                failed = failed or not cute.math.isfinite(sums.load(i))
            if failed:
                status_flag.store(cutlass.Int32(256), 2)
        if cutlass.const_expr(op == "changed"):
            for i in cutlass.range(tid, nv, threads):
                a0 = cached.load(3 * i) - prev.load(3 * i)
                a1 = cached.load(3 * i + 1) - prev.load(3 * i + 1)
                a2 = cached.load(3 * i + 2) - prev.load(3 * i + 2)
                b0 = cached.load(3 * i) - now.load(3 * i)
                b1 = cached.load(3 * i + 1) - now.load(3 * i + 1)
                b2 = cached.load(3 * i + 2) - now.load(3 * i + 2)
                if (
                    max(a0 * a0 + a1 * a1 + a2 * a2, b0 * b0 + b1 * b1 + b2 * b2)
                    > 0.04 * h * h
                ):
                    _ = dirty_atomic.load((0, 0, cutlass.Int32(1)))
        if cutlass.const_expr(op == "invalidate"):
            dirty_active = dirty.load(0) != 0
            if dirty_active:
                for i in cutlass.range(tid, nv, threads):
                    for j in cutlass.range_constexpr(3):
                        cached.store(prev.load(3 * i + j), 3 * i + j)
                for i in cutlass.range(tid, nx * ny * nz, threads):
                    head.store(-1, i)
        if cutlass.const_expr(op == "remember"):
            if dirty.load(0) != 0:
                dirty.store(stats.load(1), 1)
                dirty.store(0, 0)
            else:
                stats.store(dirty.load(1), 1)
        if cutlass.const_expr(op == "prefix"):
            shared = SmemAllocator().allocate_tensor(
                cutlass.Int32, cute.make_layout((1024,)), 4
            )
            with PrefixWorkspace(self.spec, shared) as workspace:
                with workspace.produce_stage() as dst:
                    dst.store(order.load(lane), lane)
                cute.arch.sync_threads()
                for level in cutlass.range_constexpr(10):
                    d = 1 << level
                    with workspace.consume_stage() as src:
                        old = src.as_read_view().load(lane)
                        inc = (
                            src.as_read_view().load(lane - d)
                            if lane >= d
                            else cutlass.Int32(0)
                        )
                    cute.arch.sync_threads()
                    with workspace.produce_stage() as dst:
                        dst.store(old + inc, lane)
                    cute.arch.sync_threads()
                with workspace.consume_stage() as src:
                    value = (
                        src.as_read_view().load(lane - 1)
                        if lane > 0
                        else cutlass.Int32(0)
                    )
                    order.store(value, lane)
        if cutlass.const_expr(op in ("histogram", "permute")):
            for i in cutlass.range(tid, n, threads):
                bx0 = min(15, cutlass.Int32(16.0 * x.load(3 * i) / bx))
                by0 = min(7, cutlass.Int32(8.0 * x.load(3 * i + 1) / by))
                bz0 = min(7, cutlass.Int32(8.0 * x.load(3 * i + 2) / bz))
                bucket = bx0 + 16 * (by0 + 8 * bz0)
                pos = order_atomic.load((1, bucket, cutlass.Int32(1)))
                if cutlass.const_expr(op == "permute"):
                    order.store(i, 1024 + pos)
        if cutlass.const_expr(op == "mark"):
            for i in cutlass.range(tid, n, threads):
                xx = min(
                    nx - 1,
                    max(0, cutlass.Int32(cute.math.floor(x.load(3 * i) / h)) + 1),
                )
                yy = min(
                    ny - 1,
                    max(0, cutlass.Int32(cute.math.floor(x.load(3 * i + 1) / h)) + 1),
                )
                zz = min(
                    nz - 1,
                    max(0, cutlass.Int32(cute.math.floor(x.load(3 * i + 2) / h)) + 1),
                )
                pad = 4 if sigma > 0 else 2
                for c in cutlass.range(
                    max(zz - pad, 0) // 4, min(zz + pad, nz - 1) // 4 + 1
                ):
                    for b in cutlass.range(
                        max(yy - pad, 0) // 4, min(yy + pad, ny - 1) // 4 + 1
                    ):
                        for a in cutlass.range(
                            max(xx - pad, 0) // 8, min(xx + pad, nx - 1) // 8 + 1
                        ):
                            tile = a + ((nx + 7) // 8) * (b + ((ny + 3) // 4) * c)
                            if tiles_atomic.load((0, 1 + tile, cutlass.Int32(1))) == 0:
                                pos = tiles_atomic.load((1, 0, cutlass.Int32(1)))
                                count = (
                                    ((nx + 7) // 8) * ((ny + 3) // 4) * ((nz + 3) // 4)
                                )
                                tiles.store(
                                    a * 8 + nx * (b * 4 + ny * c * 4), 1 + count + pos
                                )
