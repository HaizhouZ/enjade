"""Clear live MAC-grid cells and optional fluid fields."""

from cutlass.cute import Float32, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.domains.fluid.transport_clear.spec import ClearSpec


@aot_kernel("solver_stflip_transport_transport_clear")
class ClearKernel(CuteKernel[ClearSpec]):
    @classmethod
    def default_spec(cls) -> ClearSpec:
        return ClearSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="clear",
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
                SymbolicTensorSpec("faces", "float32", (SymDim("faces0"),), 4, "write"),
                SymbolicTensorSpec(
                    "face_ids", "int32", (SymDim("face_ids0"),), 4, "read"
                ),
                SymbolicTensorSpec("cells", "float32", (SymDim("cells0"),), 4, "write"),
                SymbolicTensorSpec("stats", "int32", (SymDim("stats0"),), 4, "read"),
                SymbolicTensorSpec("sums", "float32", (SymDim("sums0"),), 4, "read"),
                SymbolicTensorSpec("active", "int32", (SymDim("active0"),), 4, "read"),
                SymbolicTensorSpec("head", "int32", (SymDim("head0"),), 4, "read"),
                SymbolicTensorSpec("links", "int32", (SymDim("links0"),), 4, "read"),
                SymbolicTensorSpec("air", "float32", (SymDim("air0"),), 4, "read"),
                SymbolicTensorSpec("tmp", "float32", (SymDim("tmp0"),), 4, "read"),
                SymbolicTensorSpec(
                    "normal", "float32", (SymDim("normal0"),), 4, "write"
                ),
                SymbolicTensorSpec("color", "float32", (SymDim("color0"),), 4, "write"),
                SymbolicTensorSpec(
                    "curvature", "float32", (SymDim("curvature0"),), 4, "write"
                ),
                SymbolicTensorSpec("tiles", "int32", (SymDim("tiles0"),), 4, "read"),
                SymbolicTensorSpec(
                    "ledger", "float32", (SymDim("ledger0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "moments", "float32", (SymDim("moments0"),), 4, "write"
                ),
                SymbolicTensorSpec("field", "float32", (SymDim("field0"),), 4, "write"),
                SymbolicTensorSpec("warm", "float32", (SymDim("warm0"),), 4, "read"),
                SymbolicTensorSpec(
                    "cached", "float32", (SymDim("cached0"),), 4, "read"
                ),
                SymbolicTensorSpec("dirty", "int32", (SymDim("dirty0"),), 4, "read"),
                SymbolicTensorSpec("order", "int32", (SymDim("order0"),), 4, "read"),
                SymbolicTensorSpec(
                    "multiplier", "float32", (SymDim("multiplier0"),), 4, "read"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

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
        tiles: CuteTensorLike,
        ledger: CuteTensorLike,
        moments: CuteTensorLike,
        field: CuteTensorLike,
        warm: CuteTensorLike,
        cached: CuteTensorLike,
        dirty: CuteTensorLike,
        order: CuteTensorLike,
        multiplier: CuteTensorLike,
        status: CuteTensorLike,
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
        faces_view: GMemWrite[F32] = GMemWrite(faces, alignment_bytes=4)
        face_ids_view: GMemRead[I32] = GMemRead(face_ids, alignment_bytes=4)
        cells_view: GMemWrite[F32] = GMemWrite(cells, alignment_bytes=4)
        stats_view: GMemRead[I32] = GMemRead(stats, alignment_bytes=4)
        sums_view: GMemRead[F32] = GMemRead(sums, alignment_bytes=4)
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        head_view: GMemRead[I32] = GMemRead(head, alignment_bytes=4)
        links_view: GMemRead[I32] = GMemRead(links, alignment_bytes=4)
        air_view: GMemRead[F32] = GMemRead(air, alignment_bytes=4)
        tmp_view: GMemRead[F32] = GMemRead(tmp, alignment_bytes=4)
        normal_view: GMemWrite[F32] = GMemWrite(normal, alignment_bytes=4)
        color_view: GMemWrite[F32] = GMemWrite(color, alignment_bytes=4)
        curvature_view: GMemWrite[F32] = GMemWrite(curvature, alignment_bytes=4)
        tiles_view: GMemRead[I32] = GMemRead(tiles, alignment_bytes=4)
        ledger_view: GMemRead[F32] = GMemRead(ledger, alignment_bytes=4)
        moments_view: GMemWrite[F32] = GMemWrite(moments, alignment_bytes=4)
        field_view: GMemWrite[F32] = GMemWrite(field, alignment_bytes=4)
        warm_view: GMemRead[F32] = GMemRead(warm, alignment_bytes=4)
        cached_view: GMemRead[F32] = GMemRead(cached, alignment_bytes=4)
        dirty_view: GMemRead[I32] = GMemRead(dirty, alignment_bytes=4)
        order_view: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
        multiplier_view: GMemRead[F32] = GMemRead(multiplier, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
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
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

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
        faces: GMemWrite[F32],
        face_ids: GMemRead[I32],
        cells: GMemWrite[F32],
        stats: GMemRead[I32],
        sums: GMemRead[F32],
        active: GMemRead[I32],
        head: GMemRead[I32],
        links: GMemRead[I32],
        air: GMemRead[F32],
        tmp: GMemRead[F32],
        normal: GMemWrite[F32],
        color: GMemWrite[F32],
        curvature: GMemWrite[F32],
        tiles: GMemRead[I32],
        ledger: GMemRead[F32],
        moments: GMemWrite[F32],
        field: GMemWrite[F32],
        warm: GMemRead[F32],
        cached: GMemRead[F32],
        dirty: GMemRead[I32],
        order: GMemRead[I32],
        multiplier: GMemRead[F32],
        status: GMemRead[I32],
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
    ) -> None:
        lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        size = nx * ny * nz
        end = tiles.load(0) if sparse != 0 else (size + 127) // 128
        for tile in cutlass.range(block, end, workers):
            i = tile * 128 + lane
            if sparse != 0:
                count = ((nx + 7) // 8) * ((ny + 3) // 4) * ((nz + 3) // 4)
                base = tiles.load(1 + count + tile)
                dx, dy, dz = lane % 8, lane // 8 % 4, lane // 32
                i = size
                if base % nx + dx < nx and base // nx % ny + dy < ny:
                    i = base + dx + nx * (dy + ny * dz)
            if i < size:
                for a in cutlass.range_constexpr(6):
                    cells.store(0.0, 6 * i + a)
                for a in cutlass.range_constexpr(27):
                    faces.store(0.0, 27 * i + a)
                if vertical != 0:
                    moments.store(0.0, i)
                    for a in cutlass.range_constexpr(4):
                        field.store(0.0, 4 * i + a)
                if sigma > 0:
                    color.store(0.0, i)
                    curvature.store(0.0, i)
                    for a in cutlass.range_constexpr(3):
                        normal.store(0.0, 3 * i + a)
