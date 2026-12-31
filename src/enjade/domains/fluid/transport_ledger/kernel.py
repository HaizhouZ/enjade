"""Particle and grid energy, momentum, and torque ledger."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Float, Float32, Int32, TensorSSA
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
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.core.operators._stflip_math.common import cross, unit, vec
from enjade.domains.fluid.transport_ledger.components import LedgerAdd
from enjade.domains.fluid.transport_ledger.spec import LedgerSpec


@common_kernel
@cute.jit
def vector(data: GMemRead[F32], i: Int32) -> TensorSSA:
    return vec(data.load(3 * i), data.load(3 * i + 1), data.load(3 * i + 2))


@common_kernel
@cute.jit
def log_state(
    x: TensorSSA,
    v: TensorSSA,
    mass: float | Float,
    particle: Constexpr[bool],
    k: Int32,
    gx: Float32,
    gy: Float32,
    gz: Float32,
    ledger: GMemWrite[F32],
) -> None:
    momentum = v * mass
    torque = cross(x, v) * mass
    energy = cutlass.Float32(0) if k == 8 else 0.5 * mass * dot(v, v)
    potential = (
        -mass * dot(x, vec(gx, gy, gz))
        if cutlass.const_expr(particle)
        else cutlass.Float32(0)
    )
    values = (
        energy,
        potential,
        momentum[0],
        momentum[1],
        momentum[2],
        torque[0],
        torque[1],
        torque[2],
    )
    mask = cute.arch.activemask()
    for a in cutlass.range_constexpr(8):
        pos = 8 * k + a
        value = values[a]
        if mask == cutlass.Uint32(0xFFFFFFFF):
            for level in cutlass.range_constexpr(5):
                value += cute.arch.shuffle_sync_down(value, 16 >> level)
            if cute.arch.thread_idx()[0] % 32 == 0 and value != 0.0:
                ledger.store(value, pos)
        else:
            ledger.store(value, pos)


@aot_kernel("solver_stflip_transport_transport_ledger")
@variants(LedgerSpec("particles_state"), LedgerSpec("grid_state"))
class LedgerKernel(CuteKernel[LedgerSpec]):
    @classmethod
    def default_spec(cls) -> LedgerSpec:
        return LedgerSpec("particles_state")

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
                SymbolicTensorSpec("stats", "int32", (SymDim("stats0"),), 4, "read"),
                SymbolicTensorSpec("sums", "float32", (SymDim("sums0"),), 4, "read"),
                SymbolicTensorSpec("active", "int32", (SymDim("active0"),), 4, "read"),
                SymbolicTensorSpec("head", "int32", (SymDim("head0"),), 4, "read"),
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
                SymbolicTensorSpec("tiles", "int32", (SymDim("tiles0"),), 4, "read"),
                SymbolicTensorSpec(
                    "ledger", "float32", (SymDim("ledger0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "moments", "float32", (SymDim("moments0"),), 4, "read"
                ),
                SymbolicTensorSpec("field", "float32", (SymDim("field0"),), 4, "read"),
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
        ledger: Addressable,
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
        faces_view: GMemRead[F32] = GMemRead(faces, alignment_bytes=4)
        face_ids_view: GMemRead[I32] = GMemRead(face_ids, alignment_bytes=4)
        cells_view: GMemRead[F32] = GMemRead(cells, alignment_bytes=4)
        stats_view: GMemRead[I32] = GMemRead(stats, alignment_bytes=4)
        sums_view: GMemRead[F32] = GMemRead(sums, alignment_bytes=4)
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        head_view: GMemRead[I32] = GMemRead(head, alignment_bytes=4)
        links_view: GMemRead[I32] = GMemRead(links, alignment_bytes=4)
        air_view: GMemRead[F32] = GMemRead(air, alignment_bytes=4)
        tmp_view: GMemRead[F32] = GMemRead(tmp, alignment_bytes=4)
        normal_view: GMemRead[F32] = GMemRead(normal, alignment_bytes=4)
        color_view: GMemRead[F32] = GMemRead(color, alignment_bytes=4)
        curvature_view: GMemRead[F32] = GMemRead(curvature, alignment_bytes=4)
        tiles_view: GMemRead[I32] = GMemRead(tiles, alignment_bytes=4)
        ledger_view: GMemReadWrite[F32] = GMemReadWrite(ledger, alignment_bytes=4)
        moments_view: GMemRead[F32] = GMemRead(moments, alignment_bytes=4)
        field_view: GMemRead[F32] = GMemRead(field, alignment_bytes=4)
        warm_view: GMemRead[F32] = GMemRead(warm, alignment_bytes=4)
        cached_view: GMemRead[F32] = GMemRead(cached, alignment_bytes=4)
        dirty_view: GMemRead[I32] = GMemRead(dirty, alignment_bytes=4)
        order_view: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
        multiplier_view: GMemRead[F32] = GMemRead(multiplier, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        ledger_component = LedgerAdd(self.spec, ledger.iterator)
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
            ledger_component,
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
        faces: GMemRead[F32],
        face_ids: GMemRead[I32],
        cells: GMemRead[F32],
        stats: GMemRead[I32],
        sums: GMemRead[F32],
        active: GMemRead[I32],
        head: GMemRead[I32],
        links: GMemRead[I32],
        air: GMemRead[F32],
        tmp: GMemRead[F32],
        normal: GMemRead[F32],
        color: GMemRead[F32],
        curvature: GMemRead[F32],
        tiles: GMemRead[I32],
        ledger: GMemReadWrite[F32],
        moments: GMemRead[F32],
        field: GMemRead[F32],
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
        ledger_component: LedgerAdd,
    ) -> None:
        ledger_add: GMemWrite[F32] = GMemWrite(ledger_component, alignment_bytes=4)
        op = cutlass.const_expr(self.spec.stage)
        lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        tid, threads = block * 128 + lane, workers * 128
        if cutlass.const_expr(op == "particles_state"):
            for i in cutlass.range(tid, nv if k == 8 else n, threads):
                if k == 8:
                    log_state(
                        vector(now, i),
                        vector(impulse, i),
                        cutlass.Float32(1),
                        False,
                        k,
                        gx,
                        gy,
                        gz,
                        ledger_add,
                    )
                else:
                    log_state(
                        vector(x, i),
                        vector(v, i),
                        1000.0 * dp * dp * dp,
                        True,
                        k,
                        gx,
                        gy,
                        gz,
                        ledger_add,
                    )
        if cutlass.const_expr(op == "grid_state"):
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
                    for a in cutlass.range_constexpr(3):
                        f = 27 * i + 9 * a
                        if faces.load(f) > 0:
                            center = (
                                vec(
                                    cutlass.Float32(i % nx) - 0.5,
                                    cutlass.Float32(i // nx % ny) - 0.5,
                                    cutlass.Float32(i // (nx * ny)) - 0.5,
                                )
                                * h
                            )
                            point = center - unit(a) * (0.5 * h)
                            speed = faces.load(f + 2) if k == 1 else faces.load(f + 3)
                            log_state(
                                point,
                                unit(a) * speed,
                                1000.0 * h * h * h * faces.load(f),
                                False,
                                k,
                                gx,
                                gy,
                                gz,
                                ledger_add,
                            )
