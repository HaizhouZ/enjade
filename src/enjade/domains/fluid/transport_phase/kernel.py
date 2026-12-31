"""MAC-grid phase smoothing, curvature and capillary forces."""

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Int32, Integer
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    LaunchConfig,
    common_kernel,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.core.operators._stflip_math.common import sat
from enjade.domains.fluid.transport_phase.spec import PhaseSpec


@common_kernel
@cute.jit
def inside(nx: Int32, ny: Int32, nz: Int32, i: int | Integer) -> bool | Boolean:
    x, y, z = i % nx, i // nx % ny, i // (nx * ny)
    return x > 0 and x < nx - 1 and y > 0 and y < ny - 1 and z > 0 and z < nz - 1


@common_kernel
@cute.jit
def _neighbor(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_sigma: Float32,
    g_vertical: Int32,
    g_theta: Float32,
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_color: GMemReadWrite[F32],
    g_normal: GMemRead[F32],
    g_curvature: GMemReadWrite[F32],
    g_field: GMemRead[F32],
    i: int | Integer,
    axis: Constexpr[int],
    sign: Constexpr[int],
) -> int | Integer:
    j = i + sign * (1, g_nx, g_nx * g_ny)[axis]
    edge = j if cutlass.const_expr(sign > 0) else i
    return j if g_faces.load(27 * edge + 9 * axis + 4) > 0 else i


@common_kernel
@cute.jit
def _alpha(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_sigma: Float32,
    g_vertical: Int32,
    g_theta: Float32,
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_color: GMemReadWrite[F32],
    g_normal: GMemRead[F32],
    g_curvature: GMemReadWrite[F32],
    g_field: GMemRead[F32],
    i: int | Integer,
) -> float | Float:
    return sat(g_cells.load(6 * i) / g_eta)


@common_kernel
@cute.jit
def smooth_phase(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_sigma: Float32,
    g_vertical: Int32,
    g_theta: Float32,
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_color: GMemReadWrite[F32],
    g_normal: GMemRead[F32],
    g_curvature: GMemReadWrite[F32],
    g_field: GMemRead[F32],
    i: int | Integer,
) -> None:
    if inside(g_nx, g_ny, g_nz, i):
        total = 6.0 * _alpha(
            g_nx,
            g_ny,
            g_nz,
            g_h,
            g_eta,
            g_dt,
            g_sigma,
            g_vertical,
            g_theta,
            g_cells,
            g_faces,
            g_color,
            g_normal,
            g_curvature,
            g_field,
            i,
        )
        for b in cutlass.range_constexpr(3):
            total += _alpha(
                g_nx,
                g_ny,
                g_nz,
                g_h,
                g_eta,
                g_dt,
                g_sigma,
                g_vertical,
                g_theta,
                g_cells,
                g_faces,
                g_color,
                g_normal,
                g_curvature,
                g_field,
                _neighbor(
                    g_nx,
                    g_ny,
                    g_nz,
                    g_h,
                    g_eta,
                    g_dt,
                    g_sigma,
                    g_vertical,
                    g_theta,
                    g_cells,
                    g_faces,
                    g_color,
                    g_normal,
                    g_curvature,
                    g_field,
                    i,
                    b,
                    1,
                ),
            ) + _alpha(
                g_nx,
                g_ny,
                g_nz,
                g_h,
                g_eta,
                g_dt,
                g_sigma,
                g_vertical,
                g_theta,
                g_cells,
                g_faces,
                g_color,
                g_normal,
                g_curvature,
                g_field,
                _neighbor(
                    g_nx,
                    g_ny,
                    g_nz,
                    g_h,
                    g_eta,
                    g_dt,
                    g_sigma,
                    g_vertical,
                    g_theta,
                    g_cells,
                    g_faces,
                    g_color,
                    g_normal,
                    g_curvature,
                    g_field,
                    i,
                    b,
                    -1,
                ),
            )
        g_color.store(total / 12.0, i)


@common_kernel
@cute.jit
def phase_curvature(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_sigma: Float32,
    g_vertical: Int32,
    g_theta: Float32,
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_color: GMemReadWrite[F32],
    g_normal: GMemRead[F32],
    g_curvature: GMemReadWrite[F32],
    g_field: GMemRead[F32],
    i: int | Integer,
) -> None:
    if inside(g_nx, g_ny, g_nz, i):
        div = cutlass.Float32(0)
        for b in cutlass.range_constexpr(3):
            hi, lo = (
                _neighbor(
                    g_nx,
                    g_ny,
                    g_nz,
                    g_h,
                    g_eta,
                    g_dt,
                    g_sigma,
                    g_vertical,
                    g_theta,
                    g_cells,
                    g_faces,
                    g_color,
                    g_normal,
                    g_curvature,
                    g_field,
                    i,
                    b,
                    1,
                ),
                _neighbor(
                    g_nx,
                    g_ny,
                    g_nz,
                    g_h,
                    g_eta,
                    g_dt,
                    g_sigma,
                    g_vertical,
                    g_theta,
                    g_cells,
                    g_faces,
                    g_color,
                    g_normal,
                    g_curvature,
                    g_field,
                    i,
                    b,
                    -1,
                ),
            )
            div += (g_normal.load(3 * hi + b) - g_normal.load(3 * lo + b)) / (
                1.0 + cutlass.Float32(hi != i and lo != i)
            )
        g_curvature.store(div / g_h, i)


@common_kernel
@cute.jit
def tension(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_sigma: Float32,
    g_vertical: Int32,
    g_theta: Float32,
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_color: GMemReadWrite[F32],
    g_normal: GMemRead[F32],
    g_curvature: GMemReadWrite[F32],
    g_field: GMemRead[F32],
    i: int | Integer,
) -> None:
    if inside(g_nx, g_ny, g_nz, i):
        for a in cutlass.range_constexpr(3):
            f = 27 * i + 9 * a
            j = i - (1, g_nx, g_nx * g_ny)[a]
            if g_faces.load(f + 4) != 0 and (
                g_cells.load(6 * i) != 0 or g_cells.load(6 * j) != 0
            ):
                k = 0.5 * (g_curvature.load(i) + g_curvature.load(j))
                if g_vertical != 0:
                    lane_active = (
                        g_field.load(4 * i + 2) != 0 or g_field.load(4 * j + 2) != 0
                    )
                    if lane_active:
                        q = j if g_field.load(4 * j + 2) != 0 else i
                        total = cutlass.Float32(0)
                        mix = (
                            1.0
                            if g_field.load(4 * i + 3) > 0
                            or g_field.load(4 * j + 3) > 0
                            else 0.0
                        )
                        for b in cutlass.range_constexpr(2):
                            for sign in cutlass.range_constexpr(-1, 2, 2):
                                u = _neighbor(
                                    g_nx,
                                    g_ny,
                                    g_nz,
                                    g_h,
                                    g_eta,
                                    g_dt,
                                    g_sigma,
                                    g_vertical,
                                    g_theta,
                                    g_cells,
                                    g_faces,
                                    g_color,
                                    g_normal,
                                    g_curvature,
                                    g_field,
                                    q,
                                    b,
                                    sign,
                                )
                                slope = cutlass.Float32(0)
                                if g_field.load(4 * u + 2) != 0:
                                    slope = (
                                        g_field.load(4 * q + 3)
                                        - g_field.load(4 * u + 3)
                                    ) / g_h
                                total += (
                                    slope * cute.math.rsqrt(1.0 + slope * slope) / g_h
                                )
                                if (
                                    g_theta > 0
                                    and g_field.load(4 * u) == 0
                                    and (g_faces.load(27 * q + 22) == 0)
                                ):
                                    mix = 0.0
                        k = k + (total - k) * mix
                g_faces.store(
                    g_faces.load(f + 3)
                    + g_dt
                    * g_sigma
                    * 0.001
                    * k
                    * g_faces.load(f + 4)
                    * (
                        _alpha(
                            g_nx,
                            g_ny,
                            g_nz,
                            g_h,
                            g_eta,
                            g_dt,
                            g_sigma,
                            g_vertical,
                            g_theta,
                            g_cells,
                            g_faces,
                            g_color,
                            g_normal,
                            g_curvature,
                            g_field,
                            i,
                        )
                        - _alpha(
                            g_nx,
                            g_ny,
                            g_nz,
                            g_h,
                            g_eta,
                            g_dt,
                            g_sigma,
                            g_vertical,
                            g_theta,
                            g_cells,
                            g_faces,
                            g_color,
                            g_normal,
                            g_curvature,
                            g_field,
                            j,
                        )
                    )
                    / g_h,
                    f + 3,
                )


@aot_kernel("solver_stflip_transport_phase")
@variants(PhaseSpec("smooth_phase"), PhaseSpec("curvature"), PhaseSpec("tension"))
class PhaseKernel(CuteKernel[PhaseSpec]):
    @classmethod
    def default_spec(cls) -> PhaseSpec:
        return PhaseSpec("smooth_phase")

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
                SymbolicTensorSpec(
                    "faces", "float32", (SymDim("faces0"),), 4, "readwrite"
                ),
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
                SymbolicTensorSpec(
                    "color", "float32", (SymDim("color0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "curvature", "float32", (SymDim("curvature0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("tiles", "int32", (SymDim("tiles0"),), 4, "read"),
                SymbolicTensorSpec(
                    "ledger", "float32", (SymDim("ledger0"),), 4, "read"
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
        faces_view: GMemReadWrite[F32] = GMemReadWrite(faces, alignment_bytes=4)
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
        color_view: GMemReadWrite[F32] = GMemReadWrite(color, alignment_bytes=4)
        curvature_view: GMemReadWrite[F32] = GMemReadWrite(curvature, alignment_bytes=4)
        tiles_view: GMemRead[I32] = GMemRead(tiles, alignment_bytes=4)
        ledger_view: GMemRead[F32] = GMemRead(ledger, alignment_bytes=4)
        moments_view: GMemRead[F32] = GMemRead(moments, alignment_bytes=4)
        field_view: GMemRead[F32] = GMemRead(field, alignment_bytes=4)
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
        faces: GMemReadWrite[F32],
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
        color: GMemReadWrite[F32],
        curvature: GMemReadWrite[F32],
        tiles: GMemRead[I32],
        ledger: GMemRead[F32],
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
    ) -> None:
        op = cutlass.const_expr(self.spec.stage)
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
                if cutlass.const_expr(op == "smooth_phase"):
                    smooth_phase(
                        nx,
                        ny,
                        nz,
                        h,
                        eta,
                        dt,
                        sigma,
                        vertical,
                        theta,
                        cells,
                        faces,
                        color,
                        normal,
                        curvature,
                        field,
                        i,
                    )
                elif cutlass.const_expr(op == "curvature"):
                    phase_curvature(
                        nx,
                        ny,
                        nz,
                        h,
                        eta,
                        dt,
                        sigma,
                        vertical,
                        theta,
                        cells,
                        faces,
                        color,
                        normal,
                        curvature,
                        field,
                        i,
                    )
                else:
                    tension(
                        nx,
                        ny,
                        nz,
                        h,
                        eta,
                        dt,
                        sigma,
                        vertical,
                        theta,
                        cells,
                        faces,
                        color,
                        normal,
                        curvature,
                        field,
                        i,
                    )
