"""Fluid column heights and hydrostatic face correction."""

from cutlass.cute import Boolean, Float32, Int32, Integer, TensorSSA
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

from enjade.backend.math.common import dot
from enjade.core.operators._stflip_math.common import cross, vec
from enjade.domains.fluid.transport_height.spec import HeightSpec


@common_kernel
@cute.jit
def inside(nx: Int32, ny: Int32, nz: Int32, i: int | Integer) -> bool | Boolean:
    x, y, z = i % nx, i // nx % ny, i // (nx * ny)
    return x > 0 and x < nx - 1 and y > 0 and y < ny - 1 and z > 0 and z < nz - 1


@common_kernel
@cute.jit
def index3(
    nx: Int32, ny: Int32, x: int | Integer, y: int | Integer, z: int | Integer
) -> int | Integer:
    return x + nx * (y + ny * z)


@common_kernel
@cute.jit
def center3(nx: Int32, ny: Int32, h: Float32, i: int | Integer) -> TensorSSA:
    return (
        vec(
            cutlass.Float32(i % nx) - 0.5,
            cutlass.Float32(i // nx % ny) - 0.5,
            cutlass.Float32(i // (nx * ny)) - 0.5,
        )
        * h
    )


@common_kernel
@cute.jit
def read_f3(x: GMemRead[F32], i: int | Integer) -> TensorSSA:
    return vec(x.load(3 * i), x.load(3 * i + 1), x.load(3 * i + 2))


@common_kernel
@cute.jit
def read_rw3(x: GMemReadWrite[F32], i: int | Integer) -> TensorSSA:
    return vec(x.load(3 * i), x.load(3 * i + 1), x.load(3 * i + 2))


@common_kernel
@cute.jit
def read_i3(x: GMemRead[I32], i: int | Integer) -> TensorSSA:
    return vec(x.load(3 * i), x.load(3 * i + 1), x.load(3 * i + 2), cutlass.Int32)


@common_kernel
@cute.jit
def face_normal(prev: GMemRead[F32], t: TensorSSA) -> TensorSSA:
    a = read_f3(prev, t[0])
    return cross(read_f3(prev, t[1]) - a, read_f3(prev, t[2]) - a)


@common_kernel
@cute.jit
def interp3(x: GMemRead[F32], t: TensorSSA, b: TensorSSA) -> TensorSSA:
    return read_f3(x, t[0]) * b[0] + read_f3(x, t[1]) * b[1] + read_f3(x, t[2]) * b[2]


@common_kernel
@cute.jit
def columns(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_gz: Float32,
    g_field: GMemReadWrite[F32],
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemRead[I32],
    g_tri: GMemRead[I32],
    g_prev: GMemRead[F32],
    g_moments: GMemRead[F32],
    i: int | Integer,
) -> None:
    dz = g_nx * g_ny
    bottom = 27 * i + 18
    if (
        inside(g_nx, g_ny, g_nz, i)
        and g_cells.load(6 * i) > 0
        and (g_faces.load(bottom + 4) <= 0)
    ):
        bed = cutlass.Float32(0)
        bary = read_rw3(g_faces, 9 * i + 8)
        valid = i < 2 * dz
        if g_face_ids.load(bottom + 5) >= 0 and g_nt != 0 and (dot(bary, bary) > 0):
            t = read_i3(g_tri, g_face_ids.load(bottom + 5))
            normal = face_normal(g_prev, t)
            valid = normal[2] * normal[2] >= 0.999 * dot(normal, normal)
            bed = interp3(g_prev, t, bary)[2]
        k = i
        top, weight = (cutlass.Float32(0), cutlass.Float32(0))
        projected = cutlass.Boolean(False)
        running = valid
        while running and k + dz < g_nx * g_ny * g_nz:
            mass = g_cells.load(6 * k)
            if mass == 0 and k > i:
                running = False
            else:
                projected = projected or mass >= 0.5 * g_eta
                top += g_moments.load(k) + (center3(g_nx, g_ny, g_h, k)[2] - bed) * mass
                weight += mass
                k += dz
                if g_faces.load(27 * k + 22) == 0:
                    running = False
                    valid = False
        top = bed + 2.0 * top / max(weight, 1e-08)
        if valid and top > bed:
            for j in cutlass.range(i, k + 1, dz):
                g_field.store(top, 4 * j)
                g_field.store(bed, 4 * j + 1)
                g_field.store(weight if projected else 0.0, 4 * j + 2)
                g_field.store(0.0, 4 * j + 3)


@common_kernel
@cute.jit
def surface_height(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_gz: Float32,
    g_field: GMemReadWrite[F32],
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemRead[I32],
    g_tri: GMemRead[I32],
    g_prev: GMemRead[F32],
    g_moments: GMemRead[F32],
    i: int | Integer,
) -> None:
    height = g_field.load(4 * i)
    if inside(g_nx, g_ny, g_nz, i) and height != 0:
        total, w = (cutlass.Float32(0), cutlass.Float32(0))
        for a in cutlass.range(-2, 3):
            for b in cutlass.range(-2, 3):
                j = i + index3(g_nx, g_ny, a, b, 0)
                if j >= 0 and j < g_nx * g_ny * g_nz and inside(g_nx, g_ny, g_nz, j):
                    abs_active = (
                        abs(j % g_nx - i % g_nx) <= 2
                        and abs(j // g_nx % g_ny - i // g_nx % g_ny) <= 2
                    )
                    if abs_active:
                        abs_active = (
                            g_field.load(4 * j) > 0
                            and abs(g_field.load(4 * j + 1) - g_field.load(4 * i + 1))
                            < 0.5 * g_h
                        )
                        if abs_active:
                            wt = (3 - abs(a)) * (3 - abs(b)) * g_field.load(4 * j + 2)
                            total += (g_field.load(4 * j) - height) * wt
                            w += wt
        g_field.store(height + total / w if w > 0 else 0.0, 4 * i + 3)


@common_kernel
@cute.jit
def hydrostatic(
    g_nx: Int32,
    g_ny: Int32,
    g_nz: Int32,
    g_nt: Int32,
    g_h: Float32,
    g_eta: Float32,
    g_dt: Float32,
    g_gz: Float32,
    g_field: GMemReadWrite[F32],
    g_cells: GMemRead[F32],
    g_faces: GMemReadWrite[F32],
    g_face_ids: GMemRead[I32],
    g_tri: GMemRead[I32],
    g_prev: GMemRead[F32],
    g_moments: GMemRead[F32],
    i: int | Integer,
) -> None:
    if inside(g_nx, g_ny, g_nz, i):
        upper_level = g_field.load(4 * i + 3)
        for a in cutlass.range_constexpr(3):
            f = 27 * i + 9 * a
            if g_faces.load(f + 4) != 0:
                j = i - (1, g_nx, g_nx * g_ny)[a]
                lower_level = g_field.load(4 * j + 3)
                if lower_level > 0 or upper_level > 0:
                    lower = g_cells.load(6 * j) >= 0.5 * g_eta
                    upper = g_cells.load(6 * i) >= 0.5 * g_eta
                    dist, correction = (cutlass.Float32(1), cutlass.Float32(0))
                    if cutlass.const_expr(a == 2):
                        if lower and (not upper):
                            level = lower_level if lower_level != 0 else upper_level
                            dz = (level - center3(g_nx, g_ny, g_h, j)[2]) / g_h
                            dist = min(1.5, max(0.5, dz))
                            correction = min(0.5, max(-1.0, dz / dist - 1.0))
                        elif not lower:
                            z = center3(g_nx, g_ny, g_h, i)[2] - 0.5 * g_h
                            if z <= max(upper_level, lower_level) + g_h:
                                correction = -1.0
                    elif lower != upper:
                        air = upper_level if lower else lower_level
                        if air != 0:
                            height = (air - center3(g_nx, g_ny, g_h, i)[2]) / g_h
                            correction = (1.0 if lower else -1.0) * max(
                                -0.5, min(1.5, height)
                            )
                    g_faces.store(g_faces.load(f + 3) + g_dt * g_gz * correction, f + 3)
                    g_faces.store(
                        g_faces.load(f + 4) + (1.0 / dist - g_faces.load(f + 4)), f + 4
                    )


@aot_kernel("solver_stflip_transport_height")
@variants(
    HeightSpec("columns"), HeightSpec("surface_height"), HeightSpec("hydrostatic")
)
class HeightKernel(CuteKernel[HeightSpec]):
    @classmethod
    def default_spec(cls) -> HeightSpec:
        return HeightSpec("columns")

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
                SymbolicTensorSpec("color", "float32", (SymDim("color0"),), 4, "read"),
                SymbolicTensorSpec(
                    "curvature", "float32", (SymDim("curvature0"),), 4, "read"
                ),
                SymbolicTensorSpec("tiles", "int32", (SymDim("tiles0"),), 4, "read"),
                SymbolicTensorSpec(
                    "ledger", "float32", (SymDim("ledger0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "moments", "float32", (SymDim("moments0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "field", "float32", (SymDim("field0"),), 4, "readwrite"
                ),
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
        color_view: GMemRead[F32] = GMemRead(color, alignment_bytes=4)
        curvature_view: GMemRead[F32] = GMemRead(curvature, alignment_bytes=4)
        tiles_view: GMemRead[I32] = GMemRead(tiles, alignment_bytes=4)
        ledger_view: GMemRead[F32] = GMemRead(ledger, alignment_bytes=4)
        moments_view: GMemRead[F32] = GMemRead(moments, alignment_bytes=4)
        field_view: GMemReadWrite[F32] = GMemReadWrite(field, alignment_bytes=4)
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
        color: GMemRead[F32],
        curvature: GMemRead[F32],
        tiles: GMemRead[I32],
        ledger: GMemRead[F32],
        moments: GMemRead[F32],
        field: GMemReadWrite[F32],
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
                if cutlass.const_expr(op == "columns"):
                    columns(
                        nx,
                        ny,
                        nz,
                        nt,
                        h,
                        eta,
                        dt,
                        gz,
                        field,
                        cells,
                        faces,
                        face_ids,
                        tri,
                        prev,
                        moments,
                        i,
                    )
                elif cutlass.const_expr(op == "surface_height"):
                    surface_height(
                        nx,
                        ny,
                        nz,
                        nt,
                        h,
                        eta,
                        dt,
                        gz,
                        field,
                        cells,
                        faces,
                        face_ids,
                        tri,
                        prev,
                        moments,
                        i,
                    )
                else:
                    hydrostatic(
                        nx,
                        ny,
                        nz,
                        nt,
                        h,
                        eta,
                        dt,
                        gz,
                        field,
                        cells,
                        faces,
                        face_ids,
                        tri,
                        prev,
                        moments,
                        i,
                    )
