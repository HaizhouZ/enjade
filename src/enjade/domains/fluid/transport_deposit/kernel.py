"""Staggered particle deposition with thin-wall visibility."""

from cutlass.cute import Boolean, Float32, Int32, Integer, TensorSSA
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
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
from enjade.core.operators._stflip_math.common import hit, poly, unit, vec, weight
from enjade.domains.fluid.transport_deposit.components import FloatAdd
from enjade.domains.fluid.transport_deposit.spec import DepositSpec


@common_kernel
@cute.jit
def vector(data: GMemRead[F32], i: int | Integer) -> TensorSSA:
    return vec(data.load(3 * i), data.load(3 * i + 1), data.load(3 * i + 2))


@common_kernel
@cute.jit
def triangle(data: GMemRead[I32], i: int | Integer) -> TensorSSA:
    return vec(
        data.load(3 * i), data.load(3 * i + 1), data.load(3 * i + 2), cutlass.Int32
    )


@common_kernel
@cute.jit
def center(i: int | Integer, nx: Int32, ny: Int32, h: Float32) -> TensorSSA:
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
def occluded(
    p: TensorSSA,
    q: TensorSSA,
    nx: Int32,
    ny: Int32,
    nz: Int32,
    h: Float32,
    head: GMemRead[I32],
    links: GMemRead[I32],
    tri: GMemRead[I32],
    prev: GMemRead[F32],
) -> bool | Boolean:
    point = (p + q) * 0.5
    x = min(nx - 1, max(0, cutlass.Int32(cute.math.floor(point[0] / h)) + 1))
    y = min(ny - 1, max(0, cutlass.Int32(cute.math.floor(point[1] / h)) + 1))
    z = min(nz - 1, max(0, cutlass.Int32(cute.math.floor(point[2] / h)) + 1))
    link = head.load(x + nx * (y + ny * z))
    blocked = cutlass.Boolean(False)
    while link >= 0 and not blocked:
        face = triangle(tri, links.load(2 * link))
        blocked, _, _ = hit(
            p, q, vector(prev, face[0]), vector(prev, face[1]), vector(prev, face[2])
        )
        link = links.load(2 * link + 1)
    return blocked


@aot_kernel("solver_stflip_transport_transport_deposit")
class DepositKernel(CuteKernel[DepositSpec]):
    @classmethod
    def default_spec(cls) -> DepositSpec:
        return DepositSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="deposit",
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
                SymbolicTensorSpec(
                    "cells", "float32", (SymDim("cells0"),), 4, "readwrite"
                ),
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
                    "moments", "float32", (SymDim("moments0"),), 4, "readwrite"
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
        faces: Addressable,
        face_ids: CuteTensorLike,
        cells: Addressable,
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
        moments: Addressable,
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
        cells_view: GMemReadWrite[F32] = GMemReadWrite(cells, alignment_bytes=4)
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
        moments_view: GMemReadWrite[F32] = GMemReadWrite(moments, alignment_bytes=4)
        field_view: GMemRead[F32] = GMemRead(field, alignment_bytes=4)
        warm_view: GMemRead[F32] = GMemRead(warm, alignment_bytes=4)
        cached_view: GMemRead[F32] = GMemRead(cached, alignment_bytes=4)
        dirty_view: GMemRead[I32] = GMemRead(dirty, alignment_bytes=4)
        order_view: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
        multiplier_view: GMemRead[F32] = GMemRead(multiplier, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        face_component = FloatAdd(self.spec, faces.iterator)
        cell_component = FloatAdd(self.spec, cells.iterator)
        moment_component = FloatAdd(self.spec, moments.iterator)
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
            face_component,
            cell_component,
            moment_component,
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
        cells: GMemReadWrite[F32],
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
        moments: GMemReadWrite[F32],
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
        face_component: FloatAdd,
        cell_component: FloatAdd,
        moment_component: FloatAdd,
    ) -> None:
        face_add: GMemWrite[F32] = GMemWrite(face_component, alignment_bytes=4)
        cell_add: GMemWrite[F32] = GMemWrite(cell_component, alignment_bytes=4)
        moment_add: GMemWrite[F32] = GMemWrite(moment_component, alignment_bytes=4)
        lane, block = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        tid, threads = block * 128 + lane, workers * 128
        for particle in cutlass.range(tid // 32, n, threads // 32):
            i = order.load(1024 + particle) if sorted_ids != 0 else particle
            a, k0 = lane // 8 % 4, lane % 8
            position = vector(x, i)
            p = position * (1.0 / h) + 0.5 + unit(a) * 0.5
            u, b, c = (
                cutlass.Int32(p[0]) + (k0 & 1),
                cutlass.Int32(p[1]) + ((k0 >> 1) & 1),
                cutlass.Int32(p[2]) + (k0 >> 2),
            )
            j = u + nx * (b + ny * c)
            full = cutlass.Float32(0)
            if u < nx and b < ny and c < nz:
                full = weight(p - vec(u, b, c))
            w = full
            if nt != 0 and balanced != 0:
                if full != 0:
                    center_active = occluded(
                        position,
                        center(j, nx, ny, h) - unit(a) * (0.5 * h),
                        nx,
                        ny,
                        nz,
                        h,
                        head,
                        links,
                        tri,
                        prev,
                    )
                    if center_active:
                        w = 0.0
                total = w
                for level in cutlass.range_constexpr(3):
                    full += cute.arch.shuffle_sync_bfly(full, 4 >> level)
                    total += cute.arch.shuffle_sync_bfly(total, 4 >> level)
                if total > 0:
                    w *= full / total
            if w != 0:
                vol = dp / h
                w *= (35.0 / 16.0) * poly(-lag.load(i) / dt - 0.5) * vol * vol * vol
                if a == 3:
                    cell_add.store(w, 6 * j)
                    if vertical != 0:
                        moment_add.store((position[2] - center(j, nx, ny, h)[2]) * w, j)
                else:
                    offset = 27 * j + 9 * a
                    face_add.store(w, offset)
                    face_add.store(w * v.load(3 * i + a), offset + 1)
