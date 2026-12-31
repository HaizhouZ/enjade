"""Tangential projection and conservative displacement coverage."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike, IndexLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cross, dot
from enjade.backend.math.spec import RealLike
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.interactions.contact.point_normal_dat.common import greater
from enjade.interactions.contact.point_normal_dat.components import HeadExchange
from enjade.interactions.contact.point_normal_dat.spec import PointDatSpec


@aot_kernel("point_normal_dat_project")
class ProjectKernel(CuteKernel[PointDatSpec]):
    @classmethod
    def default_spec(cls) -> PointDatSpec:
        return PointDatSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="project",
            tensors=(
                SymbolicTensorSpec(
                    "header",
                    "int32",
                    (SymDim("header0"), SymDim("header1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "geometry",
                    "float32",
                    (SymDim("geometry0"), SymDim("geometry1"), SymDim("geometry2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "table",
                    "float32",
                    (SymDim("table0"), SymDim("table1"), SymDim("table2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "heads",
                    "int32",
                    (SymDim("heads0"), SymDim("heads1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "links",
                    "int32",
                    (SymDim("links0"), SymDim("links1"), SymDim("links2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "delta",
                    "float32",
                    (SymDim("delta0"), SymDim("delta1"), SymDim("delta2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factors",
                    "float32",
                    (SymDim("factors0"), SymDim("factors1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "caps",
                    "float32",
                    (SymDim("caps0"), SymDim("caps1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, worlds: int = 1) -> LaunchConfig:
        assert n > 0 and worlds > 0
        return LaunchConfig(grid=((n + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        header: CuteTensorLike,
        geometry: CuteTensorLike,
        table: CuteTensorLike,
        heads: Addressable,
        links: CuteTensorLike,
        delta: CuteTensorLike,
        factors: CuteTensorLike,
        caps: CuteTensorLike,
        status: Addressable,
        tolerance: RealLike,
        stream: CuteStreamLike,
    ) -> None:
        header_view: GMemRead[I32] = GMemRead(header, alignment_bytes=4)
        geometry_view: GMemRead[F32] = GMemRead(geometry, alignment_bytes=4)
        table_view: GMemRead[F32] = GMemRead(table, alignment_bytes=4)
        heads_view: GMemReadWrite[I32] = GMemReadWrite(heads, alignment_bytes=4)
        head_exchange = HeadExchange(self.spec, heads.iterator, heads.stride[0])
        links_view: GMemReadWrite[I32] = GMemReadWrite(links, alignment_bytes=4)
        delta_view: GMemReadWrite[F32] = GMemReadWrite(delta, alignment_bytes=4)
        factors_view: GMemReadWrite[F32] = GMemReadWrite(factors, alignment_bytes=4)
        caps_view: GMemRead[F32] = GMemRead(caps, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        status_stride = status.stride[0]
        worlds = cute.size(heads, mode=[0])
        points = (cute.ceil_div(cute.size(heads, mode=[1]), 128), worlds, 1)
        pairs = (
            min(128, max(1, cute.ceil_div(cute.size(links, mode=[1]), 128))),
            worlds,
            1,
        )
        self._clear(heads_view, cute.size(heads, mode=[1])).launch(
            grid=points, block=(128, 1, 1), stream=stream
        )
        self._incidence(
            header_view,
            heads_view,
            links_view,
            factors_view,
            caps_view,
            status_view,
            status_stride,
            head_exchange,
            cute.size(links, mode=[1]),
            cute.size(heads, mode=[1]),
        ).launch(grid=pairs, block=(128, 1, 1), stream=stream)
        self.kernel(
            header_view,
            geometry_view,
            table_view,
            heads_view,
            links_view,
            delta_view,
            factors_view,
            caps_view,
            status_view,
            tolerance,
            status_stride,
            cute.size(delta, mode=[1]),
            cute.size(table, mode=[1]),
        ).launch(grid=points, block=(128, 1, 1), stream=stream)

    @cute.kernel
    def _clear(self, heads: GMemReadWrite[I32], heads_extent1: Int32) -> None:
        block, w = cute.arch.block_idx()[:2]
        v = block * 128 + cute.arch.thread_idx()[0]
        if v < heads_extent1:
            heads.store(-1, (w, v))

    @cute.kernel
    def _incidence(
        self,
        header: GMemRead[I32],
        heads: GMemReadWrite[I32],
        links: GMemReadWrite[I32],
        factors: GMemReadWrite[F32],
        caps: GMemRead[F32],
        status: GMemWrite[I32],
        status_stride: IndexLike,
        head_exchange: HeadExchange,
        links_extent1: Int32,
        heads_extent1: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[:2]
        lane = cute.arch.thread_idx()[0]
        count = header.load((w, Field.candidate_count))
        capacity = links_extent1
        if block == 0 and lane == 0 and (count < 0 or count > capacity):
            status.store(cutlass.Int32(32), w * status_stride + 2)
        for pair in cutlass.range(
            block * 128 + lane, min(count, capacity), cute.arch.grid_dim()[0] * 128
        ):
            for h in cutlass.range_constexpr(4):
                v = header.load(
                    (w, header.load((w, Field.dat_candidates)) + 5 * pair + 1 + h)
                )
                if v >= 0 and v < heads_extent1:
                    min_active = min(factors.load((w, v)), caps.load((w, v))) < 1
                    if min_active:
                        links.store(
                            head_exchange.exchange(w, v, cutlass.Int32(4 * pair + h)),
                            (w, pair, h),
                        )

    @cute.kernel
    def kernel(
        self,
        header: GMemRead[I32],
        geometry: GMemRead[F32],
        table: GMemRead[F32],
        heads: GMemReadWrite[I32],
        links: GMemReadWrite[I32],
        delta: GMemReadWrite[F32],
        factors: GMemReadWrite[F32],
        caps: GMemRead[F32],
        status: GMemWrite[I32],
        tolerance: RealLike,
        status_stride: IndexLike,
        delta_extent1: Int32,
        table_extent1: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[:2]
        v = block * 128 + cute.arch.thread_idx()[0]
        if v < delta_extent1:
            alpha = min(factors.load((w, v)), caps.load((w, v)))
            factors.store(alpha, (w, v))
            if not cute.math.isfinite(alpha) or alpha < 0 or alpha > 1:
                status.store(cutlass.Int32(32), w * status_stride + 2)
            elif alpha < 1:
                seed, tangent, normal, direction, d, extra = local_arrays(
                    6, (3,), cutlass.Float32
                )
                for k in cutlass.range_constexpr(3):
                    seed[k], tangent[k], extra[k] = (0.0, 0.0, 0.0)
                    d[k] = delta.load((w, v, k))
                mask = header.load((w, Field.collision_vertex_mask))
                planes = table_extent1
                if mask != 0:
                    header_active = header.load((w, mask + v)) == 0
                    if header_active:
                        planes = 0
                rank = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                best = cutlass.Float32(0)
                for phase in cutlass.range_constexpr(3):
                    link = heads.load((w, v))
                    plane = cutlass.Int32(0)
                    while link >= 0 or plane < planes:
                        if link >= 0:
                            pair, h = (link // 4, link % 4)
                            for k in cutlass.range_constexpr(3):
                                normal[k] = geometry.load((w, pair, k))
                            link = links.load((w, pair, h))
                        else:
                            for k in cutlass.range_constexpr(3):
                                normal[k] = table.load((w, plane, k))
                            plane += 1
                        length2 = dot(normal, normal)
                        if length2 <= 0 or not cute.math.isfinite(length2):
                            valid = False
                        else:
                            length = cute.math.sqrt(length2)
                            for k in cutlass.range_constexpr(3):
                                normal[k] /= length
                            if cutlass.const_expr(phase == 0):
                                if rank == 0 or greater(normal, seed):
                                    for k in cutlass.range_constexpr(3):
                                        seed[k] = normal[k]
                                    rank = 1
                            elif cutlass.const_expr(phase == 1):
                                cross(seed, normal, direction)
                                score = dot(direction, direction)
                                if score > best or (
                                    score == best and greater(direction, tangent)
                                ):
                                    best = score
                                    for k in cutlass.range_constexpr(3):
                                        tangent[k] = direction[k]
                            else:
                                if (
                                    rank == 2
                                    and abs(dot(normal, tangent)) > 8 * 1.1920929e-07
                                ):
                                    rank = 3
                                if abs(dot(normal, extra)) * length > tolerance * 0.5:
                                    rank = 3
                    if cutlass.const_expr(phase == 1):
                        if best > (8 * 1.1920929e-07) ** 2:
                            rank = 2
                            for k in cutlass.range_constexpr(3):
                                tangent[k] /= cute.math.sqrt(best)
                        component = dot(d, seed) if rank == 1 else dot(d, tangent)
                        for k in cutlass.range_constexpr(3):
                            free = d[k]
                            if rank == 1:
                                free -= component * seed[k]
                            elif rank == 2:
                                free = component * tangent[k]
                            extra[k] = (1.0 - alpha) * free
                if not valid:
                    status.store(cutlass.Int32(32), w * status_stride + 2)
                elif rank < 3:
                    for k in cutlass.range_constexpr(3):
                        delta.store(
                            d[k] if rank == 0 else cute.math.fma(alpha, d[k], extra[k]),
                            (w, v, k),
                        )
                    factors.store(1.0, (w, v))


@aot_kernel("point_normal_dat_coverage")
class CoverageKernel(CuteKernel[PointDatSpec]):
    @classmethod
    def default_spec(cls) -> PointDatSpec:
        return PointDatSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="coverage",
            tensors=(
                SymbolicTensorSpec(
                    "delta",
                    "float32",
                    (SymDim("delta0"), SymDim("delta1"), SymDim("delta2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bounds",
                    "float32",
                    (SymDim("bounds0"), SymDim("bounds1"), SymDim("bounds2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, worlds: int = 1) -> LaunchConfig:
        assert n > 0 and worlds > 0
        return LaunchConfig(grid=((n + 127) // 128, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        delta: CuteTensorLike,
        bounds: CuteTensorLike,
        ns: Int32,
        stream: CuteStreamLike,
    ) -> None:
        delta_view: GMemRead[F32] = GMemRead(delta, alignment_bytes=4)
        bounds_view: GMemWrite[F32] = GMemWrite(bounds, alignment_bytes=4)
        self.kernel(delta_view, bounds_view, ns).launch(
            grid=(cute.ceil_div(ns, 128), cute.size(delta, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, delta: GMemRead[F32], bounds: GMemWrite[F32], ns: Int32) -> None:
        block, w = cute.arch.block_idx()[:2]
        v = block * 128 + cute.arch.thread_idx()[0]
        if v < ns:
            norm2 = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                norm2 = cute.math.fma(
                    delta.load((w, v, k)),
                    delta.load((w, v, k)),
                    norm2,
                    rounding=cute.math.RoundingMode.UP,
                )
            radius = cute.math.sqrt(norm2, rounding=cute.math.RoundingMode.UP)
            bounds.store(8.0 * radius, (w, v, 3))
            bounds.store(radius, (w, v, 4))
