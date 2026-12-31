"""Admission kernels for endpoint rows, folded motion and re-projection."""

from __future__ import annotations

from cutlass.cute import Float64, Int32, Uint64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.spec import Addressable
from enjade.backend.views.common import local_arrays
from enjade.core.geometry.features.common import grid_stride
from enjade.core.geometry.indices.common import joint_tile_slot
from enjade.solver.hybrid_dat.admission.common import (
    column,
    endpoint_before,
    jacobi_joint_bound,
    matrix_lane,
    motion,
    pack_rigid_row,
    propagate_bounds,
    publish_result,
    support_row,
    write_scalar_row,
)
from enjade.solver.hybrid_dat.admission.components import (
    BitUnion,
    BoundMinimum,
    Certificate,
    EndpointScratch,
    GateCounters,
    Publication,
    RowReservation,
    ScatterSum,
)
from enjade.solver.hybrid_dat.admission.spec import (
    ROWS_PER_AXIS,
    ROWS_PER_SHAPE,
    AdmissionSpec,
    SwitchSpec,
)

F = cutlass.Float64


@aot_kernel("hybrid_accept_spatial_motion")
class AcceptSpatialMotionKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="accept_spatial_motion",
            tensors=(
                SymbolicTensorSpec(
                    "unit", "float32", (SymDim("unit_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "caps", "float64", (SymDim("caps_size"),), 8, "read"
                ),
                SymbolicTensorSpec("a", "float32", (SymDim("a_size"),), 4, "read"),
                SymbolicTensorSpec("t", "float32", (SymDim("t_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "modes", "float64", (SymDim("modes_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "delta", "float32", (SymDim("delta_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "soft_delta", "float32", (SymDim("soft_delta_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "factor", "float32", (SymDim("factor_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "pose", "float32", (SymDim("pose_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "scalar_cloth", "int32", (SymDim("scalar_cloth_size"),), 4, "read"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        unit: CuteTensorLike,
        caps: CuteTensorLike,
        a: CuteTensorLike,
        t: CuteTensorLike,
        modes: CuteTensorLike,
        delta: CuteTensorLike,
        ns: Int32,
        nb: Int32,
        status: CuteTensorLike,
        soft_delta: CuteTensorLike,
        factor: CuteTensorLike,
        pose: CuteTensorLike,
        scalar_cloth: CuteTensorLike,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        unit_view: GMemRead[F32] = GMemRead(unit, alignment_bytes=4)
        caps_view: GMemRead[F64] = GMemRead(caps, alignment_bytes=8)
        a_view: GMemRead[F32] = GMemRead(a, alignment_bytes=4)
        t_view: GMemRead[F32] = GMemRead(t, alignment_bytes=4)
        modes_view: GMemRead[F64] = GMemRead(modes, alignment_bytes=8)
        delta_view: GMemRead[F32] = GMemRead(delta, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        soft_delta_view: GMemWrite[F32] = GMemWrite(soft_delta, alignment_bytes=4)
        factor_view: GMemWrite[F32] = GMemWrite(factor, alignment_bytes=4)
        pose_view: GMemWrite[F32] = GMemWrite(pose, alignment_bytes=4)
        scalar_cloth_view: GMemRead[I32] = GMemRead(scalar_cloth, alignment_bytes=4)
        self.kernel(
            unit_view,
            caps_view,
            a_view,
            t_view,
            modes_view,
            delta_view,
            ns,
            nb,
            status_view,
            soft_delta_view,
            factor_view,
            pose_view,
            scalar_cloth_view,
        ).launch(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        unit: GMemRead[F32],
        caps: GMemRead[F64],
        a: GMemRead[F32],
        t: GMemRead[F32],
        modes: GMemRead[F64],
        delta: GMemRead[F32],
        ns: Int32,
        nb: Int32,
        status: GMemRead[I32],
        soft_delta: GMemWrite[F32],
        factor: GMemWrite[F32],
        pose: GMemWrite[F32],
        scalar_cloth: GMemRead[I32],
    ) -> None:
        i = grid_stride()[0]
        if status.load(2) == 0:
            if i < 3 * ns:
                col = i - i % 3 if scalar_cloth.load(i // 3) else i
                soft_delta.store(
                    cutlass.Float32(
                        cutlass.Float64(delta.load(i))
                        * (caps.load(col) * unit.load(col))
                    ),
                    i,
                )
            if i < ns:
                factor.store(1.0, i)
            if i < 12 * nb:
                b, k = (i // 12, i % 12)
                j = 3 * ns + 7 * b
                d = cutlass.Float64(0.0)
                if k < 3:
                    d = (
                        caps.load(j + k)
                        * unit.load(j + k)
                        * (cutlass.Float64(t.load(i)) - a.load(i))
                    )
                else:
                    for m in cutlass.range_constexpr(4):
                        d += (
                            caps.load(j + 3 + m)
                            * unit.load(j + 3 + m)
                            * modes.load(36 * b + 9 * m + 3 * (k % 3) + (k - 3) // 3)
                        )
                pose.store(cutlass.Float32(cutlass.Float64(a.load(i)) + d), i)


@aot_kernel("hybrid_restore_ratios")
class RestoreRatiosKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="restore_ratios",
            tensors=(
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "upper", "float64", (SymDim("upper_size"),), 8, "read"
                ),
                SymbolicTensorSpec("flip", "int32", (SymDim("flip_size"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        x: CuteTensorLike,
        upper: CuteTensorLike,
        flip: CuteTensorLike,
        n: Int32,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        upper_view: GMemRead[F64] = GMemRead(upper, alignment_bytes=8)
        flip_view: GMemRead[I32] = GMemRead(flip, alignment_bytes=4)
        self.kernel(x_view, upper_view, flip_view, n).launch(
            grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self, x: GMemReadWrite[F32], upper: GMemRead[F64], flip: GMemRead[I32], n: Int32
    ) -> None:
        start, step = grid_stride()
        for j in cutlass.range(start, n, step):
            y = (
                cutlass.Float64(cutlass.Float32(upper.load(j))) - x.load(j)
                if flip.load(j)
                else cutlass.Float64(x.load(j))
            )
            x.store(
                cutlass.Float32(
                    min(1.0, max(0.0, y / upper.load(j)))
                    if upper.load(j) > 0.0
                    else cutlass.Float64(0.0)
                ),
                j,
            )


@aot_kernel("hybrid_pack_scalar_rows")
class PackScalarRowsKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pack_scalar_rows",
            tensors=(
                SymbolicTensorSpec(
                    "local", "float32", (SymDim("local_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "budget", "float32", (SymDim("budget_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "count", "int32", (SymDim("count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "owners", "int32", (SymDim("owners_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "values", "float64", (SymDim("values_size"),), 8, "write"
                ),
                SymbolicTensorSpec("rhs", "float64", (SymDim("rhs_size"),), 8, "write"),
                SymbolicTensorSpec("ids", "int32", (SymDim("ids_size"),), 4, "read"),
                SymbolicTensorSpec("keys", "int32", (SymDim("keys_size"),), 4, "read"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        local: CuteTensorLike,
        budget: CuteTensorLike,
        count: CuteTensorLike,
        owners: CuteTensorLike,
        values: CuteTensorLike,
        rhs: CuteTensorLike,
        n: Int32,
        ids: CuteTensorLike,
        keys: CuteTensorLike,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        local_view: GMemRead[F32] = GMemRead(local, alignment_bytes=4)
        budget_view: GMemRead[F32] = GMemRead(budget, alignment_bytes=4)
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        owners_view: GMemWrite[I32] = GMemWrite(owners, alignment_bytes=4)
        values_view: GMemWrite[F64] = GMemWrite(values, alignment_bytes=8)
        rhs_view: GMemWrite[F64] = GMemWrite(rhs, alignment_bytes=8)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        keys_view: GMemRead[I32] = GMemRead(keys, alignment_bytes=4)
        self.kernel(
            local_view,
            budget_view,
            count_view,
            owners_view,
            values_view,
            rhs_view,
            n,
            ids_view,
            keys_view,
        ).launch(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        local: GMemRead[F32],
        budget: GMemRead[F32],
        count: GMemRead[I32],
        owners: GMemWrite[I32],
        values: GMemWrite[F64],
        rhs: GMemWrite[F64],
        n: Int32,
        ids: GMemRead[I32],
        keys: GMemRead[I32],
    ) -> None:
        "Convert normalized rigid pairs or signed endpoint pairs to the unit LP."
        start = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for src in cutlass.range(start, count.load(0), 128 * cute.arch.grid_dim()[0]):
            if n > 0:
                kind, key = (keys.load(2 * src), keys.load(2 * src + 1))
                row = cutlass.Int32(0)
                for i in cutlass.range(count.load(0)):
                    other = keys.load(2 * i)
                    row += cutlass.Int32(
                        other < kind or (other == kind and keys.load(2 * i + 1) < key)
                    )
                pack_rigid_row(local, budget, count, owners, values, rhs, ids, src, row)
            else:
                a, b = (local.load(2 * src), local.load(2 * src + 1))
                magnitude = cutlass.Float64(max(1e-30, max(abs(a), abs(b))))
                write_scalar_row(
                    count,
                    owners,
                    values,
                    rhs,
                    src,
                    cutlass.Float64(budget.load(src)) / magnitude,
                    ids.load(2 * src),
                    ids.load(2 * src + 1),
                    cutlass.Float64(a) / magnitude,
                    cutlass.Float64(b) / magnitude,
                )


@aot_kernel("hybrid_pack_spatial")
class PackSpatialKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pack_spatial",
            tensors=(
                SymbolicTensorSpec("a", "float32", (SymDim("a_size"),), 4, "read"),
                SymbolicTensorSpec("t", "float32", (SymDim("t_size"),), 4, "read"),
                SymbolicTensorSpec("m", "float64", (SymDim("m_size"),), 8, "read"),
                SymbolicTensorSpec(
                    "points", "float64", (SymDim("points_size"),), 8, "read"
                ),
                SymbolicTensorSpec("body", "int32", (SymDim("body_size"),), 4, "read"),
                SymbolicTensorSpec("cols", "int32", (SymDim("cols_size"),), 4, "read"),
                SymbolicTensorSpec("jv", "float64", (SymDim("jv_size"),), 8, "read"),
                SymbolicTensorSpec("jh", "float64", (SymDim("jh_size"),), 8, "read"),
                SymbolicTensorSpec(
                    "owners", "int32", (SymDim("owners_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "vals", "float64", (SymDim("vals_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "bounds", "float64", (SymDim("bounds_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "shapes", "float64", (SymDim("shapes_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "shape_body", "int32", (SymDim("shape_body_size"),), 4, "read"
                ),
                SymbolicTensorSpec("ties", "int32", (SymDim("ties_size"),), 4, "write"),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        a: CuteTensorLike,
        t: CuteTensorLike,
        m: CuteTensorLike,
        points: CuteTensorLike,
        body: CuteTensorLike,
        cols: CuteTensorLike,
        jv: CuteTensorLike,
        jh: CuteTensorLike,
        owners: CuteTensorLike,
        vals: CuteTensorLike,
        bounds: CuteTensorLike,
        nj: Int32,
        nf: Int32,
        n: Int32,
        shapes: CuteTensorLike,
        shape_body: CuteTensorLike,
        nm: Int32,
        ties: Addressable,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        a_view: GMemRead[F32] = GMemRead(a, alignment_bytes=4)
        t_view: GMemRead[F32] = GMemRead(t, alignment_bytes=4)
        m_view: GMemRead[F64] = GMemRead(m, alignment_bytes=8)
        points_view: GMemRead[F64] = GMemRead(points, alignment_bytes=8)
        body_view: GMemRead[I32] = GMemRead(body, alignment_bytes=4)
        cols_view: GMemRead[I32] = GMemRead(cols, alignment_bytes=4)
        jv_view: GMemRead[F64] = GMemRead(jv, alignment_bytes=8)
        jh_view: GMemRead[F64] = GMemRead(jh, alignment_bytes=8)
        owners_view: GMemWrite[I32] = GMemWrite(owners, alignment_bytes=4)
        vals_view: GMemWrite[F64] = GMemWrite(vals, alignment_bytes=8)
        bounds_view: GMemWrite[F64] = GMemWrite(bounds, alignment_bytes=8)
        shapes_view: GMemRead[F64] = GMemRead(shapes, alignment_bytes=8)
        shape_body_view: GMemRead[I32] = GMemRead(shape_body, alignment_bytes=4)
        ties_view: GMemWrite[I32] = GMemWrite(
            BitUnion(self.spec, ties.iterator), alignment_bytes=4
        )
        self.kernel(
            a_view,
            t_view,
            m_view,
            points_view,
            body_view,
            cols_view,
            jv_view,
            jh_view,
            owners_view,
            vals_view,
            bounds_view,
            nj,
            nf,
            n,
            shapes_view,
            shape_body_view,
            nm,
            ties_view,
        ).launch(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        a: GMemRead[F32],
        t: GMemRead[F32],
        m: GMemRead[F64],
        points: GMemRead[F64],
        body: GMemRead[I32],
        cols: GMemRead[I32],
        jv: GMemRead[F64],
        jh: GMemRead[F64],
        owners: GMemWrite[I32],
        vals: GMemWrite[F64],
        bounds: GMemWrite[F64],
        nj: Int32,
        nf: Int32,
        n: Int32,
        shapes: GMemRead[F64],
        shape_body: GMemRead[I32],
        nm: Int32,
        ties: GMemWrite[I32],
    ) -> None:
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < n:
            v = cute.make_rmem_tensor(cute.make_layout((14,)), F)
            for k in cutlass.range_constexpr(14):
                v[k] = F(0)
            h = F(0)
            if i < nj:
                owners.store(cols.load(14 * i), 2 * i)
                owners.store(cols.load(14 * i + 7), 2 * i + 1)
                h = jh.load(i)
                for k in cutlass.range_constexpr(14):
                    v[k] = jv.load(14 * i + k)
            elif i < nj + nm:
                shape_id = (i - nj) // ROWS_PER_SHAPE
                b = shape_body.load(shape_id)
                owners.store(7 * b, 2 * i)
                owners.store(7 * b, 2 * i + 1)
                h, tied = support_row(
                    a.tile((12,), (b,)),
                    t.tile((12,), (b,)),
                    m.tile((36,), (b,)),
                    shapes.tile((7,), (shape_id,)),
                    (i - nj) // ROWS_PER_AXIS % 3,
                    (i - nj) % ROWS_PER_AXIS,
                    v,
                )
                if tied != 0:
                    ties.store(tied, b)
            else:
                floor = i >= nj + nm + nf
                r = (i - nj - nm) // 6
                axis = (i - nj - nm) // 2 % 3
                if floor:
                    r = nf // 6 + i - nj - nm - nf
                    axis = 2
                b = body.load(r)
                owners.store(7 * b, 2 * i)
                owners.store(7 * b, 2 * i + 1)
                p = points.tile((4,), (r,))
                q = a.tile((12,), (b,))
                u = t.tile((12,), (b,))
                modes = m.tile((36,), (b,))
                sign = F(-1 if floor or (i - nj) % 2 == 1 else 1)
                for k in cutlass.range_constexpr(7):
                    v[k] = sign * motion(q, u, modes, p, axis, k, True)
                    h += v[k]
                h = max(F(0), h)
                if floor:
                    gap = F(q.load(2))
                    norm = F(0)
                    total = F(0)
                    for j in cutlass.range_constexpr(3):
                        z = F(q.load(5 + 3 * j))
                        gap += z * p.load(j)
                        norm += z * z
                    norm = cute.math.sqrt(norm)
                    h = max(
                        F(0), F(0.9) * (gap - p.load(3) * norm - F(8e-07)) - F(8e-07)
                    )
                    for k in cutlass.range_constexpr(4):
                        mag = F(0)
                        for j in cutlass.range_constexpr(3):
                            z = modes.load(9 * k + 6 + j)
                            mag += z * z
                        total += cute.math.sqrt(mag)
                    for k in cutlass.range_constexpr(4):
                        mag, dot = (F(0), F(0))
                        for j in cutlass.range_constexpr(3):
                            z = modes.load(9 * k + 6 + j)
                            mag += z * z
                            dot += z * F(q.load(5 + 3 * j))
                        v[3 + k] += (
                            p.load(3)
                            * (dot + F(0.5) * total * cute.math.sqrt(mag))
                            / norm
                        )
            scale, top = (h, F(0))
            for k in cutlass.range_constexpr(14):
                scale = max(scale, abs(v[k]))
                top += max(F(0), v[k])
            bounds.store(h / scale if top > h else F(0), i)
            for k in cutlass.range_constexpr(14):
                vals.store(v[k] / scale if top > h else F(0), k * n + i)


@aot_kernel("hybrid_fold_modes")
class FoldModesKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="fold_modes",
            tensors=(
                SymbolicTensorSpec(
                    "owners", "int32", (SymDim("owners_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "original", "float64", (SymDim("original_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "reduced", "float64", (SymDim("reduced_size"),), 8, "write"
                ),
                SymbolicTensorSpec("ties", "int32", (SymDim("ties_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "cost", "float32", (SymDim("cost_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        owners: CuteTensorLike,
        original: CuteTensorLike,
        reduced: CuteTensorLike,
        ties: CuteTensorLike,
        cost: CuteTensorLike,
        rows: Int32,
        points: Int32,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        owners_view: GMemRead[I32] = GMemRead(owners, alignment_bytes=4)
        original_view: GMemRead[F64] = GMemRead(original, alignment_bytes=8)
        reduced_view: GMemWrite[F64] = GMemWrite(reduced, alignment_bytes=8)
        ties_view: GMemRead[I32] = GMemRead(ties, alignment_bytes=4)
        cost_view: GMemWrite[F32] = GMemWrite(cost, alignment_bytes=4)
        self.kernel(
            owners_view, original_view, reduced_view, ties_view, cost_view, rows, points
        ).launch(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        owners: GMemRead[I32],
        original: GMemRead[F64],
        reduced: GMemWrite[F64],
        ties: GMemRead[I32],
        cost: GMemWrite[F32],
        rows: Int32,
        points: Int32,
    ) -> None:
        "Substitute each tied variable by mode 6 in every incident row."
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < points:
            mask = ties.load(i // 7)
            weight = cutlass.Int32(1)
            if i % 7 == 6:
                weight += cutlass.Int32(cute.arch.popc(cutlass.Uint32(mask)))
            elif mask & 1 << i % 7:
                weight = cutlass.Int32(0)
            cost.store(cutlass.Float32(weight), points + 9 + i)
        if i < 2 * rows:
            row = i % rows
            side = i // rows
            mask = ties.load(owners.load(2 * row + side) // 7)
            total = F(0)
            for k in cutlass.range_constexpr(6):
                pos = (7 * side + k) * rows + row
                value = original.load(pos)
                if mask & 1 << k:
                    total += value
                    value = F(0)
                reduced.store(value, pos)
            last = (7 * side + 6) * rows + row
            reduced.store(original.load(last) + total, last)


@aot_kernel("hybrid_check_modes")
class CheckModesKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="check_modes",
            tensors=(
                SymbolicTensorSpec(
                    "owners", "int32", (SymDim("owners_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "original", "float64", (SymDim("original_size"),), 8, "read"
                ),
                SymbolicTensorSpec("rhs", "float64", (SymDim("rhs_size"),), 8, "read"),
                SymbolicTensorSpec("ties", "int32", (SymDim("ties_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "candidate", "float32", (SymDim("candidate_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "result", "float32", (SymDim("result_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "error", "int32", (SymDim("error_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        owners: CuteTensorLike,
        original: CuteTensorLike,
        rhs: CuteTensorLike,
        ties: CuteTensorLike,
        candidate: CuteTensorLike,
        result: CuteTensorLike,
        rows: Int32,
        points: Int32,
        error: Addressable,
        tolerance: Float64,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        owners_view: GMemRead[I32] = GMemRead(owners, alignment_bytes=4)
        original_view: GMemRead[F64] = GMemRead(original, alignment_bytes=8)
        rhs_view: GMemRead[F64] = GMemRead(rhs, alignment_bytes=8)
        ties_view: GMemRead[I32] = GMemRead(ties, alignment_bytes=4)
        candidate_view: GMemRead[F32] = GMemRead(candidate, alignment_bytes=4)
        result_view: GMemWrite[F32] = GMemWrite(result, alignment_bytes=4)
        error_view: GMemWrite[I32] = GMemWrite(
            BitUnion(self.spec, error.iterator), alignment_bytes=4
        )
        self.kernel(
            owners_view,
            original_view,
            rhs_view,
            ties_view,
            candidate_view,
            result_view,
            rows,
            points,
            error_view,
            tolerance,
        ).launch(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        owners: GMemRead[I32],
        original: GMemRead[F64],
        rhs: GMemRead[F64],
        ties: GMemRead[I32],
        candidate: GMemRead[F32],
        result: GMemWrite[F32],
        rows: Int32,
        points: Int32,
        error: GMemWrite[I32],
        tolerance: Float64,
    ) -> None:
        "Recover the seven scales and certify the original FP64 inequalities."
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if i < points:
            mode = i % 7
            result.store(
                candidate.load(i + 6 - mode)
                if ties.load(i // 7) & 1 << mode
                else candidate.load(i),
                i,
            )
        if i < rows:
            excess = -rhs.load(i)
            for side in cutlass.range_constexpr(2):
                base = owners.load(2 * i + side)
                mask = ties.load(base // 7)
                for k in cutlass.range_constexpr(7):
                    value = (
                        candidate.load(base + 6)
                        if mask & 1 << k
                        else candidate.load(base + k)
                    )
                    excess += original.load((side * 7 + k) * rows + i) * F(value)
            if not excess <= tolerance:
                error.store(cutlass.Int32(32), 2)


@aot_kernel("hybrid_state_gate")
class StateGateKernel(CuteKernel[SwitchSpec]):
    @classmethod
    def default_spec(cls) -> SwitchSpec:
        return SwitchSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="state_gate",
            tensors=(
                SymbolicTensorSpec(
                    "state", "int32", (SymDim("state_size"),), 4, "read"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        state: CuteTensorLike,
        expected: Int32,
        handle: Uint64,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        state_view: GMemRead[I32] = GMemRead(state, alignment_bytes=4)
        self.kernel(state_view, expected, handle).launch(
            grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, state: GMemRead[I32], expected: Int32, handle: Uint64) -> None:
        if cute.arch.thread_idx()[0] == 0:
            set_conditional(handle, cutlass.Uint32(state.load(0) == expected))


@aot_kernel("hybrid_input_gate")
class InputGateKernel(CuteKernel[SwitchSpec]):
    @classmethod
    def default_spec(cls) -> SwitchSpec:
        return SwitchSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="input_gate",
            tensors=(
                SymbolicTensorSpec("live", "int32", (SymDim("live_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "round_", "int32", (SymDim("round__size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        live: CuteTensorLike,
        capacity: Int32,
        status: CuteTensorLike,
        round_: CuteTensorLike,
        handle: Uint64,
        stream: CuteStreamLike,
    ) -> None:
        live_view: GMemRead[I32] = GMemRead(live, alignment_bytes=4)
        status_view: GMemWrite[I32] = GMemWrite(status, alignment_bytes=4)
        round__view: GMemWrite[I32] = GMemWrite(round_, alignment_bytes=4)
        self.kernel(live_view, capacity, status_view, round__view, handle).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        live: GMemRead[I32],
        capacity: Int32,
        status: GMemWrite[I32],
        round_: GMemWrite[I32],
        handle: Uint64,
    ) -> None:
        "Set the graph entry condition."
        enabled = live.load(0) >= 4096 and live.load(0) <= capacity
        status.store(cutlass.Int32(not enabled), 0)
        round_.store(0, 0)
        set_conditional(handle, cutlass.Uint32(enabled))


@aot_kernel("hybrid_next_subset")
class NextSubsetKernel(CuteKernel[SwitchSpec]):
    @classmethod
    def default_spec(cls) -> SwitchSpec:
        return SwitchSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="next_subset",
            tensors=(
                SymbolicTensorSpec(
                    "missing", "int32", (SymDim("missing_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "temp_status", "int32", (SymDim("temp_status_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "count", "int32", (SymDim("count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "round_", "int32", (SymDim("round__size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        missing: CuteTensorLike,
        temp_status: CuteTensorLike,
        status: CuteTensorLike,
        count: CuteTensorLike,
        maximum: Int32,
        round_: CuteTensorLike,
        handle: Uint64,
        stream: CuteStreamLike,
    ) -> None:
        missing_view: GMemRead[I32] = GMemRead(missing, alignment_bytes=4)
        temp_status_view: GMemRead[I32] = GMemRead(temp_status, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        round__view: GMemReadWrite[I32] = GMemReadWrite(round_, alignment_bytes=4)
        self.kernel(
            missing_view,
            temp_status_view,
            status_view,
            count_view,
            maximum,
            round__view,
            handle,
        ).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        missing: GMemRead[I32],
        temp_status: GMemRead[I32],
        status: GMemReadWrite[I32],
        count: GMemRead[I32],
        maximum: Int32,
        round_: GMemReadWrite[I32],
        handle: Uint64,
    ) -> None:
        "Set the next-subset graph condition."
        k = missing.load(0)
        bad = (
            temp_status.load(0) != 0
            or status.load(0) != 0
            or count.load(0) > maximum
            or (k != 0 and (count.load(0) == 0 or round_.load(0) >= 24))
        )
        status.store(cutlass.Int32(bad), 0)
        again = k != 0 and (not bad)
        if again:
            round_.store(round_.load(0) + 1, 0)
        set_conditional(handle, cutlass.Uint32(again))


@aot_kernel("hybrid_fallback_gate")
class FallbackGateKernel(CuteKernel[SwitchSpec]):
    @classmethod
    def default_spec(cls) -> SwitchSpec:
        return SwitchSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="fallback_gate",
            tensors=(
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "round_", "int32", (SymDim("round__size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        status: CuteTensorLike,
        round_: CuteTensorLike,
        stats: Addressable,
        handle: Uint64,
        stream: CuteStreamLike,
    ) -> None:
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        round__view: GMemRead[I32] = GMemRead(round_, alignment_bytes=4)
        stats_view: GMemWrite[I32] = GMemWrite(
            GateCounters(self.spec, stats.iterator), alignment_bytes=4
        )
        self.kernel(status_view, round__view, stats_view, handle).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        status: GMemRead[I32],
        round_: GMemRead[I32],
        stats: GMemWrite[I32],
        handle: Uint64,
    ) -> None:
        "Record fallback state and set its graph condition."
        stats.store(cutlass.Int32(1), 0)
        stats.store(cutlass.Int32(status.load(0) != 0), 1)
        stats.store(round_.load(0), 2)
        set_conditional(handle, cutlass.Uint32(status.load(0) != 0))


@aot_kernel("hybrid_decompose_velocity")
class DecomposeVelocityKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="decompose_velocity",
            tensors=(
                SymbolicTensorSpec("a", "float32", (SymDim("a_size"),), 4, "read"),
                SymbolicTensorSpec("t", "float32", (SymDim("t_size"),), 4, "read"),
                SymbolicTensorSpec(
                    "modes", "float64", (SymDim("modes_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        a: CuteTensorLike,
        t: CuteTensorLike,
        bodies: Int32,
        modes: CuteTensorLike,
        status: Addressable,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        av: GMemRead[F32] = GMemRead(a, alignment_bytes=4)
        tv: GMemRead[F32] = GMemRead(t, alignment_bytes=4)
        mv: GMemWrite[F64] = GMemWrite(modes, alignment_bytes=8)
        sv: GMemWrite[I32] = GMemWrite(
            BitUnion(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(av, tv, bodies, mv, sv).launch(
            grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        a: GMemRead[F32],
        t: GMemRead[F32],
        bodies: Int32,
        modes: GMemWrite[F64],
        status: GMemWrite[I32],
    ) -> None:
        body = grid_stride()[0] // 32
        lane = cute.arch.thread_idx()[0] % 32
        if body < bodies:
            i = lane % 9 // 3
            j = lane % 3
            index = 12 * body + 3 + 3 * j + i
            mid = 0.5 * cutlass.Float64(a.load(index)) + 0.5 * cutlass.Float64(
                t.load(index)
            )
            delta = cutlass.Float64(t.load(index)) - cutlass.Float64(a.load(index))
            u, v = ((i + 1) % 3, (i + 2) % 3)
            k, l = ((j + 1) % 3, (j + 2) % 3)
            cof = matrix_lane(mid, u, k) * matrix_lane(mid, v, l) - matrix_lane(
                mid, u, l
            ) * matrix_lane(mid, v, k)
            det = cutlass.Float64(0.0)
            grad = cutlass.Float64(0.0)
            for h in cutlass.range_constexpr(3):
                det += matrix_lane(mid, 0, h) * matrix_lane(cof, 0, h)
            if det > 1e-12:
                for h in cutlass.range_constexpr(3):
                    grad += matrix_lane(delta, i, h) * matrix_lane(cof, j, h) / det
                residual = delta
                for axis in cutlass.range_constexpr(3):
                    u, v = ((axis + 1) % 3, (axis + 2) % 3)
                    spin = 0.5 * (matrix_lane(grad, v, u) - matrix_lane(grad, u, v))
                    mv, mu = (matrix_lane(mid, v, j), matrix_lane(mid, u, j))
                    entry = spin * (
                        -mv if i == u else mu if i == v else cutlass.Float64(0.0)
                    )
                    if lane < 9:
                        modes.store(entry, 36 * body + 9 * axis + lane)
                    residual -= entry
                if lane < 9:
                    modes.store(residual, 36 * body + 27 + lane)
            elif lane == 0:
                status.store(cutlass.Int32(32), 2)


@aot_kernel("hybrid_predict_face")
class PredictFaceKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="predict_face",
            tensors=(
                SymbolicTensorSpec(
                    "bases", "int32", (SymDim("bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "matrix", "float64", (SymDim("matrix_size"),), 8, "read"
                ),
                SymbolicTensorSpec("rhs", "float64", (SymDim("rhs_size"),), 8, "read"),
                SymbolicTensorSpec(
                    "count", "int32", (SymDim("count_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "upper", "float32", (SymDim("upper_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "cost", "float32", (SymDim("cost_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "degree", "float32", (SymDim("degree_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "grad", "float32", (SymDim("grad_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("x", "float32", (SymDim("x_size"),), 4, "readwrite"),
                SymbolicTensorSpec(
                    "lookahead", "float32", (SymDim("lookahead_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "pattern", "uint32", (SymDim("pattern_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "scale", "float64", (SymDim("scale_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "endpoint", "float64", (SymDim("endpoint_size"),), 8, "write"
                ),
                SymbolicTensorSpec(
                    "inverse_scale",
                    "float32",
                    (SymDim("inverse_scale_size"),),
                    4,
                    "readwrite",
                ),
                SymbolicTensorSpec(
                    "sigma", "float32", (SymDim("sigma_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "dual", "float32", (SymDim("dual_size"),), 4, "readwrite"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(min(workers, 32), 1, 1), block=(self.spec.threads, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        bases: CuteTensorLike,
        matrix: CuteTensorLike,
        rhs: CuteTensorLike,
        count: CuteTensorLike,
        upper: CuteTensorLike,
        cost: CuteTensorLike,
        degree: Addressable,
        grad: Addressable,
        x: CuteTensorLike,
        lookahead: CuteTensorLike,
        pattern: CuteTensorLike,
        scale: CuteTensorLike,
        endpoint: CuteTensorLike,
        inverse_scale: CuteTensorLike,
        sigma: CuteTensorLike,
        dual: CuteTensorLike,
        n: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        bases_view: GMemRead[I32] = GMemRead(bases, alignment_bytes=4)
        matrix_view: GMemRead[F64] = GMemRead(matrix, alignment_bytes=8)
        rhs_view: GMemRead[F64] = GMemRead(rhs, alignment_bytes=8)
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        upper_view: GMemRead[F32] = GMemRead(upper, alignment_bytes=4)
        cost_view: GMemRead[F32] = GMemRead(cost, alignment_bytes=4)
        degree_view: GMemReadWrite[F32] = GMemReadWrite(degree, alignment_bytes=4)
        grad_view: GMemReadWrite[F32] = GMemReadWrite(grad, alignment_bytes=4)
        x_view: GMemReadWrite[F32] = GMemReadWrite(x, alignment_bytes=4)
        lookahead_view: GMemReadWrite[F32] = GMemReadWrite(lookahead, alignment_bytes=4)
        pattern_view: GMemWrite[U32] = GMemWrite(pattern, alignment_bytes=4)
        scale_view: GMemWrite[F64] = GMemWrite(scale, alignment_bytes=8)
        endpoint_view: GMemWrite[F64] = GMemWrite(endpoint, alignment_bytes=8)
        inverse_scale_view: GMemReadWrite[F32] = GMemReadWrite(
            inverse_scale, alignment_bytes=4
        )
        sigma_view: GMemReadWrite[F32] = GMemReadWrite(sigma, alignment_bytes=4)
        dual_view: GMemReadWrite[F32] = GMemReadWrite(dual, alignment_bytes=4)
        degree_scatter = ScatterSum(self.spec, degree.iterator)
        grad_scatter = ScatterSum(self.spec, grad.iterator)
        self.kernel(
            upper_view, x_view, lookahead_view, degree_view, grad_view, n
        ).launch(
            grid=(min(workers, 32), 1, 1),
            block=(self.spec.threads, 1, 1),
            stream=stream,
        )
        self.setup_rows(
            bases_view,
            matrix_view,
            rhs_view,
            count_view,
            upper_view,
            degree_scatter,
            pattern_view,
            scale_view,
            endpoint_view,
            inverse_scale_view,
            sigma_view,
            dual_view,
        ).launch(
            grid=(min(workers, 192), 1, 1),
            block=(self.spec.threads, 1, 1),
            stream=stream,
        )
        for _ in cutlass.range_constexpr(16):
            self.dual_sweep(
                bases_view,
                matrix_view,
                rhs_view,
                count_view,
                inverse_scale_view,
                sigma_view,
                dual_view,
                lookahead_view,
                grad_scatter,
            ).launch(
                grid=(min(workers, 192), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )
            self.primal_sweep(
                upper_view, cost_view, degree_view, grad_view, x_view, lookahead_view, n
            ).launch(
                grid=(min(workers, 32), 1, 1),
                block=(self.spec.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        upper: GMemRead[F32],
        x: GMemReadWrite[F32],
        lookahead: GMemReadWrite[F32],
        degree: GMemReadWrite[F32],
        grad: GMemReadWrite[F32],
        n: Int32,
    ) -> None:
        t, step = grid_stride()
        for j in cutlass.range(t, n, step):
            x.store(upper.load(j), j)
            lookahead.store(upper.load(j), j)
            degree.store(0.0, j)
            grad.store(0.0, j)

    @cute.kernel
    def setup_rows(
        self,
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        count: GMemRead[I32],
        upper: GMemRead[F32],
        degree: ScatterSum,
        pattern: GMemWrite[U32],
        scale: GMemWrite[F64],
        endpoint: GMemWrite[F64],
        inverse_scale: GMemReadWrite[F32],
        sigma: GMemReadWrite[F32],
        dual: GMemReadWrite[F32],
    ) -> None:
        m = count.load(0)
        t, step = grid_stride()
        for i in cutlass.range(t, m, step):
            row_scale = cutlass.Float64(0.0)
            a = local_arrays(1, (14,), cutlass.Float32)[0]
            mask, pos = (cutlass.Uint32(0), cutlass.Uint32(0))
            end = -rhs.load(i)
            for k in cutlass.range_constexpr(14):
                v = matrix.load(k * m + i)
                row_scale = max(row_scale, abs(v))
                a[k] = cutlass.Float32(v)
                if v != 0.0:
                    mask |= cutlass.Uint32(1) << k
                    if v > 0.0:
                        pos |= cutlass.Uint32(1) << k
                    end = cute.math.fma(
                        v, cutlass.Float64(upper.load(column(bases, i, k))), end
                    )
            inv = cutlass.Float32(0.0)
            if row_scale > 1e-30:
                inv = cutlass.Float32(1.0 / row_scale)
            l1 = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(14):
                mag = abs(a[k]) * inv
                if mag > 0.0:
                    l1 += mag
                    degree[column(bases, i, k)] = mag
            pattern.store(mask | pos << 16, i)
            scale.store(row_scale, i)
            endpoint.store(end, i)
            inverse_scale.store(inv, i)
            sigma.store(cutlass.Float32(0.0), i)
            if l1 > 0.0:
                sigma.store(cutlass.Float32(0.99) / l1, i)
            dual.store(0.0, i)

    @cute.kernel
    def dual_sweep(
        self,
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        count: GMemRead[I32],
        inverse_scale: GMemReadWrite[F32],
        sigma: GMemReadWrite[F32],
        dual: GMemReadWrite[F32],
        lookahead: GMemReadWrite[F32],
        grad: ScatterSum,
    ) -> None:
        m = count.load(0)
        t, step = grid_stride()
        for i in cutlass.range(t, m, step):
            inv = inverse_scale.load(i)
            residual = -cutlass.Float32(rhs.load(i)) * inv
            coeff = local_arrays(1, (14,), cutlass.Float32)[0]
            for k in cutlass.range_constexpr(14):
                a = cutlass.Float32(matrix.load(k * m + i)) * inv
                coeff[k] = a
                if a != 0.0:
                    residual = cute.math.fma(
                        a, lookahead.load(column(bases, i, k)), residual
                    )
            y = max(cutlass.Float32(0.0), dual.load(i) + sigma.load(i) * residual)
            dual.store(y, i)
            if y > 0.0:
                for k in cutlass.range_constexpr(14):
                    if coeff[k] != 0.0:
                        grad[column(bases, i, k)] = y * coeff[k]

    @cute.kernel
    def primal_sweep(
        self,
        upper: GMemRead[F32],
        cost: GMemRead[F32],
        degree: GMemReadWrite[F32],
        grad: GMemReadWrite[F32],
        x: GMemReadWrite[F32],
        lookahead: GMemReadWrite[F32],
        n: Int32,
    ) -> None:
        t, step = grid_stride()
        for j in cutlass.range(t, n, step):
            old = x.load(j)
            next_x = min(
                upper.load(j),
                max(
                    cutlass.Float32(0.0),
                    old
                    + cutlass.Float32(0.99)
                    * (cost.load(j) - grad.load(j))
                    / max(degree.load(j), cutlass.Float32(1e-10)),
                ),
            )
            x.store(next_x, j)
            lookahead.store(cutlass.Float32(2.0) * next_x - old, j)
            grad.store(0.0, j)


@aot_kernel("hybrid_tighten_final")
class TightenFinalKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="tighten_final",
            tensors=(
                SymbolicTensorSpec("rows", "int32", (SymDim("row_count"),), 4, "read"),
                SymbolicTensorSpec(
                    "bases", "int32", (SymDim("base_count"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "matrix", "float64", (SymDim("matrix_size"),), 8, "read"
                ),
                SymbolicTensorSpec("rhs", "float64", (SymDim("rhs_size"),), 8, "read"),
                SymbolicTensorSpec(
                    "previous", "float32", (SymDim("previous_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "next_bound", "float32", (SymDim("next_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, blocks: int) -> LaunchConfig:
        assert blocks > 0
        return LaunchConfig(grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1))

    @cute.jit
    def launch(
        self,
        rows: CuteTensorLike,
        bases: CuteTensorLike,
        matrix: CuteTensorLike,
        rhs: CuteTensorLike,
        previous: CuteTensorLike,
        next_bound: Addressable,
        blocks: Int32,
        stream: CuteStreamLike,
    ) -> None:
        rv: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        bv: GMemRead[I32] = GMemRead(bases, alignment_bytes=4)
        mv: GMemRead[F64] = GMemRead(matrix, alignment_bytes=8)
        hv: GMemRead[F64] = GMemRead(rhs, alignment_bytes=8)
        pv: GMemRead[F32] = GMemRead(previous, alignment_bytes=4)
        nv: GMemWrite[U32] = GMemWrite(
            BoundMinimum(
                self.spec, cute.recast_ptr(next_bound.iterator, dtype=cutlass.Uint32)
            ),
            alignment_bytes=4,
        )
        self.kernel(rv, bv, mv, hv, pv, nv).launch(
            grid=(blocks, 1, 1), block=(self.spec.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        rows: GMemRead[I32],
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        rhs: GMemRead[F64],
        previous: GMemRead[F32],
        next_bound: GMemWrite[U32],
    ) -> None:
        propagate_bounds(rows, bases, matrix, rhs, previous, next_bound, None, False)


@aot_kernel("solver_hybrid_dat_local_jacobi_append_scalar")
class AppendScalarKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="append_scalar",
            tensors=(
                SymbolicTensorSpec(
                    "anchor",
                    "float32",
                    (SymDim("anchor_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (SymDim("trial_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "desc",
                    "int32",
                    (SymDim("desc_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "local",
                    "float32",
                    (
                        SymDim("local_d0"),
                        SymDim("local_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scale",
                    "float32",
                    (SymDim("scale_d0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "budget",
                    "float32",
                    (SymDim("budget_d0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "frames",
                    "float64",
                    (SymDim("frames_d0"),),
                    8,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "body_columns",
                    "int32",
                    (SymDim("body_columns_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "raw",
                    "float32",
                    (
                        SymDim("raw_d0"),
                        SymDim("raw_d1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bounds",
                    "float32",
                    (SymDim("bounds_d0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft",
                    "float32",
                    (SymDim("soft_d0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids_d0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows_d0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status_d0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, joints: int) -> LaunchConfig:
        assert joints > 0
        return LaunchConfig(grid=(joints, 1, 1), block=(32, 1, 1))

    @cute.jit
    def launch(
        self,
        anchor: Addressable,
        trial: Addressable,
        desc: Addressable,
        local: Addressable,
        scale: Addressable,
        budget: Addressable,
        frames: Addressable,
        body_columns: Addressable,
        raw: Addressable,
        bounds: Addressable,
        soft: Addressable,
        ids: Addressable,
        rows: Addressable,
        status: Addressable,
        joints: Int32,
        stride: Int32,
        terminal: Int32,
        stream: CuteStreamLike,
    ) -> None:
        anchor_view: GMemRead[F32] = GMemRead(anchor, alignment_bytes=4)
        trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
        desc_view: GMemRead[I32] = GMemRead(desc, alignment_bytes=4)
        local_view: GMemReadWrite[F32] = GMemReadWrite(local, alignment_bytes=4)
        scale_view: GMemReadWrite[F32] = GMemReadWrite(scale, alignment_bytes=4)
        budget_view: GMemReadWrite[F32] = GMemReadWrite(budget, alignment_bytes=4)
        frames_view: GMemRead[F64] = GMemRead(frames, alignment_bytes=8)
        body_columns_view: GMemRead[I32] = GMemRead(body_columns, alignment_bytes=4)
        raw_view: GMemReadWrite[F32] = GMemReadWrite(raw, alignment_bytes=4)
        bounds_view: GMemReadWrite[F32] = GMemReadWrite(bounds, alignment_bytes=4)
        soft_view: GMemReadWrite[F32] = GMemReadWrite(soft, alignment_bytes=4)
        ids_view: GMemReadWrite[I32] = GMemReadWrite(ids, alignment_bytes=4)
        counter = RowReservation(self.spec, rows.iterator)
        flags: GMemWrite[I32] = GMemWrite(
            BitUnion(self.spec, status.iterator), alignment_bytes=4
        )
        if joints > 0:
            self.kernel(
                anchor_view,
                trial_view,
                desc_view,
                local_view,
                scale_view,
                budget_view,
                frames_view,
                body_columns_view,
                raw_view,
                bounds_view,
                soft_view,
                ids_view,
                counter,
                flags,
                stride,
                terminal,
            ).launch(grid=(joints, 1, 1), block=(32, 1, 1), stream=stream)
        if terminal == 1:
            scratch = EndpointScratch(self.spec, local, raw, scale, budget)
            counts: GMemReadWrite[I32] = GMemReadWrite(rows, alignment_bytes=4)
            self.order_endpoints(
                scratch, bounds_view, soft_view, ids_view, counts, stride
            ).launch(grid=(1, 1, 1), block=(self.spec.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        anchor: GMemRead[F32],
        trial: GMemRead[F32],
        desc: GMemRead[I32],
        local: GMemReadWrite[F32],
        scale: GMemReadWrite[F32],
        budget: GMemReadWrite[F32],
        frames: GMemRead[F64],
        body_columns: GMemRead[I32],
        raw: GMemReadWrite[F32],
        bounds: GMemReadWrite[F32],
        soft: GMemReadWrite[F32],
        ids: GMemReadWrite[I32],
        rows: RowReservation,
        status: GMemWrite[I32],
        stride: Int32,
        terminal: Int32,
    ) -> None:
        # One warp per joint. Atomic reservations allow nondeterministic lane order.
        joint, lane = (cute.arch.block_idx()[0], cute.arch.thread_idx()[0])
        p, c, slide = (
            desc.load(6 * joint),
            desc.load(6 * joint + 1),
            desc.load(6 * joint + 2) != 0,
        )
        k, sign = (lane // 2, 1 if lane % 2 != 0 else -1)
        signed_count = desc.load(6 * joint + 4)
        if lane < signed_count:
            gp, gc, bound, valid = jacobi_joint_bound(
                anchor, trial, frames, joint, p, c, slide, signed_count, k, sign, status
            )
            pc, cc = (cutlass.Int32(-1), body_columns.load(c))
            if p >= 0:
                pc = body_columns.load(p)
            if pc < 0:
                gp = cutlass.Float64(0.0)
            if cc < 0:
                gc = cutlass.Float64(0.0)
            if (
                valid
                and max(gp, cutlass.Float64(0.0)) + max(gc, cutlass.Float64(0.0))
                > bound
            ):
                row = rows.reserve()
                if row >= stride:
                    status.store(cutlass.Int32(1), 2)
                elif terminal == 1:
                    ids.store(max(pc, 0), 2 * row)
                    ids.store(max(cc, 0), 2 * row + 1)
                    soft.store(cutlass.Float32(gp), 2 * row)
                    soft.store(cutlass.Float32(gc), 2 * row + 1)
                    bounds.store(cutlass.Float32(bound), row)
                else:
                    norm = max(
                        cutlass.Float32(1e-30),
                        max(abs(cutlass.Float32(gp)), abs(cutlass.Float32(gc))),
                    )
                    scale.store(1.0 / norm, 2 * row)
                    scale.store(
                        max(cutlass.Float32(gp), 0.0) + max(cutlass.Float32(gc), 0.0),
                        2 * row + 1,
                    )
                    budget.store(cutlass.Float32(bound) / norm, row)
                    first = pc <= cc
                    ids.store(max(min(pc, cc), 0), 2 * row)
                    ids.store(max(max(pc, cc), 0), 2 * row + 1)
                    for h in cutlass.range_constexpr(2):
                        value = cutlass.Float32(gp if first == (h == 0) else gc)
                        raw.store(value, (row >> 5, joint_tile_slot(h, row)))
                        local.store(value / norm, (row >> 5, joint_tile_slot(h, row)))
                    if terminal == 2:
                        soft.store(cutlass.Int32(-1).bitcast(cutlass.Float32), 2 * row)
                        soft.store(
                            cutlass.Int32(32 * joint + lane).bitcast(cutlass.Float32),
                            2 * row + 1,
                        )
                    else:
                        soft.store(cutlass.Float32(0.0), 2 * row)
                        soft.store(cutlass.Float32(0.0), 2 * row + 1)
                    bounds.store(cutlass.Float32(bound), row)

    @cute.kernel
    def order_endpoints(
        self,
        scratch: EndpointScratch,
        bounds: GMemReadWrite[F32],
        soft: GMemReadWrite[F32],
        ids: GMemReadWrite[I32],
        rows: GMemReadWrite[I32],
        stride: Int32,
    ) -> None:
        # Sort integer keys to preserve signed zero. Direct warp ranks, then parallel merge.
        "Canonicalize terminal scalar constraints before packing, including ties."
        lane = cute.arch.thread_idx()[0]
        count = min(rows.load(0), stride)
        if count > 1:
            left, right, order, temp, limits = scratch.keys(stride)
            for i in cutlass.range(lane, count, 128):
                order[i] = i
                for h in cutlass.range_constexpr(2):
                    left[2 * i + h] = ids.load(2 * i + h)
                    right[2 * i + h] = soft.load(2 * i + h).bitcast(cutlass.Int32)
                limits[i] = bounds.load(i).bitcast(cutlass.Int32)
            cute.arch.sync_threads()
            width = cutlass.Int32(1)
            if count <= 32:
                if lane < count:
                    rank = cutlass.Int32(0)
                    for j in cutlass.range(count):
                        rank += cutlass.Int32(
                            endpoint_before(left, right, limits, j, lane)
                        )
                    order[rank] = lane
                cute.arch.sync_threads()
                width = count
            while width < count:
                for i in cutlass.range(lane, count, 128):
                    base = i // (2 * width) * (2 * width)
                    start = base + (width if i - base < width else 0)
                    lo, hi = (cutlass.Int32(start), min(start + width, count))
                    src = order[i]
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if endpoint_before(left, right, limits, order[mid], src):
                            lo = mid + 1
                        else:
                            hi = mid
                    temp[base + i % width + lo - start] = src
                cute.arch.sync_threads()
                for i in cutlass.range(lane, count, 128):
                    order[i] = temp[i]
                cute.arch.sync_threads()
                width *= 2
            for i in cutlass.range(lane, count, 128):
                src = order[i]
                bounds.store(limits[src].bitcast(cutlass.Float32), i)
                for h in cutlass.range_constexpr(2):
                    ids.store(left[2 * src + h], 2 * i + h)
                    soft.store(right[2 * src + h].bitcast(cutlass.Float32), 2 * i + h)


@aot_kernel("hybrid_certify_and_publish")
class CertifyAndPublishKernel(CuteKernel[AdmissionSpec]):
    @classmethod
    def default_spec(cls) -> AdmissionSpec:
        return AdmissionSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="certify_and_publish",
            tensors=(
                SymbolicTensorSpec(
                    "bases", "int32", (SymDim("bases_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "matrix", "float64", (SymDim("matrix_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "bounds", "float64", (SymDim("bounds_size"),), 8, "read"
                ),
                SymbolicTensorSpec(
                    "caps", "float32", (SymDim("caps_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "active", "int32", (SymDim("active_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "header", "int32", (SymDim("header_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "solution", "float32", (SymDim("solution_size"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "soft", "float32", (SymDim("soft_size"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "status", "int32", (SymDim("status_size"),), 4, "readwrite"
                ),
                SymbolicTensorSpec(
                    "stats", "int32", (SymDim("stats_size"),), 4, "write"
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(min(32, workers), 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        bases: CuteTensorLike,
        matrix: CuteTensorLike,
        bounds: CuteTensorLike,
        caps: CuteTensorLike,
        active: CuteTensorLike,
        header: Addressable,
        solution: CuteTensorLike,
        soft: CuteTensorLike,
        status: Addressable,
        stats: Addressable,
        points: Int32,
        tolerance: Float64,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        bases_view: GMemRead[I32] = GMemRead(bases, alignment_bytes=4)
        matrix_view: GMemRead[F64] = GMemRead(matrix, alignment_bytes=8)
        bounds_view: GMemRead[F64] = GMemRead(bounds, alignment_bytes=8)
        caps_view: GMemRead[F32] = GMemRead(caps, alignment_bytes=4)
        active_view: GMemRead[I32] = GMemRead(active, alignment_bytes=4)
        header_view: GMemReadWrite[I32] = GMemReadWrite(header, alignment_bytes=4)
        solution_view: GMemRead[F32] = GMemRead(solution, alignment_bytes=4)
        soft_view: GMemWrite[F32] = GMemWrite(soft, alignment_bytes=4)
        status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
        stats_view: GMemWrite[I32] = GMemWrite(stats, alignment_bytes=4)
        certificate = Certificate(self.spec, header.iterator)
        publication = Publication(self.spec, status.iterator, stats.iterator)
        self.kernel(
            bases_view,
            matrix_view,
            bounds_view,
            caps_view,
            active_view,
            header_view,
            solution_view,
            status_view,
            certificate,
            points,
            tolerance,
        ).launch(grid=(min(32, workers), 1, 1), block=(128, 1, 1), stream=stream)
        self.publish(
            header_view,
            solution_view,
            soft_view,
            status_view,
            stats_view,
            publication,
            points,
        ).launch(
            grid=(min(workers, cute.ceil_div(points + 9, 128)), 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        bases: GMemRead[I32],
        matrix: GMemRead[F64],
        bounds: GMemRead[F64],
        caps: GMemRead[F32],
        active: GMemRead[I32],
        header: GMemReadWrite[I32],
        solution: GMemRead[F32],
        status: GMemReadWrite[I32],
        certificate: Certificate,
        points: Int32,
        tolerance: Float64,
    ) -> None:
        if header.load(2) != 2 and status.load(2) == 0 and header.load(3) == 0:
            start, stride = grid_stride()
            count = active.load(0)
            for i in cutlass.range(start, max(count, points + 9), stride):
                if i < count:
                    residual = -bounds.load(i)
                    valid = cutlass.Boolean(True)
                    for k in cutlass.range_constexpr(14):
                        coefficient = matrix.load(k * count + i)
                        if coefficient != 0:
                            j = 9 + column(bases, i, k)
                            if j < points + 9:
                                residual += coefficient * cutlass.Float64(
                                    solution.load(j)
                                )
                            else:
                                valid = cutlass.Boolean(False)
                    if valid and (
                        not cute.math.isfinite(residual) or residual > tolerance
                    ):
                        certificate.fail(4)
                if i < points + 9:
                    cap = cutlass.Float64(1)
                    if i >= 9:
                        cap = cutlass.Float64(caps.load(i - 9))
                    value = solution.load(i)
                    if not (value >= 0 and value <= cap):
                        certificate.fail(5)

    @cute.kernel
    def publish(
        self,
        header: GMemReadWrite[I32],
        x: GMemRead[F32],
        soft: GMemWrite[F32],
        status: GMemReadWrite[I32],
        stats: GMemWrite[I32],
        publication: Publication,
        points: Int32,
    ) -> None:
        publish_result(points, header, x, soft, status, stats, publication)
