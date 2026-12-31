"""MPM pressure coupling between grid and tool."""

from __future__ import annotations

from cutlass.base_dsl.typing import Constexpr
from cutlass.cute import Boolean, Float, Float32, Int32, Integer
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

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays, view
from enjade.core.fields.spec import Field
from enjade.core.geometry.response.common import (
    affine_point_jacobian,
    project_recovered_force,
)
from enjade.core.operators.blocks.common import find_column, jacobian
from enjade.core.operators.mpm_stencil.common import lattice_pos, offset3, shape
from enjade.domains.mpm.mpm_constitutive.common import norm2
from enjade.domains.mpm.mpm_pressure.components import Counter, VectorAdd
from enjade.domains.mpm.mpm_pressure.spec import PressureSpec
from enjade.domains.mpm.mpm_sample.kernel import owner


@common_kernel
@cute.jit
def _pressure_row(
    workers: Int32,
    n: Int32,
    h: Float32,
    offset: Int32,
    soft: Int32,
    native: Int32,
    owners: GMemRead[I32],
    start: GMemRead[F32],
    pos: GMemRead[F32],
    settings: GMemRead[F32],
    faces: GMemRead[I32],
    extra: GMemRead[F32],
    rows: GMemRead[I32],
    coeffs: GMemRead[F32],
    mapping: GMemRead[I32],
    layout: GMemRead[I32],
    ints: GMemRead[I32],
    bulk: GMemRead[F32],
    trial: GMemRead[F32],
    mode: GMemRead[I32],
    points: GMemRead[F32],
    pressure: GMemWrite[F32],
    status: GMemRead[I32],
    patches: GMemReadWrite[F32],
    count: GMemRead[I32],
    area: GMemRead[F32],
    load_add: GMemWrite[F32],
    fields_flag: GMemWrite[I32],
    meta: GMemRead[I32],
    basis: GMemRead[F32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    counter: GMemReadWrite[I32],
    patches_count: Int32,
    width: Constexpr[int],
    index: int | Integer,
    vertices: CuteTensorLike,
    bary: CuteTensorLike,
    q: CuteTensorLike,
    origin: int | Integer,
    r: CuteTensorLike,
    grad: CuteTensorLike,
    force: CuteTensorLike,
    root: float | Float,
) -> None:
    fields_flag.store(cutlass.Int32(1), origin // (n * n * n))
    for j in cutlass.range_constexpr(3):
        for k in cutlass.range_constexpr(3):
            load_add.store(-bary[j] * force[k], 3 * (vertices[j] - offset) + k)
    body = owner(native, ints, owners, vertices[0])
    flags = ints.load(Field.particle_flags)
    lever, direction = local_arrays(2)
    lever.fill(0.0)
    if body >= 0:
        for k in cutlass.range_constexpr(3):
            if cutlass.const_expr(width == 6):
                lever[k] = q[k] - trial.load(7 * body + k)
            else:
                for j in cutlass.range_constexpr(3):
                    lever[k] += bary[j] * points.load(3 * (vertices[j] - soft) + k)
    for i in cutlass.range(12):
        row = cutlass.Int32(-1)
        weight = cutlass.Float32(0.0)
        if i < 8:
            row = mapping.load(origin + offset3(i, n))
            weight = -shape(r, i)
            if row >= 0 and ints.load(flags + row) & 1 == 0:
                row = -1
        elif body < 0:
            if i < 11:
                v = vertices[i - 8]
                if ints.load(flags + v) & 1 != 0:
                    row = layout.load(0) + v - offset
                    weight = bary[i - 8]
        elif i < 8 + width // 3 and mode.load(body) == 0:
            row = layout.load(1) + width // 3 * body + i - 8
        slot = 48 * index + 4 * i
        pressure.store(cutlass.Int32(row).bitcast(cutlass.Float32), slot)
        if row >= 0:
            for k in cutlass.range_constexpr(3):
                value = weight * grad[k]
                load = weight * force[k]
                if i >= 8 and body >= 0:
                    dof = 3 * (i - 8) + k
                    for j in cutlass.range_constexpr(3):
                        if cutlass.const_expr(width == 6):
                            coeff = jacobian(lever, j, dof)
                        else:
                            coeff = affine_point_jacobian(basis, 0, body, lever, j, dof)
                        value += coeff * grad[j]
                        load += coeff * force[j]
                direction[k] = value * root
                pressure.store(direction[k], slot + 1 + k)
                rhs_add.store(-load, 3 * row + k)
            if row < layout.load(1):
                for j in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        inv_add.store(
                            direction[j] * direction[k], width * (3 * row + j) + 3 + k
                        )


@common_kernel
@cute.jit
def _point_owns_normal(
    workers: Int32,
    n: Int32,
    h: Float32,
    offset: Int32,
    soft: Int32,
    native: Int32,
    owners: GMemRead[I32],
    start: GMemRead[F32],
    pos: GMemRead[F32],
    settings: GMemRead[F32],
    faces: GMemRead[I32],
    extra: GMemRead[F32],
    rows: GMemRead[I32],
    coeffs: GMemRead[F32],
    mapping: GMemRead[I32],
    layout: GMemRead[I32],
    ints: GMemRead[I32],
    bulk: GMemRead[F32],
    trial: GMemRead[F32],
    mode: GMemRead[I32],
    points: GMemRead[F32],
    pressure: GMemWrite[F32],
    status: GMemRead[I32],
    patches: GMemReadWrite[F32],
    count: GMemRead[I32],
    area: GMemRead[F32],
    load_add: GMemWrite[F32],
    fields_flag: GMemWrite[I32],
    meta: GMemRead[I32],
    basis: GMemRead[F32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    counter: GMemReadWrite[I32],
    patches_count: Int32,
    width: Constexpr[int],
    row: int | Integer,
    vertices: CuteTensorLike,
    body: int | Integer,
    normal: CuteTensorLike,
) -> Boolean:
    begin, end = (rows.load(4 * row), rows.load(4 * row + 1))
    covered = cutlass.Boolean(False)
    parts = 4 if cutlass.const_expr(width == 12) else 1
    for part in cutlass.range(parts if body >= 0 else 3):
        col = cutlass.Int32(0)
        if body >= 0:
            col = layout.load(1) + width // 3 * body + part
        else:
            col = layout.load(0) + vertices[part] - offset
        at = find_column(meta, begin, end, col)
        if at < end:
            col_active = meta.load((at, 0)) == col
            if col_active:
                (block,) = local_arrays(1, (3, 3))
                for bj in cutlass.range_constexpr(3):
                    for bk in cutlass.range_constexpr(3):
                        block[bj, bk] = coeffs.load(9 * at + 3 * bj + bk)
                projection = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(3):
                    value = dot(normal, block[None, j])
                    projection += value * value
                covered = covered or projection > (8 * 2 ** (-23)) ** 2 * norm2(block)
    return covered


@common_kernel
@cute.jit
def _boundary(
    workers: Int32,
    n: Int32,
    h: Float32,
    offset: Int32,
    soft: Int32,
    native: Int32,
    owners: GMemRead[I32],
    start: GMemRead[F32],
    pos: GMemRead[F32],
    settings: GMemRead[F32],
    faces: GMemRead[I32],
    extra: GMemRead[F32],
    rows: GMemRead[I32],
    coeffs: GMemRead[F32],
    mapping: GMemRead[I32],
    layout: GMemRead[I32],
    ints: GMemRead[I32],
    bulk: GMemRead[F32],
    trial: GMemRead[F32],
    mode: GMemRead[I32],
    points: GMemRead[F32],
    pressure: GMemWrite[F32],
    status: GMemRead[I32],
    patches: GMemReadWrite[F32],
    count: GMemRead[I32],
    area: GMemRead[F32],
    load_add: GMemWrite[F32],
    fields_flag: GMemWrite[I32],
    meta: GMemRead[I32],
    basis: GMemRead[F32],
    rhs_add: GMemWrite[F32],
    inv_add: GMemWrite[F32],
    counter: GMemReadWrite[I32],
    patches_count: Int32,
    width: Constexpr[int],
    index: int | Integer,
) -> None:
    t = 15 * index
    face = patches.load(t).bitcast(cutlass.Int32)
    origin = patches.load(t + 1).bitcast(cutlass.Int32)
    (vertices,) = local_arrays(1, (3,), cutlass.Int32)
    bary, normal, r, q, slip, ref, force = local_arrays(7)
    for j in cutlass.range_constexpr(3):
        vertices[j] = faces.load(3 * face + j)
        bary[j] = patches.load(t + 2 + j)
        normal[j] = patches.load(t + 5 + j)
        r[j] = patches.load(t + 8 + j)
    size = cute.math.sqrt(dot(normal, normal))
    body = owner(native, ints, owners, vertices[0])
    q.fill(0.0)
    slip.fill(0.0)
    for j in cutlass.range_constexpr(3):
        normal[j] /= size
        for k in cutlass.range_constexpr(3):
            v = vertices[k]
            value = cutlass.Float32(0.0)
            if v < native:
                value = pos.load(3 * v + j)
            else:
                value = extra.load(3 * (v - native) + j)
            q[j] += bary[k] * value
            slip[j] += bary[k] * (value - start.load(3 * (v - offset) + j))
    compliance = cutlass.Float32(0.0)
    covered = cutlass.Boolean(False)
    for c in cutlass.range(8):
        idx = origin + offset3(c, n)
        row = mapping.load(idx)
        w = shape(r, c)
        if row >= 0 and w > 0.0:
            if not covered:
                covered = _point_owns_normal(
                    workers,
                    n,
                    h,
                    offset,
                    soft,
                    native,
                    owners,
                    start,
                    pos,
                    settings,
                    faces,
                    extra,
                    rows,
                    coeffs,
                    mapping,
                    layout,
                    ints,
                    bulk,
                    trial,
                    mode,
                    points,
                    pressure,
                    status,
                    patches,
                    count,
                    area,
                    load_add,
                    fields_flag,
                    meta,
                    basis,
                    rhs_add,
                    inv_add,
                    counter,
                    patches_count,
                    width,
                    row,
                    vertices,
                    body,
                    normal,
                )
            lattice_pos(idx % (n * n * n), n, h, ref)
            for j in cutlass.range_constexpr(3):
                slip[j] -= w * (pos.load(3 * row + j) - ref[j])
                d = bulk.load(3 * row + j)
                if d > 0.0:
                    compliance += w * abs(normal[j]) * area.load(3 * row + j) / d
    incoming = patches.load(t + 11)
    patches.store(0.0, t + 11)
    if not covered:
        advance = dot(slip, normal)
        scale = cutlass.Float32(0.0)
        if compliance > 0.0:
            scale = patches.load(t + 13) * size / compliance
        recovered = incoming + scale * advance
        if body >= 0:
            recovered = max(0.0, recovered)
        patches.store(recovered, t + 11)
        scale += patches.load(t + 14)
        reaction = recovered + scale * advance
        if body < 0 or reaction > 0.0:
            slot = counter.load((0, cutlass.Int32(1)))
            for j in cutlass.range_constexpr(3):
                force[j] = reaction * normal[j] + patches.load(t + 12) * (
                    slip[j] - advance * normal[j]
                )
                if reaction < 0.0:
                    normal[j] = -normal[j]
            project_recovered_force(normal, settings.load(2), force)
            _pressure_row(
                workers,
                n,
                h,
                offset,
                soft,
                native,
                owners,
                start,
                pos,
                settings,
                faces,
                extra,
                rows,
                coeffs,
                mapping,
                layout,
                ints,
                bulk,
                trial,
                mode,
                points,
                pressure,
                status,
                patches,
                count,
                area,
                load_add,
                fields_flag,
                meta,
                basis,
                rhs_add,
                inv_add,
                counter,
                patches_count,
                width,
                slot,
                vertices,
                bary,
                q,
                origin,
                r,
                normal,
                force,
                cute.math.sqrt(scale),
            )


@aot_kernel("solver_mpm_assembly_pressure")
@variants(PressureSpec(6), PressureSpec(12))
class PressureKernel(CuteKernel[PressureSpec]):
    @classmethod
    def default_spec(cls) -> PressureSpec:
        return PressureSpec(6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="pressure",
            tensors=(
                SymbolicTensorSpec("owners", "int32", (SymDim("owners0"),), 4, "read"),
                SymbolicTensorSpec("start", "float32", (SymDim("start0"),), 4, "read"),
                SymbolicTensorSpec("pos", "float32", (SymDim("pos0"),), 4, "read"),
                SymbolicTensorSpec(
                    "settings", "float32", (SymDim("settings0"),), 4, "read"
                ),
                SymbolicTensorSpec("faces", "int32", (SymDim("faces0"),), 4, "read"),
                SymbolicTensorSpec("extra", "float32", (SymDim("extra0"),), 4, "read"),
                SymbolicTensorSpec("rows", "int32", (SymDim("rows0"),), 4, "read"),
                SymbolicTensorSpec("coeff", "float32", (SymDim("coeff0"),), 4, "read"),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping0"),), 4, "read"
                ),
                SymbolicTensorSpec("layout", "int32", (SymDim("layout0"),), 4, "read"),
                SymbolicTensorSpec("ints", "int32", (SymDim("ints0"),), 4, "read"),
                SymbolicTensorSpec("bulk", "float32", (SymDim("bulk0"),), 4, "read"),
                SymbolicTensorSpec("trial", "float32", (SymDim("trial0"),), 4, "read"),
                SymbolicTensorSpec("mode", "int32", (SymDim("mode0"),), 4, "read"),
                SymbolicTensorSpec(
                    "points", "float32", (SymDim("points0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "pressure", "float32", (SymDim("pressure0"),), 4, "write"
                ),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "read"),
                SymbolicTensorSpec(
                    "patches", "float32", (SymDim("patches0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("count", "int32", (SymDim("count0"),), 4, "read"),
                SymbolicTensorSpec("area", "float32", (SymDim("area0"),), 4, "read"),
                SymbolicTensorSpec("load", "float32", (SymDim("load0"),), 4, "write"),
                SymbolicTensorSpec(
                    "loaded_fields", "int32", (SymDim("loaded_fields0"),), 4, "write"
                ),
                SymbolicTensorSpec("meta", "int32", (SymDim("meta0"),), 4, "read"),
                SymbolicTensorSpec("basis", "float32", (SymDim("basis0"),), 4, "read"),
                SymbolicTensorSpec("rhs", "float32", (SymDim("rhs0"),), 4, "write"),
                SymbolicTensorSpec("inv", "float32", (SymDim("inv0"),), 4, "write"),
                SymbolicTensorSpec(
                    "pressure_count",
                    "int32",
                    (SymDim("pressure_count0"),),
                    4,
                    "readwrite",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        workers: Int32,
        n: Int32,
        h: Float32,
        offset: Int32,
        soft: Int32,
        native: Int32,
        owners: CuteTensorLike,
        start: CuteTensorLike,
        pos: CuteTensorLike,
        settings: CuteTensorLike,
        faces: CuteTensorLike,
        extra: CuteTensorLike,
        rows: CuteTensorLike,
        coeff: CuteTensorLike,
        mapping: CuteTensorLike,
        layout: CuteTensorLike,
        ints: CuteTensorLike,
        bulk: CuteTensorLike,
        trial: CuteTensorLike,
        mode: CuteTensorLike,
        points: CuteTensorLike,
        pressure: CuteTensorLike,
        status: CuteTensorLike,
        patches: CuteTensorLike,
        count: CuteTensorLike,
        area: CuteTensorLike,
        load: Addressable,
        loaded_fields: Addressable,
        meta: Addressable,
        basis: Addressable,
        rhs: Addressable,
        inv: Addressable,
        pressure_count: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        owners_view: GMemRead[I32] = GMemRead(owners, alignment_bytes=4)
        start_view: GMemRead[F32] = GMemRead(start, alignment_bytes=4)
        pos_view: GMemRead[F32] = GMemRead(pos, alignment_bytes=4)
        settings_view: GMemRead[F32] = GMemRead(settings, alignment_bytes=4)
        faces_view: GMemRead[I32] = GMemRead(faces, alignment_bytes=4)
        extra_view: GMemRead[F32] = GMemRead(extra, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        coeff_view: GMemRead[F32] = GMemRead(coeff, alignment_bytes=4)
        mapping_view: GMemRead[I32] = GMemRead(mapping, alignment_bytes=4)
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        ints_view: GMemRead[I32] = GMemRead(ints, alignment_bytes=4)
        bulk_view: GMemRead[F32] = GMemRead(bulk, alignment_bytes=4)
        trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
        mode_view: GMemRead[I32] = GMemRead(mode, alignment_bytes=4)
        points_view: GMemRead[F32] = GMemRead(points, alignment_bytes=4)
        pressure_view: GMemWrite[F32] = GMemWrite(pressure, alignment_bytes=4)
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        patches_view: GMemReadWrite[F32] = GMemReadWrite(patches, alignment_bytes=4)
        count_view: GMemRead[I32] = GMemRead(count, alignment_bytes=4)
        area_view: GMemRead[F32] = GMemRead(area, alignment_bytes=4)
        load_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(self.spec, load.iterator), alignment_bytes=4
        )
        loaded_fields_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, loaded_fields.iterator), alignment_bytes=4
        )
        meta_view: GMemRead[I32] = GMemRead(
            view(meta, (cute.size(meta, mode=[0]) // 2, 2)), alignment_bytes=4
        )
        basis_view: GMemRead[F32] = GMemRead(
            view(basis, (1, cute.size(mode, mode=[0]), 12, 12)), alignment_bytes=4
        )
        rhs_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(self.spec, rhs.iterator), alignment_bytes=4
        )
        inv_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(self.spec, inv.iterator), alignment_bytes=4
        )
        pressure_count_view: GMemReadWrite[I32] = GMemReadWrite(
            Counter(self.spec, pressure_count.iterator), alignment_bytes=4
        )
        self.kernel(
            workers,
            n,
            h,
            offset,
            soft,
            native,
            owners_view,
            start_view,
            pos_view,
            settings_view,
            faces_view,
            extra_view,
            rows_view,
            coeff_view,
            mapping_view,
            layout_view,
            ints_view,
            bulk_view,
            trial_view,
            mode_view,
            points_view,
            pressure_view,
            status_view,
            patches_view,
            count_view,
            area_view,
            load_view,
            loaded_fields_view,
            meta_view,
            basis_view,
            rhs_view,
            inv_view,
            pressure_count_view,
            cute.size(patches, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        n: Int32,
        h: Float32,
        offset: Int32,
        soft: Int32,
        native: Int32,
        owners: GMemRead[I32],
        start: GMemRead[F32],
        pos: GMemRead[F32],
        settings: GMemRead[F32],
        faces: GMemRead[I32],
        extra: GMemRead[F32],
        rows: GMemRead[I32],
        coeffs: GMemRead[F32],
        mapping: GMemRead[I32],
        layout: GMemRead[I32],
        ints: GMemRead[I32],
        bulk: GMemRead[F32],
        trial: GMemRead[F32],
        mode: GMemRead[I32],
        points: GMemRead[F32],
        pressure: GMemWrite[F32],
        status: GMemRead[I32],
        patches: GMemReadWrite[F32],
        count: GMemRead[I32],
        area: GMemRead[F32],
        load_add: GMemWrite[F32],
        fields_flag: GMemWrite[I32],
        meta: GMemRead[I32],
        basis: GMemRead[F32],
        rhs_add: GMemWrite[F32],
        inv_add: GMemWrite[F32],
        counter: GMemReadWrite[I32],
        patches_count: Int32,
    ) -> None:
        width = cutlass.const_expr(self.spec.width)
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if status.load(0) == 0:
            for index in cutlass.range(
                tid, min(count.load(0), patches_count // 15), workers * 128
            ):
                _boundary(
                    workers,
                    n,
                    h,
                    offset,
                    soft,
                    native,
                    owners,
                    start,
                    pos,
                    settings,
                    faces,
                    extra,
                    rows,
                    coeffs,
                    mapping,
                    layout,
                    ints,
                    bulk,
                    trial,
                    mode,
                    points,
                    pressure,
                    status,
                    patches,
                    count,
                    area,
                    load_add,
                    fields_flag,
                    meta,
                    basis,
                    rhs_add,
                    inv_add,
                    counter,
                    patches_count,
                    width,
                    index,
                )
