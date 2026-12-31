"""Material/tool surface sampling."""

from __future__ import annotations

from cutlass.cute import Float32, Int32, Integer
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

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import cross, dot
from enjade.backend.math.spec import LocalTensor
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.core.operators.mpm_stencil.common import cell_node, lattice, offset3, shape
from enjade.domains.mpm.mpm_boundary.common import section_distance
from enjade.domains.mpm.mpm_sample.components import Counter, VectorAdd
from enjade.domains.mpm.mpm_sample.spec import SampleSpec


@common_kernel
@cute.jit
def pressure_cell(
    fields: Int32,
    n: Int32,
    mapping: GMemRead[I32],
    cell: int | Integer,
    layer: int | Integer,
) -> int | Integer:
    slot = cell
    if fields > 1:
        slot = mapping.load(layer + cell_node(cell, n))
    return slot


@common_kernel
@cute.jit
def owner(
    native: Int32, ints: GMemRead[I32], owners: GMemRead[I32], vertex: Int32
) -> Int32:
    body = cutlass.Int32(-1)
    if vertex < native:
        body = ints.load(ints.load(Field.vertex_body) + vertex)
    else:
        body = owners.load(vertex - native)
    return body


@common_kernel
@cute.jit
def interpolate_moments(
    fields: Int32,
    n: Int32,
    base: int | Integer,
    r: CuteTensorLike,
    layer: int | Integer,
    info: LocalTensor,
    result: LocalTensor,
    mapping: GMemRead[I32],
    centers: GMemRead[F32],
    section: GMemRead[F32],
    section_count: Int32,
) -> tuple[Float32, Float32]:
    mass, fill = cutlass.Float32(0.0), cutlass.Float32(0.0)
    info.fill(0.0)
    result.fill(0.0)
    for c in cutlass.range(8):
        cell = pressure_cell(fields, n, mapping, base + offset3(c, n - 1), layer)
        if cell >= 0:
            w = shape(r, c)
            mass += w * centers.load(23 * cell)
            if section_count > 0:
                for k in cutlass.range_constexpr(8):
                    info[k] += w * section.load(8 * cell + k)
            for k in cutlass.range_constexpr(9):
                result[k] += w * centers.load(23 * cell + 14 + k)
    return mass, fill


@common_kernel
@cute.jit
def _sample(
    fields: Int32,
    n: Int32,
    h: Float32,
    dt: Float32,
    native: Int32,
    owners: GMemRead[I32],
    section: GMemRead[F32],
    centers: GMemRead[F32],
    mapping: GMemRead[I32],
    ints: GMemRead[I32],
    param: GMemRead[F32],
    patches: GMemWrite[F32],
    counter: GMemReadWrite[I32],
    area_add: GMemWrite[F32],
    status_flag: GMemWrite[I32],
    section_count: Int32,
    patches_count: Int32,
    face: Integer,
    vertices: CuteTensorLike,
    first: Int32,
    bary: CuteTensorLike,
    q: CuteTensorLike,
    area_vector: CuteTensorLike,
    layer: int | Integer,
) -> None:
    r, grad, cr = local_arrays(3)
    base, valid = lattice(q, n - 1, h, 0.5, cr)
    if valid:
        (gradient,) = local_arrays(1)
        gradient.fill(0.0)
        (moments,) = local_arrays(1, (9,))
        (info,) = local_arrays(1, (8,))
        mass, _ = interpolate_moments(
            fields,
            n,
            base,
            cr,
            layer,
            info,
            moments,
            mapping,
            centers,
            section,
            section_count,
        )
        volume = moments[7]
        area_size = cute.math.sqrt(dot(area_vector, area_vector))
        fraction = min(1.0, 2.0 * volume / (h * h * h) - 1.0)
        shear = moments[0] + moments[4] + moments[8]
        reduced = info[7] > 0.0 and mass > 0.0
        if reduced:
            gap = section_distance(q, info, mass, h, grad)
            fraction = (
                min(1.0, 2.0 * abs(info[6]) / (mass * h))
                if gap <= 0.0
                else cutlass.Float32(0.0)
            )
        if (
            fraction > 0.0
            and area_size > 0.0
            and (mass > 0.0)
            and (shear > 0.0 or reduced)
        ):
            for k in cutlass.range_constexpr(3):
                grad[k] = area_vector[k] / area_size
            mu, bulk = (param.load(0), param.load(0) + param.load(1))
            bnn = cutlass.Float32(0.0)
            for j in cutlass.range_constexpr(3):
                for k in cutlass.range_constexpr(3):
                    bnn += grad[j] * moments[3 * min(j, k) + max(j, k)] * grad[k]
            normal = cutlass.Float32(0.0)
            kt = info[7] / mass
            kn = kt
            if not reduced:
                normal = (
                    (bulk + mu) * moments[3] - bulk * moments[6] - mu * bnn
                ) / volume
                kt = cute.math.sqrt(mu * shear * mass / 3.0) / volume
                kn = cute.math.sqrt((mu * bnn + bulk * moments[6]) * mass) / volume
            origin, inside = lattice(q, n, h, 0.0, r)
            origin += layer
            if inside:
                for c in cutlass.range(8):
                    if shape(r, c) > 0.0 and mapping.load(origin + offset3(c, n)) < 0:
                        inside = cutlass.Boolean(False)
            if inside:
                index = counter.load((0, cutlass.Int32(1)))
                if index >= patches_count // 15:
                    status_flag.store(cutlass.Int32(4096), 0)
                else:
                    t = 15 * index
                    patches.store(cutlass.Int32(face).bitcast(cutlass.Float32), t)
                    patches.store(origin.bitcast(cutlass.Float32), t + 1)
                    for j in cutlass.range_constexpr(3):
                        patches.store(bary[j], t + 2 + (first + j) % 3)
                        patches.store(area_vector[j] * fraction, t + 5 + j)
                        patches.store(r[j], t + 8 + j)
                    body = owner(native, ints, owners, vertices[0])
                    patches.store(
                        area_size * fraction * max(0.0, normal) if body >= 0 else 0.0,
                        t + 11,
                    )
                    patches.store(area_size * fraction * kt / dt, t + 12)
                    for k in cutlass.range_constexpr(3):
                        step = (
                            (n - 1) * (n - 1)
                            if cutlass.const_expr(k == 0)
                            else n - 1
                            if cutlass.const_expr(k == 1)
                            else 1
                        )
                        for c in cutlass.range(8):
                            cell = base + offset3(c, n - 1)
                            axis = cell // step % (n - 1)
                            if axis > 0:
                                lower = pressure_cell(
                                    fields, n, mapping, cell - step, layer
                                )
                                if lower >= 0:
                                    gradient[k] -= shape(cr, c) * centers.load(
                                        23 * lower + 21
                                    )
                            if axis < n - 2:
                                upper = pressure_cell(
                                    fields, n, mapping, cell + step, layer
                                )
                                if upper >= 0:
                                    gradient[k] += shape(cr, c) * centers.load(
                                        23 * upper + 21
                                    )
                    align = dot(grad, gradient) / max(
                        cute.math.sqrt(dot(gradient, gradient)), h * h * h
                    )
                    if body >= 0:
                        align = max(0.0, align)
                    patches.store(min(1.0, align * align), t + 13)
                    patches.store(area_size * fraction * kn / dt, t + 14)
                    for c in cutlass.range(8):
                        row = mapping.load(origin + offset3(c, n))
                        if row >= 0:
                            w = shape(r, c) * fraction
                            for j in cutlass.range_constexpr(3):
                                area_add.store(w * abs(area_vector[j]), 3 * row + j)


@aot_kernel("solver_mpm_assembly_sample_tool")
class SampleKernel(CuteKernel[SampleSpec]):
    @classmethod
    def default_spec(cls) -> SampleSpec:
        return SampleSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="sample_tool",
            tensors=(
                SymbolicTensorSpec("owners", "int32", (SymDim("owners0"),), 4, "read"),
                SymbolicTensorSpec(
                    "section", "float32", (SymDim("section0"),), 4, "read"
                ),
                SymbolicTensorSpec("faces", "int32", (SymDim("faces0"),), 4, "read"),
                SymbolicTensorSpec("pos", "float32", (SymDim("pos0"),), 4, "read"),
                SymbolicTensorSpec(
                    "centers", "float32", (SymDim("centers0"),), 4, "read"
                ),
                SymbolicTensorSpec(
                    "mapping", "int32", (SymDim("mapping0"),), 4, "read"
                ),
                SymbolicTensorSpec("ints", "int32", (SymDim("ints0"),), 4, "read"),
                SymbolicTensorSpec("param", "float32", (SymDim("param0"),), 4, "read"),
                SymbolicTensorSpec(
                    "patches", "float32", (SymDim("patches0"),), 4, "write"
                ),
                SymbolicTensorSpec(
                    "count", "int32", (SymDim("count0"),), 4, "readwrite"
                ),
                SymbolicTensorSpec("area", "float32", (SymDim("area0"),), 4, "write"),
                SymbolicTensorSpec("status", "int32", (SymDim("status0"),), 4, "write"),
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
        fields: Int32,
        n: Int32,
        h: Float32,
        dt: Float32,
        native: Int32,
        offset: Int32,
        owners: CuteTensorLike,
        section: CuteTensorLike,
        faces: CuteTensorLike,
        pos: CuteTensorLike,
        centers: CuteTensorLike,
        mapping: CuteTensorLike,
        ints: CuteTensorLike,
        param: CuteTensorLike,
        patches: CuteTensorLike,
        count: Addressable,
        area: Addressable,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        owners_view: GMemRead[I32] = GMemRead(owners, alignment_bytes=4)
        section_view: GMemRead[F32] = GMemRead(section, alignment_bytes=4)
        faces_view: GMemRead[I32] = GMemRead(faces, alignment_bytes=4)
        pos_view: GMemRead[F32] = GMemRead(pos, alignment_bytes=4)
        centers_view: GMemRead[F32] = GMemRead(centers, alignment_bytes=4)
        mapping_view: GMemRead[I32] = GMemRead(mapping, alignment_bytes=4)
        ints_view: GMemRead[I32] = GMemRead(ints, alignment_bytes=4)
        param_view: GMemRead[F32] = GMemRead(param, alignment_bytes=4)
        patches_view: GMemWrite[F32] = GMemWrite(patches, alignment_bytes=4)
        count_view: GMemReadWrite[I32] = GMemReadWrite(
            Counter(self.spec, count.iterator), alignment_bytes=4
        )
        area_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(self.spec, area.iterator), alignment_bytes=4
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        self.kernel(
            workers,
            fields,
            n,
            h,
            dt,
            native,
            offset,
            owners_view,
            section_view,
            faces_view,
            pos_view,
            centers_view,
            mapping_view,
            ints_view,
            param_view,
            patches_view,
            count_view,
            area_view,
            status_view,
            cute.size(section, mode=[0]),
            cute.size(patches, mode=[0]),
            cute.size(faces, mode=[0]),
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        workers: Int32,
        fields: Int32,
        n: Int32,
        h: Float32,
        dt: Float32,
        native: Int32,
        offset: Int32,
        owners: GMemRead[I32],
        section: GMemRead[F32],
        faces: GMemRead[I32],
        pos: GMemRead[F32],
        centers: GMemRead[F32],
        mapping: GMemRead[I32],
        ints: GMemRead[I32],
        param: GMemRead[F32],
        patches: GMemWrite[F32],
        counter: GMemReadWrite[I32],
        area_add: GMemWrite[F32],
        status_flag: GMemWrite[I32],
        section_count: Int32,
        patches_count: Int32,
        faces_count: Int32,
    ) -> None:
        tid = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        for f in cutlass.range(tid // 128, faces_count // 3, workers):
            (v,) = local_arrays(1, (3,), cutlass.Int32)
            d, e, normal, patch, bary, q, length2 = local_arrays(7)
            for j in cutlass.range_constexpr(3):
                v[j] = faces.load(3 * f + j)
            for j in cutlass.range_constexpr(3):
                length2[j] = cutlass.Float32(0.0)
                for k in cutlass.range_constexpr(3):
                    delta = pos.load(3 * (v[(j + 1) % 3] - offset) + k) - pos.load(
                        3 * (v[(j + 2) % 3] - offset) + k
                    )
                    length2[j] += delta * delta
            first = cutlass.Int32(0)
            for j in cutlass.range_constexpr(1, 3):
                if length2[j] < length2[first]:
                    first = cutlass.Int32(j)
            for j in cutlass.range_constexpr(3):
                v[j] = faces.load(3 * f + (first + j) % 3)
            for j in cutlass.range_constexpr(3):
                d[j] = pos.load(3 * (v[1] - offset) + j) - pos.load(
                    3 * (v[0] - offset) + j
                )
                e[j] = pos.load(3 * (v[2] - offset) + j) - pos.load(
                    3 * (v[0] - offset) + j
                )
            cross(d, e, normal)
            length = cute.math.sqrt(max(length2[0], max(length2[1], length2[2])))
            strips = max(1, cutlass.Int32(cute.math.ceil(length / h)))
            bands = max(
                1, cutlass.Int32(cute.math.ceil(cute.math.sqrt(length2[first]) / h))
            )
            for t in cutlass.range(tid % 128, 1 + strips * (bands + 1), 128):
                i = (t + bands) // (bands + 1)
                j = (t + bands) % (bands + 1)
                u = cutlass.Float32(i) / cutlass.Float32(strips)
                bary[0] = 1.0 - u
                bary[1] = u * cutlass.Float32(bands - j) / cutlass.Float32(bands)
                bary[2] = u * cutlass.Float32(j) / cutlass.Float32(bands)
                factor = cutlass.Float32(1.0) / 6.0
                if i > 0:
                    factor = (
                        cutlass.Float32(i)
                        if i < strips
                        else cutlass.Float32(3 * strips - 1) / 6.0
                    )
                    factor *= (0.5 if j == 0 or j == bands else 1.0) / cutlass.Float32(
                        bands
                    )
                for k in cutlass.range_constexpr(3):
                    q[k] = (
                        pos.load(3 * (v[0] - offset) + k)
                        + d[k] * bary[1]
                        + e[k] * bary[2]
                    )
                    patch[k] = normal[k] * factor / cutlass.Float32(strips * strips)
                for layer in cutlass.range(fields):
                    _sample(
                        fields,
                        n,
                        h,
                        dt,
                        native,
                        owners,
                        section,
                        centers,
                        mapping,
                        ints,
                        param,
                        patches,
                        counter,
                        area_add,
                        status_flag,
                        section_count,
                        patches_count,
                        f,
                        v,
                        first,
                        bary,
                        q,
                        patch,
                        layer * n * n * n,
                    )
