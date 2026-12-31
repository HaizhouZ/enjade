"""Galerkin topology, stiffness and coarse correction kernels."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import packed_read
from enjade.solver.preconditioner.galerkin_ops.components import (
    AtomicMaximum,
    DiagnosticCounter,
)
from enjade.solver.preconditioner.galerkin_ops.spec import GalerkinSpec


@aot_kernel("solver_galerkin_free_vertices")
class FreeVerticesKernel(CuteKernel[GalerkinSpec]):
    @classmethod
    def default_spec(cls) -> GalerkinSpec:
        return GalerkinSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_galerkin_free_vertices",
            tensors=(
                SymbolicTensorSpec(
                    "triangles",
                    "int32",
                    (SymDim("triangles0"), SymDim("triangles1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flags",
                    "int32",
                    (SymDim("flags0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "offsets",
                    "int32",
                    (SymDim("offsets0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        triangles: CuteTensorLike,
        flags: CuteTensorLike,
        offsets: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(triangles, mode=[0])
        triangles_view: GMemRead[I32] = GMemRead(triangles, alignment_bytes=4)
        flags_view: GMemRead[I32] = GMemRead(flags, alignment_bytes=4)
        offsets_view: GMemWrite[I32] = GMemWrite(
            AtomicMaximum(self.spec, offsets.iterator), alignment_bytes=4
        )
        self.kernel(
            triangles_view,
            flags_view,
            offsets_view,
            cutlass.Int32(cute.size(triangles, mode=[0])),
            cutlass.Int32(cute.size(flags, mode=[0])),
        ).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        triangles: GMemRead[I32],
        flags: GMemRead[I32],
        offsets: GMemWrite[I32],
        triangles_extent0: Int32,
        flags_extent0: Int32,
    ) -> None:
        face = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if face < triangles_extent0:
            for corner in cutlass.range_constexpr(3):
                vertex = triangles.load((face, corner))
                if vertex >= 0 and vertex < flags_extent0:
                    flags_active = flags.load(vertex) & 1
                    if flags_active:
                        offsets.store(cutlass.Int32(1), vertex + 1)


@aot_kernel("solver_galerkin_action")
class ActionKernel(CuteKernel[GalerkinSpec]):
    @classmethod
    def default_spec(cls) -> GalerkinSpec:
        return GalerkinSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_galerkin_action",
            tensors=(
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (SymDim("metadata0"), SymDim("metadata1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (SymDim("inverse0"), SymDim("inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "unit_start",
                    "int32",
                    (SymDim("unit_start0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"), SymDim("diagnostic1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "basis",
                    "float32",
                    (SymDim("basis0"), SymDim("basis1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "image",
                    "float32",
                    (SymDim("image0"), SymDim("image1"), SymDim("image2")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int, modes: int) -> LaunchConfig:
        assert n > 0 and modes > 0
        return LaunchConfig(
            grid=((n + 31) // 32, (modes + 15) // 16, 1), block=(128, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        rows: CuteTensorLike,
        metadata: CuteTensorLike,
        coefficients: CuteTensorLike,
        inverse: CuteTensorLike,
        unit_start: CuteTensorLike,
        diagnostic: CuteTensorLike,
        basis: CuteTensorLike,
        image: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(image, mode=[2])
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        metadata_view: GMemRead[I32] = GMemRead(metadata, alignment_bytes=4)
        coefficients_view: GMemRead[F32] = GMemRead(coefficients, alignment_bytes=4)
        inverse_view: GMemRead[F32] = GMemRead(inverse, alignment_bytes=4)
        unit_start_view: GMemRead[I32] = GMemRead(unit_start, alignment_bytes=4)
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        basis_view: GMemRead[F32] = GMemRead(basis, alignment_bytes=4)
        image_view: GMemWrite[F32] = GMemWrite(image, alignment_bytes=4)
        self.kernel(
            rows_view,
            metadata_view,
            coefficients_view,
            inverse_view,
            unit_start_view,
            diagnostic_view,
            basis_view,
            image_view,
            cutlass.Int32(cute.size(basis, mode=[1])),
            cutlass.Int32(cute.size(basis, mode=[0])),
            cutlass.Int32(cute.size(image, mode=[2])),
        ).launch(
            grid=(
                cute.ceil_div(n, 32),
                cute.ceil_div(cute.size(basis, mode=[0]), 16),
                1,
            ),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        rows: GMemRead[I32],
        metadata: GMemRead[I32],
        coefficients: GMemRead[F32],
        inverse: GMemRead[F32],
        unit_start: GMemRead[I32],
        diagnostic: GMemRead[I32],
        basis: GMemRead[F32],
        image: GMemWrite[F32],
        basis_extent1: Int32,
        basis_extent0: Int32,
        image_extent2: Int32,
    ) -> None:
        node = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0] % 32
        first = (cute.arch.block_idx()[1] * 4 + cute.arch.thread_idx()[0] // 32) * 4
        soft = basis_extent1
        modes = basis_extent0
        if node < image_extent2 and first < modes:
            block = cute.make_rmem_tensor(cute.make_layout((4, 3, 3)), cutlass.Float32)
            block.fill(0.0)
            if diagnostic.load((0, 0)) == 0:
                for address in cutlass.range(
                    rows.load(4 * node), rows.load(4 * node + 1)
                ):
                    col, ref = (
                        metadata.load((address, 0)),
                        metadata.load((address, 1)),
                    )
                    if col < soft:
                        values = cute.make_rmem_tensor(
                            cute.make_layout(4), cutlass.Float32
                        )
                        for t in cutlass.range_constexpr(4):
                            values[t] = basis.load((min(first + t, modes - 1), col))
                        for i in cutlass.range_constexpr(3):
                            for j in cutlass.range_constexpr(3):
                                coeff = packed_read(coefficients, ref, i, j)
                                for t in cutlass.range_constexpr(4):
                                    block[t, i, j] += values[t] * coeff
                for i in cutlass.range_constexpr(3):
                    row = 3 * node + i
                    for j in cutlass.range_constexpr(3):
                        for t in cutlass.range_constexpr(4):
                            if node < soft:
                                block[t, i, j] += inverse.load(
                                    (row, 3 + j)
                                ) * basis.load((min(first + t, modes - 1), node))
                            if inverse.load((row, row - unit_start.load(row))) <= 0:
                                block[t, i, j] = 0.0
            for t in cutlass.range_constexpr(4):
                if first + t < modes:
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            image.store(
                                block[t, i, j], (i, j * modes + first + t, node)
                            )


@aot_kernel("solver_galerkin_pd_elements")
class PdElementsKernel(CuteKernel[GalerkinSpec]):
    @classmethod
    def default_spec(cls) -> GalerkinSpec:
        return GalerkinSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_galerkin_pd_elements",
            tensors=(
                SymbolicTensorSpec(
                    "elements",
                    "uint32",
                    (SymDim("elements0"), SymDim("elements1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rest",
                    "float32",
                    (SymDim("rest0"), SymDim("rest1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "error",
                    "int32",
                    (SymDim("error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        elements: CuteTensorLike,
        rest: CuteTensorLike,
        triangles: Int32,
        error: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(elements, mode=[0])
        elements_view: GMemReadWrite[U32] = GMemReadWrite(elements, alignment_bytes=4)
        rest_view: GMemRead[F32] = GMemRead(rest, alignment_bytes=4)
        error_view: GMemWrite[I32] = GMemWrite(
            AtomicMaximum(self.spec, error.iterator), alignment_bytes=4
        )
        self.kernel(
            elements_view,
            rest_view,
            triangles,
            error_view,
            cutlass.Int32(cute.size(elements, mode=[0])),
        ).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        elements: GMemReadWrite[U32],
        rest: GMemRead[F32],
        triangles: Int32,
        error: GMemWrite[I32],
        elements_extent0: Int32,
    ) -> None:
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if row < elements_extent0:
            if row < triangles:
                mu = elements.load((row, 11)).bitcast(cutlass.Float32)
                lam = elements.load((row, 12)).bitcast(cutlass.Float32)
                if mu > 0:
                    elements.store(
                        (2 * mu * (4 * mu + 3 * lam) / (2 * mu + lam)).bitcast(
                            cutlass.Uint32
                        ),
                        (row, 14),
                    )
                    elements.store((lam / mu).bitcast(cutlass.Uint32), (row, 15))
                    elements.store(elements.load((row, 6)) | 4, (row, 6))
                elif lam > 0:
                    error.store(cutlass.Int32(1), 0)
            else:
                weights = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)
                weights.fill(0.0)
                a, b = (elements.load((row, 2)), elements.load((row, 3)))
                for side in cutlass.range_constexpr(2):
                    v = elements.load((row, side))
                    dot0, dot1, area2 = (
                        cutlass.Float32(0),
                        cutlass.Float32(0),
                        cutlass.Float32(0),
                    )
                    for i in cutlass.range_constexpr(3):
                        j, k = ((i + 1) % 3, (i + 2) % 3)
                        edge = rest.load((b, i)) - rest.load((a, i))
                        dot0 += edge * (rest.load((v, i)) - rest.load((a, i)))
                        dot1 -= edge * (rest.load((v, i)) - rest.load((b, i)))
                        cross = (rest.load((b, j)) - rest.load((a, j))) * (
                            rest.load((v, k)) - rest.load((a, k))
                        ) - (rest.load((b, k)) - rest.load((a, k))) * (
                            rest.load((v, j)) - rest.load((a, j))
                        )
                        area2 += cross * cross
                    if area2 <= 0:
                        error.store(cutlass.Int32(2), 0)
                    area = cute.math.sqrt(area2)
                    weights[2] += dot1 / area
                    weights[3] += dot0 / area
                    weights[side] = -(dot0 / area + dot1 / area)
                length = elements.load((row, 7)).bitcast(cutlass.Float32)
                for i in cutlass.range_constexpr(2):
                    elements.store(
                        (
                            elements.load((row, 11 + i)).bitcast(cutlass.Float32)
                            / length
                        ).bitcast(cutlass.Uint32),
                        (row, 11 + i),
                    )
                norm2 = cutlass.Float32(0)
                for i in cutlass.range_constexpr(3):
                    curvature = cutlass.Float32(0)
                    for c in cutlass.range_constexpr(4):
                        curvature += weights[c] * (
                            rest.load((elements.load((row, c)), i)) - rest.load((a, i))
                        )
                    elements.store(curvature.bitcast(cutlass.Uint32), (row, 13 + i))
                    norm2 += curvature * curvature
                for c in cutlass.range_constexpr(4):
                    elements.store(weights[c].bitcast(cutlass.Uint32), (row, 7 + c))
                elements.store(cute.math.sqrt(norm2).bitcast(cutlass.Uint32), (row, 16))
                elements.store(elements.load((row, 6)) | 4, (row, 6))


@aot_kernel("solver_galerkin_publish")
class PublishKernel(CuteKernel[GalerkinSpec]):
    @classmethod
    def default_spec(cls) -> GalerkinSpec:
        return GalerkinSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_galerkin_publish",
            tensors=(
                SymbolicTensorSpec(
                    "original",
                    "float32",
                    (SymDim("original0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "solution",
                    "float32",
                    (SymDim("solution0"), SymDim("solution1"), SymDim("solution2")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft_result",
                    "float32",
                    (SymDim("soft_result0"), SymDim("soft_result1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "correction",
                    "float32",
                    (SymDim("correction0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "info",
                    "int32",
                    (SymDim("info0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"), SymDim("diagnostic1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (SymDim("inverse0"), SymDim("inverse1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        original: CuteTensorLike,
        rhs: CuteTensorLike,
        solution: CuteTensorLike,
        soft_result: CuteTensorLike,
        correction: CuteTensorLike,
        info: CuteTensorLike,
        diagnostic: Addressable,
        inverse: CuteTensorLike,
        soft: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(rhs, mode=[0])
        original_view: GMemRead[F32] = GMemRead(original, alignment_bytes=4)
        rhs_view: GMemWrite[F32] = GMemWrite(rhs, alignment_bytes=4)
        solution_view: GMemReadWrite[F32] = GMemReadWrite(solution, alignment_bytes=4)
        soft_result_view: GMemReadWrite[F32] = GMemReadWrite(
            soft_result, alignment_bytes=4
        )
        correction_view: GMemRead[F32] = GMemRead(correction, alignment_bytes=4)
        info_view: GMemRead[I32] = GMemRead(info, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        inverse_view: GMemRead[F32] = GMemRead(inverse, alignment_bytes=4)
        diagnostic_counter = DiagnosticCounter(self.spec, diagnostic.iterator)
        self.kernel(
            original_view,
            rhs_view,
            solution_view,
            soft_result_view,
            correction_view,
            info_view,
            diagnostic_view,
            inverse_view,
            diagnostic_counter,
            soft,
            cutlass.Int32(cute.size(rhs, mode=[0])),
        ).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        original: GMemRead[F32],
        rhs: GMemWrite[F32],
        solution: GMemReadWrite[F32],
        soft_result: GMemReadWrite[F32],
        correction: GMemRead[F32],
        info: GMemRead[I32],
        diagnostic: GMemReadWrite[I32],
        inverse: GMemRead[F32],
        diagnostic_counter: DiagnosticCounter,
        soft: Int32,
        rhs_extent0: Int32,
    ) -> None:
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if row < rhs_extent0:
            rhs.store(original.load(row), row)
            if row < 3 * soft:
                value = (
                    correction.load(row)
                    if inverse.load((row, row % 3)) > 0
                    else cutlass.Float32(0)
                )
                solution.store(
                    solution.load((row // 3, row % 3, 0)) + value,
                    (row // 3, row % 3, 0),
                )
                soft_result.store(
                    soft_result.load((row // 3, row % 3)) + value, (row // 3, row % 3)
                )
        if row == 0 and info.load(0) != 0:
            diagnostic_counter.increment()
