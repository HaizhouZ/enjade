"""Compute conservative affine joint swept coverage."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.math.common import nextafter
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field
from enjade.solver.hybrid_dat.joint_coverage.spec import CoverageSpec


@aot_kernel("model_joint_block_coverage")
class JointCoverageKernel(CuteKernel[CoverageSpec]):
    @classmethod
    def default_spec(cls) -> CoverageSpec:
        return CoverageSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_coverage",
            tensors=(
                SymbolicTensorSpec(
                    "motion",
                    "float32",
                    (
                        SymDim("motion0"),
                        SymDim("motion1"),
                        SymDim("motion2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "columns",
                    "int32",
                    (SymDim("columns0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_displacement",
                    "float32",
                    (
                        SymDim("integration_displacement0"),
                        SymDim("integration_displacement1"),
                        SymDim("integration_displacement2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_integers",
                    "int32",
                    (
                        SymDim("integration_integers0"),
                        SymDim("integration_integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rigid_curve",
                    "float32",
                    (
                        SymDim("rigid_curve0"),
                        SymDim("rigid_curve1"),
                        SymDim("rigid_curve2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rigid_points",
                    "float32",
                    (
                        SymDim("rigid_points0"),
                        SymDim("rigid_points1"),
                        SymDim("rigid_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "search_data_coverage",
                    "float32",
                    (
                        SymDim("search_data_coverage0"),
                        SymDim("search_data_coverage1"),
                        SymDim("search_data_coverage2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, vertices: int) -> LaunchConfig:
        assert worlds > 0 and vertices > 0
        return LaunchConfig(
            grid=((vertices + 127) // 128, worlds, 1), block=(128, 1, 1)
        )

    @cute.jit
    def launch(
        self,
        motion: CuteTensorLike,
        columns: CuteTensorLike,
        integration_displacement: CuteTensorLike,
        integration_integers: CuteTensorLike,
        rigid_curve: CuteTensorLike,
        rigid_points: CuteTensorLike,
        search_data_coverage: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(integration_displacement, mode=[0])
        vertices = cute.size(integration_displacement, mode=[1])
        motion_view: GMemRead[F32] = GMemRead(motion, alignment_bytes=4)
        columns_view: GMemRead[I32] = GMemRead(columns, alignment_bytes=4)
        integration_displacement_view: GMemRead[F32] = GMemRead(
            integration_displacement, alignment_bytes=4
        )
        integration_integers_view: GMemRead[I32] = GMemRead(
            integration_integers, alignment_bytes=4
        )
        rigid_curve_view: GMemWrite[F32] = GMemWrite(rigid_curve, alignment_bytes=4)
        rigid_points_view: GMemRead[F32] = GMemRead(rigid_points, alignment_bytes=4)
        search_data_coverage_view: GMemWrite[F32] = GMemWrite(
            search_data_coverage, alignment_bytes=4
        )
        self.kernel(
            motion_view,
            columns_view,
            integration_displacement_view,
            integration_integers_view,
            rigid_curve_view,
            rigid_points_view,
            search_data_coverage_view,
            vertices,
        ).launch(
            grid=(cute.ceil_div(vertices, 128), worlds, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        motion: GMemRead[F32],
        columns: GMemRead[I32],
        integration_displacement: GMemRead[F32],
        integration_integers: GMemRead[I32],
        rigid_curve: GMemWrite[F32],
        rigid_points: GMemRead[F32],
        search_data_coverage: GMemWrite[F32],
        vertices: Int32,
    ) -> None:
        _block, w = cute.arch.block_idx()[0:2]
        vertex = _block * 128 + cute.arch.thread_idx()[0]
        if vertex < vertices:
            owner = cutlass.Int32(
                integration_integers.load(
                    (
                        w,
                        cutlass.Int32(integration_integers.load((w, Field.vertex_body)))
                        + vertex,
                    )
                )
            )
            low, high, full = local_arrays(3)
            for k in cutlass.range_constexpr(3):
                low[k], high[k], full[k] = (0.0, 0.0, 0.0)
            if owner >= 0:
                point = vertex - cutlass.Int32(
                    integration_integers.load((w, Field.soft_vertex_count))
                )
                column = columns.load(owner)
                if column >= 0:
                    for k in cutlass.range_constexpr(3):
                        value = cutlass.Float32(motion.load((w, owner, k)))
                        lower = cutlass.Float32(value)
                        upper = cutlass.Float32(value)
                        for j in cutlass.range_constexpr(3):
                            coefficient = cutlass.Float32(
                                cutlass.Float32(motion.load((w, owner, 3 + 3 * j + k)))
                            )
                            coordinate = cutlass.Float32(
                                cutlass.Float32(rigid_points.load((point, j, w)))
                            )
                            lower = cute.math.fma(
                                coefficient,
                                coordinate,
                                lower,
                                rounding=cute.math.RoundingMode.DOWN,
                            )
                            upper = cute.math.fma(
                                coefficient,
                                coordinate,
                                upper,
                                rounding=cute.math.RoundingMode.UP,
                            )
                            value += coefficient * coordinate
                        low[k] = cute.math.add(
                            low[k],
                            min(lower, 0.0),
                            rounding=cute.math.RoundingMode.DOWN,
                        )
                        high[k] = cute.math.add(
                            high[k], max(upper, 0.0), rounding=cute.math.RoundingMode.UP
                        )
                        full[k] += value
            padding = cutlass.Float32(0.0)
            radius2 = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr(3):
                chord = cutlass.Float32(integration_displacement.load((w, vertex, k)))
                if owner >= 0:
                    padding = max(
                        padding,
                        max(
                            cute.math.add(
                                min(chord, 0.0),
                                -low[k],
                                rounding=cute.math.RoundingMode.UP,
                            ),
                            cute.math.add(
                                high[k],
                                -max(chord, 0.0),
                                rounding=cute.math.RoundingMode.UP,
                            ),
                        ),
                    )
                    radius = max(abs(low[k]), abs(high[k]))
                    radius2 = cute.math.fma(
                        radius, radius, radius2, rounding=cute.math.RoundingMode.UP
                    )
                else:
                    radius2 += chord * chord
                rigid_curve.store(full[k] if owner >= 0 else chord, (w, vertex, k))
                search_data_coverage.store(chord, (w, vertex, k))
            rigid_curve.store(0.0, (w, vertex, 3))
            radius_bound = nextafter(
                cute.math.sqrt(radius2), cutlass.Float32(3.402823e38)
            )
            rigid_curve.store(radius_bound, (w, vertex, 4))
            search_data_coverage.store(8.0 * padding, (w, vertex, 3))
            search_data_coverage.store(radius_bound, (w, vertex, 4))
