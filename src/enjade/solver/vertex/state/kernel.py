"""Point trial and anchor transitions for each world."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.solver.vertex.state.common import update_state_point
from enjade.solver.vertex.state.spec import PointStateSpec


@aot_kernel("solver_dual_state_dual_state")
@variants(
    PointStateSpec(1, 128),
    PointStateSpec(5, 128),
    PointStateSpec(2, 128),
    PointStateSpec(3, 128),
    PointStateSpec(4, 128),
)
class PointStateKernel(CuteKernel[PointStateSpec]):
    @classmethod
    def default_spec(cls) -> PointStateSpec:
        return PointStateSpec(1, 128)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_dual_state_dual_state",
            tensors=(
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_aligned",
                    "float32",
                    (
                        SymDim("integration_aligned0"),
                        SymDim("integration_aligned1"),
                        SymDim("integration_aligned2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_anchor",
                    "float32",
                    (
                        SymDim("integration_anchor0"),
                        SymDim("integration_anchor1"),
                        SymDim("integration_anchor2"),
                    ),
                    4,
                    "readwrite",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_factors",
                    "float32",
                    (
                        SymDim("integration_factors0"),
                        SymDim("integration_factors1"),
                    ),
                    4,
                    "readwrite",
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
                    "integration_positions",
                    "float32",
                    (
                        SymDim("integration_positions0"),
                        SymDim("integration_positions1"),
                        SymDim("integration_positions2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_scalars",
                    "float32",
                    (
                        SymDim("integration_scalars0"),
                        SymDim("integration_scalars1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_status",
                    "int32",
                    (
                        SymDim("integration_status0"),
                        SymDim("integration_status1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_target",
                    "float32",
                    (
                        SymDim("integration_target0"),
                        SymDim("integration_target1"),
                        SymDim("integration_target2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_trial",
                    "float32",
                    (
                        SymDim("integration_trial0"),
                        SymDim("integration_trial1"),
                        SymDim("integration_trial2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_velocity",
                    "float32",
                    (
                        SymDim("integration_velocity0"),
                        SymDim("integration_velocity1"),
                        SymDim("integration_velocity2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "plane_table",
                    "float32",
                    (
                        SymDim("plane_table0"),
                        SymDim("plane_table1"),
                        SymDim("plane_table2"),
                    ),
                    4,
                    "read",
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
        diagnostic: CuteTensorLike,
        integration_aligned: CuteTensorLike,
        integration_anchor: CuteTensorLike,
        integration_displacement: CuteTensorLike,
        integration_factors: CuteTensorLike,
        integration_integers: CuteTensorLike,
        integration_positions: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        integration_target: CuteTensorLike,
        integration_trial: CuteTensorLike,
        integration_velocity: CuteTensorLike,
        plane_table: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        vertices = cute.size(integration_positions, mode=[1])
        worlds = cute.size(integration_positions, mode=[0])
        plane_count = cute.size(plane_table, mode=[1])
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        integration_aligned_view: GMemWrite[F32] = GMemWrite(
            integration_aligned, alignment_bytes=4
        )
        integration_anchor_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_anchor, alignment_bytes=4
        )
        integration_displacement_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_displacement, alignment_bytes=4
        )
        integration_factors_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_factors, alignment_bytes=4
        )
        integration_integers_view: GMemRead[I32] = GMemRead(
            integration_integers, alignment_bytes=4
        )
        integration_positions_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_positions, alignment_bytes=4
        )
        integration_scalars_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        integration_target_view: GMemRead[F32] = GMemRead(
            integration_target, alignment_bytes=4
        )
        integration_trial_view: GMemReadWrite[F32] = GMemReadWrite(
            integration_trial, alignment_bytes=4
        )
        integration_velocity_view: GMemWrite[F32] = GMemWrite(
            integration_velocity, alignment_bytes=4
        )
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        flags = StatusFlags(
            self.spec,
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        self.kernel(
            diagnostic_view,
            integration_aligned_view,
            integration_anchor_view,
            integration_displacement_view,
            integration_factors_view,
            integration_integers_view,
            integration_positions_view,
            integration_scalars_view,
            integration_status_view,
            integration_target_view,
            integration_trial_view,
            integration_velocity_view,
            plane_table_view,
            flags,
            vertices,
            plane_count,
        ).launch(
            grid=(cute.ceil_div(vertices, 128), worlds, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        diagnostic: GMemRead[I32],
        integration_aligned: GMemWrite[F32],
        integration_anchor: GMemReadWrite[F32],
        integration_displacement: GMemReadWrite[F32],
        integration_factors: GMemReadWrite[F32],
        integration_integers: GMemRead[I32],
        integration_positions: GMemReadWrite[F32],
        integration_scalars: GMemReadWrite[F32],
        integration_status: GMemReadWrite[I32],
        integration_target: GMemRead[F32],
        integration_trial: GMemReadWrite[F32],
        integration_velocity: GMemWrite[F32],
        plane_table: GMemRead[F32],
        flags: StatusFlags[PointStateSpec],
        vertices: Int32,
        plane_count: Int32,
    ) -> None:
        block, world, _ = cute.arch.block_idx()
        vertex = block * 128 + cute.arch.thread_idx()[0]
        if vertex < vertices:
            update_state_point(
                self.spec.mode,
                vertex,
                world,
                diagnostic,
                integration_aligned,
                integration_anchor,
                integration_displacement,
                integration_factors,
                integration_integers,
                integration_positions,
                integration_scalars,
                integration_status,
                integration_target,
                integration_trial,
                integration_velocity,
                plane_table,
                plane_count,
                flags,
            )
