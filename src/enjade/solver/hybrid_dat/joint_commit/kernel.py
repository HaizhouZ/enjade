"""Commit the bounded joint and point fractions for one iteration."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.hybrid_dat.joint_commit.components import JointCommit, RunningFlags
from enjade.solver.hybrid_dat.joint_commit.spec import CommitSpec


@aot_kernel("model_joint_block_finish")
class JointFinishKernel(CuteKernel[CommitSpec]):
    @classmethod
    def default_spec(cls) -> CommitSpec:
        return CommitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_finish",
            tensors=(
                SymbolicTensorSpec(
                    "Bound",
                    "float32",
                    (
                        SymDim("Bound0"),
                        SymDim("Bound1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Budget",
                    "float32",
                    (
                        SymDim("Budget0"),
                        SymDim("Budget1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "JointNext",
                    "float32",
                    (
                        SymDim("JointNext0"),
                        SymDim("JointNext1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "JointPrevious",
                    "float32",
                    (
                        SymDim("JointPrevious0"),
                        SymDim("JointPrevious1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Raw",
                    "float32",
                    (
                        SymDim("Raw0"),
                        SymDim("Raw1"),
                        SymDim("Raw2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (SymDim("Rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Scale",
                    "float32",
                    (
                        SymDim("Scale0"),
                        SymDim("Scale1"),
                        SymDim("Scale2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Soft",
                    "float32",
                    (
                        SymDim("Soft0"),
                        SymDim("Soft1"),
                        SymDim("Soft2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "SoftId",
                    "int32",
                    (
                        SymDim("SoftId0"),
                        SymDim("SoftId1"),
                        SymDim("SoftId2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Work",
                    "int32",
                    (
                        SymDim("Work0"),
                        SymDim("Work1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "candidates_I",
                    "int32",
                    (
                        SymDim("candidates_I0"),
                        SymDim("candidates_I1"),
                    ),
                    4,
                    "read",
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
                    "write",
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
                    "read",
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
                    "iteration_Caps",
                    "float32",
                    (
                        SymDim("iteration_Caps0"),
                        SymDim("iteration_Caps1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "running",
                    "int32",
                    (SymDim("running0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "next_running",
                    "int32",
                    (SymDim("next_running0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "accepted_soft",
                    "float32",
                    (
                        SymDim("accepted_soft0"),
                        SymDim("accepted_soft1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "factors",
                    "float32",
                    (
                        SymDim("factors0"),
                        SymDim("factors1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, jobs: int) -> LaunchConfig:
        assert worlds > 0 and jobs > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        Bound: CuteTensorLike,
        Budget: CuteTensorLike,
        JointNext: CuteTensorLike,
        JointPrevious: CuteTensorLike,
        Raw: CuteTensorLike,
        Rows: CuteTensorLike,
        Scale: CuteTensorLike,
        Soft: CuteTensorLike,
        SoftId: CuteTensorLike,
        Work: CuteTensorLike,
        candidates_I: CuteTensorLike,
        integration_factors: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        iteration_Caps: CuteTensorLike,
        running: CuteTensorLike,
        next_running: Addressable,
        accepted_soft: CuteTensorLike,
        factors: CuteTensorLike,
        nq: Int32,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(Raw, mode=[0])
        soft_count = cute.size(accepted_soft, mode=[1])
        Bound_view: GMemRead[F32] = GMemRead(Bound, alignment_bytes=4)
        Budget_view: GMemWrite[F32] = GMemWrite(Budget, alignment_bytes=4)
        JointNext_view: GMemRead[F32] = GMemRead(JointNext, alignment_bytes=4)
        JointPrevious_view: GMemReadWrite[F32] = GMemReadWrite(
            JointPrevious, alignment_bytes=4
        )
        Raw_view: GMemRead[F32] = GMemRead(Raw, alignment_bytes=4)
        Rows_view: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
        Scale_view: GMemRead[F32] = GMemRead(Scale, alignment_bytes=4)
        Soft_view: GMemRead[F32] = GMemRead(Soft, alignment_bytes=4)
        SoftId_view: GMemRead[I32] = GMemRead(SoftId, alignment_bytes=4)
        Work_view: GMemReadWrite[I32] = GMemReadWrite(Work, alignment_bytes=4)
        candidates_I_view: GMemRead[I32] = GMemRead(candidates_I, alignment_bytes=4)
        integration_factors_view: GMemWrite[F32] = GMemWrite(
            integration_factors, alignment_bytes=4
        )
        integration_scalars_view: GMemRead[F32] = GMemRead(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        iteration_Caps_view: GMemRead[F32] = GMemRead(iteration_Caps, alignment_bytes=4)
        running_view: GMemRead[I32] = GMemRead(running, alignment_bytes=4)
        next_running_view: GMemReadWrite[I32] = GMemReadWrite(
            next_running, alignment_bytes=4
        )
        accepted_soft_view: GMemReadWrite[F32] = GMemReadWrite(
            accepted_soft, alignment_bytes=4
        )
        factors_view: GMemRead[F32] = GMemRead(factors, alignment_bytes=4)
        flags = StatusFlags(
            OwnerSpec(),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        next_flags = RunningFlags(
            self.spec,
            next_running_view,
            next_running.iterator,
            cutlass.Int64(next_running.stride[0]),
        )
        commit = JointCommit(
            self.spec,
            Bound_view,
            Budget_view,
            JointNext_view,
            JointPrevious_view,
            Raw_view,
            Rows_view,
            Scale_view,
            Soft_view,
            SoftId_view,
            Work_view,
            candidates_I_view,
            integration_factors_view,
            integration_scalars_view,
            integration_status_view,
            iteration_Caps_view,
            running_view,
            accepted_soft_view,
            factors_view,
            next_flags,
            flags,
            soft_count,
        )
        self.kernel(commit, nq, jobs).launch(
            grid=(jobs, worlds, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, commit: JointCommit, nq: Int32, jobs: Int32) -> None:
        commit.apply(nq, jobs)
