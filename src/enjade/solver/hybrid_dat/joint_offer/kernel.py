"""Distributed conservative joint and point offer propagation."""

from cutlass.cute import Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.spec import Addressable
from enjade.solver.hybrid_dat.joint_offer.common import JointOffer
from enjade.solver.hybrid_dat.joint_offer.components import (
    FactorMinimum,
    OfferCache,
    PackedHeaders,
)
from enjade.solver.hybrid_dat.joint_offer.spec import BLOCK_THREADS, OfferSpec


@aot_kernel("model_joint_block_propagate")
class PropagateKernel(CuteKernel[OfferSpec]):
    @classmethod
    def default_spec(cls) -> OfferSpec:
        return OfferSpec(False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_propagate",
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
                    "read",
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
                    "write",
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Local",
                    "float32",
                    (
                        SymDim("Local0"),
                        SymDim("Local1"),
                        SymDim("Local2"),
                    ),
                    4,
                    "read",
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
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "candidates_Active",
                    "int32",
                    (
                        SymDim("candidates_Active0"),
                        SymDim("candidates_Active1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "candidates_ActiveCount",
                    "int32",
                    (SymDim("candidates_ActiveCount0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "candidates_Coefficients",
                    "float32",
                    (
                        SymDim("candidates_Coefficients0"),
                        SymDim("candidates_Coefficients1"),
                        SymDim("candidates_Coefficients2"),
                    ),
                    4,
                    "read",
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
                    "write",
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
                    "read",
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
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, soft_count: int, jobs: int) -> LaunchConfig:
        assert worlds > 0 and jobs > 0
        return LaunchConfig(
            grid=(1 + (jobs if soft_count > 0 else 0), worlds, 1),
            block=(BLOCK_THREADS, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Bound: CuteTensorLike,
        Budget: CuteTensorLike,
        JointNext: CuteTensorLike,
        JointPrevious: CuteTensorLike,
        Local: CuteTensorLike,
        Raw: CuteTensorLike,
        Rows: CuteTensorLike,
        Scale: CuteTensorLike,
        Soft: CuteTensorLike,
        SoftId: CuteTensorLike,
        Work: CuteTensorLike,
        candidates_Active: CuteTensorLike,
        candidates_ActiveCount: CuteTensorLike,
        candidates_Coefficients: CuteTensorLike,
        candidates_I: Addressable,
        integration_scalars: CuteTensorLike,
        integration_status: CuteTensorLike,
        running: CuteTensorLike,
        next_running: CuteTensorLike,
        accepted_soft: CuteTensorLike,
        factors: Addressable,
        nq: Int32,
        jobs: Int32,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(Local, mode=[0])
        soft_count = cute.size(accepted_soft, mode=[1])
        header_worlds = cute.size(candidates_I, mode=[0])
        header_width = cute.size(candidates_I, mode=[1])
        running_worlds = cute.size(running, mode=[0])
        Bound_view: GMemRead[F32] = GMemRead(Bound, alignment_bytes=4)
        Budget_view: GMemRead[F32] = GMemRead(Budget, alignment_bytes=4)
        JointNext_view: GMemWrite[F32] = GMemWrite(JointNext, alignment_bytes=4)
        JointPrevious_view: GMemRead[F32] = GMemRead(JointPrevious, alignment_bytes=4)
        Local_view: GMemRead[F32] = GMemRead(Local, alignment_bytes=4)
        Raw_view: GMemRead[F32] = GMemRead(Raw, alignment_bytes=4)
        Rows_view: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
        Scale_view: GMemRead[F32] = GMemRead(Scale, alignment_bytes=4)
        Soft_view: GMemRead[F32] = GMemRead(Soft, alignment_bytes=4)
        SoftId_view: GMemRead[I32] = GMemRead(SoftId, alignment_bytes=4)
        Work_view: GMemRead[I32] = GMemRead(Work, alignment_bytes=4)
        candidates_Active_view: GMemRead[I32] = GMemRead(
            candidates_Active, alignment_bytes=4
        )
        candidates_ActiveCount_view: GMemRead[I32] = GMemRead(
            candidates_ActiveCount, alignment_bytes=4
        )
        candidates_Coefficients_view: GMemRead[F32] = GMemRead(
            candidates_Coefficients, alignment_bytes=4
        )
        candidates_I_view: GMemRead[I32] = GMemRead(candidates_I, alignment_bytes=4)
        integration_scalars_view: GMemRead[F32] = GMemRead(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemRead[I32] = GMemRead(
            integration_status, alignment_bytes=4
        )
        running_view: GMemRead[I32] = GMemRead(running, alignment_bytes=4)
        next_running_view: GMemWrite[I32] = GMemWrite(next_running, alignment_bytes=4)
        accepted_soft_view: GMemRead[F32] = GMemRead(accepted_soft, alignment_bytes=4)
        factors_view: GMemReadWrite[F32] = GMemReadWrite(factors, alignment_bytes=4)
        headers = PackedHeaders(
            self.spec,
            candidates_I_view,
            candidates_I.iterator,
            header_worlds,
            header_width,
        )
        factor_min = FactorMinimum(
            self.spec,
            factors_view,
            factors.iterator,
            cutlass.Int64(factors.stride[0]),
            cutlass.Int64(factors.stride[1]),
        )
        offer = JointOffer(
            self.spec,
            Bound_view,
            Budget_view,
            JointNext_view,
            JointPrevious_view,
            Local_view,
            Raw_view,
            Rows_view,
            Scale_view,
            Soft_view,
            SoftId_view,
            candidates_Active_view,
            candidates_ActiveCount_view,
            candidates_Coefficients_view,
            headers.view,
            integration_scalars_view,
            integration_status_view,
            running_view,
            next_running_view,
            accepted_soft_view,
            factor_min,
        )
        blocks = 1 + (jobs if soft_count > 0 else 0)
        self.kernel(
            offer,
            Work_view,
            running_view,
            integration_status_view,
            nq,
            jobs,
            handle,
            running_worlds,
        ).launch(grid=(blocks, worlds, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        offer: JointOffer,
        Work: GMemRead[I32],
        running: GMemRead[I32],
        status: GMemRead[I32],
        nq: Int32,
        jobs: Int32,
        handle: Int64,
        worlds: Int32,
    ) -> None:
        block, world, _ = cute.arch.block_idx()
        if handle != 0 and block == 0 and world == 0 and cute.arch.thread_idx()[0] == 0:
            active = cutlass.Boolean(False)
            for w in cutlass.range(worlds):
                active = active or (running.load(w) != 0 and status.load((w, 2)) == 0)
            set_conditional(cutlass.Uint64(handle), cutlass.Uint32(active))
        records = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
        limits = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        mem = cutlass.utils.SmemAllocator()
        keys = mem.allocate_tensor(cutlass.Int32, cute.make_layout((BLOCK_THREADS,)), 4)
        heads = mem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), 4)
        cache = OfferCache(self.spec, records, limits, keys, heads)
        offer.run(nq, jobs, cache, cutlass.Boolean(True))
