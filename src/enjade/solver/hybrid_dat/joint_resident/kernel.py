"""Resident joint propagation with grid-wide synchronization."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import (
    CuteKernel,
    GMemRead,
    GMemReadWrite,
    GMemWrite,
    KernelComponent,
    LaunchConfig,
)
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.common import grid_sync
from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.hybrid_dat.joint_commit.components import JointCommit, RunningFlags
from enjade.solver.hybrid_dat.joint_commit.spec import CommitSpec
from enjade.solver.hybrid_dat.joint_offer.common import JointOffer
from enjade.solver.hybrid_dat.joint_offer.components import (
    FactorMinimum,
    OfferCache,
    PackedHeaders,
)
from enjade.solver.hybrid_dat.joint_offer.spec import BLOCK_THREADS, OfferSpec
from enjade.solver.hybrid_dat.joint_resident.spec import ResidentSpec


class ResidentViews(KernelComponent[ResidentSpec]):
    def __init__(
        self,
        spec: ResidentSpec,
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
        integration_status: Addressable,
        running: Addressable,
        next_running: Addressable,
        accepted_soft: Addressable,
        factors: Addressable,
        integration_factors: CuteTensorLike,
        iteration_Caps: CuteTensorLike,
        declared_Bound: GMemRead[F32],
        declared_Budget: GMemReadWrite[F32],
        declared_JointNext: GMemReadWrite[F32],
        declared_JointPrevious: GMemReadWrite[F32],
        declared_Local: GMemRead[F32],
        declared_Raw: GMemRead[F32],
        declared_Rows: GMemRead[I32],
        declared_Scale: GMemRead[F32],
        declared_Soft: GMemRead[F32],
        declared_SoftId: GMemRead[I32],
        declared_Work: GMemReadWrite[I32],
        declared_candidates_Active: GMemRead[I32],
        declared_candidates_ActiveCount: GMemRead[I32],
        declared_candidates_Coefficients: GMemRead[F32],
        declared_candidates_I: GMemRead[I32],
        declared_integration_scalars: GMemRead[F32],
        declared_integration_status: GMemReadWrite[I32],
        declared_running: GMemReadWrite[I32],
        declared_next_running: GMemReadWrite[I32],
        declared_accepted_soft: GMemReadWrite[F32],
        declared_factors: GMemReadWrite[F32],
        declared_integration_factors: GMemReadWrite[F32],
        declared_iteration_Caps: GMemRead[F32],
    ) -> None:
        soft_count = cute.size(accepted_soft, mode=[1])
        offer_spec = OfferSpec(False, True)
        commit_spec = CommitSpec(spec.width)
        Bound_r: GMemRead[F32] = GMemRead(Bound, alignment_bytes=4)
        Budget_r: GMemRead[F32] = GMemRead(Budget, alignment_bytes=4)
        Budget_w: GMemWrite[F32] = GMemWrite(Budget, alignment_bytes=4)
        JointNext_r: GMemRead[F32] = GMemRead(JointNext, alignment_bytes=4)
        JointNext_w: GMemWrite[F32] = GMemWrite(JointNext, alignment_bytes=4)
        JointPrevious_r: GMemRead[F32] = GMemRead(JointPrevious, alignment_bytes=4)
        JointPrevious_rw: GMemReadWrite[F32] = GMemReadWrite(
            JointPrevious, alignment_bytes=4
        )
        Local_r: GMemRead[F32] = GMemRead(Local, alignment_bytes=4)
        Raw_r: GMemRead[F32] = GMemRead(Raw, alignment_bytes=4)
        Rows_r: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
        Scale_r: GMemRead[F32] = GMemRead(Scale, alignment_bytes=4)
        Soft_r: GMemRead[F32] = GMemRead(Soft, alignment_bytes=4)
        SoftId_r: GMemRead[I32] = GMemRead(SoftId, alignment_bytes=4)
        Work_rw: GMemReadWrite[I32] = GMemReadWrite(Work, alignment_bytes=4)
        candidates_Active_r: GMemRead[I32] = GMemRead(
            candidates_Active, alignment_bytes=4
        )
        candidates_ActiveCount_r: GMemRead[I32] = GMemRead(
            candidates_ActiveCount, alignment_bytes=4
        )
        candidates_Coefficients_r: GMemRead[F32] = GMemRead(
            candidates_Coefficients, alignment_bytes=4
        )
        candidates_I_r: GMemRead[I32] = GMemRead(candidates_I, alignment_bytes=4)
        integration_scalars_r: GMemRead[F32] = GMemRead(
            integration_scalars, alignment_bytes=4
        )
        integration_status_r: GMemRead[I32] = GMemRead(
            integration_status, alignment_bytes=4
        )
        integration_status_rw: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        running_r: GMemRead[I32] = GMemRead(running, alignment_bytes=4)
        running_rw: GMemReadWrite[I32] = GMemReadWrite(running, alignment_bytes=4)
        running_w: GMemWrite[I32] = GMemWrite(running, alignment_bytes=4)
        next_running_r: GMemRead[I32] = GMemRead(next_running, alignment_bytes=4)
        next_running_rw: GMemReadWrite[I32] = GMemReadWrite(
            next_running, alignment_bytes=4
        )
        next_running_w: GMemWrite[I32] = GMemWrite(next_running, alignment_bytes=4)
        accepted_soft_r: GMemRead[F32] = GMemRead(accepted_soft, alignment_bytes=4)
        accepted_soft_rw: GMemReadWrite[F32] = GMemReadWrite(
            accepted_soft, alignment_bytes=4
        )
        factors_r: GMemRead[F32] = GMemRead(factors, alignment_bytes=4)
        factors_rw: GMemReadWrite[F32] = GMemReadWrite(factors, alignment_bytes=4)
        integration_factors_w: GMemWrite[F32] = GMemWrite(
            integration_factors, alignment_bytes=4
        )
        iteration_Caps_r: GMemRead[F32] = GMemRead(iteration_Caps, alignment_bytes=4)
        JointNext_w2: GMemWrite[F32] = GMemWrite(JointNext, alignment_bytes=4)
        Budget_w2: GMemWrite[F32] = GMemWrite(Budget, alignment_bytes=4)
        JointPrevious_rw3: GMemReadWrite[F32] = GMemReadWrite(
            JointPrevious, alignment_bytes=4
        )
        JointPrevious_rw2: GMemReadWrite[F32] = GMemReadWrite(
            JointPrevious, alignment_bytes=4
        )
        Work_rw2: GMemReadWrite[I32] = GMemReadWrite(Work, alignment_bytes=4)
        integration_factors_w3: GMemWrite[F32] = GMemWrite(
            integration_factors, alignment_bytes=4
        )
        integration_factors_w2: GMemWrite[F32] = GMemWrite(
            integration_factors, alignment_bytes=4
        )
        integration_status_rw2: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        accepted_soft_rw2: GMemReadWrite[F32] = GMemReadWrite(
            accepted_soft, alignment_bytes=4
        )
        factors_rw2: GMemReadWrite[F32] = GMemReadWrite(factors, alignment_bytes=4)
        headers = PackedHeaders(
            offer_spec,
            candidates_I_r,
            candidates_I.iterator,
            cute.size(candidates_I, mode=[0]),
            cute.size(candidates_I, mode=[1]),
        )
        flags = StatusFlags(
            OwnerSpec(),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        minimum0 = FactorMinimum(
            offer_spec,
            factors_rw,
            factors.iterator,
            cutlass.Int64(factors.stride[0]),
            cutlass.Int64(factors.stride[1]),
        )
        offer0 = JointOffer(
            offer_spec,
            Bound_r,
            Budget_r,
            JointNext_w,
            JointPrevious_r,
            Local_r,
            Raw_r,
            Rows_r,
            Scale_r,
            Soft_r,
            SoftId_r,
            candidates_Active_r,
            candidates_ActiveCount_r,
            candidates_Coefficients_r,
            headers.view,
            integration_scalars_r,
            integration_status_r,
            running_r,
            next_running_w,
            accepted_soft_r,
            minimum0,
        )
        next_flags0 = RunningFlags(
            commit_spec,
            next_running_rw,
            next_running.iterator,
            cutlass.Int64(next_running.stride[0]),
        )
        commit0 = JointCommit(
            commit_spec,
            Bound_r,
            Budget_w,
            JointNext_r,
            JointPrevious_rw,
            Raw_r,
            Rows_r,
            Scale_r,
            Soft_r,
            SoftId_r,
            Work_rw,
            candidates_I_r,
            integration_factors_w,
            integration_scalars_r,
            integration_status_rw,
            iteration_Caps_r,
            running_r,
            accepted_soft_rw,
            factors_r,
            next_flags0,
            flags,
            soft_count,
        )
        minimum1 = FactorMinimum(
            offer_spec,
            accepted_soft_rw2,
            accepted_soft.iterator,
            cutlass.Int64(accepted_soft.stride[0]),
            cutlass.Int64(accepted_soft.stride[1]),
        )
        offer1 = JointOffer(
            offer_spec,
            Bound_r,
            Budget_r,
            JointNext_w2,
            JointPrevious_r,
            Local_r,
            Raw_r,
            Rows_r,
            Scale_r,
            Soft_r,
            SoftId_r,
            candidates_Active_r,
            candidates_ActiveCount_r,
            candidates_Coefficients_r,
            headers.view,
            integration_scalars_r,
            integration_status_r,
            next_running_r,
            running_w,
            factors_r,
            minimum1,
        )
        next_flags1 = RunningFlags(
            commit_spec, running_rw, running.iterator, cutlass.Int64(running.stride[0])
        )
        commit1 = JointCommit(
            commit_spec,
            Bound_r,
            Budget_w2,
            JointNext_r,
            JointPrevious_rw2,
            Raw_r,
            Rows_r,
            Scale_r,
            Soft_r,
            SoftId_r,
            Work_rw2,
            candidates_I_r,
            integration_factors_w2,
            integration_scalars_r,
            integration_status_rw2,
            iteration_Caps_r,
            next_running_r,
            factors_rw2,
            accepted_soft_r,
            next_flags1,
            flags,
            soft_count,
        )
        super().__init__(
            spec,
            declared_Bound,
            declared_Budget,
            declared_JointNext,
            declared_JointPrevious,
            declared_Local,
            declared_Raw,
            declared_Rows,
            declared_Scale,
            declared_Soft,
            declared_SoftId,
            declared_Work,
            declared_candidates_Active,
            declared_candidates_ActiveCount,
            declared_candidates_Coefficients,
            declared_candidates_I,
            declared_integration_scalars,
            declared_integration_status,
            declared_running,
            declared_next_running,
            declared_accepted_soft,
            declared_factors,
            declared_integration_factors,
            declared_iteration_Caps,
            offer0,
            offer1,
            commit0,
            commit1,
            Rows_r,
            candidates_ActiveCount_r,
            JointPrevious_rw3,
            integration_factors_w3,
            iteration_Caps_r,
            running_r,
            integration_status_r,
            soft_count,
        )
        self.offer0 = offer0
        self.offer1 = offer1
        self.commit0 = commit0
        self.commit1 = commit1
        self.Rows_r = Rows_r
        self.candidates_ActiveCount_r = candidates_ActiveCount_r
        self.JointPrevious_rw3 = JointPrevious_rw3
        self.integration_factors_w3 = integration_factors_w3
        self.iteration_Caps_r = iteration_Caps_r
        self.running_r = running_r
        self.integration_status_r = integration_status_r
        self.soft_count = soft_count


@variants(*(ResidentSpec(width) for width in (128, 256, 512, 1024)))
@aot_kernel("model_joint_block_resident")
class ResidentKernel(CuteKernel[ResidentSpec]):
    @classmethod
    def default_spec(cls) -> ResidentSpec:
        return ResidentSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_resident",
            tensors=(
                SymbolicTensorSpec(
                    "Bound",
                    "float32",
                    (SymDim("Bound0"), SymDim("Bound1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Budget",
                    "float32",
                    (SymDim("Budget0"), SymDim("Budget1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "JointNext",
                    "float32",
                    (SymDim("JointNext0"), SymDim("JointNext1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "JointPrevious",
                    "float32",
                    (SymDim("JointPrevious0"), SymDim("JointPrevious1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Local",
                    "float32",
                    (SymDim("Local0"), SymDim("Local1"), SymDim("Local2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Raw",
                    "float32",
                    (SymDim("Raw0"), SymDim("Raw1"), SymDim("Raw2")),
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
                    (SymDim("Scale0"), SymDim("Scale1"), SymDim("Scale2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Soft",
                    "float32",
                    (SymDim("Soft0"), SymDim("Soft1"), SymDim("Soft2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "SoftId",
                    "int32",
                    (SymDim("SoftId0"), SymDim("SoftId1"), SymDim("SoftId2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Work",
                    "int32",
                    (SymDim("Work0"), SymDim("Work1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "candidates_Active",
                    "int32",
                    (SymDim("candidates_Active0"), SymDim("candidates_Active1")),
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
                    (SymDim("candidates_I0"), SymDim("candidates_I1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_scalars",
                    "float32",
                    (SymDim("integration_scalars0"), SymDim("integration_scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integration_status",
                    "int32",
                    (SymDim("integration_status0"), SymDim("integration_status1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "running",
                    "int32",
                    (SymDim("running0"),),
                    4,
                    "readwrite",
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
                    (SymDim("accepted_soft0"), SymDim("accepted_soft1")),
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
                    "integration_factors",
                    "float32",
                    (SymDim("integration_factors0"), SymDim("integration_factors1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "iteration_Caps",
                    "float32",
                    (SymDim("iteration_Caps0"), SymDim("iteration_Caps1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int) -> LaunchConfig:
        return LaunchConfig(grid=(jobs + 1, 1, 1), block=(self.spec.width, 1, 1))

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
        integration_status: Addressable,
        running: Addressable,
        next_running: Addressable,
        accepted_soft: Addressable,
        factors: Addressable,
        nq: Int32,
        jobs: Int32,
        integration_factors: CuteTensorLike,
        iteration_Caps: CuteTensorLike,
        passes: Int32,
        stream: CuteStreamLike,
    ) -> None:
        declared_Bound: GMemRead[F32] = GMemRead(Bound, alignment_bytes=4)
        declared_Budget: GMemReadWrite[F32] = GMemReadWrite(Budget, alignment_bytes=4)
        declared_JointNext: GMemReadWrite[F32] = GMemReadWrite(
            JointNext, alignment_bytes=4
        )
        declared_JointPrevious: GMemReadWrite[F32] = GMemReadWrite(
            JointPrevious, alignment_bytes=4
        )
        declared_Local: GMemRead[F32] = GMemRead(Local, alignment_bytes=4)
        declared_Raw: GMemRead[F32] = GMemRead(Raw, alignment_bytes=4)
        declared_Rows: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
        declared_Scale: GMemRead[F32] = GMemRead(Scale, alignment_bytes=4)
        declared_Soft: GMemRead[F32] = GMemRead(Soft, alignment_bytes=4)
        declared_SoftId: GMemRead[I32] = GMemRead(SoftId, alignment_bytes=4)
        declared_Work: GMemReadWrite[I32] = GMemReadWrite(Work, alignment_bytes=4)
        declared_candidates_Active: GMemRead[I32] = GMemRead(
            candidates_Active, alignment_bytes=4
        )
        declared_candidates_ActiveCount: GMemRead[I32] = GMemRead(
            candidates_ActiveCount, alignment_bytes=4
        )
        declared_candidates_Coefficients: GMemRead[F32] = GMemRead(
            candidates_Coefficients, alignment_bytes=4
        )
        declared_candidates_I: GMemRead[I32] = GMemRead(candidates_I, alignment_bytes=4)
        declared_integration_scalars: GMemRead[F32] = GMemRead(
            integration_scalars, alignment_bytes=4
        )
        declared_integration_status: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        declared_running: GMemReadWrite[I32] = GMemReadWrite(running, alignment_bytes=4)
        declared_next_running: GMemReadWrite[I32] = GMemReadWrite(
            next_running, alignment_bytes=4
        )
        declared_accepted_soft: GMemReadWrite[F32] = GMemReadWrite(
            accepted_soft, alignment_bytes=4
        )
        declared_factors: GMemReadWrite[F32] = GMemReadWrite(factors, alignment_bytes=4)
        declared_integration_factors: GMemReadWrite[F32] = GMemReadWrite(
            integration_factors, alignment_bytes=4
        )
        declared_iteration_Caps: GMemRead[F32] = GMemRead(
            iteration_Caps, alignment_bytes=4
        )
        state = ResidentViews(
            self.spec,
            Bound,
            Budget,
            JointNext,
            JointPrevious,
            Local,
            Raw,
            Rows,
            Scale,
            Soft,
            SoftId,
            Work,
            candidates_Active,
            candidates_ActiveCount,
            candidates_Coefficients,
            candidates_I,
            integration_scalars,
            integration_status,
            running,
            next_running,
            accepted_soft,
            factors,
            integration_factors,
            iteration_Caps,
            declared_Bound,
            declared_Budget,
            declared_JointNext,
            declared_JointPrevious,
            declared_Local,
            declared_Raw,
            declared_Rows,
            declared_Scale,
            declared_Soft,
            declared_SoftId,
            declared_Work,
            declared_candidates_Active,
            declared_candidates_ActiveCount,
            declared_candidates_Coefficients,
            declared_candidates_I,
            declared_integration_scalars,
            declared_integration_status,
            declared_running,
            declared_next_running,
            declared_accepted_soft,
            declared_factors,
            declared_integration_factors,
            declared_iteration_Caps,
        )
        self.kernel(state, nq, jobs, passes).launch(
            grid=(jobs + 1, 1, 1),
            block=(self.spec.width, 1, 1),
            cooperative=self.spec.width == BLOCK_THREADS,
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state: ResidentViews,
        nq: Int32,
        jobs: Int32,
        passes: Int32,
    ) -> None:
        mem = cutlass.utils.SmemAllocator()
        records = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
        limits = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
        keys = mem.allocate_tensor(cutlass.Int32, cute.make_layout((BLOCK_THREADS,)), 4)
        heads = mem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), 4)
        cache = OfferCache(OfferSpec(False, True), records, limits, keys, heads)
        step = cutlass.Int32(0)
        if (
            state.soft_count > 0
            and state.Rows_r.load(0) == 0
            and state.candidates_ActiveCount_r.load(0) == 0
        ):
            idx = cute.arch.block_idx()[0] * self.spec.width + cute.arch.thread_idx()[0]
            if idx < nq:
                state.JointPrevious_rw3.store(1.0, (0, idx))
            for v in cutlass.range(
                idx, state.soft_count, self.spec.width * cute.arch.grid_dim()[0]
            ):
                state.integration_factors_w3.store(
                    state.iteration_Caps_r.load((0, v)), (0, v)
                )
            step = passes
        while (
            step < passes
            and state.running_r.load(0) != 0
            and state.integration_status_r.load((0, 2)) == 0
        ):
            for phase in cutlass.range_constexpr(2):
                if cutlass.const_expr(phase == 0):
                    state.offer0.run(nq, jobs, cache, step + phase == 0)
                else:
                    state.offer1.run(nq, jobs, cache, step + phase == 0)
                if cutlass.const_expr(self.spec.width == BLOCK_THREADS):
                    grid_sync()
                else:
                    cute.arch.sync_threads()
                if cutlass.const_expr(phase == 0):
                    state.commit0.apply(nq, jobs + 1)
                else:
                    state.commit1.apply(nq, jobs + 1)
                if cutlass.const_expr(self.spec.width == BLOCK_THREADS):
                    grid_sync()
                else:
                    cute.arch.sync_threads()
            step += 2
