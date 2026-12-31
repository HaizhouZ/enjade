"""Primal joint basis solve and conservative point propagation."""

from cutlass.cute import Boolean, Int32, Int64
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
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

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.spec import Addressable
from enjade.solver.hybrid_dat.joint_offer.common import JointOffer
from enjade.solver.hybrid_dat.joint_offer.components import (
    FactorMinimum,
    OfferCache,
    PackedHeaders,
)
from enjade.solver.hybrid_dat.joint_offer.spec import BLOCK_THREADS, OfferSpec
from enjade.solver.hybrid_dat.joint_primal.common import PrimalAlgebra, PrimalScratch
from enjade.solver.hybrid_dat.joint_primal.spec import PrimalSpec


class PrimalViews(KernelComponent[PrimalSpec]):
    def __init__(
        self,
        spec: PrimalSpec,
        Basis: CuteTensorLike,
        BasisBudget: CuteTensorLike,
        BasisInverse: CuteTensorLike,
        Bound: CuteTensorLike,
        Budget: Addressable,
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
        declared_Basis: GMemReadWrite[I32],
        declared_BasisBudget: GMemReadWrite[F32],
        declared_BasisInverse: GMemReadWrite[F32],
        declared_Bound: GMemRead[F32],
        declared_Budget: GMemRead[F32],
        declared_JointNext: GMemReadWrite[F32],
        declared_JointPrevious: GMemRead[F32],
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
        declared_integration_status: GMemRead[I32],
        declared_running: GMemRead[I32],
        declared_next_running: GMemReadWrite[I32],
        declared_accepted_soft: GMemRead[F32],
        declared_factors: GMemReadWrite[F32],
    ) -> None:
        Bound_r: GMemRead[F32] = GMemRead(Bound, alignment_bytes=4)
        Budget_r: GMemRead[F32] = GMemRead(Budget, alignment_bytes=4)
        JointNext_w: GMemWrite[F32] = GMemWrite(JointNext, alignment_bytes=4)
        JointPrevious_r: GMemRead[F32] = GMemRead(JointPrevious, alignment_bytes=4)
        Local_r: GMemRead[F32] = GMemRead(Local, alignment_bytes=4)
        Raw_r: GMemRead[F32] = GMemRead(Raw, alignment_bytes=4)
        Rows_r: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
        Scale_r: GMemRead[F32] = GMemRead(Scale, alignment_bytes=4)
        Soft_r: GMemRead[F32] = GMemRead(Soft, alignment_bytes=4)
        SoftId_r: GMemRead[I32] = GMemRead(SoftId, alignment_bytes=4)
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
        running_r: GMemRead[I32] = GMemRead(running, alignment_bytes=4)
        next_running_w: GMemWrite[I32] = GMemWrite(next_running, alignment_bytes=4)
        accepted_soft_r: GMemRead[F32] = GMemRead(accepted_soft, alignment_bytes=4)
        factors_rw: GMemReadWrite[F32] = GMemReadWrite(factors, alignment_bytes=4)
        # The original body solver indexes Budget as a packed flat row per world.
        width = cute.size(Budget, mode=[1])
        packed = cute.make_tensor(
            Budget.iterator,
            cute.make_layout((cute.size(Budget, mode=[0]), width), stride=(width, 1)),
        )
        packed_budget: GMemRead[F32] = GMemRead(packed, alignment_bytes=4)
        offer_spec = OfferSpec(True, False)
        headers = PackedHeaders(
            offer_spec,
            candidates_I_r,
            candidates_I.iterator,
            cute.size(candidates_I, mode=[0]),
            cute.size(candidates_I, mode=[1]),
        )
        minimum = FactorMinimum(
            offer_spec,
            factors_rw,
            factors.iterator,
            cutlass.Int64(factors.stride[0]),
            cutlass.Int64(factors.stride[1]),
        )
        offer = JointOffer(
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
            minimum,
        )
        direct_Basis: GMemReadWrite[I32] = GMemReadWrite(Basis, alignment_bytes=4)
        direct_BasisBudget: GMemReadWrite[F32] = GMemReadWrite(
            BasisBudget, alignment_bytes=4
        )
        direct_BasisInverse: GMemReadWrite[F32] = GMemReadWrite(
            BasisInverse, alignment_bytes=4
        )
        direct_JointNext: GMemReadWrite[F32] = GMemReadWrite(
            JointNext, alignment_bytes=4
        )
        direct_Work: GMemReadWrite[I32] = GMemReadWrite(Work, alignment_bytes=4)
        direct_next_running: GMemReadWrite[I32] = GMemReadWrite(
            next_running, alignment_bytes=4
        )
        super().__init__(
            spec,
            declared_Basis,
            declared_BasisBudget,
            declared_BasisInverse,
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
            offer,
            packed_budget,
            direct_Basis,
            direct_BasisBudget,
            direct_BasisInverse,
            direct_JointNext,
            direct_Work,
            direct_next_running,
            JointPrevious_r,
            Local_r,
            Rows_r,
            Scale_r,
            SoftId_r,
            candidates_I_r,
            integration_scalars_r,
            running_r,
            integration_status_r,
        )
        self.offer = offer
        self.packed_budget = packed_budget
        self.direct_Basis = direct_Basis
        self.direct_BasisBudget = direct_BasisBudget
        self.direct_BasisInverse = direct_BasisInverse
        self.direct_JointNext = direct_JointNext
        self.direct_Work = direct_Work
        self.direct_next_running = direct_next_running
        self.JointPrevious_r = JointPrevious_r
        self.Local_r = Local_r
        self.Rows_r = Rows_r
        self.Scale_r = Scale_r
        self.SoftId_r = SoftId_r
        self.candidates_I_r = candidates_I_r
        self.integration_scalars_r = integration_scalars_r
        self.running_r = running_r
        self.integration_status_r = integration_status_r


@aot_kernel("model_joint_block_primal_propagate")
class PrimalKernel(CuteKernel[PrimalSpec]):
    @classmethod
    def default_spec(cls) -> PrimalSpec:
        return PrimalSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_primal_propagate",
            tensors=(
                SymbolicTensorSpec(
                    "Basis",
                    "int32",
                    (SymDim("Basis0"), SymDim("Basis1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "BasisBudget",
                    "float32",
                    (SymDim("BasisBudget0"), SymDim("BasisBudget1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "BasisInverse",
                    "float32",
                    (
                        SymDim("BasisInverse0"),
                        SymDim("BasisInverse1"),
                        SymDim("BasisInverse2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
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
                    "read",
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
                    "read",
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
                    (SymDim("accepted_soft0"), SymDim("accepted_soft1")),
                    4,
                    "read",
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
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, jobs: int) -> LaunchConfig:
        return LaunchConfig(grid=(jobs + 1, worlds, 1), block=(BLOCK_THREADS, 1, 1))

    @cute.jit
    def launch(
        self,
        Basis: CuteTensorLike,
        BasisBudget: CuteTensorLike,
        BasisInverse: CuteTensorLike,
        Bound: CuteTensorLike,
        Budget: Addressable,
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
        save_basis: Boolean,
        jobs: Int32,
        handle: Int64,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(Local, mode=[0])
        declared_Basis: GMemReadWrite[I32] = GMemReadWrite(Basis, alignment_bytes=4)
        declared_BasisBudget: GMemReadWrite[F32] = GMemReadWrite(
            BasisBudget, alignment_bytes=4
        )
        declared_BasisInverse: GMemReadWrite[F32] = GMemReadWrite(
            BasisInverse, alignment_bytes=4
        )
        declared_Bound: GMemRead[F32] = GMemRead(Bound, alignment_bytes=4)
        declared_Budget: GMemRead[F32] = GMemRead(Budget, alignment_bytes=4)
        declared_JointNext: GMemReadWrite[F32] = GMemReadWrite(
            JointNext, alignment_bytes=4
        )
        declared_JointPrevious: GMemRead[F32] = GMemRead(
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
        declared_integration_status: GMemRead[I32] = GMemRead(
            integration_status, alignment_bytes=4
        )
        declared_running: GMemRead[I32] = GMemRead(running, alignment_bytes=4)
        declared_next_running: GMemReadWrite[I32] = GMemReadWrite(
            next_running, alignment_bytes=4
        )
        declared_accepted_soft: GMemRead[F32] = GMemRead(
            accepted_soft, alignment_bytes=4
        )
        declared_factors: GMemReadWrite[F32] = GMemReadWrite(factors, alignment_bytes=4)
        state = PrimalViews(
            self.spec,
            Basis,
            BasisBudget,
            BasisInverse,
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
            declared_Basis,
            declared_BasisBudget,
            declared_BasisInverse,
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
        )
        self.kernel(state, worlds, nq, save_basis, jobs, handle).launch(
            grid=(jobs + 1, worlds, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        state: PrimalViews,
        worlds: Int32,
        nq: Int32,
        save_basis: Boolean,
        jobs: Int32,
        handle: Int64,
    ) -> None:
        block, w, _ = cute.arch.block_idx()
        w = cutlass.Int32(w)
        tid = cute.arch.thread_idx()[0]
        if handle != 0 and block == 0 and w == 0 and tid == 0:
            active = cutlass.Boolean(False)
            for world in cutlass.range(worlds):
                active = active or (
                    state.running_r.load(world) != 0
                    and state.integration_status_r.load((world, 2)) == 0
                )
            set_conditional(cutlass.Uint64(handle), cutlass.Uint32(active))
        enabled = (
            state.running_r.load(w) != 0
            and state.integration_status_r.load((w, 2)) == 0
        )
        if block == 0 and tid == 0:
            state.direct_next_running.store(0, w)
        if enabled:
            if block == 0:
                smem = cutlass.utils.SmemAllocator()
                previous = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((32,)), 4
                )
                updated = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((32,)), 4
                )
                counts = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 4)
                solve = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
                matrix_layout = cute.make_layout((32, 32), stride=(33, 1))
                inverse = smem.allocate_tensor(cutlass.Float32, matrix_layout, 4)
                basis_rows = smem.allocate_tensor(cutlass.Float32, matrix_layout, 4)
                active = smem.allocate_tensor(cutlass.Int32, cute.make_layout((32,)), 4)
                direction = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((32,)), 4
                )
                transformed = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((32,)), 4
                )
                selected = smem.allocate_tensor(
                    cutlass.Int32, cute.make_layout((5,)), 4
                )
                full_motion = smem.allocate_tensor(
                    cutlass.Int32, cute.make_layout((1,)), 4
                )
                step = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), 4)
                best = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1,)), 4)
                closing_columns = smem.allocate_tensor(
                    cutlass.Uint32, cute.make_layout((1,)), 4
                )
                reduction = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((BLOCK_THREADS,)), 4
                )
                reduced = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((1,)), 4
                )
                direction_norm = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((1,)), 4
                )
                steps = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((BLOCK_THREADS // 32,)), 4
                )
                rates = smem.allocate_tensor(
                    cutlass.Float32, cute.make_layout((BLOCK_THREADS // 32,)), 4
                )
                indices = smem.allocate_tensor(
                    cutlass.Int32, cute.make_layout((BLOCK_THREADS // 32,)), 4
                )
                scratch = PrimalScratch(
                    self.spec,
                    counts,
                    inverse,
                    basis_rows,
                    active,
                    direction,
                    transformed,
                    selected,
                    full_motion,
                    step,
                    best,
                    closing_columns,
                    reduction,
                    reduced,
                    direction_norm,
                    steps,
                    rates,
                    indices,
                )
                for j in cutlass.range(tid, nq, cute.arch.block_dim()[0]):
                    previous[j] = state.JointPrevious_r.load((w, j))
                    updated[j] = state.direct_JointNext.load((w, j))
                for j in cutlass.range(tid, 4, cute.arch.block_dim()[0]):
                    counts[j] = state.direct_Work.load((w, j))
                cute.arch.sync_threads()
                if tid == 0:
                    full = cutlass.Boolean(True)
                    solve[0] = cutlass.Int32(state.direct_Work.load((w, 0)) == 0)
                    for j in cutlass.range(nq):
                        full = full and previous[j] == 1
                        if state.direct_Work.load((w, 0)) != 0:
                            row = state.direct_Basis.load((w, j))
                            if row < state.Rows_r.load(w) and (
                                state.packed_budget.load((w, row))
                                != state.direct_BasisBudget.load((w, j))
                            ):
                                solve[0] = 1
                    if full:
                        solve[0] = 0
                cute.arch.sync_threads()
                if state.Rows_r.load(w) == 0:
                    for j in cutlass.range(tid, nq, cute.arch.block_dim()[0]):
                        updated[j] = cutlass.Float32(1)
                elif solve[0] != 0:
                    algebra = PrimalAlgebra(self.spec)
                    algebra.solve(
                        state.direct_Basis,
                        state.direct_BasisBudget,
                        state.direct_BasisInverse,
                        state.Local_r,
                        state.SoftId_r,
                        state.Rows_r,
                        state.Scale_r,
                        state.direct_Work,
                        state.candidates_I_r,
                        state.integration_scalars_r,
                        previous,
                        updated,
                        state.packed_budget,
                        counts,
                        cutlass.Int32(w),
                        nq,
                        save_basis,
                        scratch,
                    )
                for j in cutlass.range(tid, nq, cute.arch.block_dim()[0]):
                    state.direct_JointNext.store(updated[j], (w, j))
                for j in cutlass.range(tid, 4, cute.arch.block_dim()[0]):
                    state.direct_Work.store(counts[j], (w, j))
            else:
                records = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Int32)
                limits = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                mem = cutlass.utils.SmemAllocator()
                keys = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
                heads = mem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
                cache = OfferCache(OfferSpec(True, False), records, limits, keys, heads)
                state.offer.run(nq, jobs, cache, cutlass.Boolean(True))
