"""Build joint constraints from point and shape candidates."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.fields.spec import Field, ShapeField
from enjade.core.operators.contact_owner.spec import OwnerSpec
from enjade.solver.hybrid_dat.joint_rows.common import initialize_rows, point_motion
from enjade.solver.hybrid_dat.joint_rows.components import JointRowWriter, RowCounter
from enjade.solver.hybrid_dat.joint_rows.spec import JointRowsSpec


@aot_kernel("model_joint_block_candidate_rows")
class CandidateRowsKernel(CuteKernel[JointRowsSpec]):
    @classmethod
    def default_spec(cls) -> JointRowsSpec:
        return JointRowsSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_candidate_rows",
            tensors=(
                SymbolicTensorSpec(
                    "Bound",
                    "float32",
                    (
                        SymDim("Bound0"),
                        SymDim("Bound1"),
                    ),
                    4,
                    "write",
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
                    "write",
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
                    "write",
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
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (SymDim("Rows0"),),
                    4,
                    "readwrite",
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
                    "write",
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
                    "write",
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
                    "write",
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
                    "write",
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
                    "columns",
                    "int32",
                    (SymDim("columns0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "running0",
                    "int32",
                    (SymDim("running00"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "running1",
                    "int32",
                    (SymDim("running10"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft0",
                    "float32",
                    (
                        SymDim("soft00"),
                        SymDim("soft01"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft1",
                    "float32",
                    (
                        SymDim("soft10"),
                        SymDim("soft11"),
                    ),
                    4,
                    "write",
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
        Local: CuteTensorLike,
        Raw: CuteTensorLike,
        Rows: Addressable,
        Scale: CuteTensorLike,
        Soft: CuteTensorLike,
        SoftId: CuteTensorLike,
        Work: CuteTensorLike,
        candidates_Coefficients: CuteTensorLike,
        candidates_I: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        iteration_Caps: CuteTensorLike,
        columns: CuteTensorLike,
        running0: CuteTensorLike,
        running1: CuteTensorLike,
        soft0: CuteTensorLike,
        soft1: CuteTensorLike,
        terminal: Int32,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(Local, mode=[0])
        nq = cute.size(JointPrevious, mode=[1])
        ns = cute.size(soft0, mode=[1])
        nb = cute.size(columns, mode=[0])
        cap_count = cute.size(iteration_Caps, mode=[1])
        capacity = cute.size(Bound, mode=[1])
        Bound_view: GMemWrite[F32] = GMemWrite(Bound, alignment_bytes=4)
        Budget_view: GMemWrite[F32] = GMemWrite(Budget, alignment_bytes=4)
        JointNext_view: GMemWrite[F32] = GMemWrite(JointNext, alignment_bytes=4)
        JointPrevious_view: GMemWrite[F32] = GMemWrite(JointPrevious, alignment_bytes=4)
        Local_view: GMemWrite[F32] = GMemWrite(Local, alignment_bytes=4)
        Raw_view: GMemWrite[F32] = GMemWrite(Raw, alignment_bytes=4)
        Rows_view: GMemReadWrite[I32] = GMemReadWrite(Rows, alignment_bytes=4)
        Scale_view: GMemWrite[F32] = GMemWrite(Scale, alignment_bytes=4)
        Soft_view: GMemWrite[F32] = GMemWrite(Soft, alignment_bytes=4)
        SoftId_view: GMemWrite[I32] = GMemWrite(SoftId, alignment_bytes=4)
        Work_view: GMemWrite[I32] = GMemWrite(Work, alignment_bytes=4)
        candidates_Coefficients_view: GMemRead[F32] = GMemRead(
            candidates_Coefficients, alignment_bytes=4
        )
        candidates_I_view: GMemRead[I32] = GMemRead(candidates_I, alignment_bytes=4)
        integration_scalars_view: GMemRead[F32] = GMemRead(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        iteration_Caps_view: GMemRead[F32] = GMemRead(iteration_Caps, alignment_bytes=4)
        columns_view: GMemRead[I32] = GMemRead(columns, alignment_bytes=4)
        running0_view: GMemWrite[I32] = GMemWrite(running0, alignment_bytes=4)
        running1_view: GMemWrite[I32] = GMemWrite(running1, alignment_bytes=4)
        soft0_view: GMemWrite[F32] = GMemWrite(soft0, alignment_bytes=4)
        soft1_view: GMemWrite[F32] = GMemWrite(soft1, alignment_bytes=4)
        flags = StatusFlags(
            OwnerSpec(),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        counter = RowCounter(
            self.spec, Rows_view, Rows.iterator, cutlass.Int64(Rows.stride[0])
        )
        writer = JointRowWriter(
            self.spec,
            Bound_view,
            Budget_view,
            Local_view,
            Raw_view,
            Scale_view,
            Soft_view,
            SoftId_view,
            candidates_I_view,
            integration_scalars_view,
            capacity,
            counter,
            flags,
        )
        self.kernel(
            JointNext_view,
            JointPrevious_view,
            Work_view,
            candidates_Coefficients_view,
            candidates_I_view,
            integration_scalars_view,
            integration_status_view,
            iteration_Caps_view,
            columns_view,
            running0_view,
            running1_view,
            soft0_view,
            soft1_view,
            writer,
            nq,
            ns,
            nb,
            cap_count,
            terminal,
            jobs,
        ).launch(grid=(jobs, worlds, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        JointNext: GMemWrite[F32],
        JointPrevious: GMemWrite[F32],
        Work: GMemWrite[I32],
        candidates_Coefficients: GMemRead[F32],
        candidates_I: GMemRead[I32],
        integration_scalars: GMemRead[F32],
        integration_status: GMemReadWrite[I32],
        iteration_Caps: GMemRead[F32],
        columns: GMemRead[I32],
        running0: GMemWrite[I32],
        running1: GMemWrite[I32],
        soft0: GMemWrite[F32],
        soft1: GMemWrite[F32],
        writer: JointRowWriter,
        nq: Int32,
        ns: Int32,
        nb: Int32,
        cap_count: Int32,
        terminal: Int32,
        jobs: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[0:2]
        tid = cute.arch.thread_idx()[0]
        thread = block * 128 + tid
        if integration_status.load((w, 2)) == 0:
            initialize_rows(
                JointNext, JointPrevious, Work, running0, running1, w, thread, nq
            )
            for v in cutlass.range(thread, ns, 128 * jobs):
                _assigned = (0.0, iteration_Caps.load((w, v)))
                soft0.store(_assigned[0], (w, v))
                soft1.store(_assigned[1], (w, v))
            nv = cap_count - nb
            count = candidates_I.load((w, Field.candidate_count))
            for entry in cutlass.range(thread, nb + 4 * count, 128 * jobs):
                (ids,) = local_arrays(1, (2,), cutlass.Int32)
                (soft,) = local_arrays(1, (2,), cutlass.Float32)
                for h in cutlass.range_constexpr(2):
                    ids[h], soft[h] = (0, 0.0)
                bound = cutlass.Float32(0)
                valid = cutlass.Boolean(False)
                if entry < nb:
                    scale = integration_scalars.load(
                        (w, candidates_I.load((w, Field.length_scale)))
                    )
                    cap = iteration_Caps.load((w, nv + entry))
                    bound = cute.math.mul(
                        cap, scale, rounding=cute.math.RoundingMode.DOWN
                    )
                    valid = columns.load(entry) >= 0 and cap < 1
                    ids[0], soft[0] = (columns.load(entry), scale)
                else:
                    pair, side = ((entry - nb) // 4, (entry - nb) % 4)
                    base = candidates_I.load((w, Field.dat_candidates)) + 5 * pair
                    vt = candidates_I.load((w, base)) == 0
                    left = 0 if vt else side // 2
                    right = min(3, side + 1) if vt else 2 + side % 2
                    has_body = cutlass.Boolean(False)
                    for h in cutlass.range_constexpr(2):
                        index = left if h == 0 else right
                        vertex = candidates_I.load((w, base + 1 + index))
                        owner = candidates_I.load(
                            (w, candidates_I.load((w, Field.vertex_body)) + vertex)
                        )
                        closing = -candidates_Coefficients.load((w, pair, 4 + index))
                        if owner >= 0:
                            has_body = True
                            column = columns.load(owner)
                            if column >= 0:
                                ids[h], soft[h] = (column, closing)
                        else:
                            ids[h], soft[h] = (nq + vertex, closing)
                    duplicate = (
                        not vt
                        and side != 0
                        and (
                            candidates_I.load((w, base + 1))
                            == candidates_I.load((w, base + 2))
                        )
                        and (
                            candidates_I.load((w, base + 3))
                            == candidates_I.load((w, base + 4))
                        )
                    )
                    valid = (
                        (has_body or terminal != 0)
                        and (not vt or side < 3)
                        and (not duplicate)
                    )
                    bound = cute.math.mul(
                        integration_scalars.load(
                            (w, candidates_I.load((w, Field.dat_gamma)))
                        ),
                        candidates_Coefficients.load((w, pair, side)),
                        rounding=cute.math.RoundingMode.DOWN,
                    )
                if valid:
                    writer.store_pair(ids, soft, bound, w, nq, terminal)


@aot_kernel("model_joint_block_rows")
class CoverageRowsKernel(CuteKernel[JointRowsSpec]):
    @classmethod
    def default_spec(cls) -> JointRowsSpec:
        return JointRowsSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_rows",
            tensors=(
                SymbolicTensorSpec(
                    "Bound",
                    "float32",
                    (
                        SymDim("Bound0"),
                        SymDim("Bound1"),
                    ),
                    4,
                    "write",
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
                    "write",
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
                    "write",
                    stride_mode="dynamic_row_major",
                ),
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
                    "Raw",
                    "float32",
                    (
                        SymDim("Raw0"),
                        SymDim("Raw1"),
                        SymDim("Raw2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (SymDim("Rows0"),),
                    4,
                    "readwrite",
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
                    "write",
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
                    "write",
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
                    "write",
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
                    "write",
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
                    "candidates_Geometry",
                    "float32",
                    (
                        SymDim("candidates_Geometry0"),
                        SymDim("candidates_Geometry1"),
                        SymDim("candidates_Geometry2"),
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
                    "integration_positions",
                    "float32",
                    (
                        SymDim("integration_positions0"),
                        SymDim("integration_positions1"),
                        SymDim("integration_positions2"),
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
                    "running0",
                    "int32",
                    (SymDim("running00"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "running1",
                    "int32",
                    (SymDim("running10"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft0",
                    "float32",
                    (
                        SymDim("soft00"),
                        SymDim("soft01"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "soft1",
                    "float32",
                    (
                        SymDim("soft10"),
                        SymDim("soft11"),
                    ),
                    4,
                    "write",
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
        Local: CuteTensorLike,
        motion: CuteTensorLike,
        Raw: CuteTensorLike,
        Rows: Addressable,
        Scale: CuteTensorLike,
        Soft: CuteTensorLike,
        SoftId: CuteTensorLike,
        Work: CuteTensorLike,
        candidates_Coefficients: CuteTensorLike,
        candidates_Geometry: CuteTensorLike,
        candidates_I: CuteTensorLike,
        integration_displacement: CuteTensorLike,
        integration_positions: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        iteration_Caps: CuteTensorLike,
        plane_table: CuteTensorLike,
        rigid_points: CuteTensorLike,
        running0: CuteTensorLike,
        running1: CuteTensorLike,
        soft0: CuteTensorLike,
        soft1: CuteTensorLike,
        columns: CuteTensorLike,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(Local, mode=[0])
        nq = cute.size(JointPrevious, mode=[1])
        ns = cute.size(soft0, mode=[1])
        vertices = cute.size(integration_positions, mode=[1])
        planes = cute.size(plane_table, mode=[1])
        capacity = cute.size(Bound, mode=[1])
        Bound_view: GMemWrite[F32] = GMemWrite(Bound, alignment_bytes=4)
        Budget_view: GMemWrite[F32] = GMemWrite(Budget, alignment_bytes=4)
        JointNext_view: GMemWrite[F32] = GMemWrite(JointNext, alignment_bytes=4)
        JointPrevious_view: GMemWrite[F32] = GMemWrite(JointPrevious, alignment_bytes=4)
        Local_view: GMemWrite[F32] = GMemWrite(Local, alignment_bytes=4)
        motion_view: GMemRead[F32] = GMemRead(motion, alignment_bytes=4)
        Raw_view: GMemWrite[F32] = GMemWrite(Raw, alignment_bytes=4)
        Rows_view: GMemReadWrite[I32] = GMemReadWrite(Rows, alignment_bytes=4)
        Scale_view: GMemWrite[F32] = GMemWrite(Scale, alignment_bytes=4)
        Soft_view: GMemWrite[F32] = GMemWrite(Soft, alignment_bytes=4)
        SoftId_view: GMemWrite[I32] = GMemWrite(SoftId, alignment_bytes=4)
        Work_view: GMemWrite[I32] = GMemWrite(Work, alignment_bytes=4)
        candidates_Coefficients_view: GMemRead[F32] = GMemRead(
            candidates_Coefficients, alignment_bytes=4
        )
        candidates_Geometry_view: GMemRead[F32] = GMemRead(
            candidates_Geometry, alignment_bytes=4
        )
        candidates_I_view: GMemRead[I32] = GMemRead(candidates_I, alignment_bytes=4)
        integration_displacement_view: GMemRead[F32] = GMemRead(
            integration_displacement, alignment_bytes=4
        )
        integration_positions_view: GMemRead[F32] = GMemRead(
            integration_positions, alignment_bytes=4
        )
        integration_scalars_view: GMemRead[F32] = GMemRead(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        iteration_Caps_view: GMemRead[F32] = GMemRead(iteration_Caps, alignment_bytes=4)
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        rigid_points_view: GMemRead[F32] = GMemRead(rigid_points, alignment_bytes=4)
        running0_view: GMemWrite[I32] = GMemWrite(running0, alignment_bytes=4)
        running1_view: GMemWrite[I32] = GMemWrite(running1, alignment_bytes=4)
        soft0_view: GMemWrite[F32] = GMemWrite(soft0, alignment_bytes=4)
        soft1_view: GMemWrite[F32] = GMemWrite(soft1, alignment_bytes=4)
        columns_view: GMemRead[I32] = GMemRead(columns, alignment_bytes=4)
        flags = StatusFlags(
            OwnerSpec(),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        counter = RowCounter(
            self.spec, Rows_view, Rows.iterator, cutlass.Int64(Rows.stride[0])
        )
        writer = JointRowWriter(
            self.spec,
            Bound_view,
            Budget_view,
            Local_view,
            Raw_view,
            Scale_view,
            Soft_view,
            SoftId_view,
            candidates_I_view,
            integration_scalars_view,
            capacity,
            counter,
            flags,
        )
        self.kernel(
            JointNext_view,
            JointPrevious_view,
            motion_view,
            Work_view,
            candidates_Coefficients_view,
            candidates_Geometry_view,
            candidates_I_view,
            integration_displacement_view,
            integration_positions_view,
            integration_scalars_view,
            integration_status_view,
            iteration_Caps_view,
            plane_table_view,
            rigid_points_view,
            running0_view,
            running1_view,
            soft0_view,
            soft1_view,
            columns_view,
            writer,
            flags,
            nq,
            ns,
            vertices,
            planes,
            jobs,
        ).launch(grid=(jobs, worlds, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        JointNext: GMemWrite[F32],
        JointPrevious: GMemWrite[F32],
        motion: GMemRead[F32],
        Work: GMemWrite[I32],
        candidates_Coefficients: GMemRead[F32],
        candidates_Geometry: GMemRead[F32],
        candidates_I: GMemRead[I32],
        integration_displacement: GMemRead[F32],
        integration_positions: GMemRead[F32],
        integration_scalars: GMemRead[F32],
        integration_status: GMemReadWrite[I32],
        iteration_Caps: GMemRead[F32],
        plane_table: GMemRead[F32],
        rigid_points: GMemRead[F32],
        running0: GMemWrite[I32],
        running1: GMemWrite[I32],
        soft0: GMemWrite[F32],
        soft1: GMemWrite[F32],
        columns: GMemRead[I32],
        writer: JointRowWriter,
        flags: StatusFlags[OwnerSpec],
        nq: Int32,
        ns: Int32,
        vertices: Int32,
        planes: Int32,
        jobs: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[0:2]
        thread = block * 128 + cute.arch.thread_idx()[0]
        stride = 128 * jobs
        if cutlass.Int32(integration_status.load((w, 2))) == 0:
            for vertex in cutlass.range(thread, ns, stride):
                soft0.store(0.0, (w, vertex))
                soft1.store(iteration_Caps.load((w, vertex)), (w, vertex))
            initialize_rows(
                JointNext, JointPrevious, Work, running0, running1, w, thread, nq
            )
            count = candidates_I.load((w, Field.candidate_count))
            n = vertices
            total = 4 * count + n * planes
            allowance = 8e-07 * cutlass.Float32(
                integration_scalars.load(
                    (w, candidates_I.load((w, Field.length_scale)))
                )
            )
            for entry in cutlass.range(thread, total, stride):
                selected_a, selected_b = (cutlass.Int32(-1), cutlass.Int32(-1))
                if entry < 4 * count:
                    pair, side = (entry // 4, entry % 4)
                    first = candidates_I.load((w, Field.dat_candidates)) + 5 * pair
                    kind = candidates_I.load((w, first))
                    selected_a = candidates_I.load(
                        (w, first + 1 + (0 if kind == 0 else side // 2))
                    )
                    selected_b = candidates_I.load(
                        (
                            w,
                            first
                            + 1
                            + (min(side + 1, 3) if kind == 0 else 2 + side % 2),
                        )
                    )
                else:
                    selected_a = (entry - 4 * count) % n
                    selected_b = cutlass.Int32(-1)
                if selected_a >= ns or selected_b >= ns:
                    normal = cute.make_rmem_tensor(
                        cute.make_layout((3,)), cutlass.Float32
                    )
                    ids = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
                    soft = cute.make_rmem_tensor(
                        cute.make_layout((2,)), cutlass.Float32
                    )
                    gap = cutlass.Float32(0.0)
                    valid = cutlass.Boolean(True)
                    if entry < 4 * count:
                        pair, side = (entry // 4, entry % 4)
                        first = candidates_I.load((w, Field.dat_candidates)) + 5 * pair
                        kind = candidates_I.load((w, first))
                        valid = kind != 0 or side < 3
                        for k in cutlass.range_constexpr(3):
                            normal[k] = candidates_Geometry.load((w, pair, k))
                    else:
                        plane = (entry - 4 * count) // n
                        gap = -cutlass.Float32(
                            plane_table.load((w, plane, 7))
                        ) - cutlass.Float32(
                            integration_scalars.load(
                                (
                                    w,
                                    candidates_I.load((w, Field.collision_thickness))
                                    + selected_a,
                                )
                            )
                        )
                        for k in cutlass.range_constexpr(3):
                            normal[k] = cutlass.Float32(plane_table.load((w, plane, k)))
                            gap += normal[k] * integration_positions.load(
                                (w, selected_a, k)
                            )
                        if candidates_I.load((w, Field.collision_vertex_mask)) != 0:
                            valid = (
                                candidates_I.load(
                                    (
                                        w,
                                        candidates_I.load(
                                            (w, Field.collision_vertex_mask)
                                        )
                                        + selected_a,
                                    )
                                )
                                != 0
                            )
                    has_body = cutlass.Boolean(False)
                    for side in cutlass.range_constexpr(2):
                        vertex = selected_a if side == 0 else selected_b
                        ids[side], soft[side] = (0, 0.0)
                        if vertex >= 0:
                            owner = candidates_I.load(
                                (w, candidates_I.load((w, Field.vertex_body)) + vertex)
                            )
                            sign = cutlass.Float32(1 - 2 * side)
                            if owner >= 0:
                                has_body = True
                                column = columns.load(owner)
                                if column >= 0:
                                    (local,) = local_arrays(1)
                                    for k in cutlass.range_constexpr(3):
                                        local[k] = rigid_points.load(
                                            (vertex - ns, k, w)
                                        )
                                    ids[side] = column
                                    soft[side] = -sign * point_motion(
                                        motion, w, owner, local, normal
                                    )
                            else:
                                ids[side] = nq + vertex
                                for k in cutlass.range_constexpr(3):
                                    soft[side] -= (
                                        sign
                                        * normal[k]
                                        * integration_displacement.load((w, vertex, k))
                                    )
                    if valid and has_body:
                        bound = cutlass.Float32(0.0)
                        if entry < 4 * count:
                            bound = integration_scalars.load(
                                (w, candidates_I.load((w, Field.dat_gamma)))
                            ) * cutlass.Float32(
                                candidates_Coefficients.load((w, entry // 4, entry % 4))
                            )
                        else:
                            if gap < -allowance:
                                flags.set(w, cutlass.Int32(32))
                            bound = cutlass.Float32(
                                integration_scalars.load(
                                    (w, candidates_I.load((w, Field.dat_gamma)))
                                )
                            ) * max(gap - allowance, 0.0)
                        writer.store_pair(ids, soft, bound, w, nq, cutlass.Int32(0))


@aot_kernel("model_joint_block_primitive")
@variants(JointRowsSpec(False), JointRowsSpec(True))
class PrimitiveRowsKernel(CuteKernel[JointRowsSpec]):
    @classmethod
    def default_spec(cls) -> JointRowsSpec:
        return JointRowsSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="model_joint_block_primitive",
            tensors=(
                SymbolicTensorSpec(
                    "Bound",
                    "float32",
                    (
                        SymDim("Bound0"),
                        SymDim("Bound1"),
                    ),
                    4,
                    "write",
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
                    "write",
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
                    "write",
                    stride_mode="dynamic_row_major",
                ),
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
                    "Raw",
                    "float32",
                    (
                        SymDim("Raw0"),
                        SymDim("Raw1"),
                        SymDim("Raw2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (SymDim("Rows0"),),
                    4,
                    "readwrite",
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
                    "write",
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
                    "write",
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
                    "write",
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
                    "write",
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
                SymbolicTensorSpec(
                    "rigid_anchor",
                    "float32",
                    (
                        SymDim("rigid_anchor0"),
                        SymDim("rigid_anchor1"),
                        SymDim("rigid_anchor2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "running0",
                    "int32",
                    (SymDim("running00"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "running1",
                    "int32",
                    (SymDim("running10"),),
                    4,
                    "write",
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
                    "columns",
                    "int32",
                    (SymDim("columns0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, worlds: int, primitives: int, planes: int) -> LaunchConfig:
        assert worlds > 0 and primitives >= 0 and planes >= 0
        return LaunchConfig(
            grid=(
                max(
                    8 if self.spec.round_pairs else 1,
                    (2 * primitives * planes + 127) // 128,
                ),
                worlds,
                1,
            ),
            block=(128, 1, 1),
        )

    @cute.jit
    def launch(
        self,
        Bound: CuteTensorLike,
        Budget: CuteTensorLike,
        JointNext: CuteTensorLike,
        JointPrevious: CuteTensorLike,
        Local: CuteTensorLike,
        motion: CuteTensorLike,
        Raw: CuteTensorLike,
        Rows: Addressable,
        Scale: CuteTensorLike,
        Soft: CuteTensorLike,
        SoftId: CuteTensorLike,
        Work: CuteTensorLike,
        candidates_I: CuteTensorLike,
        integration_integers: CuteTensorLike,
        integration_scalars: CuteTensorLike,
        integration_status: Addressable,
        plane_table: CuteTensorLike,
        rigid_anchor: CuteTensorLike,
        running0: CuteTensorLike,
        running1: CuteTensorLike,
        candidates_Coefficients: CuteTensorLike,
        columns: CuteTensorLike,
        primitive_count: Int32,
        terminal: Int32,
        stream: CuteStreamLike,
    ) -> None:
        worlds = cute.size(Local, mode=[0])
        nq = cute.size(JointPrevious, mode=[1])
        planes = cute.size(plane_table, mode=[1])
        capacity = cute.size(Bound, mode=[1])
        Bound_view: GMemWrite[F32] = GMemWrite(Bound, alignment_bytes=4)
        Budget_view: GMemWrite[F32] = GMemWrite(Budget, alignment_bytes=4)
        JointNext_view: GMemWrite[F32] = GMemWrite(JointNext, alignment_bytes=4)
        JointPrevious_view: GMemWrite[F32] = GMemWrite(JointPrevious, alignment_bytes=4)
        Local_view: GMemWrite[F32] = GMemWrite(Local, alignment_bytes=4)
        motion_view: GMemRead[F32] = GMemRead(motion, alignment_bytes=4)
        Raw_view: GMemWrite[F32] = GMemWrite(Raw, alignment_bytes=4)
        Rows_view: GMemReadWrite[I32] = GMemReadWrite(Rows, alignment_bytes=4)
        Scale_view: GMemWrite[F32] = GMemWrite(Scale, alignment_bytes=4)
        Soft_view: GMemWrite[F32] = GMemWrite(Soft, alignment_bytes=4)
        SoftId_view: GMemWrite[I32] = GMemWrite(SoftId, alignment_bytes=4)
        Work_view: GMemWrite[I32] = GMemWrite(Work, alignment_bytes=4)
        candidates_I_view: GMemRead[I32] = GMemRead(candidates_I, alignment_bytes=4)
        integration_integers_view: GMemRead[I32] = GMemRead(
            integration_integers, alignment_bytes=4
        )
        integration_scalars_view: GMemRead[F32] = GMemRead(
            integration_scalars, alignment_bytes=4
        )
        integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            integration_status, alignment_bytes=4
        )
        plane_table_view: GMemRead[F32] = GMemRead(plane_table, alignment_bytes=4)
        rigid_anchor_view: GMemRead[F32] = GMemRead(rigid_anchor, alignment_bytes=4)
        running0_view: GMemWrite[I32] = GMemWrite(running0, alignment_bytes=4)
        running1_view: GMemWrite[I32] = GMemWrite(running1, alignment_bytes=4)
        candidates_Coefficients_view: GMemRead[F32] = GMemRead(
            candidates_Coefficients, alignment_bytes=4
        )
        columns_view: GMemRead[I32] = GMemRead(columns, alignment_bytes=4)
        flags = StatusFlags(
            OwnerSpec(),
            integration_status.iterator,
            cutlass.Int64(integration_status.stride[0]),
        )
        counter = RowCounter(
            self.spec, Rows_view, Rows.iterator, cutlass.Int64(Rows.stride[0])
        )
        writer = JointRowWriter(
            self.spec,
            Bound_view,
            Budget_view,
            Local_view,
            Raw_view,
            Scale_view,
            Soft_view,
            SoftId_view,
            candidates_I_view,
            integration_scalars_view,
            capacity,
            counter,
            flags,
        )
        blocks = max(
            8 if cutlass.const_expr(self.spec.round_pairs) else 1,
            cute.ceil_div(2 * primitive_count * planes, 128),
        )
        self.kernel(
            JointNext_view,
            JointPrevious_view,
            motion_view,
            Work_view,
            candidates_I_view,
            integration_integers_view,
            integration_scalars_view,
            integration_status_view,
            plane_table_view,
            rigid_anchor_view,
            running0_view,
            running1_view,
            candidates_Coefficients_view,
            columns_view,
            writer,
            nq,
            planes,
            terminal,
        ).launch(grid=(blocks, worlds, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        JointNext: GMemWrite[F32],
        JointPrevious: GMemWrite[F32],
        motion: GMemRead[F32],
        Work: GMemWrite[I32],
        candidates_I: GMemRead[I32],
        integration_integers: GMemRead[I32],
        integration_scalars: GMemRead[F32],
        integration_status: GMemReadWrite[I32],
        plane_table: GMemRead[F32],
        rigid_anchor: GMemRead[F32],
        running0: GMemWrite[I32],
        running1: GMemWrite[I32],
        candidates_Coefficients: GMemRead[F32],
        columns: GMemRead[I32],
        writer: JointRowWriter,
        nq: Int32,
        planes: Int32,
        terminal: Int32,
    ) -> None:
        block, w = cute.arch.block_idx()[0:2]
        tid = cute.arch.thread_idx()[0]
        entry = 128 * block + tid
        if block == 0:
            initialize_rows(
                JointNext, JointPrevious, Work, running0, running1, w, tid, nq
            )
        geometry = integration_integers.load((w, Field.shape_geometry))
        primitive_count = integration_integers.load((w, geometry + ShapeField.count))
        if (
            entry < 2 * primitive_count * planes
            and cutlass.Int32(integration_status.load((w, 2))) == 0
        ):
            shape = entry // 2 % primitive_count
            side = entry % 2
            plane = entry // (2 * primitive_count)
            shape_entry = (
                integration_integers.load((w, geometry + ShapeField.shapes))
                + ShapeField.shape_stride * shape
            )
            shape_data = (
                integration_integers.load((w, geometry + ShapeField.data))
                + ShapeField.data_stride * shape
            )
            body = integration_integers.load((w, shape_entry + 1))
            kind = integration_integers.load((w, shape_entry))
            if columns.load(body) >= 0 and (kind == 2 or side == 0):
                state = cute.make_rmem_tensor(cute.make_layout((12,)), cutlass.Float32)
                normal, center, u, v = local_arrays(4)
                radius = integration_scalars.load((w, shape_data + 12))
                for a in cutlass.range_constexpr(12):
                    state[a] = cutlass.Float32(rigid_anchor.load((w, body, a)))
                for j in cutlass.range_constexpr(3):
                    normal[j] = cutlass.Float32(plane_table.load((w, plane, j)))
                    center[j] = integration_scalars.load((w, shape_data + j))
                    if kind == 2:
                        center[j] += (
                            (1 - 2 * side)
                            * integration_scalars.load((w, shape_data + 13))
                            * integration_scalars.load((w, shape_data + 5 + 3 * j))
                        )
                    u[j], v[j] = (0.0, 0.0)
                gap = cutlass.Float32(
                    -cutlass.Float32(plane_table.load((w, plane, 7)))
                    - integration_scalars.load(
                        (
                            w,
                            integration_integers.load((w, Field.collision_thickness))
                            + integration_integers.load(
                                (
                                    w,
                                    integration_integers.load(
                                        (w, geometry + ShapeField.proxies)
                                    )
                                    + shape,
                                )
                            ),
                        )
                    )
                )
                for i in cutlass.range_constexpr(3):
                    point = cutlass.Float32(state[i])
                    for j in cutlass.range_constexpr(3):
                        point += state[3 + 3 * j + i] * center[j]
                        u[j] += state[3 + 3 * j + i] * normal[i]
                        v[j] += motion.load((w, body, 3 + 3 * j + i)) * normal[i]
                    gap += normal[i] * point
                norm = cute.math.sqrt(dot(u, u))
                gap -= radius * norm
                allowance = 8e-07 * cutlass.Float32(
                    integration_scalars.load(
                        (w, integration_integers.load((w, Field.length_scale)))
                    )
                )
                norm_v = cute.math.sqrt(dot(v, v))
                raw = -point_motion(motion, w, body, center, normal) + radius * (
                    dot(u, v) + 0.5 * norm_v * norm_v
                ) / max(norm, 1e-30)
                (ids,) = local_arrays(1, (2,), cutlass.Int32)
                (values,) = local_arrays(1, (2,), cutlass.Float32)
                ids[0], ids[1] = (columns.load(body), 0)
                values[0], values[1] = (raw, 0.0)
                bound = integration_scalars.load(
                    (w, integration_integers.load((w, Field.dat_gamma)))
                ) * max(gap - allowance, 0.0)
                writer.store_pair(ids, values, bound, w, nq, terminal, 0, entry)
        if cutlass.const_expr(self.spec.round_pairs):
            for pair in cutlass.range(
                entry,
                candidates_I.load((w, Field.candidate_count)),
                cute.arch.grid_dim()[0] * 128,
            ):
                base = candidates_I.load((w, Field.dat_candidates)) + 5 * pair
                (ids,) = local_arrays(1, (2,), cutlass.Int32)
                (values,) = local_arrays(1, (2,), cutlass.Float32)
                for h in cutlass.range_constexpr(2):
                    column = columns.load(
                        candidates_I.load(
                            (
                                w,
                                candidates_I.load((w, Field.vertex_body))
                                + candidates_I.load((w, base + 1 + 2 * h)),
                            )
                        )
                    )
                    ids[h] = max(0, column)
                    values[h] = (
                        -candidates_Coefficients.load((w, pair, 4 + 2 * h))
                        if column >= 0
                        else 0.0
                    )
                bound = integration_scalars.load(
                    (w, candidates_I.load((w, Field.dat_gamma)))
                ) * candidates_Coefficients.load((w, pair, 0))
                writer.store_pair(
                    ids,
                    values,
                    bound,
                    w,
                    nq,
                    terminal,
                    candidates_I.load((w, base + 1)) + 1,
                    candidates_I.load((w, base + 3)),
                )
