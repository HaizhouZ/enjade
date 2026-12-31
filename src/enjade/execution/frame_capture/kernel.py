"""Frame recording and one-CTA contact load summaries."""

from __future__ import annotations

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.core.fields.spec import Field
from enjade.execution.frame_capture.common import record_row
from enjade.execution.frame_capture.spec import RecordSpec, SummarySpec
from enjade.execution.frame_capture.workspace import (
    FloatReductionWorkspace,
    IntegerReductionWorkspace,
)


@aot_kernel("frame_record")
@variants(RecordSpec(False, False), RecordSpec(True, False), RecordSpec(True, True))
class RecordKernel(CuteKernel[RecordSpec]):
    @classmethod
    def default_spec(cls) -> RecordSpec:
        return RecordSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="run_record",
            tensors=(
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions_d0"),
                        SymDim("positions_d1"),
                        SymDim("positions_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "out_positions",
                    "float32",
                    (
                        SymDim("out_positions_d0"),
                        SymDim("out_positions_d1"),
                        SymDim("out_positions_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pose",
                    "float32",
                    (
                        SymDim("pose_d0"),
                        SymDim("pose_d1"),
                        SymDim("pose_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "out_poses",
                    "float32",
                    (
                        SymDim("out_poses_d0"),
                        SymDim("out_poses_d1"),
                        SymDim("out_poses_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_control",
                    "float32",
                    (
                        SymDim("joint_control_d0"),
                        SymDim("joint_control_d1"),
                        SymDim("joint_control_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "out_controls",
                    "float32",
                    (
                        SymDim("out_controls_d0"),
                        SymDim("out_controls_d1"),
                        SymDim("out_controls_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_values",
                    "float32",
                    (
                        SymDim("joint_values_d0"),
                        SymDim("joint_values_d1"),
                        SymDim("joint_values_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "out_joint_states",
                    "float32",
                    (
                        SymDim("out_joint_states_d0"),
                        SymDim("out_joint_states_d1"),
                        SymDim("out_joint_states_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_error",
                    "float32",
                    (
                        SymDim("joint_error_d0"),
                        SymDim("joint_error_d1"),
                        SymDim("joint_error_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "out_joint_errors",
                    "float32",
                    (
                        SymDim("out_joint_errors_d0"),
                        SymDim("out_joint_errors_d1"),
                        SymDim("out_joint_errors_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "run_state",
                    "int32",
                    (SymDim("run_state_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, count: int) -> LaunchConfig:
        assert count > 0
        return LaunchConfig(
            grid=((count + 127) // 128, 1, 1), block=(128, 1, 1), smem_bytes=0
        )

    @cute.jit
    def launch(
        self,
        positions: CuteTensorLike,
        out_positions: CuteTensorLike,
        pose: CuteTensorLike,
        out_poses: CuteTensorLike,
        joint_control: CuteTensorLike,
        out_controls: CuteTensorLike,
        joint_values: CuteTensorLike,
        out_joint_states: CuteTensorLike,
        joint_error: CuteTensorLike,
        out_joint_errors: CuteTensorLike,
        run_state: CuteTensorLike,
        initial: Int32,
        stream: CuteStreamLike,
    ) -> None:
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        out_positions_view: GMemWrite[F32] = GMemWrite(out_positions, alignment_bytes=4)
        pose_view: GMemRead[F32] = GMemRead(pose, alignment_bytes=4)
        out_poses_view: GMemWrite[F32] = GMemWrite(out_poses, alignment_bytes=4)
        joint_control_view: GMemRead[F32] = GMemRead(joint_control, alignment_bytes=4)
        out_controls_view: GMemWrite[F32] = GMemWrite(out_controls, alignment_bytes=4)
        joint_values_view: GMemRead[F32] = GMemRead(joint_values, alignment_bytes=4)
        out_joint_states_view: GMemWrite[F32] = GMemWrite(
            out_joint_states, alignment_bytes=4
        )
        joint_error_view: GMemRead[F32] = GMemRead(joint_error, alignment_bytes=4)
        out_joint_errors_view: GMemWrite[F32] = GMemWrite(
            out_joint_errors, alignment_bytes=4
        )
        run_state_view: GMemRead[I32] = GMemRead(run_state, alignment_bytes=4)
        total = cute.size(positions, mode=[1]) * cute.size(positions, mode=[2])
        if self.spec.has_bodies:
            total = max(total, cute.size(pose, mode=[1]) * cute.size(pose, mode=[2]))
        if self.spec.has_joints:
            total = max(
                total,
                cute.size(joint_error, mode=[1]) * cute.size(joint_error, mode=[2]),
            )
        if total > 0:
            self.kernel(
                positions_view,
                out_positions_view,
                pose_view,
                out_poses_view,
                joint_control_view,
                out_controls_view,
                joint_values_view,
                out_joint_states_view,
                joint_error_view,
                out_joint_errors_view,
                run_state_view,
                initial,
                cute.size(out_positions, mode=[0]),
                cute.size(positions, mode=[1]),
                cute.size(positions, mode=[2]),
                cute.size(pose, mode=[1]),
                cute.size(pose, mode=[2]),
                cute.size(joint_control, mode=[1]),
                cute.size(joint_control, mode=[2]),
                cute.size(joint_values, mode=[1]),
                cute.size(joint_values, mode=[2]),
                cute.size(joint_error, mode=[1]),
                cute.size(joint_error, mode=[2]),
            ).launch(
                grid=(cute.ceil_div(total, 128), 1, 1),
                block=(128, 1, 1),
                smem=0,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        positions: GMemRead[F32],
        out_positions: GMemWrite[F32],
        pose: GMemRead[F32],
        out_poses: GMemWrite[F32],
        joint_control: GMemRead[F32],
        out_controls: GMemWrite[F32],
        joint_values: GMemRead[F32],
        out_joint_states: GMemWrite[F32],
        joint_error: GMemRead[F32],
        out_joint_errors: GMemWrite[F32],
        run_state: GMemRead[I32],
        initial: Int32,
        out_positions_extent0: Int32,
        positions_dim1: Int32,
        positions_dim2: Int32,
        pose_dim1: Int32,
        pose_dim2: Int32,
        joint_control_dim1: Int32,
        joint_control_dim2: Int32,
        joint_values_dim1: Int32,
        joint_values_dim2: Int32,
        joint_error_dim1: Int32,
        joint_error_dim2: Int32,
    ) -> None:
        frames = out_positions_extent0
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            index = block * 128 + lane
            frame = cutlass.Int32(run_state.load(1)) + 1 - initial
            if frame < frames and cutlass.Int32(run_state.load(2)) == 0:
                record_row(
                    positions,
                    out_positions,
                    frame,
                    index,
                    positions_dim1,
                    positions_dim2,
                )
                if self.spec.has_bodies:
                    record_row(pose, out_poses, frame, index, pose_dim1, pose_dim2)
                if self.spec.has_joints:
                    record_row(
                        joint_control,
                        out_controls,
                        frame,
                        index,
                        joint_control_dim1,
                        joint_control_dim2,
                    )
                    record_row(
                        joint_values,
                        out_joint_states,
                        frame,
                        index,
                        joint_values_dim1,
                        joint_values_dim2,
                    )
                    record_row(
                        joint_error,
                        out_joint_errors,
                        frame,
                        index,
                        joint_error_dim1,
                        joint_error_dim2,
                    )


@aot_kernel("frame_summary")
class SummaryKernel(CuteKernel[SummarySpec]):
    @classmethod
    def default_spec(cls) -> SummarySpec:
        return SummarySpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="run_summary",
            tensors=(
                SymbolicTensorSpec(
                    "I",
                    "int32",
                    (
                        SymDim("I_d0"),
                        SymDim("I_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Ids",
                    "int32",
                    (
                        SymDim("Ids_d0"),
                        SymDim("Ids_d1"),
                        SymDim("Ids_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Weights",
                    "float32",
                    (
                        SymDim("Weights_d0"),
                        SymDim("Weights_d1"),
                        SymDim("Weights_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "History",
                    "float32",
                    (
                        SymDim("History_d0"),
                        SymDim("History_d1"),
                        SymDim("History_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Rows",
                    "int32",
                    (
                        SymDim("Rows_d0"),
                        SymDim("Rows_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Control",
                    "int32",
                    (
                        SymDim("Control_d0"),
                        SymDim("Control_d1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "PlaneValues",
                    "float32",
                    (
                        SymDim("PlaneValues_d0"),
                        SymDim("PlaneValues_d1"),
                        SymDim("PlaneValues_d2"),
                        SymDim("PlaneValues_d3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "PlaneActive",
                    "int32",
                    (
                        SymDim("PlaneActive_d0"),
                        SymDim("PlaneActive_d1"),
                        SymDim("PlaneActive_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "PlaneTable",
                    "float32",
                    (
                        SymDim("PlaneTable_d0"),
                        SymDim("PlaneTable_d1"),
                        SymDim("PlaneTable_d2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "State",
                    "int32",
                    (SymDim("State_d0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "BodyLoads",
                    "float32",
                    (
                        SymDim("BodyLoads_d0"),
                        SymDim("BodyLoads_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "BodyForces",
                    "float32",
                    (
                        SymDim("BodyForces_d0"),
                        SymDim("BodyForces_d1"),
                        SymDim("BodyForces_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "BodyContacts",
                    "int32",
                    (
                        SymDim("BodyContacts_d0"),
                        SymDim("BodyContacts_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "PlaneLoad",
                    "float32",
                    (
                        SymDim("PlaneLoad_d0"),
                        SymDim("PlaneLoad_d1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "Reactions",
                    "float32",
                    (
                        SymDim("Reactions_d0"),
                        SymDim("Reactions_d1"),
                        SymDim("Reactions_d2"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, count: int) -> LaunchConfig:
        assert count >= 0
        return LaunchConfig(grid=(count + 1, 1, 1), block=(128, 1, 1), smem_bytes=3840)

    @cute.jit
    def launch(
        self,
        I: CuteTensorLike,
        Ids: CuteTensorLike,
        Weights: CuteTensorLike,
        History: CuteTensorLike,
        Rows: CuteTensorLike,
        Control: CuteTensorLike,
        PlaneValues: CuteTensorLike,
        PlaneActive: CuteTensorLike,
        PlaneTable: CuteTensorLike,
        State: CuteTensorLike,
        BodyLoads: CuteTensorLike,
        BodyForces: CuteTensorLike,
        BodyContacts: CuteTensorLike,
        PlaneLoad: CuteTensorLike,
        Reactions: CuteTensorLike,
        initial: Int32,
        stream: CuteStreamLike,
    ) -> None:
        I_view: GMemRead[I32] = GMemRead(I, alignment_bytes=4)
        Ids_view: GMemRead[I32] = GMemRead(Ids, alignment_bytes=4)
        Weights_view: GMemRead[F32] = GMemRead(Weights, alignment_bytes=4)
        History_view: GMemRead[F32] = GMemRead(History, alignment_bytes=4)
        Rows_view: GMemRead[I32] = GMemRead(Rows, alignment_bytes=4)
        Control_view: GMemRead[I32] = GMemRead(Control, alignment_bytes=4)
        PlaneValues_view: GMemRead[F32] = GMemRead(PlaneValues, alignment_bytes=4)
        PlaneActive_view: GMemRead[I32] = GMemRead(PlaneActive, alignment_bytes=4)
        PlaneTable_view: GMemRead[F32] = GMemRead(PlaneTable, alignment_bytes=4)
        State_view: GMemRead[I32] = GMemRead(State, alignment_bytes=4)
        BodyLoads_view: GMemWrite[F32] = GMemWrite(BodyLoads, alignment_bytes=4)
        BodyForces_view: GMemWrite[F32] = GMemWrite(BodyForces, alignment_bytes=4)
        BodyContacts_view: GMemWrite[I32] = GMemWrite(BodyContacts, alignment_bytes=4)
        PlaneLoad_view: GMemWrite[F32] = GMemWrite(PlaneLoad, alignment_bytes=4)
        Reactions_view: GMemWrite[F32] = GMemWrite(Reactions, alignment_bytes=4)
        self.kernel(
            I_view,
            Ids_view,
            Weights_view,
            History_view,
            Rows_view,
            Control_view,
            PlaneValues_view,
            PlaneActive_view,
            PlaneTable_view,
            State_view,
            BodyLoads_view,
            BodyForces_view,
            BodyContacts_view,
            PlaneLoad_view,
            Reactions_view,
            initial,
            cute.size(History, mode=[1]),
            cute.size(BodyLoads, mode=[1]),
            cute.size(BodyLoads, mode=[0]),
            cute.size(PlaneValues, mode=[0]),
            cute.size(PlaneValues, mode=[1]),
        ).launch(
            grid=(cute.size(BodyLoads, mode=[1]) + 1, 1, 1),
            block=(128, 1, 1),
            smem=3840,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        I: GMemRead[I32],
        Ids: GMemRead[I32],
        Weights: GMemRead[F32],
        History: GMemRead[F32],
        Rows: GMemRead[I32],
        Control: GMemRead[I32],
        PlaneValues: GMemRead[F32],
        PlaneActive: GMemRead[I32],
        PlaneTable: GMemRead[F32],
        State: GMemRead[I32],
        BodyLoads: GMemWrite[F32],
        BodyForces: GMemWrite[F32],
        BodyContacts: GMemWrite[I32],
        PlaneLoad: GMemWrite[F32],
        Reactions: GMemWrite[F32],
        initial: Int32,
        history_extent1: Int32,
        bodyloads_extent1: Int32,
        bodyloads_extent0: Int32,
        planevalues_extent0: Int32,
        planevalues_extent1: Int32,
    ) -> None:
        cap = history_extent1
        bodies, frames = (bodyloads_extent1, bodyloads_extent0)
        plane_count = planevalues_extent0
        body = cute.arch.block_idx()[0]
        lane = cute.arch.thread_idx()[0]
        load = cutlass.Float32(0)
        contacts = cutlass.Int32(0)
        force = cute.make_rmem_tensor(cute.make_layout((8,)), cutlass.Float32)
        for k in cutlass.range_constexpr(8):
            force[k] = 0.0
        if body < bodies and State.load(2) == 0:
            for block in cutlass.range(
                cute.ceil_div(min(Control.load((0, 1)), cap), 128)
            ):
                for lane in cutlass.range(
                    cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
                ):
                    row = block * 128 + lane
                    if row < min(Control.load((0, 1)), cap):
                        slot = cutlass.Int32(Rows.load((0, row)))
                        if slot >= 0 and slot < cap:
                            soft = cutlass.Boolean(False)
                            cloth = cutlass.Boolean(False)
                            owned = cutlass.Boolean(False)
                            nonzero = cutlass.Int32(0)
                            weight = cutlass.Float32(0)
                            for h in cutlass.range_constexpr(4):
                                vertex = cutlass.Int32(Ids.load((0, h, slot)))
                                if Weights.load((0, h, slot)) != 0:
                                    nonzero += 1
                                if vertex >= 0:
                                    owner = cutlass.Int32(
                                        I.load(
                                            (
                                                0,
                                                cutlass.Int32(
                                                    I.load((0, Field.vertex_body))
                                                )
                                                + vertex,
                                            )
                                        )
                                    )
                                    soft = soft or owner < 0
                                    cloth = cloth or (
                                        owner < 0 and Weights.load((0, h, slot)) != 0
                                    )
                                    owned = owned or owner == body
                                    if owner == body:
                                        weight += Weights.load((0, h, slot))
                            if weight != 0:
                                for k in cutlass.range_constexpr(3):
                                    force[3 + k] += weight * History.load((0, slot, k))
                            if soft and owned and (nonzero > 1):
                                value = cutlass.Float32(0)
                                for k in cutlass.range_constexpr(3):
                                    value += cutlass.Float32(
                                        History.load((0, slot, k))
                                    ) * cutlass.Float32(History.load((0, slot, 4 + k)))
                                value = max(cutlass.Float32(0), value)
                                if cloth:
                                    force[6] += (
                                        weight * value * History.load((0, slot, 6))
                                    )
                                load += value
                                contacts += cutlass.Int32(value > 1e-06)
                                for k in cutlass.range_constexpr(3):
                                    force[k] += (
                                        weight * value * History.load((0, slot, 4 + k))
                                    )
        if State.load(2) == 0:
            soft_count = I.load((0, Field.soft_vertex_count))
            start = 0 if body == bodies else soft_count
            end = soft_count if body == bodies else planevalues_extent1
            for p in cutlass.range(plane_count):
                for v in cutlass.range(start + lane, end, 128):
                    if PlaneActive.load((p, v, 0)) != 0:
                        body_active = (
                            body == bodies
                            or I.load((0, I.load((0, Field.vertex_body)) + v)) == body
                        )
                        if body_active:
                            value = cutlass.Float32(0)
                            for k in cutlass.range_constexpr(3):
                                f = PlaneValues.load((p, v, k, 0))
                                value += f * PlaneTable.load((0, p, k))
                                if body < bodies:
                                    force[3 + k] += f
                            if body == bodies:
                                load += max(cutlass.Float32(0), value)
                            else:
                                force[7] += max(
                                    cutlass.Float32(0), value
                                ) * PlaneTable.load((0, p, 2))
        smem = cutlass.utils.SmemAllocator()
        sums = smem.allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((9, 96), order=(1, 0)), 4
        )
        hits = smem.allocate_tensor(cutlass.Int32, cute.make_layout((96,)), 4)
        with (
            FloatReductionWorkspace(self.spec, sums) as floats,
            IntegerReductionWorkspace(self.spec, hits) as ints,
        ):
            with floats.produce_stage() as sums_out, ints.produce_stage() as hits_out:
                if lane >= 32:
                    for k in cutlass.range_constexpr(8):
                        sums_out.store(force[k], (k, lane - 32))
                    sums_out.store(load, (8, lane - 32))
                    hits_out.store(contacts, lane - 32)
            cute.arch.sync_threads()
            with floats.consume_stage() as sums_in, ints.consume_stage() as hits_in:
                if lane < 32:
                    for k in cutlass.range_constexpr(9):
                        value = load
                        if cutlass.const_expr(k < 8):
                            value = force[k]
                        value += sums_in.as_read_view().load((k, lane + 32))
                        value += sums_in.as_read_view().load(
                            (k, lane)
                        ) + sums_in.as_read_view().load((k, lane + 64))
                        for level in cutlass.range_constexpr(5):
                            value += cute.arch.shuffle_sync_down(value, 16 >> level)
                        if cutlass.const_expr(k < 8):
                            force[k] = value
                        else:
                            load = value
                    contacts += (
                        hits_in.as_read_view().load(lane + 32)
                        + hits_in.as_read_view().load(lane)
                        + hits_in.as_read_view().load(lane + 64)
                    )
                    for level in cutlass.range_constexpr(5):
                        contacts += cute.arch.shuffle_sync_down(contacts, 16 >> level)
        frame = cutlass.Int32(State.load(1)) + 1 - initial
        if lane == 0 and State.load(2) == 0 and (frame < frames):
            if body < bodies:
                BodyLoads.store(load, (frame, body))
                BodyContacts.store(contacts, (frame, body))
                for k in cutlass.range_constexpr(3):
                    BodyForces.store(force[k], (frame, body, k))
                for k in cutlass.range_constexpr(5):
                    Reactions.store(force[3 + k], (frame, body, k))
            else:
                PlaneLoad.store(load, (frame, 0))
