"""Reset live contact state on the resident stream."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import StatusFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import dot
from enjade.backend.views.common import local_arrays
from enjade.core.operators.witness.common import EPISODE_DECAY
from enjade.interactions.contact.reset.common import reset_rows
from enjade.interactions.contact.reset.spec import ResetSpec


@aot_kernel("contact_contact_area_clear_reset")
class ResetKernel(CuteKernel[ResetSpec]):
    @classmethod
    def default_spec(cls) -> ResetSpec:
        return ResetSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="clear_reset",
            tensors=(
                SymbolicTensorSpec(
                    "arg_cursor",
                    "int32",
                    (SymDim("arg_cursor0"), SymDim("arg_cursor1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_degrees",
                    "int32",
                    (SymDim("arg_degrees0"), SymDim("arg_degrees1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (SymDim("arg_history_control0"), SymDim("arg_history_control1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_numeric_counts",
                    "int32",
                    (
                        SymDim("arg_history_numeric_counts0"),
                        SymDim("arg_history_numeric_counts1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_integers",
                    "int32",
                    (
                        SymDim("arg_integration_integers0"),
                        SymDim("arg_integration_integers1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_trial",
                    "float32",
                    (
                        SymDim("arg_integration_trial0"),
                        SymDim("arg_integration_trial1"),
                        SymDim("arg_integration_trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_cursor: CuteTensorLike,
        arg_degrees: CuteTensorLike,
        arg_history_control: CuteTensorLike,
        arg_history_numeric_counts: CuteTensorLike,
        arg_integration_integers: CuteTensorLike,
        arg_integration_status: Addressable,
        arg_integration_trial: CuteTensorLike,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_cursor_view: GMemWrite[I32] = GMemWrite(arg_cursor, alignment_bytes=4)
        arg_degrees_view: GMemWrite[I32] = GMemWrite(arg_degrees, alignment_bytes=4)
        arg_history_control_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_history_numeric_counts_view: GMemWrite[I32] = GMemWrite(
            arg_history_numeric_counts, alignment_bytes=4
        )
        arg_integration_integers_view: GMemWrite[I32] = GMemWrite(
            arg_integration_integers, alignment_bytes=4
        )
        arg_integration_status_view: GMemWrite[I32] = GMemWrite(
            arg_integration_status, alignment_bytes=4
        )
        arg_integration_trial_view: GMemRead[F32] = GMemRead(
            arg_integration_trial, alignment_bytes=4
        )
        flags = StatusFlags(
            self.spec,
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_cursor_view,
            arg_degrees_view,
            arg_history_control_view,
            arg_history_numeric_counts_view,
            arg_integration_integers_view,
            arg_integration_status_view,
            arg_integration_trial_view,
            jobs,
            cute.size(arg_integration_trial, mode=[1]),
            flags,
        ).launch(
            grid=(jobs, cute.size(arg_integration_status, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_cursor: GMemWrite[I32],
        arg_degrees: GMemWrite[I32],
        arg_history_control: GMemReadWrite[I32],
        arg_history_numeric_counts: GMemWrite[I32],
        arg_integration_integers: GMemWrite[I32],
        arg_integration_status: GMemWrite[I32],
        arg_integration_trial: GMemRead[F32],
        jobs: Int32,
        arg_integration_trial_extent1: Int32,
        flags: StatusFlags[ResetSpec],
    ) -> None:
        reset_rows(
            arg_cursor,
            arg_degrees,
            arg_history_control,
            arg_history_numeric_counts,
            arg_integration_integers,
            arg_integration_status,
            jobs,
            arg_integration_trial_extent1,
            flags,
        )


@aot_kernel("contact_contact_area_finish")
class FinishKernel(CuteKernel[ResetSpec]):
    @classmethod
    def default_spec(cls) -> ResetSpec:
        return ResetSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="finish",
            tensors=(
                SymbolicTensorSpec(
                    "arg_history_control",
                    "int32",
                    (SymDim("arg_history_control0"), SymDim("arg_history_control1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_previous",
                    "int32",
                    (SymDim("arg_history_previous0"), SymDim("arg_history_previous1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_rows",
                    "int32",
                    (SymDim("arg_history_rows0"), SymDim("arg_history_rows1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_history_state",
                    "float32",
                    (
                        SymDim("arg_history_state0"),
                        SymDim("arg_history_state1"),
                        SymDim("arg_history_state2"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_inputs",
                    "float32",
                    (
                        SymDim("arg_inputs0"),
                        SymDim("arg_inputs1"),
                        SymDim("arg_inputs2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "arg_integration_status",
                    "int32",
                    (
                        SymDim("arg_integration_status0"),
                        SymDim("arg_integration_status1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int, worlds: int = 1) -> LaunchConfig:
        assert jobs > 0 and worlds > 0
        return LaunchConfig(grid=(jobs, worlds, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        arg_history_control: CuteTensorLike,
        arg_history_previous: CuteTensorLike,
        arg_history_rows: CuteTensorLike,
        arg_history_state: CuteTensorLike,
        arg_inputs: CuteTensorLike,
        arg_integration_status: Addressable,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        arg_history_control_view: GMemWrite[I32] = GMemWrite(
            arg_history_control, alignment_bytes=4
        )
        arg_history_previous_view: GMemWrite[I32] = GMemWrite(
            arg_history_previous, alignment_bytes=4
        )
        arg_history_rows_view: GMemRead[I32] = GMemRead(
            arg_history_rows, alignment_bytes=4
        )
        arg_history_state_view: GMemReadWrite[F32] = GMemReadWrite(
            arg_history_state, alignment_bytes=4
        )
        arg_inputs_view: GMemRead[F32] = GMemRead(arg_inputs, alignment_bytes=4)
        arg_integration_status_view: GMemReadWrite[I32] = GMemReadWrite(
            arg_integration_status, alignment_bytes=4
        )
        flags = StatusFlags(
            self.spec,
            arg_integration_status.iterator,
            cutlass.Int64(arg_integration_status.stride[0]),
        )
        self.kernel(
            arg_history_control_view,
            arg_history_previous_view,
            arg_history_rows_view,
            arg_history_state_view,
            arg_inputs_view,
            arg_integration_status_view,
            jobs,
            cute.size(arg_history_rows, mode=[1]),
            flags,
        ).launch(
            grid=(jobs, cute.size(arg_integration_status, mode=[0]), 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        arg_history_control: GMemWrite[I32],
        arg_history_previous: GMemWrite[I32],
        arg_history_rows: GMemRead[I32],
        arg_history_state: GMemReadWrite[F32],
        arg_inputs: GMemRead[F32],
        arg_integration_status: GMemReadWrite[I32],
        jobs: Int32,
        capacity: Int32,
        flags: StatusFlags[ResetSpec],
    ) -> None:
        bx, world, _ = cute.arch.block_idx()
        count = min(arg_integration_status.load((world, 1)), capacity)
        if bx == 0:
            arg_history_control.store(count, (world, 1))
        for row in cutlass.range(
            bx * 128 + cute.arch.thread_idx()[0], count, jobs * 128
        ):
            slot = cutlass.Int32(arg_history_rows.load((world, row)))
            if slot >= 0:
                arg_history_previous.store(slot, (world, row))
                (packet,) = local_arrays(1, (8,), cutlass.Float32)
                normal, force = local_arrays(2)
                for k in cutlass.range_constexpr(8):
                    packet[k] = arg_history_state.load((world, slot, k))
                for k in cutlass.range_constexpr(3):
                    normal[k] = packet[4 + k]
                    force[k] = cutlass.Float32(arg_inputs.load((world, slot, 17 + k)))
                fn = dot(force, normal)
                for k in cutlass.range_constexpr(3):
                    packet[k] = force[k]
                    if not abs(force[k]) < cutlass.Float32(float("inf")):
                        flags.set(world, cutlass.Int32(2))
                packet[7] = 1.0 if fn > 0 else packet[7] * EPISODE_DECAY
                for k in cutlass.range_constexpr(8):
                    arg_history_state.store(packet[k], (world, slot, k))
