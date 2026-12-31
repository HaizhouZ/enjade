"""Retire stale contact rows and recycle their slots."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.operators.blocks.common import retire_rows_typed
from enjade.core.operators.blocks.components import (
    RetirementControl,
    RetirementCounter,
    RetirementStatus,
)
from enjade.core.operators.blocks.spec import RetirementSpec


@aot_kernel("assembly_bsr_runtime_retire")
class RetireKernel(CuteKernel[RetirementSpec]):
    @classmethod
    def default_spec(cls) -> RetirementSpec:
        return RetirementSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_retire",
            tensors=(
                SymbolicTensorSpec(
                    "contact_sources",
                    "int32",
                    (SymDim("contact_sources0"), SymDim("contact_sources1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (SymDim("control0"), SymDim("control1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order_rank",
                    "int32",
                    (SymDim("order_rank0"), SymDim("order_rank1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "previous",
                    "int32",
                    (SymDim("previous0"), SymDim("previous1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "seen",
                    "int32",
                    (SymDim("seen0"), SymDim("seen1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "free",
                    "int32",
                    (SymDim("free0"), SymDim("free1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (SymDim("ids0"), SymDim("ids1"), SymDim("ids2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "free_count",
                    "int32",
                    (SymDim("free_count0"),),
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
        contact_sources: CuteTensorLike,
        control: Addressable,
        order_rank: CuteTensorLike,
        previous: CuteTensorLike,
        seen: CuteTensorLike,
        free: CuteTensorLike,
        ids: CuteTensorLike,
        status: Addressable,
        free_count: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(previous, mode=[1])
        if n > 0:
            source_v: GMemWrite[I32] = GMemWrite(contact_sources, alignment_bytes=4)
            control_v: GMemReadWrite[I32] = GMemReadWrite(control, alignment_bytes=4)
            rank_v: GMemReadWrite[I32] = GMemReadWrite(order_rank, alignment_bytes=4)
            previous_v: GMemRead[I32] = GMemRead(previous, alignment_bytes=4)
            seen_v: GMemReadWrite[I32] = GMemReadWrite(seen, alignment_bytes=4)
            free_v: GMemWrite[I32] = GMemWrite(free, alignment_bytes=4)
            ids_v: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
            status_v: GMemWrite[I32] = GMemWrite(
                RetirementStatus(self.spec, status.iterator), alignment_bytes=4
            )
            counter_v: GMemRead[I32] = GMemRead(
                RetirementCounter(self.spec, free_count.iterator), alignment_bytes=4
            )
            flag = RetirementControl(self.spec, control.iterator)
            self.kernel(
                source_v,
                control_v,
                rank_v,
                previous_v,
                seen_v,
                free_v,
                ids_v,
                status_v,
                counter_v,
                flag,
                cutlass.Int32(cute.size(control, mode=[1])),
                cutlass.Int32(cute.size(ids, mode=[2])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        contact_sources: GMemWrite[I32],
        control: GMemReadWrite[I32],
        order_rank: GMemReadWrite[I32],
        previous: GMemRead[I32],
        seen: GMemReadWrite[I32],
        free: GMemWrite[I32],
        ids: GMemRead[I32],
        status: GMemWrite[I32],
        free_count: GMemRead[I32],
        control_flag: RetirementControl,
        control_width: Int32,
        id_capacity: Int32,
    ) -> None:
        retire_rows_typed(
            contact_sources,
            control,
            order_rank,
            previous,
            seen,
            free,
            status,
            free_count,
            control_flag,
            control_width,
            id_capacity,
        )
