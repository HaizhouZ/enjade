"""Emit fresh contact rows and atomic rigid support bits."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.core.fields.spec import Field
from enjade.solver.assembly.bsr.contact_emit.common import mark_support
from enjade.solver.assembly.bsr.contact_emit.components import (
    CursorCounter,
    SupportFlags,
)
from enjade.solver.assembly.bsr.contact_emit.spec import EmitSpec


@aot_kernel("assembly_bsr_runtime_emit")
@variants(EmitSpec(False, 2), EmitSpec(False, 4), EmitSpec(True, 2))
class EmitKernel(CuteKernel[EmitSpec]):
    @classmethod
    def default_spec(cls) -> EmitSpec:
        return EmitSpec(False, 2)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_emit",
            tensors=(
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (SymDim("control0"), SymDim("control1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_rows",
                    "int32",
                    (SymDim("history_rows0"), SymDim("history_rows1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ids",
                    "int32",
                    (
                        SymDim("contact_ids0"),
                        SymDim("contact_ids1"),
                        SymDim("contact_ids2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order_rank",
                    "int32",
                    (SymDim("order_rank0"), SymDim("order_rank1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "reserve",
                    "int32",
                    (SymDim("reserve0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "cursor",
                    "int32",
                    (SymDim("cursor0"), SymDim("cursor1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "births",
                    "int32",
                    (SymDim("births0"), SymDim("births1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "support_bits",
                    "uint32",
                    (SymDim("support_bits0"), SymDim("support_bits1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.indices_only,
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, jobs: int) -> LaunchConfig:
        assert jobs > 0
        return LaunchConfig(grid=(jobs, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        status: CuteTensorLike,
        integers: CuteTensorLike,
        control: CuteTensorLike,
        history_rows: CuteTensorLike,
        contact_ids: CuteTensorLike,
        order_rank: CuteTensorLike,
        reserve: CuteTensorLike,
        cursor: Addressable,
        births: CuteTensorLike,
        support_bits: Addressable | None,
        jobs: Int32,
        stream: CuteStreamLike,
    ) -> None:
        status_view: GMemRead[I32] = GMemRead(status, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        history_rows_view: GMemRead[I32] = GMemRead(history_rows, alignment_bytes=4)
        contact_ids_view: GMemRead[I32] = GMemRead(contact_ids, alignment_bytes=4)
        order_rank_view: GMemRead[I32] = GMemRead(order_rank, alignment_bytes=4)
        reserve_view: GMemRead[I32] = GMemRead(reserve, alignment_bytes=4)
        cursor_view: GMemReadWrite[I32] = GMemReadWrite(cursor, alignment_bytes=4)
        births_view: GMemWrite[I32] = GMemWrite(births, alignment_bytes=4)
        cursor_counter = CursorCounter(self.spec, cursor.iterator)
        if cutlass.const_expr(not self.spec.indices_only):
            assert support_bits is not None
            support_bits_view: GMemReadWrite[U32] = GMemReadWrite(
                support_bits, alignment_bytes=4
            )
            support_flags = SupportFlags(
                self.spec,
                support_bits.iterator,
                cutlass.Int32(cute.get(support_bits.stride, mode=[0])),
            )
            self.kernel(
                status_view,
                integers_view,
                control_view,
                history_rows_view,
                contact_ids_view,
                order_rank_view,
                reserve_view,
                cursor_view,
                births_view,
                support_bits_view,
                cursor_counter,
                support_flags,
                cutlass.Int32(cute.size(contact_ids, mode=[2])),
                cutlass.Int32(cute.size(cursor, mode=[1])),
            ).launch(grid=(jobs, 1, 1), block=(128, 1, 1), stream=stream)
        else:
            self.indices_kernel(
                status_view,
                integers_view,
                control_view,
                history_rows_view,
                contact_ids_view,
                order_rank_view,
                reserve_view,
                cursor_view,
                births_view,
                cursor_counter,
                cutlass.Int32(cute.size(contact_ids, mode=[2])),
                cutlass.Int32(cute.size(cursor, mode=[1])),
            ).launch(grid=(jobs, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        status: GMemRead[I32],
        integers: GMemRead[I32],
        control: GMemRead[I32],
        history_rows: GMemRead[I32],
        contact_ids: GMemRead[I32],
        order_rank: GMemRead[I32],
        reserve: GMemRead[I32],
        cursor: GMemReadWrite[I32],
        births: GMemWrite[I32],
        support_bits: GMemReadWrite[U32],
        cursor_counter: CursorCounter,
        support_flags: SupportFlags,
        contact_ids_extent2: Int32,
        cursor_extent1: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        if (
            cutlass.Int32(control.load((0, 3))) != 0
            or cutlass.Int32(control.load((0, 0))) == 1
        ) and cutlass.Int32(status.load((0, 2))) == 0:
            for row in cutlass.range(
                block * 128 + thread,
                min(cutlass.Int32(status.load((0, 1))), contact_ids_extent2),
                128 * cute.arch.grid_dim()[0],
            ):
                slot = cutlass.Int32(history_rows.load((0, row)))
                if slot >= 0:
                    ids = cute.make_rmem_tensor(
                        cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32
                    )
                    rigid = cutlass.Boolean(False)
                    for corner in cutlass.range_constexpr(4):
                        ids[corner] = cutlass.Int32(contact_ids.load((0, corner, slot)))
                        rigid = rigid or ids[corner] >= cutlass.Int32(
                            integers.load((0, Field.soft_vertex_count))
                        )
                    fresh = cutlass.Int32(order_rank.load((0, slot * 4))) < 0
                    if fresh or rigid:
                        soft = cutlass.Int32(
                            integers.load((0, Field.soft_vertex_count))
                        )
                        targets = cute.make_rmem_tensor(
                            cute.make_layout((4,)), cutlass.Int32
                        )
                        targets.fill(-1)
                        for corner in cutlass.range_constexpr(4):
                            vertex = ids[corner]
                            if vertex >= 0:
                                code = 4 * slot + corner
                                if (
                                    fresh
                                    and cutlass.Int32(order_rank.load((0, code))) < 0
                                ):
                                    at = reserve.load(
                                        3 * cursor_extent1 + vertex
                                    ) + cursor_counter.reserve(vertex)
                                    births.store(code, (0, at))
                                if rigid and (not self.spec.indices_only):
                                    body = (
                                        -1
                                        if vertex
                                        < cutlass.Int32(
                                            integers.load((0, Field.soft_vertex_count))
                                        )
                                        else cutlass.Int32(
                                            integers.load(
                                                (
                                                    0,
                                                    cutlass.Int32(
                                                        integers.load(
                                                            (0, Field.vertex_body)
                                                        )
                                                    )
                                                    + vertex,
                                                )
                                            )
                                        )
                                    )
                                    targets[corner] = (
                                        vertex
                                        if body < 0
                                        else soft + self.spec.body_parts * body
                                    )
                        mark_support(support_flags, targets, soft, self.spec.body_parts)

    @cute.kernel
    def indices_kernel(
        self,
        status: GMemRead[I32],
        integers: GMemRead[I32],
        control: GMemRead[I32],
        history_rows: GMemRead[I32],
        contact_ids: GMemRead[I32],
        order_rank: GMemRead[I32],
        reserve: GMemRead[I32],
        cursor: GMemReadWrite[I32],
        births: GMemWrite[I32],
        cursor_counter: CursorCounter,
        contact_ids_extent2: Int32,
        cursor_extent1: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        if (
            cutlass.Int32(control.load((0, 3))) != 0
            or cutlass.Int32(control.load((0, 0))) == 1
        ) and cutlass.Int32(status.load((0, 2))) == 0:
            for row in cutlass.range(
                block * 128 + thread,
                min(cutlass.Int32(status.load((0, 1))), contact_ids_extent2),
                128 * cute.arch.grid_dim()[0],
            ):
                slot = cutlass.Int32(history_rows.load((0, row)))
                if slot >= 0:
                    ids = cute.make_rmem_tensor(
                        cute.make_ordered_layout((4,), order=(0,)), cutlass.Int32
                    )
                    rigid = cutlass.Boolean(False)
                    for corner in cutlass.range_constexpr(4):
                        ids[corner] = cutlass.Int32(contact_ids.load((0, corner, slot)))
                        rigid = rigid or ids[corner] >= cutlass.Int32(
                            integers.load((0, Field.soft_vertex_count))
                        )
                    fresh = cutlass.Int32(order_rank.load((0, slot * 4))) < 0
                    if fresh or rigid:
                        soft = cutlass.Int32(
                            integers.load((0, Field.soft_vertex_count))
                        )
                        targets = cute.make_rmem_tensor(
                            cute.make_layout((4,)), cutlass.Int32
                        )
                        targets.fill(-1)
                        for corner in cutlass.range_constexpr(4):
                            vertex = ids[corner]
                            if vertex >= 0:
                                code = 4 * slot + corner
                                if (
                                    fresh
                                    and cutlass.Int32(order_rank.load((0, code))) < 0
                                ):
                                    at = reserve.load(
                                        3 * cursor_extent1 + vertex
                                    ) + cursor_counter.reserve(vertex)
                                    births.store(code, (0, at))
                                if rigid and (not self.spec.indices_only):
                                    body = (
                                        -1
                                        if vertex
                                        < cutlass.Int32(
                                            integers.load((0, Field.soft_vertex_count))
                                        )
                                        else cutlass.Int32(
                                            integers.load(
                                                (
                                                    0,
                                                    cutlass.Int32(
                                                        integers.load(
                                                            (0, Field.vertex_body)
                                                        )
                                                    )
                                                    + vertex,
                                                )
                                            )
                                        )
                                    )
                                    targets[corner] = (
                                        vertex
                                        if body < 0
                                        else soft + self.spec.body_parts * body
                                    )
