"""Initialization of BSR arena, row intervals and work partitions."""

from cutlass.cute import Boolean, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I8, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.core.fields.spec import Field
from enjade.solver.assembly.bsr.initialization.spec import InitializationSpec, ResetSpec


@aot_kernel("assembly_bsr_runtime_arena")
class ArenaKernel(CuteKernel[InitializationSpec]):
    @classmethod
    def default_spec(cls) -> InitializationSpec:
        return InitializationSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_arena",
            tensors=(
                SymbolicTensorSpec(
                    "tree",
                    "int8",
                    (SymDim("tree0"),),
                    4,
                    "write",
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
        tree: CuteTensorLike,
        row_arena: Boolean,
        occupied: Int32,
        pool: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(tree, mode=[0])
        if n > 0:
            tree_view: GMemWrite[I8] = GMemWrite(tree, alignment_bytes=4)
            self.kernel(
                tree_view,
                row_arena,
                occupied,
                pool,
                cutlass.Int32(cute.size(tree, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        tree: GMemWrite[I8],
        row_arena: Boolean,
        occupied: Int32,
        pool: Int32,
        tree_extent0: Int32,
    ) -> None:
        unit = min(8, pool) if row_arena else 8
        n = tree_extent0
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            node = block * 128 + lane
            if node < n:
                value = cutlass.Int32(-1)
                if node > 0:
                    depth = 31 - cute.arch.clz(node)
                    span = cutlass.Int32(pool >> depth)
                    base = cutlass.Int32((node - (1 << depth)) * span)
                    parent_base = base // (span * 2) * (span * 2)
                    if node == 1 or (
                        parent_base < occupied and parent_base + 2 * span > occupied
                    ):
                        free = cutlass.Int32(
                            min(span, max(0, base + span - occupied)) // unit
                        )
                        if free > 0:
                            value = cutlass.Int32(
                                31 - cute.arch.clz(cutlass.Uint32(free))
                            )
                tree.store(cutlass.Int8(value), node)


@aot_kernel("assembly_bsr_runtime_intervals")
class IntervalsKernel(CuteKernel[InitializationSpec]):
    @classmethod
    def default_spec(cls) -> InitializationSpec:
        return InitializationSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_intervals",
            tensors=(
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ends",
                    "int32",
                    (SymDim("contact_ends0"), SymDim("contact_ends1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "reservations",
                    "int32",
                    (SymDim("reservations0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_offsets",
                    "int32",
                    (SymDim("contact_offsets0"), SymDim("contact_offsets1")),
                    4,
                    "write",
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
        rows: CuteTensorLike,
        contact_ends: CuteTensorLike,
        reservations: CuteTensorLike,
        contact_offsets: CuteTensorLike,
        reserve: Int32,
        dense: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = max(
            cute.size(rows, mode=[0]),
            4 * cute.size(contact_ends, mode=[1]),
            cute.size(contact_ends, mode=[1]) + 1,
        )
        if n > 0:
            rows_view: GMemWrite[I32] = GMemWrite(rows, alignment_bytes=4)
            contact_ends_view: GMemWrite[I32] = GMemWrite(
                contact_ends, alignment_bytes=4
            )
            reservations_view: GMemWrite[I32] = GMemWrite(
                reservations, alignment_bytes=4
            )
            contact_offsets_view: GMemWrite[I32] = GMemWrite(
                contact_offsets, alignment_bytes=4
            )
            self.kernel(
                rows_view,
                contact_ends_view,
                reservations_view,
                contact_offsets_view,
                reserve,
                dense,
                cutlass.Int32(cute.size(contact_ends, mode=[1])),
                cutlass.Int32(cute.size(rows, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        rows: GMemWrite[I32],
        contact_ends: GMemWrite[I32],
        reservations: GMemWrite[I32],
        contact_offsets: GMemWrite[I32],
        reserve: Int32,
        dense: Int32,
        contact_ends_extent1: Int32,
        rows_extent0: Int32,
    ) -> None:
        geometry = contact_ends_extent1
        nodes = (rows_extent0 - 1) // 4
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            i = block * 128 + lane
            if i < 4 * geometry:
                reservations.store(reserve if i < geometry else 0, i)
            if i <= geometry:
                contact_offsets.store(i * reserve if i < geometry else 0, (0, i))
            if i < geometry:
                contact_ends.store(i * reserve, (0, i))
            if i < 4 * nodes + 1:
                rows.store(0, i)
                if dense != 0 and i < 4 * nodes:
                    if i % 4 < 2:
                        rows.store(i // 4 * nodes, i)
                    elif i % 4 == 2:
                        rows.store(nodes, i)


@aot_kernel("assembly_bsr_runtime_work_plan")
class WorkPlanKernel(CuteKernel[InitializationSpec]):
    @classmethod
    def default_spec(cls) -> InitializationSpec:
        return InitializationSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_work_plan",
            tensors=(
                SymbolicTensorSpec(
                    "bounds",
                    "int32",
                    (SymDim("bounds0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "start",
                    "int32",
                    (SymDim("start0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "size",
                    "int32",
                    (SymDim("size0"),),
                    4,
                    "write",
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
        bounds: CuteTensorLike,
        start: CuteTensorLike,
        size: CuteTensorLike,
        body_dofs: Int32,
        solver_soft: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = max(cute.size(start, mode=[0]), cute.size(bounds, mode=[0]))
        if n > 0:
            bounds_view: GMemWrite[I32] = GMemWrite(bounds, alignment_bytes=4)
            start_view: GMemWrite[I32] = GMemWrite(start, alignment_bytes=4)
            size_view: GMemWrite[I32] = GMemWrite(size, alignment_bytes=4)
            self.kernel(
                bounds_view,
                start_view,
                size_view,
                body_dofs,
                solver_soft,
                cutlass.Int32(cute.size(start, mode=[0])),
                cutlass.Int32(cute.size(bounds, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        bounds: GMemWrite[I32],
        start: GMemWrite[I32],
        size: GMemWrite[I32],
        body_dofs: Int32,
        solver_soft: Int32,
        start_extent0: Int32,
        bounds_extent0: Int32,
    ) -> None:
        dofs = start_extent0
        blocks = bounds_extent0 - 1
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            i = block * 128 + lane
            if i < dofs:
                width = 3 if i < 3 * solver_soft else body_dofs
                base = 0 if i < 3 * solver_soft else 3 * solver_soft
                start.store(base + (i - base) // width * width, i)
                size.store(width, i)
            if i <= blocks:
                units = solver_soft + (dofs - 3 * solver_soft) // body_dofs
                unit = cutlass.Int32(cutlass.Int64(i) * units // blocks)
                bounds.store(
                    max(
                        min(unit, solver_soft) * 3
                        + max(unit - solver_soft, 0) * body_dofs,
                        dofs - 288 * (blocks - i),
                    ),
                    i,
                )
                if i == blocks:
                    bounds.store(dofs, i)


@aot_kernel("assembly_bsr_runtime_reset")
@variants(ResetSpec(False), ResetSpec(True))
class ResetKernel(CuteKernel[ResetSpec]):
    @classmethod
    def default_spec(cls) -> ResetSpec:
        return ResetSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_reset",
            tensors=(
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (SymDim("control0"), SymDim("control1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order_offsets",
                    "int32",
                    (SymDim("order_offsets0"), SymDim("order_offsets1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_ends",
                    "int32",
                    (SymDim("contact_ends0"), SymDim("contact_ends1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_offsets",
                    "int32",
                    (SymDim("contact_offsets0"), SymDim("contact_offsets1")),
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
                    "cursor",
                    "int32",
                    (SymDim("cursor0"), SymDim("cursor1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "bits",
                    "uint32",
                    (SymDim("bits0"), SymDim("bits1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.indices_only,
                ),
                SymbolicTensorSpec(
                    "pattern",
                    "uint32",
                    (SymDim("pattern0"), SymDim("pattern1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=not self.spec.indices_only,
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
        control: CuteTensorLike,
        order_offsets: CuteTensorLike,
        contact_ends: CuteTensorLike,
        contact_offsets: CuteTensorLike,
        integers: CuteTensorLike,
        cursor: CuteTensorLike,
        bits: CuteTensorLike | None,
        pattern: CuteTensorLike | None,
        stream: CuteStreamLike,
    ) -> None:
        count = cute.size(cursor, mode=[1])
        width = cutlass.Int32(0)
        pattern_count = cutlass.Int32(0)
        if cutlass.const_expr(not self.spec.indices_only):
            assert bits is not None and pattern is not None
            width = cutlass.Int32(cute.size(bits, mode=[1]))
            pattern_count = cutlass.Int32(cute.size(pattern, mode=[0]))
            count = max(count, pattern_count * width)
        if count > 0:
            control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
            order_view: GMemWrite[I32] = GMemWrite(order_offsets, alignment_bytes=4)
            ends_view: GMemRead[I32] = GMemRead(contact_ends, alignment_bytes=4)
            offsets_view: GMemRead[I32] = GMemRead(contact_offsets, alignment_bytes=4)
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            cursor_view: GMemWrite[I32] = GMemWrite(cursor, alignment_bytes=4)
            if cutlass.const_expr(not self.spec.indices_only):
                assert bits is not None and pattern is not None
                bits_view: GMemWrite[U32] = GMemWrite(bits, alignment_bytes=4)
                pattern_view: GMemRead[U32] = GMemRead(pattern, alignment_bytes=4)
                self.kernel(
                    control_view,
                    order_view,
                    ends_view,
                    offsets_view,
                    integers_view,
                    cursor_view,
                    bits_view,
                    pattern_view,
                    cutlass.Int32(cute.size(cursor, mode=[1])),
                    width,
                    pattern_count,
                ).launch(
                    grid=(cute.ceil_div(count, 128), 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                )
            else:
                self.indices_kernel(
                    control_view,
                    order_view,
                    ends_view,
                    offsets_view,
                    integers_view,
                    cursor_view,
                    cutlass.Int32(cute.size(cursor, mode=[1])),
                ).launch(
                    grid=(cute.ceil_div(count, 128), 1, 1),
                    block=(128, 1, 1),
                    stream=stream,
                )

    @cute.kernel
    def kernel(
        self,
        control: GMemRead[I32],
        order_offsets: GMemWrite[I32],
        contact_ends: GMemRead[I32],
        contact_offsets: GMemRead[I32],
        integers: GMemRead[I32],
        cursor: GMemWrite[I32],
        bits: GMemWrite[U32],
        pattern: GMemRead[U32],
        cursor_count: Int32,
        width: Int32,
        pattern_count: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        if (
            cutlass.Int32(control.load((0, 3))) != 0
            or cutlass.Int32(control.load((0, 0))) == 1
        ):
            at = block * 128 + thread
            if at < cursor_count:
                cursor.store(0, (0, at))
                order_offsets.store(
                    cutlass.Int32(contact_offsets.load((0, at))), (0, at)
                )
                order_offsets.store(
                    cutlass.Int32(contact_ends.load((0, at))), (0, cursor_count + at)
                )
            if at < pattern_count * width:
                row = (
                    cutlass.Int32(integers.load((0, Field.soft_vertex_count)))
                    + at // width
                )
                bits.store(pattern.load((at // width, at % width)), (row, at % width))

    @cute.kernel
    def indices_kernel(
        self,
        control: GMemRead[I32],
        order_offsets: GMemWrite[I32],
        contact_ends: GMemRead[I32],
        contact_offsets: GMemRead[I32],
        integers: GMemRead[I32],
        cursor: GMemWrite[I32],
        cursor_count: Int32,
    ) -> None:
        at = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if (
            cutlass.Int32(control.load((0, 3))) != 0
            or cutlass.Int32(control.load((0, 0))) == 1
        ) and at < cursor_count:
            cursor.store(0, (0, at))
            order_offsets.store(cutlass.Int32(contact_offsets.load((0, at))), (0, at))
            order_offsets.store(
                cutlass.Int32(contact_ends.load((0, at))), (0, cursor_count + at)
            )
