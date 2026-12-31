"""Compact MPM contact matrix and residual assembly."""

from __future__ import annotations

from cutlass.cute import Boolean, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.components import AtomicFlags
from enjade.backend.device.spec import Addressable
from enjade.backend.math.common import sym_index
from enjade.core.fields.spec import Field
from enjade.core.geometry.response.common import affine_point_jacobian
from enjade.core.operators.blocks.common import contact_point, find_column, jacobian
from enjade.domains.mpm.mpm_contact.components import MatrixAdd, VectorAdd
from enjade.domains.mpm.mpm_contact.spec import ContactSpec
from enjade.domains.mpm.mpm_contact.workspace import (
    ContactFloatWorkspace,
    ContactIntegerWorkspace,
    ContactScanWorkspace,
)


@aot_kernel("model_mpm_solver_contact")
@variants(ContactSpec(6), ContactSpec(12))
class ContactKernel(CuteKernel[ContactSpec]):
    @classmethod
    def default_spec(cls) -> ContactSpec:
        return ContactSpec(6)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="contact",
            tensors=(
                SymbolicTensorSpec(
                    "body_basis",
                    "float32",
                    (
                        SymDim("body_basis0"),
                        SymDim("body_basis1"),
                        SymDim("body_basis2"),
                        SymDim("body_basis3"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 12,
                ),
                SymbolicTensorSpec(
                    "body_points",
                    "float32",
                    (
                        SymDim("body_points0"),
                        SymDim("body_points1"),
                        SymDim("body_points2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                    optional=True,
                    enabled=self.spec.width == 12,
                ),
                SymbolicTensorSpec(
                    "trial",
                    "float32",
                    (
                        SymDim("trial0"),
                        SymDim("trial1"),
                        SymDim("trial2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "control",
                    "int32",
                    (
                        SymDim("control0"),
                        SymDim("control1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_data",
                    "float32",
                    (
                        SymDim("history_data0"),
                        SymDim("history_data1"),
                        SymDim("history_data2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "history_rows",
                    "int32",
                    (
                        SymDim("history_rows0"),
                        SymDim("history_rows1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contact_inputs",
                    "float32",
                    (
                        SymDim("contact_inputs0"),
                        SymDim("contact_inputs1"),
                        SymDim("contact_inputs2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (
                        SymDim("diagnostic0"),
                        SymDim("diagnostic1"),
                    ),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (
                        SymDim("metadata0"),
                        SymDim("metadata1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "grid_ids",
                    "int32",
                    (SymDim("grid_ids0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "layout",
                    "int32",
                    (SymDim("layout0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "mapped",
                    "int32",
                    (
                        SymDim("mapped0"),
                        SymDim("mapped1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (
                        SymDim("integers0"),
                        SymDim("integers1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "positions",
                    "float32",
                    (
                        SymDim("positions0"),
                        SymDim("positions1"),
                        SymDim("positions2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "ids",
                    "int32",
                    (
                        SymDim("ids0"),
                        SymDim("ids1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (
                        SymDim("weights0"),
                        SymDim("weights1"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coefficients",
                    "float32",
                    (SymDim("coefficients0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inverse",
                    "float32",
                    (
                        SymDim("inverse0"),
                        SymDim("inverse1"),
                    ),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rhs",
                    "float32",
                    (SymDim("rhs0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(32, 1, 1), smem_bytes=1024)

    @cute.jit
    def launch(
        self,
        body_basis: CuteTensorLike | None,
        body_points: CuteTensorLike | None,
        trial: CuteTensorLike,
        control: CuteTensorLike,
        history_data: CuteTensorLike,
        history_rows: CuteTensorLike,
        contact_inputs: CuteTensorLike,
        diagnostic: Addressable,
        metadata: CuteTensorLike,
        rows: CuteTensorLike,
        grid_ids: CuteTensorLike,
        layout: CuteTensorLike,
        mapped: CuteTensorLike,
        integers: CuteTensorLike,
        positions: CuteTensorLike,
        ids: CuteTensorLike,
        weights: CuteTensorLike,
        analytic: Boolean,
        solver_soft: Int32,
        workers: Int32,
        coefficients: Addressable,
        inverse: Addressable,
        rhs: Addressable,
        status: Addressable,
        stream: CuteStreamLike,
    ) -> None:
        body_basis_views: tuple[GMemRead[F32], ...] = (
            (GMemRead(body_basis, alignment_bytes=4),) if body_basis is not None else ()
        )
        body_points_views: tuple[GMemRead[F32], ...] = (
            (GMemRead(body_points, alignment_bytes=4),)
            if body_points is not None
            else ()
        )
        trial_view: GMemRead[F32] = GMemRead(trial, alignment_bytes=4)
        control_view: GMemRead[I32] = GMemRead(control, alignment_bytes=4)
        history_data_view: GMemRead[F32] = GMemRead(history_data, alignment_bytes=4)
        history_rows_view: GMemRead[I32] = GMemRead(history_rows, alignment_bytes=4)
        contact_inputs_view: GMemRead[F32] = GMemRead(contact_inputs, alignment_bytes=4)
        diagnostic_view: GMemReadWrite[I32] = GMemReadWrite(
            diagnostic, alignment_bytes=4
        )
        metadata_view: GMemRead[I32] = GMemRead(metadata, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        grid_ids_view: GMemRead[I32] = GMemRead(grid_ids, alignment_bytes=4)
        layout_view: GMemRead[I32] = GMemRead(layout, alignment_bytes=4)
        mapped_view: GMemRead[I32] = GMemRead(mapped, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        positions_view: GMemRead[F32] = GMemRead(positions, alignment_bytes=4)
        ids_view: GMemRead[I32] = GMemRead(ids, alignment_bytes=4)
        weights_view: GMemRead[F32] = GMemRead(weights, alignment_bytes=4)
        coefficients_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(
                self.spec,
                coefficients.iterator,
                cutlass.Int64(cute.get(coefficients.stride, mode=[0])),
            ),
            alignment_bytes=4,
        )
        inverse_view: GMemWrite[F32] = GMemWrite(
            MatrixAdd(
                self.spec,
                inverse.iterator,
                cutlass.Int64(cute.get(inverse.stride, mode=[0])),
                cutlass.Int64(cute.get(inverse.stride, mode=[1])),
            ),
            alignment_bytes=4,
        )
        rhs_view: GMemWrite[F32] = GMemWrite(
            VectorAdd(
                self.spec, rhs.iterator, cutlass.Int64(cute.get(rhs.stride, mode=[0]))
            ),
            alignment_bytes=4,
        )
        status_view: GMemWrite[I32] = GMemWrite(
            AtomicFlags(self.spec, status.iterator), alignment_bytes=4
        )
        diagnostic_component = AtomicFlags(self.spec, diagnostic.iterator)
        self.kernel(
            body_basis_views,
            body_points_views,
            trial_view,
            control_view,
            history_data_view,
            history_rows_view,
            contact_inputs_view,
            diagnostic_view,
            metadata_view,
            rows_view,
            grid_ids_view,
            layout_view,
            mapped_view,
            integers_view,
            positions_view,
            ids_view,
            weights_view,
            analytic,
            solver_soft,
            workers,
            coefficients_view,
            inverse_view,
            rhs_view,
            status_view,
            cute.size(contact_inputs, mode=[1]),
            cute.size(grid_ids, mode=[0]),
            cute.size(ids, mode=[0]),
            diagnostic_component,
        ).launch(grid=(workers, 1, 1), block=(32, 1, 1), smem=1024, stream=stream)

    @cute.kernel
    def kernel(
        self,
        body_basis_views: tuple[GMemRead[F32], ...],
        body_points_views: tuple[GMemRead[F32], ...],
        trial: GMemRead[F32],
        control: GMemRead[I32],
        history_data: GMemRead[F32],
        history_rows: GMemRead[I32],
        contact_inputs: GMemRead[F32],
        diagnostic: GMemReadWrite[I32],
        metadata: GMemRead[I32],
        rows: GMemRead[I32],
        grid_ids: GMemRead[I32],
        layout: GMemRead[I32],
        mapped: GMemRead[I32],
        integers: GMemRead[I32],
        positions: GMemRead[F32],
        ids: GMemRead[I32],
        weights: GMemRead[F32],
        analytic: Boolean,
        solver_soft: Int32,
        workers: Int32,
        coefficients: GMemWrite[F32],
        inverse: GMemWrite[F32],
        rhs: GMemWrite[F32],
        status: GMemWrite[I32],
        contact_capacity: Int32,
        grid_count: Int32,
        id_count: Int32,
        diagnostic_component: AtomicFlags[ContactSpec],
    ) -> None:
        diagnostic_flag: GMemWrite[I32] = GMemWrite(
            diagnostic_component, alignment_bytes=4
        )
        smem = cutlass.utils.SmemAllocator()
        integers_shared = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((32,)), 4
        )
        floats_shared = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((172,)), 4
        )
        scan_shared = smem.allocate_tensor(cutlass.Int32, cute.make_layout((1,)), 4)
        block = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        if diagnostic.load((0, 0)) == 0:
            for item in cutlass.range(
                block,
                min(control.load((0, 1)), contact_capacity),
                cute.arch.grid_dim()[0],
            ):
                slot = cutlass.Int32(history_rows.load((0, item)))
                if slot >= 0:
                    with (
                        ContactIntegerWorkspace(self.spec, integers_shared) as iw,
                        ContactFloatWorkspace(self.spec, floats_shared) as fw,
                        ContactScanWorkspace(self.spec, scan_shared) as sw,
                    ):
                        point = cute.make_rmem_tensor(
                            cute.make_layout((3,)), cutlass.Float32
                        )
                        with iw.produce_stage() as idst, fw.produce_stage() as fdst:
                            if thread < 9:
                                fdst.store(
                                    contact_inputs.load(
                                        (
                                            0,
                                            slot,
                                            11 + sym_index(thread // 3, thread % 3, 3),
                                        )
                                    ),
                                    160 + thread,
                                )
                            if thread < 3:
                                fdst.store(
                                    contact_inputs.load((0, slot, 8 + thread)),
                                    169 + thread,
                                )
                            if thread < 16:
                                corner, part = (thread // 4, thread % 4)
                                vertex = cutlass.Float32(
                                    contact_inputs.load((0, slot, corner))
                                ).bitcast(cutlass.Int32)
                                weight = cutlass.Float32(0)
                                first = cutlass.Boolean(True)
                                for other in cutlass.range_constexpr(4):
                                    if (
                                        cutlass.Float32(
                                            contact_inputs.load((0, slot, other))
                                        ).bitcast(cutlass.Int32)
                                        == vertex
                                    ):
                                        weight += contact_inputs.load(
                                            (0, slot, 4 + other)
                                        )
                                        if other < corner:
                                            first = False
                                if not first:
                                    weight = cutlass.Float32(0)
                                node = cutlass.Int32(-1)
                                scale = cutlass.Float32(0)
                                for a in cutlass.range_constexpr(3):
                                    for b in cutlass.range_constexpr(3):
                                        fdst.store(
                                            cutlass.Float32(0), 9 * thread + 3 * a + b
                                        )
                                if vertex >= 0:
                                    if vertex < solver_soft:
                                        if vertex < grid_count + id_count:
                                            proxy = vertex - grid_count
                                            node = cutlass.Int32(
                                                mapped.load((proxy, part))
                                            )
                                            scale = weight * cutlass.Float32(
                                                weights.load((proxy, part))
                                            )
                                        elif part == 0:
                                            node = (
                                                cutlass.Int32(layout.load(0))
                                                + vertex
                                                - grid_count
                                                - id_count
                                            )
                                            scale = weight
                                        for a in cutlass.range_constexpr(3):
                                            fdst.store(scale, 9 * thread + 3 * a + a)
                                    elif part < self.spec.width // 3:
                                        body = cutlass.Int32(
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
                                        node = (
                                            cutlass.Int32(layout.load(1))
                                            + self.spec.width // 3 * body
                                            + part
                                        )
                                        if cutlass.const_expr(self.spec.width == 12):
                                            for k in cutlass.range_constexpr(3):
                                                point[k] = body_points_views[0].load(
                                                    (vertex - solver_soft, k, 0)
                                                )
                                                if (
                                                    analytic
                                                    and history_data.load(
                                                        (0, 16 + corner, slot)
                                                    )
                                                    > 0
                                                ):
                                                    point[k] = history_data.load(
                                                        (0, 20 + 3 * corner + k, slot)
                                                    )
                                            for a in cutlass.range_constexpr(3):
                                                for b in cutlass.range_constexpr(3):
                                                    fdst.store(
                                                        weight
                                                        * affine_point_jacobian(
                                                            body_basis_views[0],
                                                            0,
                                                            body,
                                                            point,
                                                            a,
                                                            b + 3 * part,
                                                        ),
                                                        9 * thread + 3 * a + b,
                                                    )
                                        else:
                                            contact_point(
                                                positions,
                                                history_data,
                                                trial,
                                                slot,
                                                corner,
                                                vertex,
                                                point,
                                                analytic,
                                            )
                                            for a in cutlass.range_constexpr(3):
                                                point[a] = weight * (
                                                    point[a] - trial.load((0, body, a))
                                                )
                                            for a in cutlass.range_constexpr(3):
                                                for b in cutlass.range_constexpr(3):
                                                    value = (
                                                        weight * cutlass.Float32(a == b)
                                                        if part == 0
                                                        else jacobian(point, a, b + 3)
                                                    )
                                                    fdst.store(
                                                        value, 9 * thread + 3 * a + b
                                                    )
                                idst.store(node, thread)
                        cute.arch.sync_threads()
                        combined = cute.make_rmem_tensor(
                            cute.make_ordered_layout((3, 3), order=(1, 0)),
                            cutlass.Float32,
                        )
                        diagonal = cutlass.Float32(0)
                        unique = cutlass.Boolean(thread < 16)
                        for a in cutlass.range_constexpr(3):
                            for b in cutlass.range_constexpr(3):
                                combined[a, b] = cutlass.Float32(0)
                        with iw.consume_stage() as isrc, fw.consume_stage() as fsrc:
                            if thread < 16:
                                own = isrc.as_read_view().load(thread)
                                unique = own >= 0
                                for other in cutlass.range(16):
                                    if isrc.as_read_view().load(other) == own:
                                        if other < thread:
                                            unique = False
                                        for a in cutlass.range_constexpr(3):
                                            for b in cutlass.range_constexpr(3):
                                                combined[a, b] += (
                                                    fsrc.as_read_view().load(
                                                        9 * other + 3 * a + b
                                                    )
                                                )
                                if own >= 0 and own < cutlass.Int32(layout.load(1)):
                                    diagonal = combined[0, 0] * combined[0, 0]
                        cute.arch.sync_threads()
                        value = cutlass.Int32(unique)
                        inclusive = value
                        for level in cutlass.range_constexpr(5):
                            other = cute.arch.shuffle_sync_up(
                                inclusive, 1 << level, mask_and_clamp=0
                            )
                            if thread >= 1 << level:
                                inclusive += other
                        with sw.produce_stage() as scan_dst:
                            if thread == 31:
                                scan_dst.store(inclusive, 0)
                        cute.arch.sync_threads()
                        with sw.consume_stage() as scan_src:
                            count = scan_src.as_read_view().load(0)
                        rank = inclusive - value
                        with iw.produce_stage() as idst, fw.produce_stage() as fdst:
                            if unique:
                                idst.store(thread, 16 + rank)
                                fdst.store(diagonal, 144 + thread)
                                for a in cutlass.range_constexpr(3):
                                    for b in cutlass.range_constexpr(3):
                                        fdst.store(
                                            combined[a, b], 9 * thread + 3 * a + b
                                        )
                        cute.arch.sync_threads()
                        with iw.consume_stage() as isrc, fw.consume_stage() as fsrc:
                            for pair_index in cutlass.range(thread, count * count, 32):
                                left = isrc.as_read_view().load(
                                    16 + pair_index // count
                                )
                                right = isrc.as_read_view().load(
                                    16 + pair_index % count
                                )
                                row, column = (
                                    isrc.as_read_view().load(left),
                                    isrc.as_read_view().load(right),
                                )
                                soft = cutlass.Int32(layout.load(1))
                                emit = row < soft or (row - soft) // (
                                    self.spec.width // 3
                                ) != (column - soft) // (self.spec.width // 3)
                                if emit and row <= column:
                                    at = find_column(
                                        metadata,
                                        cutlass.Int32(rows.load(4 * row)),
                                        cutlass.Int32(rows.load(4 * row + 1)),
                                        column,
                                    )
                                    found = cutlass.Boolean(False)
                                    if at < cutlass.Int32(rows.load(4 * row + 1)):
                                        found = metadata.load((at, 0)) == column
                                    if found:
                                        for a in cutlass.range_constexpr(3):
                                            for b in cutlass.range_constexpr(3):
                                                result = cutlass.Float32(0)
                                                if row >= soft:
                                                    for k in cutlass.range_constexpr(3):
                                                        for (
                                                            l
                                                        ) in cutlass.range_constexpr(3):
                                                            result += (
                                                                fsrc.as_read_view().load(
                                                                    9 * left + 3 * k + a
                                                                )
                                                                * fsrc.as_read_view().load(
                                                                    160 + 3 * k + l
                                                                )
                                                                * fsrc.as_read_view().load(
                                                                    9 * right
                                                                    + 3 * l
                                                                    + b
                                                                )
                                                            )
                                                elif column < soft:
                                                    result = (
                                                        fsrc.as_read_view().load(
                                                            9 * left
                                                        )
                                                        * fsrc.as_read_view().load(
                                                            160 + 3 * a + b
                                                        )
                                                        * fsrc.as_read_view().load(
                                                            9 * right
                                                        )
                                                    )
                                                else:
                                                    for k in cutlass.range_constexpr(3):
                                                        result += (
                                                            fsrc.as_read_view().load(
                                                                9 * left
                                                            )
                                                            * fsrc.as_read_view().load(
                                                                160 + 3 * a + k
                                                            )
                                                            * fsrc.as_read_view().load(
                                                                9 * right + 3 * k + b
                                                            )
                                                        )
                                                coefficients.store(
                                                    result, 9 * at + 3 * a + b
                                                )
                                    else:
                                        diagnostic_flag.store(cutlass.Int32(1), 0)
                                        status.store(cutlass.Int32(2048), 0)
                            if thread < count:
                                index = isrc.as_read_view().load(16 + thread)
                                row = isrc.as_read_view().load(index)
                                if row < cutlass.Int32(layout.load(1)):
                                    for a in cutlass.range_constexpr(3):
                                        force = cutlass.Float32(0)
                                        for k in cutlass.range_constexpr(3):
                                            force += fsrc.as_read_view().load(
                                                9 * index + 3 * k + a
                                            ) * fsrc.as_read_view().load(169 + k)
                                        rhs.store(force, 3 * row + a)
                                        for b in cutlass.range_constexpr(3):
                                            inverse.store(
                                                fsrc.as_read_view().load(144 + index)
                                                * fsrc.as_read_view().load(
                                                    160 + 3 * a + b
                                                ),
                                                (3 * row + a, 3 + b),
                                            )
                        cute.arch.sync_threads()
