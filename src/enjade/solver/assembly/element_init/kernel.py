"""Device construction of compact assembly elements."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike, IndexLike

from enjade.backend.device.spec import Addressable
from enjade.backend.preparation.common import unique_start
from enjade.core.fields.spec import Field
from enjade.solver.assembly.element_init.common import (
    material_key,
    material_pair,
    power_scale,
    validate_material,
    write_element,
)
from enjade.solver.assembly.element_init.components import (
    MaterialError,
    MetadataFlags,
    RowIncrements,
    RowReservations,
)
from enjade.solver.assembly.element_init.spec import ElementInitSpec
from enjade.solver.assembly.element_init.workspace import (
    FloatReductionWorkspace,
    IntegerReductionWorkspace,
)


@aot_kernel("assembly_preparation_tetrahedron_elements")
class TetrahedronElementsKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_tetrahedron_elements",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "elements",
                    "uint32",
                    (SymDim("elements0"), SymDim("elements1")),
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
        integers: CuteTensorLike,
        elements: CuteTensorLike,
        tri_count: Int32,
        valid_edge_count: Int32,
        tetrahedra_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        if tetrahedra_count > 0:
            iv: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            ev: GMemWrite[U32] = GMemWrite(elements, alignment_bytes=4)
            self.kernel(iv, ev, tri_count, valid_edge_count, tetrahedra_count).launch(
                grid=(cute.ceil_div(tetrahedra_count, 128), 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        elements: GMemWrite[U32],
        tri_count: Int32,
        valid_edge_count: Int32,
        tetrahedra_count: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            element = block * 128 + lane
            if element < tetrahedra_count:
                row = (
                    cutlass.Int32(tri_count) + cutlass.Int32(valid_edge_count) + element
                )
                for corner in cutlass.range_constexpr(4):
                    elements.store(
                        cutlass.Uint32(
                            integers.load(
                                (
                                    0,
                                    integers.load((0, Field.tet_indices))
                                    + 4 * element
                                    + corner,
                                )
                            )
                        ),
                        (row, corner),
                    )
                elements.store(cutlass.Uint32(2), (row, 4))
                elements.store(cutlass.Uint32(element), (row, 5))


@aot_kernel("assembly_preparation_pair_source_flags")
class PairSourceFlagsKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_pair_source_flags",
            tensors=(
                SymbolicTensorSpec(
                    "keys",
                    "uint32",
                    (SymDim("keys0"), SymDim("keys1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order",
                    "int32",
                    (SymDim("order0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flags",
                    "int32",
                    (SymDim("flags0"), SymDim("flags1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagonals",
                    "int32",
                    (SymDim("diagonals0"),),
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
        keys: CuteTensorLike,
        order: CuteTensorLike,
        flags: CuteTensorLike,
        rows: Addressable,
        diagonals: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(keys, mode=[0])
        if n > 0:
            kv: GMemRead[U32] = GMemRead(keys, alignment_bytes=4)
            ov: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
            fv: GMemWrite[I32] = GMemWrite(flags, alignment_bytes=4)
            rv: GMemWrite[I32] = GMemWrite(
                RowIncrements(self.spec, rows.iterator),
                alignment_bytes=4,
            )
            dv: GMemWrite[I32] = GMemWrite(diagonals, alignment_bytes=4)
            self.kernel(
                kv,
                ov,
                fv,
                rv,
                dv,
                n,
                cute.size(keys, mode=[1]),
                cute.size(rows, mode=[0]),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        keys: GMemRead[U32],
        order: GMemRead[I32],
        flags: GMemWrite[I32],
        rows: GMemWrite[I32],
        diagonals: GMemWrite[I32],
        key_count: IndexLike,
        key_width: IndexLike,
        row_count: IndexLike,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            i = block * 128 + lane
            if i < key_count:
                raw = order.load(i)
                first = unique_start(keys, order, cutlass.Int32(key_width), i, raw)
                material = raw < key_count - (row_count - 2)
                flags.store(cutlass.Int32(first), (0, i))
                flags.store(
                    cutlass.Int32(
                        material and keys.load((raw, 0)) == keys.load((raw, 1))
                    ),
                    (1, i),
                )
                if first and keys.load((raw, 0)) == keys.load((raw, 1)):
                    diagonals.store(i, cutlass.Int32(keys.load((raw, 0))))
                if first and material:
                    a = cutlass.Int32(keys.load((raw, 0)))
                    b = cutlass.Int32(keys.load((raw, 1)))
                    rows.store(cutlass.Int32(1), a + 2)
                    if a != b:
                        rows.store(cutlass.Int32(1), b + 2)


@aot_kernel("assembly_preparation_triangle_elements")
class TriangleElementsKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_triangle_elements",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scales_data",
                    "float32",
                    (SymDim("scales_data0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_angles",
                    "float32",
                    (SymDim("edge_angles0"), SymDim("edge_angles1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_error",
                    "int32",
                    (SymDim("material_error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "elements",
                    "uint32",
                    (SymDim("elements0"), SymDim("elements1")),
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
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        scales_data: CuteTensorLike,
        edge_angles: CuteTensorLike,
        material_error: Addressable,
        elements: CuteTensorLike,
        tri_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = tri_count
        if n > 0:
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            scales_data_view: GMemRead[F32] = GMemRead(scales_data, alignment_bytes=4)
            edge_angles_view: GMemWrite[F32] = GMemWrite(edge_angles, alignment_bytes=4)
            material_error_view: GMemWrite[I32] = GMemWrite(
                MaterialError(self.spec, material_error.iterator), alignment_bytes=4
            )
            elements_view: GMemWrite[U32] = GMemWrite(elements, alignment_bytes=4)
            self.kernel(
                integers_view,
                scalars_view,
                scales_data_view,
                edge_angles_view,
                material_error_view,
                elements_view,
                tri_count,
                cutlass.Int32(cute.size(scalars, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        scales_data: GMemRead[F32],
        edge_angles: GMemWrite[F32],
        material_error: GMemWrite[I32],
        elements: GMemWrite[U32],
        tri_count: Int32,
        scalars_extent0: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            e = block * 128 + lane
            if e < tri_count:
                validate_material(
                    integers,
                    scalars,
                    scales_data,
                    edge_angles,
                    material_error,
                    0,
                    e,
                    scalars_extent0,
                )
                write_element(integers, scalars, scales_data, elements, 0, e, e)


@aot_kernel("assembly_preparation_edge_inputs")
class EdgeInputsKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_edge_inputs",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scales_data",
                    "float32",
                    (SymDim("scales_data0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_angles",
                    "float32",
                    (SymDim("edge_angles0"), SymDim("edge_angles1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_error",
                    "int32",
                    (SymDim("material_error0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_flags",
                    "int32",
                    (SymDim("edge_flags0"),),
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
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        scales_data: CuteTensorLike,
        edge_angles: CuteTensorLike,
        material_error: Addressable,
        edge_flags: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(edge_flags, mode=[0])
        if n > 0:
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            scales_data_view: GMemRead[F32] = GMemRead(scales_data, alignment_bytes=4)
            edge_angles_view: GMemWrite[F32] = GMemWrite(edge_angles, alignment_bytes=4)
            material_error_view: GMemWrite[I32] = GMemWrite(
                MaterialError(self.spec, material_error.iterator), alignment_bytes=4
            )
            edge_flags_view: GMemWrite[I32] = GMemWrite(edge_flags, alignment_bytes=4)
            self.kernel(
                integers_view,
                scalars_view,
                scales_data_view,
                edge_angles_view,
                material_error_view,
                edge_flags_view,
                cutlass.Int32(cute.size(scalars, mode=[0])),
                cutlass.Int32(cute.size(edge_flags, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        scales_data: GMemRead[F32],
        edge_angles: GMemWrite[F32],
        material_error: GMemWrite[I32],
        edge_flags: GMemWrite[I32],
        scalars_extent0: Int32,
        edge_flags_extent0: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            e = block * 128 + lane
            if e < edge_flags_extent0:
                valid = cutlass.Boolean(True)
                for k in cutlass.range_constexpr(4):
                    valid = (
                        valid
                        and cutlass.Int32(
                            integers.load(
                                (
                                    0,
                                    cutlass.Int32(
                                        integers.load((0, Field.edge_indices))
                                    )
                                    + 4 * e
                                    + k,
                                )
                            )
                        )
                        >= 0
                    )
                edge_flags.store(cutlass.Int32(valid), e)
                validate_material(
                    integers,
                    scalars,
                    scales_data,
                    edge_angles,
                    material_error,
                    1,
                    e,
                    scalars_extent0,
                )


@aot_kernel("assembly_preparation_edge_elements")
class EdgeElementsKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_edge_elements",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scales_data",
                    "float32",
                    (SymDim("scales_data0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "elements",
                    "uint32",
                    (SymDim("elements0"), SymDim("elements1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "edge_flags",
                    "int32",
                    (SymDim("edge_flags0"),),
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
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        scales_data: CuteTensorLike,
        elements: CuteTensorLike,
        edge_flags: CuteTensorLike,
        tri_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(edge_flags, mode=[0])
        if n > 0:
            integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            scales_data_view: GMemRead[F32] = GMemRead(scales_data, alignment_bytes=4)
            elements_view: GMemWrite[U32] = GMemWrite(elements, alignment_bytes=4)
            edge_flags_view: GMemRead[I32] = GMemRead(edge_flags, alignment_bytes=4)
            self.kernel(
                integers_view,
                scalars_view,
                scales_data_view,
                elements_view,
                edge_flags_view,
                tri_count,
                cutlass.Int32(cute.size(edge_flags, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        scales_data: GMemRead[F32],
        elements: GMemWrite[U32],
        edge_flags: GMemRead[I32],
        tri_count: Int32,
        edge_flags_extent0: Int32,
    ) -> None:
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            e = block * 128 + lane
            if e < edge_flags_extent0:
                edge_flags_active = edge_flags.load(e) != (
                    edge_flags.load(max(0, e - 1)) if e > 0 else 0
                )
                if edge_flags_active:
                    write_element(
                        integers,
                        scalars,
                        scales_data,
                        elements,
                        1,
                        e,
                        tri_count + edge_flags.load(e) - 1,
                    )


@aot_kernel("assembly_preparation_pair_source_publish")
class PairSourcePublishKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_pair_source_publish",
            tensors=(
                SymbolicTensorSpec(
                    "keys",
                    "uint32",
                    (SymDim("keys0"), SymDim("keys1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "order",
                    "int32",
                    (SymDim("order0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flags",
                    "int32",
                    (SymDim("flags0"), SymDim("flags1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "elements",
                    "uint32",
                    (SymDim("elements0"), SymDim("elements1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "source_storage",
                    "int32",
                    (SymDim("source_storage0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "offsets",
                    "int32",
                    (SymDim("offsets0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "contributions",
                    "int32",
                    (SymDim("contributions0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "pairs",
                    "int32",
                    (SymDim("pairs0"), SymDim("pairs1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "columns",
                    "int32",
                    (SymDim("columns0"),),
                    4,
                    "write",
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
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        keys: CuteTensorLike,
        order: CuteTensorLike,
        flags: CuteTensorLike,
        elements: CuteTensorLike,
        source_storage: CuteTensorLike,
        offsets: CuteTensorLike,
        contributions: CuteTensorLike,
        pairs: CuteTensorLike,
        columns: CuteTensorLike,
        rows: Addressable,
        tri_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(keys, mode=[0])
        if n > 0:
            keys_view: GMemRead[U32] = GMemRead(keys, alignment_bytes=4)
            order_view: GMemRead[I32] = GMemRead(order, alignment_bytes=4)
            flags_view: GMemRead[I32] = GMemRead(flags, alignment_bytes=4)
            rows_view: GMemRead[I32] = GMemRead(
                RowReservations(self.spec, rows.iterator), alignment_bytes=4
            )
            elements_view: GMemRead[U32] = GMemRead(elements, alignment_bytes=4)
            source_storage_view: GMemWrite[I32] = GMemWrite(
                source_storage, alignment_bytes=4
            )
            offsets_view: GMemWrite[I32] = GMemWrite(offsets, alignment_bytes=4)
            contributions_view: GMemWrite[I32] = GMemWrite(
                contributions, alignment_bytes=4
            )
            pairs_view: GMemWrite[I32] = GMemWrite(pairs, alignment_bytes=4)
            columns_view: GMemWrite[I32] = GMemWrite(columns, alignment_bytes=4)
            self.kernel(
                keys_view,
                order_view,
                flags_view,
                rows_view,
                elements_view,
                source_storage_view,
                offsets_view,
                contributions_view,
                pairs_view,
                columns_view,
                tri_count,
                cutlass.Int32(cute.size(keys, mode=[0])),
                cutlass.Int32(cute.size(rows, mode=[0])),
                cutlass.Int32(cute.size(source_storage, mode=[0])),
                cutlass.Int32(cute.size(pairs, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        keys: GMemRead[U32],
        order: GMemRead[I32],
        flags: GMemRead[I32],
        rows: GMemRead[I32],
        elements: GMemRead[U32],
        source_storage: GMemWrite[I32],
        offsets: GMemWrite[I32],
        contributions: GMemWrite[I32],
        pairs: GMemWrite[I32],
        columns: GMemWrite[I32],
        tri_count: Int32,
        keys_extent0: Int32,
        rows_extent0: Int32,
        source_storage_extent0: Int32,
        pairs_extent0: Int32,
    ) -> None:
        source_capacity = keys_extent0 - (rows_extent0 - 2)
        incidence_count = source_storage_extent0 - source_capacity
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            i = block * 128 + lane
            if i < keys_extent0:
                raw = order.load(i)
                valid = raw < source_capacity
                a = cutlass.Int32(keys.load((raw, 0)))
                b = cutlass.Int32(keys.load((raw, 1)))
                synthetic = a + cutlass.Int32(a != b or not valid)
                material_prefix = i + 1 - synthetic
                group = cutlass.Int32(flags.load((0, i))) - 1
                if valid:
                    local_pair = material_pair(tri_count, raw)
                    element = local_pair // 16
                    first, second = (local_pair // 4 % 4, local_pair % 4)
                    code = (
                        element * 16 + second * 4 + first
                        if cutlass.Int32(elements.load((element, first))) != a
                        else local_pair
                    )
                    source_storage.store(code, incidence_count + material_prefix - 1)
                    if a == b:
                        source_storage.store(
                            code // 4, cutlass.Int32(flags.load((1, i))) - 1
                        )
                if i == 0 or flags.load((0, max(0, i - 1))) != flags.load((0, i)):
                    if a == b:
                        offsets.store(flags.load((1, i)) - cutlass.Int32(valid), a)
                    if group <= pairs_extent0:
                        contributions.store(
                            material_prefix - cutlass.Int32(valid), group
                        )
                    if group < pairs_extent0:
                        for k in cutlass.range_constexpr(2):
                            pairs.store(cutlass.Int32(keys.load((raw, k))), (group, k))
                        if valid:
                            first_at = rows.load(a + 1)
                            columns.store(b, cutlass.Int32(first_at))
                            if a != b:
                                second_at = rows.load(b + 1)
                                columns.store(a, cutlass.Int32(second_at))
                if i == keys_extent0 - 1:
                    contributions.store(source_capacity, group + 1)
                    offsets.store(flags.load((1, i)), rows_extent0 - 2)


@aot_kernel("assembly_preparation_topology_keys")
class TopologyKeysKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_topology_keys",
            tensors=(
                SymbolicTensorSpec(
                    "keys",
                    "uint32",
                    (SymDim("keys0"), SymDim("keys1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "elements",
                    "uint32",
                    (SymDim("elements0"), SymDim("elements1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (SymDim("metadata0"),),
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
        keys: CuteTensorLike,
        rows: CuteTensorLike,
        elements: CuteTensorLike,
        metadata: Addressable,
        tri_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = max(cute.size(keys, mode=[0]), cute.size(rows, mode=[0]))
        if n > 0:
            keys_view: GMemWrite[U32] = GMemWrite(keys, alignment_bytes=4)
            rows_view: GMemWrite[I32] = GMemWrite(rows, alignment_bytes=4)
            elements_view: GMemRead[U32] = GMemRead(elements, alignment_bytes=4)
            metadata_view: GMemWrite[I32] = GMemWrite(
                MetadataFlags(self.spec, metadata.iterator), alignment_bytes=4
            )
            self.kernel(
                keys_view,
                rows_view,
                elements_view,
                metadata_view,
                tri_count,
                cutlass.Int32(cute.size(keys, mode=[0])),
                cutlass.Int32(cute.size(rows, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        keys: GMemWrite[U32],
        rows: GMemWrite[I32],
        elements: GMemRead[U32],
        metadata: GMemWrite[I32],
        tri_count: Int32,
        keys_extent0: Int32,
        rows_extent0: Int32,
    ) -> None:
        material_pairs = keys_extent0 - (rows_extent0 - 2)
        block = cute.arch.block_idx()[0]
        for lane in cutlass.range(
            cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
        ):
            job = block * 128 + lane
            if job < rows_extent0:
                rows.store(0, job)
            if job < tri_count:
                elements_active = elements.load((job, 6)) & cutlass.Uint32(8) != 0
                if elements_active:
                    metadata.store(cutlass.Int32(1), 3)
            if job < material_pairs:
                key_a, key_b = material_key(elements, tri_count, job)
                keys.store(key_a, (job, 0))
                keys.store(key_b, (job, 1))
            if job < rows_extent0 - 2:
                keys.store(cutlass.Uint32(job), (material_pairs + job, 0))
                keys.store(cutlass.Uint32(job), (material_pairs + job, 1))


@aot_kernel("assembly_preparation_tile_counts")
class TileCountsKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_tile_counts",
            tensors=(
                SymbolicTensorSpec(
                    "diagonals",
                    "int32",
                    (SymDim("diagonals0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prefix",
                    "int32",
                    (SymDim("prefix0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "counts",
                    "int32",
                    (SymDim("counts0"),),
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
        diagonals: CuteTensorLike,
        prefix: CuteTensorLike,
        rows: CuteTensorLike,
        counts: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(rows, mode=[0])
        diagonals_view: GMemRead[I32] = GMemRead(diagonals, alignment_bytes=4)
        prefix_view: GMemRead[I32] = GMemRead(prefix, alignment_bytes=4)
        rows_view: GMemWrite[I32] = GMemWrite(rows, alignment_bytes=4)
        counts_view: GMemWrite[I32] = GMemWrite(counts, alignment_bytes=4)
        self.kernel(
            diagonals_view,
            prefix_view,
            rows_view,
            counts_view,
            cutlass.Int32(cute.size(rows, mode=[0])),
            cutlass.Int32(cute.size(prefix, mode=[0])),
            cutlass.Int32(cute.size(counts, mode=[0])),
        ).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        diagonals: GMemRead[I32],
        prefix: GMemRead[I32],
        rows: GMemWrite[I32],
        counts: GMemWrite[I32],
        rows_extent0: Int32,
        prefix_extent0: Int32,
        counts_extent0: Int32,
    ) -> None:
        "The first diagonal is also the first pair of an upper-triangular row."
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        n = rows_extent0 - 1
        if row <= n:
            first, stop = (row, row + 1)
            if prefix_extent0 > 0:
                first = prefix.load(prefix_extent0 - 1)
                stop = first
                if row < n:
                    first = prefix.load(diagonals.load(row)) - 1
                if row + 1 < n:
                    stop = prefix.load(diagonals.load(row + 1)) - 1
            rows.store(first, row)
            if row < counts_extent0:
                counts.store((stop - first + 7) // 8, row)


@aot_kernel("assembly_preparation_row_tiles")
class RowTilesKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_row_tiles",
            tensors=(
                SymbolicTensorSpec(
                    "pairs",
                    "int32",
                    (SymDim("pairs0"), SymDim("pairs1")),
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
                    "ends",
                    "int32",
                    (SymDim("ends0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "tiles",
                    "int32",
                    (SymDim("tiles0"), SymDim("tiles1")),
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
        pairs: CuteTensorLike,
        rows: CuteTensorLike,
        ends: CuteTensorLike,
        tiles: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(ends, mode=[0])
        pairs_view: GMemRead[I32] = GMemRead(pairs, alignment_bytes=4)
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        ends_view: GMemRead[I32] = GMemRead(ends, alignment_bytes=4)
        tiles_view: GMemWrite[I32] = GMemWrite(tiles, alignment_bytes=4)
        self.kernel(
            pairs_view,
            rows_view,
            ends_view,
            tiles_view,
            cutlass.Int32(cute.size(ends, mode=[0])),
        ).launch(grid=(cute.ceil_div(n, 128), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        pairs: GMemRead[I32],
        rows: GMemRead[I32],
        ends: GMemRead[I32],
        tiles: GMemWrite[I32],
        ends_extent0: Int32,
    ) -> None:
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if row < ends_extent0:
            first, stop = (rows.load(row), rows.load(row + 1))
            segment = cutlass.Int32(0)
            if row > 0:
                segment = cutlass.Int32(ends.load(row - 1))
            for task in cutlass.range(first, stop):
                group = segment + (task - first) // 8
                lane = group // 4 * 32 + (task - first) % 8 * 4 + group % 4
                tiles.store(task, (0, lane))
                tiles.store(
                    row if pairs.load((task, 1)) == row else cutlass.Int32(-1),
                    (1, lane),
                )


@aot_kernel("assembly_preparation_capacity")
class CapacityKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_capacity",
            tensors=(
                SymbolicTensorSpec(
                    "rows",
                    "int32",
                    (SymDim("rows0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "flags",
                    "int32",
                    (SymDim("flags0"), SymDim("flags1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "metadata",
                    "int32",
                    (SymDim("metadata0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(1, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        rows: CuteTensorLike,
        flags: CuteTensorLike,
        metadata: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        rv: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        fv: GMemRead[I32] = GMemRead(flags, alignment_bytes=4)
        mv: GMemWrite[I32] = GMemWrite(metadata, alignment_bytes=4)
        self.kernel(
            rv, fv, mv, cute.size(rows, mode=[0]), cute.size(flags, mode=[1])
        ).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        rows: GMemRead[I32],
        flags: GMemRead[I32],
        metadata: GMemWrite[I32],
        rows_count: IndexLike,
        flags_width: IndexLike,
    ) -> None:
        totals = cute.make_rmem_tensor(
            cute.make_ordered_layout((128,), order=(0,)), cutlass.Int32
        )
        reduced = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
        )
        columns = cute.make_rmem_tensor(
            cute.make_ordered_layout((128,), order=(0,)), cutlass.Int32
        )
        column_total = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
        )
        totals.fill(0)
        columns.fill(0)
        for block in cutlass.range(cute.ceil_div(rows_count - 2, 128)):
            for lane in cutlass.range(
                cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
            ):
                row = block * 128 + lane
                if row < rows_count - 2:
                    columns[lane] += rows.load(row + 2)
                    degree = max(8, cutlass.Int32(rows.load(row + 2)))
                    shift = 32 - cute.arch.clz(cutlass.Uint32(degree - 1))
                    totals[lane] += cutlass.Int32(cutlass.Uint32(1) << shift)
        thread = cute.arch.thread_idx()[0]
        reduction = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_ordered_layout((2, 4), order=(1, 0)), 4
        )
        value, value2 = totals[thread], columns[thread]
        for level in cutlass.range_constexpr(5):
            value += cute.arch.shuffle_sync_down(value, 16 >> level)
            value2 += cute.arch.shuffle_sync_down(value2, 16 >> level)
        with IntegerReductionWorkspace(self.spec, reduction) as workspace:
            with workspace.produce_stage() as dst:
                if thread % 32 == 0:
                    dst.store(value, (0, thread // 32))
                    dst.store(value2, (1, thread // 32))
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                if thread == 0:
                    reduced[0], column_total[0] = 0, 0
                    for warp in cutlass.range_constexpr(4):
                        reduced[0] += src.as_read_view().load((0, warp))
                        column_total[0] += src.as_read_view().load((1, warp))
        if thread == 0:
            metadata.store(flags.load((0, flags_width - 1)), 0)
            metadata.store(column_total[0], 1)
            metadata.store(reduced[0], 2)


@aot_kernel("assembly_preparation_scales")
class ScalesKernel(CuteKernel[ElementInitSpec]):
    @classmethod
    def default_spec(cls) -> ElementInitSpec:
        return ElementInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_preparation_scales",
            tensors=(
                SymbolicTensorSpec(
                    "integers",
                    "int32",
                    (SymDim("integers0"), SymDim("integers1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "scales_data",
                    "float32",
                    (SymDim("scales_data0"),),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, n: int) -> LaunchConfig:
        assert n > 0
        return LaunchConfig(grid=(16, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        scales_data: CuteTensorLike,
        tri_count: Int32,
        edge_count: Int32,
        stream: CuteStreamLike,
    ) -> None:
        iv: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        sv: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        ov: GMemWrite[F32] = GMemWrite(scales_data, alignment_bytes=4)
        self.kernel(
            iv,
            sv,
            ov,
            tri_count,
            edge_count,
            cutlass.Int32(cute.size(scalars, mode=[0])),
        ).launch(grid=(16, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        scales_data: GMemWrite[F32],
        tri_count: Int32,
        edge_count: Int32,
        scalars_extent0: Int32,
    ) -> None:
        field = cute.arch.block_idx()[0]
        values = cute.make_rmem_tensor(
            cute.make_ordered_layout((128,), order=(0,)), cutlass.Float32
        )
        second = cute.make_rmem_tensor(
            cute.make_ordered_layout((128,), order=(0,)), cutlass.Float32
        )
        total = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
        )
        other = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Float32
        )
        offset = cutlass.Int32(0)
        count = cutlass.Int32(0)
        stride = cutlass.Int32(1)
        column = cutlass.Int32(0)
        kind = cutlass.Int32(0)
        component = cutlass.Int32(0)
        if field < 4:
            header = (
                Field.tri_poses
                if field == 0
                else Field.tri_areas
                if field == 1
                else Field.edge_rest_length
                if field == 2
                else Field.edge_rest_angle
            )
            offset = cutlass.Int32(integers.load((0, header)))
            count = (
                tri_count * 4 if field == 0 else tri_count if field == 1 else edge_count
            )
        else:
            kind = (field - 4) // 6
            component = (field - 4) % 6
            column = 0 if component == 3 else component
            stride = 5 if kind == 0 else 2
            offset = cutlass.Int32(
                integers.load(
                    (
                        0,
                        Field.tri_materials
                        if kind == 0
                        else Field.edge_bending_properties,
                    )
                )
            )
            if kind == 0 and component < 4 or (kind == 1 and component < 2):
                count = tri_count if kind == 0 else edge_count
        count = cutlass.Int32(count)
        values.fill(0)
        second.fill(0)
        for block in cutlass.range(cute.ceil_div(count * scalars_extent0, 128)):
            for lane in cutlass.range(
                cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]
            ):
                index = block * 128 + lane
                if index < count * scalars_extent0:
                    at = offset + index % count * stride + column
                    value = cutlass.Float32(scalars.load((index // count, at)))
                    values[lane] = max(values[lane], abs(value))
                    if field == 7:
                        value2 = cutlass.Float32(scalars.load((index // count, at + 1)))
                        second[lane] = max(second[lane], abs(value2))
        thread = cute.arch.thread_idx()[0]
        reduction = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((2, 4), order=(1, 0)), 4
        )
        value, value2 = (values[thread], second[thread])
        for level in cutlass.range_constexpr(5):
            value = max(value, cute.arch.shuffle_sync_down(value, 16 >> level))
            value2 = max(value2, cute.arch.shuffle_sync_down(value2, 16 >> level))
        with FloatReductionWorkspace(self.spec, reduction) as workspace:
            with workspace.produce_stage() as dst:
                if thread % 32 == 0:
                    dst.store(value, (0, thread // 32))
                    dst.store(value2, (1, thread // 32))
            cute.arch.sync_threads()
            with workspace.consume_stage() as src:
                if thread == 0:
                    total[0], other[0] = (
                        src.as_read_view().load((0, 0)),
                        src.as_read_view().load((1, 0)),
                    )
                    for warp in cutlass.range_constexpr(1, 4):
                        total[0] = max(total[0], src.as_read_view().load((0, warp)))
                        other[0] = max(other[0], src.as_read_view().load((1, warp)))
        if thread == 0:
            value = cutlass.Float32(total[0])
            if field == 7:
                value += other[0]
            elif field == 8:
                value = cutlass.Float32(1)
            scales_data.store(power_scale(value, field < 4), field)
