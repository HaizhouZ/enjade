"""Plane table and contact-count preparation."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.math.common import sym_index
from enjade.solver.assembly.local_init.spec import LocalInitSpec


@aot_kernel("assembly_local_plane_table")
class PlaneTableKernel(CuteKernel[LocalInitSpec]):
    @classmethod
    def default_spec(cls) -> LocalInitSpec:
        return LocalInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_local_plane_table",
            tensors=(
                SymbolicTensorSpec(
                    "plane_input",
                    "float32",
                    (
                        SymDim("plane_input0"),
                        SymDim("plane_input1"),
                        SymDim("plane_input2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "settings",
                    "float32",
                    (SymDim("settings0"), SymDim("settings1")),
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
                    "previous_normals",
                    "float32",
                    (
                        SymDim("previous_normals0"),
                        SymDim("previous_normals1"),
                        SymDim("previous_normals2"),
                    ),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "table",
                    "float32",
                    (SymDim("table0"), SymDim("table1"), SymDim("table2")),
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
        return LaunchConfig(grid=(n, 1, 1), block=(1, 1, 1))

    @cute.jit
    def launch(
        self,
        plane_input: CuteTensorLike,
        settings: CuteTensorLike,
        scalars: CuteTensorLike,
        previous_normals: CuteTensorLike,
        table: CuteTensorLike,
        counts: CuteTensorLike,
        dt_offset: Int32,
        cloth_fb: Int32,
        stream: CuteStreamLike,
    ) -> None:
        n = cute.size(plane_input, mode=[0])
        if n > 0:
            plane_input_view: GMemRead[F32] = GMemRead(plane_input, alignment_bytes=4)
            settings_view: GMemRead[F32] = GMemRead(settings, alignment_bytes=4)
            scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
            previous_normals_view: GMemRead[F32] = GMemRead(
                previous_normals, alignment_bytes=4
            )
            table_view: GMemWrite[F32] = GMemWrite(table, alignment_bytes=4)
            counts_view: GMemWrite[I32] = GMemWrite(counts, alignment_bytes=4)
            self.kernel(
                plane_input_view,
                settings_view,
                scalars_view,
                previous_normals_view,
                table_view,
                counts_view,
                dt_offset,
                cloth_fb,
                cutlass.Int32(cute.size(plane_input, mode=[1])),
            ).launch(grid=(n, 1, 1), block=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        plane_input: GMemRead[F32],
        settings: GMemRead[F32],
        scalars: GMemRead[F32],
        previous_normals: GMemRead[F32],
        table: GMemWrite[F32],
        counts: GMemWrite[I32],
        dt_offset: Int32,
        cloth_fb: Int32,
        plane_input_extent1: Int32,
    ) -> None:
        assert settings is not None
        assert scalars is not None
        world = cute.arch.block_idx()[0]
        if cute.arch.thread_idx()[0] == 0:
            for p in cutlass.range(plane_input_extent1):
                for k in cutlass.range_constexpr(3):
                    table.store(plane_input.load((world, p, k)), (world, p, k))
                    table.store(previous_normals.load((world, p, k)), (world, p, 4 + k))
                table.store(
                    (
                        cutlass.Float32(0)
                        if cloth_fb
                        else cutlass.Float32(settings.load((world, 9)))
                    )
                    + cutlass.Float32(plane_input.load((world, p, 3))),
                    (world, p, 3),
                )
                table.store(plane_input.load((world, p, 3)), (world, p, 7))
                table.store(settings.load((world, 11)), (world, p, 8))
                table.store(
                    cutlass.Float32(settings.load((world, 12)))
                    / cutlass.Float32(scalars.load((world, dt_offset))),
                    (world, p, 9),
                )
                table.store(settings.load((world, 4)), (world, p, 10))
                table.store(
                    settings.load((world, 0)) if cloth_fb else 0.0, (world, p, 11)
                )
                table.store(settings.load((world, 6)), (world, p, 12))
                table.store(0.0, (world, p, 13))
                table.store(settings.load((world, 10)), (world, p, 14))
                table.store(settings.load((world, 13)), (world, p, 15))
                for a in cutlass.range_constexpr(3):
                    for b in cutlass.range_constexpr(3):
                        if b >= a:
                            table.store(
                                cutlass.Float32(plane_input.load((world, p, a)))
                                * cutlass.Float32(plane_input.load((world, p, b))),
                                (world, p, 16 + sym_index(a, b, 3)),
                            )
                if p == 0:
                    counts.store(0, world)


@aot_kernel("assembly_local_plane_count")
class PlaneCountKernel(CuteKernel[LocalInitSpec]):
    @classmethod
    def default_spec(cls) -> LocalInitSpec:
        return LocalInitSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_local_plane_count",
            tensors=(
                SymbolicTensorSpec(
                    "status",
                    "int32",
                    (SymDim("status0"), SymDim("status1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "counts",
                    "int32",
                    (SymDim("counts0"),),
                    4,
                    "read",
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
        self, status: CuteTensorLike, counts: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        n = cute.size(status, mode=[0])
        if n > 0:
            status_view: GMemReadWrite[I32] = GMemReadWrite(status, alignment_bytes=4)
            counts_view: GMemRead[I32] = GMemRead(counts, alignment_bytes=4)
            self.kernel(
                status_view, counts_view, cutlass.Int32(cute.size(status, mode=[0]))
            ).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self, status: GMemReadWrite[I32], counts: GMemRead[I32], status_extent0: Int32
    ) -> None:
        assert status is not None
        for w in cutlass.range(
            cute.arch.thread_idx()[0], status_extent0, cute.arch.block_dim()[0]
        ):
            status.store(
                cutlass.Int32(status.load((w, 1))) + cutlass.Int32(counts.load(w)),
                (w, 1),
            )
