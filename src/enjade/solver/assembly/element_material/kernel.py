"""Assembly and refinement launches for element material laws."""

from cutlass.cute import Boolean, Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, U32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.solver.assembly.element_material.common import element_factors
from enjade.solver.assembly.element_material.components import (
    ElementFactors,
    SurfaceFactors,
)
from enjade.solver.assembly.element_material.spec import ElementMaterialSpec
from enjade.solver.assembly.element_material.workspace import FactorWorkspace


@aot_kernel("assembly_bsr_runtime_factors")
@variants(ElementMaterialSpec(False), ElementMaterialSpec(True))
class AssemblyFactorsKernel(CuteKernel[ElementMaterialSpec]):
    @classmethod
    def default_spec(cls) -> ElementMaterialSpec:
        return ElementMaterialSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_factors",
            tensors=(
                SymbolicTensorSpec(
                    "factors_out",
                    "float32",
                    (SymDim("factors_out0"), SymDim("factors_out1")),
                    4,
                    "write",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "forces",
                    "float32",
                    (SymDim("forces0"), SymDim("forces1")),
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
                    "aligned",
                    "float32",
                    (SymDim("aligned0"), SymDim("aligned1"), SymDim("aligned2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior0",
                    "float32",
                    (SymDim("prior00"), SymDim("prior01"), SymDim("prior02")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior1",
                    "float32",
                    (SymDim("prior10"), SymDim("prior11"), SymDim("prior12")),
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
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, count: int) -> LaunchConfig:
        assert count > 0
        return LaunchConfig(grid=((count + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        factors_out: Addressable,
        forces: CuteTensorLike,
        elements: CuteTensorLike,
        aligned: CuteTensorLike,
        prior0: CuteTensorLike,
        prior1: CuteTensorLike,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        tri_count: Int32,
        tetrahedral: Boolean,
        stream: CuteStreamLike,
    ) -> None:
        count = cute.size(elements, mode=[0])
        factors_out_view: GMemWrite[F32] = GMemWrite(factors_out, alignment_bytes=4)
        forces_view: GMemWrite[F32] = GMemWrite(forces, alignment_bytes=4)
        elements_view: GMemRead[U32] = GMemRead(elements, alignment_bytes=4)
        aligned_view: GMemRead[F32] = GMemRead(aligned, alignment_bytes=4)
        prior0_view: GMemRead[F32] = GMemRead(prior0, alignment_bytes=4)
        prior1_view: GMemRead[F32] = GMemRead(prior1, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        factor_count = cute.size(factors_out, mode=[0])
        surface = cute.make_tensor(
            factors_out.iterator,
            cute.make_layout((factor_count, 32), stride=(1, factor_count)),
        )
        surface_writer = SurfaceFactors(self.spec, surface)
        if count > 0:
            self.kernel(
                factors_out_view,
                forces_view,
                elements_view,
                aligned_view,
                prior0_view,
                prior1_view,
                integers_view,
                scalars_view,
                surface_writer,
                tri_count,
                tetrahedral,
                count,
            ).launch(
                grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        factors_out: GMemWrite[F32],
        forces: GMemWrite[F32],
        elements: GMemRead[U32],
        aligned: GMemRead[F32],
        prior0: GMemRead[F32],
        prior1: GMemRead[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        surface: SurfaceFactors,
        tri_count: Int32,
        tetrahedral: Boolean,
        count: Int32,
    ) -> None:
        tid = cute.arch.thread_idx()[0]
        element = cute.arch.block_idx()[0] * 128 + tid
        values = cute.make_rmem_tensor(cute.make_layout((32,)), cutlass.Float32)
        values.fill(0)
        mask = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Uint32)
        mask[0] = cutlass.Uint32(0)
        local = ElementFactors(self.spec, values, mask)
        element_factors(
            self.spec.reinforced,
            local,
            forces,
            elements,
            aligned,
            prior0,
            prior1,
            integers,
            scalars,
            tri_count,
            tetrahedral,
            element,
            count,
        )
        tile = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32, cute.make_ordered_layout((128, 33), order=(1, 0)), 4
        )
        with FactorWorkspace(self.spec, tile) as workspace:
            with workspace.produce_stage() as dst:
                if tetrahedral and element < count:
                    for field in cutlass.range_constexpr(32):
                        dst.store(local.load(field), (tid, field))
                if not tetrahedral and element < count:
                    for field in cutlass.range_constexpr(32):
                        if local.present(field):
                            surface.store(local.load(field), element, field)
            cute.arch.sync_warp()
            with workspace.consume_stage() as src:
                if tetrahedral:
                    warp_base = tid & ~31
                    lane = tid & 31
                    block_warp_elem = cute.arch.block_idx()[0] * 128 + warp_base
                    limit = min(cutlass.Int32(32), count - block_warp_elem)
                    for e in cutlass.range(limit):
                        factors_out.store(
                            src.as_read_view().load((warp_base + e, lane)),
                            (block_warp_elem + e, lane),
                        )


@aot_kernel("refinement_forces")
@variants(ElementMaterialSpec(False), ElementMaterialSpec(True))
class RefinementForcesKernel(CuteKernel[ElementMaterialSpec]):
    @classmethod
    def default_spec(cls) -> ElementMaterialSpec:
        return ElementMaterialSpec(False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="refinement_forces",
            tensors=(
                SymbolicTensorSpec(
                    "forces",
                    "float32",
                    (SymDim("forces0"), SymDim("forces1")),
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
                    "aligned",
                    "float32",
                    (SymDim("aligned0"), SymDim("aligned1"), SymDim("aligned2")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior0",
                    "float32",
                    (SymDim("prior00"), SymDim("prior01"), SymDim("prior02")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "prior1",
                    "float32",
                    (SymDim("prior10"), SymDim("prior11"), SymDim("prior12")),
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
                    "scalars",
                    "float32",
                    (SymDim("scalars0"), SymDim("scalars1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, count: int) -> LaunchConfig:
        assert count > 0
        return LaunchConfig(grid=((count + 127) // 128, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        forces: CuteTensorLike,
        elements: CuteTensorLike,
        aligned: CuteTensorLike,
        prior0: CuteTensorLike,
        prior1: CuteTensorLike,
        integers: CuteTensorLike,
        scalars: CuteTensorLike,
        tri_count: Int32,
        tetrahedral: Boolean,
        stream: CuteStreamLike,
    ) -> None:
        count = cute.size(elements, mode=[0])
        forces_view: GMemWrite[F32] = GMemWrite(forces, alignment_bytes=4)
        elements_view: GMemRead[U32] = GMemRead(elements, alignment_bytes=4)
        aligned_view: GMemRead[F32] = GMemRead(aligned, alignment_bytes=4)
        prior0_view: GMemRead[F32] = GMemRead(prior0, alignment_bytes=4)
        prior1_view: GMemRead[F32] = GMemRead(prior1, alignment_bytes=4)
        integers_view: GMemRead[I32] = GMemRead(integers, alignment_bytes=4)
        scalars_view: GMemRead[F32] = GMemRead(scalars, alignment_bytes=4)
        if count > 0:
            self.kernel(
                forces_view,
                elements_view,
                aligned_view,
                prior0_view,
                prior1_view,
                integers_view,
                scalars_view,
                tri_count,
                tetrahedral,
                count,
            ).launch(
                grid=(cute.ceil_div(count, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        forces: GMemWrite[F32],
        elements: GMemRead[U32],
        aligned: GMemRead[F32],
        prior0: GMemRead[F32],
        prior1: GMemRead[F32],
        integers: GMemRead[I32],
        scalars: GMemRead[F32],
        tri_count: Int32,
        tetrahedral: Boolean,
        count: Int32,
    ) -> None:
        tid = cute.arch.thread_idx()[0]
        element = cute.arch.block_idx()[0] * 128 + tid
        values = cute.make_rmem_tensor(cute.make_layout((32,)), cutlass.Float32)
        values.fill(0)
        mask = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Uint32)
        mask[0] = cutlass.Uint32(0)
        local = ElementFactors(self.spec, values, mask)
        element_factors(
            self.spec.reinforced,
            local,
            forces,
            elements,
            aligned,
            prior0,
            prior1,
            integers,
            scalars,
            tri_count,
            tetrahedral,
            element,
            count,
        )
