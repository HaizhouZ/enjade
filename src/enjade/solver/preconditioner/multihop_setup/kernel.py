"""Launch sparse approximate inverse setup."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteStreamLike, CuteTensorLike

from enjade.backend.device.spec import Addressable
from enjade.solver.preconditioner.multihop_setup.common import (
    factor_row,
    find_slot,
    unpack_row,
)
from enjade.solver.preconditioner.multihop_setup.components import SetupAtomics
from enjade.solver.preconditioner.multihop_setup.spec import MultihopSetupSpec


@aot_kernel("solver_multihop_unpack")
@variants(
    MultihopSetupSpec(7, False, False),
    MultihopSetupSpec(7, False, True),
    MultihopSetupSpec(7, True, True),
    MultihopSetupSpec(10, False, False),
)
class UnpackKernel(CuteKernel[MultihopSetupSpec]):
    @classmethod
    def default_spec(cls) -> MultihopSetupSpec:
        return MultihopSetupSpec(7, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_multihop_unpack",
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
                    "meta",
                    "int32",
                    (SymDim("meta0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coeff",
                    "float32",
                    (SymDim("coeff0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "inv",
                    "float32",
                    (SymDim("inv0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diagnostic",
                    "int32",
                    (SymDim("diagnostic0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "index",
                    "int32",
                    (SymDim("index0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "keys",
                    "int32",
                    (SymDim("keys0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "refs",
                    "int32",
                    (SymDim("refs0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diag",
                    "float32",
                    (SymDim("diag0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "extra",
                    "int32",
                    (SymDim("extra0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(grid=(workers, 1, 1), block=(128, 1, 1))

    @cute.jit
    def launch(
        self,
        rows: CuteTensorLike,
        meta: CuteTensorLike,
        coeff: CuteTensorLike,
        inv: CuteTensorLike,
        diagnostic: CuteTensorLike,
        index: Addressable,
        keys: Addressable,
        refs: CuteTensorLike,
        diag: CuteTensorLike,
        extra: CuteTensorLike,
        soft: Int32,
        stride: Int32,
        n: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        rows_view: GMemRead[I32] = GMemRead(rows, alignment_bytes=4)
        meta_view: GMemRead[I32] = GMemRead(meta, alignment_bytes=4)
        coeff_view: GMemRead[F32] = GMemRead(coeff, alignment_bytes=4)
        inv_view: GMemRead[F32] = GMemRead(inv, alignment_bytes=4)
        diagnostic_view: GMemRead[I32] = GMemRead(diagnostic, alignment_bytes=4)
        index_view: GMemReadWrite[I32] = GMemReadWrite(index, alignment_bytes=4)
        keys_view: GMemReadWrite[I32] = GMemReadWrite(keys, alignment_bytes=4)
        refs_view: GMemReadWrite[I32] = GMemReadWrite(refs, alignment_bytes=4)
        diag_view: GMemReadWrite[F32] = GMemReadWrite(diag, alignment_bytes=4)
        extra_view: GMemReadWrite[I32] = GMemReadWrite(extra, alignment_bytes=4)
        atomics = SetupAtomics(self.spec, keys.iterator, index.iterator)
        self.kernel(
            rows_view,
            meta_view,
            coeff_view,
            inv_view,
            diagnostic_view,
            index_view,
            keys_view,
            refs_view,
            diag_view,
            extra_view,
            soft,
            stride,
            n,
            workers,
            atomics,
        ).launch(grid=(workers, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        rows: GMemRead[I32],
        meta: GMemRead[I32],
        coeff: GMemRead[F32],
        inv: GMemRead[F32],
        diagnostic: GMemRead[I32],
        index: GMemReadWrite[I32],
        keys: GMemReadWrite[I32],
        refs: GMemReadWrite[I32],
        diag: GMemReadWrite[F32],
        extra: GMemReadWrite[I32],
        soft: Int32,
        stride: Int32,
        n: Int32,
        workers: Int32,
        atomics: SetupAtomics,
    ) -> None:
        thread = cute.arch.thread_idx()[0]
        for i in cutlass.range(
            4 * cute.arch.block_idx()[0] + thread // 32, n, workers * 4
        ):
            unpack_row(
                self.spec.width,
                self.spec.packed,
                self.spec.three and self.spec.width == 7,
                rows,
                meta,
                coeff,
                inv,
                diagnostic,
                index,
                keys,
                refs,
                diag,
                extra,
                soft,
                stride,
                n,
                i,
                thread % 32,
                atomics,
            )


@aot_kernel("solver_multihop_factor")
@variants(
    MultihopSetupSpec(7, False, False),
    MultihopSetupSpec(7, False, True),
    MultihopSetupSpec(7, True, True),
    MultihopSetupSpec(10, False, False),
    MultihopSetupSpec(10, False, True),
)
class FactorKernel(CuteKernel[MultihopSetupSpec]):
    @classmethod
    def default_spec(cls) -> MultihopSetupSpec:
        return MultihopSetupSpec(7, False, False)

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="solver_multihop_factor",
            tensors=(
                SymbolicTensorSpec(
                    "keys",
                    "int32",
                    (SymDim("keys0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "refs",
                    "int32",
                    (SymDim("refs0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "diag",
                    "float32",
                    (SymDim("diag0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "extra",
                    "int32",
                    (SymDim("extra0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "coeff",
                    "float32",
                    (SymDim("coeff0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "index",
                    "int32",
                    (SymDim("index0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "weights",
                    "float32",
                    (SymDim("weights0"),),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
            ),
            enable_tvm_ffi=False,
        )

    def launch_config(self, workers: int) -> LaunchConfig:
        assert workers > 0
        return LaunchConfig(
            grid=(workers, 1, 1),
            block=(128, 1, 1),
            smem_bytes=144 * self.spec.width * self.spec.width,
        )

    @cute.jit
    def launch(
        self,
        keys: Addressable,
        refs: CuteTensorLike,
        diag: CuteTensorLike,
        extra: CuteTensorLike,
        coeff: CuteTensorLike,
        index: Addressable,
        weights: CuteTensorLike,
        radius: Int32,
        n: Int32,
        workers: Int32,
        stream: CuteStreamLike,
    ) -> None:
        keys_view: GMemReadWrite[I32] = GMemReadWrite(keys, alignment_bytes=4)
        refs_view: GMemReadWrite[I32] = GMemReadWrite(refs, alignment_bytes=4)
        diag_view: GMemReadWrite[F32] = GMemReadWrite(diag, alignment_bytes=4)
        extra_view: GMemReadWrite[I32] = GMemReadWrite(extra, alignment_bytes=4)
        coeff_view: GMemRead[F32] = GMemRead(coeff, alignment_bytes=4)
        index_view: GMemReadWrite[I32] = GMemReadWrite(index, alignment_bytes=4)
        weights_view: GMemReadWrite[F32] = GMemReadWrite(weights, alignment_bytes=4)
        atomics = SetupAtomics(self.spec, keys.iterator, index.iterator)
        self.kernel(
            keys_view,
            refs_view,
            diag_view,
            extra_view,
            coeff_view,
            index_view,
            weights_view,
            radius,
            n,
            workers,
            atomics,
        ).launch(
            grid=(workers, 1, 1),
            block=(128, 1, 1),
            smem=144 * self.spec.width * self.spec.width,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        keys: GMemReadWrite[I32],
        refs: GMemReadWrite[I32],
        diag: GMemReadWrite[F32],
        extra: GMemReadWrite[I32],
        coeff: GMemRead[F32],
        index: GMemReadWrite[I32],
        weights: GMemReadWrite[F32],
        radius: Int32,
        n: Int32,
        workers: Int32,
        atomics: SetupAtomics,
    ) -> None:
        tile = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Float32,
            cute.make_layout((36 * self.spec.width * self.spec.width,)),
            4,
        )
        thread = cute.arch.thread_idx()[0]
        for i in cutlass.range(
            4 * cute.arch.block_idx()[0] + thread // 32, n, 4 * workers
        ):
            if (
                find_slot(
                    keys,
                    i,
                    i,
                    index,
                    cutlass.Float32(0),
                    self.spec.packed,
                    False,
                    atomics,
                )
                >= 0
            ):
                factor_row(
                    self.spec.width,
                    self.spec.packed,
                    self.spec.three,
                    keys,
                    refs,
                    diag,
                    extra,
                    coeff,
                    index,
                    weights,
                    radius,
                    n,
                    i,
                    thread % 32,
                    tile,
                    atomics,
                    self.spec,
                )
