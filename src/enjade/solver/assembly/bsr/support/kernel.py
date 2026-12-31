"""Initialize material and body support bits and their row degrees."""

from cutlass.cute import Int32
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel, variants
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import I32, U32, CuteStreamLike, CuteTensorLike

from enjade.solver.assembly.bsr.support.common import support_word
from enjade.solver.assembly.bsr.support.spec import SupportSpec


@aot_kernel("assembly_bsr_runtime_support_bits")
@variants(SupportSpec(2), SupportSpec(4))
class SupportBitsKernel(CuteKernel[SupportSpec]):
    @classmethod
    def default_spec(cls) -> SupportSpec:
        return SupportSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_support_bits",
            tensors=(
                SymbolicTensorSpec(
                    "bits",
                    "uint32",
                    (SymDim("bits0"), SymDim("bits1")),
                    4,
                    "readwrite",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_rows",
                    "int32",
                    (SymDim("material_rows0"), SymDim("material_rows1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "material_columns",
                    "int32",
                    (SymDim("material_columns0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_offsets",
                    "int32",
                    (SymDim("joint_offsets0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_entries",
                    "int32",
                    (SymDim("joint_entries0"),),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "joint_ids",
                    "int32",
                    (SymDim("joint_ids0"), SymDim("joint_ids1")),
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
        bits: CuteTensorLike,
        material_rows: CuteTensorLike,
        material_columns: CuteTensorLike,
        joint_offsets: CuteTensorLike,
        joint_entries: CuteTensorLike,
        joint_ids: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        nodes = cute.size(bits, mode=[0])
        if nodes > 0:
            bv: GMemReadWrite[U32] = GMemReadWrite(bits, alignment_bytes=4)
            rv: GMemRead[I32] = GMemRead(material_rows, alignment_bytes=4)
            cv: GMemRead[I32] = GMemRead(material_columns, alignment_bytes=4)
            ov: GMemRead[I32] = GMemRead(joint_offsets, alignment_bytes=4)
            ev: GMemRead[I32] = GMemRead(joint_entries, alignment_bytes=4)
            iv: GMemRead[I32] = GMemRead(joint_ids, alignment_bytes=4)
            self.kernel(
                bv,
                rv,
                cv,
                ov,
                ev,
                iv,
                cutlass.Int32(nodes),
                cutlass.Int32(cute.size(bits, mode=[1])),
                cutlass.Int32(cute.size(material_rows, mode=[0])),
            ).launch(
                grid=(cute.ceil_div(nodes, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self,
        bits: GMemReadWrite[U32],
        material_rows: GMemRead[I32],
        material_columns: GMemRead[I32],
        joint_offsets: GMemRead[I32],
        joint_entries: GMemRead[I32],
        joint_ids: GMemRead[I32],
        nodes: Int32,
        width: Int32,
        soft: Int32,
    ) -> None:
        words = cute.ceil_div(nodes, 32)
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if row < nodes:
            for word in cutlass.range(words):
                bits.store(cutlass.Uint32(0), (row, word))
            if width > words:
                bits.store(
                    cutlass.Uint32(0xFFFFFFFF) >> (32 - cute.ceil_div(words, 32)),
                    (row, words),
                )
            if row < soft:
                for entry in cutlass.range(
                    cutlass.Int32(material_rows.load((row, 0))),
                    cutlass.Int32(material_rows.load((row, 1))),
                ):
                    col = cutlass.Int32(material_columns.load(entry))
                    if col != row:
                        bits.store(
                            cutlass.Uint32(bits.load((row, col // 32)))
                            | (cutlass.Uint32(1) << cutlass.Uint32(col % 32)),
                            (row, col // 32),
                        )
            else:
                for word in cutlass.range(words):
                    bits.store(
                        support_word(
                            joint_offsets,
                            joint_entries,
                            joint_ids,
                            (row - soft) // self.spec.body_parts,
                            word,
                            soft,
                            self.spec.body_parts,
                        ),
                        (row, word),
                    )


@aot_kernel("assembly_bsr_runtime_support_degrees")
class SupportDegreesKernel(CuteKernel[SupportSpec]):
    @classmethod
    def default_spec(cls) -> SupportSpec:
        return SupportSpec()

    def aot_signature(self) -> AotSpec:
        return AotSpec(
            name="assembly_bsr_runtime_support_degrees",
            tensors=(
                SymbolicTensorSpec(
                    "bits",
                    "uint32",
                    (SymDim("bits0"), SymDim("bits1")),
                    4,
                    "read",
                    stride_mode="dynamic_row_major",
                ),
                SymbolicTensorSpec(
                    "degrees",
                    "int32",
                    (SymDim("degrees0"),),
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
        self, bits: CuteTensorLike, degrees: CuteTensorLike, stream: CuteStreamLike
    ) -> None:
        nodes = cute.size(bits, mode=[0])
        if nodes > 0:
            bv: GMemRead[U32] = GMemRead(bits, alignment_bytes=4)
            dv: GMemWrite[I32] = GMemWrite(degrees, alignment_bytes=4)
            self.kernel(bv, dv, cutlass.Int32(nodes)).launch(
                grid=(cute.ceil_div(nodes, 128), 1, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def kernel(
        self, bits: GMemRead[U32], degrees: GMemWrite[I32], nodes: Int32
    ) -> None:
        words = cute.ceil_div(nodes, 32)
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if row < nodes:
            count = cutlass.Int32(0)
            for word in cutlass.range(words):
                count += cutlass.Int32(
                    cute.arch.popc(cutlass.Uint32(bits.load((row, word))))
                )
            degrees.store(~count, row)
