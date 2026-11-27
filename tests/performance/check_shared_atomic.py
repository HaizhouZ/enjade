"""Compile and check concurrent shared/global TileLang OR on signed/unsigned words."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
import numpy as np
import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator

from vertex_lab.common import runtime as gpu


@cute.extern(name="vertex_atomic_or_seq_cst", overloaded=False)
def vertex_atomic_or_seq_cst(pointer: cute.Pointer, value: cutlass.Int32) -> cutlass.Int32:
    ...


def program(dtype, order):
    value_type = cutlass.Int32 if dtype == "int32" else cutlass.Uint32
    @cute.kernel
    def main(
        SharedResult: cute.Tensor, Global: cute.Tensor
    ):
        b = cute.arch.block_idx()[0]
        words = SmemAllocator().allocate_tensor(value_type, cute.make_ordered_layout((8,), order=(0,)))
        for i in range(cute.arch.thread_idx()[0], 8, cute.arch.block_dim()[0]):
            words[i] = 0
            Global[b, i] = 0
        cute.arch.sync_threads()
        for i in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            value = value_type(cutlass.Uint32(1) << (i % 32))
            shared_pointer = words.iterator + (i % 8) * words.stride[0]
            global_pointer = Global.iterator + b * Global.stride[0] + (i % 8) * Global.stride[1]
            if cutlass.const_expr(order == "seq_cst"):
                vertex_atomic_or_seq_cst(cute.recast_ptr(shared_pointer, dtype=cutlass.Int32), value.bitcast(cutlass.Int32))
                vertex_atomic_or_seq_cst(cute.recast_ptr(global_pointer, dtype=cutlass.Int32), value.bitcast(cutlass.Int32))
            else:
                cute.arch.atomic_or(shared_pointer, value, sem="relaxed")
                cute.arch.atomic_or(global_pointer, value, sem="relaxed")
        cute.arch.sync_threads()
        for i in range(cute.arch.thread_idx()[0], 8, cute.arch.block_dim()[0]):
            SharedResult[b, i] = words[i]

    return main


if __name__ == "__main__":
    for dtype in ("int32", "uint32"):
        for order in ("relaxed", "seq_cst"):
            kernel = cute.compile(program(dtype, order), options="--gpu-arch sm_89")
            outputs = [gpu.empty((128, 8), dtype=dtype) for _ in range(2)]
            graph = gpu.Graph()
            with graph.capture():
                kernel(*outputs)
            expected = np.array(
                [sum(1 << j for j in range(i, 32, 8)) for i in range(8)],
                dtype=np.uint32,
            ).view(dtype)
            for _ in range(3):
                graph.replay()
                for output in outputs:
                    np.testing.assert_array_equal(
                        output.numpy(), np.broadcast_to(expected, (128, 8))
                    )
            print("PASS", dtype, order, "shared/global OR", flush=True)
