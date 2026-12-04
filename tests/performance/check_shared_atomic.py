"""Compile and check concurrent shared/global CuTe OR on signed/unsigned words."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
import numpy as np
import cutlass
from cutlass import cute
from cuda.bindings import driver as cuda
from cutlass.utils import SmemAllocator

from vertex_lab.common import runtime as gpu


def program(dtype):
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
            cute.arch.atomic_or(shared_pointer, value, sem="relaxed")
            cute.arch.atomic_or(global_pointer, value, sem="relaxed")
        cute.arch.sync_threads()
        for i in range(cute.arch.thread_idx()[0], 8, cute.arch.block_dim()[0]):
            SharedResult[b, i] = words[i]

    @cute.jit
    def launch(shared: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
        main(shared, output).launch(grid=[128, 1, 1], block=[128, 1, 1], stream=stream)
    return launch


if __name__ == "__main__":
    for dtype in ("int32", "uint32"):
        kernel = program(dtype)
        outputs = [gpu.empty((128, 8), dtype=dtype) for _ in range(2)]
        args = [x.as_cute(1) for x in outputs]
        kernel(*args, cuda.CUstream(gpu.current_stream().cuda_stream))
        graph = gpu.Graph()
        with graph.capture():
            kernel(*args, cuda.CUstream(gpu.current_stream().cuda_stream))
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
        print("PASS", dtype, "relaxed", "shared/global OR", flush=True)
