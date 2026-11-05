"""Compile and check concurrent shared/global TileLang OR on signed/unsigned words."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
import numpy as np
import tilelang
import tilelang.language as T

from vertex_lab.aot.backend import _compile_flags, _pass_configs
from vertex_lab.common import runtime as gpu


def program(dtype, order):
    @T.prim_func
    def main(
        SharedResult: T.Tensor((128, 8), dtype), Global: T.Tensor((128, 8), dtype)
    ):
        with T.Kernel(128, threads=128) as b:
            words = T.alloc_shared((8,), dtype)
            for i in T.Parallel(8):
                words[i] = 0
                Global[b, i] = 0
            T.sync_threads()
            for i in T.Parallel(128):
                value = T.Cast(dtype, T.uint32(1) << (i % 32))
                T.atomic_or(words[i % 8], value, memory_order=order)
                T.atomic_or(Global[b, i % 8], value, memory_order=order)
            T.sync_threads()
            for i in T.Parallel(8):
                SharedResult[b, i] = words[i]

    return main


if __name__ == "__main__":
    for dtype in ("int32", "uint32"):
        for order in ("relaxed", "seq_cst"):
            kernel = tilelang.compile(
                program(dtype, order),
                target="cuda",
                execution_backend="tvm_ffi",
                compile_flags=_compile_flags,
                pass_configs=_pass_configs,
            )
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
