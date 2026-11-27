"""Dynamic high-bit inputs for production hashing and unsigned key ordering."""
import sys
from pathlib import Path

import numpy as np
import cutlass
from cutlass import cute
from cuda.bindings import driver as cuda

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.common import runtime as gpu
from vertex_lab.common.preparation import before
from vertex_lab.contact.contact_area import _key_hash


@cute.kernel
def check_keys(keys: cute.Tensor, geometry: cute.Tensor, output: cute.Tensor):
    row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if row < cute.size(keys, mode=[0]):
        output[row, 0] = _key_hash(
            keys[row, 0], keys[row, 1], arg_history_response_geometry=geometry
        )
        peer = (row + 1) % cute.size(keys, mode=[0])
        output[row, 1] = cutlass.Int32(before(keys, row, peer, False))


@cute.jit
def check_launch(keys: cute.Tensor, geometry: cute.Tensor, output: cute.Tensor,
                 stream: cuda.CUstream):
    check_keys(keys, geometry, output).launch(
        grid=(cute.ceil_div(cute.size(keys, mode=[0]), 128), 1, 1),
        block=(128, 1, 1), stream=stream,
    )


def main():
    rng = np.random.default_rng(73)
    boundaries = [0, 1, 0x7fffffff, 0x80000000, 0x80000001, 0xffffffff]
    raw = np.array([(14, 18), (14, 18), (10, 80)] +
                   [(a, b) for a in boundaries for b in boundaries] +
                   rng.integers(0, 2**32, size=(1024, 2)).tolist(), dtype="uint32")
    keys = gpu.tensor(raw.view("int32"))
    output = gpu.empty((len(raw), 2), dtype="int32")
    native_keys = cute.runtime.from_dlpack(keys).mark_layout_dynamic(leading_dim=1)
    native_output = cute.runtime.from_dlpack(output).mark_layout_dynamic(leading_dim=1)
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    compiled = None
    for capacity in (1009, 1024, 1025):
        geometry = gpu.empty((1, capacity, 10))
        native_geometry = cute.runtime.from_dlpack(geometry).mark_layout_dynamic(leading_dim=2)
        if compiled is None:
            # Only this test compiles its small observation kernel. Production
            # functions are reused unchanged, with runtime inputs and extents.
            compiled = cute.compile(check_launch, native_keys, native_geometry,
                                    native_output, stream)
        compiled(native_keys, native_geometry, native_output, stream)
        expected = []
        for row, (a, b) in enumerate(raw.tolist()):
            value = (a * 73856093 ^ b * 19349663) & 0xffffffff
            value ^= value >> 16
            value = value * 2246822507 & 0xffffffff
            value ^= value >> 13
            peer = (row + 1) % len(raw)
            left, right = (a, b, row), (*map(int, raw[peer]), peer)
            expected.append((value % capacity, int(left < right)))
        np.testing.assert_array_equal(output.numpy(), np.asarray(expected, "int32"))
    print("PASS dynamic high-bit hash and unsigned ordering; 3 table capacities")


if __name__ == "__main__":
    main()
