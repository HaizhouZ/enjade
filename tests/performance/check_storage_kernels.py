"""Bit-exact storage oracle for native storage."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
import numpy as np
import cuda.bindings.driver as cuda

from vertex_lab.common import runtime as gpu
from vertex_lab.model.mesh import arange, gather, tensor


def fill(target, value):
    bits = int(
        np.asarray(value, dtype=target.dtype).view(f"int{8 * target.element_size()}")
    )
    matrix = target._storage_matrix()
    gpu._storage_kernels()[np.dtype(target.dtype)][1](
        matrix.cute_pointer,
        matrix.shape[0], matrix.shape[1], matrix.strides[0], matrix.strides[1], bits,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )


def copy(source, target):
    source_matrix, target_matrix = source._storage_matrix(), target._storage_matrix()
    gpu._storage_kernels()[np.dtype(target.dtype)][0](
        source_matrix.cute_pointer,
        target_matrix.cute_pointer,
        source_matrix.shape[0], source_matrix.shape[1],
        source_matrix.strides[0], source_matrix.strides[1],
        target_matrix.strides[0], target_matrix.strides[1],
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )


def check_index_operations():
    rng = np.random.default_rng(17)
    for count in (0, 1, 129):
        for reverse in (False, True):
            result = arange(count, reverse=reverse)
            expected = np.arange(count, dtype=np.int32)
            np.testing.assert_array_equal(
                result.numpy(), expected[::-1] if reverse else expected
            )
        for dtype in ("float32", "int32"):
            for width in (0, 1, 4):
                source = rng.integers(-100, 100, size=(17, width)).astype(dtype)
                ids = rng.integers(0, 17, size=count, dtype=np.int32)
                result = gather(gpu.tensor(source), gpu.tensor(ids))
                np.testing.assert_array_equal(result.numpy(), source[ids])
    for source, target in (
        ("float64", "float32"),
        ("float32", "float64"),
        ("int64", "int32"),
        ("int32", "float32"),
        ("int32", "uint16"),
        ("int32", "uint32"),
    ):
        values = np.array([-1, 0, 1, 65535, 65536, 16777217], dtype=source)
        result = tensor(gpu.tensor(values), dtype=target)
        np.testing.assert_array_equal(result.numpy(), values.astype(target))
    print(
        "PASS shared cast, range and gather: empty, tails, repeats and integer boundaries"
    )


def main():
    check_index_operations()
    for dtype in (
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float16",
        "float32",
        "float64",
    ):
        host = np.arange(17 * 19, dtype=dtype).reshape(17, 19)
        base = gpu.tensor(host)
        target = base[1:16:2, 2:18:3]
        fill(target, -3 if not dtype.startswith("u") else 7)
        host[1:16:2, 2:18:3] = -3 if not dtype.startswith("u") else 7
        np.testing.assert_array_equal(base.numpy(), host)
        other = gpu.tensor(np.zeros_like(host))
        destination = other[2:17:2, 1:17:3]
        copy(target, destination)
        expected = np.zeros_like(host)
        expected[2:17:2, 1:17:3] = host[1:16:2, 2:18:3]
        np.testing.assert_array_equal(other.numpy(), expected)
        graph = gpu.Graph()
        with graph.capture():
            fill(target, 0)
            copy(target, destination)
        graph.replay()
        expected[2:17:2, 1:17:3] = 0
        np.testing.assert_array_equal(other.numpy(), expected)
        # Unaligned contiguous starts must not assume vector alignment. Check
        # actual public methods too, including a one-dimensional strided alias.
        base = gpu.tensor(np.zeros(2053, dtype=dtype))
        base[1:2050].fill_(7)
        other = gpu.tensor(np.zeros(2053, dtype=dtype))
        other[2:2051].copy_(base[1:2050])
        expected = np.zeros(2053, dtype=dtype)
        expected[2:2051] = 7
        np.testing.assert_array_equal(other.numpy(), expected)
        other[1:100:3].copy_(base[2:101:3])
        expected[1:100:3] = 7
        np.testing.assert_array_equal(other.numpy(), expected)
        values = (
            (-0.0, float("nan"), float("inf"))
            if dtype.startswith("float")
            else (np.iinfo(dtype).min, np.iinfo(dtype).max)
        )
        for value in values:
            base[1:2050].fill_(value)
            actual = base.numpy()[1:2050]
            expected = np.full(2049, value, dtype=dtype)
            np.testing.assert_array_equal(
                actual.view(np.uint8), expected.view(np.uint8)
            )
    print(
        "PASS 11 dtypes, strided aliases, padding, tails and captured replay",
        flush=True,
    )



if __name__ == "__main__":
    main()
