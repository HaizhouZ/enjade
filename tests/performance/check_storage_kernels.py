"""Bit-exact storage oracle and paired captured timings against native storage."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, "src")
import numpy as np
from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.model.preparation import arange, gather


def fill(target, value):
    bits = int(
        np.asarray(value, dtype=target.dtype).view(f"int{8 * target.element_size()}")
    )
    kernel("common.storage_kernels.fill_program", target.dtype)(target, bits)


def copy(source, target):
    kernel("common.storage_kernels.copy_program", target.dtype)(source, target)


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
        result = gpu.empty(values.shape, dtype=target)
        kernel("common.storage_kernels.cast_program", source, target)(
            gpu.tensor(values), result
        )
        np.testing.assert_array_equal(result.numpy(), values.astype(target))
    print(
        "PASS shared cast, range and gather: empty, tails, repeats and integer boundaries"
    )


def paired(a, b, count=500):
    graphs = []
    for call in (a, b):
        call()
        graph = gpu.Graph()
        with graph.capture():
            for _ in range(count):
                call()
        graphs.append(graph)
    values = [[], []]
    for r in range(12):
        for i in (0, 1) if r % 2 else (1, 0):
            gpu.current_stream().synchronize()
            start = time.perf_counter()
            graphs[i].replay()
            gpu.current_stream().synchronize()
            if r >= 3:
                values[i].append((time.perf_counter() - start) * 1e6 / count)
    return [float(np.median(times)) for times in values]


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--native-reference", action="store_true")
    args = p.parse_args()
    check_index_operations()
    report = {}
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

    if not args.native_reference:
        return
    # Optional comparison against the saved pre-change runtime. Select its
    # support library with VERTEX_NATIVE_DIR and the current numerical kernels
    # with VERTEX_KERNEL_LIBRARY; production no longer exports these operations.
    native_fill = gpu.native("vertex.tensor_fill")
    native_copy = gpu.native("vertex.tensor_copy_pitched")
    for rows, columns, pitch in (
        (1, 4, 8),
        (3, 4, 100),
        (2025, 3, 3),
        (1, 65536, 65536),
        (32768, 26, 32),
        (1, 4194304, 4194304),
    ):
        base = gpu.zeros((rows, pitch))
        target = base[:, :columns]
        source = gpu.full((rows, columns), 3)
        name = f"{rows}x{columns}/pitch{pitch}"
        report[name] = {
            "fill_native_tilelang_us": paired(
                lambda: native_fill(
                    target, 1073741824, gpu.current_stream().cuda_stream
                ),
                lambda: fill(target, 2),
            ),
            "copy_native_tilelang_us": paired(
                lambda: native_copy(source, target, gpu.current_stream().cuda_stream),
                lambda: copy(source, target),
            ),
        }
        print(name, report[name], flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
