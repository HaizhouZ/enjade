import cuda.bindings.driver as cuda
import numpy as np
from solver_helpers import probe_library

from enjade.backend import runtime as gpu
from enjade.core.layout.mesh import arange, gather, tensor


def fill(target: gpu.Tensor, value: float) -> None:
    bits = int(
        np.asarray(value, dtype=target.dtype).view(f"int{8 * target.element_size()}")
    )
    matrix = target
    gpu.storage_kernels()[target.element_size()][1](
        matrix.cute_pointer,
        matrix.shape[0],
        matrix.shape[1],
        matrix.strides[0],
        matrix.strides[1],
        bits,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )


def copy(source: gpu.Tensor, target: gpu.Tensor) -> None:
    source_matrix, target_matrix = source, target
    gpu.storage_kernels()[target.element_size()][0](
        source_matrix.cute_pointer,
        target_matrix.cute_pointer,
        source_matrix.shape[0],
        source_matrix.shape[1],
        source_matrix.strides[0],
        source_matrix.strides[1],
        target_matrix.strides[0],
        target_matrix.strides[1],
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


def test_storage_kernels():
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

        def record_commands(
            target: gpu.Tensor = target, destination: gpu.Tensor = destination
        ) -> None:
            fill(target, 0)
            copy(target, destination)

        graph.capture(record_commands)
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


def test_row_arena():
    random = np.random.default_rng(71239)
    program = probe_library()["row_arena"]
    checked = 0
    for unit in (1, 8):
        for order in range(1, 13):
            pool = unit << order
            occupied = np.zeros(pool, bool)
            slots: dict[int, tuple[int, int]] = {}
            requests: list[tuple[int, int, int]] = []
            expected: list[int] = []
            for _ in range(2000):
                row = int(random.integers(32))
                if row in slots:
                    base, size = slots.pop(row)
                    occupied[base : base + size] = False
                    requests.append((1, base, size))
                    expected.append(-2)
                else:
                    length = int(random.integers(1, min(pool, 128 * unit) + 1))
                    size = unit << (((length + unit - 1) // unit - 1).bit_length())
                    base = next(
                        (
                            at
                            for at in range(0, pool, size)
                            if not occupied[at : at + size].any()
                        ),
                        -1,
                    )
                    if base >= 0:
                        slots[row] = base, size
                        occupied[base : base + size] = True
                    requests.append((0, length, 0))
                    expected.append(base)
            for base, size in slots.values():
                requests.append((1, base, size))
                expected.append(-2)
            requests.extend(((0, pool, 0), (0, 1, 0)))
            expected.extend((0, -1))
            tree = gpu.full((2 * pool // unit,), -1, dtype=gpu.int8)
            tree[1] = order
            results = gpu.empty((len(requests),), dtype=gpu.int32)
            req = gpu.tensor(requests, dtype=gpu.int32)
            program(
                tree.as_cute(0),
                req.as_cute(1),
                results.as_cute(0),
                pool,
                unit,
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )
            np.testing.assert_array_equal(results.numpy(), expected)
            checked += len(requests)
