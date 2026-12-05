"""GPU buddy allocator against independent occupancy and full-coalescence checks."""

# ruff: noqa: E402

import numpy as np
import cuda.bindings.driver as cuda
from enjade.common import runtime as gpu
from solver_helpers import probe_library


def test_row_arena():
    random = np.random.default_rng(71239)
    program = probe_library()["row_arena"]
    checked = 0
    for unit in (1, 8):
        for order in range(1, 13):
            pool = unit << order
            occupied = np.zeros(pool, bool)
            slots = {}
            requests, expected = [], []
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
            program(tree.as_cute(0), req.as_cute(1), results.as_cute(0), pool, unit, cuda.CUstream(gpu.current_stream().cuda_stream))
            np.testing.assert_array_equal(results.numpy(), expected)
            checked += len(requests)
    print(f"PASS: {checked} GPU allocation/release and coalescence checks")
