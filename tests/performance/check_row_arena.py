"""GPU buddy allocator against independent occupancy and full-coalescence checks."""

# ruff: noqa: E402
import sys

sys.path.insert(0, "src")
import numpy as np
import cutlass
from cutlass import cute

from cutlass.cute import jit
from vertex_lab.assembly.bsr.runtime import arena_release, arena_take
from vertex_lab.common import runtime as gpu


def allocator_program():

    @cute.kernel
    def main(
        Tree: cute.Tensor,
        Requests: cute.Tensor,
        Results: cute.Tensor,
        pool: cutlass.Int32,
        unit: cutlass.Int32,
    ):
        if cute.arch.thread_idx()[0] == 0:
            result = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
            for at in range(cute.size(Requests, mode=[0])):
                if Requests[at, 0] == 0:
                    arena_take(Tree, pool, unit, Requests[at, 1], result)
                    Results[at] = result[0]
                else:
                    arena_release(
                        Tree, pool, unit, Requests[at, 1], Requests[at, 2]
                    )
                    Results[at] = -2

    @jit
    def launch(tree: cute.Tensor, requests: cute.Tensor, results: cute.Tensor,
               pool: cutlass.Int32, unit: cutlass.Int32):
        main(tree, requests, results, pool, unit).launch(grid=[1, 1, 1], block=[32, 1, 1])

    return launch


def main():
    random = np.random.default_rng(71239)
    program = allocator_program()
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
            program(tree.as_cute(0), req.as_cute(1), results.as_cute(0), pool, unit)
            np.testing.assert_array_equal(results.numpy(), expected)
            checked += len(requests)
    print(f"PASS: {checked} GPU allocation/release and coalescence checks")


if __name__ == "__main__":
    main()
