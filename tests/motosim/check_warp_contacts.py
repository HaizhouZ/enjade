# ruff: noqa: E402
"""Divergent, partial-warp counter reservations retain all rows."""

import sys

sys.path.insert(0, "src")
import numpy as np
import cutlass
from cutlass import cute

from cutlass.cute import jit
from vertex_lab.common import runtime as rt
from vertex_lab.common.device import warp_increment


@jit
def make_check():
    @cute.kernel
    def check(
        Keys: cute.Tensor,
        Counts: cute.Tensor,
        Ordinals: cute.Tensor,
    ):
        block = cute.arch.block_idx()[0]
        for lane in range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            item = block * 128 + lane
            if item < 259:
                if Keys[item] >= 0:
                    output = cute.make_rmem_tensor(cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32)
                    warp_increment(Counts, Keys[item], output)
                    Ordinals[item] = output[0]

    return check


def main():
    rng = np.random.default_rng(318)
    keys = rng.integers(-3, 11, 259, dtype=np.int32)
    counts = rt.zeros(11, dtype=rt.int32, device="cuda")
    ordinal = rt.full((259,), -1, dtype=rt.int32, device="cuda")
    make_check()(rt.tensor(keys), counts, ordinal)
    c, o = counts.numpy(), ordinal.numpy()
    for key in range(11):
        active = keys == key
        assert c[key] == active.sum()
        np.testing.assert_array_equal(np.sort(o[active]), np.arange(active.sum()))
    assert (o[keys < 0] == -1).all()
    print("PASS: all rows retained; unique contiguous reservations under divergence")


if __name__ == "__main__":
    main()
