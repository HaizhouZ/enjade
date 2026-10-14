# ruff: noqa: E402
"""Divergent, partial-warp counter reservations retain all rows."""

import sys

sys.path.insert(0, "src")
import numpy as np
import torch
import tilelang.language.common as T
from vertex_lab.aot.tile_backend import jit
from vertex_lab.contact.tile_warp_contact import warp_increment


@jit
def make_check():
    @T.prim_func
    def check(
        Keys: T.Tensor((259,), "int32"),
        Counts: T.Tensor((11,), "int32"),
        Ordinals: T.Tensor((259,), "int32"),
    ):
        with T.Kernel(3, threads=128) as block:
            for lane in T.Parallel(128):
                item = block * 128 + lane
                if item < 259:
                    if Keys[item] >= 0:
                        output = T.alloc_local((1,), "int32")
                        warp_increment(Counts, Keys[item], output)
                        Ordinals[item] = output[0]

    return check


def main():
    rng = np.random.default_rng(318)
    keys = rng.integers(-3, 11, 259, dtype=np.int32)
    counts = torch.zeros(11, dtype=torch.int32, device="cuda")
    ordinal = torch.full((259,), -1, dtype=torch.int32, device="cuda")
    make_check()(
        torch.from_numpy(keys).cuda(),
        counts,
        ordinal,
    )
    c, o = counts.cpu().numpy(), ordinal.cpu().numpy()
    for key in range(11):
        active = keys == key
        assert c[key] == active.sum()
        np.testing.assert_array_equal(np.sort(o[active]), np.arange(active.sum()))
    assert (o[keys < 0] == -1).all()
    print("PASS: all rows retained; unique contiguous reservations under divergence")


if __name__ == "__main__":
    main()
