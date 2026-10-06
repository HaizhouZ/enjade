"""Immutable address substitution must preserve mutable packed header fields."""

# ruff: noqa: E402, E741
import sys

sys.path.insert(0, "src")
import numpy as np
import torch
import tilelang.language.common as T
from vertex_lab.tile_backend import jit
from vertex_lab.fields import Field
from vertex_lab.packed_header import specialize_header


@jit
def probe(layout=None):
    @T.prim_func
    def main(I: T.Tensor((128,), "int32"), O: T.Tensor((4,), "int32")):
        with T.Kernel(1, threads=32):
            for lane in T.Parallel(1):
                I[Field.candidate_count] += 1
                O[0] = I[I[Field.tri_indices]]
                O[1] = I[Field.candidate_count]
                O[2] = I[Field.contact_count]
                O[3] = I[Field.dat_vertex_count]

    return specialize_header(main, layout, 128)


host = np.zeros(128, dtype=np.int32)
host[Field.tri_indices] = 90
host[90] = 789
header = tuple(host[:55].tolist())
plain = probe()
folded = probe(header)
for values in ((0, 3, 7), (99, 21, 8)):
    host[[Field.candidate_count, Field.contact_count, Field.dat_vertex_count]] = values
    a = torch.tensor(host, device="cuda")
    b = a.clone()
    x = torch.empty(4, dtype=torch.int32, device="cuda")
    y = torch.empty_like(x)
    plain(a, x)
    folded(b, y)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert y.tolist() == [789, values[0] + 1, values[1], values[2]]
print("PASS immutable address and mutable count/store semantics")
