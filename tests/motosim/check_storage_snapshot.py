"""Capture backup restores overlapping/strided aliases without duplicate copies."""

import sys

sys.path.insert(0, "src")
from vertex_lab.common import runtime as rt
import numpy as np  # noqa: E402
from vertex_lab.common.packing import snapshot_storages  # noqa: E402


for device in ("cpu", "cuda"):
    base = rt.tensor(np.arange(8 * 32, dtype=rt.float32), device=device).reshape(8, 32)
    other = rt.tensor(np.arange(11, dtype=rt.int32), device=device)
    expected = base.clone()
    saved = snapshot_storages(
        [base[0], base[1:], base.T, base.view(rt.int32), other, other[:0]]
    )
    assert len(saved) == 2
    assert (
        sum(t.numel() * t.element_size() for t, _ in saved)
        == base.numel() * 4 + other.numel() * 4
    )
    base.T.copy_(base.T.numpy() + 10)
    other.zero_()
    for target, backup in saved:
        target.copy_(backup)
    np.testing.assert_allclose(np.asarray(base), np.asarray(expected), rtol=0, atol=0)
    np.testing.assert_allclose(
        np.asarray(other),
        np.asarray(rt.tensor(np.arange(11, dtype=rt.int32), device=device)),
        rtol=1.3e-6,
        atol=1e-5,
    )
print("PASS aliased storage snapshot on CPU/CUDA")
