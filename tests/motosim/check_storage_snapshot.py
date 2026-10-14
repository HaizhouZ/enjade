"""Capture backup restores overlapping/strided aliases without duplicate copies."""

import sys

sys.path.insert(0, "src")
import torch  # noqa: E402
from vertex_lab.common.storage_snapshot import snapshot_storages  # noqa: E402


for device in ("cpu", "cuda"):
    base = torch.arange(8 * 32, device=device, dtype=torch.float32).reshape(8, 32)
    other = torch.arange(11, device=device, dtype=torch.int32)
    expected = base.clone()
    saved = snapshot_storages(
        [base[0], base[1:], base.T, base.view(torch.int32), other, other[:0]]
    )
    assert len(saved) == 2
    assert sum(t.numel() for t, _ in saved) == base.numel() * 4 + other.numel() * 4
    base.T.add_(10)
    other.zero_()
    for target, backup in saved:
        target.copy_(backup)
    torch.testing.assert_close(base, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        other, torch.arange(11, device=device, dtype=torch.int32)
    )
print("PASS aliased storage snapshot on CPU/CUDA")
