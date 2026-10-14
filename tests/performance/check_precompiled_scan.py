"""Integer scan across partial blocks and multiple 256-block stripes."""
import argparse
import os
import sys

sys.path.insert(0, "src")
import torch
from vertex_lab.common.fields import Field
from vertex_lab.aot.kernel_api import make_prefix_tiles, make_prefix_totals, make_prefix_add

p = argparse.ArgumentParser(__doc__)
p.add_argument("library")
a = p.parse_args()
os.environ["VERTEX_KERNEL_LIBRARY"] = a.library
os.environ.pop("VERTEX_KERNEL_MODE", None)
for worlds in (1, 3, 8):
    for n in (1, 255, 256, 65535, 65536, 131073):
        offset = 128
        ni, blocks = offset + n + 1, (n + 256) // 256
        integers = torch.zeros((worlds, ni), dtype=torch.int32, device="cuda")
        integers[:, Field.contact_offsets] = offset
        counts = torch.zeros((worlds, 3), dtype=torch.int32, device="cuda")
        degrees = torch.arange(worlds * (n + 1), dtype=torch.int32, device="cuda").reshape(worlds, n + 1) % 5
        totals = torch.empty((worlds, blocks), dtype=torch.int32, device="cuda")
        bases = torch.empty_like(totals)
        make_prefix_tiles(worlds, n, ni)(integers, degrees, totals)
        make_prefix_totals(worlds, n, ni, n * 8)(integers, counts, totals, bases)
        make_prefix_add(worlds, n, ni)(integers, bases)
        torch.testing.assert_close(integers[:, offset:], degrees.cumsum(1).to(torch.int32), rtol=0, atol=0)
print("PASS: 18 exact multi-world prefix cases, through 513 partial blocks")
