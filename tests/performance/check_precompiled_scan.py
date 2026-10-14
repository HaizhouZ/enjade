"""Integer scan across partial blocks and multiple 256-block stripes."""

import argparse
import os
import sys

sys.path.insert(0, "src")
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field
import torch

p = argparse.ArgumentParser(__doc__)
p.add_argument("library")
a = p.parse_args()
os.environ["VERTEX_KERNEL_LIBRARY"] = a.library
for worlds in (1, 3, 8):
    for n in (1, 255, 256, 65535, 65536, 131073):
        offset = 128
        ni, blocks = offset + n + 1, (n + 256) // 256
        integers = torch.zeros((worlds, ni), dtype=torch.int32, device="cuda")
        integers[:, Field.contact_offsets] = offset
        counts = torch.zeros((worlds, 3), dtype=torch.int32, device="cuda")
        degrees = (
            torch.arange(worlds * (n + 1), dtype=torch.int32, device="cuda").reshape(
                worlds, n + 1
            )
            % 5
        )
        totals = torch.empty((worlds, blocks), dtype=torch.int32, device="cuda")
        bases = torch.empty_like(totals)
        bind(
            load_kernel("contact.contact_index.prefix_tiles_program", 256),
            views={0: (worlds, ni), 1: (worlds, n + 1)},
        )(integers, degrees, totals)
        bind(
            load_kernel("contact.contact_index.prefix_totals_program"),
            views={0: (worlds, ni), 1: (worlds, 3)},
            scalars=(n * 8,),
        )(integers, counts, totals, bases)
        bind(
            load_kernel("contact.contact_index.prefix_add_program", 256),
            views={0: (worlds, ni)},
            scalars=(n,),
        )(integers, bases)
        torch.testing.assert_close(
            integers[:, offset:], degrees.cumsum(1).to(torch.int32), rtol=0, atol=0
        )
print("PASS: 18 exact multi-world prefix cases, through 513 partial blocks")
