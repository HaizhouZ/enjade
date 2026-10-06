"""Nsight capture of area partition on the final real Franka contact graph."""

import argparse
import json
from pathlib import Path
import runpy
import sys

p = argparse.ArgumentParser(__doc__)
p.add_argument("--source", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--grid", type=int, default=41)
a = p.parse_args()
sys.path.insert(0, str(a.source.resolve()))
from vertex_lab.contact_area import ContactArea  # noqa: E402
import torch  # noqa: E402

instances = []
original = ContactArea.__init__


def remember(self, owner):
    original(self, owner)
    if self.enabled:
        instances.append(self)


ContactArea.__init__ = remember
sys.argv = [
    "franka_fold.py",
    "--source",
    str(a.source),
    "--output",
    str(a.output),
    "--grid",
    str(a.grid),
    "--contact-reference-area",
    "0.000025",
]
runpy.run_path("examples/franka_fold.py", run_name="__main__")
owner = instances[0]
response = owner.args[-2]
saved = response.clone()
for _ in range(5):
    response.copy_(saved)
    owner.apply()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(50):
    response.copy_(saved)
    owner.apply()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
(a.output / "area-profile-workload.json").write_text(
    json.dumps(
        {
            "grid": a.grid,
            "live_mesh_contacts": int(owner.args[7][0, 1].item()),
            "repetitions": 50,
            "note": "Nsight range stage/contact_refresh/area_partition; response reset outside range; final real fold contact graph, not whole-frame timing",
        },
        indent=2,
    )
)
