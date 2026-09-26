"""Unmodified GPU local at a true color-entry state for Nsight Compute."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from check_inplace_gpu import load_fixture
from benchmark_inplace import save_state
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--pipeline",
    choices=[
        "split",
        "incidence",
        "incidence_expanded",
        "element_access",
        "local_staged",
        "components",
        "components_prefetch",
    ],
    default="split",
)
p.add_argument("--worlds", type=int, default=8)
p.add_argument(
    "--stage", choices=["local", "material", "finish", "prepare"], default="local"
)
p.add_argument("--color", type=int, default=0)
p.add_argument("--frame", type=int, default=110)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
model = Model.load("data/original-grasp-v3/model.npz")
data = dict(np.load(f"data/native-probes/probe_{a.frame}/sweep.npz"))
sim = Simulation(
    [model.clone() for _ in range(a.worlds)],
    dt=float(data["dt"]),
    sweeps=1,
    pipeline=a.pipeline,
)
load_fixture(sim, data)
_, args, stages, nc = sim.groups[0]
assert 0 <= a.color < nc
for c in range(a.color):
    for key in ["local", "dat", "apply"]:
        stages[key](*args, c)
owner = stages["local"]
fn = owner
source = owner
if a.stage in ("material", "finish"):
    assert a.pipeline == "local_staged"
    if a.stage == "finish":
        owner.kernels[0](*args, owner.material, a.color)
    source = owner.kernels[int(a.stage == "finish")]

    def fn(*ignored):
        source(*args, owner.material, a.color)
elif a.stage == "prepare":
    source = owner.pack

    def fn(*ignored):
        owner.prepare(*args)


restore = save_state(sim)
for _ in range(5):
    restore()
    fn(*args, a.color)
restore()
torch.cuda.synchronize()
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.with_suffix(".cu").write_text(source.get_kernel_source())
torch.cuda.nvtx.range_push("local_audit")
fn(*args, a.color)
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()
a.output.with_suffix(".json").write_text(
    json.dumps(
        dict(
            pipeline=a.pipeline,
            stage=a.stage,
            worlds=a.worlds,
            color=a.color,
            frame=a.frame,
            vertices=len(model.rest),
            color_vertices=np.bincount(model.data["particle_colors"]).tolist(),
            scope="Original local kernel at native color-entry state; previous colors advanced with original DAT/apply. Warmups restore device inputs. No solver or layout changes.",
        ),
        indent=2,
    )
    + "\n"
)
