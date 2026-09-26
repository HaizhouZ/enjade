"""Counter entry point for one actual GPU color from a native fixture."""

import argparse
import json
from pathlib import Path
import torch
import numpy as np
from check_inplace_gpu import load_fixture
from benchmark_inplace import save_state, capture
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--pipeline", choices=["split", "inplace", "inplace_split"], default="split"
)
p.add_argument("--ordered", action="store_true")
p.add_argument("--trace", action="store_true")
p.add_argument("--worlds", type=int, default=8)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
model = Model.load("data/original-grasp-v3/model.npz")
fixture = dict(np.load("data/native-probes/probe_110/sweep.npz"))
sim = Simulation(
    [model.clone() for _ in range(a.worlds)],
    dt=float(fixture["dt"]),
    sweeps=50 if a.trace else 1,
    pipeline=a.pipeline,
    vertex_order="color_spatial" if a.ordered else "original",
)
load_fixture(sim, fixture)
_, args, stages, nc = sim.groups[0]
if a.trace:
    capture(sim)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        sim.step()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(a.output))
    events = json.loads(a.output.read_text())["traceEvents"]
    print(
        json.dumps(
            dict(
                pipeline=a.pipeline,
                ordered=a.ordered,
                kernel_events=sum(e.get("cat") == "kernel" for e in events),
            )
        ),
        flush=True,
    )
    raise SystemExit
restore = save_state(sim)
owner = stages.get("sweep")


def call():
    if owner is None:
        stages["local"](*args, 0)
    else:
        owner.color(*args, color=0)


for _ in range(5):
    restore()
    call()
restore()
torch.cuda.synchronize()
source = stages["local"] if owner is None else owner.kernel
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(source.get_kernel_source())
torch.cuda.nvtx.range_push("profile")
call()
torch.cuda.synchronize()
torch.cuda.nvtx.range_pop()
