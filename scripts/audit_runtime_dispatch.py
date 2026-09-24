"""Count graph kernel events; this instrumented run is not a timing result."""

import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation


def run():
    model = Model.load("data/original-grasp-v3/model.npz")
    sim = Simulation([model], dt=1 / 480, sweeps=50)
    sim.enable_graph()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as p:
        sim.step()
    path = Path("results/engineering-dispatch-trace.json")
    p.export_chrome_trace(str(path))
    trace = json.loads(path.read_text())
    kernels = [e for e in trace["traceEvents"] if e.get("cat") == "kernel"]
    result = dict(
        worlds=1,
        sweeps=50,
        colors=sim.worlds[0].nc,
        kernel_events=len(kernels),
        scope="Instrumented full default50-sweep graph from initial scene state; includes collision/refit/history/integration and copies/zeroing implemented as kernels. Timing discarded. Excludes CUDA memcpy/memset events.",
    )
    print(json.dumps(result, indent=2))
    Path("results/engineering-dispatch.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
