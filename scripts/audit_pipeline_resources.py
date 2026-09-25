"""Read compiled resource limits and count graph dispatches; no latency claims."""

import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.tile_backend import kernel_resources

parser = argparse.ArgumentParser()
parser.add_argument("--worlds", type=int, nargs="+", default=[1, 8])
parser.add_argument(
    "--pipelines",
    nargs="+",
    default=[
        "split",
        "offsets",
        "deferred",
        "neighborhood",
        "deferred_neighborhood",
        "cooperative",
        "stream",
    ],
)
parser.add_argument("--dispatch", action="store_true")
parser.add_argument(
    "--output", type=Path, default=Path("results/pipeline-resources.json")
)
options = parser.parse_args()
model = Model.load("data/original-grasp-v3/model.npz")
rows = []
for worlds in options.worlds:
    for pipeline in options.pipelines:
        sim = Simulation(
            [model.clone() for _ in range(worlds)],
            dt=1 / 480,
            sweeps=50,
            pipeline=pipeline,
        )
        stages = sim.groups[0][2]
        stage = stages.get("sweep", stages["local"])
        if pipeline in (
            "split",
            "offsets",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
        ):
            kernels = [stage]
        elif pipeline == "neighborhood":
            kernels = stage.kernel
        elif pipeline == "deferred_neighborhood":
            kernels = stage.neighborhood.kernel
        elif pipeline == "deferred":
            kernels = stage.local
        elif pipeline == "stream":
            kernels = stage.kernels
        else:
            kernels = [stage.kernel]
        plan = stage.neighborhood if pipeline == "deferred_neighborhood" else stage
        dynamic_shared = (
            plan.capacity * 12
            if pipeline in ("neighborhood", "deferred_neighborhood")
            else 0
        )
        row = dict(
            pipeline=pipeline,
            worlds=worlds,
            kernels=[kernel_resources(k, dynamic_shared) for k in kernels],
        )
        row["extra_buffer_bytes"] = (
            stage.bytes
            if hasattr(stage, "bytes")
            else (stage.geometry.numel() + stage.trace.numel()) * 4
            if pipeline == "cooperative"
            else 0
        )
        row["tet_invariant_bytes"] = (
            worlds * len(model.data["tet_indices"]) * 19 * 4
            if pipeline in ("assembly", "bound", "serial")
            else 0
        )
        if hasattr(plan, "plan_seconds"):
            row["plan_seconds"] = plan.plan_seconds
        if pipeline in ("neighborhood", "deferred_neighborhood"):
            row["shared_position_capacity"] = plan.capacity
            row["gathered_positions_per_sweep"] = int(plan.metadata[1].sum())
        if pipeline == "cooperative":
            row["grid"] = stage.resources
        if options.dispatch:
            sim.enable_graph()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as prof:
                sim.step()
            trace = options.output.with_name(
                options.output.stem + f"-{pipeline}-w{worlds}-trace.json"
            )
            prof.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text())["traceEvents"]
            row["kernel_events"] = sum(e.get("cat") == "kernel" for e in events)
        rows.append(row)
        print(json.dumps(row), flush=True)
        options.output.write_text(json.dumps(rows, indent=2) + "\n")
