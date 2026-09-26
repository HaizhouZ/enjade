"""Nsight-only complete substeps; no CUDA timing events or stage wrappers.

Run through scripts/profile_runtime_worlds.sh. NVTX names delimit restored,
matched samples; Nsight supplies all timings. Existing synchronization events
inside the solver remain part of the production algorithm.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(
    0,
    str(
        Path(os.environ.get("VERTEX_LAB_SOURCE", Path(__file__).resolve().parents[1]))
        / "src"
    ),
)
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from benchmark_inplace import save_state


def run(a):
    if not os.environ.get("VERTEX_NSIGHT_PROFILE"):
        raise SystemExit("Use scripts/profile_runtime_worlds.sh for Nsight-only timing")
    model = Model.load(a.scene / "model.npz")
    with np.load(a.native / "all-particles.npz") as data:
        q, v = data["q"][a.frame - 1].copy(), data["v"][a.frame - 1].copy()
    with np.load(a.scene / "motion.npz") as data:
        group, targets = data["group"], data["targets"]
    goal = model.rest.copy()
    for side in (1, 2):
        goal[group == side] += targets[a.frame, side - 1] - targets[0, side - 1]
    rows = []
    for worlds in a.worlds:
        sim = Simulation(
            [model.clone() for _ in range(worlds)],
            dt=1 / 480,
            sweeps=a.sweeps,
            pipeline=a.pipeline,
            search_reuse=a.search_reuse,
            local_dat=a.local_dat,
            fused_history=a.fused_history,
            cache_slack=a.cache_slack,
        )
        for world in sim.worlds:
            world.args[2].copy_(device(q))
            world.velocity.copy_(device(v))
            world.set_targets(goal)
            world.state("drive")
        sim.enable_graph()
        sim.step()
        restore = save_state(sim)
        print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
        for _ in range(a.warmup):
            restore()
            sim.step()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            for index in range(a.repeats):
                restore()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"runtime/w{worlds}/sample{index}")
                try:
                    for world in sim.worlds:
                        world.state("drive")
                    sim.step()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.nvtx.range_pop()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        rows.append(
            dict(
                worlds=worlds,
                vertices_per_world=model.rest.shape[0],
                colors=[int(g[3]) for g in sim.groups],
                pipeline=a.pipeline,
                sweeps=a.sweeps,
                dt=1 / 480,
                frame=a.frame,
                repeats=a.repeats,
                search_reuse=a.search_reuse,
                local_dat=a.local_dat,
                fused_history=a.fused_history,
                cache_slack=a.cache_slack,
                counts=[w.count.cpu().tolist() for w in sim.worlds],
                scope="Native incoming frame-1, current roots, one warm step, then restored matched samples. NVTX host range includes drive/step/completion/health. GPU duration comes only from Nsight. Excludes setup, restore, target upload, and rendering. No CUDA timing events, stage wrappers, or event-derived estimates.",
            )
        )
        print("VERTEX_GPU_EXECUTION_END", flush=True)
        del restore, sim
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scene", type=Path, default=Path("data/original-grasp-v3"))
    p.add_argument("--native", type=Path, default=Path("data/native-probes"))
    p.add_argument("--worlds", type=int, nargs="+", default=[8])
    p.add_argument("--pipeline", choices=("compact2", "split"), default="compact2")
    p.add_argument("--frame", type=int, default=110)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--sweeps", type=int, default=50)
    p.add_argument(
        "--search-reuse", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--local-dat", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--fused-history", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--cache-slack", type=float, default=0.001)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.repeats < 1 or a.warmup < 0 or a.sweeps < 1:
        p.error("repeats/sweeps must be positive; warmup must be nonnegative")
    run(a)
