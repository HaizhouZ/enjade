"""GPU-event stage attribution inside a captured complete physical substep."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.tile_backend import kernel_resources


def run(worlds):
    model = Model.load("data/original-grasp-v3/model.npz")
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=1 / 480,
        sweeps=50,
        pipeline="linearized",
    )
    with np.load(
        "/home/harper/Documents/moto_sim/build/newton_dat_soft_gripper_2026-09-24/color_0/all-particles.npz"
    ) as a:
        for w in sim.worlds:
            w.args[2].copy_(device(a["q"][109]))
            w.velocity.copy_(device(a["v"][109]))
    motion = dict(np.load("data/original-grasp-v3/motion.npz"))
    goal = model.rest.copy()
    for side in (1, 2):
        goal[motion["group"] == side] += (
            motion["targets"][110, side - 1] - motion["targets"][0, side - 1]
        )
    for w in sim.worlds:
        w.set_targets(goal)
        w.state("drive")
    group, args, stages, nc = sim.groups[0]
    local = stages["local"]
    events = {}
    resources = {}
    for name, kernel in [
        ("local", local.local),
        ("assemble", local.assemble),
        *[
            (f"element_{i}", k)
            for i, k in enumerate(local.prepare_kernels)
            if k is not None
        ],
    ]:
        resources[name] = kernel_resources(kernel)

    def wrap(name, fn):
        events[name] = []

        def call(*args):
            begin = torch.cuda.Event(enable_timing=True, external=True)
            end = torch.cuda.Event(enable_timing=True, external=True)
            events[name].append((begin, end))
            begin.record()
            fn(*args)
            end.record()

        return call

    local.local = wrap("local", local.local)
    local.assemble = wrap("assembly", local.assemble)
    local.prepare_kernels = [
        wrap(f"element_{i}", k) if k is not None else None
        for i, k in enumerate(local.prepare_kernels)
    ]
    for name in ("dat", "apply"):
        stages[name] = wrap(name, stages[name])
    sim.enable_graph()
    result = sim.step()
    timings = {
        name: sum(a.elapsed_time(b) for a, b in pairs[len(pairs) // 2 :])
        for name, pairs in events.items()
    }
    return dict(
        worlds=worlds,
        complete_ms=result["complete_seconds"] * 1000,
        stage_ms=timings,
        resources=resources,
        extra_bytes=local.bytes,
        scope="Instrumented CUDA graph50sweeps; events add graph nodes. Per-stage totals locate bottlenecks, not standalone timings or guaranteed additive speedup. Snapshot restoration/capture excluded.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", nargs="+", type=int, default=[1, 8])
    p.add_argument(
        "--output", type=Path, default=Path("results/linearized-stages.json")
    )
    a = p.parse_args()
    rows = []
    for w in a.worlds:
        rows.append(run(w))
        print(json.dumps(rows[-1]), flush=True)
        a.output.write_text(json.dumps(rows, indent=2) + "\n")
