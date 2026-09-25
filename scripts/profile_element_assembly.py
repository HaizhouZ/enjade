"""Isolated repeated preparation costs, separate from complete-step timing."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.linearized_material import LinearizedLocal
from vertex_lab.element_assembly import ElementAssembly
from vertex_lab.tile_backend import kernel_resources


def time_graph(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(50):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    begin, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for _ in range(11):
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return float(np.median(samples))


def run(worlds):
    model = Model.load("data/original-grasp-v3/model.npz")
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=1 / 480,
        sweeps=50,
        pipeline="offsets",
    )
    with np.load(
        "/home/harper/Documents/moto_sim/build/newton_dat_soft_gripper_2026-09-24/color_0/all-particles.npz"
    ) as a:
        for w in sim.worlds:
            w.args[2].copy_(device(a["q"][109]))
    sim.runtime_batches[0].prepare_material()
    group, args, _, _ = sim.groups[0]
    rows = {}
    for name, local in [
        ("linearized", LinearizedLocal(group, compact=True)),
        ("element_assembly", ElementAssembly(group)),
    ]:
        local.prepare(*args)
        full = time_graph(lambda: local.prepare(*args))
        # Isolate the existing reducer call without instrumenting the full graph.
        prepare = local.prepare_kernels
        local.prepare_kernels = [None] * 3
        reduction = time_graph(lambda: local.prepare(*args))
        local.prepare_kernels = prepare
        elements = []
        for kernel, storage in zip(prepare, local.elements):
            elements.append(
                time_graph(lambda: kernel(*args[:3], storage)) if kernel else 0.0
            )
        rows[name] = dict(
            preparation_50_ms=full,
            reduction_50_ms=reduction,
            element_50_ms=elements,
            bytes=local.bytes,
            plan_seconds=local.plan_seconds,
            setup_seconds=local.setup_seconds,
            resources={
                k: kernel_resources(v)
                for k, v in [
                    ("local", local.local),
                    ("reduce", local.assemble),
                    *[(f"element_{i}", k) for i, k in enumerate(prepare) if k],
                ]
            },
        )
    return dict(
        worlds=worlds,
        results=rows,
        scope="50 repeated preparations at fixed native109 positions. Events outside each graph only. Isolated stage times are not an additive model of evolving complete-step time; no complete-step throughput claim.",
    )


if __name__ == "__main__":
    rows = []
    for worlds in (1, 8):
        rows.append(run(worlds))
        Path("results/element-assembly-stages.json").write_text(
            json.dumps(rows, indent=2) + "\n"
        )
        print(json.dumps(rows[-1]), flush=True)
