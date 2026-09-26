"""Frozen native-input GPU stage probes; not complete-step or additive costs."""

import argparse
import json
import os
from pathlib import Path
import signal
import numpy as np
import torch
from check_inplace_gpu import load_fixture
from benchmark_inplace import VARIANTS, save_state
from vertex_lab.runtime import Simulation
from vertex_lab.model import Model
from vertex_lab.tile_backend import kernel_resources


def measure(fn, restore):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    restore()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    values = []
    for _ in range(15):
        restore()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b))
    restore()
    return dict(p50_ms=float(np.median(values[3:])), samples_ms=values[3:])


def run(worlds, name):
    pipeline, order = VARIANTS[name]
    model = Model.load("data/original-grasp-v3/model.npz")
    fixture = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=float(fixture["dt"]),
        sweeps=1,
        pipeline=pipeline,
        vertex_order=order,
    )
    load_fixture(sim, fixture)
    _, args, stages, nc = sim.groups[0]
    restore = save_state(sim)
    owner = stages.get("sweep")

    def colors():
        for color in range(nc):
            if owner is not None:
                owner.color(*args, color=color)
            else:
                for stage in ["local", "dat", "apply"]:
                    stages[stage](*args, color)

    row = dict(worlds=worlds, variant=name, colors=measure(colors, restore))
    if pipeline == "inplace":
        row["plan"] = measure(lambda: stages["sweep_prepare"](*args), restore)
        row["plan_resources"] = kernel_resources(
            owner.plan_kernel, 4 * (1 << (sim.worlds[0].n + 1).bit_length())
        )
    if pipeline != "inplace":
        calls = (
            {
                "local": lambda c: owner.kernel(*args, c),
                "endpoints": lambda c: owner.endpoints(*args[:5], owner.geometry, c),
            }
            if owner is not None
            else {
                s: (lambda c, s=s: stages[s](*args, c))
                for s in ["local", "dat", "apply"]
            }
        )
        for stage, call in calls.items():

            def isolated(call=call):
                for color in range(nc):
                    call(color)

            row[stage] = measure(isolated, restore)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", nargs="+", type=int, default=[1, 8])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=["ordered", "ordered_inplace", "ordered_inplace_split"],
    )
    parser.add_argument("--pause-pid", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path("results/inplace-stage-final.json")
    )
    a = parser.parse_args()
    if a.pause_pid:
        command = Path(f"/proc/{a.pause_pid}/cmdline").read_bytes()
        if b"scripts/simulate.py" not in command or b"--viser" not in command:
            raise ValueError("Only pause known viewer")
        os.kill(a.pause_pid, signal.SIGSTOP)
    rows = []
    try:
        for worlds in a.worlds:
            for name in a.variants:
                rows.append(run(worlds, name))
                a.output.parent.mkdir(parents=True, exist_ok=True)
                a.output.write_text(
                    json.dumps(
                        dict(
                            scope="GPU graph from restored frame110 input. Eight-color chain is one native sweep. Isolated stage repetitions omit dependencies and are cost probes only; never sum them or extrapolate to a complete substep. Snapshot restoration, compile and rendering excluded.",
                            rows=rows,
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                print(json.dumps(rows[-1]), flush=True)
    finally:
        if a.pause_pid:
            os.kill(a.pause_pid, signal.SIGCONT)
