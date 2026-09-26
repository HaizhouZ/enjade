"""Interleaved complete GPU substeps, with common incoming physical/history state."""

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.tile_backend import kernel_resources


VARIANTS = {
    "components": ("components", "original"),
    "components_prefetch": ("components_prefetch", "original"),
    "local_staged": ("local_staged", "original"),
    "element_access": ("element_access", "original"),
    "incidence_expanded": ("incidence_expanded", "original"),
    "incidence": ("incidence", "original"),
    "inplace_split": ("inplace_split", "original"),
    "ordered_inplace_split": ("inplace_split", "color_spatial"),
    "native": ("split", "original"),
    "ordered": ("split", "color_spatial"),
    "inplace": ("inplace", "original"),
    "ordered_inplace": ("inplace", "color_spatial"),
}


def tensors_for(sim):
    found, seen = [], set()

    def visit(value):
        if isinstance(value, torch.Tensor):
            key = (value.data_ptr(), value.numel(), value.element_size())
            if key not in seen:
                found.append(value)
                seen.add(key)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)

    for _, args, stages, _ in sim.groups:
        visit(args)
        for stage in stages.values():
            if hasattr(stage, "__dict__"):
                visit(vars(stage))
    for batch in sim.runtime_batches:
        visit(batch.storage)
        visit(batch.trees)
        if batch.search_cache is not None:
            visit(vars(batch.search_cache))
    return found


def save_state(sim):
    tensors = tensors_for(sim)
    saved = [x.clone() for x in tensors]

    def restore():
        for x, y in zip(tensors, saved):
            x.copy_(y)

    return restore


def capture(sim):
    restore = save_state(sim)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sim._advance()
    torch.cuda.current_stream().wait_stream(stream)
    restore()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sim._advance()
    restore()
    sim.graph = graph


def copy_incoming(sim, source, goal):
    q, v = source.positions(), source.velocities()
    keys = source.oldkeys.cpu().numpy().copy()
    mask = (keys[:, 0] >= 0) & (keys[:, 0] != 1)
    keys[mask, 1] = source.storage_order[keys[mask, 1]]
    count = int(source.oldcount.item())
    history = {
        name: getattr(source, name).clone() for name in ("oldnormals", "oldlam", "oldk")
    }
    for w in sim.worlds:
        w.set_kinematics(q, v)
        w.set_targets(goal)
        remapped = keys.copy()
        remapped[mask, 1] = w.public_order[remapped[mask, 1]]
        w.oldkeys.copy_(device(remapped, dtype=torch.int32))
        w.oldcount.fill_(count)
        for name, value in history.items():
            getattr(w, name).copy_(value)
        w.history_table.fill_(w.cap)
        w.count.zero_()
        w.history_index(w.oldkeys, w.oldcount, w.history_table, w.count)
        w.args[3].zero_()
        w.args[4].fill_(1)
        w.state("drive")
    for batch in sim.runtime_batches:
        if batch.search_cache is not None:
            batch.search_cache.control.zero_()


def run(worlds, repeats, names, frame):
    model = Model.load("data/original-grasp-v3/model.npz")
    with np.load("data/native-probes/all-particles.npz") as data:
        q, v = data["q"][frame - 1], data["v"][frame - 1]
    with np.load("data/original-grasp-v3/motion.npz") as data:
        group, targets = data["group"], data["targets"]
    goal = model.rest.copy()
    for side in (1, 2):
        goal[group == side] += targets[frame, side - 1] - targets[0, side - 1]
    source = Simulation([model], dt=1 / 480, sweeps=50)
    source.worlds[0].set_kinematics(q, v)
    source.worlds[0].set_targets(goal)
    source.worlds[0].state("drive")
    source.step()
    simulations, restore, samples, resources, setup = {}, {}, {}, {}, {}
    for name in names:
        begin = time.perf_counter()
        pipeline, order = VARIANTS[name]
        sim = Simulation(
            [model.clone() for _ in range(worlds)],
            dt=1 / 480,
            sweeps=50,
            pipeline=pipeline,
            vertex_order=order,
        )
        copy_incoming(sim, source.worlds[0], goal)
        capture(sim)
        simulations[name] = sim
        restore[name] = save_state(sim)
        samples[name] = []
        setup[name] = time.perf_counter() - begin
        stage = sim.groups[0][2]
        resources[name] = {
            "local": kernel_resources(
                stage["sweep"].kernel
                if pipeline in ("inplace", "inplace_split")
                else getattr(stage["local"], "kernel", stage["local"])
            )
        }
        if hasattr(stage["local"], "bytes"):
            resources[name]["extra_bytes"] = stage["local"].bytes
        if pipeline == "local_staged":
            resources[name]["finish"] = kernel_resources(stage["local"].kernels[1])
        if pipeline == "inplace":
            resources[name]["plan"] = kernel_resources(
                stage["sweep"].plan_kernel,
                4 * (1 << (sim.worlds[0].n + 1).bit_length()),
            )
            resources[name]["extra_bytes"] = stage["sweep"].bytes
        if pipeline == "inplace_split":
            resources[name]["endpoints"] = kernel_resources(stage["sweep"].endpoints)
            resources[name]["extra_bytes"] = stage["sweep"].bytes
        for _ in range(2):
            restore[name]()
            sim.step()
    order_log = []
    q_end = {}
    rng = np.random.default_rng(197)
    for r in range(repeats):
        order = rng.permutation(names).tolist()
        order_log.append(order)
        for name in order:
            sim = simulations[name]
            restore[name]()
            torch.cuda.synchronize()
            begin_event, end_event = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            begin = time.perf_counter()
            begin_event.record()
            for w in sim.worlds:
                w.state("drive")
            sim.step()
            end_event.record()
            end_event.synchronize()
            samples[name].append(
                dict(
                    complete_ms=(time.perf_counter() - begin) * 1000,
                    host_inclusive_cuda_interval_ms=begin_event.elapsed_time(end_event),
                )
            )
            if r in (0, repeats - 1):
                q_end[(name, r)] = np.stack([w.positions() for w in sim.worlds])
        print(
            json.dumps(
                {
                    "worlds": worlds,
                    "round": r,
                    "ms": {k: samples[k][-1]["complete_ms"] for k in names},
                }
            ),
            flush=True,
        )
    results = {}
    for name in names:
        values = np.array([x["complete_ms"] for x in samples[name]])
        results[name] = dict(
            samples=samples[name],
            p50_ms=float(np.median(values)),
            p95_ms=float(np.percentile(values, 95)),
            world_substeps_per_second=worlds * 1000 / float(np.median(values)),
            setup_seconds=setup[name],
            resources=resources[name],
            repeated_endpoint_spread_m=float(
                abs(q_end[name, 0] - q_end[name, repeats - 1]).max()
            ),
        )
        if "native" in names:
            results[name]["same_round_native_position_difference_m"] = float(
                abs(q_end[name, repeats - 1] - q_end["native", repeats - 1]).max()
            )
            results[name]["median_same_round_saving_ms"] = float(
                np.median(
                    np.array([x["complete_ms"] for x in samples["native"]]) - values
                )
            )
    return dict(
        worlds=worlds, frame=frame, repeats=repeats, order=order_log, results=results
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, nargs="+", default=[1, 8])
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--frame", type=int, default=110)
    parser.add_argument("--pause-pid", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path("results/inplace-paired.json")
    )
    a = parser.parse_args()
    if a.pause_pid:
        command = Path(f"/proc/{a.pause_pid}/cmdline").read_bytes()
        if b"scripts/simulate.py" not in command or b"--viser" not in command:
            raise ValueError("Only pause the known viewer")
        os.kill(a.pause_pid, signal.SIGSTOP)
    rows = []
    try:
        for worlds in a.worlds:
            rows.append(run(worlds, a.repeats, a.variants, a.frame))
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(
                json.dumps(
                    dict(
                        scope="Complete h=1/480,50-sweep substeps from common baseline-warmed physical/contact-history state. Independent reordered IDs mapped during setup; all evolving device/search/BVH/plan state restored outside timing. Interleaved order. Complete timing includes drive, prediction, preparation, collision, all local/DAT updates, history/dual/integration and host status completion. Compile/restore/render excluded. No fixed clocks; viewer paused. Endpoint differences include existing atomic contact ordering and are not bitwise trajectory certification.",
                        rows=rows,
                    ),
                    indent=2,
                )
                + "\n"
            )
    finally:
        if a.pause_pid:
            os.kill(a.pause_pid, signal.SIGCONT)
