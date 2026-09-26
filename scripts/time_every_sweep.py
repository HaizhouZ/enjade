"""Time every original runtime call in every sweep of a full captured GPU step."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from benchmark_inplace import capture, copy_incoming, save_state
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation


def run(worlds, out, repeats, all_at_once=False):
    model = Model.load("data/original-grasp-v3/model.npz")
    with np.load("data/native-probes/all-particles.npz") as data:
        q, v = data["q"][109], data["v"][109]
    with np.load("data/original-grasp-v3/motion.npz") as data:
        groups, targets = data["group"], data["targets"]
    goal = model.rest.copy()
    for side in (1, 2):
        goal[groups == side] += targets[110, side - 1] - targets[0, side - 1]
    source = Simulation([model], dt=1 / 480, sweeps=50)
    source.worlds[0].set_kinematics(q, v)
    source.worlds[0].set_targets(goal)
    source.worlds[0].state("drive")
    source.step()
    sim = Simulation([model.clone() for _ in range(worlds)], dt=1 / 480, sweeps=50)
    copy_incoming(sim, source.worlds[0], goal)
    capture(sim)
    plain = sim.graph
    restore = save_state(sim)
    batch = sim.runtime_batches[0]
    assert len(sim.groups) == 1
    ctx = dict(sweep=0, color=0, phase="before_sweeps")
    events = []
    selection = {"target": None}

    def wrap(name, fn, *, color=False, parent=False):
        def call(*args, **kwargs):
            if color:
                ctx["color"] = int(args[-1]) + 1 if ctx["phase"] == "sweep" else 0
            elif not name.startswith("refresh."):
                ctx["color"] = 0
            target = selection["target"]
            active = (
                target is None
                or (ctx["phase"] == "sweep" and ctx["sweep"] == target)
                or ctx["phase"] == target
            )
            if not active:
                return fn(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True, external=True)
            end = torch.cuda.Event(enable_timing=True, external=True)
            start.record()
            fn(*args, **kwargs)
            end.record()
            events.append(dict(**ctx, stage=name, parent=parent, start=start, end=end))

        return call

    original_state = batch.state

    def state(mode):
        if mode == "reference":
            ctx.update(sweep=1, color=0, phase="sweep")
        elif mode == "velocity":
            ctx.update(sweep=0, color=0, phase="after_sweeps")
        wrap("state." + mode, original_state)(mode)

    batch.state = state
    original_refresh = batch.refresh

    def refresh(first=False, predict=False):
        if not predict:
            ctx.update(sweep=1 if first else ctx["sweep"] + 1, color=0, phase="sweep")
        wrap("refresh.total", original_refresh, parent=True)(
            first=first, predict=predict
        )

    batch.refresh = refresh
    batch.prepare_material = wrap("material_prior", batch.prepare_material)
    batch.trees = [
        (
            nodes,
            bounds,
            [
                (wrap(f"refresh.refit_{tree}_{level}", fn), ids)
                for level, (fn, ids) in enumerate(refits)
            ],
            query,
        )
        for tree, (nodes, bounds, refits, query) in enumerate(batch.trees)
    ]
    cache = batch.search_cache
    cache.guards = {
        key: wrap("refresh.coverage", fn) for key, fn in cache.guards.items()
    }
    cache.commit = wrap("refresh.commit", cache.commit)
    cache.trees = [
        (
            parent,
            wrap(f"refresh.grow_{tree}", grow),
            wrap(f"refresh.query_{tree}", query),
        )
        for tree, (parent, grow, query) in enumerate(cache.trees)
    ]
    cache.emit = wrap("refresh.narrow", cache.emit)
    if batch.plane_detector is not None:
        batch.plane_detector = wrap("refresh.plane", batch.plane_detector)
    batch.contacts = {
        key: wrap("refresh." + key, fn) for key, fn in batch.contacts.items()
    }
    batch.finish_kernel = wrap("dual_history_reference", batch.finish_kernel)
    batch.history_index = wrap("history_index", batch.history_index)
    batch.health = wrap("health", batch.health)
    stages = sim.groups[0][2]
    for key in ("local", "dat", "apply", "prediction_apply"):
        stages[key] = wrap(key, stages[key], color=True)
    samples = []
    durations = {"plain": [], "instrumented": []}
    wall = {"plain": [], "instrumented": []}
    q_final = {}
    targets_to_measure = (
        [None] if all_at_once else ["before_sweeps", *range(1, 51), "after_sweeps"]
    )
    for target in targets_to_measure:
        selection["target"] = target
        ctx.update(sweep=0, color=0, phase="before_sweeps")
        offset = len(events)
        restore()
        torch.cuda.synchronize()
        instrumented = torch.cuda.CUDAGraph()
        with torch.cuda.graph(instrumented):
            sim._advance()
        samples.extend([] for _ in events[offset:])
        for repeat in range(repeats + 2):
            for name, graph in [("plain", plain), ("instrumented", instrumented)][
                :: (-1 if repeat % 2 else 1)
            ]:
                restore()
                torch.cuda.synchronize()
                begin, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                t = time.perf_counter()
                begin.record()
                graph.replay()
                end.record()
                end.synchronize()
                if repeat >= 2:
                    durations[name].append(begin.elapsed_time(end))
                    wall[name].append((time.perf_counter() - t) * 1000)
                    if name == "instrumented":
                        for values, event in zip(samples[offset:], events[offset:]):
                            values.append(
                                event["start"].elapsed_time(event["end"]) * 1000
                            )
                if repeat == repeats + 1:
                    q_final[name] = sim.groups[0][1][2].clone()
        if isinstance(target, int) and target % 10 == 0:
            print(json.dumps(dict(worlds=worlds, measured_sweep=target)), flush=True)
    # Device-vs-device endpoint diagnostic; neither path is a CPU solver.
    difference = float((q_final["plain"] - q_final["instrumented"]).abs().max().item())
    calls = []
    for index, (event, values) in enumerate(zip(events, samples)):
        calls.append(
            dict(
                index=index,
                **{k: v for k, v in event.items() if k not in ("start", "end")},
                median_us=float(np.median(values)),
                min_us=float(min(values)),
                max_us=float(max(values)),
                samples_us=values,
            )
        )
    sweeps = []
    for sweep in range(1, 51):
        row = dict(sweep=sweep)
        selected = [
            i
            for i, e in enumerate(events)
            if e["phase"] == "sweep" and e["sweep"] == sweep
        ]
        for stage in sorted({events[i]["stage"] for i in selected}):
            ids = [i for i in selected if events[i]["stage"] == stage]
            row[stage] = float(np.median(np.sum([samples[i] for i in ids], axis=0)))
        # Do not double count refresh children; parent includes reset and inserted nodes.
        ids = [
            i
            for i in selected
            if not events[i]["stage"].startswith("refresh.") or events[i]["parent"]
        ]
        row["total_accounted_us"] = float(
            np.median(np.sum([samples[i] for i in ids], axis=0))
        )
        sweeps.append(row)
    aggregate = {}
    for stage in sorted({e["stage"] for e in events if e["phase"] == "sweep"}):
        ids = [
            i
            for i, e in enumerate(events)
            if e["phase"] == "sweep" and e["stage"] == stage
        ]
        total = np.sum([samples[i] for i in ids], axis=0)
        aggregate[stage] = dict(
            total_50_ms=float(np.median(total) / 1000),
            mean_per_sweep_us=float(np.median(total) / 50),
            calls=len(ids),
        )
    result = dict(
        worlds=worlds,
        frame=110,
        dt=1 / 480,
        sweeps=50,
        colors=8,
        repeats=repeats,
        sampling="all stages simultaneously"
        if all_at_once
        else "one sweep per captured graph",
        gpu_graph_ms={
            k: dict(p50=float(np.median(v)), samples=v) for k, v in durations.items()
        },
        host_graph_completion_ms={k: float(np.median(v)) for k, v in wall.items()},
        endpoint_difference_m=difference,
        aggregate=aggregate,
        per_sweep=sweeps,
        calls=calls,
        scope="Actual original split GPU runtime, complete evolving 50-sweep graph from common warmed native110 input. Each replay restores all device state outside timing. External CUDA event nodes around original calls; no CPU wait between stages. Timings include instrumentation effects; plain graph is independently timed. Sampled mode captures a full graph separately for each measured sweep; sum of sampled medians is not one uninstrumented execution. refresh.total is a parent and must not be added to its children. dual/history/reference is physically one fused kernel, not separately measurable without changing implementation. local contains material/contact assembly and 3x3 solve. Before/after-sweep calls retained. Graph timing excludes target upload/drive and public status readback, includes prediction/search/integration/health. Unlocked clocks, viewer paused.",
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / f"w{worlds}.json").write_text(json.dumps(result, indent=2) + "\n")
    for label, rows in [
        ("calls", [{k: v for k, v in r.items() if k != "samples_us"} for r in calls]),
        ("sweeps", sweeps),
    ]:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (out / f"w{worlds}-{label}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(
        json.dumps(
            dict(
                worlds=worlds, gpu_graph_ms=result["gpu_graph_ms"], aggregate=aggregate
            )
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", nargs="+", type=int, default=[1, 8])
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--pause-pid", type=int)
    p.add_argument("--all-at-once", action="store_true")
    p.add_argument("--output", type=Path, default=Path("results/every-sweep"))
    a = p.parse_args()
    if a.pause_pid:
        command = Path(f"/proc/{a.pause_pid}/cmdline").read_bytes()
        if b"scripts/simulate.py" not in command or b"--viser" not in command:
            raise ValueError("Only pause the known viewer")
        os.kill(a.pause_pid, signal.SIGSTOP)
    try:
        for worlds in a.worlds:
            run(worlds, a.output, a.repeats, a.all_at_once)
        sources = [
            "src/vertex_lab/runtime.py",
            "src/vertex_lab/runtime_batch.py",
            "src/vertex_lab/search_cache.py",
            "src/vertex_lab/tile_sweep.py",
            "scripts/time_every_sweep.py",
        ]
        (a.output / "sources.json").write_text(
            json.dumps(
                {s: hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},
                indent=2,
            )
            + "\n"
        )
    finally:
        if a.pause_pid:
            os.kill(a.pause_pid, signal.SIGCONT)
