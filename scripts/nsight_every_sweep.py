"""Nsight Compute entry: NVTX identifies every original sweep/color/stage."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from benchmark_inplace import capture, copy_incoming, save_state
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation


def run(worlds, out):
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
    restore = save_state(sim)
    batch = sim.runtime_batches[0]
    assert len(sim.groups) == 1
    ctx = dict(sweep=0, color=0, phase="before_sweeps")
    labels = []

    def wrap(name, fn, *, color=False, parent=False):
        def call(*args, **kwargs):
            if color:
                ctx["color"] = int(args[-1]) + 1 if ctx["phase"] == "sweep" else 0
            elif not name.startswith("refresh."):
                ctx["color"] = 0
            label = f"{ctx['phase']}.s{ctx['sweep']:02d}.c{ctx['color']:02d}.{name}"
            labels.append(dict(**ctx, stage=name, parent=parent, nvtx=label))
            torch.cuda.nvtx.range_push(label)
            try:
                return fn(*args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()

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
    restore()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("measure")
    sim._advance()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    out.mkdir(parents=True, exist_ok=True)
    (out / f"w{worlds}-labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    print(json.dumps(dict(worlds=worlds, labeled_calls=len(labels))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--output", type=Path, default=Path("results/nsight-every-sweep"))
    a = p.parse_args()
    run(a.worlds, a.output)
