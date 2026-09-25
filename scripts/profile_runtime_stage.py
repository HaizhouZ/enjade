"""One native-state runtime stage for hardware-counter profiling and work audits."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT


def run(a):
    model = Model.load("data/original-grasp-v3/model.npz")
    data = dict(np.load("data/native-probes/probe_110/sweep.npz"))
    sim = Simulation(
        [model.clone() for _ in range(a.worlds)],
        dt=float(data["dt"]),
        sweeps=50,
        sparse_apply=a.sparse_apply,
        local_schedule=a.local_schedule,
        pipeline=a.pipeline,
    )
    if a.interleave_queries:
        from check_query_layout import select_query_layout

        select_query_layout(sim)
    for w in sim.worlds:
        w.args[2].copy_(device(data["reference"]))
        for key in ("old_q", "reference", "inertia"):
            start = w.header[FLOAT[key]]
            w.args[1][start : start + 3 * w.n].copy_(device(data[key].ravel()))
    batch = sim.runtime_batches[0]
    batch.prepare_material()
    batch.refresh(first=True)
    group, args, stages, nc = sim.groups[0]
    if "local_prepare" in stages:
        stages["local_prepare"](*args)
        stages["local"].prepare_positions(args[2])
    w = group[0]
    i, f, q, *_ = batch.args
    if a.stage in ("vt", "ee"):
        index = 0 if a.stage == "vt" else 1
        nodes, bounds, refits, fn = batch.trees[index]
        arguments = (
            i,
            f,
            q,
            batch.rest,
            batch.count,
            batch.keys,
            batch.settings,
            nodes,
            bounds,
            0,
        )
    elif a.stage == "refit_top":
        nodes, bounds, refits, _ = batch.trees[0]
        fn, ids = refits[-1]
        arguments = (i, f, q, nodes, ids, bounds, 0)
    else:
        fn = stages[a.stage]
        arguments = (*args, 0)
    warm_counts = batch.count.clone()
    for _ in range(10):
        batch.count.copy_(warm_counts)
        if a.stage in ("vt", "ee"):
            batch.storage["count"][:, :2].zero_()
        fn(*arguments)
    torch.cuda.synchronize()
    batch.count.copy_(warm_counts)
    if a.stage in ("vt", "ee"):
        batch.storage["count"][:, :2].zero_()
    torch.cuda.synchronize()
    if a.sweep:
        if a.stage != "local":
            raise ValueError("Whole-sweep issue audit requires local stage")
        args[3].zero_()
        args[4].fill_(1)
        for color in range(nc):
            torch.cuda.nvtx.range_push("profile")
            fn(*args, color)
            torch.cuda.nvtx.range_pop()
            stages["dat"](*args, color)
            stages["apply"](*args, color)
    else:
        torch.cuda.nvtx.range_push("profile")
        fn(*arguments)
        torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    if a.output:
        a.output.mkdir(parents=True, exist_ok=True)
        kernels = (
            fn.kernels
            if hasattr(fn, "kernels")
            else fn.kernel
            if isinstance(getattr(fn, "kernel", None), list)
            else [fn]
        )
        for index, kernel in enumerate(kernels):
            suffix = "" if len(kernels) == 1 else f"-{index}"
            (a.output / f"{a.stage}-w{a.worlds}{suffix}.cu").write_text(
                kernel.get_kernel_source()
            )
    result = dict(
        worlds=a.worlds,
        stage=a.stage,
        pipeline=a.pipeline,
        full_color_interval=a.sweep,
        vertices=w.n,
        colors=nc,
        contact_capacity=w.cap,
        local_blocks_per_world=(
            int(w.blocks)
            if a.local_schedule == "original"
            else max(
                (int(np.bincount(model.data["particle_colors"]).max()) + 15) // 16,
                (w.n + 127) // 128,
            )
        ),
        material_stage_blocks_per_world=int(stages["local"].work.shape[-1] // 128)
        if a.pipeline == "stream"
        else None,
        color_counts=np.bincount(model.data["particle_colors"]).tolist(),
        refit_level_counts=[[int(x) for x in t[2]] for t in w.tree_specs],
        counts=batch.storage["count"].cpu().tolist(),
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sweep", action="store_true")
    p.add_argument(
        "--stage",
        choices=["vt", "ee", "local", "dat", "apply", "refit_top"],
        required=True,
    )
    p.add_argument(
        "--pipeline",
        choices=(
            "split",
            "offsets",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
            "neighborhood",
            "stream",
        ),
        default="split",
    )
    p.add_argument("--worlds", type=int, choices=[1, 8], default=8)
    p.add_argument(
        "--local-schedule",
        choices=[
            "original",
            "tiled",
            "contracted",
            "indexed",
            "soa",
            "positions",
            "contiguous",
        ],
        default="original",
    )
    p.add_argument("--sparse-apply", action="store_true")
    p.add_argument("--interleave-queries", action="store_true")
    p.add_argument("--output", type=Path)
    run(p.parse_args())
