"""Matched local scheduling probes; excludes collision and is not step throughput."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT
from vertex_lab.tile_worlds import make_world_stage
from profile_local_components import timing


def run(worlds, frame, rows, classes=False):
    model = Model.load("data/original-grasp-v3/model.npz")
    a = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=float(a["dt"]),
        sweeps=50,
        local_schedule="original",
    )
    for w in sim.worlds:
        w.args[2].copy_(device(a["reference"]))
        for key in ("old_q", "reference", "inertia"):
            start = w.header[FLOAT[key]]
            w.args[1][start : start + 3 * w.n].copy_(device(a[key].ravel()))
    batch = sim.runtime_batches[0]
    batch.prepare_material()
    batch.refresh(first=True)
    group, args, stages, nc = sim.groups[0]
    w = group[0]
    maximum = int(np.bincount(model.data["particle_colors"]).max())
    fns = {"original": stages["local"]}
    for row in rows:
        blocks = max((maximum + row - 1) // row, (w.n + row * 8 - 1) // (row * 8))
        fns[f"tile{row}"] = make_world_stage(
            worlds,
            w.n,
            len(w.args[0]),
            len(w.args[1]),
            w.cap,
            w.cap,
            "local",
            vertices=row,
            blocks=blocks,
            prepared=True,
            inferred=True,
        )
    row = 16
    blocks = max((maximum + row - 1) // row, (w.n + row * 8 - 1) // (row * 8))
    fns["contracted"] = make_world_stage(
        worlds,
        w.n,
        len(w.args[0]),
        len(w.args[1]),
        w.cap,
        w.cap,
        "local",
        vertices=row,
        blocks=blocks,
        prepared=True,
        inferred=True,
        contracted_bending=True,
    )
    fns["contiguous"] = make_world_stage(
        worlds,
        w.n,
        len(w.args[0]),
        len(w.args[1]),
        w.cap,
        w.cap,
        "local",
        vertices=row,
        blocks=blocks,
        prepared=True,
        inferred=True,
        contracted_bending=True,
        contiguous=True,
        reuse_indices=True,
    )
    fns["indexed"] = make_world_stage(
        worlds,
        w.n,
        len(w.args[0]),
        len(w.args[1]),
        w.cap,
        w.cap,
        "local",
        vertices=row,
        blocks=blocks,
        prepared=True,
        inferred=True,
        contracted_bending=True,
        reuse_indices=True,
    )
    from vertex_lab.local_access import RestLocal

    fns["soa"] = RestLocal(group)
    fns["soa"].prepare(*args)
    fns["positions"] = RestLocal(group, positions=True)
    fns["positions"].prepare(*args)
    if classes:
        from vertex_lab.local_schedule import MaterialLocal

        fns["material_classes"] = MaterialLocal(group)
    baseline = []
    for color in range(nc):
        args[2].copy_(device(a["trace_q"][color]).expand(worlds, -1, -1))
        args[3].zero_()
        fns["original"](*args, color)
        baseline.append(args[3].clone())
    out = []
    for name, fn in fns.items():
        error = 0
        for color in range(nc):
            args[2].copy_(device(a["trace_q"][color]).expand(worlds, -1, -1))
            args[3].zero_()
            args[4].zero_()
            if hasattr(fn, "prepare_positions"):
                fn.prepare_positions(args[2])
            fn(*args, color)
            error = max(error, float((args[3] - baseline[color]).abs().max()))
            assert error < 1e-7, (name, color, error)
            assert bool((args[4] == 1).all()), name
        args[2].copy_(device(a["reference"]).expand(worlds, -1, -1))

        if hasattr(fn, "prepare_positions"):
            fn.prepare_positions(args[2])

        def call():
            for c in range(nc):
                fn(*args, c)

        result = dict(
            worlds=worlds, frame=frame, variant=name, error_m=error, **timing(call, 31)
        )
        out.append(result)
        if hasattr(fn, "get_kernel_source"):
            Path(f"results/local-{name}-w{worlds}.cu").write_text(
                fn.get_kernel_source()
            )
        else:
            for index, (kernel, _) in enumerate(fn.stages):
                Path(f"results/local-{name}-{index}-w{worlds}.cu").write_text(
                    kernel.get_kernel_source()
                )
        print(json.dumps(result), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", type=int, nargs="+", default=[1, 8])
    p.add_argument("--classes", action="store_true")
    p.add_argument("--frame", type=int, default=110)
    p.add_argument("--rows", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--output", type=Path, default=Path("results/local-schedule.json"))
    a = p.parse_args()
    results = []
    for w in a.worlds:
        results += run(w, a.frame, a.rows, a.classes)
        a.output.write_text(json.dumps(results, indent=2) + "\n")
