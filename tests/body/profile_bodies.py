# ruff: noqa: E402
"""Nsight-only timing driver; fixed geometry or fixed per-body geometry.

Profile with --capture-range=cudaProfilerApi --cuda-graph-trace=node.
No wall-clock/event timing is reported by this script.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
import torch
from check_rigid import box
from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.model import Model, cloth
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def build(worlds, bodies, boxes):
    m = (
        Model.mesh([[0, 0, 2]], planes=[(0, 0, 1, 0)])
        if bodies
        else cloth(3, height=2, pinned=False, ground=True)
    )
    m.data["particle_flags"][:] = 0
    m.contact.capacity = 1024
    m.contact.stiffness = 1600
    m.contact.beta = 1000
    if bodies:
        assert boxes % bodies == 0
        template = box()
        centers = np.array(
            [[0.08 * (i % 8), 0.08 * (i // 8), 0.021] for i in range(boxes)]
        )
        shapes = []
        for group in np.array_split(centers, bodies):
            center = group.mean(axis=0)
            offsets = group - center
            points = np.concatenate([template.points + r for r in offsets])
            faces = np.concatenate(
                [template.triangles + 8 * i for i in range(len(group))]
            )
            inertia = len(group) * template.inertia.astype(float)
            for r in offsets:
                inertia += template.mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
            shapes.append(
                BodyModel(
                    points,
                    faces,
                    len(group) * template.mass,
                    inertia,
                    translation=center,
                )
            )
        m = m.with_bodies(shapes)
    sim = Simulation(
        [m.clone() for _ in range(worlds)], dt=1 / 120, sweeps=20, cache_capacity=16384
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    return sim


def measure(a):
    sim = build(a.worlds, a.bodies, a.boxes)
    sim.step()  # Compile before profiling.
    torch.cuda.synchronize()
    if not a.matrix:
        torch.cuda.cudart().cudaProfilerStart()
    # One eager step gives direct NVTX stage-to-launch attribution.
    with torch.cuda.nvtx.range("measure/eager"):
        sim.step()
    sim.enable_graph()
    with torch.cuda.nvtx.range("measure/graph"):
        for _ in range(a.frames):
            sim.step()
    torch.cuda.synchronize()
    if not a.matrix:
        torch.cuda.cudart().cudaProfilerStop()
    result = dict(
        worlds=a.worlds,
        bodies=a.bodies,
        boxes=a.boxes if a.bodies else 0,
        geometry_vertices=sim.worlds[0].n,
        frames=a.frames,
        outer=20,
        inner=5,
        rf=True,
    )
    result["plane_active"] = int(
        sum(
            (b.compact_local.values["PlaneActive"] != 0).sum().item()
            for b in sim.runtime_batches
        )
    )
    result["contacts_total"] = sum(len(w.contact_snapshot()["ids"]) for w in sim.worlds)
    result["surface_contact_slots"] = result["contacts_total"] - result["plane_active"]
    result["finite"] = all(bool(torch.isfinite(w.args[2]).all()) for w in sim.worlds)
    assert result["finite"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print(result)

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--bodies", type=int, default=1)
    ap.add_argument("--boxes", type=int, default=64)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--matrix", action="store_true")
    a = ap.parse_args()
    if not a.matrix:
        measure(a)
        return
    import gc

    root = a.output.parent
    rows = []
    for worlds in (1, 8):
        for bodies, boxes in ((0, 0), (1, 64), (8, 64), (64, 64), (1, 1), (8, 8)):
            name = f"w{worlds}-b{bodies}-boxes{boxes}"
            case = argparse.Namespace(**vars(a))
            case.worlds, case.bodies, case.boxes = worlds, bodies, boxes
            case.output = root / (name + ".json")
            print("START", name, flush=True)
            with torch.cuda.nvtx.range("measure/case-" + name):
                row = measure(case)
            row["case"] = name
            rows.append(row)
            a.output.write_text(json.dumps(rows, indent=2))
            print("FINISH", name, flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
