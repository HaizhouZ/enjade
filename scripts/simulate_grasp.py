"""Continuous original soft-finger motion, with explicit full-step timing scope."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.packing import INT, FLOAT


def volumes(q, tet):
    x = np.asarray(q, np.float64)[tet]
    return (
        np.einsum(
            "ij,ij->i",
            np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]),
            x[:, 3] - x[:, 0],
        )
        / 6
    )


def metrics(w, motion, rest_volume, frame):
    q = w.positions()
    group = motion["group"]
    count = int(w.count[1].item())
    ints, floats = w.args[0].cpu().numpy(), w.args[1].cpu().numpy()
    start = w.header[INT["contact_ids"]]
    ids = ints[start : start + 4 * count].reshape(count, 4)
    ids = np.where(ids >= 0, w.storage_order[np.maximum(ids, 0)], -1)

    def get(key, width):
        return floats[
            w.header[FLOAT[key]] : w.header[FLOAT[key]] + width * count
        ].reshape(count, width)

    weight, normal = get("contact_weights", 4), get("contact_normals", 3)
    groups = group[np.maximum(ids, 0)]
    cross = (ids.min(1) >= 0) & (groups.min(1) == 0) & (groups.max(1) > 0)
    ids, weight, normal, groups = (
        ids[cross],
        weight[cross],
        normal[cross],
        groups[cross],
    )
    lam = w.args[5][:count].cpu().numpy()[cross]
    fn = np.einsum("ij,ij->i", normal, lam)
    depth = w.model.contact.radius - np.einsum(
        "ij,ij->i", normal, (q[ids] * weight[:, :, None]).sum(1)
    )
    ratios = volumes(q, motion["tet"]) / rest_volume
    return dict(
        frame=frame,
        cloth_mean_z_mm=float(q[group == 0, 2].mean() * 1000),
        cloth_max_z_mm=float(q[group == 0, 2].max() * 1000),
        loaded_contacts=[
            int(np.sum((groups.max(1) == side) & (fn > 1e-8))) for side in (1, 2)
        ],
        normal_force_sum_N=[float(fn[groups.max(1) == side].sum()) for side in (1, 2)],
        max_contact_depth_mm=float(depth.max(initial=0) * 1000),
        min_tet_volume_ratio=float(ratios.min()),
        negative_tets=int(np.sum(ratios <= 0)),
        max_root_error_m=float(
            abs(
                q[motion["roots"]]
                - w.target.cpu().numpy()[w.public_order][motion["roots"]]
            ).max()
        ),
        max_abs_xy_m=float(abs(q[:, :2]).max()),
        candidates=int(w.count[0].item()),
        contacts=count,
    )


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    model = Model.load(args.scene / "model.npz")
    with np.load(args.scene / "motion.npz") as a:
        motion = {k: a[k].copy() for k in a.files}
    if args.frames >= len(motion["targets"]):
        raise ValueError("Not enough recorded targets")
    begin = time.perf_counter()
    sim = Simulation(
        [model.clone() for _ in range(args.worlds)],
        dt=(1 / 120) / args.substeps,
        sweeps=args.sweeps,
        search_reuse=args.search_reuse,
        local_dat=args.local_dat,
        cache_capacity=args.cache_capacity,
        local_schedule=args.local_schedule,
        pipeline=args.pipeline,
        vertex_order=args.vertex_order,
        fused_history=args.fused_history,
        dat_fused=args.dat_fused,
    )
    sim.enable_graph()
    startup = time.perf_counter() - begin
    rest_volume = volumes(model.rest, motion["tet"])
    q = [sim.worlds[0].positions()]
    rows = []
    times = []
    step_times = []
    status = "complete"
    try:
        for frame in range(1, args.frames + 1):
            begin = time.perf_counter()
            goal = model.rest.copy()
            for side in (1, 2):
                goal[motion["group"] == side] += (
                    motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
                )
            for w in sim.worlds:
                w.set_targets(goal)
            for _ in range(args.substeps):
                for w in sim.worlds:
                    w.state("drive")
                step_times.append(sim.step()["complete_seconds"])
            times.append(time.perf_counter() - begin)
            row = metrics(sim.worlds[0], motion, rest_volume, frame)
            row["wall_ms"] = times[-1] * 1000
            rows.append(row)
            q.append(sim.worlds[0].positions())
            if row["max_root_error_m"] != 0:
                raise AssertionError("Root target mismatch")
            if row["max_abs_xy_m"] >= 10:
                raise AssertionError("Outside original finite ground bounds")
            if frame % 20 == 0 or frame == args.frames:
                print(json.dumps(row), flush=True)
    except Exception as e:
        status = repr(e)
        print(status, flush=True)
    seconds = times[1:]
    report = dict(
        status=status,
        frames_completed=len(rows),
        worlds=args.worlds,
        vertices=len(model.rest),
        dt=sim.dt,
        substeps=args.substeps,
        sweeps=args.sweeps,
        search_reuse=args.search_reuse,
        local_dat=args.local_dat,
        local_schedule=args.local_schedule,
        pipeline=args.pipeline,
        vertex_order=args.vertex_order,
        fused_history=args.fused_history,
        dat_fused=args.dat_fused,
        startup_seconds=startup,
        world_counts=[w.count.cpu().tolist() for w in sim.worlds],
        search_caches=[
            dict(
                control=b.search_cache.control.cpu().tolist(),
                capacity=b.search_cache.capacity,
            )
            for b in sim.runtime_batches
            if b.search_cache is not None
        ],
        frame_ms_p50=float(np.median(seconds) * 1000) if seconds else None,
        frame_ms_p95=float(np.percentile(seconds, 95) * 1000) if seconds else None,
        world_substeps_per_second=args.worlds
        * args.substeps
        * len(seconds)
        / sum(seconds)
        if seconds
        else None,
        complete_substep_ms_p50=float(np.median(step_times[args.substeps :]) * 1000)
        if len(step_times) > args.substeps
        else None,
        worst_min_tet_volume_ratio=min(
            (r["min_tet_volume_ratio"] for r in rows), default=None
        ),
        worst_contact_depth_mm=max(
            (r["max_contact_depth_mm"] for r in rows), default=None
        ),
        final=rows[-1] if rows else None,
        scope="Full evolving physics with BVH refit/query, history hash, all preparation, selected per-color solver and completion checks. Linearized and element_assembly freeze the material model within each sweep; other pipelines preserve native nonlinear material evaluation. Frame timing includes root target construction/upload/assignment. Diagnostics, saving and rendering excluded. Running/capture completion is not grasp success.",
    )
    if rows:
        report["world_position_difference_m"] = max(
            float(abs(w.positions() - sim.worlds[0].positions()).max())
            for w in sim.worlds
        )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    np.savez_compressed(
        args.output / "trajectory.npz",
        q=np.array(q),
        tri=model.data["tri_indices"],
        group=motion["group"],
        dt=1 / 120,
    )
    print(json.dumps(report, indent=2))
    if status != "complete":
        raise RuntimeError(status)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scene", type=Path, default=Path("data/original-grasp-v3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, default=204)
    p.add_argument("--sweeps", type=int, default=100)
    p.add_argument("--substeps", type=int, default=4)
    p.add_argument(
        "--search-reuse", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--local-dat", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cache-capacity", type=int, default=0)
    p.add_argument(
        "--pipeline",
        choices=(
            "compact2",
            "split",
            "offsets",
            "assembly",
            "bound",
            "serial",
            "contact_serial",
            "symmetric",
            "four",
            "four_symmetric",
            "deferred",
            "neighborhood",
            "deferred_neighborhood",
            "cooperative",
            "stream",
            "linearized",
            "element_assembly",
            "inplace",
            "inplace_split",
        ),
        default="compact2",
    )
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
        default="contiguous",
    )
    p.add_argument(
        "--fused-history", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--dat-fused", action="store_true")
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument(
        "--vertex-order", choices=("original", "color_spatial"), default="original"
    )
    run(p.parse_args())
