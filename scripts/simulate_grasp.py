"""Continuous original soft-finger motion, with explicit full-step timing scope."""

import argparse
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade.api.model import Model
from enjade.core.layout.data import TransitionPhase
from enjade.api.simulation import Simulation, SimulationCfg


if TYPE_CHECKING:
    from enjade.execution.dual_state_step import DualStateSolve


def set_grasp_targets(sim, rest, motion, frame):
    goal = rest.copy()
    for side in (1, 2):
        goal[motion["group"] == side] += (
            motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
        )
    for world in sim.worlds:
        world.set_targets(goal)


@contextmanager
def trace_outer(solver: "DualStateSolve", observe: Callable[[str], None]) -> Iterator[None]:
    """Observe one world's eager solves without changing the captured graph."""
    prepare, finish = solver.prepare_outer, solver.finish_outer
    trial = solver.transitions[TransitionPhase.TRIAL]

    def prepared(first):
        prepare(first)
        observe("refresh")

    def accepted(accept=None):
        finish(accept)
        observe("anchor_accept")

    original = {k: vars(solver)[k] for k in ("prepare_outer", "finish_outer") if k in vars(solver)}
    solver.prepare_outer = prepared
    solver.finish_outer = accepted
    solver.transitions[TransitionPhase.TRIAL] = (*trial, lambda: observe("trial_step"))
    try:
        yield
    finally:
        solver.transitions[TransitionPhase.TRIAL] = trial
        for name in ("prepare_outer", "finish_outer"):
            if name in original:
                setattr(solver, name, original[name])
            else:
                delattr(solver, name)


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


def metrics(w, motion, rest_volume, frame, *, q=None):
    scale = w.model.units_per_meter
    if q is None:
        q = w.positions()
    group = motion["group"]
    contacts = w.contact_snapshot(forces_only=True)
    count = len(contacts["keys"])
    ids = contacts["ids"]
    weight, normal = contacts["weights"], contacts["normals"]
    groups = group[np.maximum(ids, 0)]
    cross = (ids.min(1) >= 0) & (groups.min(1) == 0) & (groups.max(1) > 0)
    ids, weight, normal, groups = (
        ids[cross],
        weight[cross],
        normal[cross],
        groups[cross],
    )
    lam = contacts["lam"][cross]
    fn = np.einsum("ij,ij->i", normal, lam) / scale
    cloth_weight = np.sum(weight * (groups == 0), axis=1)
    normal_force = normal * fn[:, None]
    friction_force = lam / scale - normal_force
    depth = w.model.contact.radius - np.einsum(
        "ij,ij->i", normal, (q[ids] * weight[:, :, None]).sum(1)
    )
    ratios = volumes(q, motion["tet"]) / rest_volume
    return dict(
        frame=frame,
        cloth_mean_z_mm=float(q[group == 0, 2].mean() * 1000 / scale),
        cloth_max_z_mm=float(q[group == 0, 2].max() * 1000 / scale),
        loaded_contacts=[
            int(np.sum((groups.max(1) == side) & (fn > 1e-8))) for side in (1, 2)
        ],
        normal_force_sum_N=[float(fn[groups.max(1) == side].sum()) for side in (1, 2)],
        cloth_contact_force_N=(cloth_weight[:, None] * lam / scale).sum(0).tolist(),
        cloth_contact_normal_force_N=(cloth_weight[:, None] * normal_force)
        .sum(0)
        .tolist(),
        cloth_contact_friction_force_N=(cloth_weight[:, None] * friction_force)
        .sum(0)
        .tolist(),
        max_contact_depth_mm=float(depth.max(initial=0) * 1000 / scale),
        min_tet_volume_ratio=float(ratios.min()),
        negative_tets=int(np.sum(ratios <= 0)),
        max_root_error_m=float(
            abs(
                q[motion["roots"]]
                - w.target.numpy()[motion["roots"]]
            ).max()
            / scale
        ),
        max_abs_xy_m=float(abs(q[:, :2]).max() / scale),
        candidates=int(w.count[0].item()),
        contacts=count,
    )


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    model = Model.load(args.scene / "model.npz")
    with np.load(args.scene / "motion.npz") as a:
        motion = {k: a[k].copy() for k in a.files}
    source_unit = model.length_unit
    source_scale = model.units_per_meter
    model = model.to_length_unit(args.length_unit)
    scale = model.units_per_meter
    motion["targets"] *= scale / source_scale
    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "motion.npz", **motion)
    if args.frames >= len(motion["targets"]):
        raise ValueError("Not enough recorded targets")
    begin = time.perf_counter()
    sim = Simulation(
        model, num_envs=args.worlds,
        cfg=SimulationCfg(dt=1 / 120, sweeps=args.sweeps),
        cache_capacity=args.cache_capacity,
    )
    sim.enable_graph()
    startup = time.perf_counter() - begin
    rest = model.rest.numpy()
    rest_volume = volumes(rest, motion["tet"])
    q = [sim.worlds[0].positions()]
    rows = []
    times = []
    step_times = []
    status = "complete"
    try:
        for frame in range(1, args.frames + 1):
            begin = time.perf_counter()
            set_grasp_targets(sim, rest, motion, frame)
            step_times.append(sim.step()["complete_seconds"])
            times.append(time.perf_counter() - begin)
            positions = sim.worlds[0].positions()
            row = metrics(sim.worlds[0], motion, rest_volume, frame, q=positions)
            row["wall_ms"] = times[-1] * 1000
            rows.append(row)
            q.append(positions)
            if not np.isfinite(row["max_root_error_m"]):
                raise AssertionError("Nonfinite root target error")
            if row["max_abs_xy_m"] >= 10:
                raise AssertionError("Outside original finite ground bounds")
            if frame % 20 == 0 or frame == args.frames:
                print(json.dumps(row), flush=True)
    except Exception as e:
        status = repr(e)
        print(status, flush=True)
        for index, solver in enumerate(sim.execution.solvers):
            search = solver.dat.search_data
            np.savez_compressed(
                args.output / f"dat-failure-{index}.npz",
                status=solver.integration.status.numpy(),
                control=search.control.numpy() if hasattr(search, "control") else np.empty(0, np.int32),
                q=solver.integration.positions.numpy(),
                frame=frame,
            )
    seconds = times[1:]
    report = dict(
        status=status,
        length_unit=model.length_unit,
        source_length_unit=source_unit,
        units_per_meter=scale,
        gravity=sim.gravity,
        frames_completed=len(rows),
        worlds=args.worlds,
        vertices=len(model.rest),
        dt=sim.dt,
        sweeps=args.sweeps,
        startup_seconds=startup,
        world_counts=[w.count.tolist() for w in sim.worlds],
        search_caches=[
            dict(
                control=search.control.tolist(),
                capacity=search.capacity,
            )
            for search in (solver.dat.search_data for solver in sim.execution.solvers)
            if hasattr(search, "control")
        ],
        frame_ms_p50=float(np.median(seconds) * 1000) if seconds else None,
        frame_ms_p95=float(np.percentile(seconds, 95) * 1000) if seconds else None,
        world_steps_per_second=args.worlds
        * len(seconds)
        / sum(seconds)
        if seconds
        else None,
        complete_step_ms_p50=float(np.median(step_times[1:]) * 1000)
        if len(step_times) > 1
        else None,
        worst_min_tet_volume_ratio=min(
            (r["min_tet_volume_ratio"] for r in rows), default=None
        ),
        worst_root_target_error_mm=max(
            (r["max_root_error_m"] * 1000 for r in rows), default=None
        ),
        worst_contact_depth_mm=max(
            (r["max_contact_depth_mm"] for r in rows), default=None
        ),
        final=rows[-1] if rows else None,
        scope="Full evolving physics with BVH refit/query, history hash, all preparation, dual-state PCG and completion checks. Frame timing includes root target construction/upload/assignment. Diagnostics, saving and rendering excluded. Running/capture completion is not grasp success.",
    )
    if rows:
        report["world_position_difference_m"] = max(
            float(abs(w.positions() - q[-1]).max() / scale)
            for w in sim.worlds
        )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    np.savez_compressed(
        args.output / "trajectory.npz",
        q=np.array(q),
        length_unit=np.array(model.length_unit),
        units_per_meter=np.array(scale),
        tri=model.data.tri_indices,
        group=motion["group"],
        dt=1 / 120,
    )
    print(json.dumps(report, indent=2))
    if status != "complete":
        raise RuntimeError(status)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--scene", type=Path, default=Path("data/original-grasp-v3"))
    p.add_argument("--length-unit", choices=("m", "cm"), default="cm")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, default=204)
    p.add_argument("--sweeps", type=int, default=100)
    p.add_argument("--cache-capacity", type=int, default=0)
    p.add_argument("--worlds", type=int, default=1)
    run(p.parse_args())
