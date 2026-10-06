"""Nsight-only full-trajectory cost evidence; physics and budgets come from scenes.

Use --cuda-graph-trace=graph and --capture-range=cudaProfilerApi. Compilation,
warmup, controls and trajectory export are outside each measured step. A source
root permits repeatable baseline comparisons without altering the working tree.
"""

import argparse
import json
import hashlib
from pathlib import Path
import sys

p = argparse.ArgumentParser(__doc__)
p.add_argument("case")
p.add_argument("--source", type=Path, default=Path("src"))
p.add_argument("--output", type=Path, required=True)
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--frames", type=int)
p.add_argument("--outer", type=int, help="Experiment only: override scene outer budget")
p.add_argument("--inner", type=int, help="Experiment only: override scene PCG budget")
p.add_argument("--warmup", type=int, default=12)
p.add_argument("--node-frame", type=int, default=0)
p.add_argument("--resident", action="store_true")
p.add_argument("--resident-refresh", action="store_true")
p.add_argument("--batch-concurrency", type=int, default=1)
p.add_argument("--cache-capacity", type=int)
p.add_argument("--world-force-scale", type=float, default=0.0)
p.add_argument("--force-axis", type=int, choices=(0, 1, 2), default=0)
a = p.parse_args()
sys.path[:0] = [str(a.source.resolve()), "tests/motosim", "tests/grasp", "scripts"]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from vertex_lab.runtime import Simulation  # noqa: E402
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg  # noqa: E402
from scenes import build, control, CASES  # noqa: E402
from state_snapshot import snapshot, restore  # noqa: E402
from audit import geometry_checks  # noqa: E402

if a.case == "grasp":
    from grasp_input import load_input

    model, motion, identity = load_input()
    meta = identity["profile"]["run_defaults"] | dict(gravity=(0, 0, -9.81))
else:
    if a.case not in CASES:
        p.error("unknown scenario")
    model, meta = build(a.case)

scene_budget = {key: meta[key] for key in ("outer", "inner")}
for key in ("outer", "inner"):
    value = getattr(a, key)
    if value is not None:
        if value < 1:
            p.error(f"--{key} must be positive")
        meta[key] = value

sim = Simulation(
    [model.clone() for _ in range(a.worlds)],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=a.cache_capacity or meta.get("cache_capacity", 262144),
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
if a.resident:
    from vertex_lab.compact_local_resident import ResidentLocal

    for batch in sim.runtime_batches:
        rf = batch.compact_local.pcg
        resident = ResidentLocal(rf)
        if not resident.eligible:
            raise RuntimeError(
                f"Resident resources exceed device: {resident.resources}"
            )
        rf.solve = resident
if a.resident_refresh:
    from vertex_lab.contact_refresh_resident import ResidentContactRefresh

    for batch in sim.runtime_batches:
        if not batch.nonlocal_step.mesh_contacts:
            continue  # Statically empty mesh graph has no refresh to replace.
        refresh = ResidentContactRefresh(batch.nonlocal_step)
        assert refresh.eligible
        batch.nonlocal_step.contact_refresh = refresh
if a.batch_concurrency > 1:
    from vertex_lab.batch_execution import install_concurrent_batches

    install_concurrent_batches(sim, a.batch_concurrency)
sim.enable_graph()
frames = a.frames or meta["frames"]
source_hashes = {
    str(p.relative_to(a.source)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (a.source / "vertex_lab").rglob("*.py")
}
error = None
accepted = 0
a.output.mkdir(parents=True, exist_ok=True)


def set_control(frame):
    for w in sim.worlds:
        if a.case == "grasp":
            goal = model.rest.copy()
            for side in (1, 2):
                goal[motion["group"] == side] += (
                    motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
                )
            w.set_targets(goal)
        else:
            control(w, a.case, frame * meta["dt"])


if a.warmup:
    saved = snapshot(sim)
    for _ in range(a.warmup):
        set_control(1)
        sim.step()
    restore(sim, saved)
    del saved
if a.world_force_scale:
    for wi, world in enumerate(sim.worlds):
        world.body_force[0, a.force_axis] = a.world_force_scale * (wi + 1)
q = [sim.worlds[0].positions()]
pose = [sim.worlds[0].body_pose.cpu().numpy().copy()] if model.bodies else []
if not a.node_frame:
    torch.cuda.cudart().cudaProfilerStart()
for frame in range(1, frames + 1):
    set_control(frame)
    if a.node_frame == frame:
        # One identical eager execution supplies launch ownership; repeat the
        # captured graph from the same resident snapshot for node attribution.
        saved = snapshot(sim)
        graph = sim.graph
        sim.graph = None
        sim.step()
        restore(sim, saved)
        sim.time = (frame - 1) * meta["dt"]
        torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range("measure/eager"):
            sim.step()
        ref = sim.worlds[0].positions()
        sim.graph = graph
        for repeat in range(6):
            restore(sim, saved)
            sim.time = (frame - 1) * meta["dt"]
            with torch.cuda.nvtx.range(f"measure/graph_{repeat}"):
                sim.step()
            np.testing.assert_array_equal(sim.worlds[0].positions(), ref)
        torch.cuda.cudart().cudaProfilerStop()
        break
    try:
        with torch.cuda.nvtx.range(f"frame/{frame:03d}"):
            sim.step()
    except RuntimeError as failure:
        error = str(failure)
        break
    accepted = frame
    q.append(sim.worlds[0].positions())
    if model.bodies:
        pose.append(sim.worlds[0].body_pose.cpu().numpy().copy())
if not a.node_frame:
    torch.cuda.cudart().cudaProfilerStop()
np.savez_compressed(
    a.output / "trajectory.npz",
    q=q,
    pose=pose,
    final_q=np.asarray([w.positions() for w in sim.worlds]),
    final_pose=np.asarray([w.body_pose.cpu().numpy() for w in sim.worlds])
    if model.bodies
    else [],
)
geometry, checks = geometry_checks(model, np.asarray(q), np.asarray(pose), a.case)
result = dict(
    case=a.case,
    source=str(a.source.resolve()),
    worlds=a.worlds,
    soft_vertices=model.soft_vertex_count,
    geometry_vertices=len(model.rest),
    bodies=len(model.bodies),
    joints=len(model.joints),
    outer=meta["outer"],
    inner=meta["inner"],
    scene_budget=scene_budget,
    dt=meta["dt"],
    cache_capacity=a.cache_capacity or meta.get("cache_capacity", 262144),
    batch_concurrency=a.batch_concurrency,
    world_force_scale=a.world_force_scale,
    force_axis=a.force_axis,
    memory_allocated_bytes=torch.cuda.memory_allocated(),
    memory_peak_bytes=torch.cuda.max_memory_allocated(),
    frames=frame,
    node_frame=a.node_frame,
    resident_local_requested=a.resident,
    resident_refresh_requested=a.resident_refresh,
    warmup_replays=a.warmup,
    accepted_frames=accepted,
    error=error,
    source_hashes=source_hashes,
    execution_plans=[
        dict(
            mesh_contacts=getattr(b.nonlocal_step, "mesh_contacts", True),
            resident_refresh=getattr(b.nonlocal_step, "contact_refresh", None)
            is not None,
            joined_publication=bool(getattr(b.nonlocal_step, "transitions", {})),
            joined_outer_finish=getattr(b.nonlocal_step, "outer_finish", None)
            is not None,
            joined_dat_prepare=getattr(
                b.nonlocal_step.retained_dat.relative_accept, "prepare", None
            )
            is not None,
        )
        for b in sim.runtime_batches
    ],
    finite=all(bool(torch.isfinite(w.args[2]).all()) for w in sim.worlds),
    counts=[w.count.cpu().tolist() for w in sim.worlds],
    geometry=geometry,
    geometry_checks=checks,
    layouts=[
        {
            name: {
                k: config[k]
                for k in (
                    "centers",
                    "worlds",
                    "steps",
                    "blocks",
                    "material_kinds",
                    "contact_parts",
                )
            }
            | b.compact_local.pcg.base.action_layouts[name]
            for name, config in b.compact_local.pcg.base.material_configs.items()
        }
        for b in sim.runtime_batches
    ]
    if hasattr(sim.runtime_batches[0].compact_local.pcg.base, "action_layouts")
    else None,
    note="Timing is in the Nsight report; export and controls are outside frame ranges.",
)
(a.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
print({k: v for k, v in result.items() if k != "source_hashes"}, flush=True)
