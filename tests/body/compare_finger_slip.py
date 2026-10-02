# ruff: noqa: E402
"""Controlled soft-finger input comparisons; production physics is unchanged."""

import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "scripts"]
import numpy as np
from grasp_input import load_input, save_run_config, sha256
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg


def contact_data(world, group):
    c = world.contact_snapshot()
    ids = c["ids"]
    groups = group[np.maximum(ids, 0)]
    select = (c["keys"][:, 0] < 2) & (groups.min(1) == 0) & (groups.max(1) > 0)
    return {k: c[k][select] for k in ("ids", "weights", "normals", "lam", "stiffness")}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stiffness", type=float, required=True)
    ap.add_argument("--wide", action="store_true")
    a = ap.parse_args()
    model, motion, identity = load_input()
    model.contact.stiffness = a.stiffness
    if a.wide:
        rigid = np.load("results/multi-rigid-body-design/cloth-grasp-gap100/motion.npz")
        motion["targets"] = (
            motion["targets"][:1] + rigid["body_targets"] - rigid["body_targets"][:1]
        )
    model.name = f"soft-finger-slip-{'wide' if a.wide else 'original'}-k{a.stiffness:g}"
    identity.update(
        profile_id=model.name,
        diagnostic_changes=dict(stiffness=a.stiffness, wide_closure=a.wide),
        scenario_script_sha256=sha256(__file__),
    )
    a.worlds, a.outer, a.inner, a.frames = 1, 20, 5, 204
    a.residual_forwarding, a.dt, a.cache_capacity = True, 1 / 120, 1048576
    a.no_graph, a.audit_frame = False, None
    a.output.mkdir(parents=True, exist_ok=False)
    model.save(a.output / "model.npz")
    np.savez_compressed(a.output / "motion.npz", **motion)
    save_run_config(a.output, model, motion, identity, a)
    sim = Simulation([model], dt=a.dt, sweeps=a.outer, cache_capacity=a.cache_capacity)
    install_dual_state_local_pcg(sim, a.inner, residual_forwarding=True)
    sim.enable_graph()
    world = sim.worlds[0]
    q, exports, rows = [world.positions()], {}, []
    group = motion["group"]
    patch = (
        (group == 0)
        & (abs(model.rest[:, 0] - 22) <= 1)
        & (abs(model.rest[:, 1] + 17.5) <= 1)
    )
    for frame in range(1, 205):
        target = model.rest.copy()
        for side in (1, 2):
            target[group == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        world.set_targets(target)
        sim.step()
        q.append(world.positions())
        c = contact_data(world, group)
        fn = np.sum(c["lam"] * c["normals"], axis=1) / model.units_per_meter
        sides = group[c["ids"]].max(1)
        row = dict(
            frame=frame,
            patch_height_mm=float(np.median(q[-1][patch, 2]) * 10),
            loaded_contacts=[
                int(np.sum((sides == side) & (fn > 1e-6))) for side in (1, 2)
            ],
            normal_sum_N=[float(fn[sides == side].sum()) for side in (1, 2)],
        )
        rows.append(row)
        if frame in (64, 108, 120, 132, 144, 156, 180, 204):
            for name, value in c.items():
                exports[f"{name}_{frame}"] = value
            print(json.dumps(row), flush=True)
    np.savez_compressed(a.output / "trajectory.npz", q=q, dt=a.dt)
    np.savez_compressed(a.output / "contacts.npz", **exports)
    (a.output / "report.json").write_text(
        json.dumps(
            dict(
                status="complete",
                rows=rows,
                run_config_sha256=sha256(a.output / "run-config.json"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
