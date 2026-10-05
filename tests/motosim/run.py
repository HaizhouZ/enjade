# ruff: noqa: E402
"""Run migrated scenarios and save complete inputs, accepted trajectories and checks."""

import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/motosim", "tests/body"]
import argparse
import json
import hashlib
import numpy as np
from scenes import CASES, ASSETS, build, control
from vertex_lab.runtime import Simulation
from vertex_lab.retained_dat.relative_accept import IDENTITY as DAT_ACCEPTANCE_IDENTITY
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.body_model import rotation
from box_oracle import separating_gap


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("case", choices=CASES)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--cheap-trial", action="store_true")
    ap.add_argument("--outer", type=int, help="Override the recorded scene budget")
    ap.add_argument("--inner", type=int, help="Override the recorded scene budget")
    ap.add_argument("--cache-capacity", type=int, default=262144)
    ap.add_argument("--membrane-scale", type=float, default=1.0)
    ap.add_argument("--bending-scale", type=float, default=1.0)
    args = ap.parse_args()
    m, meta = build(args.case)
    scales = (args.membrane_scale, args.bending_scale)
    if not all(np.isfinite(x) and x > 0 for x in scales):
        ap.error("material multipliers must be positive and finite")
    if scales != (1.0, 1.0):
        if not m.soft_vertex_count:
            ap.error("cloth material multipliers require a cloth scene")
        meta["material_experiment"] = dict(
            membrane_scale=args.membrane_scale,
            bending_scale=args.bending_scale,
            baseline_E_Pa=meta["E_Pa"],
            baseline_bending_Nm=meta["bending_Nm"],
        )
        m.data["tri_materials"][:, :2] *= args.membrane_scale
        m.data["edge_bending_properties"][:, 0] *= args.bending_scale
        meta["E_Pa"] *= args.membrane_scale
        meta["bending_Nm"] *= args.bending_scale
        meta["differences"]["material"] += (
            f"; explicit experiment: membrane ×{args.membrane_scale:g}, "
            f"bending ×{args.bending_scale:g}; effective E and B recorded separately"
        )
        m.validate()
    args.outer = meta["outer"] if args.outer is None else args.outer
    args.inner = meta["inner"] if args.inner is None else args.inner
    steps = args.frames if args.frames is not None else meta["frames"]
    if min(steps, args.outer, args.inner, args.cache_capacity) < 1:
        ap.error("positive budgets required")
    args.output.mkdir(parents=True, exist_ok=False)
    m.save(args.output / "model.npz")
    meta.update(
        cache_capacity=args.cache_capacity,
        contact_capacity=m.contact.capacity,
        initial_contact_stiffness_N_m=m.contact.stiffness,
        contact_beta=m.contact.beta,
        contact_margin_m=m.contact.margin / m.units_per_meter,
        contact_radius_m=m.contact.radius / m.units_per_meter,
        implementation_sha256={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).with_name("scenes.py"),
                Path("src/vertex_lab/tile_math.py"),
                Path("src/vertex_lab/tile_local_pcg.py"),
            )
        },
        executed_steps=steps,
        cheap_trial=args.cheap_trial,
        dat_acceptance=DAT_ACCEPTANCE_IDENTITY,
        outer=args.outer,
        inner=args.inner,
        complete_duration=steps >= meta["frames"],
        provenance=json.loads((ASSETS / "provenance.json").read_text()),
        model_sha256=hashlib.sha256(
            (args.output / "model.npz").read_bytes()
        ).hexdigest(),
    )
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    sim = Simulation(
        [m],
        dt=meta["dt"],
        sweeps=args.outer,
        gravity=meta["gravity"],
        cache_capacity=args.cache_capacity,
    )
    install_dual_state_local_pcg(sim, args.inner, residual_forwarding=True)
    cheap = None
    if args.cheap_trial:
        from cheap_trial import install

        cheap = install(sim, args.outer)[0]
    sim.enable_graph()
    w = sim.worlds[0]
    q = [w.positions()]
    poses = [w.body_pose.cpu().numpy().copy()]
    rows = []
    controls = []
    for f in range(1, steps + 1):
        control(w, args.case, f * meta["dt"])
        try:
            sim.step()
        except RuntimeError as error:
            # Preserve only previously accepted frames, never the invalid step.
            np.savez_compressed(
                args.output / "trajectory.npz",
                q=q,
                pose=poses,
                control=controls,
                dt=meta["dt"],
            )
            result = dict(
                case=args.case,
                passed=False,
                error=str(error),
                failed_frame=f,
                checks=dict(full_duration=False),
                rows=rows,
            )
            (args.output / "report.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            raise
        p = w.body_pose.cpu().numpy().copy()
        xyz = w.positions()
        poses.append(p)
        q.append(xyz)
        snap = w.contact_snapshot()
        ids = snap["ids"][snap["keys"][:, 0] < 2]
        point = [b.points @ rotation(s[3:]).T + s[:3] for b, s in zip(m.bodies, p)]
        row = dict(
            frame=f,
            contacts=len(snap["ids"]),
            floor_min_m=float(xyz[:, 2].min()),
            joint_error_m=0.0,
        )
        dedup = sim.runtime_batches[0].nonlocal_step.retained_dat.response_dedup
        if dedup is not None:
            row["raw_physical_contacts"] = int(dedup.heads[0, w.n].item())
            row["unique_physical_contacts"] = len(ids)
        if len(point) > 1 and not m.joints:
            row["min_box_gap_m"] = min(
                separating_gap(
                    [point[i], point[j]], [rotation(p[i, 3:]), rotation(p[j, 3:])]
                )
                for i in range(len(p))
                for j in range(i)
            )
        if m.joints:
            row["joint_error_m"] = float(
                abs(w.joint_snapshot()["anchor_residual"]).max()
            )
            controls.append(w.joint_control.cpu().numpy().copy())
            row["cloth_center_z_m"] = float(xyz[: m.soft_vertex_count, 2].mean())
            row["cloth_min_z_m"] = float(xyz[: m.soft_vertex_count, 2].min())
            # Candidate identities alone do not certify load; save force response too.
            mask = snap["keys"][:, 0] < 2
            owners = m.data["vertex_body"][ids]
            loads = np.einsum("ij,ij->i", snap["lam"][mask], snap["normals"][mask])
            row["finger_contacts"] = [
                int(np.sum(np.any(owners == b, axis=1) & np.any(owners < 0, axis=1)))
                for b in (1, 2, 4, 5)
            ]
            row["finger_loaded_contacts"] = [
                int(
                    np.sum(
                        np.any(owners == b, axis=1)
                        & np.any(owners < 0, axis=1)
                        & (loads > 1e-8)
                    )
                )
                for b in (1, 2, 4, 5)
            ]
            row["finger_normal_load_N"] = [
                float(
                    loads[
                        np.any(owners == b, axis=1) & np.any(owners < 0, axis=1)
                    ].sum()
                )
                for b in (1, 2, 4, 5)
            ]
        if m.soft_vertex_count:
            row["cloth_center_z_m"] = float(xyz[: m.soft_vertex_count, 2].mean())
            row["cloth_min_z_m"] = float(xyz[: m.soft_vertex_count, 2].min())
            owners = m.data["vertex_body"][ids]
            row["cloth_body_contacts"] = [
                int(np.sum(np.any(owners == b, axis=1) & np.any(owners < 0, axis=1)))
                for b in range(len(m.bodies))
            ]
        if cheap is not None:
            row["trial_alpha"] = cheap.trace[0, :, 0].cpu().tolist()
            row["trial_anchor_max_m"] = float(
                (cheap.dual.trial - cheap.dual.anchor)[0, : m.soft_vertex_count]
                .norm(dim=1)
                .max()
                .item()
            )
        rows.append(row)
        if f % 30 == 0:
            print(row, flush=True)
    pose = np.array(poses)
    xyz = np.array(q)
    finite = bool(np.isfinite(xyz).all() and np.isfinite(pose).all())
    checks = dict(
        finite=finite,
        full_duration=meta["complete_duration"],
        formed_contact=max(r["contacts"] for r in rows) > 0,
    )
    if args.case == "box_stacking":
        checks.update(
            no_penetration=min(r["floor_min_m"] for r in rows) >= -2e-5
            and min(r["min_box_gap_m"] for r in rows) >= -2e-5,
            stack_height=bool(
                np.allclose(pose[-1, :, 2], [0.0105, 0.031, 0.0515], atol=0.003)
            ),
        )
    elif args.case == "free_flyer_drop":
        checks.update(
            no_penetration=min(r["floor_min_m"] for r in rows) >= -2e-5,
            landed=bool(abs(pose[-1, 0, 2] - 0.1002) < 0.01),
        )
    elif args.case == "two_robot_contact":
        checks.update(
            no_penetration=min(r["min_box_gap_m"] for r in rows) >= -2e-5,
            ordered=bool(pose[-1, 1, 0] > pose[-1, 0, 0] + 0.18),
        )
    elif args.case in ("cloth_sandwich", "cloth_ground_box"):
        checks.update(
            no_floor_penetration=min(r["floor_min_m"] for r in rows) >= -2e-5,
            cloth_body_contact=all(
                max(r["cloth_body_contacts"][b] for r in rows) > 0
                for b in range(len(m.bodies))
            ),
            retained_layer=bool(pose[-1, -1, 2] > rows[-1]["cloth_center_z_m"]),
        )
    else:
        checks.update(
            lifted=rows[-1]["cloth_center_z_m"] > 0.05,
            all_fingers_contact=all(rows[-1]["finger_loaded_contacts"]),
            joint_constraints=max(r["joint_error_m"] for r in rows) < 0.001,
        )
    result = dict(case=args.case, passed=all(checks.values()), checks=checks, rows=rows)
    np.savez_compressed(
        args.output / "trajectory.npz",
        q=xyz,
        pose=pose,
        control=controls,
        dt=meta["dt"],
    )
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "rows"}, flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
