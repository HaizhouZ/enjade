"""Find when enabling RF can still rescue a shared no-RF grasp trajectory.

Both CUDA graphs use the existing production solvers. Only the selected graph
changes; no material/contact/DAT code or iteration budget changes. Each branch
starts from a complete snapshot and is discarded before advancing the prefix.
"""
# ruff: noqa: E402

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests/grasp")]
from grasp_input import load_input, save_run_config
from simulate_grasp import metrics, volumes
from state_snapshot import snapshot, restore
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.local_residual_forwarding import install_local_residual_forwarding


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--switch-frames",
        type=int,
        nargs="+",
        default=[96, 104, 112, 116, 120, 124, 128, 132],
    )
    parser.add_argument("--probe-frames", type=int, nargs="*", default=[])
    args = parser.parse_args()
    model, motion, identity = load_input()
    run = argparse.Namespace(
        **identity["profile"]["run_defaults"], no_graph=False, audit_frame=None
    )
    run.residual_forwarding = False
    args.output.mkdir(parents=True, exist_ok=False)
    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "motion.npz", **motion)
    config = save_run_config(args.output, model, motion, identity, run)
    sim = Simulation(
        [model], dt=run.dt, sweeps=run.outer, cache_capacity=run.cache_capacity
    )
    install_dual_state_local_pcg(sim, run.inner, residual_forwarding=False)
    local = sim.runtime_batches[0].compact_local
    base = local.pcg
    kernels_off = {name: local.kernels[name] for name in base.material_configs}
    bindings_on = {name: dict(local.bindings[name]) for name in base.material_configs}
    dummy_rf = {
        name: local.values[name]
        for name in ("RFHistory", "RFImage", "RFSeed", "RFScalars")
    }
    bindings_off = {name: value | dummy_rf for name, value in bindings_on.items()}
    install_local_residual_forwarding(sim)
    rf = local.pcg
    kernels_on = {name: local.kernels[name] for name in base.material_configs}

    def select(on):
        local.pcg = rf if on else base
        local.kernels.update(kernels_on if on else kernels_off)
        local.bindings.update(bindings_on if on else bindings_off)

    initial = snapshot(sim)
    graphs = {}
    for on in (False, True):
        restore(sim, initial)
        select(on)
        sim.graph = None
        sim.enable_graph()
        graphs[on] = sim.graph
    restore(sim, initial)
    del initial
    world = sim.worlds[0]
    rest_volume = volumes(model.rest, motion["tet"])
    rest_m = model.rest / model.units_per_meter
    patch = (
        (motion["group"] == 0)
        & (abs(rest_m[:, 0] - 0.22) <= 0.01)
        & (abs(rest_m[:, 1] + 0.175) <= 0.01)
    )

    def contact_detail(prior):
        contacts = world.contact_snapshot()
        ids = contacts["ids"]
        group = motion["group"][world.storage_order]
        groups = group[np.maximum(ids, 0)]
        valid = (ids >= 0).all(1) & (groups.min(1) == 0) & (groups.max(1) > 0)
        normal = contacts["normals"]
        force = contacts["lam"] / model.units_per_meter
        fn = np.sum(force * normal, axis=1)
        ft = np.linalg.norm(force - fn[:, None] * normal, axis=1)
        current = world.positions()[world.storage_order] / model.units_per_meter
        delta = current - prior[world.storage_order] / model.units_per_meter
        relative = np.sum(
            contacts["weights"][:, :, None] * delta[np.maximum(ids, 0)], axis=1
        )
        slip = relative - normal * np.sum(relative * normal, axis=1)[:, None]
        slip_mm = np.linalg.norm(slip, axis=1) * 1000
        result = []
        for side in (1, 2):
            mask = valid & (groups.max(1) == side) & (fn > 1e-8)
            total = float(fn[mask].sum())
            use = ft[mask] / (model.contact.friction * fn[mask])
            result.append(
                dict(
                    fn_N=total,
                    fn_weighted_friction_utilization=float(
                        np.sum(ft[mask]) / (model.contact.friction * total)
                    )
                    if total
                    else None,
                    saturated_fn_fraction=float(
                        np.sum(fn[mask] * (use >= 0.95)) / total
                    )
                    if total
                    else None,
                    fn_weighted_relative_slip_mm=float(
                        np.sum(fn[mask] * slip_mm[mask]) / total
                    )
                    if total
                    else None,
                    relative_slip_p95_mm=float(np.quantile(slip_mm[mask], 0.95))
                    if total
                    else None,
                )
            )
        return result

    def step(frame, on):
        select(on)
        sim.graph = graphs[on]
        target = model.rest.copy()
        for side in (1, 2):
            target[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        world.set_targets(target)
        prior = world.positions()
        sim.step()
        row = metrics(world, motion, rest_volume, frame)
        row["contact_detail"] = contact_detail(prior)
        row["patch_height_mm"] = float(
            np.median(world.positions()[patch, 2]) * 1000 / model.units_per_meter
        )
        return row

    def summary(rows):
        hold = [r for r in rows if r["frame"] >= 156]
        first_loss = next(
            (
                r["frame"]
                for r in rows
                if r["frame"] >= 108 and not all(r["loaded_contacts"])
            ),
            None,
        )
        height = min((r["patch_height_mm"] for r in hold), default=None)
        bilateral = sum(all(r["loaded_contacts"]) for r in hold)
        inverted = max(r["negative_tets"] for r in rows)
        root = max(r["max_root_error_m"] for r in rows)
        return dict(
            min_hold_patch_height_mm=height,
            bilateral_hold_frames=bilateral,
            max_inverted_tets=inverted,
            max_root_error_m=root,
            first_contact_loss_frame=first_loss,
            held=height is not None and height >= 50 and bilateral == 49,
            physical_gate_passed=height is not None
            and height >= 50
            and bilateral == 49
            and inverted == 0
            and root <= 1e-5,
        )

    def probe(frame, on):
        """One discarded eager frame, with assembly/PCG/AL/DAT stages observed."""
        select(on)
        solver = local.pcg
        owner = sim.runtime_batches[0].nonlocal_step
        old_initialize, old_advance, old_state = (
            solver.initialize,
            owner.advance_anchor,
            owner.state,
        )
        group = motion["group"][world.storage_order]
        output, before, after, states = [], {}, {}, []
        scale = model.units_per_meter
        inverse = None
        prior = world.positions()

        def state(mode):
            def geometry():
                order = torch.as_tensor(world.public_order, device="cuda")
                trial = owner.trial[0, order].cpu().numpy()
                anchor_q = owner.anchor[0, order].cpu().numpy()
                tj, aj = (
                    volumes(trial, motion["tet"]) / rest_volume,
                    volumes(anchor_q, motion["tet"]) / rest_volume,
                )
                return dict(
                    trial_min_J=float(tj.min()),
                    anchor_min_J=float(aj.min()),
                    trial_inverted=int((tj <= 0).sum()),
                    anchor_inverted=int((aj <= 0).sum()),
                    max_gap_mm=float(
                        np.linalg.norm(trial - anchor_q, axis=1).max() * 1000 / scale
                    ),
                )

            if mode == "anchor_bind" and not states:
                states.append(
                    dict(stage="predicted_trial_before_DAT", outer=0, **geometry())
                )
            old_state(mode)
            if mode in ("anchor_accept", "trial_step", "commit"):
                states.append(
                    dict(stage=mode, completed_outers=len(output), **geometry())
                )

        def residual():
            r = base.residual[:, :, 0].cpu().numpy().astype(np.float64)
            z = np.einsum("nij,nj->ni", inverse, r)
            return dict(
                l2_N=float(np.linalg.norm(r) / scale),
                r_M_r_J=float(np.sum(r * z) / scale**2),
                cloth_l2_N=float(np.linalg.norm(r[group == 0]) / scale),
                fingers_l2_N=float(np.linalg.norm(r[group > 0]) / scale),
                cloth_z_l2_N=float(np.linalg.norm(r[group == 0, 2]) / scale),
            )

        def initialize(*values):
            nonlocal inverse, before
            old_initialize(*values)
            packed = base.inverse[:, :, 0].cpu().numpy().astype(np.float64)
            inverse = packed[:, np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])]
            before = residual()

        class ObservedLocal:
            def __getattr__(self, key):
                return getattr(solver, key)

            def __call__(self, *values):
                nonlocal after
                solver(*values)
                after = residual()

        def anchor(*values, **options):
            old_advance(*values, **options)
            if not options.get("first", False):
                row = metrics(world, motion, rest_volume, frame)
                row["contact_detail"] = contact_detail(prior)
                row.update(outer=len(output) + 1, assembled=before, solved=after)
                trial = (
                    owner.trial[0, torch.as_tensor(world.public_order, device="cuda")]
                    .cpu()
                    .numpy()
                )
                row["trial_negative_tets"] = int(
                    (volumes(trial, motion["tet"]) / rest_volume <= 0).sum()
                )
                output.append(row)

        solver.initialize, owner.advance_anchor, owner.state = initialize, anchor, state
        local.pcg = ObservedLocal()
        sim.graph = None
        try:
            target = model.rest.copy()
            for side in (1, 2):
                target[motion["group"] == side] += (
                    motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
                )
            world.set_targets(target)
            sim.step()
            status = "complete"
        except RuntimeError as exc:
            status = str(exc)
        finally:
            solver.initialize, owner.advance_anchor, owner.state = (
                old_initialize,
                old_advance,
                old_state,
            )
            local.pcg = solver
        (args.output / f"probe-{frame:03d}-{'on' if on else 'off'}.json").write_text(
            json.dumps(
                dict(frame=frame, rf=on, status=status, rows=output, states=states),
                indent=2,
            )
            + "\n"
        )

    rows, branches = [], []
    for frame in range(1, run.frames + 1):
        if frame in args.probe_frames:
            saved, entry_time = snapshot(sim), sim.time
            for on in (False, True):
                probe(frame, on)
                restore(sim, saved)
                sim.time = entry_time
            del saved
        if frame in args.switch_frames:
            saved, entry_time = snapshot(sim), sim.time
            branch_rows = list(rows)
            status = "complete"
            try:
                for future in range(frame, run.frames + 1):
                    branch_rows.append(step(future, True))
            except RuntimeError as exc:
                status = f"frame {future}: {exc}"
            result = dict(
                switch_frame=frame,
                status=status,
                **summary(branch_rows),
                rows=branch_rows,
            )
            (args.output / f"switch-{frame:03d}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            branches.append({k: v for k, v in result.items() if k != "rows"})
            restore(sim, saved)
            # Exact physical prefix restoration, including contacts and history.
            assert all(
                torch.equal(
                    t.contiguous().reshape(-1).view(torch.uint8),
                    old.contiguous().reshape(-1).view(torch.uint8),
                )
                for t, old in saved
            )
            sim.time = entry_time
            del saved
            print(json.dumps(branches[-1]), flush=True)
        try:
            rows.append(step(frame, False))
        except RuntimeError as exc:
            print("PREFIX_FAILURE", frame, str(exc), flush=True)
            break
        (args.output / "prefix.json").write_text(json.dumps(rows) + "\n")
        if frame % 20 == 0:
            print(
                json.dumps(dict(prefix=frame, normal=rows[-1]["normal_force_sum_N"])),
                flush=True,
            )
    report = dict(
        profile_id=identity["profile_id"],
        model_physics_sha256=config["effective"]["model_physics_sha256"],
        baseline=summary(rows),
        branches=branches,
        rows=rows,
        caveats=[
            "Same complete prefix state at each switch; RF resets each physical frame",
            "Branches use independent suffixes and may amplify floating-point/contact-order differences",
            "Switch time boundary is trajectory-specific, not a universal force threshold",
            "No GPU timing measured",
        ],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE", json.dumps(report["baseline"]), flush=True)


if __name__ == "__main__":
    main()
