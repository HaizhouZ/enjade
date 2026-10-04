# ruff: noqa: E402
"""Frozen-state force decomposition of the closing arch, with bitwise replay checks."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path[:0] = ["src", "scripts", "tests/motosim"]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frames", type=int, nargs="+", default=[50, 60, 64, 70, 80])
    ap.add_argument(
        "--snapshot", type=Path, help="Archived solver package; uses its original DAT"
    )
    a = ap.parse_args()
    if a.snapshot:
        sys.path.insert(0, str(a.snapshot.resolve()))
    else:
        from moving_plane_dat import install

        install()
    from vertex_lab.model import Model
    from vertex_lab.runtime import Simulation
    from vertex_lab.fields import Field
    from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
    from probe_dual_impact import cpu, contacts
    from analyze_grasp_oscillation import region

    m = Model.load(a.directory / "model.npz")
    meta = json.loads((a.directory / "report.json").read_text())
    motion = np.load(a.directory / "motion.npz")
    reference = np.load(a.directory / "trajectory.npz")
    sim = Simulation(
        [m], dt=meta["dt"], sweeps=meta["outer"], cache_capacity=meta["cache_capacity"]
    )
    install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=meta["rf"])
    sim.enable_graph()
    graph = sim.graph
    b, w = sim.runtime_batches[0], sim.worlds[0]
    dual, local = b.nonlocal_step, b.compact_local
    pcg, v, layout = local.pcg, local.values, local.layout
    v.setdefault("ContactCounts", b.storage["count"])
    groups = motion["group"][w.storage_order]
    rest = m.rest[w.storage_order] / m.units_per_meter
    roi = (groups == 0) & region(rest)
    mass = m.data["particle_mass"][w.storage_order].astype(float)
    units = m.units_per_meter
    orig_init, orig_state = pcg.initialize, dual.state
    rows, arrays = (
        [],
        dict(rest=rest, group=groups, public_ids=w.storage_order, roi=roi),
    )
    frame, outer = 0, 0
    entry = None
    component_action = {}

    def stats(f):
        return dict(
            l2_N=float(np.linalg.norm(f)),
            net_N=f.sum(0).tolist(),
            max_N=float(np.linalg.norm(f, axis=1).max(initial=0)),
        )

    def get_rhs():
        return cpu(pcg.residual)[:, :, 0].astype(float) / units

    def plane_force(q):
        result = np.zeros_like(q)
        table = cpu(v["PlaneTable"])[0].astype(float)
        state = cpu(v["PlaneState"])[:, :, :, 0].astype(float)
        active = cpu(v["PlaneActive"])[:, :, 0] != 0
        initial = cpu(v["PlaneDepth"])[:, :, 0].astype(float)
        f = cpu(b.args[1]).reshape(-1)
        old = f[layout[Field.old_q] : layout[Field.old_q] + 3 * w.n].reshape(-1, 3)
        for j, t in enumerate(table):
            normal, lam, k = t[:3], state[j, :, :3], state[j, :, 3]
            depth = t[3] - q @ normal
            eff = np.where(depth < 0, depth, depth - t[10] * initial[j])
            ln = lam @ normal
            fn = np.maximum(0, ln + k * eff) * active[j]
            slip = q - old
            ns = slip @ normal
            tang = (
                lam - ln[:, None] * normal - k[:, None] * (slip - ns[:, None] * normal)
            )
            tang *= np.minimum(
                1, t[8] * fn / np.maximum(np.linalg.norm(tang, axis=1), 1e-30)
            )[:, None]
            result += (
                fn[:, None] * normal
                + tang
                - (t[9] * np.minimum(ns, 0) * (fn > 0))[:, None] * normal
            )
        return result / units

    def initialize(*args):
        nonlocal outer, entry
        orig_init(*args)
        outer += 1
        entry = dict(frame=frame, outer=outer)
        rows.append(entry)
        rhs = get_rhs()
        q_now = cpu(dual.trial)[0].astype(float)
        ground_now = plane_force(q_now)
        entry["ground_roi"] = stats(ground_now[roi])
        entry["ground_loaded_roi"] = int((ground_now[roi, 2] > 0).sum())
        if outer > meta["outer"] - 8:
            trace_prefix = f"f{frame}_o{outer}_"
            arrays[trace_prefix + "plane_state"] = cpu(v["PlaneState"])[:, :, :, 0]
            arrays[trace_prefix + "plane_depth"] = cpu(v["PlaneDepth"])[:, :, 0]
            arrays[trace_prefix + "plane_table"] = cpu(v["PlaneTable"])[0]
            arrays[trace_prefix + "plane_active"] = cpu(v["PlaneActive"])[:, :, 0]
            arrays[trace_prefix + "ground"] = ground_now
            arrays[trace_prefix + "trial"] = q_now / units
        entry["rhs_roi"] = stats(rhs[roi])
        entry["rhs_cloth"] = stats(rhs[groups == 0])
        if outer not in (1, meta["outer"] // 2, meta["outer"]):
            return
        prefix = f"f{frame}_o{outer}_"
        parts = {}
        for name, label in [("Mat0", "membrane"), ("Mat1", "bending")]:
            saved = v[name].clone()
            try:
                v[name].zero_()
                orig_init(*args)
                parts[label] = rhs - get_rhs()
            finally:
                v[name].copy_(saved)
        orig_init(*args)
        np.testing.assert_array_equal(get_rhs(), rhs)
        q = cpu(dual.trial)[0].astype(float)
        f = cpu(b.args[1]).reshape(-1)
        target = f[layout[Field.inertia] : layout[Field.inertia] + 3 * w.n].reshape(
            -1, 3
        )
        parts["inertia"] = mass[:, None] * (target - q) / meta["dt"] ** 2 / units
        parts["ground"] = plane_force(q)
        pack = contacts(v, b.contact_slots)
        slots = v["SlotRows"][0, : len(pack["ids"])].long()
        actual = cpu(v["ContactResponse"][0, :3, slots]).T.astype(float) / units
        parts["mesh"] = np.zeros_like(q)
        for j in range(4):
            ids = pack["ids"][:, j]
            valid = ids >= 0
            np.add.at(
                parts["mesh"],
                ids[valid],
                pack["weights"][valid, j, None] * actual[valid],
            )
        parts["unassigned"] = rhs - sum(parts.values())
        # Cloth has no tets; its unassigned term tests the decomposition, including unit/order correctness.
        entry["parts_roi"] = {k: stats(x[roi]) for k, x in parts.items()}
        entry["parts_cloth"] = {k: stats(x[groups == 0]) for k, x in parts.items()}
        entry["plane_eta"] = cpu(v["PlaneTable"])[0, :, 9].tolist()
        arrays.update(
            {
                prefix + k: x
                for k, x in dict(
                    rhs=rhs,
                    trial=q / units,
                    anchor=cpu(dual.anchor)[0] / units,
                    **parts,
                ).items()
            }
        )

    def state(mode):
        if mode == "trial_step" and outer == meta["outer"]:
            tensors = {
                (t.data_ptr(), t.numel()): t
                for t in [*v.values(), pcg.products, pcg.scalars]
                if isinstance(t, torch.Tensor)
            }
            saved = [(t, t.clone()) for t in tensors.values()]
            try:
                pcg.direction.copy_(pcg.displacement)
                pcg.base.matrix_action()
                full_action = cpu(pcg.action)[:, :, 0].astype(float) / units
                component_action.clear()
                for name, label in [("Mat0", "membrane"), ("Mat1", "bending")]:
                    table = v[name].clone()
                    try:
                        v[name].zero_()
                        pcg.base.matrix_action()
                        component_action[label] = (
                            full_action - cpu(pcg.action)[:, :, 0].astype(float) / units
                        )
                    finally:
                        v[name].copy_(table)
                component_action["inertia"] = (
                    mass[:, None]
                    * cpu(pcg.displacement)[:, :, 0]
                    / meta["dt"] ** 2
                    / units
                )
                component_action["contact"] = full_action - sum(
                    component_action.values()
                )
                component_action["total"] = full_action
            finally:
                for t, x in saved:
                    t.copy_(x)
        if mode == "trial_step":
            entry["linear_residual_roi"] = stats(get_rhs()[roi])
            entry["linear_residual_cloth"] = stats(get_rhs()[groups == 0])
        orig_state(mode)
        if mode == "trial_step" and outer in (1, meta["outer"] // 2, meta["outer"]):
            # Fresh nonlinear gradient before AL or geometry updates. Restore all assembly workspaces.
            tensors = {
                (t.data_ptr(), t.numel()): t
                for t in v.values()
                if isinstance(t, torch.Tensor)
            }
            saved = [(t, t.clone()) for t in tensors.values()]
            try:
                orig_init(*b.args, 0)
                entry["nonlinear_after_step_roi"] = stats(get_rhs()[roi])
                entry["nonlinear_after_step_cloth"] = stats(get_rhs()[groups == 0])
                if outer == meta["outer"]:
                    after_rhs = get_rhs()
                    prefix = f"f{frame}_o{outer}_"
                    after_parts = {}
                    for name, label in [("Mat0", "membrane"), ("Mat1", "bending")]:
                        table = v[name].clone()
                        try:
                            v[name].zero_()
                            orig_init(*b.args, 0)
                            after_parts[label] = after_rhs - get_rhs()
                        finally:
                            v[name].copy_(table)
                    q = cpu(dual.trial)[0].astype(float)
                    f = cpu(b.args[1]).reshape(-1)
                    target = f[
                        layout[Field.inertia] : layout[Field.inertia] + 3 * w.n
                    ].reshape(-1, 3)
                    after_parts["inertia"] = (
                        mass[:, None] * (target - q) / meta["dt"] ** 2 / units
                    )
                    after_parts["contact"] = after_rhs - sum(after_parts.values())
                    before_parts = {
                        k: arrays[prefix + k]
                        for k in ("membrane", "bending", "inertia")
                    }
                    before_parts["contact"] = arrays[prefix + "rhs"] - sum(
                        before_parts.values()
                    )
                    mismatch = {
                        k: after_parts[k] - before_parts[k] + component_action[k]
                        for k in before_parts
                    }
                    entry["model_mismatch_roi"] = {
                        k: stats(x[roi]) for k, x in mismatch.items()
                    }
                    entry["model_mismatch_cloth"] = {
                        k: stats(x[groups == 0]) for k, x in mismatch.items()
                    }
                    entry["explicit_linear_residual_roi"] = stats(
                        (arrays[prefix + "rhs"] - component_action["total"])[roi]
                    )
                    for k, x in mismatch.items():
                        arrays[prefix + "mismatch_" + k] = x
            finally:
                for t, x in saved:
                    t.copy_(x)
        if mode == "anchor_accept" and entry is not None:
            gap = (
                np.linalg.norm(cpu(dual.trial)[0] - cpu(dual.anchor)[0], axis=1)
                * 1000
                / units
            )
            entry["roi_gap_mm"] = float(gap[roi].max())
            entry["cloth_gap_mm"] = float(gap[groups == 0].max())

    pcg.initialize, dual.state = initialize, state
    for frame in range(1, max(a.frames) + 1):
        outer, entry = 0, None
        sim.graph = None if frame in a.frames else graph
        target = m.rest.copy()
        for side in (1, 2):
            target[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        w.set_targets(target)
        sim.step()
        np.testing.assert_array_equal(w.positions(), reference["q"][frame])
        np.testing.assert_array_equal(
            cpu(dual.trial)[0, w.public_order], reference["trial"][frame]
        )
        if frame in a.frames:
            print(frame, "bitwise replay", rows[-1], flush=True)
    (a.directory / "closing-forces.json").write_text(
        json.dumps(
            dict(
                bitwise_replay=True,
                frames=a.frames,
                roi_vertices=int(roi.sum()),
                scope="Frozen trial forces, recurrence residual and fresh nonlinear residual before AL; cm converted to N; ROI not a full mechanical subsystem",
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    np.savez_compressed(a.directory / "closing-forces.npz", **arrays)


if __name__ == "__main__":
    main()
