# ruff: noqa: E402
"""Read-only impact trace plus restored single-outer AL/RF counterfactuals."""

import sys

sys.path[:0] = ["src", "tests/motosim", "tests/grasp"]
import argparse
import json
from pathlib import Path
import numpy as np
from state_snapshot import snapshot
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg


def cpu(x):
    return x.detach().cpu().numpy().copy()


def vector_stats(x):
    return dict(
        l2=float(np.linalg.norm(x)),
        net=x.sum(0).tolist(),
        max_vertex=float(np.linalg.norm(x, axis=1).max()),
    )


def contacts(v, slots):
    count = int(v["ContactCounts"][0, 1].item())
    ids = v["SlotRows"][0, :count].long()
    result = {
        name: cpu(value[0, :, ids]).T.astype(
            float if name not in ("ids", "keys") else int
        )
        for name, value in [
            ("ids", v["SlotIds"]),
            ("keys", slots.tensors["keys"]),
            ("weights", v["SlotWeights"]),
            ("data", v["ContactData"]),
            ("state", v["SlotState"]),
        ]
    }

    result["episode"] = (
        cpu(slots.tensors["episode"][0, ids]).astype(float)
        if "episode" in slots.tensors
        else np.ones(count)
    )
    return result


def response(pack, q, *, weighted=True):
    ids, weights, data, state = (pack[k] for k in ("ids", "weights", "data", "state"))
    x = np.sum(q[np.maximum(ids, 0)] * (weights * (ids >= 0))[:, :, None], axis=1)
    normal, lam, k = data[:, 3:6], state[:, :3], state[:, 3]
    depth = data[:, 15] - np.sum(normal * x, axis=1)
    eff = np.where(depth < 0, depth, depth - data[:, 14])
    ln = np.sum(lam * normal, axis=1)
    fn = np.maximum(0, ln + k * eff)
    slip = x - data[:, :3]
    tang = (
        lam
        - normal * ln[:, None]
        - k[:, None] * (slip - normal * np.sum(normal * slip, axis=1)[:, None])
    )
    tang *= np.minimum(
        1, data[:, 12] * fn / np.maximum(np.linalg.norm(tang, axis=1), 1e-30)
    )[:, None]
    weight = pack.get("episode", np.ones(len(fn))) if weighted else np.ones(len(fn))
    return normal * (fn * weight)[:, None], tang * weight[:, None], depth, fn * weight


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frame", type=int, default=12)
    ap.add_argument("--probe-outers", type=int, nargs="*", default=[])
    ap.add_argument("--outer-limit", type=int, help="Extend only the target frame")
    ap.add_argument(
        "--record-oracle-mismatch",
        action="store_true",
        help="Preserve mismatches as failed checks and finish the read-only trace",
    )
    a = ap.parse_args()
    meta = json.loads((a.directory / "run.json").read_text())
    limit = a.outer_limit or meta["outer"]
    if limit < meta["outer"]:
        ap.error("outer-limit must retain the original prefix")
    model = Model.load(a.directory / "model.npz")
    n = model.soft_vertex_count
    if model.joints and a.probe_outers:
        ap.error(
            "single-outer counterfactual replay does not support robot joint dual updates"
        )
    sim = Simulation(
        [model],
        dt=meta["dt"],
        sweeps=meta["outer"],
        gravity=meta["gravity"],
        cache_capacity=meta["cache_capacity"],
    )
    install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
    cheap = None
    if meta.get("cheap_trial"):
        from cheap_trial import install

        cheap = install(sim, limit)[0]
    sim.enable_graph()
    reference = np.load(a.directory / "trajectory.npz")
    if not 1 <= a.frame < len(reference["q"]):
        ap.error("frame must address a saved accepted step")

    def replay_control(frame):
        if model.joints:
            target = sim.worlds[0].joint_control
            target.copy_(target.new_tensor(reference["control"][frame - 1]))

    for frame in range(1, a.frame):
        replay_control(frame)
        sim.step()
    replay_control(a.frame)
    np.testing.assert_array_equal(
        sim.worlds[0].positions(), reference["q"][a.frame - 1]
    )
    np.testing.assert_array_equal(
        cpu(sim.worlds[0].body_pose), reference["pose"][a.frame - 1]
    )
    sim.graph = None
    sim.sweeps = limit
    b = sim.runtime_batches[0]
    dual, pcg, body = b.nonlocal_step, b.compact_local.pcg, b.rigid_bodies
    v = b.compact_local.values
    orig_refresh, orig_anchor, orig_state = (
        dual.refresh,
        dual.advance_anchor,
        dual.state,
    )
    orig_init, orig_reduce = pcg.initialize, pcg.reduce
    orig_plane, orig_finish = dual.completion["dual"], b.contact_slots.finish
    orig_local = dual.stages["local"]
    rows, arrays, ablations = [], {}, []
    outer, busy, active = 0, False, None
    pre_mesh, pre_plane = None, None
    oracle_mismatches = []

    def check_oracle(actual, expected, *, label, rtol, atol):
        mismatch = ~np.isclose(actual, expected, rtol=rtol, atol=atol)
        if mismatch.any() and a.record_oracle_mismatch:
            oracle_mismatches.append(
                dict(
                    outer=outer,
                    label=label,
                    count=int(mismatch.sum()),
                    max_abs_error=float(np.max(abs(actual - expected))),
                    indices=np.argwhere(mismatch).tolist(),
                )
            )
            arrays[f"o{outer}_{label}_actual"] = actual
            arrays[f"o{outer}_{label}_expected"] = expected
        else:
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)

    owners = model.data["vertex_body"]
    tri = model.data["tri_indices"]
    edges = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    rest = np.linalg.norm(model.rest[edges[:, 0]] - model.rest[edges[:, 1]], axis=1)

    def forces(pack, q):
        normal, tang, depth, fn = response(pack, q)
        ids, weights = pack["ids"], pack["weights"]
        own = owners[np.maximum(ids, 0)]
        labels = np.where(
            np.any((own == 1) & (ids >= 0), axis=1),
            "top",
            np.where(np.any((own == 0) & (ids >= 0), axis=1), "bottom", "self"),
        )
        out = {}
        groups = {label: labels == label for label in ("top", "bottom", "self")}
        if len(model.bodies) > 2:
            groups = {
                f"body_{body}": np.any((own == body) & (ids >= 0), axis=1)
                for body in range(len(model.bodies))
            }
            groups["self"] = np.all((own < 0) | (ids < 0), axis=1)
        for label, chosen in groups.items():
            f = [np.zeros((n, 3)) for _ in range(2)]
            for corner in range(4):
                use = chosen & (ids[:, corner] >= 0) & (ids[:, corner] < n)
                for target, source in zip(f, (normal, tang)):
                    np.add.at(
                        target,
                        ids[use, corner],
                        weights[use, corner, None] * source[use],
                    )
            ln = np.sum(pack["state"][:, :3] * pack["data"][:, 3:6], axis=1)
            out[label] = dict(
                normal=vector_stats(f[0]),
                tangent=vector_stats(f[1]),
                total=vector_stats(f[0] + f[1]),
                rows=int(chosen.sum()),
                loaded=int(np.sum(chosen & (fn > 0))),
                max_depth_m=float(np.max(depth[chosen], initial=0)),
                max_lambda_n_N=float(np.max(ln[chosen], initial=0)),
                max_k_N_m=float(np.max(pack["state"][chosen, 3], initial=0)),
            )
        return out

    def observe(pack=None):
        pack = contacts(v, b.contact_slots) if pack is None else pack
        q, anchor = cpu(dual.trial)[0].astype(float), cpu(dual.anchor)[0].astype(float)
        out = dict(
            trial=forces(pack, q),
            anchor=forces(pack, anchor),
            soft_trial_anchor_max_m=float(
                np.linalg.norm(q[:n] - anchor[:n], axis=1).max()
            ),
            body_trial_anchor_translation_m=(
                cpu(body.trial)[0, :, :3] - cpu(body.anchor)[0, :, :3]
            ).tolist(),
        )
        return out

    def geometry(q):
        q = q.astype(float)
        lengths = np.linalg.norm(q[edges[:, 0]] - q[edges[:, 1]], axis=1) / rest
        return dict(
            max_z_m=float(q[:n, 2].max()),
            min_z_m=float(q[:n, 2].min()),
            mean_z_m=float(q[:n, 2].mean()),
            max_edge_ratio=float(lengths.max()),
            min_edge_ratio=float(lengths.min()),
        )

    def initialize(*args):
        orig_init(*args)
        if active is None:
            return
        f, e = (
            cpu(pcg.residual)[:, :, 0].astype(float),
            cpu(pcg.history)[:, :, 0].astype(float),
        )
        if not busy:
            arrays[f"o{outer}_trial_before"] = cpu(dual.trial)[0]
            arrays[f"o{outer}_anchor_before"] = cpu(dual.anchor)[0]
            arrays[f"o{outer}_plane_state"] = cpu(v["PlaneState"])
            arrays[f"o{outer}_plane_depth"] = cpu(v["PlaneDepth"])
            arrays[f"o{outer}_plane_active"] = cpu(v["PlaneActive"])
            arrays[f"o{outer}_plane_table"] = cpu(v["PlaneTable"])
        active["initial_rhs"] = vector_stats(f[:n])
        active["initial_body_rhs"] = f[n:].tolist()
        active["_f"], active["_e"] = f, e
        pack = contacts(v, b.contact_slots)
        ids = v["SlotRows"][0, : len(pack["ids"])].long()
        gpu = cpu(v["ContactResponse"][0, :3, ids]).T
        if not busy:
            arrays[f"o{outer}_initial_contact_force"] = gpu
        nf, tf, _, _ = response(pack, cpu(dual.trial)[0].astype(float))
        err = float(np.max(abs(gpu - (nf + tf)), initial=0))
        active["force_oracle_max_abs_N"] = err
        check_oracle(gpu, nf + tf, label="force_oracle", atol=2e-4, rtol=3e-4)

    def reduce(mode, parity=0):
        orig_reduce(mode, parity)
        if mode != "seed_update" or active is None:
            return
        e, f = active["_e"], active["_f"]
        w = cpu(pcg.image)[:, :, 0].astype(float)
        h = float(np.sum(e * w))
        num = float(np.sum(e * f))
        scale = num / h if h > 0 else 0
        d = cpu(pcg.displacement)[:, :, 0].astype(float)
        r = cpu(pcg.residual)[:, :, 0].astype(float)
        active["rf_seed"] = dict(
            scale=scale,
            curvature=h,
            rhs_projection=num,
            model_decrease=num * num / (2 * h) if h > 0 else 0,
            soft_max_move_m=float(np.linalg.norm(d[:n], axis=1).max()),
            soft_max_up_m=float(d[:n, 2].max()),
            soft_net_up_m=float(d[:n, 2].sum()),
            body_d=d[n:].tolist(),
            residual=vector_stats(r[:n]),
            x_formula_max_abs=float(abs(d - scale * e).max()),
            r_formula_max_abs=float(abs(r - (f - scale * w)).max()),
        )
        np.testing.assert_allclose(d, scale * e, atol=1e-6, rtol=5e-4)
        np.testing.assert_allclose(r, f - scale * w, atol=1e-3, rtol=1e-3)
        if not busy:
            arrays[f"o{outer}_seed_d"] = d
            arrays[f"o{outer}_rhs"] = f
            arrays[f"o{outer}_history"] = e

    def step_info():
        d = cpu(pcg.displacement)[:, :, 0].astype(float)
        return dict(
            soft_max_move_m=float(np.linalg.norm(d[:n], axis=1).max()),
            soft_max_up_m=float(d[:n, 2].max()),
            soft_net_up_m=float(d[:n, 2].sum()),
            body_d=d[n:].tolist(),
            residual=vector_stats(cpu(pcg.residual)[:n, :, 0]),
        )

    def one_outer(label):
        nonlocal active
        active = dict(label=label, outer=outer)
        orig_refresh(False)
        active["refresh"] = observe()
        anchor0 = cpu(dual.anchor)[0].astype(float)
        orig_local(*b.args, 0)
        active["local"] = step_info()
        orig_state("trial_step")
        body.state("trial")
        body.publish(body.trial, dual.trial)
        active["before_AL"] = observe()
        dual.complete.plane.counts.zero_()
        orig_plane(*dual.complete.args, 0)
        orig_finish(False)
        active["after_AL"] = observe()
        orig_anchor()
        q = cpu(dual.anchor)[0].astype(float)
        arrays[f"probe{outer}_{label}_anchor"] = q
        arrays[f"probe{outer}_{label}_trial"] = cpu(dual.trial)[0]
        arrays[f"probe{outer}_{label}_pose"] = cpu(body.anchor)[0]
        active["anchor"] = geometry(q)
        active["trial"] = geometry(cpu(dual.trial)[0])
        active["accepted_max_up_m"] = float((q[:n, 2] - anchor0[:n, 2]).max())
        active["accepted_mean_up_m"] = float((q[:n, 2] - anchor0[:n, 2]).mean())
        active.pop("_e", None)
        active.pop("_f", None)
        return active

    def refresh(first):
        nonlocal outer, busy, active
        outer += 1
        if outer in a.probe_outers and pre_mesh is not None:
            saved = snapshot(sim)
            cheap_outer = cheap.outer if cheap else 0
            busy = True
            for label in (
                "control",
                "without_latest_mesh_lambda",
                "without_latest_mesh_k",
                "without_latest_plane_AL",
                "zero_RF_history",
            ):
                for t, old in saved:
                    t.copy_(old)
                if cheap:
                    cheap.outer = cheap_outer
                if label == "without_latest_mesh_lambda":
                    v["SlotState"][:, :3].copy_(pre_mesh[:, :3])
                if label == "without_latest_mesh_k":
                    v["SlotState"][:, 3:].copy_(pre_mesh[:, 3:])
                if label == "without_latest_plane_AL":
                    v["PlaneState"].copy_(pre_plane)
                if label == "zero_RF_history":
                    pcg.history.zero_()
                ablations.append(one_outer(label))
            for t, old in saved:
                t.copy_(old)
            if cheap:
                cheap.outer = cheap_outer
            busy = False
            del saved
        orig_refresh(first)
        active = dict(outer=outer, refresh=observe())
        rows.append(active)

    def state(mode):
        if mode == "trial_step" and not busy:
            active["local"] = step_info()
            arrays[f"o{outer}_d"] = cpu(pcg.displacement)[:, :, 0]
        orig_state(mode)

    def plane(*args):
        nonlocal pre_mesh, pre_plane
        pre_mesh = v["SlotState"].clone()
        pre_plane = v["PlaneState"].clone()
        active["before_AL"] = observe()
        orig_plane(*args)

    def finish(reference=False):
        pack = contacts(v, b.contact_slots)
        q = cpu(dual.trial)[0].astype(float)
        nf, tf, depth, fn = response(pack, q, weighted=False)
        orig_finish(reference)
        after = contacts(v, b.contact_slots)
        expected_k = pack["state"][:, 3] + model.contact.beta * np.where(
            fn > 0, np.maximum(depth, 0), 0
        )
        active["AL_formula_max_abs_lambda_N"] = float(
            np.max(abs(after["state"][:, :3] - nf - tf), initial=0)
        )
        active["AL_formula_max_abs_k_N_m"] = float(
            np.max(abs(after["state"][:, 3] - expected_k), initial=0)
        )
        check_oracle(
            after["state"][:, :3],
            nf + tf,
            label="AL_force_oracle",
            rtol=3e-4,
            atol=2e-4,
        )
        check_oracle(
            after["state"][:, 3], expected_k, label="AL_k_oracle", rtol=3e-6, atol=1e-3
        )
        active["after_AL"] = observe(after)
        for key, value in after.items():
            arrays[f"o{outer}_postAL_{key}"] = value
        arrays[f"o{outer}_preAL_state"] = pack["state"]
        arrays[f"o{outer}_preAL_episode"] = pack["episode"]
        arrays[f"o{outer}_trial_after"] = q
        active["_postAL"] = after

    def anchor(*args, **kwargs):
        orig_anchor(*args, **kwargs)
        if active is not None and not busy:
            q = cpu(dual.anchor)[0]
            active["anchor"] = geometry(q)
            active["trial"] = geometry(cpu(dual.trial)[0])
            active["after_DAT_frozen_geometry"] = observe(active["_postAL"])
            arrays[f"o{outer}_anchor_after"] = q
            arrays[f"o{outer}_pose_after"] = cpu(body.anchor)[0]
            if outer == meta["outer"]:
                np.testing.assert_array_equal(q, reference["q"][a.frame])
                np.testing.assert_array_equal(
                    cpu(body.anchor)[0], reference["pose"][a.frame]
                )
            print(
                outer,
                "anchor max z",
                active["anchor"]["max_z_m"],
                "gap",
                active["after_DAT_frozen_geometry"]["soft_trial_anchor_max_m"],
                flush=True,
            )

    pcg.initialize, pcg.reduce = initialize, reduce
    dual.refresh, dual.state, dual.advance_anchor = refresh, state, anchor
    dual.completion["dual"] = plane
    b.contact_slots.finish = finish
    sim.step()
    if limit == meta["outer"]:
        np.testing.assert_array_equal(
            sim.worlds[0].positions(), reference["q"][a.frame]
        )
        np.testing.assert_array_equal(
            cpu(sim.worlds[0].body_pose), reference["pose"][a.frame]
        )
    for branch in ablations:
        if branch["label"] == "control":
            actual = rows[branch["outer"] - 1]
            i = branch["outer"]
            for what, name in (
                ("anchor", "anchor_after"),
                ("trial", "trial_after"),
                ("pose", "pose_after"),
            ):
                np.testing.assert_array_equal(
                    arrays[f"probe{i}_control_{what}"], arrays[f"o{i}_{name}"]
                )
            for key in ("initial_rhs", "rf_seed", "local", "anchor", "trial"):
                assert branch[key] == actual[key], (branch["outer"], key)
    for row in rows:
        for key in list(row):
            if key.startswith("_"):
                row.pop(key)
    out = dict(
        frame=a.frame,
        trajectory_bitwise_unchanged=limit == meta["outer"],
        original_outer_prefix_bitwise_unchanged=True,
        outer_limit=limit,
        rows=rows,
        ablations=ablations,
        oracle_checks_passed=not oracle_mismatches,
        oracle_mismatches=oracle_mismatches,
        scope="Contact force FP64 diagnostic at frozen geometry; soft norms in N, body RHS translation N/rotation Nm. Zero RF uses original 5 actions, first action on zero history, then four ordinary PCG steps.",
    )
    path = a.directory / f"dual-impact-frame{a.frame}"
    if limit != meta["outer"]:
        path = path.with_name(path.name + f"-outer{limit}")
    path.with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    print("VERIFIED", path, flush=True)


if __name__ == "__main__":
    main()
