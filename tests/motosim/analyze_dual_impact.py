# ruff: noqa: E402
"""Attribute contact refresh force jumps at unchanged trial coordinates."""

import sys

sys.path[:0] = ["src", "tests/motosim"]
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from probe_dual_impact import response
from vertex_lab.model import Model


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frame", type=int, default=12)
    ap.add_argument("--outer-limit", type=int)
    a = ap.parse_args()
    path = a.directory / f"dual-impact-frame{a.frame}"
    suffix = f"-outer{a.outer_limit}" if a.outer_limit else ""
    path = path.with_name(path.name + suffix)
    data = json.loads(path.with_suffix(".json").read_text())
    saved = np.load(path.with_suffix(".npz"))
    model = Model.load(a.directory / "model.npz")
    n = model.soft_vertex_count

    def pack(i, initial=False):
        p = {
            k: saved[f"o{i}_postAL_{k}"]
            for k in ("ids", "keys", "weights", "data", "state")
        }
        episode_key = f"o{i}_postAL_episode"
        if episode_key in saved:
            p["episode"] = saved[episode_key]
        if initial:
            p["state"] = saved[f"o{i}_preAL_state"]
            if f"o{i}_preAL_episode" in saved:
                p["episode"] = saved[f"o{i}_preAL_episode"]
        return p

    ledger = []
    for outer in range(2, len(data["rows"]) + 1):
        old, new = pack(outer - 1), pack(outer, True)
        q, anchor = (
            saved[f"o{outer - 1}_trial_after"],
            saved[f"o{outer - 1}_anchor_after"],
        )
        keys = [{tuple(k) for k in p["keys"]} for p in (old, new)]
        item = dict(outer=outer, unchanged_trial=True, stages={})
        assembled = {}
        for name, p, other in [
            ("before_refresh", old, keys[1]),
            ("after_refresh", new, keys[0]),
        ]:
            normal, tangent, depth, fn = response(p, q)
            soft_force = np.zeros((n, 3))
            for corner in range(4):
                use = (p["ids"][:, corner] >= 0) & (p["ids"][:, corner] < n)
                np.add.at(
                    soft_force,
                    p["ids"][use, corner],
                    p["weights"][use, corner, None] * (normal + tangent)[use],
                )
            assembled[name] = soft_force
            common = np.array([tuple(k) in other for k in p["keys"]])
            ids = p["ids"]
            own = model.data["vertex_body"][np.maximum(ids, 0)]
            weight = np.sum(p["weights"] * ((ids >= 0) & (ids < n)), axis=1)
            groups = {}
            for label, bid in [("top", 1), ("bottom", 0)]:
                body_mask = np.any((own == bid) & (ids >= 0), axis=1) & np.any(
                    (ids >= 0) & (ids < n), axis=1
                )
                for match in (True, False):
                    mask = body_mask & (common == match)
                    groups[label + ("_persisting" if match else "_unmatched")] = dict(
                        rows=int(mask.sum()),
                        normal_net_N=np.sum(
                            normal[mask] * weight[mask, None], axis=0
                        ).tolist(),
                        tangent_net_N=np.sum(
                            tangent[mask] * weight[mask, None], axis=0
                        ).tolist(),
                    )
            zero = p | {"state": p["state"].copy()}
            zero["state"][:, :3] = 0
            zn, zt, _, _ = response(zero, q)
            item["stages"][name] = dict(
                groups=groups,
                soft_net_N=np.sum(
                    (normal + tangent) * weight[:, None], axis=0
                ).tolist(),
                zero_lambda_soft_net_N=np.sum(
                    (zn + zt) * weight[:, None], axis=0
                ).tolist(),
            )
            if name == "after_refresh":
                idx = np.argsort(abs((normal + tangent)[:, 2] * weight))[-3:][::-1]
                anchor_depth = response(p, anchor)[2]
                item["strongest_current_contacts"] = [
                    dict(
                        key=p["keys"][i].tolist(),
                        ids=ids[i].tolist(),
                        persisted=bool(common[i]),
                        normal_force_N=float(fn[i]),
                        soft_force_z_N=float(
                            (normal[i, 2] + tangent[i, 2]) * weight[i]
                        ),
                        lambda_N=p["state"][i, :3].tolist(),
                        k_N_m=float(p["state"][i, 3]),
                        trial_depth_m=float(depth[i]),
                        anchor_depth_m=float(anchor_depth[i]),
                        trial_positions_m=q[np.maximum(ids[i], 0)].tolist(),
                        anchor_positions_m=anchor[np.maximum(ids[i], 0)].tolist(),
                    )
                    for i in idx
                ]
        delta = assembled["after_refresh"] - assembled["before_refresh"]
        current_rhs = saved[f"o{outer}_rhs"][:n]
        item["refresh_mesh_delta_l2_N"] = float(np.linalg.norm(delta))
        item["current_rhs_l2_N"] = float(np.linalg.norm(current_rhs))
        item["before_refresh_rhs_l2_inferred_N"] = float(
            np.linalg.norm(current_rhs - delta)
        )
        ledger.append(item)
    for branch in data["ablations"]:
        if branch["label"] == "control":
            actual = data["rows"][branch["outer"] - 1]
            i = branch["outer"]
            for what, name in (
                ("anchor", "anchor_after"),
                ("trial", "trial_after"),
                ("pose", "pose_after"),
            ):
                np.testing.assert_array_equal(
                    saved[f"probe{i}_control_{what}"], saved[f"o{i}_{name}"]
                )
            for key in ("initial_rhs", "rf_seed", "local", "anchor", "trial"):
                assert branch[key] == actual[key], (branch["outer"], key)
    result = dict(
        frame=a.frame,
        trajectory_bitwise_unchanged=data["trajectory_bitwise_unchanged"],
        original_outer_prefix_bitwise_unchanged=data.get(
            "original_outer_prefix_bitwise_unchanged", True
        ),
        control_branches_match=True,
        force_oracle_max_abs_N=max(r["force_oracle_max_abs_N"] for r in data["rows"]),
        AL_oracle_max_abs_N=max(r["AL_formula_max_abs_lambda_N"] for r in data["rows"]),
        rf_seed_x_max_abs=max(r["rf_seed"]["x_formula_max_abs"] for r in data["rows"]),
        rf_seed_r_max_abs=max(r["rf_seed"]["r_formula_max_abs"] for r in data["rows"]),
        refresh_ledger=ledger,
        scope="Unmatched means newly published physical response identity, not a new DAT/broadphase candidate. No-lambda is frozen diagnostic force evaluation only.",
    )
    output = a.directory / f"dual-impact-attribution-frame{a.frame}"
    output = output.with_name(output.name + suffix)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9), sharex=True, constrained_layout=True
    )
    x = np.arange(1, len(data["rows"]) + 1)
    for group, color in [("top", "#9c52a5"), ("bottom", "#338b6a")]:
        axes[0].plot(
            x,
            [r["refresh"]["trial"][group]["total"]["net"][2] for r in data["rows"]],
            label=group + " on trial",
            color=color,
        )
        axes[0].plot(
            x,
            [r["refresh"]["anchor"][group]["total"]["net"][2] for r in data["rows"]],
            label=group + " at anchor (diagnostic)",
            color=color,
            ls="--",
        )
    axes[0].set(
        ylabel="Soft net vertical force (N)",
        title="Contact response at outer entry; same geometry and history",
    )
    for key, label in [("rf_seed", "RF seed"), ("local", "Final local proposal")]:
        axes[1].plot(
            x, [r[key]["soft_max_up_m"] * 1000 for r in data["rows"]], label=label
        )
    axes[1].set(ylabel="Max upward increment (mm)")
    axes[2].plot(
        x,
        [r["anchor"]["max_z_m"] * 1000 for r in data["rows"]],
        label="Accepted cloth highest point",
    )
    axes[2].set(ylabel="Height (mm)", xlabel=f"Outer in physical frame {a.frame}")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(
        json.dumps({k: v for k, v in result.items() if k != "refresh_ledger"}, indent=2)
    )


if __name__ == "__main__":
    main()
