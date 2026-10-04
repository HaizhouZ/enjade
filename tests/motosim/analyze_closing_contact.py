"""Attribute the first same-state contact-response divergence during closing."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("results/contact-persistence")


def ground_regression():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old = np.load(ROOT / "closing-f6/closing-contact-rows.npz")
    new = np.load(ROOT / "closing-pre-fem-opt/closing-contact-rows.npz")
    cloth = old["group"] == 0
    old_q = np.load(ROOT / "closing-f6/trajectory.npz")
    restored = np.load(ROOT / "closing-pre-fem-plane-off/trajectory.npz")
    for key in ("q", "trial"):
        np.testing.assert_array_equal(old_q[key], restored[key])
    np.testing.assert_array_equal(old["f43_o1_trial"], new["f43_o1_trial"])
    np.testing.assert_array_equal(old["f43_o2_trial"], new["f43_o2_trial"])
    records = []
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for label, data in [
        ("Old DAT (no ground limit)", old),
        ("Ground limit added", new),
    ]:
        heights = [
            float(data[f"f43_o{o}_anchor"][cloth, 2].min() * 10) for o in range(1, 21)
        ]
        records.append(
            dict(
                label=label,
                minimum_anchor_z_mm=heights,
                initially_below_ground=int((data["f43_o1_anchor"][cloth, 2] < 0).sum()),
            )
        )
        axs[0].plot(range(1, 21), heights, marker=".", label=label)
    rest = old["rest"] / 100
    roi = (
        cloth
        & (rest[:, 0] >= 0.24)
        & (rest[:, 0] <= 0.29)
        & (rest[:, 1] >= -0.1503)
        & (rest[:, 1] <= -0.0902)
    )
    for folder, label in [
        ("closing-f6", "Old DAT"),
        ("closing-pre-fem-opt", "Ground limit added"),
        ("closing-pre-fem-plane-off", "Only ground limit removed again"),
    ]:
        q = np.load(ROOT / folder / "trajectory.npz")["q"]
        public_roi = np.zeros(len(roi), bool)
        public_roi[old["public_ids"]] = roi
        z = q[45:106, public_roi, 2].max(1) * 10
        axs[1].plot(
            range(45, 106), z, label=label, ls="--" if "removed" in label else "-"
        )
    axs[0].axhline(0, color="black", ls=":", label="Ground")
    axs[0].set(
        xlabel="Outer-entry sample in frame 43", ylabel="Minimum cloth anchor z (mm)"
    )
    axs[1].set(xlabel="Frame", ylabel="Rear ROI maximum height (mm)")
    for ax in axs:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(ROOT / "closing-ground-regression.png", dpi=150)
    plt.close(fig)
    result = dict(
        plane_off_restores_q_and_trial_bitwise=True,
        rows=records,
        scope="Intermediate anchors, not frame-end penetration; plane force/AL unchanged",
    )
    (ROOT / "closing-ground-regression.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


def main():
    old = np.load(ROOT / "closing-before-replay/closing-contact-rows.npz")
    new = np.load(ROOT / "closing-lifecycle-replay/closing-contact-rows.npz")
    prefix = "f43_o1_"
    for key in ("anchor", "trial"):
        np.testing.assert_array_equal(old[prefix + key], new[prefix + key])
    ids, weights, data, state, actual = [
        new[prefix + k].astype(int if k == "ids" else float)
        for k in ("ids", "weights", "data", "state", "response")
    ]
    trial, anchor = (
        new[prefix + "trial"].astype(float),
        new[prefix + "anchor"].astype(float),
    )
    rel = (trial[ids] * weights[..., None]).sum(1)
    separation = np.einsum(
        "ij,ij->i", (anchor[ids] * weights[..., None]).sum(1), data[:, 3:6]
    )
    depth = data[:, 15] - np.einsum("ij,ij->i", rel, data[:, 3:6])
    ln = np.einsum("ij,ij->i", state[:, :3], data[:, 3:6])
    fn = np.maximum(
        0, ln + state[:, 3] * np.where(depth < 0, depth, depth - data[:, 14])
    )
    slip = rel - data[:, :3]
    ns = np.einsum("ij,ij->i", slip, data[:, 3:6])
    normal = fn[:, None] * data[:, 3:6]
    tangent = (
        state[:, :3]
        - ln[:, None] * data[:, 3:6]
        - state[:, 3, None] * (slip - ns[:, None] * data[:, 3:6])
    )
    tangent *= np.minimum(
        1, data[:, 12] * fn / np.maximum(np.linalg.norm(tangent, axis=1), 1e-30)
    )[:, None]
    damping = (
        -data[:, 13, None]
        * np.minimum(ns, 0)[:, None]
        * data[:, 3:6]
        * (fn > 0)[:, None]
    )
    oracle = normal + tangent + damping
    np.testing.assert_allclose(oracle, actual[:, :3], atol=2e-4, rtol=2e-4)
    unit = float(new["units_per_meter"])
    group = new["group"][ids]
    cloth_weight = (weights * (group == 0)).sum(1)
    forces = {
        label: (value * cloth_weight[:, None]).sum(0) / unit
        for label, value in [
            ("normal", normal),
            ("friction", tangent),
            ("damping", damping),
            ("actual", actual[:, :3]),
        ]
    }
    entries = []
    for i in np.argsort(np.linalg.norm(actual[:, :3], axis=1))[-5:][::-1]:
        entries.append(
            dict(
                identity=new[prefix + "keys"][i].tolist(),
                public_vertices=new["public_ids"][ids[i]].tolist(),
                groups=group[i].tolist(),
                anchor_separation_mm=float(separation[i] / unit * 1000),
                trial_depth_mm=float(depth[i] / unit * 1000),
                force_N=(actual[i, :3] / unit).tolist(),
                damping_N=(damping[i] / unit).tolist(),
                normal_N=float(fn[i] / unit),
            )
        )
    result = dict(
        frame=43,
        outer=1,
        identical_anchor_and_trial=True,
        old_contacts=len(old[prefix + "keys"]),
        new_contacts=len(ids),
        outside_physical_margin=int(new[prefix + "far"].sum()),
        active=int((fn > 0).sum()),
        max_old_multiplier_N=float(np.linalg.norm(state[:, :3], axis=1).max() / unit),
        cloth_force_N={k: v.tolist() for k, v in forces.items()},
        force_oracle_max_error_N=float(np.abs(oracle - actual[:, :3]).max() / unit),
        strongest_contacts=entries,
        scope="An outer-entry assembled response, not a converged physical force or a time-integrated impulse",
    )
    (ROOT / "closing-first-divergence.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
    ground_regression()
