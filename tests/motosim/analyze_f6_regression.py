"""Verified version chain and current counterfactuals for the rear closing arch."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_grasp_oscillation import region

ROOT = Path("results/contact-persistence")
CHAIN = [
    ("closing-f6", "f6"),
    ("closing-pre-fem-opt", "Ground DAT limit added"),
    ("closing-before-replay", "Before persistence / stable membrane"),
    ("closing-lifecycle-replay", "Contact lifetime retention added"),
    ("weighted-grasp", "Episode weight + unloaded curvature"),
    ("moving-plane-fused-grasp", "Current moving-plane DAT"),
]
REVERSED = [
    ("current-no-ground-limit", "Current minus ground DAT limit"),
    ("current-old-mesh-response", "Current with old mesh response"),
    ("current-both", "Both reversals"),
    ("current-old-dat", "Also archived DAT component"),
    ("current-old-dat-math", "Also old membrane arithmetic"),
]


def main():
    base = ROOT / "moving-plane-fused-grasp"
    m = np.load(base / "model.npz")
    motion = np.load(base / "motion.npz")
    roi = (motion["group"] == 0) & region(m["rest"] / 100)
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for name, label in CHAIN + REVERSED:
        path = ROOT / name
        data = np.load(path / "trajectory.npz")
        saved = np.load(path / "model.npz")
        for k in m.files:
            if k != "metadata":
                np.testing.assert_array_equal(m[k], saved[k])
        assert (
            json.loads(str(m["metadata"]))["contact"]
            == json.loads(str(saved["metadata"]))["contact"]
        )
        mo = np.load(path / "motion.npz")
        for k in motion.files:
            np.testing.assert_array_equal(mo[k], motion[k])
        report = json.loads((path / "report.json").read_text())
        assert (report["outer"], report["inner"], report["rf"], report["dt"]) == (
            20,
            5,
            True,
            1 / 120,
        )
        z = data["q"][:106, roi, 2].max(1) * 10
        rows.append(
            dict(
                name=name,
                label=label,
                h64_mm=float(z[64]),
                h80_mm=float(z[80]),
                peak64_105_mm=float(z[64:].max()),
                exported_side_normal_N_f80=report["rows"][79]["normal_force_sum_N"],
                physical_inputs_equal=True,
            )
        )
        if (name, label) in CHAIN:
            ax[0].plot(range(45, 106), z[45:], label=label)
    ax[0].axvline(64, color="gray", ls=":")
    ax[0].set(
        xlabel="Frame",
        ylabel="Rear ROI height (mm)",
        title="Sequential changes (not additive effects)",
    )
    ax[0].legend(fontsize=7)
    for name, label in [("closing-f6", "f6"), ("moving-plane-fused-grasp", "Current")]:
        d = json.loads((ROOT / name / "closing-forces.json").read_text())
        selected = [r for r in d["rows"] if r["frame"] == 80]
        ax[1].plot(
            [r["outer"] for r in selected],
            [r["rhs_roi"]["l2_N"] for r in selected],
            label=label,
        )
    ax[1].set(
        xlabel="Outer in frame 80",
        ylabel="Rear ROI actual force residual (N)",
        title="f6 also has unresolved nonlinear force",
    )
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.25)
    fig.savefig(ROOT / "f6-regression-attribution.png", dpi=160)
    plt.close(fig)
    # Verify the two previously isolated trajectory restoration identities.
    equal = []
    for a, b in [
        ("closing-f6", "closing-pre-fem-plane-off"),
        ("closing-before-replay", "closing-near-only"),
    ]:
        da, db = (
            np.load(ROOT / a / "trajectory.npz"),
            np.load(ROOT / b / "trajectory.npz"),
        )
        for field in ("q", "trial"):
            np.testing.assert_array_equal(da[field], db[field])
        equal.append([a, b])
    old = np.load(ROOT / "closing-f6/closing-contact-rows.npz")
    new = np.load(ROOT / "closing-pre-fem-opt/closing-contact-rows.npz")
    prefix = "f43_o2_"
    np.testing.assert_array_equal(old[prefix + "trial"], new[prefix + "trial"])
    cloth = old["group"] == 0
    forces = []
    for data in (old, new):
        ids, weights, response = [
            data[prefix + k] for k in ("ids", "weights", "response")
        ]
        force = np.zeros((len(cloth), 3))
        for j in range(4):
            valid = ids[:, j] >= 0
            np.add.at(
                force,
                ids[valid, j],
                weights[valid, j, None] * response[valid, :3] / 100,
            )
        forces.append(force)
    delta = forces[1] - forces[0]
    first = dict(
        frame=43,
        outer=2,
        trial_bitwise_equal=True,
        contact_rows=[len(old[prefix + "ids"]), len(new[prefix + "ids"])],
        net_cloth_force_N=[f[cloth].sum(0).tolist() for f in forces],
        net_difference_N=delta[cloth].sum(0).tolist(),
        difference_l2_N=float(np.linalg.norm(delta[cloth])),
    )
    result = dict(
        roi_vertices=int(roi.sum()),
        scope="Same high-stiffness input and 20x5 RF budget; causal single-reversal identities apply to adjacent stages, not an additive decomposition of final height",
        runs=rows,
        bitwise_restorations=equal,
        first_ground_contact_divergence=first,
    )
    (ROOT / "f6-regression-attribution.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
