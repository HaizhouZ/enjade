"""Summarize stage/group ablations of analytic-ground acceptance (not fixes)."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/contact-persistence")
RUNS = [
    ("closing-f6", "f6: no ground DAT"),
    ("closing-pre-fem-opt", "Ground DAT: all stages"),
    ("ground-prediction-only", "Ground DAT: prediction only"),
    ("ground-cloth-only", "Ground DAT: cloth only"),
    ("ground-fingers-only", "Ground DAT: fingers only"),
]


def main():
    trace = np.load(ROOT / "closing-pre-fem-opt/ground-acceptance.npz")
    roi = np.zeros(len(trace["group"]), bool)
    roi[trace["public_ids"][trace["roi"]]] = True
    model = np.load(ROOT / "closing-f6/model.npz")
    motion = np.load(ROOT / "closing-f6/motion.npz")
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for name, label in RUNS:
        d = ROOT / name
        m = np.load(d / "model.npz")
        mo = np.load(d / "motion.npz")
        for k in model.files:
            if k != "metadata":
                np.testing.assert_array_equal(model[k], m[k])
        old_meta, new_meta = (json.loads(str(x["metadata"])) for x in (model, m))
        for md in (old_meta, new_meta):
            md.setdefault("bodies", [])
            md.setdefault("joints", [])
        assert old_meta == new_meta
        for k in motion.files:
            np.testing.assert_array_equal(motion[k], mo[k])
        report = json.loads((d / "report.json").read_text())
        assert report["status"] == "complete"
        assert (report["outer"], report["inner"], report["rf"], report["dt"]) == (
            20,
            5,
            True,
            1 / 120,
        )
        q = np.load(d / "trajectory.npz")["q"]
        z = q[:, roi, 2].max(1) * 10
        rows.append(
            dict(
                name=name,
                frame80_mm=float(z[80]),
                peak64_105_mm=float(z[64:106].max()),
                unchanged_input=True,
            )
        )
        ax[0].plot(np.arange(40, 106), z[40:106], label=label)
    ax[0].set(
        xlabel="Frame",
        ylabel="Rear ROI height (mm)",
        title="Same input, 20 x 5 RF; isolated ground DAT changes",
    )
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.25)
    geom = json.loads((ROOT / "ground-contact-geometry.json").read_text())
    old, new = geom["common_net_force_N"]
    labels = ["Normal", "Friction", "Damping"]
    x = np.arange(3)
    ax[1].bar(
        x - 0.18,
        [-old[k][2] for k in ["normal", "friction", "damping"]],
        width=0.36,
        label="f6",
    )
    ax[1].bar(
        x + 0.18,
        [-new[k][2] for k in ["normal", "friction", "damping"]],
        width=0.36,
        label="Ground DAT added",
    )
    ax[1].set(
        xticks=x,
        xticklabels=labels,
        ylabel="Downward assembled force on cloth (N)",
        title="Frame 43, outer 2: identical trial, changed anchor geometry",
    )
    ax[1].legend()
    ax[1].grid(axis="y", alpha=0.25)
    fig.savefig(ROOT / "ground-acceptance-diagnosis.png", dpi=170)
    plt.close(fig)
    result = dict(
        rows=rows,
        scope="Diagnostic ablations, no physical-correctness certification. No timing claims. Ground force and AL unchanged.",
        failed_ablation=json.loads(
            (ROOT / "ground-outer-only/report.json").read_text()
        )["status"],
        first_contact_geometry=geom,
    )
    (ROOT / "ground-acceptance-diagnosis.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
