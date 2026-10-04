"""Compare closing-stage regression across archived grasp trajectories."""

import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "scripts")
import render_grasp_iterations as renderer

ROOT = Path("results/contact-persistence")
CASES = [
    (Path("results/grasp-high-stiffness-v1/run-1"), "Earlier high-stiffness baseline"),
    (ROOT / "closing-before-replay", "Immediately before persistence"),
    (ROOT / "closing-lifecycle-replay", "Lifecycle persistence only"),
    (ROOT / "weighted-grasp", "Persistence + response weighting"),
    (ROOT / "moving-plane-fused-grasp", "Current moving-plane DAT"),
]


def main():
    reference = CASES[-1][0]
    model = np.load(reference / "model.npz")
    motion = np.load(reference / "motion.npz")
    rest = model["rest"].astype(float) / 100
    group = motion["group"]
    roi = (
        (group == 0)
        & (rest[:, 0] >= 0.24)
        & (rest[:, 0] <= 0.29)
        & (rest[:, 1] >= -0.1503)
        & (rest[:, 1] <= -0.0902)
    )
    records, cases = [], []
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for path, label in CASES:
        m, t = np.load(path / "model.npz"), np.load(path / "motion.npz")
        for key in model.files:
            if key != "metadata":
                np.testing.assert_array_equal(m[key], model[key])
        for key in motion.files:
            np.testing.assert_array_equal(t[key], motion[key])
        report = json.loads((path / "report.json").read_text())
        assert (report["outer"], report["inner"], report["rf"], report["dt"]) == (
            20,
            5,
            True,
            1 / 120,
        )
        assert (
            report["model_physics_sha256"]
            == "9959d822bdf9ef5122140780b293c59710747f37055f15ddce63a580de67358a"
        )
        q = np.load(path / "trajectory.npz")["q"].astype(float) / 100
        z = q[45:106, roi, 2].max(1) * 1000
        ax.plot(np.arange(45, 106), z, label=label)
        records.append(
            dict(
                source=str(path),
                label=label,
                max_height_64_105_mm=float(z[19:].max()),
                height_f80_mm=float(z[35]),
            )
        )
        cases.append(
            dict(
                q=q,
                tri=model["tri_indices"],
                group=group,
                run_id="r1",
                sweeps=20,
                summary=dict(substeps=1, display_label=label),
                metrics=report["rows"],
            )
        )
    ax.axvline(64, color="gray", ls=":", label="Closing stops; lifting after f108")
    ax.set(xlabel="Frame", ylabel="Rear ROI maximum height above ground (mm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.savefig(ROOT / "grasp-closing-history.png", dpi=150)
    plt.close(fig)
    center = np.array([0.23, -0.165, 0.025])
    eye = np.array([1.0, -0.45, 0.55])
    eye /= np.linalg.norm(eye)
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)

    def project(points, unused_center, unused_span, width, height, zoom):
        local = points - center
        return np.c_[
            width / 2 + local @ right * height / 0.13,
            height / 2 - local @ up * height / 0.13,
        ], local @ eye

    renderer.project = project
    # Identical camera and frame, including an exact replay of the adjacent pre-change snapshot.
    canvas = Image.new("RGB", (1800, 560))
    for column, index in enumerate((1, 2, 4)):
        canvas.paste(
            renderer.render(cases[index], 80, 600, 560, True), (600 * column, 0)
        )
    canvas.save(ROOT / "grasp-closing-history-frame80.png")
    result = dict(
        roi_vertices=int(roi.sum()),
        physics_equal=True,
        motion_equal=True,
        scope="Historical and adjacent-source replay comparison; no claim all changes are isolated to one causal mechanism",
        runs=records,
    )
    (ROOT / "grasp-closing-history.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
