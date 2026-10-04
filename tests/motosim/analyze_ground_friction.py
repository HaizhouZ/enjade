"""Compare current-code ground-friction runs with identical remaining inputs."""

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
from grasp_input import verify_saved_input

ROOT = Path("results/contact-persistence")
RUNS = [ROOT / "ground-friction-020-control", ROOT / "ground-friction-070-grasp"]


def main():
    configs = [json.loads((p / "run-config.json").read_text()) for p in RUNS]
    assert configs[0]["code"] == configs[1]["code"]
    assert configs[0]["implementation"] == configs[1]["implementation"]
    assert configs[0]["solver"] == configs[1]["solver"]
    effective = [c["effective"] for c in configs]
    for key in ["array_sha256", "motion_array_sha256", "material_values"]:
        assert effective[0][key] == effective[1][key]
    for key in ["contact_model_units", "contact_SI"]:
        a, b = [dict(e[key]) for e in effective]
        assert a.pop("plane_friction") == 0.2 and b.pop("plane_friction") == 0.7
        assert a == b
    model = np.load(RUNS[0] / "model.npz")
    motion = np.load(RUNS[0] / "motion.npz")
    rest = model["rest"] / 100
    group = motion["group"]
    roi = (
        (group == 0)
        & (rest[:, 0] >= 0.24)
        & (rest[:, 0] <= 0.29)
        & (rest[:, 1] >= -0.1503)
        & (rest[:, 1] <= -0.0902)
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    cases = []
    records = []
    for mu, path in zip([0.2, 0.7], RUNS):
        report = json.loads((path / "report.json").read_text())
        verify_saved_input(path, report)
        assessment = json.loads((path / "assessment.json").read_text())
        q = np.load(path / "trajectory.npz")["q"].astype(float) / 100
        assert len(q) == 205
        heights = q[:, roi, 2].max(1) * 1000
        normal = np.asarray([r["normal_force_sum_N"] for r in report["rows"]])
        records.append(
            dict(
                ground_friction=mu,
                rear_height_f64_mm=float(heights[64]),
                rear_height_f80_mm=float(heights[80]),
                rear_peak_45_105_mm=float(heights[45:106].max()),
                rear_peak_64_105_mm=float(heights[64:106].max()),
                normal_force_f204_N=normal[-1].tolist(),
                assessment=assessment,
            )
        )
        axes[0].plot(np.arange(40, 106), heights[40:106], label=f"Ground friction {mu}")
        axes[1].plot(np.arange(1, 205), normal.sum(1), label=f"Ground friction {mu}")
        cases.append(
            dict(
                q=q,
                tri=model["tri_indices"],
                group=group,
                run_id="r1",
                sweeps=20,
                summary=dict(
                    substeps=1, display_label=f"Ground friction {mu} | 20 x 5 RF"
                ),
                metrics=report["rows"],
            )
        )
    axes[0].set(
        xlabel="Frame", ylabel="Rear ROI height (mm)", title="Closing-stage rear arch"
    )
    axes[1].set(
        xlabel="Frame",
        ylabel="Both fingers: sum normal load (N)",
        title="Finger-cloth contact loads",
    )
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.savefig(RUNS[1] / "friction-comparison.png", dpi=160)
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
    for frame in [60, 80]:
        canvas = Image.new("RGB", (1440, 640))
        for i, case in enumerate(cases):
            canvas.paste(renderer.render(case, frame, 720, 640, True), (720 * i, 0))
        canvas.save(RUNS[1] / f"friction-comparison-frame{frame}.png")
    result = dict(
        same_implementation=True,
        only_physical_difference="plane_friction",
        roi_vertices=int(roi.sum()),
        runs=records,
    )
    (RUNS[1] / "friction-comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
