"""Measure the rear-finger cloth crest during closing, using saved trajectories."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/contact-persistence")
CASES = [
    ("moving-plane-fused-grasp", "Current: 5 inner"),
    ("oscillation-no-damping", "Contact damping = 0"),
    ("oscillation-no-unloaded-curvature", "No zero-force curvature"),
    ("oscillation-no-far-retention", "No far-contact retention"),
    ("oscillation-combined", "Both persistence ablations"),
]


def region(rest):
    return (
        (rest[..., 0] >= 0.24)
        & (rest[..., 0] <= 0.29)
        & (rest[..., 1] >= -0.1503)
        & (rest[..., 1] <= -0.0902)
    )


def main():
    baseline = ROOT / CASES[0][0]
    model = np.load(baseline / "model.npz")
    rest = model["rest"].astype(float) / 100
    group = np.load(baseline / "motion.npz")["group"]
    roi = region(rest) & (group == 0)
    triangles = model["tri_indices"]
    triangles = triangles[(group[triangles] == 0).all(1)]
    triangles = triangles[region(rest[triangles].mean(1))]
    x = rest[triangles, :2]
    inverse = np.linalg.inv(np.stack((x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=-1))
    fig, axs = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    records = []
    runs = [(ROOT / folder / "trajectory.npz", label) for folder, label in CASES]
    runs.append((baseline / "branch-f50-inner20.npz", "20 inner from frame 50"))
    for path, label in runs:
        q = np.load(path)["q"].astype(float) / 100
        frames = np.arange(45, 106)
        crest = q[frames][:, roi, 2].max(1) * 1000
        x = q[frames][:, triangles]
        deformation = (
            np.stack((x[:, :, 1] - x[:, :, 0], x[:, :, 2] - x[:, :, 0]), axis=-1)
            @ inverse
        )
        small_stretch = np.linalg.svd(deformation, compute_uv=False)[..., -1]
        compression = 100 * (1 - np.median(small_stretch, axis=1))
        axs[0].plot(frames, crest, label=label)
        axs[1].plot(frames, compression, label=label)
        records.append(
            dict(
                label=label,
                source=str(path),
                max_height_64_105_mm=float(crest[frames >= 64].max()),
                samples=[
                    dict(
                        frame=int(f),
                        height_mm=float(h),
                        median_principal_compression_percent=float(c),
                    )
                    for f, h, c in zip(frames, crest, compression, strict=True)
                    if f in (50, 60, 64, 70, 80, 100, 105)
                ],
            )
        )
    axs[0].set(ylabel="Local maximum height above ground (mm)")
    axs[1].set(ylabel="1 - median smallest principal stretch (%)", xlabel="Frame")
    for ax in axs:
        ax.axvline(64, color="gray", ls=":", label="Closing stops")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Cloth behind right finger during closing; lifting has not started")
    fig.savefig(ROOT / "grasp-closing-ablation.png", dpi=150)
    plt.close(fig)
    result = dict(
        scope="Closing-stage rear crest neighborhood; provisional spatial ROI, not a user-confirmed material patch or a converged physical reference",
        rest_roi_m=dict(x=[0.24, 0.29], y=[-0.1503, -0.0902]),
        vertices=int(roi.sum()),
        triangles=len(triangles),
        runs=records,
    )
    (ROOT / "grasp-closing-summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
