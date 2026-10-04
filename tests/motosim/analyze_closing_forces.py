"""Compare closing budgets and force/model mismatch without declaring ground truth."""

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
from analyze_grasp_oscillation import region

ROOT = Path("results/contact-persistence")
CASES = [
    ("moving-plane-fused-grasp", "20 outer x 5 inner"),
    ("closing-current-20x20", "20 outer x 20 inner"),
    ("closing-current-80x5", "80 outer x 5 inner"),
    ("closing-current-80x20", "80 outer x 20 inner"),
]


def main():
    base = ROOT / CASES[0][0]
    model = np.load(base / "model.npz")
    motion = np.load(base / "motion.npz")
    rest = model["rest"].astype(float) / 100
    group = motion["group"]
    roi = (group == 0) & region(rest)
    tri = model["tri_indices"]
    selected = (group[tri] == 0).all(1) & region(rest[tri].mean(1))
    tri = tri[selected]
    x = rest[tri, :2]
    inv = np.linalg.inv(np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]], axis=-1))
    mu, lam = model["tri_materials"][selected, :2].astype(float).T
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    rows, cases = [], []
    for folder, label in CASES:
        p = ROOT / folder
        report = json.loads((p / "report.json").read_text())
        assert (
            report["model_physics_sha256"]
            == "9959d822bdf9ef5122140780b293c59710747f37055f15ddce63a580de67358a"
        )
        for key in motion.files:
            np.testing.assert_array_equal(np.load(p / "motion.npz")[key], motion[key])
        d = np.load(p / "trajectory.npz")
        q, t = d["q"][:106].astype(float) / 100, d["trial"][:106].astype(float) / 100
        frames = np.arange(45, 106)
        h = q[frames][:, roi, 2].max(1) * 1000
        x = q[frames][:, tri]
        f = np.stack([x[:, :, 1] - x[:, :, 0], x[:, :, 2] - x[:, :, 0]], axis=-1) @ inv
        sigma = np.linalg.svd(f, compute_uv=False)
        j = sigma.prod(-1)
        # Exact elastic membrane force law P=mu F+s J F C^-1, not the PSD tangent.
        stress = (
            mu[None, :, None] + (((mu + lam) * (j - 1) - mu) * j)[..., None] / sigma**2
        )
        low = stress.min(-1)
        compression = 100 * (1 - np.median(sigma[:, :, -1], axis=1))
        ax[0, 0].plot(frames, h, label=label)
        ax[0, 1].plot(frames, compression, label=label)
        rows.append(
            dict(
                label=label,
                source=str(p),
                roi_peak_mm=float(h[frames >= 64].max()),
                roi_frame_end_gap_max_mm=float(
                    np.linalg.norm(q[45:, roi] - t[45:, roi], axis=-1).max() * 1000
                ),
                samples=[
                    dict(
                        frame=int(fr),
                        height_mm=float(h[k]),
                        compression_percent=float(compression[k]),
                        median_min_elastic_PK2_N_m=float(np.median(low[k])),
                        negative_stress_fraction=float(np.mean(low[k] < 0)),
                    )
                    for k, fr in enumerate(frames)
                    if fr in (50, 60, 64, 70, 80, 105)
                ],
            )
        )
        cases.append(
            dict(
                q=q,
                tri=model["tri_indices"],
                group=group,
                run_id="r1",
                sweeps=report["outer"],
                summary=dict(substeps=1, display_label=label),
                metrics=report["rows"],
            )
        )
    force = json.loads((base / "closing-forces.json").read_text())
    last = [r for r in force["rows"] if r["outer"] == 20]
    frames = [r["frame"] for r in last]
    for field, label in [
        ("linear_residual_roi", "Linear residual"),
        ("nonlinear_after_step_roi", "Recomputed nonlinear residual"),
    ]:
        ax[1, 0].plot(frames, [r[field]["l2_N"] for r in last], marker="o", label=label)
    for component in ("membrane", "bending", "contact"):
        ax[1, 0].plot(
            frames,
            [r["model_mismatch_roi"][component]["l2_N"] for r in last],
            ls="--",
            label=f"{component}: force-model mismatch",
        )
    high = json.loads((ROOT / CASES[-1][0] / "closing-forces.json").read_text())
    hr = [r for r in high["rows"] if r["frame"] == 80]
    ax[1, 1].plot(
        [r["outer"] for r in hr],
        [r["rhs_roi"]["l2_N"] for r in hr],
        label="80x20: outer-entry residual",
    )
    ax[1, 1].plot(
        [r["outer"] for r in hr],
        [r["ground_roi"]["l2_N"] for r in hr],
        label="80x20: ground force norm",
    )
    ax[0, 0].set(ylabel="Rear ROI maximum height (mm)", xlabel="Frame")
    ax[0, 1].set(ylabel="Median principal compression (%)", xlabel="Frame")
    ax[1, 0].set(ylabel="Force norm in rear ROI (N)", xlabel="Frame (20x5, last outer)")
    ax[1, 1].set(ylabel="Force norm in rear ROI (N)", xlabel="Outer (frame 80)")
    for a in ax.ravel():
        a.grid(alpha=0.25)
        a.legend(fontsize=8)
    for a in ax[0]:
        a.axvline(64, color="gray", ls=":")
    fig.suptitle(
        "Closing arch: same physics, different solver budgets; no converged reference"
    )
    fig.savefig(ROOT / "closing-current-diagnosis.png", dpi=150)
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
    canvas = Image.new("RGB", (1600, 1040))
    for k, case in enumerate(cases):
        canvas.paste(
            renderer.render(case, 80, 800, 520, True), (800 * (k % 2), 520 * (k // 2))
        )
    canvas.save(ROOT / "closing-current-budgets-frame80.png")
    historical = []
    historical_canvas = Image.new("RGB", (1800, 560))
    folders = [
        ("closing-b429", "Earliest committed PCG+RF (b429)"),
        ("closing-f6", "Deterministic PCG+RF (f6)"),
        ("moving-plane-fused-grasp", "Current PCG+RF"),
        ("closing-b429-repeat", "b429 repeat"),
    ]
    for index, (folder, label) in enumerate(folders):
        path = ROOT / folder
        saved_model = np.load(path / "model.npz")
        for key in model.files:
            if key != "metadata":
                np.testing.assert_array_equal(saved_model[key], model[key])
        old_meta = json.loads(str(saved_model["metadata"]))
        new_meta = json.loads(str(model["metadata"]))
        assert old_meta["contact"] == new_meta["contact"]
        for key in motion.files:
            np.testing.assert_array_equal(
                np.load(path / "motion.npz")[key], motion[key]
            )
        report = json.loads((path / "report.json").read_text())
        assert (report["outer"], report["inner"], report["rf"], report["dt"]) == (
            20,
            5,
            True,
            1 / 120,
        )
        q = np.load(path / "trajectory.npz")["q"][:106].astype(float) / 100
        historical.append(
            dict(
                label=label,
                source=str(path),
                roi_peak_mm=float(q[64:, roi, 2].max() * 1000),
                height_f80_mm=float(q[80, roi, 2].max() * 1000),
                physics_equal=True,
            )
        )
        if index < 3:
            case = dict(
                q=q,
                tri=model["tri_indices"],
                group=group,
                run_id="r1",
                sweeps=20,
                summary=dict(substeps=1, display_label=label),
                metrics=report["rows"],
            )
            historical_canvas.paste(
                renderer.render(case, 80, 600, 560, True), (600 * index, 0)
            )
    historical_canvas.save(ROOT / "closing-earliest-pcg-frame80.png")
    result = dict(
        scope="143-vertex provisional rear region; physical inputs identical; all rest triangle stresses use actual membrane law; no exact reference",
        runs=rows,
        historical=historical,
        baseline_force_rows=last,
        high_budget_last_outers=hr[-8:],
    )
    (ROOT / "closing-current-diagnosis.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
