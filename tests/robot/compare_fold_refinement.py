"""Compare saved fold trajectories at identical material-space sample points."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from scipy.spatial import cKDTree
from vertex_lab.model import Model


def comparison(coarse, fine):
    cm, fm = [Model.load(p / "model.npz") for p in (coarse, fine)]
    cr = cm.rest[: cm.soft_vertex_count, :2].astype(float)
    fr = fm.rest[: fm.soft_vertex_count, :2].astype(float)
    triangles = fm.data["tri_indices"]
    ftri = fr[triangles]
    _, candidates = cKDTree(ftri.mean(1)).query(cr, k=12)
    chosen, weights = [], []
    for point, indices in zip(cr, candidates):
        t = ftri[indices]
        matrix = np.stack((t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=-1)
        uv = np.linalg.solve(matrix, (point - t[:, 0])[..., None])[..., 0]
        bary = np.c_[1 - uv.sum(1), uv]
        valid = np.flatnonzero(bary.min(1) >= -1e-5)
        if not len(valid):
            raise ValueError("Reference meshes do not cover the same material domain")
        j = valid[0]
        chosen.append(triangles[indices[j]])
        weights.append(bary[j])
    cq, fq = [np.load(p / "trajectory.npz")["q"] for p in (coarse, fine)]
    assert len(cq) == len(fq)
    reconstructed = np.einsum(
        "fvkc,vk->fvc", fq[:, np.array(chosen)], np.array(weights)
    )
    delta = (cq[:, : len(cr)] - reconstructed) * 1000
    area = np.zeros(len(cr))
    for t, a in zip(cm.data["tri_indices"], cm.data["tri_areas"]):
        area[t] += a / 3
    rms = np.sqrt(np.einsum("fv,v->f", (delta**2).sum(2), area) / area.sum())
    normalized = area / area.sum()
    shift = np.einsum("fvc,v->fc", delta, normalized)
    centered = delta - shift[:, None, :]
    centered_rms = np.sqrt(np.einsum("fvc,v->f", centered**2, normalized))
    horizontal = np.sqrt(np.einsum("fvc,v->f", delta[:, :, :2] ** 2, normalized))
    vertical = np.sqrt(np.einsum("fv,v->f", delta[:, :, 2] ** 2, normalized))
    patch = (abs(cr[:, 0] - 0.22) < 0.016) & (abs(cr[:, 1] + 0.17525) < 0.02)
    patch_weights = area[patch] / area[patch].sum()
    patch_delta = np.einsum("fvc,v->fc", delta[:, patch], patch_weights)
    cp, fp = [np.load(p / "trajectory.npz")["pose"] for p in (coarse, fine)]
    hand_delta = (cp[:, 7, :3] - fp[:, 7, :3]) * 1000
    first_above = {
        str(limit): int(np.flatnonzero(rms > limit)[0]) if np.any(rms > limit) else None
        for limit in (1, 5, 10, 20)
    }
    timeline = []
    for frame in (0, 60, 120, 180, 240, 300, 360, 420, 480, 600):
        timeline.append(
            dict(
                frame=frame,
                time_s=frame / 120,
                rms_mm=float(rms[frame]),
                centroid_shift_mm=shift[frame].tolist(),
                translation_norm_mm=float(np.linalg.norm(shift[frame])),
                centered_rms_mm=float(centered_rms[frame]),
                horizontal_rms_mm=float(horizontal[frame]),
                vertical_rms_mm=float(vertical[frame]),
                hand_position_difference_mm=float(np.linalg.norm(hand_delta[frame])),
                grasp_patch_difference_mm=float(np.linalg.norm(patch_delta[frame])),
                grasp_patch_relative_hand_difference_mm=float(
                    np.linalg.norm(patch_delta[frame] - hand_delta[frame])
                ),
            )
        )
    reports = [json.loads((p / "report.json").read_text()) for p in (coarse, fine)]
    return {
        "first_rms_above_mm_frame": first_above,
        "decomposition_timeline": timeline,
        "coarse": str(coarse),
        "fine": str(fine),
        "final_material_position_rms_mm": float(rms[-1]),
        "trajectory_max_material_position_rms_mm": float(rms.max()),
        "trajectory_mean_material_position_rms_mm": float(rms.mean()),
        "rms_mm_by_frame": rms.tolist(),
        "peak_stretch": [r["peak_stretch"] for r in reports],
        "final_max_z_mm": [r["rows"][-1]["cloth_max_z_m"] * 1000 for r in reports],
        "final_p99_stretch": [r["rows"][-1]["p99_stretch"] for r in reports],
        "definition": "Fine accepted positions reconstructed in their actual rest triangles at coarse material vertices, rest-area-weighted RMS. No rigid alignment. Includes finite-budget and contact sampling effects, not an error against ground truth.",
    }


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    result = {
        key: comparison(a.root / ("grid41" + suffix), a.root / ("grid75" + suffix))
        for key, suffix in [("legacy", "-legacy"), ("area", "")]
    }
    (a.root / "comparison.json").write_text(json.dumps(result, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for key, row in result.items():
        y = row["rms_mm_by_frame"]
        ax.plot(np.arange(len(y)) / 120, y, label=key)
    ax.set(
        xlabel="Time (s)",
        ylabel="41 vs 75 material-position RMS (mm)",
        title="Fixed material, dt, 20 x 5 + RF",
    )
    ax.legend()
    fig.savefig(a.root / "refinement.png", dpi=150)
    print(
        json.dumps(
            {
                k: {a: b for a, b in v.items() if a != "rms_mm_by_frame"}
                for k, v in result.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
