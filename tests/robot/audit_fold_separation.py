"""Measure actual vertical layer clearance in the saved diagonal fold."""

# ruff: noqa: E402
import json
from pathlib import Path
import sys

sys.path.insert(0, "src")
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vertex_lab.model import Model

root = Path("results/franka-fold-old-normal/release-clearance")
out = root / "separation-audit"
out.mkdir(exist_ok=True)
m = Model.load(root / "model.npz")
q = np.load(root / "trajectory.npz")["q"][-1, : m.soft_vertex_count].astype(float)
tri = m.data["tri_indices"]
rest = m.rest[: len(q)]
mid = (rest[:, :2].min(0) + rest[:, :2].max(0)).sum() / 2
material_side = rest[:, 0] + rest[:, 1] - mid
lower = tri[material_side[tri].mean(1) > 1e-4]
upper_ids = np.flatnonzero(material_side < -0.01)
a, b, c = q[lower[:, 0]], q[lower[:, 1]], q[lower[:, 2]]
e1 = b[:, :2] - a[:, :2]
e2 = c[:, :2] - a[:, :2]
det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
valid = abs(det) > 1e-12
safe = np.where(valid, det, 1)
gaps = []
xy = []
for idx in upper_ids:
    d = q[idx, :2] - a[:, :2]
    u = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / safe
    v = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / safe
    hits = valid & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
    if hits.any():
        z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
        gap = q[idx, 2] - z[hits]
        gaps.append(gap[np.argmin(abs(gap))])
        xy.append(q[idx, :2])
gaps = np.array(gaps) * 1000
xy = np.array(xy)
# A geometric slice intersects triangle edges, without deforming the data.
v = (q[:, 0] - q[:, 1]) / np.sqrt(2)
u = (q[:, 0] + q[:, 1] - mid) / np.sqrt(2)
cut = float(np.median(v))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
s = axes[0].scatter(
    xy[:, 0] * 1000, xy[:, 1] * 1000, c=gaps, s=14, cmap="viridis", vmin=0
)
fig.colorbar(s, ax=axes[0], label="Vertical gap to other half (mm)")
axes[0].set(
    xlabel="x (mm)",
    ylabel="y (mm)",
    title="Saved final geometry: overlapping samples",
    aspect="equal",
)
for t in tri:
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        x, y = t[i], t[j]
        if (v[x] - cut) * (v[y] - cut) < 0:
            f = (cut - v[x]) / (v[y] - v[x])
            pts.append(
                [
                    (u[x] + f * (u[y] - u[x])) * 1000,
                    (q[x, 2] + f * (q[y, 2] - q[x, 2])) * 1000,
                ]
            )
    if len(pts) == 2:
        pts = np.array(pts)
        axes[1].plot(
            pts[:, 0],
            pts[:, 1],
            color="#c04b37" if material_side[t].mean() < 0 else "#2378a7",
            lw=1.5,
        )
axes[1].axhline(0, color="gray", lw=0.6)
axes[1].set(
    xlabel="Across fold (mm)",
    ylabel="z (mm)",
    title="Actual section: red=moving half, blue=other half",
    aspect="equal",
)
fig.savefig(out / "actual-layer-gap.png", dpi=170)
result = {
    "upper_interior_samples": len(upper_ids),
    "overlapping_samples": len(gaps),
    "signed_vertical_gap_mm_quantiles": dict(
        zip(
            ["min", "p25", "median", "p75", "p90", "max"],
            np.quantile(gaps, [0, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
        )
    ),
    "fraction_over_2mm": float(np.mean(gaps > 2)),
    "fraction_over_10mm": float(np.mean(gaps > 10)),
    "section_v_m": cut,
    "definition": "Vertical separation at XY-coincident points in final accepted geometry; closest absolute vertical hit on the opposite material half, excluding 10mm rest diagonal band from samples. This is not a collision-distance or penetration completeness test.",
}
(out / "report.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
