# ruff: noqa: E402
"""Render measured anchors and impact-outer diagnostics; never run the solver."""

import sys

sys.path[:0] = ["src", "scripts"]
import argparse
import csv
import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vertex_lab.model import Model
from render_grasp_iterations import font

ap = argparse.ArgumentParser(__doc__)
ap.add_argument("directory", type=Path)
a = ap.parse_args()
p = a.directory
m = Model.load(p / "model.npz")
meta = json.loads((p / "run.json").read_text())
q = np.load(p / "trajectory.npz")["q"].astype(float) / m.units_per_meter
n = m.soft_vertex_count
tri = m.data["tri_indices"]
faces = m.surface_triangles
edges = np.unique(
    np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1),
    axis=0,
)
l0 = np.linalg.norm(q[0, edges[:, 1]] - q[0, edges[:, 0]], axis=1)
v0 = q[0, tri]
a0 = np.linalg.norm(np.cross(v0[:, 1] - v0[:, 0], v0[:, 2] - v0[:, 0]), axis=1)


def geometry(x):
    lengths = np.linalg.norm(x[:, edges[:, 1]] - x[:, edges[:, 0]], axis=-1) / l0
    v = x[:, tri]
    area = (
        np.linalg.norm(
            np.cross(v[:, :, 1] - v[:, :, 0], v[:, :, 2] - v[:, :, 0]), axis=-1
        )
        / a0
    )
    return lengths, area


stretch, area = geometry(q)
rows = json.loads((p / "residual-frame11.json").read_text())["rows"]
outer_data = np.load(p / "residual-frame11.npz")
tq = outer_data["trial_after"].astype(float) / m.units_per_meter
aq = outer_data["anchor_after"].astype(float) / m.units_per_meter
tl, ta = geometry(tq)
al, aa = geometry(aq)
with (p / "shape-by-frame.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "frame",
            "time_s",
            "max_edge_length_ratio",
            "p95_edge_length_ratio",
            "median_edge_length_ratio",
            "min_area_ratio",
            "max_area_ratio",
        ]
    )
    for i in range(len(q)):
        writer.writerow(
            [
                i,
                i * meta["dt"],
                stretch[i].max(),
                np.quantile(stretch[i], 0.95),
                np.median(stretch[i]),
                area[i].min(),
                area[i].max(),
            ]
        )
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
)
fig, axs = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
frames = np.arange(len(q))
ax = axs[0, 0]
for values, label in [
    (stretch.max(1), "Maximum"),
    (np.quantile(stretch, 0.95, axis=1), "95th percentile"),
    (np.median(stretch, axis=1), "Median"),
]:
    ax.plot(frames, values, label=label)
ax.axhline(1, color="gray", ls=":")
ax.axvline(11, color="#bc3434", ls="--", label="Impact frame 11")
ax.set(
    xlabel="Accepted frame",
    ylabel="Edge length / rest length",
    title="A. Actual accepted cloth deformation",
)
ax.legend(fontsize=9)
ax = axs[0, 1]
ax.semilogy(frames, area.max(1), label="Maximum area ratio")
ax.semilogy(frames, area.min(1), label="Minimum area ratio")
ax.axvline(11, color="#bc3434", ls="--")
ax.axhline(1, color="gray", ls=":")
ax.set(
    xlabel="Accepted frame",
    ylabel="Triangle area / rest area (log)",
    title="B. Stretching and collapse of accepted triangles",
)
ax.legend()
outer = np.arange(1, len(rows) + 1)
ax = axs[1, 0]
for k, label in [
    ("linear_residual", "After linear solve"),
    ("nonlinear_before_mesh_dual", "True RHS after trial step"),
    ("nonlinear_after_mesh_dual", "True RHS after mesh AL"),
]:
    ax.semilogy(outer, [r[k]["l2_N"] for r in rows], marker=".", label=label)
ax.set(
    xlabel="Outer within frame 11",
    ylabel="Soft force residual L2 (N, log)",
    title="C. Residual regeneration within the impact frame",
)
ax.legend(fontsize=9)
ax = axs[1, 1]
ax.plot(outer, tl.max(1), marker=".", label="Trial after outer")
ax.plot(outer, al.max(1), marker=".", label="Anchor after DAT")
ax.axhline(stretch[10].max(), color="gray", ls=":", label="Frame 10 anchor")
ax.set(
    xlabel="Outer within frame 11",
    ylabel="Maximum edge length / rest length",
    title="D. Does trial distortion reach the accepted anchor?",
)
ax.legend(fontsize=9)
for ax in axs.flat:
    ax.grid(alpha=0.2)
fig.suptitle(
    "Cloth sandwich | 20 outer x 5 PCG + RF | dt=0.01 s | all duplicate contacts retained",
    fontsize=14,
)
fig.savefig(p / "overshoot-analysis.png", dpi=180)
plt.close(fig)

# Fixed orthographic cameras; all coordinates below are measured, with no interpolation.
eye = np.array([0.8, -1.5, 0.85])
eye /= np.linalg.norm(eye)
right = np.cross([0, 0, 1], eye)
right /= np.linalg.norm(right)
up = np.cross(eye, right)
basis = np.stack([right, up, eye], axis=1)
groups = np.r_[
    np.zeros(n, int), *[np.full(len(b.points), i + 1) for i, b in enumerate(m.bodies)]
]
colors = np.array([[63, 151, 194], [190, 121, 72], [144, 114, 180]])


def camera(x):
    projected = x @ basis
    lo, hi = projected.min((0, 1)), projected.max((0, 1))
    return (lo + hi) / 2, max(hi[0] - lo[0], (hi[1] - lo[1]) * 1.4) * 1.2


close = camera(q[:15])
wide = camera(q)


def render(x, cam, title, subtitle, width=720, height=640):
    center, span = cam
    projected = x @ basis - center
    scale = min(width * 0.86 / span, (height - 160) * 1.4 / span)
    xy = np.c_[
        width / 2 + projected[:, 0] * scale, (height + 50) / 2 - projected[:, 1] * scale
    ]
    im = Image.new("RGB", (width, height), "#edf1f4")
    draw = ImageDraw.Draw(im)
    for j in np.argsort(projected[faces, 2].mean(1)):
        ids = faces[j]
        pts = [tuple(v) for v in xy[ids]]
        body = int(groups[ids[0]])
        draw.polygon(
            pts,
            fill=tuple(colors[body]),
            outline="#2c6681" if body == 0 else "#64515e",
            width=1,
        )
    draw.rectangle((0, 0, width, 92), fill="#152433")
    draw.text((14, 10), title, font=font(21), fill="white")
    draw.text((14, 44), subtitle, font=font(16), fill="white")
    draw.text(
        (14, 69),
        "Blue: cloth | brown: lower box | purple: upper box",
        font=font(14),
        fill="#cad9e5",
    )
    # Actual 20 mm reference length; no displacement amplification.
    bar = int(0.02 * scale)
    draw.line((20, height - 28, 20 + bar, height - 28), fill="#152433", width=3)
    draw.text((20, height - 52), "20 mm", font=font(14), fill="#152433")
    return im


w, h = 1440, 640
proc = subprocess.Popen(
    [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(p / "overshoot-anchor-video.mp4"),
    ],
    stdin=subprocess.PIPE,
)
try:
    for i, x in enumerate(q):
        canvas = Image.new("RGB", (w, h))
        subtitle = f"Frame {i:02d}/{len(q) - 1} | t={i * meta['dt']:.2f}s | max edge/rest={stretch[i].max():.2f}"
        canvas.paste(
            render(x, close, "Accepted anchor - fixed impact camera", subtitle), (0, 0)
        )
        canvas.paste(
            render(x, wide, "Accepted anchor - full trajectory camera", subtitle),
            (720, 0),
        )
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((w - 480, h - 28, w, h), fill="white")
        draw.text(
            (w - 474, h - 24),
            "10x slow motion; no interpolated positions",
            font=font(15),
            fill="#152433",
        )
        if i == len(q) - 1:
            draw.text(
                (735, 100),
                "STOP: frame 35 rejected by PCG diagnostic",
                font=font(20),
                fill="#b32929",
            )
        for _ in range(30 if i in (0, 10, 11, len(q) - 1) else 3):
            proc.stdin.write(np.asarray(canvas).tobytes())
finally:
    proc.stdin.close()
assert proc.wait() == 0
sheet = Image.new("RGB", (1800, 560))
for j, i in enumerate([10, 11, 12]):
    sheet.paste(
        render(
            q[i],
            close,
            f"Accepted frame {i}",
            f"max edge/rest={stretch[i].max():.2f}",
            600,
            560,
        ),
        (600 * j, 0),
    )
sheet.save(p / "impact-shapes.png")
summary = dict(
    accepted_frames=[0, len(q) - 1],
    failed_frame=35,
    dt=meta["dt"],
    frame10_max_length_ratio=float(stretch[10].max()),
    frame11_max_length_ratio=float(stretch[11].max()),
    frame11_p95_length_ratio=float(np.quantile(stretch[11], 0.95)),
    frame11_median_length_ratio=float(np.median(stretch[11])),
    frame11_area_range=[float(area[11].min()), float(area[11].max())],
    outer_anchor_max_length_ratio=al.max(1).tolist(),
    outer_trial_max_length_ratio=tl.max(1).tolist(),
    scope="Observational temporal alignment, not a causal ablation; accepted anchors separate from trial.",
)
(p / "visual-analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
