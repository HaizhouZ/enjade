# ruff: noqa: E402
"""Compare recorded solver outputs at common physical frame times."""

import sys

sys.path[:0] = ["src", "scripts"]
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
from vertex_lab.body_model import rotation
import render_grasp_iterations as renderer

root = Path("results/trial-acceptance-ablation")
base = Path("results/motosim-dat-fix/sandwich-20x5")
m = Model.load(base / "model.npz")
n = m.soft_vertex_count
tri = m.data["tri_indices"]
edges = np.unique(
    np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1),
    axis=0,
)
l0 = np.linalg.norm(m.rest[edges[:, 0]] - m.rest[edges[:, 1]], axis=1)
v = m.rest[tri].astype(float)
a0 = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
group = np.r_[
    np.zeros(n, int),
    *[np.full(len(b.points), i + 1, int) for i, b in enumerate(m.bodies)],
]
cases = []
for path, label in [
    (root / "full", "Original full trial step"),
    (root / "backtrack", "Trial residual backtracking"),
]:
    data = np.load(path / "trajectory.npz")
    q = data["q"].astype(float)
    pose = data["pose"]
    length = np.linalg.norm(q[:, edges[:, 0]] - q[:, edges[:, 1]], axis=2) / l0
    v = q[:, tri]
    area = (
        np.linalg.norm(
            np.cross(v[:, :, 1] - v[:, :, 0], v[:, :, 2] - v[:, :, 0]), axis=2
        )
        / a0
    )
    penetration = []
    for x, pp in zip(q, pose):
        depth = 0.0
        for body, p in zip(m.bodies, pp):
            local = (x[:n] - p[:3]) @ rotation(p[3:])
            depth = max(
                depth,
                float(
                    np.minimum(local - body.points.min(0), body.points.max(0) - local)
                    .min(1)
                    .max()
                ),
            )
        penetration.append(depth)
    summary = dict(
        label=label,
        completed_frames=len(q) - 1,
        max_edge_length_ratio=float(length.max()),
        common_frames_0_34_max_edge_length_ratio=float(length[:35].max()),
        final_max_edge_length_ratio=float(length[-1].max()),
        frame11_max_edge_length_ratio=float(length[11].max()) if len(q) > 11 else None,
        min_area_ratio=float(area.min()),
        max_area_ratio=float(area.max()),
        min_cloth_z_m=float(q[:, :n, 2].min()),
        max_vertex_inside_box_m=max(penetration),
        final_cloth_mean_z_m=float(q[-1, :n, 2].mean()),
        geometry_criteria_pass=bool(
            abs(length - 1).max() <= 0.25
            and area.min() >= 0.6
            and area.max() <= 1.5
            and min(q[:, :n, 2].ravel()) >= -2e-5
            and max(penetration) <= 2e-5
        ),
        lower_box_min_z_m=float(q[:, n : n + 8, 2].min()),
        upper_box_min_z_m=float(q[:, n + 8 :, 2].min()),
        upper_box_start_end_z_m=[float(pose[0, 1, 2]), float(pose[-1, 1, 2])],
        upper_box_start_end_xy_m=pose[[0, -1], 1, :2].tolist(),
        scope="Vertex-inside-box only; not complete triangle intersection proof. Finite execution is not physical success.",
    )
    (path / "comparison-metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (path / "comparison-frames.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "time_s",
                "max_edge_ratio",
                "p95_edge_ratio",
                "median_edge_ratio",
                "min_area_ratio",
                "max_area_ratio",
                "min_z_m",
                "max_vertex_inside_box_m",
            ]
        )
        for i in range(len(q)):
            w.writerow(
                [
                    i,
                    i * 0.01,
                    length[i].max(),
                    np.quantile(length[i], 0.95),
                    np.median(length[i]),
                    area[i].min(),
                    area[i].max(),
                    q[i, :n, 2].min(),
                    penetration[i],
                ]
            )
    cases.append(
        dict(
            q=q,
            tri=m.surface_triangles,
            group=group,
            run_id=label,
            sweeps=20,
            summary=dict(substeps=1),
            metrics=[dict(cloth_max_z_mm=0, negative_tets=0)] * len(q),
            label=label,
            length=length,
            area=area,
            penetration=penetration,
            statistics=summary,
        )
    )

fig, axs = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
colors = ["#bd4242", "#287ca5", "#de9b25"]
for case, color in zip(cases, colors):
    x = np.arange(len(case["q"]))
    axs[0, 0].semilogy(x, case["length"].max(1), label=case["label"], color=color)
    axs[0, 1].plot(x, np.quantile(case["length"], 0.95, axis=1), color=color)
    axs[1, 0].plot(x, case["q"][:, :n, 2].min(1) * 1000, color=color)
    axs[1, 1].plot(x, np.array(case["penetration"]) * 1000, color=color)
for ax, title, ylabel in zip(
    axs.flat,
    [
        "Maximum stretch",
        "95th-percentile stretch",
        "Cloth minimum height",
        "Cloth vertices inside boxes",
    ],
    ["Edge length / rest (log)", "Edge length / rest", "z (mm)", "Maximum depth (mm)"],
):
    ax.set(xlabel="Physical frame (dt=0.01 s)", ylabel=ylabel, title=title)
    ax.grid(alpha=0.2)
    ax.axvline(11, color="gray", ls=":", alpha=0.6)
axs[0, 0].legend(fontsize=9)
fig.suptitle(
    "Same frame-10 snapshot | 20x5 PCG + RF | same DAT, AL, materials and dynamic boxes"
)
fig.savefig(root / "comparison.png", dpi=170)
plt.close(fig)

# Same fixed camera, cropped after large blow-up in the failed baseline panel.
eye = np.array([0.8, -1.5, 0.85])
eye /= np.linalg.norm(eye)
right = np.cross([0, 0, 1], eye)
right /= np.linalg.norm(right)
up = np.cross(eye, right)
center = np.array([0, 0, 0.032])
span = 0.14


def project(points, unused_center, unused_span, w, h, zoom):
    local = points - center
    return np.c_[
        w / 2 + local @ right * h / span, h * 0.55 - local @ up * h / span
    ], local @ eye


renderer.project = project
renderer.COLORS = np.array([[63, 151, 194], [190, 121, 72], [144, 114, 180]], float)


def panel(case, frame, w=600, h=580):
    i = min(frame, len(case["q"]) - 1)
    im = renderer.render(case, i, w, h, True)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, 95), fill="#152433")
    d.text((12, 9), case["label"], font=renderer.font(20), fill="white")
    d.text(
        (12, 38),
        f"Frame {i} | t={i * 0.01:.2f}s | max edge/rest={case['length'][i].max():.3f}",
        font=renderer.font(16),
        fill="white",
    )
    d.text(
        (12, 67),
        "Blue: cloth | brown: lower box | purple: upper box",
        font=renderer.font(13),
        fill="#cad9e5",
    )
    d.rectangle((0, h - 32, w, h), fill="white")
    d.text(
        (12, h - 26),
        "Same fixed scale | 10x slow motion + impact pause",
        font=renderer.font(14),
        fill="#152433",
    )
    if frame > i:
        d.rectangle((5, 100, w - 5, 156), fill="#ffdddd")
        d.text(
            (12, 106),
            f"STOPPED: frame {i + 1} failed",
            font=renderer.font(20),
            fill="#aa2222",
        )
        d.text(
            (12, 133),
            "Last saved state held; no further simulation",
            font=renderer.font(14),
            fill="#aa2222",
        )
    return im


w, h = 1200, 580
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
        str(root / "comparison.mp4"),
    ],
    stdin=subprocess.PIPE,
)
try:
    for frame in range(max(len(c["q"]) for c in cases)):
        im = Image.new("RGB", (w, h))
        for j, c in enumerate(cases):
            im.paste(panel(c, frame), (j * 600, 0))
        for _ in range(25 if frame in (10, 11) else 3):
            proc.stdin.write(np.asarray(im).tobytes())
finally:
    proc.stdin.close()
assert proc.wait() == 0
for frame in [10, 11, 20, 100]:
    im = Image.new("RGB", (w, h))
    for j, c in enumerate(cases):
        im.paste(panel(c, frame), (j * 600, 0))
    im.save(root / f"frame-{frame:03d}.png")
(root / "comparison.json").write_text(
    json.dumps([c["statistics"] for c in cases], indent=2) + "\n"
)
print(json.dumps([c["statistics"] for c in cases], indent=2))

traces = [
    json.loads((root / mode / "outer-trace.json").read_text())
    for mode in ("full", "backtrack")
]
fig, axs = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
for case, trace, color in zip(cases, traces, colors):
    impact = [r for r in trace if r["frame"] == 11]
    outer = [r["outer"] for r in impact]
    axs[0, 0].semilogy(
        outer,
        [r["accepted_before_AL"]["soft_rhs_N"] for r in impact],
        color=color,
        label=case["label"] + " before AL",
    )
    axs[0, 0].semilogy(
        outer,
        [r["after_AL"]["soft_rhs_N"] for r in impact],
        color=color,
        ls=":",
        label=case["label"] + " after AL",
    )
    axs[0, 1].semilogy(
        outer,
        [r["anchor_shape"]["max_edge_ratio"] for r in impact],
        color=color,
        label=case["label"],
    )
    valid = [r for r in trace if "trial_anchor_max_m" in r]
    axs[1, 0].plot(
        [r["frame"] + (r["outer"] - 1) / 20 for r in valid],
        [r["trial_anchor_max_m"] * 1000 for r in valid],
        color=color,
    )
trace = traces[1]
frames = sorted(set(r["frame"] for r in trace))
axs[1, 1].plot(
    frames,
    [np.mean([r["alpha"] for r in trace if r["frame"] == f]) for f in frames],
    color=colors[1],
    label="Mean accepted alpha",
)
axs[1, 1].set_ylim(0, 1)
for ax, title, xlabel, ylabel in zip(
    axs.flat,
    [
        "Frame 11: true soft RHS",
        "Frame 11: accepted anchor stretch",
        "Trial-anchor separation",
        "Backtracking accepted step",
    ],
    ["Outer", "Outer", "Frame", "Frame"],
    [
        "Force residual norm (N)",
        "Max edge / rest",
        "Max vertex gap (mm)",
        "Step fraction",
    ],
):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.2)
axs[0, 0].legend(fontsize=8)
axs[0, 1].legend(fontsize=9)
fig.suptitle(
    "Trial acceptance ablation | no zero-step rejection | residual reduction is not a physical validity certificate"
)
fig.savefig(root / "residual-analysis.png", dpi=170)
plt.close(fig)
assert all(
    r["accepted_before_AL"]["merit"] <= (1 - 1e-4 * r["alpha"]) * r["initial_merit"]
    for r in traces[1]
)
q_original = np.load(base / "trajectory.npz")["q"]
np.testing.assert_array_equal(cases[0]["q"], q_original[: len(cases[0]["q"])])
extra = dict(
    full_baseline_all_frames_bitwise=True,
    backtrack_merit_acceptance_all_pass=True,
    backtrack_alpha_min=min(r["alpha"] for r in traces[1]),
    backtrack_mean_trial_evaluations=float(np.mean([r["trials"] for r in traces[1]])),
    backtrack_zero_steps=sum(r["alpha"] == 0 for r in traces[1]),
    backtrack_max_trial_anchor_gap_m=max(r["trial_anchor_max_m"] for r in traces[1]),
    backtrack_final_trial_anchor_gap_m=traces[1][-1]["trial_anchor_max_m"],
)
(root / "verification.json").write_text(json.dumps(extra, indent=2) + "\n")
print(json.dumps(extra, indent=2))
