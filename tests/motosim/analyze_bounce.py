# ruff: noqa: E402
"""Compare saved accepted sandwich motion; never rerun or alter a solver."""

import sys

sys.path[:0] = ["src", "scripts", "tests/motosim"]
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from vertex_lab.model import Model
from vertex_lab.body_model import rotation
from render_depth import render


def inspect(path):
    model = Model.load(path / "model.npz")
    saved = np.load(path / "trajectory.npz")
    q, pose, dt = saved["q"].astype(float), saved["pose"], float(saved["dt"])
    n, tri = model.soft_vertex_count, model.data["tri_indices"]
    edges = np.unique(
        np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1),
        axis=0,
    )
    lengths = np.linalg.norm(q[:, edges[:, 0]] - q[:, edges[:, 1]], axis=2)
    ratios = lengths / lengths[:1]
    velocity = np.diff(q[:, :n, 2], axis=0) / dt
    rows = []
    for f, (points, poses) in enumerate(zip(q, pose)):
        inside = 0.0
        for body, p in zip(model.bodies, poses):
            local = (points[:n] - p[:3]) @ rotation(p[3:])
            inside = max(
                inside,
                float(
                    np.minimum(local - body.points.min(0), body.points.max(0) - local)
                    .min(1)
                    .max()
                ),
            )
        rows.append(
            dict(
                frame=f,
                time_s=f * dt,
                cloth_min_z_m=float(points[:n, 2].min()),
                cloth_mean_z_m=float(points[:n, 2].mean()),
                cloth_max_z_m=float(points[:n, 2].max()),
                cloth_max_upward_v_m_s=float(velocity[f - 1].max()) if f else 0.0,
                upper_center_z_m=float(poses[1, 2]),
                upper_vz_m_s=float((poses[1, 2] - pose[f - 1, 1, 2]) / dt)
                if f
                else 0.0,
                max_edge_ratio=float(ratios[f].max()),
                min_edge_ratio=float(ratios[f].min()),
                vertex_inside_box_m=inside,
                lower_box_min_z_m=float(
                    points[n : n + len(model.bodies[0].points), 2].min()
                ),
            )
        )
    with (path / "bounce-frames.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    impact = rows[11:21]
    summary = dict(
        path=str(path),
        completed_frames=len(q) - 1,
        impact_window_frames=[11, 20],
        impact_max_z_m=max(r["cloth_max_z_m"] for r in impact),
        impact_max_upward_v_m_s=max(r["cloth_max_upward_v_m_s"] for r in impact),
        full_max_edge_ratio=float(ratios.max()),
        full_min_edge_ratio=float(ratios.min()),
        full_cloth_min_z_m=min(r["cloth_min_z_m"] for r in rows),
        full_vertex_inside_box_m=max(r["vertex_inside_box_m"] for r in rows),
        full_lower_box_min_z_m=min(r["lower_box_min_z_m"] for r in rows),
        frame12=rows[12],
    )
    return model, q, rows, summary


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    specs = [
        (Path("results/motosim-ipc-fix/cloth_sandwich"), "VertexLab", "#c74440"),
        (Path("results/cheap-trial-sandwich"), "VertexLab step selection", "#d89613"),
        (args.root / "native1600", "Newton AVBD 1600", "#5369ab"),
        (args.root / "dat1600", "Newton AVBD 1600 + extended DAT", "#248567"),
        (args.root / "native100", "Newton AVBD 100", "#9243a8"),
        (args.root / "native1600-repeat", "Newton AVBD 1600 repeat", "#5369ab"),
        (args.root / "dat1600-repeat", "Newton AVBD 1600 + DAT repeat", "#248567"),
    ]
    cases = []
    for path, label, color in specs:
        m, q, rows, summary = inspect(path)
        summary["label"] = label
        cases.append(
            dict(model=m, q=q, rows=rows, summary=summary, label=label, color=color)
        )
        assert len(q) == 101
        if len(cases) > 1:
            for key in ("particle_mass", "tri_materials", "edge_bending_properties"):
                np.testing.assert_array_equal(m.data[key], cases[0]["model"].data[key])
            np.testing.assert_array_equal(m.rest, cases[0]["model"].rest)
    (args.root / "bounce-summary.json").write_text(
        json.dumps([c["summary"] for c in cases], indent=2) + "\n"
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for c in cases:
        rows = c["rows"][:26]
        for ax, key, scale in zip(
            axes.flat,
            (
                "cloth_max_z_m",
                "cloth_max_upward_v_m_s",
                "max_edge_ratio",
                "vertex_inside_box_m",
            ),
            (1000, 1, 1, 1000),
        ):
            ax.plot(
                [r["frame"] for r in rows],
                [r[key] * scale for r in rows],
                color=c["color"],
                ls="--" if "repeat" in c["label"] else "-",
                label=c["label"],
            )
    for ax, title in zip(
        axes.flat,
        (
            "Cloth highest point (mm)",
            "Fastest upward vertex (m/s)",
            "Maximum edge / rest length",
            "Cloth vertex inside box (mm)",
        ),
    ):
        ax.set(title=title, xlabel="Frame (dt = 0.01 s)")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Same current cloth and masses | 20 AVBD sweeps vs 20 x 5 PCG + RF")
    fig.savefig(args.root / "bounce-curves.png", dpi=160)
    plt.close(fig)

    eye = np.array([0.8, -1.5, 0.85])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)

    def project(points, _center, _span, w, h, _zoom):
        local = points - [0, 0, 0.035]
        return np.c_[
            w / 2 + local @ right * h / 0.15, h * 0.55 - local @ up * h / 0.15
        ], local @ eye

    colors = np.array([[63, 151, 194], [190, 121, 72], [144, 114, 180]], float)
    for frame in (12, 13):
        canvas = Image.new("RGB", (1200, 960))
        for i, c in enumerate(cases[:4]):
            m = c["model"]
            group = np.r_[
                np.zeros(m.soft_vertex_count, int),
                *[np.full(len(b.points), j + 1, int) for j, b in enumerate(m.bodies)],
            ]
            im = render(
                dict(q=c["q"], tri=m.surface_triangles, group=group),
                frame,
                project,
                colors,
                600,
                480,
            )
            draw = ImageDraw.Draw(im)
            draw.rectangle((0, 0, 600, 56), fill="#152433")
            draw.text((12, 10), c["label"], fill="white")
            draw.text(
                (12, 30),
                f"Frame {frame} | max z {c['rows'][frame]['cloth_max_z_m'] * 1000:.2f} mm | same scale",
                fill="white",
            )
            canvas.paste(im, ((i % 2) * 600, (i // 2) * 480))
        canvas.save(args.root / f"frame{frame}.png")
    print(json.dumps([c["summary"] for c in cases], indent=2))


if __name__ == "__main__":
    main()
