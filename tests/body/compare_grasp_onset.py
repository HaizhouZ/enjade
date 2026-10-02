"""Inspect the initial fold before lift, using saved actual surface sections."""

import json
from pathlib import Path
import subprocess

from compare_grasp_shape import load, verify_cloth, renderer, np, Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def sections(case, frame, group):
    triangles = case["model"].surface_triangles
    triangles = triangles[(case["group"][triangles] == group).all(1)]
    vertices = case["q"][frame, triangles] * 1000
    segments = []
    for v in vertices:
        hits = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            # Avoid slicing exactly through a mesh column.
            da, db = v[a, 0] - 220.001, v[b, 0] - 220.001
            if da * db < 0:
                hits.append((v[a] + (v[b] - v[a]) * da / (da - db))[1:])
        if len(hits) == 2:
            segments.append(hits)
    return np.asarray(segments)


def main():
    root = Path("results/multi-rigid-body-design")
    out = root / "soft-rigid-shape-comparison"
    out.mkdir(exist_ok=True)
    names = [
        "soft-slip-original-k1600",
        "soft-slip-wide-k1600",
        "cloth-grasp-preload-gap082",
    ]
    labels = [
        "Soft / original closure",
        "Same soft / widened closure",
        "Rigid / 0.82 mm gap",
    ]
    cases = [load(root / name) for name in names]
    verify_cloth(cases)
    # The first two cases isolate motion inputs: all model arrays must match.
    np.testing.assert_array_equal(cases[0]["model"].rest, cases[1]["model"].rest)
    for key in cases[0]["model"].data:
        np.testing.assert_array_equal(
            cases[0]["model"].data[key], cases[1]["model"].data[key]
        )
    fig, axes = plt.subplots(
        2, 3, figsize=(13, 6), sharex=True, sharey=True, constrained_layout=True
    )
    measurements = []
    for col, (c, label) in enumerate(zip(cases, labels)):
        row = dict(case=names[col], slice_x_mm=220.001, slice_peak_z_mm={})
        for f in (48, 52, 54, 56, 60, 64):
            seg = sections(c, f, 0)
            points = seg.reshape(-1, 2)
            region = (points[:, 0] > -205) & (points[:, 0] < -145)
            row["slice_peak_z_mm"][f] = float(points[region, 1].max())
        measurements.append(row)
        for ri, f in enumerate((56, 60)):
            ax = axes[ri, col]
            for group, color, width in (
                (1, "#ce8b50", 1.5),
                (2, "#8e73b2", 1.5),
                (0, "#0065af", 2.5),
            ):
                ax.add_collection(
                    LineCollection(
                        sections(c, f, group), colors=color, linewidths=width
                    )
                )
            ax.set(
                xlim=(-195, -153),
                ylim=(-1, 18),
                title=f"{label} | frame {f}",
                xlabel="y (mm)",
                ylabel="z (mm)",
            )
            ax.set_aspect("equal")
            ax.axhline(0, color="black", lw=0.6)
            ax.grid(alpha=0.15)
    fig.suptitle(
        "Initial fold: actual surface slice | blue = cloth | orange/purple = fingers",
        fontsize=14,
    )
    fig.savefig(out / "initial-fold-sections.png", dpi=160)
    plt.close(fig)
    (out / "initial-fold-metrics.json").write_text(
        json.dumps(measurements, indent=2) + "\n"
    )

    width, height = 540, 500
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
            f"{3 * width}x{height}",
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
            "-movflags",
            "+faststart",
            str(out / "initial-fold.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    eye = np.array([1.0, -0.5, 0.4])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    center = np.array([0.22, -0.175, 0.012])

    def project(points, _center, _span, w, h, _zoom):
        local = points - center
        return np.c_[
            w / 2 + local @ right * h / 0.09, h / 2 - local @ up * h / 0.09
        ], local @ eye

    renderer.project = project
    try:
        for f in range(40, 73):
            canvas = Image.new("RGB", (3 * width, height))
            for col, (c, label) in enumerate(zip(cases, labels)):
                case = dict(
                    q=c["q"],
                    tri=c["model"].surface_triangles,
                    group=c["group"],
                    run_id="1",
                    sweeps=20,
                    summary=dict(substeps=1),
                    metrics=[dict(cloth_max_z_mm=0, negative_tets=0)] * 204,
                )
                im = renderer.render(case, f, width, height, True)
                d = ImageDraw.Draw(im)
                d.rectangle((0, 0, width, 62), fill="#152433")
                d.text((10, 5), label, font=renderer.font(18), fill="white")
                d.text(
                    (10, 32),
                    f"Frame {f} | closing, before lift | 8x slow",
                    font=renderer.font(15),
                    fill="#c3d8e8",
                )
                d.rectangle((0, height - 32, width, height), fill="white")
                d.text(
                    (10, height - 25),
                    "Same cloth / k1600 / 20x5 RF / dt 1/120",
                    font=renderer.font(15),
                    fill="#253447",
                )
                canvas.paste(im, (col * width, 0))
            # Each physical frame appears twice: 120/30*2 = 8x slow.
            proc.stdin.write(np.asarray(canvas).tobytes() * 2)
            if f in (56, 60, 64):
                canvas.save(out / f"initial-fold-{f}.png")
    finally:
        proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    main()
