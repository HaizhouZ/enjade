# ruff: noqa: E402
"""Render saved full-scene anchor vertices, including cloth and every robot."""

import sys

sys.path[:0] = ["src", "scripts"]
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import ImageDraw
from vertex_lab.model import Model
import render_grasp_iterations as renderer
from render_depth import render as render_depth


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    a = ap.parse_args()
    path = a.directory
    m = Model.load(path / "model.npz")
    data = np.load(path / "trajectory.npz")
    q = data["q"] / m.units_per_meter
    meta = json.loads((path / "run.json").read_text())
    report = json.loads((path / "report.json").read_text())
    status = ""
    if report.get("failed_frame") is not None:
        status = f" | STOPPED before step {report['failed_frame']}"
    elif not report.get("passed", False):
        status = " | CHECKS FAILED"
    group = np.r_[
        np.zeros(m.soft_vertex_count, int),
        *[np.full(len(b.points), i + 1, int) for i, b in enumerate(m.bodies)],
    ]
    renderer.COLORS = np.array(
        [
            [63, 151, 194],
            [190, 121, 72],
            [144, 114, 180],
            [74, 141, 125],
            [194, 147, 82],
            [161, 116, 166],
            [104, 145, 173],
        ],
        float,
    )
    lo = q.min((0, 1))
    hi = q.max((0, 1))
    center = (lo + hi) / 2
    span = max(float((hi - lo).max()) * 1.35, 0.07)
    eye = np.array([0.8, -1.5, 0.9])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)

    def project(points, unused_center, unused_span, w, h, zoom):
        local = points - center
        return np.c_[
            w / 2 + local @ right * h / span, h / 2 - local @ up * h / span
        ], local @ eye

    renderer.project = project
    case = dict(
        q=q,
        tri=m.surface_triangles,
        group=group,
        run_id=meta["case"],
        sweeps=meta["outer"],
        summary=dict(substeps=1),
        metrics=[dict(cloth_max_z_mm=0, negative_tets=0)] * len(q),
    )
    width, height = 960, 720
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
            f"{width}x{height}",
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
            str(path / "video.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for f in range(len(q)):
            im = render_depth(case, f, project, renderer.COLORS, width, height)
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, width, 65), fill="#152433")
            d.rectangle((0, height - 32, width, height), fill="white")
            d.text(
                (14, 7),
                meta["case"] + " | accepted anchor" + status,
                font=renderer.font(22),
                fill="white",
            )
            d.text(
                (14, 36),
                f"Frame {f}/{len(q) - 1} | t={f * meta['dt']:.3f}s | {meta['outer']}x{meta['inner']} RF | playback 30 fps",
                font=renderer.font(17),
                fill="white",
            )
            proc.stdin.write(np.asarray(im).tobytes())
            if f in (0, len(q) // 2, len(q) - 1):
                im.save(path / f"frame-{f:04d}.png")
    finally:
        proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    main()
