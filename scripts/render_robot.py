# ruff: noqa: E402
"""Render saved accepted body poses; no simulation or interpolated physics."""

import argparse
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["src", "scripts"]
import numpy as np
from PIL import Image, ImageDraw
from vertex_lab.model.model import Model
from vertex_lab.model.body_model import rotation
from render_grasp_iterations import font


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trajectory", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--title", default="Joint-driven robot")
    ap.add_argument("--center", type=float, nargs=3, default=[0, 0, 0.15])
    ap.add_argument("--span", type=float, default=0.42)
    a = ap.parse_args()
    m = Model.load(a.model)
    data = np.load(a.trajectory)
    poses = data["pose"]
    dt = float(data["dt"]) if "dt" in data else None
    if poses.ndim == 4:
        poses = poses[:, 0]
    width, height = 960, 720
    eye = np.array([1.0, -2, 1.0])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    center = np.array(a.center)

    def project(q):
        x = q - center
        return np.c_[
            width / 2 + x @ right * height / a.span,
            height / 2 - x @ up * height / a.span,
        ], x @ eye

    palette = np.array(
        [[92, 132, 169], [211, 139, 75], [145, 111, 177], [55, 170, 122]]
    )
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
            "-movflags",
            "+faststart",
            str(a.output),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for f, pose in enumerate(poses):
            image = Image.new("RGB", (width, height), "#edf1f4")
            d = ImageDraw.Draw(image)
            for coordinate in np.linspace(-0.3, 0.6, 19):
                for q in [
                    np.array([[coordinate, -0.3, 0], [coordinate, 0.6, 0]]),
                    np.array([[-0.3, coordinate, 0], [0.6, coordinate, 0]]),
                ]:
                    xy, _ = project(q)
                    d.line(list(map(tuple, xy)), fill="#d7dfe4")
            polygons = []
            for bi, (body, p) in enumerate(zip(m.bodies, pose)):
                q = (body.points @ rotation(p[3:]).T + p[:3]) / m.units_per_meter
                xy, dep = project(q)
                tri = body.triangles
                v = q[tri]
                n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
                light = 0.55 + 0.45 * abs(n @ np.array([0.3, -0.5, 0.8124]))
                for i, face in enumerate(tri):
                    polygons.append(
                        (
                            dep[face].mean(),
                            xy[face],
                            tuple((palette[bi % 4] * light[i]).astype(int)),
                        )
                    )
            for _, xy, color in sorted(polygons, key=lambda x: x[0]):
                d.polygon(list(map(tuple, xy)), fill=color)
            d.rectangle((0, 0, width, 66), fill="#152433")
            d.text(
                (16, 8),
                a.title + " | accepted anchor poses",
                font=font(24),
                fill="white",
            )
            d.text(
                (16, 39),
                f"Frame {f + 1}/{len(poses)}"
                + (
                    f" | dt {dt:.6g} s | playback at 30 fps"
                    if dt is not None
                    else " | playback at 30 fps"
                ),
                font=font(17),
                fill="#c3d8e8",
            )
            proc.stdin.write(np.asarray(image).tobytes())
            if f in [0, len(poses) // 2, len(poses) - 1]:
                image.save(a.output.with_name(a.output.stem + f"-{f:03d}.png"))
    finally:
        proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    main()
