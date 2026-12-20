"""Render actual saved MPM particles, without reconstructing or editing geometry."""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render_depth import rasterize_triangle


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    data = np.load(args.directory / "trajectory.npz")
    q = data["q"]
    group = data["group"]
    meta = json.loads((args.directory / "run.json").read_text())
    width, height = 1100, 800
    eye = np.array([1.1, -1.7, 1.15])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    center = np.array([0.47, 0.48, 0.24])
    scale = 1000
    coupled = "surface" in data.files
    report = json.loads((args.directory / "report.json").read_text())
    if coupled:
        center = np.array([0.3, 0.3, 0.25])
        scale = 1500

    def project(x):
        r = x - center
        return np.c_[
            width / 2 + scale * (r @ right), height / 2 - scale * (r @ up)
        ], r @ eye

    colors = np.array([[44, 151, 202], [243, 154, 61]], float)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
    except OSError:
        font = ImageFont.load_default()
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
            "60",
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
            str(args.directory / "video.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    floor = (meta["settings"]["boundary"] - 1) * meta["settings"]["spacing"]
    for frame, points in enumerate(q):
        im = Image.new("RGB", (width, height), (234, 241, 246))
        d = ImageDraw.Draw(im)
        ground = np.array(
            [
                [0.08, 0.15, floor],
                [0.9, 0.15, floor],
                [0.9, 0.82, floor],
                [0.08, 0.82, floor],
            ]
        )
        xy, _ = project(ground)
        d.polygon([tuple(p) for p in xy], fill=(208, 213, 211))
        for x in np.arange(0.1, 0.91, 0.1):
            xy, _ = project(np.array([[x, 0.15, floor], [x, 0.82, floor]]))
            d.line([tuple(p) for p in xy], fill=(181, 192, 194), width=1)
        for y in np.arange(0.2, 0.83, 0.1):
            xy, _ = project(np.array([[0.08, y, floor], [0.9, y, floor]]))
            d.line([tuple(p) for p in xy], fill=(181, 192, 194), width=1)
        if coupled:
            pixels = np.array(im)
            zbuffer = np.full((height, width), -np.inf, np.float32)
            for vertices, triangles, color in (
                (data["surface"][frame], data["triangles"], np.array([44, 151, 202])),
                (data["body"][frame], data["body_triangles"], np.array([190, 145, 95])),
            ):
                for tri in triangles:
                    face = vertices[tri]
                    screen, depth = project(face)
                    normal = np.cross(face[1] - face[0], face[2] - face[0])
                    normal /= max(np.linalg.norm(normal), 1e-20)
                    shade = 0.6 + 0.4 * abs(np.dot(normal, np.array([0.3, -0.5, 0.81])))
                    shaded = np.uint8(color * shade)
                    edge = np.uint8(shaded * 0.75)
                    rasterize_triangle(pixels, zbuffer, screen, depth, shaded, edge, 0.65)
            im = Image.fromarray(pixels)
            d = ImageDraw.Draw(im)
        else:
            xy, depth = project(points)
            brightness = 0.77 + 0.23 * np.clip((points[:, 2] - floor) / 0.5, 0, 1)
            for i in np.argsort(depth):
                x, y = xy[i]
                c = tuple(np.uint8(colors[group[i]] * brightness[i]))
                radius = 5.2
                d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=c)
        d.rectangle((0, 0, width, 91), fill=(19, 33, 45))
        d.text(
            (20, 12),
            "MPM Lite | native FEM + rigid contact"
            if coupled
            else "MPM Lite | archived 3D elastic collision",
            font=font,
            fill="white",
        )
        d.text(
            (20, 47),
            f"t={frame / 60:.2f}s | {len(points)} particles | dt=1/240 | "
            + (
                f"{meta['settings']['sweeps']} x {meta['inner']} PCG"
                if coupled
                else f"{meta['settings']['sweeps']} sweeps x 8 colors"
            ),
            font=font,
            fill=(180, 217, 232),
        )
        if coupled:
            row = report["rows"][frame]
            gap = (row["min_particle_z"] - row["slab_top"]) * 1000
            d.text(
                (20, height - 36),
                f"Particle/slab vertical clearance: {gap:.2f} mm | min J={row['min_J']:.3f}",
                font=font,
                fill=(25, 40, 50),
            )
        proc.stdin.write(np.asarray(im).tobytes())
        if frame in (0, len(q) // 3, len(q) // 2, len(q) - 1):
            im.save(args.directory / f"frame-{frame:04d}.png")
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
