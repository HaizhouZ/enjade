# ruff: noqa: E402
"""Render the saved rigid-finger cloth anchor trajectory without simulation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path[:0] = ["src", "scripts"]
import numpy as np
import render_grasp_iterations as renderer
from grasp_input import sha256
from PIL import Image, ImageDraw

from vertex_lab.model.scene import Model


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    path = args.directory
    report = json.loads((path / "report.json").read_text())
    config = json.loads((path / "run-config.json").read_text())
    assert sha256(path / "run-config.json") == report["run_config_sha256"]
    for name, expected in config["saved_input_sha256"].items():
        assert sha256(path / name) == expected
    model = Model.load(path / "model.npz")
    q = np.load(path / "trajectory.npz")["q"].astype(float) / model.units_per_meter
    group = np.load(path / "motion.npz")["group"]
    # Joint-driven fingers include a fourth group for their common base.
    renderer.COLORS = np.array(
        [[63, 151, 194], [224, 143, 82], [159, 127, 201], [120, 133, 144]], float
    )
    case = dict(
        q=q,
        tri=model.surface_triangles,
        group=group,
        run_id=model.name,
        sweeps=20,
        summary=dict(substeps=1),
        metrics=[dict(row, negative_tets=0) for row in report["rows"]],
    )
    width, height = 720, 640
    views = [
        (np.array([0.36, 0, 0.13]), 0.62, np.array([0.9, -1.5, 0.8]), "Whole cloth"),
        (
            np.array([0.22, -0.175, 0.16]),
            0.39,
            np.array([1.0, -0.45, 0.55]),
            "Fingers / cloth",
        ),
    ]
    video = path / "cloth-grasp.mp4"
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width * 2}x{height}",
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
        str(video),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in range(len(q)):
            canvas = Image.new("RGB", (width * 2, height))
            for col, (center, span, eye, label) in enumerate(views):
                eye = eye / np.linalg.norm(eye)
                right = np.cross([0, 0, 1], eye)
                right /= np.linalg.norm(right)
                up = np.cross(eye, right)

                def project(points, unused_center, unused_span, w, h, zoom):
                    local = points - center
                    return np.c_[
                        w / 2 + local @ right * h / span, h / 2 - local @ up * h / span
                    ], local @ eye

                renderer.project = project
                im = renderer.render(case, frame, width, height, True)
                draw = ImageDraw.Draw(im)
                draw.rectangle((0, 0, width, 72), fill="#152433")
                draw.text(
                    (12, 6),
                    label + " | " + report["profile_id"] + " | anchor",
                    font=renderer.font(17),
                    fill="white",
                )
                draw.text(
                    (12, 34),
                    f"Frame {frame:03d}/204 | 20x5 + RF | dt=1/120 s | 4x slow",
                    font=renderer.font(16),
                    fill="#c3d8e8",
                )
                draw.rectangle((0, height - 54, width, height), fill="white")
                if frame:
                    row = report["rows"][frame - 1]
                    draw.text(
                        (12, height - 48),
                        f"Patch height {row['patch_height_mm']:.1f} mm | loaded L/R {row['loaded_contacts']}",
                        font=renderer.font(17),
                        fill="#253447",
                    )
                    draw.text(
                        (12, height - 24),
                        f"Normal loads {row['normal_force_sum_N'][0]:.3f} / {row['normal_force_sum_N'][1]:.3f} N",
                        font=renderer.font(16),
                        fill="#253447",
                    )
                canvas.paste(im, (col * width, 0))
            proc.stdin.write(np.asarray(canvas).tobytes())
            if frame in (0, 64, 108, 132, 156, 180, 204) or frame == len(q) - 1:
                canvas.save(path / f"view-{frame:04d}.png")
    finally:
        proc.stdin.close()
    assert proc.wait() == 0
    print(video)


if __name__ == "__main__":
    main()
