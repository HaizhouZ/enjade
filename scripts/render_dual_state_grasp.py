"""Render only the saved committed anchor trajectory; never rerun physics."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from vertex_lab.model.model import Model  # noqa: E402
import render_grasp_iterations as renderer  # noqa: E402
from grasp_input import verify_saved_input  # noqa: E402


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    path = args.directory.resolve()
    summary = json.loads((path / "report.json").read_text())
    verify_saved_input(path, summary)
    rows = {r["frame"]: r for r in summary["rows"]}
    model = Model.load(path / "model.npz")
    tri = model.data["tri_indices"]
    with np.load(path / "motion.npz") as motion:
        group = motion["group"].copy()
    with np.load(path / "trajectory.npz") as data:
        q = data["q"].astype(np.float64) / model.units_per_meter
    frames = np.arange(len(q))
    dt = summary["dt"]
    slow = 1 / (args.fps * dt)
    budget = (
        f"每帧 {summary['outer']} outer × (1复用 + {summary['inner'] - 1} PCG)"
        if summary.get("rf", False)
        else f"每帧 {summary['outer']} outer × {summary['inner']} PCG"
    )
    input_label = summary.get("profile_id", "legacy-unidentified")
    font = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 18
    )
    width, height = 720, 640
    views = [
        (np.array([0.36, -0.005, 0.13]), 0.66, np.array([0.9, -1.5, 0.8]), "全景"),
        (
            np.array([0.23, -0.165, 0.155]),
            0.40,
            np.array([1.0, -0.45, 0.55]),
            "手指与布料",
        ),
    ]
    video = path / "grasp-full-204.mp4"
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
        str(args.fps),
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
        for index, frame in enumerate(frames):
            canvas = Image.new("RGB", (width * 2, height))
            for col, (center, span, eye, label) in enumerate(views):
                eye = eye / np.linalg.norm(eye)
                right = np.cross([0.0, 0.0, 1.0], eye)
                right /= np.linalg.norm(right)
                up = np.cross(eye, right)

                def project(points, unused_center, unused_span, w, h, zoom):
                    local = points - center
                    return np.c_[
                        w / 2 + local @ right * h / span, h / 2 - local @ up * h / span
                    ], local @ eye

                renderer.project = project
                case = dict(
                    q=q[index : index + 1],
                    tri=tri,
                    group=group,
                    run_id="r1",
                    sweeps=0,
                    summary={"substeps": 1},
                )
                im = renderer.render(case, 0, width, height, True)
                draw = ImageDraw.Draw(im)
                draw.rectangle((0, 0, width, 70), fill="#152433")
                draw.text(
                    (12, 5),
                    f"{label} · {input_label} · anchor",
                    font=font,
                    fill="white",
                )
                draw.text(
                    (12, 36),
                    f"帧 {frame:03d}/{summary['requested_frames']} · t={frame * dt:.3f}s · dt={dt * 1000:.3f}ms · {slow:g}倍慢放",
                    font=font,
                    fill="#c3d8e8",
                )
                draw.rectangle((0, height - 60, width, height), fill="white")
                draw.text(
                    (12, height - 57),
                    f"{budget} · 初态从第0帧开始",
                    font=font,
                    fill="#253447",
                )
                if frame in rows:
                    row = rows[int(frame)]
                    loads = row["loaded_contacts"]
                    draw.text(
                        (12, height - 29),
                        f"左右受载接触数 {loads[0]}/{loads[1]} · min J={row['min_tet_volume_ratio']:.3f}",
                        font=font,
                        fill="#253447",
                    )
                canvas.paste(im, (col * width, 0))
            proc.stdin.write(np.asarray(canvas).tobytes())
            if frame in (0, 64, 108, 132, 156, 180, 204) or index == len(frames) - 1:
                canvas.save(path / f"view-{frame:04d}.png")
    finally:
        proc.stdin.close()
    assert proc.wait() == 0
    print(
        json.dumps(
            dict(
                video=str(video),
                frames=len(frames),
                first=int(frames[0]),
                last=int(frames[-1]),
                simulation_seconds=float(frames[-1] * dt),
                fps=args.fps,
                slowdown=slow,
            )
        )
    )


if __name__ == "__main__":
    main()
