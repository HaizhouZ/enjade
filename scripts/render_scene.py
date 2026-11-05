# ruff: noqa: E402
"""Render saved full-scene anchor vertices, including cloth and every robot."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import argparse
import json
import subprocess
import numpy as np
from PIL import ImageDraw
from vertex_lab.model.scene import Model
import render_grasp_iterations as renderer
from render_depth import render as render_depth


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--detail", type=float, nargs=4, metavar=("X", "Y", "Z", "SPAN"))
    ap.add_argument("--fps", type=int, default=30)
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
    elif report.get("outcome_label"):
        status = " | " + report["outcome_label"]
    elif report.get("visual_review_pending", False):
        status = " | FOLD REVIEW PENDING"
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
    renderer.COLORS = np.vstack(
        [renderer.COLORS[0], [renderer.COLORS[1 + i % 6] for i in range(len(m.bodies))]]
    )
    if meta["case"] in ("franka_cloth", "franka_cloth_fold"):
        renderer.COLORS[1:] = np.array([215.0, 220.0, 225.0])
        for i, body in enumerate(m.bodies):
            if "finger" in body.name or body.name in ("panda_link5", "panda_link7"):
                renderer.COLORS[i + 1] = [72.0, 80.0, 89.0]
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
    triangles = m.surface_triangles
    if meta["case"] in ("franka_cloth", "franka_cloth_fold"):
        # Render the existing z=0 analytic support as a bounded tabletop.
        assert np.any(np.all(np.isclose(m.planes, [0, 0, 1, 0]), axis=1))
        ground = np.array(
            [[-0.2, -0.35, 0], [0.65, -0.35, 0], [0.65, 0.35, 0], [-0.2, 0.35, 0]]
        )
        start = q.shape[1]
        q = np.concatenate([q, np.broadcast_to(ground, (len(q), 4, 3))], axis=1)
        triangles = np.vstack([triangles, np.array([[0, 1, 2], [0, 2, 3]]) + start])
        group = np.r_[group, np.full(4, len(renderer.COLORS))]
        renderer.COLORS = np.vstack([renderer.COLORS, [172.0, 157.0, 137.0]])
    solver_label = f"{meta['outer']}x{meta['inner']}" + (
        " RF" if meta.get("rf", True) else ""
    )
    case = dict(
        q=q,
        tri=triangles,
        group=group,
        run_id=meta["case"],
        sweeps=meta["outer"],
        summary=dict(substeps=1),
        metrics=[dict(cloth_max_z_mm=0, negative_tets=0)] * len(q),
    )
    width, height = (1440 if a.detail else 960), 720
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
            str(a.fps),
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
            str(path / "video.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        indices = np.unique(
            np.minimum(
                np.rint(
                    np.arange(0, (len(q) - 1) * meta["dt"], 1 / a.fps) / meta["dt"]
                ).astype(int),
                len(q) - 1,
            )
        )
        indices = np.unique(np.r_[indices, len(q) - 1])
        for f in indices:
            im = render_depth(case, f, project, renderer.COLORS, 960, height)
            if a.detail:
                from PIL import Image

                view = im
                im = Image.new("RGB", (width, height))
                im.paste(view, (0, 0))
                detail_center = np.array(a.detail[:3])

                def detail_project(points, unused_center, unused_span, w, h, zoom):
                    local = points - detail_center
                    return np.c_[
                        w / 2 + local @ right * h / a.detail[3],
                        h / 2 - local @ up * h / a.detail[3],
                    ], local @ eye

                im.paste(
                    render_depth(case, f, detail_project, renderer.COLORS, 480, height),
                    (960, 0),
                )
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
                f"Frame {f}/{len(q) - 1} | t={f * meta['dt']:.3f}s | {solver_label} | physical-time playback",
                font=renderer.font(17),
                fill="white",
            )
            proc.stdin.write(np.asarray(im).tobytes())
            if f in (indices[0], indices[len(indices) // 2], indices[-1]):
                im.save(path / f"frame-{f:04d}.png")
    finally:
        proc.stdin.close()
    assert proc.wait() == 0


if __name__ == "__main__":
    main()
