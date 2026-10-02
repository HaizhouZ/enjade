"""Render measured soft-gripper trajectories, without rerunning or modifying physics."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
COLORS = np.array([[63, 151, 194], [224, 143, 82], [159, 127, 201]], float)


def font(size):
    return ImageFont.truetype(FONT, size)


def project(q, center, span, width, height, zoom):
    # Both cameras are fixed across budgets and frames; z is physically vertical.
    eye = np.array([0.9, -1.5, 0.8] if not zoom else [0.8, -1.8, 0.45])
    eye /= np.linalg.norm(eye)
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    local = q - center
    scale = height / span
    xy = np.column_stack(
        (width / 2 + (local @ right) * scale, height / 2 - (local @ up) * scale)
    )
    return xy, local @ eye


def render(case, frame, width=620, height=440, zoom=False):
    actual = min(frame, len(case["q"]) - 1)
    q, tri, group = case["q"][actual], case["tri"], case["group"]
    center = np.array([0.375, -0.002, 0.14] if not zoom else [0.22, -0.175, 0.17])
    span = 0.56 if not zoom else 0.48
    image = Image.new("RGB", (width, height), "#edf1f4")
    draw = ImageDraw.Draw(image)
    # Reference ground grid, physically at z=0.
    for coordinate in np.linspace(-0.25, 0.65, 19):
        for vertices in (
            np.array([[coordinate, -0.25, 0], [coordinate, 0.25, 0]]),
            np.array([[0.15, coordinate, 0], [0.65, coordinate, 0]]),
        ):
            points, _ = project(vertices, center, span, width, height, zoom)
            draw.line([tuple(p) for p in points], fill="#d7dfe4", width=1)
    xy, depth = project(q, center, span, width, height, zoom)
    vertices = q[tri]
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    light = np.array([0.3, -0.5, 0.8124])
    intensity = 0.52 + 0.48 * np.abs(normals @ light)
    rgb = np.clip(COLORS[group[tri[:, 0]]] * intensity[:, None], 0, 255).astype(
        np.uint8
    )
    points = xy[tri]
    visible = (
        (points.max(1)[:, 0] >= 0)
        & (points.min(1)[:, 0] < width)
        & (points.max(1)[:, 1] >= 0)
        & (points.min(1)[:, 1] < height)
    )
    for idx in np.argsort(depth[tri].mean(1)):
        if visible[idx]:
            draw.polygon([tuple(p) for p in points[idx]], fill=tuple(rgb[idx]))
    draw.rectangle((0, 0, width, 57), fill="#152433")
    trial = case["run_id"].split("-r")[-1] if "-r" in case["run_id"] else "1"
    draw.text(
        (14, 5),
        case["summary"].get(
            "display_label", f"{case['sweeps']} iterations / substep | trial {trial}"
        ),
        font=font(18),
        fill="white",
    )
    draw.text(
        (14, 31),
        f"{case['summary']['substeps']} substeps/frame | frame {actual:03d} / 204",
        font=font(13),
        fill="#c3d8e8",
    )
    if actual:
        row = case["metrics"][actual - 1]
        label = f"cloth top {row['cloth_max_z_mm']:.1f} mm   inverted tets {row['negative_tets']}"
        draw.rectangle((0, height - 32, width, height), fill="#ffffff")
        draw.text((12, height - 25), label, font=font(15), fill="#253447")
    if actual < frame:
        draw.text(
            (12, 65), "RUN STOPPED - last saved state", font=font(18), fill="#b32929"
        )
    return image


def load_cases(root, run_ids=None):
    cases = []
    for folder in sorted(root.iterdir()):
        if run_ids is not None and folder.name not in run_ids:
            continue
        if not (folder / "trajectory.npz").exists():
            continue
        with np.load(folder / "trajectory.npz") as data:
            case = {k: data[k].copy() for k in ("q", "tri", "group")}
            case["q"] /= (
                float(data["units_per_meter"]) if "units_per_meter" in data else 1.0
            )
        case["run_id"] = folder.name
        case["summary"] = json.loads((folder / "summary.json").read_text())
        case["metrics"] = json.loads((folder / "metrics.json").read_text())
        case["sweeps"] = case["summary"]["sweeps"]
        cases.append(case)
    if run_ids is not None:
        return sorted(cases, key=lambda c: run_ids.index(c["run_id"]))
    return sorted(cases, key=lambda c: c["sweeps"])


def assess(case):
    q, g, rows = case["q"], case["group"], case["metrics"]
    patch = (
        (g == 0)
        & (np.abs(q[0, :, 0] - 0.22) <= 0.010)
        & (np.abs(q[0, :, 1] + 0.175) <= 0.010)
    )
    assert patch.sum() > 0
    patch_height = np.median(q[:, patch, 2], axis=1) * 1000
    hold = [r for r in rows if r["frame"] >= 156]
    complete = len(rows) == 204 and case["summary"]["status"] == "complete"
    min_hold = float(patch_height[156:].min()) if len(q) > 156 else None
    return dict(
        run_id=case["run_id"],
        sweeps=case["sweeps"],
        substeps=case["summary"]["substeps"],
        completed_frames=len(rows),
        tracked_patch_vertices=int(patch.sum()),
        min_hold_patch_median_z_mm=min_hold,
        final_patch_median_z_mm=float(patch_height[-1]),
        final_cloth_mean_z_mm=rows[-1]["cloth_mean_z_mm"] if rows else None,
        final_cloth_max_z_mm=rows[-1]["cloth_max_z_mm"] if rows else None,
        visibly_lifted_and_held=bool(
            complete and min_hold is not None and min_hold >= 50
        ),
        bilateral_loaded_hold_frames=sum(all(r["loaded_contacts"]) for r in hold),
        hold_frames=len(hold),
        first_inverted_frame=next(
            (r["frame"] for r in rows if r["negative_tets"]), None
        ),
        max_inverted_tets=max((r["negative_tets"] for r in rows), default=0),
        min_tet_volume_ratio=min(
            (r["min_tet_volume_ratio"] for r in rows), default=None
        ),
        max_root_error_m=max((r["max_root_error_m"] for r in rows), default=None),
        max_contact_depth_mm=max(
            (r["max_contact_depth_mm"] for r in rows), default=None
        ),
        complete=complete,
    )


def diagnostic_plot(cases, root, prefix=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for case in cases:
        q, group, metrics = case["q"], case["group"], case["metrics"]
        patch = (
            (group == 0)
            & (np.abs(q[0, :, 0] - 0.22) <= 0.01)
            & (np.abs(q[0, :, 1] + 0.175) <= 0.01)
        )
        label = case["run_id"]
        frames = [r["frame"] for r in metrics]
        axes[0, 0].plot(
            np.arange(len(q)) / 120,
            np.median(q[:, patch, 2], axis=1) * 1000,
            label=label,
        )
        for ax, key in [(axes[0, 1], "cloth_mean_z_mm"), (axes[1, 0], "negative_tets")]:
            ax.plot(np.array(frames) / 120, [r[key] for r in metrics], label=label)
        axes[1, 1].plot(
            np.array(frames) / 120,
            [min(r["loaded_contacts"]) for r in metrics],
            label=label,
        )
    for ax, label in zip(
        axes.flat,
        [
            "Tracked grasp patch median height (mm)",
            "Entire cloth mean height (mm)",
            "Inverted tetrahedra (count)",
            "Smaller bilateral loaded contact count",
        ],
    ):
        ax.set(xlabel="Physical time (s)", ylabel=label)
        ax.axvspan(156 / 120, 204 / 120, color="#d7e7dd", alpha=0.45)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=2, fontsize=9)
    fig.suptitle("Measured soft-gripper trajectories; shaded region = hold")
    fig.savefig(root / (prefix + "diagnostics.png"), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stills-only", action="store_true")
    parser.add_argument("--runs", nargs="+", help="Select completed run IDs")
    parser.add_argument("--include-repeats", action="store_true")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--columns", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    all_cases = load_cases(args.root, args.runs)
    assert all_cases
    assessments = [assess(c) for c in all_cases]
    cases = (
        all_cases
        if args.include_repeats
        else [c for c in all_cases if "-r" not in c["run_id"]]
    )
    diagnostic_plot(cases, args.root, args.prefix)
    report = dict(
        frame_dt=1 / 120,
        substeps=sorted({c["summary"]["substeps"] for c in all_cases}),
        visual_criterion="Complete 204 frames; fixed initial cloth patch |x-.22|<=.01, |y+.175|<=.01 m has median z>=50 mm in every hold frame 156..204. This is a visual lift criterion, not a collision/physical validity certificate.",
        cases=assessments,
    )
    (args.root / (args.prefix + "comparison.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    frames = [0, 60, 100, 132, 156, 204]
    sheet = Image.new("RGB", (420 * len(frames), 310 * len(cases)), "white")
    for i, case in enumerate(cases):
        for j, frame in enumerate(frames):
            sheet.paste(render(case, frame, 420, 310, zoom=True), (420 * j, 310 * i))
    sheet.save(args.root / (args.prefix + "contact-sheet.png"))
    cols = min(args.columns, len(cases))
    nrows = (len(cases) + cols - 1) // cols

    def composite(frame):
        canvas = Image.new("RGB", (640 * cols, 480 * nrows), "#101b29")
        for i, case in enumerate(cases):
            canvas.paste(
                render(case, frame, 640, 480), ((i % cols) * 640, (i // cols) * 480)
            )
        return canvas

    composite(204).save(args.root / (args.prefix + "final-overview.png"))
    if not args.stills_only:
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{640 * cols}x{480 * nrows}",
            "-r",
            "15",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.root / (args.prefix + "comparison.mp4")),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        # Every second recorded frame, displayed at quarter real-time speed.
        for frame in range(0, 205, 2):
            process.stdin.write(np.asarray(composite(frame)).tobytes())
        for _ in range(30):
            process.stdin.write(np.asarray(composite(204)).tobytes())
        process.stdin.close()
        assert process.wait() == 0
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
