# ruff: noqa: E402
"""Compare saved soft/rigid grasp inputs, contact footprints and anchor shapes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["src", "scripts"]
import numpy as np
from PIL import Image, ImageDraw
from grasp_input import sha256
import render_grasp_iterations as renderer
from vertex_lab.model import Model


def load(path):
    config = json.loads((path / "run-config.json").read_text())
    report = json.loads((path / "report.json").read_text())
    assert sha256(path / "run-config.json") == report["run_config_sha256"]
    for name, expected in config["saved_input_sha256"].items():
        assert sha256(path / name) == expected
    model = Model.load(path / "model.npz")
    rigid = bool(model.bodies)
    return dict(
        path=path,
        config=config,
        report=report,
        model=model,
        rigid=rigid,
        q=np.load(path / "trajectory.npz")["q"].astype(float) / model.units_per_meter,
        group=np.load(path / "motion.npz")["group"],
        contacts=np.load(path / ("slip-contacts.npz" if rigid else "contacts.npz")),
    )


def contact(case, frame):
    c = case["contacts"]
    ids, w = c[f"ids_{frame}"], c[f"weights_{frame}"]
    n = c[f"{'normal' if case['rigid'] else 'normals'}_{frame}"]
    lam = c[f"{'lambda' if case['rigid'] else 'lam'}_{frame}"]
    if not case["rigid"]:
        lam = lam / case["model"].units_per_meter
    groups = case["group"][ids]
    cw = (w * (groups == 0)).sum(1)
    return ids, w, n, lam, groups, cw


def footprint(case, frame):
    ids, w, n, lam, groups, cw = contact(case, frame)
    fn = (lam * n).sum(1)
    cn = cw[:, None] * n
    active = (abs(cn[:, 1]) > 0.8) & (fn > 1e-6)
    nc = int((case["group"] == 0).sum())
    load = np.zeros(nc)
    for j in range(4):
        valid = active & (groups[:, j] == 0)
        np.add.at(load, ids[valid, j], fn[valid] * abs(w[valid, j]))
    rest = case["model"].rest[:nc] / case["model"].units_per_meter * 1000
    center = np.average(rest, axis=0, weights=load)
    spread = np.sqrt(np.average((rest - center) ** 2, axis=0, weights=load))
    return load, dict(
        normal_sum_N=[float(fn[active & (groups.max(1) == s)].sum()) for s in (1, 2)],
        loaded_vertices=int((load > 1e-6).sum()),
        rest_centroid_mm=center.tolist(),
        rest_std_mm=spread.tolist(),
        cloth_force_N=[
            (cw[:, None] * lam)[active & (groups.max(1) == s)].sum(0).tolist()
            for s in (1, 2)
        ],
    )


def slip(case, frame):
    ids, w, n, lam, groups, cw = contact(case, 108)
    fn = (lam * n).sum(1)
    cn = cw[:, None] * n
    select = (abs(cn[:, 1]) > 0.8) & (fn > 1e-6)
    dq = case["q"][frame] - case["q"][108]
    relative = (w[:, :, None] * dq[ids]).sum(1) / cw[:, None] * 1000
    tangent = relative - (relative * cn).sum(1)[:, None] * cn
    return float(
        np.average(np.linalg.norm(tangent[select], axis=1), weights=fn[select])
    )


def verify_cloth(cases):
    source = cases[0]
    count = int((source["group"] == 0).sum())
    for c in cases[1:]:
        assert c["config"]["solver"] == source["config"]["solver"]
        assert (
            c["config"]["effective"]["contact_model_units"]
            == source["config"]["effective"]["contact_model_units"]
        )
        np.testing.assert_array_equal(
            c["model"].rest[:count], source["model"].rest[:count]
        )
        for key in ("particle_mass", "particle_flags"):
            np.testing.assert_array_equal(
                c["model"].data[key][:count], source["model"].data[key][:count]
            )
        for prefix in ("tri", "edge"):
            masks = [
                (
                    x["group"][np.maximum(x["model"].data[prefix + "_indices"], 0)] == 0
                ).all(1)
                for x in (source, c)
            ]
            for key in source["model"].data:
                if key.startswith(prefix + "_"):
                    np.testing.assert_array_equal(
                        source["model"].data[key][masks[0]],
                        c["model"].data[key][masks[1]],
                    )
    return count


def visuals(cases, out, frames):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#db750e", "#2684bd", "#259253"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    rest = cases[0]["model"].rest / cases[0]["model"].units_per_meter
    cloth = cases[0]["group"] == 0
    xs = np.unique(rest[cloth, 0])
    x = xs[np.argmin(abs(xs - 0.22))]
    strip = np.flatnonzero(
        cloth & np.isclose(rest[:, 0], x) & (abs(rest[:, 1] + 0.175) <= 0.05)
    )
    strip = strip[np.argsort(rest[strip, 1])]
    for col, f in enumerate(frames):
        for case, color in zip(cases, colors):
            load, _ = footprint(case, f)
            live = load > 1e-6
            axes[0, col].scatter(
                rest[: len(load)][live, 0] * 1000,
                rest[: len(load)][live, 1] * 1000,
                s=15 + 100 * load[live] / load.max(),
                alpha=0.5,
                color=color,
                label=case["label"],
            )
            xyz = case["q"][f, strip] * 1000
            axes[1, col].plot(
                xyz[:, 1], xyz[:, 2], ".-", color=color, label=case["label"]
            )
        axes[0, col].set(
            title=f"Frame {f}: side-contact material IDs",
            xlabel="Rest x (mm)",
            ylabel="Rest y (mm)",
            xlim=(205, 235),
            ylim=(-190, -150),
        )
        axes[1, col].set(
            title=f"Same material row: rest x={x * 1000:.1f} mm",
            xlabel="Current y (mm)",
            ylabel="Current z (mm)",
        )
        axes[0, col].set_aspect("equal")
        axes[1, col].set_aspect("equal", adjustable="datalim")
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "contact-and-fold.png", dpi=160)
    plt.close(fig)

    width, height = 540, 440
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
            f"{3 * width}x{2 * height}",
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
            str(out / "comparison.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for c in cases:
        c["render"] = dict(
            q=c["q"],
            group=c["group"],
            tri=c["model"].surface_triangles,
            run_id="1",
            sweeps=20,
            summary=dict(substeps=1),
            metrics=[dict(cloth_max_z_mm=0, negative_tets=0)] * 204,
        )
    try:
        for f in range(205):
            canvas = Image.new("RGB", (3 * width, 2 * height))
            # Identical camera for all cases, following the same prescribed lift.
            lift = (
                cases[0]["q"][f, cases[0]["group"] > 0, 2].max()
                - cases[0]["q"][0, cases[0]["group"] > 0, 2].max()
            )
            for row, (center, span) in enumerate(
                [
                    (np.array([0.36, 0, 0.13]), 0.62),
                    (np.array([0.22, -0.175, 0.020 + lift]), 0.11),
                ]
            ):
                eye = np.array([1.0, -0.5, 0.4])
                eye /= np.linalg.norm(eye)
                right = np.cross([0, 0, 1], eye)
                right /= np.linalg.norm(right)
                up = np.cross(eye, right)

                def project(points, _center, _span, w, h, _zoom):
                    local = points - center
                    return np.c_[
                        w / 2 + local @ right * h / span, h / 2 - local @ up * h / span
                    ], local @ eye

                renderer.project = project
                for col, c in enumerate(cases):
                    im = renderer.render(c["render"], f, width, height, True)
                    d = ImageDraw.Draw(im)
                    d.rectangle((0, 0, width, 60), fill="#152433")
                    d.text((10, 5), c["label"], font=renderer.font(18), fill="white")
                    d.text(
                        (10, 32),
                        f"Frame {f}/204 | 20x5 RF | dt 1/120 | 4x slow",
                        font=renderer.font(14),
                        fill="#c3d8e8",
                    )
                    d.rectangle((0, height - 32, width, height), fill="white")
                    if f:
                        r = c["report"]["rows"][f - 1]
                        force = r.get("normal_sum_N", r.get("normal_force_sum_N"))
                        d.text(
                            (10, height - 25),
                            f"Normal loads L/R: {force[0]:.1f} / {force[1]:.1f} N",
                            font=renderer.font(16),
                            fill="#253447",
                        )
                    canvas.paste(im, (col * width, row * height))
            proc.stdin.write(np.asarray(canvas).tobytes())
            if f in frames:
                canvas.save(out / f"comparison-{f}.png")
    finally:
        proc.stdin.close()
    assert proc.wait() == 0


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument(
        "--root", type=Path, default=Path("results/multi-rigid-body-design")
    )
    a = ap.parse_args()
    out = a.root / "soft-rigid-shape-comparison"
    out.mkdir(exist_ok=True)
    names = [
        "soft-slip-original-k1600",
        "cloth-grasp-preload-gap085",
        "cloth-grasp-preload-gap082",
    ]
    labels = ["Soft / original closure", "Rigid / gap 0.85 mm", "Rigid / gap 0.82 mm"]
    cases = [load(a.root / name) for name in names]
    count = verify_cloth(cases)
    results = []
    for c, label in zip(cases, labels):
        c["label"] = label
        result = dict(case=c["path"].name, frames={})
        for frame in [64, 108, 120, 132, 144, 156, 180, 204]:
            _, values = footprint(c, frame)
            values["side_material_slip_from_108_mm"] = (
                slip(c, frame) if frame >= 108 else None
            )
            delta = (c["q"][frame, :count] - cases[0]["q"][frame, :count]) * 1000
            values["cloth_rms_distance_from_soft_mm"] = float(
                np.sqrt((delta**2).sum(1).mean())
            )
            result["frames"][frame] = values
        results.append(result)
    (out / "metrics.json").write_text(
        json.dumps(
            dict(
                cloth_arrays_equal=True,
                contact_parameters_equal=True,
                solver_budget_equal=True,
                cloth_vertices=count,
                cases=results,
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(results, indent=2), flush=True)
    visuals(cases, out, [108, 132, 204])


if __name__ == "__main__":
    main()
