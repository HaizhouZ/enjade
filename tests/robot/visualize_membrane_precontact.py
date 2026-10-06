"""Same-scale geometry and physical motion metrics for the saved PSD comparison."""

# ruff: noqa: E402
import json
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["src", "scripts"]
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from vertex_lab.model import Model
from render_depth import render
from render_grasp_iterations import font

OUT = Path("results/franka-fixture-attribution/membrane-split/visual")
CASES = [
    (
        "Old normal + old tangent",
        Path("results/cloth-oscillation-fix/two-gripper-inner10"),
    ),
    ("Old normal + new tangent", OUT.parent / "old-normal-new-tangent/precontact"),
    ("New normal + new tangent", Path("results/two-gripper-tangent-final")),
]


def load(label, directory):
    model = Model.load(directory / "model.npz")
    raw = np.load(directory / "trajectory.npz")
    q = raw["q"][:26].astype(float)
    dt = float(raw["dt"])
    n, d = model.soft_vertex_count, model.data
    cloth = q[:, :n]
    weights = d["particle_mass"][:n].astype(float)
    weights /= weights.sum()
    com = np.einsum("tni,n->ti", cloth, weights)
    z = cloth[:, :, 2]
    velocity = np.diff(cloth, axis=0) / dt
    z_rms = np.sqrt(np.einsum("tn,n->t", (z - com[:, 2, None]) ** 2, weights))
    f = np.stack(
        [
            cloth[:, d["tri_indices"][:, j]] - cloth[:, d["tri_indices"][:, 0]]
            for j in (1, 2)
        ],
        -1,
    ) @ d["tri_poses"].astype(float)
    singular = np.linalg.svd(f, compute_uv=False)
    mu = d["tri_materials"][:, 0].astype(float)
    lam = mu + d["tri_materials"][:, 1].astype(float)
    # Algebraically equivalent rest-subtracted stable-NH energy, without cancellation.
    aa = np.sum(f[..., 0] ** 2, axis=-1)
    bb = np.sum(f[..., 1] ** 2, axis=-1)
    ab = np.sum(f[..., 0] * f[..., 1], axis=-1)
    j = np.linalg.norm(np.cross(f[..., 0], f[..., 1]), axis=-1)
    shear = ((aa - bb) ** 2 + 4 * ab**2) / (aa + bb + 2 * j)
    energy = np.sum(0.5 * d["tri_areas"] * (mu * shear + lam * (j - 1) ** 2), axis=1)
    energy -= energy[0]
    report = dict(
        label=label,
        directory=str(directory),
        cloth_vertices=n,
        cloth_width_mm=np.ptp(cloth[0], axis=0).tolist(),
        frame15_z_range_mm=(1000 * np.array([z[15].min(), z[15].max()])).tolist(),
        frame25_z_range_mm=(1000 * np.array([z[25].min(), z[25].max()])).tolist(),
        max_height_range_mm=float(np.ptp(z, axis=1).max() * 1000),
        max_height_rms_about_com_mm=float(z_rms.max() * 1000),
        max_com_height_mm=float(com[:, 2].max() * 1000),
        frame15_membrane_uJ=float(energy[15] * 1e6),
        max_membrane_uJ=float(energy.max() * 1e6),
        max_principal_extension_percent=float((singular.max() - 1) * 100),
        max_upward_speed_after_frame5_mm_s=float(velocity[5:, :, 2].max() * 1000),
        max_rms_speed_after_frame5_mm_s=float(
            np.sqrt(
                np.einsum("tni,tni,n->t", velocity[5:], velocity[5:], weights)
            ).max()
            * 1000
        ),
        time_s=(np.arange(26) * dt).tolist(),
        z_min_mm=(z.min(1) * 1000).tolist(),
        z_max_mm=(z.max(1) * 1000).tolist(),
        com_z_mm=(com[:, 2] * 1000).tolist(),
        membrane_uJ=(energy * 1e6).tolist(),
        height_rms_mm=(z_rms * 1000).tolist(),
        extension_percent=((singular.max((1, 2)) - 1) * 100).tolist(),
    )
    report["cloth_width_mm"] = (np.ptp(cloth[0], axis=0) * 1000).tolist()
    group = np.r_[
        np.zeros(n, int),
        *[np.full(len(b.points), i + 1, int) for i, b in enumerate(model.bodies)],
    ]
    ground = np.array(
        [[0.265, -0.04, 0], [0.345, -0.04, 0], [0.345, 0.04, 0], [0.265, 0.04, 0]]
    )
    start = len(q[0])
    full = np.concatenate([q, np.broadcast_to(ground, (len(q), 4, 3))], axis=1)
    case = dict(
        q=full,
        tri=np.vstack(
            [
                model.surface_triangles,
                [[start, start + 1, start + 2], [start, start + 2, start + 3]],
            ]
        ),
        group=np.r_[group, np.full(4, len(model.bodies) + 1)],
    )
    return case, report


def main():
    OUT.mkdir(exist_ok=True)
    loaded = [load(label, path) for label, path in CASES]
    colors = np.array(
        [
            [64, 153, 201],
            [130, 133, 140],
            [205, 150, 90],
            [205, 150, 90],
            [130, 133, 140],
            [180, 120, 190],
            [180, 120, 190],
            [180, 176, 167],
        ]
    )
    width, height = 480, 330
    eye = np.array([0.6, -1, 0.35])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)

    def panel(case, frame, center, span):
        def project(points, unused_center, unused_span, w, h, zoom):
            x = points - center
            return np.c_[
                w / 2 + x @ right * h / span, h / 2 - x @ up * h / span
            ], x @ eye

        return render(case, frame, project, colors, width, height)

    def picture(frame, slow):
        im = Image.new("RGB", (3 * width, 2 * height + 80), "#f1f4f7")
        draw = ImageDraw.Draw(im)
        draw.text(
            (14, 8),
            f"Frame {frame}/25 | t={frame / 120:.4f} s | "
            + ("8x slow replay" if slow else "real time")
            + " | 20x10 RF | identical inputs",
            font=font(20),
            fill="#152433",
        )
        for c, (case, report) in enumerate(loaded):
            im.paste(
                panel(case, frame, np.array([0.305, 0, 0.030]), 0.080), (c * width, 80)
            )
            # Cloth crop uses the same metric in all three coordinates: no z stretch.
            im.paste(
                panel(case, frame, np.array([0.305, 0, 0.001]), 0.045),
                (c * width, height + 80),
            )
            draw.text(
                (c * width + 10, 42), report["label"], font=font(18), fill="#152433"
            )
            draw.text(
                (c * width + 10, height + 90),
                "Cloth detail: no vertical exaggeration",
                font=font(15),
                fill="black",
            )
            zmin, zmax = report["z_min_mm"][frame], report["z_max_mm"][frame]
            draw.text(
                (c * width + 10, 2 * height + 50),
                f"z: {zmin:.3f}..{zmax:.3f} mm",
                font=font(17),
                fill="black",
            )
            # 10mm horizontal scale bar in cloth crop.
            x0, y0 = c * width + width - 100, 2 * height + 25
            draw.line((x0, y0, x0 + height * 0.010 / 0.045, y0), fill="black", width=3)
            draw.text((x0, y0 - 22), "10 mm", font=font(15), fill="black")
        return im

    for frame in (0, 15, 25):
        picture(frame, False).save(OUT / f"frame-{frame:02d}.png")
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
            f"{3 * width}x{2 * height + 80}",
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
            str(OUT / "comparison.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        # Four real-time repeats, then one explicitly labeled 8x slow replay.
        for _ in range(4):
            for frame in range(0, 26, 4):
                proc.stdin.write(picture(frame, False).tobytes())
        for frame in range(26):
            raw = picture(frame, True).tobytes()
            proc.stdin.write(raw)
            proc.stdin.write(raw)
    finally:
        proc.stdin.close()
    assert proc.wait() == 0
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for _, r in loaded:
        axes[0, 0].plot(r["time_s"], r["z_max_mm"], label=r["label"])
        axes[0, 1].plot(r["time_s"], r["height_rms_mm"], label=r["label"])
        axes[1, 0].plot(r["time_s"], r["membrane_uJ"], label=r["label"])
        axes[1, 1].plot(r["time_s"], r["extension_percent"], label=r["label"])
    for ax, title in zip(
        axes.flat,
        (
            "Maximum cloth height (mm)",
            "Height RMS about COM (mm)",
            "Membrane energy above initial (microjoules)",
            "Maximum principal extension (%)",
        ),
    ):
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.25)
    axes[0, 0].axhline(1, color="gray", ls=":", label="Initial height")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("First 25 steps: 50 x 50 mm cloth, 121 vertices; same camera/units")
    fig.tight_layout()
    fig.savefig(OUT / "motion.png", dpi=160)
    (OUT / "motion.json").write_text(json.dumps([r for _, r in loaded], indent=2))
    for _, r in loaded:
        print({k: v for k, v in r.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
