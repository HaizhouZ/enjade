"""Plot measured in-plane stretch and per-outer trial/anchor for frame261."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def plot(path):
    m = np.load(path / "model.npz")
    d = np.load(path / "deformation-0261.npz")
    tri = m["tri_indices"]
    rest = m["rest"]
    p = m["tri_poses"]
    a = d["anchor"][:, 0]
    t = d["trial"][:, 0]

    def stretch(q):
        f = (
            np.stack(
                (
                    q[..., tri[:, 1], :] - q[..., tri[:, 0], :],
                    q[..., tri[:, 2], :] - q[..., tri[:, 0], :],
                ),
                -1,
            )
            @ p
        )
        return np.linalg.svd(f, compute_uv=False)[..., 0]

    sv = stretch(a[-1])
    cmap = plt.get_cmap("inferno")
    norm = matplotlib.colors.Normalize(1, 1.6)
    fig = plt.figure(figsize=(14, 4.4), layout="constrained")
    ax = fig.add_subplot(131)
    im = ax.tripcolor(
        rest[:, 0] * 1000,
        rest[:, 1] * 1000,
        tri,
        facecolors=sv,
        vmin=1,
        vmax=1.6,
        cmap=cmap,
    )
    v = tri[162]
    center = rest[v].mean(0) * 1000
    ax.scatter(center[0], center[1], facecolors="none", edgecolors="cyan", s=100)
    ax.annotate(
        "peak triangle: 1.580x",
        center[:2],
        xytext=(270, -145),
        arrowprops={"arrowstyle": "->", "color": "cyan"},
        color="tab:blue",
    )
    ax.set(
        title="Stretch on undeformed cloth (frame 261)",
        xlabel="Rest x (mm)",
        ylabel="Rest y (mm)",
        aspect="equal",
    )
    ax.set_xlim(180, 590)
    ax.set_ylim(-200, 210)
    fig.colorbar(im, ax=ax, label="Largest in-plane principal stretch", shrink=0.75)
    ax = fig.add_subplot(132, projection="3d")
    centers = rest[tri].mean(1)
    patch = (centers[:, 0] < 0.265) & (centers[:, 1] < -0.125)
    faces = a[-1, tri[patch]] * 1000
    ax.add_collection3d(
        Poly3DCollection(
            faces,
            facecolors=cmap(norm(sv[patch])),
            edgecolors="#777777",
            linewidths=0.35,
        )
    )
    ids = np.unique(tri[patch])
    q = a[-1, ids] * 1000
    ax.auto_scale_xyz(q[:, 0], q[:, 1], q[:, 2])
    ax.set_box_aspect(np.maximum(np.ptp(q, axis=0), 1))
    target = a[-1, v] * 1000
    ax.scatter(*target.T, c="cyan", s=18)
    for vi, xyz in zip(v, target):
        ax.text(*xyz, str(vi), fontsize=8)
    ax.set(
        title="Actual stretched patch (no magnification)",
        xlabel="x (mm)",
        ylabel="y (mm)",
        zlabel="z (mm)",
    )
    ax.view_init(25, -65)
    ax = fig.add_subplot(133)
    ax.plot(range(21), stretch(t)[:, 162], label="trial", color="tab:orange", lw=3)
    ax.plot(
        range(21), stretch(a)[:, 162], "o--", label="DAT anchor", color="tab:blue", ms=3
    )
    ax.set(
        title="Peak triangle, each outer",
        xlabel="Outer (0 = prediction)",
        ylabel="Largest principal stretch",
        ylim=(1.5, 1.65),
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(path / "deformation.png", dpi=170)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    plot(p.parse_args().path)
