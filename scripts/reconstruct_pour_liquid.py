"""Render-only surfaces for freely flowing MPM liquid; no container clipping."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import trimesh


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--stride", type=int, default=3)
    a = ap.parse_args()
    data = np.load(a.directory / "trajectory.npz")
    meta = json.loads((a.directory / "run.json").read_text())
    report = json.loads((a.directory / "report.json").read_text())
    out = a.directory / "surfaces"
    out.mkdir(exist_ok=True)
    rows = []
    particle_spacing = meta.get("particle_spacing", 0.006)
    spacing = min(0.002, particle_spacing / 4)
    padding = 2.5 * particle_spacing
    for frame in range(0, len(data["q"]), a.stride):
        points = data["q"][frame]
        origin = np.floor((points.min(0) - padding) / spacing) * spacing
        shape = np.ceil((points.max(0) + padding - origin) / spacing).astype(int) + 1
        density = np.zeros(shape, np.float32)
        grid = (points - origin) / spacing
        base = np.floor(grid).astype(int)
        frac = grid - base
        for bits in np.ndindex(2, 2, 2):
            ids = base + bits
            weights = np.prod(np.where(bits, frac, 1 - frac), axis=1)
            np.add.at(density, tuple(ids.T), weights)
        density = gaussian_filter(
            density, 0.58 * particle_spacing / spacing, mode="constant"
        )
        target = (
            meta.get("initial_volume_ml", meta.get("initial_liquid_ml"))
            * 1e-6
            * report["rows"][frame]["volume_ratio"]
        )
        low, high = 0.0, float(density.max())
        for _ in range(18):
            level = (low + high) / 2
            v, f, _, _ = marching_cubes(density, level=level, spacing=(spacing,) * 3)
            mesh = trimesh.Trimesh(v + origin, f, process=False)
            if mesh.volume < 0:
                mesh.invert()
            trimesh.smoothing.filter_taubin(mesh, iterations=8)
            ratio = mesh.volume / target
            if abs(ratio - 1) < 0.003:
                break
            if ratio > 1:
                low = level
            else:
                high = level
        assert mesh.is_watertight and np.isfinite(mesh.vertices).all()
        assert abs(ratio - 1) < 0.003
        np.savez_compressed(
            out / f"liquid-{frame:04d}.npz",
            vertices=mesh.vertices.astype(np.float32),
            faces=mesh.faces.astype(np.int32),
        )
        rows.append(
            dict(frame=frame, volume_ratio=float(ratio), watertight=mesh.is_watertight)
        )
    (out / "reconstruction.json").write_text(
        json.dumps(
            dict(
                spacing_m=spacing,
                sigma_m=0.58 * particle_spacing,
                taubin_iterations=8,
                container_clipping=False,
                rows=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
