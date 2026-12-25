"""Reconstruct the MPM sand surface for the Franka sand bag renderer."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument(
        "--sigma", type=float, default=0.58, help="Gaussian width in particle spacings"
    )
    a = ap.parse_args()
    if a.stride < 1 or not (np.isfinite(a.sigma) and a.sigma > 0):
        ap.error("Stride and Gaussian width must be positive")
    data = np.load(a.directory / "trajectory.npz")
    meta = json.loads((a.directory / "run.json").read_text())
    report = json.loads((a.directory / "report.json").read_text())
    out = a.directory / "surfaces"
    out.mkdir(exist_ok=True)
    rows = []
    particle_spacing = meta.get("particle_spacing", 0.006)
    spacing = min(0.002, particle_spacing / 4)
    padding = max(2.5, 4 * a.sigma) * particle_spacing
    positions = data["q"]
    for frame in range(0, len(positions), a.stride):
        points = positions[frame]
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
            density, a.sigma * particle_spacing / spacing, mode="constant"
        )
        target = (
            meta["initial_volume_ml"] * 1e-6 * report["rows"][frame]["volume_ratio"]
        )
        # Estimate the iso-level by voxel volume, then refine against the
        # smoothed triangle mesh. Keep all components including detached grains.
        low, high = 0.0, float(density.max())
        voxels = min(density.size, max(1, round(target / spacing**3)))
        level = float(np.partition(density.ravel(), -voxels)[-voxels])
        if not low < level < high:
            level = (low + high) / 2
        previous = None
        for _ in range(22):
            # A saddle at the sampled level can produce a nonmanifold edge.
            # Retry nearby levels before smoothing and still require both
            # watertightness and the same volume tolerance for every frame.
            for bias in (0.0, 1e-5, -1e-5, 0.0002, -0.0002, 0.001, -0.001):
                candidate = level * (1 + bias)
                if not low <= candidate <= high:
                    continue
                v, f, _, _ = marching_cubes(
                    density, level=candidate, spacing=(spacing,) * 3
                )
                mesh = trimesh.Trimesh(v + origin, f, process=False)
                if mesh.is_watertight:
                    level = candidate
                    break
            else:
                raise ValueError(
                    f"Could not reconstruct a closed surface at frame {frame}"
                )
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
            estimate = (low + high) / 2
            if previous is not None and ratio != previous[1]:
                trial = level - (ratio - 1) * (level - previous[0]) / (
                    ratio - previous[1]
                )
                if low < trial < high:
                    estimate = trial
            previous = level, ratio
            level = estimate
        assert mesh.is_watertight and np.isfinite(mesh.vertices).all()
        assert abs(ratio - 1) < 0.003
        np.savez_compressed(
            out / f"sand-{frame:04d}.npz",
            vertices=mesh.vertices.astype(np.float32),
            faces=mesh.faces.astype(np.int32),
        )
        rows.append(
            {
                "frame": frame,
                "volume_ratio": float(ratio),
                "watertight": mesh.is_watertight,
                "components": int(mesh.body_count),
            }
        )
    (out / "reconstruction.json").write_text(
        json.dumps(
            {
                "spacing_m": spacing,
                "sigma_m": a.sigma * particle_spacing,
                "taubin_iterations": 8,
                "container_clipping": False,
                "rows": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
