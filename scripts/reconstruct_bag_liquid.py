"""Render-only particle density surface, bounded by the saved FEM bag interior."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import trimesh


def interior_mask(vertices, faces, origin, spacing, shape):
    """Parity along +x; triangle intersections evaluated at voxel sample y/z."""
    crossings = np.zeros(shape, np.int16)
    for face in vertices[faces]:
        coords = (face - origin) / spacing
        yz = coords[:, 1:]
        lo = np.maximum(np.floor(yz.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(yz.max(0)).astype(int), np.array(shape[1:]) - 1)
        if np.any(hi < lo):
            continue
        j, k = np.mgrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
        # Deterministic tiny ray offset avoids exact edges/vertices.
        y, z = j + 1.713e-6, k + 2.397e-6
        a, b, c = yz
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        wa = ((b[1] - c[1]) * (y - c[0]) + (c[0] - b[0]) * (z - c[1])) / den
        wb = ((c[1] - a[1]) * (y - c[0]) + (a[0] - c[0]) * (z - c[1])) / den
        wc = 1 - wa - wb
        valid = (wa >= 0) & (wb >= 0) & (wc >= 0)
        x = wa * coords[0, 0] + wb * coords[1, 0] + wc * coords[2, 0]
        ix = np.clip(np.ceil(x).astype(int), 0, shape[0] - 1)
        np.add.at(crossings, (ix[valid], j[valid], k[valid]), 1)
    return (np.cumsum(crossings, axis=0) % 2).astype(bool)


def reconstruct(points, bag, faces, target_volume, origin, shape, spacing):
    density = np.zeros(shape, np.float32)
    grid = (points - origin) / spacing
    base = np.floor(grid).astype(int)
    frac = grid - base
    for bx, by, bz in np.ndindex(2, 2, 2):
        bits = np.array([bx, by, bz])
        ids = base + bits
        weights = np.prod(np.where(bits, frac, 1 - frac), axis=1)
        np.add.at(density, tuple(ids.T), weights)
    # 8 mm smoothing scale resolves the 12.5 mm particle spacing; only rendering.
    density = gaussian_filter(density, 0.008 / spacing, mode="constant")
    mask = interior_mask(bag, faces, origin, spacing, shape)
    density[~mask] = 0
    desired = int(target_volume / spacing**3)
    values = density[mask]
    if desired >= np.count_nonzero(values):
        raise ValueError("Insufficient liquid density support for target volume")
    level = float(np.partition(values, len(values) - desired)[len(values) - desired])
    low, high = level / 2, level * 2
    for iteration in range(12):
        vertices, triangles, _, _ = marching_cubes(
            density, level=level, spacing=(spacing,) * 3
        )
        vertices += origin
        mesh = trimesh.Trimesh(vertices, triangles, process=False)
        if mesh.volume < 0:
            triangles = triangles[:, ::-1]
            mesh = trimesh.Trimesh(vertices, triangles, process=False)
        # Remove voxel stair steps from the display surface only.
        trimesh.smoothing.filter_taubin(mesh, iterations=16)
        vertices = mesh.vertices
        ratio = float(mesh.volume) / target_volume
        if abs(ratio - 1) < 0.002:
            break
        if ratio > 1:
            low = level
        else:
            high = level
        level = (low + high) / 2
    return (
        vertices.astype(np.float32),
        triangles.astype(np.int32),
        dict(
            volume_m3=float(mesh.volume),
            target_volume_m3=target_volume,
            watertight=bool(mesh.is_watertight),
            level=level,
        ),
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.directory / "trajectory.npz")
    report = json.loads((args.directory / "report.json").read_text())
    meta = json.loads((args.directory / "run.json").read_text())
    spacing = 0.0025
    origin = np.array([0.12, 0.12, 0.08])
    shape = (145, 145, 115)
    rows = []
    for frame in range(0, len(data["q"]), args.stride):
        v, f, row = reconstruct(
            data["q"][frame],
            data["bag"][frame],
            data["bag_triangles"],
            meta["initial_liquid_volume_liters"]
            / 1000
            * report["rows"][frame]["volume_ratio"],
            origin,
            shape,
            spacing,
        )
        assert row["watertight"] and np.isfinite(v).all()
        assert abs(row["volume_m3"] / row["target_volume_m3"] - 1) < 0.003, row
        np.savez_compressed(
            args.output / f"liquid-{frame:04d}.npz", vertices=v, faces=f
        )
        row["frame"] = frame
        rows.append(row)
        if frame % 20 == 0:
            print(row, flush=True)
    (args.output / "reconstruction.json").write_text(
        json.dumps(
            dict(
                spacing_m=spacing,
                gaussian_sigma_m=0.008,
                display_taubin_iterations=16,
                source=str(args.directory),
                description="Render-only density isosurface, volume matched to simulation and restricted to saved bag interior. Particle and FEM trajectories are unchanged.",
                rows=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
