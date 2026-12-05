"""Replay recorded Wuji hand surfaces and a tetrahedral ball in Viser."""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from viser.transforms import SO3

from enjade.common.viewer_replay import serve_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    asset = args.asset
    links = json.loads(next(asset.glob("*.superdex_bot")).read_text())["links"]
    links = {link["name"]: link for link in links}
    with np.load(args.recording / "trajectory.npz") as original:
        dt = float(original["dt"])
        n = len(original["mass"])
        q = np.load(args.recording / "render/trajectory.npz")["q"]
        if not np.array_equal(np.sort(original["q"], axis=1), np.sort(q, axis=1)):
            raise ValueError("The visual recording must match the simulated surface")
    with np.load(args.recording / "render/model.npz") as model:
        bodies = json.loads(str(model["metadata"]))["bodies"]
        faces = model["tri_indices"]
        surface = model["surface_tri_indices"]
        rigid_faces = surface[(surface >= n).all(axis=1)] - n

    translations, rotations, visuals = [], [], []
    offset = n
    for j, body in enumerate(bodies):
        points = np.asarray(body["points"])
        tracked = q[:, offset:offset + len(points)].astype(float)
        offset += len(points)
        # Recover link transforms from recorded vertices, including welded pads and nails.
        local = points - points.mean(0)
        mapping = np.linalg.pinv(local) @ (tracked - tracked.mean(1, keepdims=True))
        u, _, vh = np.linalg.svd(mapping)
        u[:, :, -1] *= np.sign(np.linalg.det(u @ vh))[:, None]
        rot = u @ vh
        translations.append(tracked.mean(1) - points.mean(0) @ rot)
        rotations.append(SO3.from_matrix(rot.swapaxes(1, 2)).wxyz)
        scene = trimesh.load_scene(asset / links[body["name"]]["renderModel"])
        for node in scene.graph.nodes_geometry:
            matrix, name = scene.graph[node]
            mesh = scene.geometry[name].copy()
            mesh.apply_transform(matrix)
            vertices = mesh.vertices[:, [0, 2, 1]] * (1, -1, 1)
            material = mesh.visual.material.name or ""
            color = (245, 184, 17) if "Rubber" in material else (168, 189, 196)
            if "Nail" in material or "face" in material:
                color = (64, 77, 84)
            visuals.append((j, vertices.astype(np.float32), mesh.faces, color))
    assert offset == q.shape[1]
    serve_recording(args.port, "Wuji Hand", q, np.stack(translations, 1), np.stack(rotations, 1),
                    dt, n, faces, rigid_faces, visuals, recording=args.recording,
                    eye=(0.27, -0.21, 0.165),
                    center=(0.01, 0.0, 0.105), cell=0.02, initial_speed="0.5×",
                    phase=lambda i: f"Ball clearance {q[i, :n, 2].min() * 1000:.1f} mm")


if __name__ == "__main__":
    main()
