"""Replay a recorded Franka fold in Viser without starting a physics solver."""
import argparse
from pathlib import Path

import numpy as np
from viser.transforms import SO3

from enjade import Model
from enjade.common.viewer_replay import serve_recording
from franka_cloth_viewer import load_panda_visuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--visual-mjcf", type=Path, required=True)
    args = parser.parse_args()
    model = Model.load(args.recording / "model.npz")
    with np.load(args.recording / "trajectory.npz") as data:
        q, pose, dt = data["q"], data["pose"], float(data["dt"])
    n = model.soft_vertex_count
    if pose.shape != (len(q), len(model.bodies), 12) or len(model.rest) != q.shape[1]:
        raise ValueError("Expected an affine-body trajectory matching the saved model")
    visuals = load_panda_visuals(args.visual_mjcf, model)
    matrices = pose[..., 3:].reshape(len(q), -1, 3, 3).swapaxes(-1, -2)
    u, _, vh = np.linalg.svd(matrices)
    u[..., -1] *= np.linalg.det(u @ vh)[..., None]
    rotations = SO3.from_matrix(u @ vh).wxyz
    with np.load(args.recording / "model.npz") as data:
        faces = data["tri_indices"]
        surface = data["surface_tri_indices"]
        rigid_faces = surface[(surface >= n).all(axis=1)] - n

    serve_recording(args.port, "Franka", q, pose, rotations, dt, n, faces, rigid_faces, visuals,
                    recording=args.recording, eye=(1.04, -0.76, 0.61), center=(0.34, 0.0, 0.21), cell=0.05,
                    phase=lambda i: "Fold 1" if i < 600 else "Fold 2")


if __name__ == "__main__":
    main()
