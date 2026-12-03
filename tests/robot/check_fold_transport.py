"""Reject a fold whose grasp patch leaves the hand before scheduled opening."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np

from vertex_lab.model.body_model import rotation
from vertex_lab.model.scene import Model


def check(directory, reference=None):
    meta = json.loads((directory / "run.json").read_text())
    model = Model.load(directory / "model.npz")
    data = np.load(directory / "trajectory.npz")
    q, hand = data["q"], data["pose"][:, 7]
    rest = np.asarray(model.rest)[: model.soft_vertex_count]
    first = np.flatnonzero(
        (abs(rest[:, 0] - 0.22) < 0.016) & (abs(rest[:, 1] + 0.17525) < 0.02)
    )
    def interval(release):
        return tuple(round(t / meta["dt"]) for t in (release - 2.0, release))

    phases = [(first, *interval(meta["fold_release_s"]))]
    if meta["folds"] == 2:
        second = meta["second_fold"]
        if meta.get("controller_mode") == "state_based_second_grasp":
            feedback = json.loads((directory / "state-controller.json").read_text())
            assert feedback["state"] == "done", feedback["failure"]
            events = {row["state"]: row["frame"] for row in feedback["events"]}
            begin, end = events["transfer"], events["release"]
        else:
            begin, end = interval(second["release_s"])
        phases.append((second["moving_vertex_ids"], begin, end))
    frames = []
    for ids, begin, end in phases:
        assert 0 <= begin < end < len(q), "Incomplete transport interval"
        center = q[begin : end + 1, ids].mean(axis=1)
        poses = hand[begin : end + 1]
        if poses.shape[1] == 12:
            frame = poses[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
            relative = np.linalg.solve(frame, (center - poses[:, :3])[..., None])[
                ..., 0
            ]
        else:
            relative = np.einsum(
                "fi,fij->fj",
                center - poses[:, :3],
                np.array([rotation(pose[3:]) for pose in poses]),
            )
        drift = np.linalg.norm(relative - relative[0], axis=1)
        patch = rest[ids]
        diameter = np.linalg.norm(patch[:, None] - patch[None, :], axis=2).max()
        row = dict(
            begin_frame=begin,
            opening_frame=end,
            max_hand_relative_drift_m=float(drift.max()),
            patch_rest_diameter_m=float(diameter),
            patch_lift_m=float(center[:, 2].max() - center[0, 2]),
            worst_frame=begin + int(drift.argmax()),
        )
        assert np.isfinite(drift).all() and drift.max() < diameter, row
        assert row["patch_lift_m"] > 0, f"Grasp patch never lifted during transport: {row}"
        frames.append(row)
    result: dict[str, object] = dict(no_early_release=True, folds=frames)
    if reference is not None:
        baseline = np.load(reference / "trajectory.npz")
        # Closure and preload precede the first lift; transport alone misses
        # the regression where cloth buckles upward beside the fingertip.
        end = round((meta["fold_release_s"] - 2.0) / meta["dt"])
        error = np.max(
            np.abs(
                q[: end + 1, : model.soft_vertex_count]
                - baseline["q"][: end + 1, : model.soft_vertex_count]
            )
        )
        assert error < 1e-7, f"First-clamp shape differs from baseline by {error} m"
        result["first_clamp_max_position_error_m"] = float(error)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.reference), indent=2))
