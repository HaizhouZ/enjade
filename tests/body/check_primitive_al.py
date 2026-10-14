"""Existing AL update evaluated at frozen points, with independent prior-slip oracle."""

# ruff: noqa: E402, E741
import json
from pathlib import Path
import sys

sys.path.insert(0, "src")
import numpy as np
import torch
import tilelang.language.common as T
from vertex_lab.aot.tile_backend import jit
from vertex_lab.contact.tile_contact_slots import (
    finish_slot_point,
    EPISODE_DECAY,
    EPISODE_GAP_TOLERANCE,
)
from vertex_lab.common.fields import Field
from vertex_lab.model.body_model import rotation


@jit
def program():
    @T.prim_func
    def main(
        F: T.Tensor((8, 1), "float32"),
        Q: T.Tensor((8, 4, 3), "float32"),
        Counts: T.Tensor((8, 3), "int32"),
        Settings: T.Tensor((8, 14), "float32"),
        Ids: T.Tensor((8, 4, 1), "int32"),
        Weights: T.Tensor((8, 4, 1), "float32"),
        Data: T.Tensor((8, 32, 1), "float32"),
        State: T.Tensor((8, 4, 1), "float32"),
        Episode: T.Tensor((8, 1), "float32"),
        Rows: T.Tensor((8, 1), "int32"),
        Previous: T.Tensor((8, 1), "int32"),
        I: T.Tensor((64,), "int32"),
        Pose: T.Tensor((8, 2, 7), "float32"),
    ):
        with T.Kernel(8, threads=32) as w:
            if T.get_thread_binding() == 0:
                finish_slot_point(
                    F,
                    Q,
                    Counts,
                    Settings,
                    Ids,
                    Weights,
                    Data,
                    State,
                    Episode,
                    Rows,
                    Previous,
                    I,
                    w,
                    0,
                    w,
                    pose=Pose,
                )

    return main


def main():
    rng = np.random.default_rng(814)
    pose = np.zeros((8, 2, 7), np.float32)
    prior = pose.copy()
    for w in range(8):
        for b in range(2):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = rng.uniform(-1, 1)
            pose[w, b, :3] = rng.normal(size=3) * 0.03
            pose[w, b, 3:] = np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]
    prior = pose.copy()
    prior[:, :, :3] += rng.normal(size=(8, 2, 3)) * 0.003
    q = rng.normal(size=(8, 4, 3)).astype(np.float32) * 0.03
    oldq = q + rng.normal(size=q.shape) * 0.003
    data = np.zeros((8, 32, 1), np.float32)
    data[:, 16:18, 0] = [1, 2]
    data[:, 20:26, 0] = rng.normal(size=(8, 6)) * 0.03
    ids = np.tile(np.arange(4, dtype=np.int32)[None, :, None], (8, 1, 1))
    weights = np.tile(
        np.array([1, -0.2, -0.3, -0.5], np.float32)[None, :, None], (8, 1, 1)
    )
    state = np.zeros((8, 4, 1), np.float32)
    state[:, 3, 0] = 1000
    settings = np.zeros((8, 14), np.float32)
    settings[:, 5] = 1000
    expected = state.copy()
    episodes = np.ones((8, 1), np.float32)
    for w in range(8):
        points = q[w].astype(float).copy()
        old = oldq[w].copy()
        for b in range(2):
            local = data[w, 20 + 3 * b : 23 + 3 * b, 0]
            points[b] = pose[w, b, :3] + rotation(pose[w, b, 3:]) @ local
            old[b] = prior[w, b, :3] + rotation(prior[w, b, 3:]) @ local
        x = weights[w, :, 0] @ points
        xp = weights[w, :, 0] @ old
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        data[w, :3, 0] = xp
        data[w, 3:6, 0] = normal
        data[w, 12, 0] = 0.5
        data[w, 14, 0] = 0.0001
        data[w, 15, 0] = normal @ x + (w - 3.5) * 0.001
        state[w, :3, 0] = normal * 0.4
        # Use the stored FP32 values as the original law's independent inputs.
        normal = data[w, 3:6, 0].astype(float)
        lam = state[w, :3, 0].astype(float)
        depth = data[w, 15, 0] - normal @ x
        slip = x - data[w, :3, 0]
        fn = max(
            0, normal @ lam + 1000 * (depth if depth < 0 else depth - data[w, 14, 0])
        )
        tangent = (
            lam - normal * (normal @ lam) - 1000 * (slip - normal * (normal @ slip))
        )
        length = np.linalg.norm(tangent)
        if length > 0.5 * fn:
            tangent *= 0.5 * fn / length
        force = normal * fn + tangent
        expected[w, :3, 0] = force
        if normal @ force > 0:
            expected[w, 3, 0] += 1000 * max(depth, 0)
        if depth < -EPISODE_GAP_TOLERANCE and fn <= 0:
            episodes[w, 0] = EPISODE_DECAY
    I = np.zeros(64, np.int32)
    I[Field.length_scale] = 0
    arrays = [
        np.ones((8, 1), np.float32),
        q,
        np.zeros((8, 3), np.int32),
        settings,
        ids,
        weights,
        data,
        state,
        np.ones((8, 1), np.float32),
        np.zeros((8, 1), np.int32),
        np.full((8, 1), -1, np.int32),
        I,
        pose,
    ]
    tensors = [torch.as_tensor(x.copy(), device="cuda") for x in arrays]
    program()(*tensors)
    actual = tensors[7].cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-5)
    np.testing.assert_array_equal(tensors[8].cpu(), episodes)
    assert (
        torch.count_nonzero(tensors[2]) == 0 and torch.count_nonzero(tensors[10]) == 0
    )
    result = dict(
        status="pass",
        worlds=8,
        max_abs=float(np.max(np.abs(actual - expected))),
        prior_slip=True,
        separating_episode=True,
    )
    p = Path("results/primitive-geometry-attempt/al.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
