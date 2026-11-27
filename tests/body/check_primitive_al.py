"""Contact history consumes recovered force; endpoint geometry only grows penalty."""

# ruff: noqa: E402, E741
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np
import cuda.bindings.driver as cuda
from cutlass import cute

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field
from vertex_lab.contact.contact_area import EPISODE_DECAY
from vertex_lab.model.body_model import rotation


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
    state = np.zeros((8, 1, 8), np.float32)
    state[:, 0, 7] = 1
    state[:, 0, 3] = 1000
    settings = np.zeros((8, 14), np.float32)
    settings[:, 5] = 1000
    expected = state.copy()
    episodes = np.ones((8, 1), np.float32)
    inputs = np.zeros((8, 1, 20), np.float32)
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
        state[w, 0, 4:7] = normal
        data[w, 12, 0] = 0.5
        data[w, 14, 0] = 0.0001
        data[w, 15, 0] = normal @ x + (w - 3.5) * 0.001
        state[w, 0, :3] = normal * 0.4
        # Use the stored FP32 values as the original law's independent inputs.
        normal = state[w, 0, 4:7].astype(float)
        lam = state[w, 0, :3].astype(float)
        depth = data[w, 15, 0] - normal @ x
        slip = x - data[w, :3, 0]
        fn = max(
            0, normal @ lam + 1000 * (depth if depth < 0 else depth - data[w, 14, 0])
        )
        # Deliberately disagree with the endpoint AL force, including a
        # recovered zero despite a penetrating endpoint and the reverse.
        recovered = normal * (0.0 if w % 2 == 0 else 0.125)
        inputs[w, 0, 17:20] = recovered
        expected[w, 0, :3] = recovered
        if fn > 0:
            expected[w, 0, 3] += 1000 * max(depth, 0)
        if normal @ recovered <= 0:
            episodes[w, 0] = EPISODE_DECAY
    I = np.zeros((8, 64), np.int32)
    I[:, Field.length_scale] = 0
    arrays = [
        np.ones((8, 1), np.float32),
        q,
        np.zeros((8, 3), np.int32),
        settings,
        ids,
        weights,
        data,
        state,
        np.zeros((8, 1), np.int32),
        np.full((8, 1), -1, np.int32),
        I,
        pose,
        inputs,
    ]
    tensors = [rt.tensor(x.copy(), device="cuda") for x in arrays]
    tensors[2][:, 1] = 1
    control = rt.zeros((8, 6), dtype=rt.int32)
    fields = (control, tensors[6], tensors[4], tensors[9], tensors[8], tensors[7],
              tensors[5], tensors[12], tensors[10], tensors[3], tensors[2], tensors[1], tensors[11])
    descriptors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in fields]
    programs().contact.contact_area.finish(True)(*descriptors, 1, cuda.CUstream(rt.current_stream().cuda_stream))
    actual = tensors[7].numpy()
    np.testing.assert_allclose(
        actual[:, :, :4], expected[:, :, :4], rtol=3e-5, atol=2e-5
    )
    np.testing.assert_array_equal(actual[:, :, 7], episodes)
    assert (
        np.count_nonzero(tensors[2].numpy()[:, (0, 2)]) == 0
        and np.count_nonzero(tensors[9].numpy()) == 0
    )
    result = dict(
        status="pass",
        worlds=8,
        max_abs=float(np.max(np.abs(actual[:, :, :4] - expected[:, :, :4]))),
        recovered_force_only=True,
        penalty_growth_preserved=True,
        force_episode=True,
    )
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "build/checks/primitive-al.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
