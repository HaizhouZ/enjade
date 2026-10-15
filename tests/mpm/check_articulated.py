"""Condensed MPM/rigid/joint action and capture-state preservation."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "examples")]
import numpy as np
from franka_pour import make_scene
from operator_oracle import matrix


def main():
    sim, bridge, _, _, _ = make_scene(frames=2, steps_per_frame=8, motion="dynamic")
    w = bridge.world
    state = [
        sim.x,
        sim.v,
        sim.F,
        sim.G,
        w.body_pose,
        w.body_velocity,
        w.joint_state,
        w.joint_multiplier,
        w.joint_control,
    ]
    before = [a.clone() for a in state]
    sim.enable_graph()
    for actual, expected in zip(state, before):
        assert np.array_equal(actual.numpy(), expected.numpy()), (
            "Graph warmup did not restore articulated state"
        )
    sim.step(4)
    pcg = bridge.pcg
    pcg.initialize(*bridge.batch.args, 0)
    assembled = matrix(pcg)
    rng = np.random.default_rng(745)
    vectors = [
        rng.normal(size=(assembled.shape[0] // 3, 3, 1)).astype(np.float32)
        for _ in range(2)
    ]
    actions = [(assembled @ vector.ravel()).reshape(vector.shape) for vector in vectors]
    u, v = [x.astype(float) for x in vectors]
    uv = float((u * actions[1]).sum())
    vu = float((v * actions[0]).sum())
    uu = float((u * actions[0]).sum())
    np.testing.assert_allclose(uv, vu, rtol=2e-4, atol=0.02)
    assert uu > 0
    print("PASS MPM/articulated action symmetry", uv, vu, "uAu", uu)
    print("PASS capture restores particle/body/joint history and control")


if __name__ == "__main__":
    main()
