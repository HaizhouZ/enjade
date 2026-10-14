"""Condensed MPM/rigid/joint action and capture-state preservation."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "examples")]
import numpy as np
from franka_pour import make_scene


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
        assert np.array_equal(np.asarray(actual), np.asarray(expected)), (
            "Graph warmup did not restore articulated state"
        )
    sim.step(4)
    pcg = bridge.pcg
    pcg.initialize(*bridge.batch.args, 0)
    print(
        "Product layout",
        pcg.n,
        pcg.products_count,
        pcg.body_product_offset,
        pcg.bodies,
        flush=True,
    )
    expected_rho = float(
        (
            pcg.direction.numpy().astype(np.float64)
            * pcg.residual.numpy().astype(np.float64)
        ).sum()
    )
    print("rho", float(pcg.scalars[0, 0]), expected_rho, flush=True)
    np.testing.assert_allclose(
        float(pcg.scalars[0, 0]), expected_rho, rtol=1e-5, atol=1e-8
    )
    pcg.matrix_action()
    expected_curvature = float(
        (
            pcg.direction.numpy().astype(np.float64)
            * pcg.action.numpy().astype(np.float64)
        ).sum()
    )
    print("curvature", float(pcg.scalars[2, 0]), expected_curvature, flush=True)
    np.testing.assert_allclose(
        float(pcg.scalars[2, 0]), expected_curvature, rtol=1e-5, atol=1e-8
    )
    rng = np.random.default_rng(745)
    vectors = [rng.normal(size=(pcg.n, 3, 1)).astype(np.float32) for _ in range(2)]
    flags = w.args[0][w.header[4] : w.header[4] + bridge.nodes].numpy()
    actions = []
    for v in vectors:
        v[: bridge.nodes][flags == 0] = 0
        v[bridge.nodes : bridge.nodes + bridge.surface] = 0
        for body_id, body in enumerate(w.model.bodies):
            if body.mode != "dynamic":
                offset = w.model.soft_vertex_count + 2 * body_id
                v[offset : offset + 2] = 0
        pcg.direction.copy_(np.asarray(v))
        pcg.matrix_action(reduce=False)
        actions.append(pcg.action.numpy().copy())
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
