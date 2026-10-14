"""Native joint operator symmetry, rigid response and capture lifecycle."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import numpy as np
import torch
from mpm_lite_contact import make_scene


def main():
    sim, bridge, _, body = make_scene(dynamic=True, sweeps=20, inner=5)
    print("Built coupled oracle", flush=True)
    sim.v[:, 0] = 0.1
    initial = sim.snapshot()
    sim.step()
    state = sim.snapshot()
    bv = bridge.world.body_snapshot()["velocity"][0]
    before = (sim.mass.cpu().numpy()[:, None] * initial["v"]).sum(0)
    after = (sim.mass.cpu().numpy()[:, None] * state["v"]).sum(0) + body.mass * bv
    assert bv[2] < -1e-7, bv
    assert 0 < bv[0] <= 0.501 * (-bv[2]), bv
    assert state["v"][:, 2].mean() > initial["v"][:, 2].mean(), state["v"][:, 2].mean()
    print("Rigid reaction velocity:", bv, "momentum delta:", after - before, flush=True)
    assert np.linalg.norm(after - before) < 0.002
    pcg = bridge.pcg
    pcg.initialize(*bridge.batch.args, 0)
    rng = np.random.default_rng(124)
    u, v = [rng.normal(size=(pcg.n, 3, 1)).astype(np.float32) for _ in range(2)]
    flags = (
        bridge.world.args[0][
            bridge.world.header[4] : bridge.world.header[4] + bridge.nodes
        ]
        .cpu()
        .numpy()
    )
    for vector in (u, v):
        vector[: bridge.nodes][flags == 0] = 0
        vector[bridge.nodes : bridge.nodes + bridge.surface] = 0
    actions = []
    for vector in (u, v):
        pcg.direction.copy_(torch.as_tensor(vector, device="cuda"))
        pcg.matrix_action(reduce=False)
        actions.append(pcg.action.cpu().numpy().copy())
    uv = float((u.astype(float) * actions[1]).sum())
    vu = float((v.astype(float) * actions[0]).sum())
    uu = float((u.astype(float) * actions[0]).sum())
    np.testing.assert_allclose(uv, vu, rtol=2e-4, atol=0.01)
    assert uu > 0, uu
    print(
        "PASS condensed grid/surface/rigid action symmetry:",
        uv,
        vu,
        "uAu:",
        uu,
        flush=True,
    )
    tensors = (
        sim.x,
        sim.v,
        sim.F,
        sim.G,
        bridge.q,
        bridge.world.body_pose,
        bridge.world.body_velocity,
    )
    from vertex_lab.common.storage_snapshot import snapshot_storages

    full = snapshot_storages(
        [sim.x, sim.v, sim.F, sim.G, sim.status, *bridge.state_tensors()]
    )
    saved = [t.clone() for t in tensors]
    sim.step()
    eager = [t.clone() for t in tensors]
    for destination, backup in full:
        destination.copy_(backup)
    sim.steps -= 1
    # Compare a restored eager replay as a control for P2C FP32 atomic ordering.
    sim.step()
    repeated = [t.clone() for t in tensors]
    for destination, backup in full:
        destination.copy_(backup)
    sim.steps -= 1
    sim.enable_graph()
    for a, b in zip(tensors, saved):
        np.testing.assert_array_equal(a.cpu().numpy(), b.cpu().numpy())
    sim.step()
    assert sim.status.item() == 0
    differences = {}
    for index, (actual, expected, repeat) in enumerate(zip(tensors, eager, repeated)):
        # Compare velocities by their one-step positional/angular effect; G by
        # its one-step deformation. A 2-micron displacement tolerance is well
        # below the 0.5-mm contact gap. P2C FP32 atomics are not deterministic.
        scale = sim.settings.dt if index in (1, 3, 6) else 1.0
        atol = 2e-6 if index in (0, 1, 4, 5, 6) else 2e-4
        actual_np, expected_np, repeat_np = [
            t.cpu().numpy() * scale for t in (actual, expected, repeat)
        ]
        differences[index] = dict(
            graph=float(np.max(np.abs(actual_np - expected_np))),
            eager_repeat=float(np.max(np.abs(repeat_np - expected_np))),
        )
        print("Capture tensor", index, differences[index], flush=True)
        np.testing.assert_allclose(actual_np, expected_np, rtol=2e-4, atol=atol)
        np.testing.assert_allclose(repeat_np, expected_np, rtol=2e-4, atol=atol)
    print("Capture comparison (velocities and G scaled by dt):", differences, flush=True)
    print(
        "PASS coupled capture restores particles, material surface and rigid state; replay completes",
        flush=True,
    )


if __name__ == "__main__":
    main()
