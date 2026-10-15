"""Joint liquid/shell operator and hanging-rim invariants."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import numpy as np
from mpm_liquid_bag import make_scene
from operator_oracle import matrix


def main():
    sim, bridge, fem, rim, _ = make_scene()
    before = [x.clone() for x in (sim.x, sim.v, sim.F, bridge.q, bridge.world.velocity)]
    sim.enable_graph()
    for actual, expected in zip(
        (sim.x, sim.v, sim.F, bridge.q, bridge.world.velocity), before
    ):
        np.testing.assert_array_equal(actual.cpu(), expected.cpu())
    sim.step(20)
    q = bridge.fem_positions.numpy()
    rest = fem.rest.numpy()
    np.testing.assert_array_equal(q[rim], rest[rim])
    assert np.linalg.norm(q - rest, axis=1).max() > 1e-5
    assert bridge.world.contact_slot_control[1].item() > 0
    pcg = bridge.pcg
    pcg.initialize(*bridge.batch.args, 0)
    active_grid, _, nodes = bridge.operator.data.layout.numpy()
    rng = np.random.default_rng(291)
    u, v = [rng.normal(size=(nodes, 3, 1)).astype(np.float32) for _ in range(2)]
    assembled = matrix(pcg)
    actions = [(assembled @ a.ravel()).reshape(a.shape) for a in (u, v)]
    uv = float((u.astype(float) * actions[1]).sum())
    vu = float((v.astype(float) * actions[0]).sum())
    uu = float((u.astype(float) * actions[0]).sum())
    np.testing.assert_allclose(uv, vu, rtol=2e-4, atol=0.01)
    assert uu > 0
    # A shell-only perturbation must drive grid rows through the contact cross block.
    perturb = u.copy()
    perturb[:active_grid] = 0
    action = (assembled @ perturb.ravel()).reshape(perturb.shape)
    cross = float(np.linalg.norm(action[:active_grid]))
    assert cross > 1e-5, cross
    print(
        "PASS capture restores state; rim fixed; liquid/shell contact cross block nonzero:",
        cross,
        flush=True,
    )
    print("PASS condensed joint symmetry:", uv, vu, "positive action:", uu, flush=True)
    for _ in range(3):
        previous = sim.x.numpy()
        sim.step()
        np.testing.assert_array_equal(sim.x.numpy(), bridge.surface_positions.numpy())
        np.testing.assert_allclose(
            sim.v.numpy() * sim.settings.dt,
            sim.x.numpy() - previous,
            rtol=2e-6,
            atol=2e-9,
        )
    print("PASS captured liquid steps retain position/velocity consistency", flush=True)


if __name__ == "__main__":
    main()
