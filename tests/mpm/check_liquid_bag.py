"""Joint liquid/shell operator and hanging-rim invariants."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import numpy as np
import torch
from mpm_liquid_bag import make_scene
from vertex_lab.common.fields import Field


def main():
    sim, bridge, fem, rim, _ = make_scene()
    before = [x.clone() for x in (sim.x, sim.v, sim.F, bridge.q, bridge.world.velocity)]
    sim.enable_graph()
    for actual, expected in zip(
        (sim.x, sim.v, sim.F, bridge.q, bridge.world.velocity), before
    ):
        np.testing.assert_array_equal(actual.cpu(), expected.cpu())
    sim.step(20)
    q = bridge.fem_positions.cpu().numpy()
    np.testing.assert_array_equal(q[rim], fem.rest[rim])
    assert np.linalg.norm(q - fem.rest, axis=1).max() > 1e-5
    assert bridge.world.contact_slot_control[1].item() > 0
    pcg = bridge.pcg
    pcg.initialize(*bridge.batch.args, 0)
    flags = (
        bridge.world.args[0][
            bridge.world.header[Field.particle_flags] : bridge.world.header[
                Field.particle_flags
            ]
            + pcg.n
        ]
        .cpu()
        .numpy()
    )
    rng = np.random.default_rng(291)
    u, v = [rng.normal(size=(pcg.n, 3, 1)).astype(np.float32) for _ in range(2)]
    for a in (u, v):
        a[flags == 0] = 0
        a[bridge.nodes : bridge.nodes + bridge.surface] = 0
    actions = []
    for a in (u, v):
        pcg.direction.copy_(torch.tensor(a, device="cuda"))
        pcg.matrix_action(reduce=False)
        actions.append(pcg.action.cpu().numpy().copy())
    uv = float((u.astype(float) * actions[1]).sum())
    vu = float((v.astype(float) * actions[0]).sum())
    uu = float((u.astype(float) * actions[0]).sum())
    np.testing.assert_allclose(uv, vu, rtol=2e-4, atol=0.01)
    assert uu > 0
    # A shell-only perturbation must drive grid rows through the contact cross block.
    perturb = u.copy()
    perturb[: bridge.fem_offset] = 0
    pcg.direction.copy_(torch.tensor(perturb, device="cuda"))
    pcg.matrix_action(reduce=False)
    cross = float(np.linalg.norm(pcg.action[: bridge.nodes].cpu().numpy()))
    assert cross > 1e-5, cross
    print(
        "PASS capture restores state; rim fixed; liquid/shell contact cross block nonzero:",
        cross,
        flush=True,
    )
    print("PASS condensed joint symmetry:", uv, vu, "positive action:", uu, flush=True)


if __name__ == "__main__":
    main()
