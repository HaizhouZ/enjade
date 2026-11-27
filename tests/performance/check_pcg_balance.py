"""GPU partition coverage, localized work, unchanged topology and graph replay."""

# ruff: noqa: E402
import json
import sys

sys.path[:0] = ["src", "tests/body", "tests/grasp"]
import numpy as np
from check_rigid import box

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.common import runtime as gpu
from state_snapshot import snapshot, restore
from vertex_lab.model.joints import JointModel
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import Simulation


def check(soft, bodies, affine=False):
    positions = np.zeros((soft, 3), np.float32)
    if soft >= 3:
        positions[1, 0] = 1
        positions[2, 1] = 1
    triangles = [[0, 1, 2]] if soft >= 3 else []
    model = Model.mesh(
        positions, triangles, bodies=[box() for _ in range(bodies)],
        collision_thickness=0.00005,
    )
    if bodies > 1:
        model = model.with_joints([JointModel(i - 1, i) for i in range(1, bodies)])
    sim = Simulation(
        [model],
        gravity=(0, 0, 0),
        sweeps=1,
        solver_options=SolverSettings(affine_bodies=affine),
    )
    pcg = sim.solvers[0].pcg
    assembly = sim.solvers[0].assembly
    data = assembly.data
    blocks, nodes = pcg.blocks, pcg.nodes
    original = data.bounds.numpy()
    width = data.body_dofs
    assert original[0] == 0 and original[-1] == 3 * nodes
    assert np.all((np.diff(original) >= 0) & (np.diff(original) <= 288))
    assert np.all((original[original > 3 * soft] - 3 * soft) % width == 0)
    counts = sim.runtime_batches[0].integration.status
    control = sim.runtime_batches[0].contact_history.control
    starts = np.arange(nodes, dtype=np.int32) * nodes
    rows = np.zeros(4 * nodes + 1, np.int32)
    rows[0:-1:4], rows[2:-1:4] = starts, nodes
    rows[1:-1:4] = starts + 1
    weights = np.ones(nodes, np.int32)
    weights[: max(1, nodes // 8)] = nodes
    data.rows.copy_(rows)
    data.degrees.copy_(~weights)
    counts.zero_()
    control.copy_(np.array([[2, 0, 0, 1]], np.int32))
    saved = snapshot(sim)
    assembly.call_prefix()
    balanced = data.bounds.numpy()
    assert balanced[0] == 0 and balanced[-1] == 3 * nodes
    assert np.all((np.diff(balanced) >= 0) & (np.diff(balanced) <= 288))
    assert np.all(balanced % 3 == 0)
    rigid = balanced[balanced > 3 * soft]
    assert np.all((rigid - 3 * soft) % width == 0)
    prefix = np.r_[0, np.cumsum(weights + 1)]
    before = int(np.diff(prefix[original // 3]).max())
    after = int(np.diff(prefix[balanced // 3]).max())
    assert after <= before
    # A nearly full partition has no room to move a concentrated row group.
    if blocks > 1 and blocks * 96 - nodes >= nodes // 8:
        assert after < before, (soft, bodies, blocks, before, after)
    assert not data.diagnostic.numpy().any()
    # Coefficients and unrelated publication changes cannot repartition rows.
    assembly.call_prefix()
    np.testing.assert_array_equal(data.bounds.numpy(), balanced)
    for destination, source in saved:
        destination.copy_(source)
    np.testing.assert_array_equal(data.bounds.numpy(), original)
    graph = gpu.Graph()
    with graph.capture():
        assembly.call_prefix()
    graph.replay()
    np.testing.assert_array_equal(data.bounds.numpy(), balanced)
    # Stress asymmetric lengths and capacity limits, including the 3/6D seam.
    rng = np.random.default_rng(5)
    for _ in range(30):
        weights = rng.integers(0, nodes + 1, nodes, dtype=np.int32)
        data.degrees.copy_(~weights)
        assembly.call_prefix()
        bounds = data.bounds.numpy()
        assert bounds[0] == 0 and bounds[-1] == 3 * nodes
        assert np.all((np.diff(bounds) >= 0) & (np.diff(bounds) <= 288))
        assert np.all(bounds % 3 == 0)
        assert np.all((bounds[bounds > 3 * soft] - 3 * soft) % width == 0)
    return dict(
        soft=soft,
        bodies=bodies,
        body_dofs=width,
        blocks=blocks,
        old_max=before,
        new_max=after,
    )


if __name__ == "__main__":
    cases = (
        (0, 29),
        (0, 48),
        (289, 0),
        (97, 48),
        (0, 29, True),
        (97, 48, True),
        (1681, 10, True),
    )
    print(json.dumps([check(*case) for case in cases]))
