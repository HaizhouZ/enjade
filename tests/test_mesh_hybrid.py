import numpy as np
from solver_helpers import box, joint_scene

from enjade.model.joints import JointModel
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def test_mesh_hybrid():
    model = cloth(9, size=0.4, height=0.10, pinned=True)
    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16), angular=(0, 0, 0.2))]

    joint = JointModel(0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0])
    model = model.with_bodies(bodies).with_joints([joint])
    model.contact.capacity = 4096
    settings = SolverSettings.mesh_hybrid(record_dat_stats=True)
    sim = Simulation(
        model,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=settings),
        cache_capacity=8192,
    )
    # Record scheduling during capture without synchronizing the device.
    owner = sim._solvers[0]
    search, accept = owner.bind_anchor_search, owner.accept
    events = []

    def record_search(reset):
        events.append(("search", reset))
        search(reset)

    def record_accept(reset):
        events.append(("accept", reset))
        accept(reset)

    owner.bind_anchor_search, owner.accept = record_search, record_accept
    sim.enable_graph()
    assert events[0] == ("search", True)
    assert ("accept", True) not in events
    for _ in range(20):
        sim.step()
    assert np.isfinite(sim.worlds[0].positions()).all()
    dat = sim.dat_report()
    assert dat["joint_columns"] == 2
    assert dat["intermediate_block_jacobi_sweeps"] == 8
    assert dat["final_rows"] > 0
    sim.reset()
    assert sim.dat_report()["final_rows"] == 0


def test_joint_block_live():
    sim, joint = joint_scene()
    sim.enable_graph()
    owner = sim.solvers[0]
    block = owner.joint_acceptance
    trajectory = []
    constrained = False
    for frame in range(120):
        sim.step()
        pose = block.rigid.anchor.numpy()
        q = owner.integration.anchor.numpy()
        trajectory.append((pose.copy(), q.copy()))
        constrained |= block.Rows.numpy()[0] > 0
        matrices = pose[0, :, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
        points = pose[0, :, :3] + np.einsum(
            "bij,bj->bi", matrices, [joint.parent_position, joint.child_position]
        )
        error = points[0] - points[1]
        assert np.max(abs(error)) <= 1e-4 / np.sqrt(3) + 8e-7, (frame, error)
        assert np.isfinite(q).all()
    assert constrained, "No constrained contact exercised"
    sim.reset()
    sim.enable_graph()
    owner = sim.solvers[0]
    for frame, (pose, q) in enumerate(trajectory):
        sim.step()
        # Atomic candidate publication need not preserve row order. Compare actual states.
        np.testing.assert_allclose(owner.integration.anchor.numpy(), q, atol=2e-6, rtol=0)
        np.testing.assert_allclose(owner.rigid_data.anchor.numpy(), pose, atol=2e-6, rtol=0)


def test_joint_row_tiles():
    """Check every column across warp boundaries and a partial final tile."""
    import cutlass

    from enjade.common import runtime as gpu
    from enjade.contact.dat_joint import bind_program, pack_scalar_rows

    for columns, rows in [(2, 1), (9, 31), (9, 32), (9, 33), (64, 131)]:
        index = np.arange(rows)
        col = index % columns
        local = np.zeros(((rows + 31) // 32, 2, 32), dtype=np.float32)
        local[index // 32, index % 2, index % 32] = index + 1
        ids = np.zeros((rows, 2), np.int32)
        ids[index, index % 2] = col
        keys = np.column_stack((np.zeros_like(index), index)).astype(np.int32)
        owners = gpu.empty(2 * rows, dtype="int32")
        values = gpu.empty(14 * rows, dtype="float64")
        pack = bind_program(
            pack_scalar_rows, gpu.tensor(local), gpu.zeros(rows),
            gpu.tensor(np.array([rows], dtype=np.int32)), owners, values,
            gpu.empty(rows, dtype="float64"), cutlass.Int32(columns),
            gpu.tensor(ids), gpu.tensor(keys), blocks=(rows + 127) // 128,
        )
        pack()
        start = owners.numpy()[::2]
        np.testing.assert_array_equal(start, np.maximum(0, col - 6))
        result = values.numpy().reshape(14, rows)
        np.testing.assert_array_equal(result[col - start, index], index + 1)
        assert np.count_nonzero(result) == rows
