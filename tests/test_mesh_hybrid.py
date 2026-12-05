"""Joint and point DAT on a two-link mechanism with a deformable sheet."""
import numpy as np
from solver_helpers import box
from enjade.model.joints import JointModel
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg


def test_mesh_hybrid():
    model = cloth(9, size=0.4, height=0.10, pinned=True)
    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16), angular=(0, 0, 0.2))]

    joint = JointModel(0, 1, "revolute", parent_position=[0.04, 0, 0],
                       child_position=[-0.04, 0, 0])
    model = model.with_bodies(bodies).with_joints([joint])
    model.contact.capacity = 4096
    settings = SolverSettings.mesh_hybrid(record_dat_stats=True)
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=settings), cache_capacity=8192,
                     )
    sim.enable_graph()
    for _ in range(20):
        sim.step()
    assert np.isfinite(sim.worlds[0].positions()).all()
    dat = sim.dat_report()
    assert dat["joint_columns"] == 2
    assert dat["intermediate_block_jacobi_sweeps"] == 8
    assert dat["final_rows"] > 0
