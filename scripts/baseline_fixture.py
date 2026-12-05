"""Recorded soft-gripper grasp input for baseline checks and Nsight."""

import numpy as np
from enjade.solver.runtime import Simulation, SimulationCfg
from enjade.model.scene import Model


def build(worlds=8, sweeps=50):
    model = Model.load("data/original-grasp-v3/model.npz")
    with np.load("data/native-probes/all-particles.npz") as f:
        q, v = f["q"][109].copy(), f["v"][109].copy()
    with np.load("data/original-grasp-v3/motion.npz") as f:
        group, targets = f["group"], f["targets"]
    goal = model.rest.copy()
    for side in (1, 2):
        goal[group == side] += targets[110, side - 1] - targets[0, side - 1]
    sim = Simulation(
        model, num_envs=worlds,
        cfg=SimulationCfg(dt=1 / 480, sweeps=sweeps),

    )
    for w in sim.worlds:
        w.set_kinematics(q, v)
        w.set_targets(goal)
    return sim
