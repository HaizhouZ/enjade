"""Recorded soft-gripper grasp input for baseline checks and Nsight."""

import numpy as np
from vertex_lab.solver.runtime import Simulation
from vertex_lab.model.model import Model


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
        [model.clone() for _ in range(worlds)],
        dt=1 / 480,
        sweeps=sweeps,
        group_size=worlds,
    )
    for w in sim.worlds:
        w.set_kinematics(q, v)
        w.set_targets(goal)
        w.state("drive")
    return sim
