"""Hybrid DAT load/unload and topological separation of native meshes."""

import argparse
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np

from enjade import (
    FiberMaterial,
    Model,
    Plasticity,
    RodMaterial,
    Simulation,
    SimulationCfg,
    Topology,
)


def bar():
    shape = (10, 4, 4)
    ids = np.arange(np.prod(shape)).reshape(shape)
    xyz = np.indices(shape).reshape(3, -1).T * 0.016
    tets = []
    for start in np.ndindex(*(np.array(shape) - 1)):
        for axes in permutations(range(3)):
            v = np.array(start)
            row = [ids[tuple(v)]]
            for axis in axes:
                v[axis] += 1
                row.append(ids[tuple(v)])
            if np.linalg.det(xyz[row[1:]] - xyz[row[0]]) < 0:
                row[1], row[2] = row[2], row[1]
            tets.append(row)
    mass = np.bincount(np.ravel(tets)) * 0.016**3 * 900 / 24
    return Model.mesh(
        xyz,
        tets=tets,
        pinned=ids[0].ravel(),
        solid=(1e5, 0.3, 0.005),
        mass=mass,
        plasticity=Plasticity(yield_stress=2500, hardening=20000),
        name="bar",
    )


def paper():
    sheet = FiberMaterial(
        young=1e6,
        bending_modulus=0.002,
        membrane_damping_time=0.002,
        bending_damping_time=0.002,
    )
    size = [0.15, 0.15, 0.12]
    q = sheet.box(size, divisions=16).rest.numpy()
    return sheet.box(
        size,
        divisions=16,
        pinned_vertices=np.flatnonzero(q[:, 2] == 0),
        plasticity=Plasticity(yield_strain=0.002, yield_angle=0.06, rate=25),
        name="carton",
    )


def rope():
    return RodMaterial().create_model(
        np.linspace([0, 0, 0], [0.2, 0, 0], 13),
        plasticity=Plasticity(yield_strain=0.002, yield_angle=0.06, rate=25),
        pinned=[0],
    )


def experiment(model, axis, force, out):
    sim = Simulation(model, cfg=SimulationCfg(gravity=(0, 0, 0), sweeps=6))
    sim.enable_graph()
    w = sim.worlds[0]
    q = w.positions()
    tip = q[:, axis] == q[:, axis].max()
    load = np.zeros_like(q)
    load[tip, axis] = force / tip.sum()
    pos = [q]
    alpha = []
    times = []
    for i in range(180):
        w.set_forces(load * min(1, (i + 1) / 15) if i < 40 else np.zeros_like(q))
        t = perf_counter()
        sim.step()
        times.append(perf_counter() - t)
        pos.append(w.positions())
        if model.name == "bar":
            alpha.append(w.reference_snapshot()["equivalent_plastic_strain"])
    length = np.array(pos)[:, tip, axis].mean(axis=1)
    print(
        model.name,
        len(q),
        "ms",
        np.median(times) * 1e3,
        "mm",
        1e3 * length[[0, 40, -1]],
        flush=True,
    )
    if not np.isfinite(pos).all() or length.max() > 2 * length[0]:
        raise RuntimeError("Load test exceeded its displacement range")
    np.savez_compressed(
        out / (model.name + "-load.npz"),
        q=pos,
        tri=model.data.tri_indices.numpy(),
        length=length,
        alpha=alpha,
        dt=sim.dt,
        fiber_moduli=model.data.tri_materials.numpy()[:, 3:],
    )
    # A separate zero-load cut allows independent fragment motion to be
    # distinguished from elastic recoil. Impart a velocity to the freed half.
    sim.reset()
    sim.enable_graph()
    p = np.zeros(3)
    p[axis] = q[:, axis].max() * 0.5
    t = perf_counter()
    split = Topology(sim).cut(p, np.eye(3)[axis])
    print(
        model.name,
        "cut ms incl. rebuild and capture",
        (perf_counter() - t) * 1000,
        flush=True,
    )
    w = sim.worlds[0]
    tri = w.model.data.tri_indices.numpy()
    q = w.positions()
    free = q[:, axis] > p[axis]
    vel = np.zeros_like(q)
    vel[free, axis] = 0.12
    w.set_kinematics(q, vel)
    pos = [q]
    for _ in range(120):
        sim.step()
        pos.append(w.positions())
    np.savez_compressed(
        out / (model.name + "-cut.npz"), q=pos, tri=tri, parent=split.parents, dt=sim.dt
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True)
    for build, axis, force in ((bar, 0, 10.0), (paper, 2, 1.35), (rope, 0, 1.0)):
        experiment(build(), axis, force, out)
