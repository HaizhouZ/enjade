"""Measure long-time drift on the Franka pour and in its fixed receiver."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from stflip_suite import aot_hashes
from stflip_compare import pour

from enjade.execution.trajectory import KinematicJointTrajectory
from enjade import STFLIPCfg, STFLIPSettings, Simulation, SimulationCfg, SolverSettings


def run(dest, hz, mode, seconds, pcg, slip=None):
    dt = 1 / hz
    steps = round(seconds * hz)
    if steps < 1:
        raise ValueError("Duration must cover at least one time step")
    p, scene, controller, meta = pour(dest, dt)
    keys = controller.targets.numpy()
    control = mode != "pour"
    if control:
        # Same fixed cup, four complete layers at the original particle spacing.
        g = np.indices((40, 40, 4)).reshape(3, -1).T
        p = (g - [19.5, 19.5, -0.5]) * 0.003
        p = p[np.linalg.norm(p[:, :2], axis=1) < 0.059] + [0.455, 0.300, 0.049]
        keys = keys[:1]
    keys = np.vstack(
        (keys, np.repeat(keys[-1:], max(1, 1 + steps - len(keys)), axis=0))
    )
    controller = KinematicJointTrajectory(keys)
    cfg = STFLIPSettings(
        (0.6,) * 3,
        dt,
        0.006,
        0.003,
        0.0011,
        flip=0.85,
        pressure_iterations=pcg,
        wall_slip=slip,
        diagnostics=True,
        shifts=int(mode != "noshift"),
        jitter=float(mode != "nojitter"),
        viscosity=0.001,
        surface_tension=0 if mode in ("bare", "zero") else 0.072,
        contact_angle=None if mode in ("bare", "zero") else 80,
        hysteresis=0 if mode in ("bare", "zero") else 10,
        gravity=(0.0, 0.0, 0.0) if mode == "zero" else (0.0, 0.0, -9.81),
    )
    scene.fluids = {"water": STFLIPCfg(positions=p, settings=cfg)}
    sim = Simulation(scene, cfg=SimulationCfg(dt=dt, sweeps=8, solver=SolverSettings(inner=5)))
    f = sim.flow
    replay = sim.capture_run(controller=controller)
    np.save(dest / "controls.npy", keys)
    np.save(dest / "initial.npy", p)
    meta.update(
        settings=asdict(cfg),
        mode=mode,
        frames=steps,
        particles=len(p),
        initial_liquid_ml=len(p) * 0.027,
        aot=aot_hashes(),
    )
    (dest / "run.json").write_text(json.dumps(meta, indent=2))
    rows = []
    pos = []
    times = []
    poses = []
    energy = []
    old = p
    for k in range(1, steps + 1):
        replay.launch(1).result()
        st = f.check()
        energy.append(f.ledger.numpy())
        u = f.v.numpy().astype(float)
        x = f.x.numpy().astype(float)
        delta = (x - old) * hz
        old = x
        z = x[:, 2] - 0.049
        in_cup = (
            (z < 0.116)
            & (z > -0.001)
            & (np.linalg.norm(x[:, :2] - [0.455, 0.3], axis=1) < 0.062)
        )
        # Estimate upper envelope on independent 9 mm square columns, away from wall.
        ids = np.floor((x[:, :2] - [0.455, 0.3]) / 0.009).astype(int) + 7
        mask = (np.linalg.norm((ids - 6.5) * 0.009, axis=1) < 0.05) & in_cup
        top = np.full(225, -np.inf)
        np.maximum.at(top, ids[mask, 0] + 15 * ids[mask, 1], z[mask])
        surf = top[np.isfinite(top)]
        rows.append(
            [
                k * dt,
                in_cup.sum(),
                *x.mean(0),
                np.mean((u**2).sum(1)),
                np.mean((u[:, :2] ** 2).sum(1)),
                np.mean((delta**2).sum(1)),
                np.mean((delta[:, :2] ** 2).sum(1)),
                np.std(surf) if len(surf) else np.nan,
                np.ptp(z),
                st[0],
            ]
        )
        if k == steps or k % max(1, round(0.04 * hz)) == 0:
            pos.append(x.astype("f"))
            times.append(k * dt)
            poses.append(sim.worlds[0].body_pose.numpy()[11])
    np.save(dest / "energy.npy", energy)
    rows = np.array(rows)
    np.savetxt(
        dest / "motion.csv",
        rows,
        delimiter=",",
        header="t,in_cup,cx,cy,cz,v2,vxy2,dxdt2,dxydt2,surface_std,height_span,active",
        comments="",
    )
    np.savez(dest / "trace.npz", q=pos, t=times, receiver=poses)
    print(dest, len(p), "receiver motion", np.ptp(poses, axis=0), flush=True)
    for t in (0.2, 1.0, 2.0, 3.0, 4.336, 6.0, 8.0, 10.0, 12.0):
        r = rows[(rows[:, 0] <= t + 1e-8) & (rows[:, 0] > t - 0.2 + 1e-8)]
        if not len(r):
            continue
        print(
            t,
            "n",
            r[-1, 1],
            "COMspan mm",
            np.round(1000 * np.ptp(r[:, 2:5], axis=0), 3),
            "RMS mm/s v,h,dx/dt,h",
            np.round(1000 * np.sqrt(r[:, 5:9].mean(0)), 2),
            "surface,depth mm",
            np.round(1000 * r[:, 9:11].mean(0), 2),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument(
        "modes",
        nargs="+",
        choices=["pour", "still", "bare", "zero", "noshift", "nojitter"],
    )
    ap.add_argument("--hz", type=int, default=125)
    ap.add_argument("--pcg", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument(
        "--slip", type=float, help="Navier length in m (0 for no slip, default free)"
    )
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=False)
    for mode in a.modes:
        run(a.dest / mode, a.hz, mode, a.seconds, a.pcg, a.slip)
