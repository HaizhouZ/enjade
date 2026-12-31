"""Run solid material examples and save accepted states in SI units."""

import argparse
import hashlib
import json
from functools import partial
from itertools import permutations
from pathlib import Path

import numpy as np

from enjade import (
    ClothCfg,
    FibericFEM,
    MPMCfg,
    MPMClay,
    MPMSettings,
    MPMSnow,
    MeshCfg,
    PlaneCfg,
    Plasticity,
    SceneCfg,
    Simulation,
    SimulationCfg,
    TriangleMeshCfg,
)


def save(path, dt, frames, **fields):
    for k, arrays in frames.items():
        for a in arrays:
            assert np.isfinite(a).all()
        if len({np.shape(a) for a in arrays}) == 1:
            fields[k] = np.asarray(arrays)
        else:
            fields.update({f"{k}_{i}": a for i, a in enumerate(arrays)})
    np.savez(path, dt=dt, count=len(frames["q"]), **fields)
    print(
        path.name,
        len(frames["q"]),
        np.round([np.min(q, 0) for q in frames["q"]][::40], 3),
        np.round([np.max(q, 0) for q in frames["q"]][::40], 3),
        flush=True,
    )


def carton(path):
    dt = 0.002
    n = 12
    paper = FibericFEM(
        young=8e5,
        longitudinal=4e6,
        transverse=1.2e6,
        thickness=0.00065,
        density=720,
        bending_modulus=0.0005,
        membrane_damping_time=0.003,
        bending_damping_time=0.002,
    )
    size = [0.15, 0.12, 0.15]
    ref = SceneCfg(fem=paper.box(size, divisions=n)).to_model()
    q = ref.rest.numpy()
    mid = np.isclose(q[:, 2], 0.075)
    scores = [
        (a, b, 0.3)
        for c, d, a, b in ref.data.edge_indices.numpy()
        if d >= 0 and mid[a] and mid[b]
    ]
    top = q[:, 2] > 0.149
    pinned = np.flatnonzero((q[:, 2] < 1e-6) | top)
    m = SceneCfg(
        fem=paper.box(
            size,
            divisions=n,
            pinned_vertices=pinned,
            scores=scores,
            plasticity=Plasticity(
                fiber_yield=(0.05, 0.065), yield_angle=0.12, crease_softening=1.5, rate=80
            ),
        )
    ).to_model()
    sim = Simulation(m, cfg=SimulationCfg(dt=dt, gravity=(0, 0, 0), sweeps=8))
    sim.enable_graph()
    load = np.zeros_like(q)
    load[top, 2] = -0.085
    load[top, 0] = 0.004
    frames = {"q": [], "face": [], "height": [], "force": []}
    events = []
    for t in range(241):
        w = sim.worlds[0]
        p = w.positions()
        frames["q"].append(p)
        frames["face"].append(w.model.surface_triangles.numpy())
        frames["height"].append(p[top, 2].mean())
        power = (1 - np.cos(np.pi * min(1, t / 180))) * 0.5
        frames["force"].append(power)
        w.set_targets(q + load * power)
        try:
            sim.step()
        except RuntimeError:
            save(path, dt, frames, events=events, rejected=t + 1)
            raise
    print("heights", np.round(frames["height"][::20], 3), events)
    save(path, dt, frames, events=events)


def beam(path, plastic):
    shape = (14, 4, 4)
    ids = np.arange(np.prod(shape)).reshape(shape)
    xyz = np.indices(shape).reshape(3, -1).T * 0.012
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
    mass = np.bincount(np.ravel(tets)) * 0.012**3 * 900 / 24
    m = SceneCfg(
        fem=MeshCfg(
            positions=xyz,
            tets=tets,
            pinned=ids[0].ravel(),
            solid=(400000.0, 0.3, 0.012),
            mass=mass,
            plasticity=Plasticity(yield_stress=9000, hardening=55000) if plastic else None,
        )
    ).to_model()
    dt = 0.002
    sim = Simulation(m, cfg=SimulationCfg(dt=dt, gravity=(0, 0, 0), sweeps=8))
    sim.enable_graph()
    w = sim.worlds[0]
    frames = {"q": [], "tip": [], "load": [], "alpha": []}
    for t in range(441):
        p = w.positions()
        frames["q"].append(p)
        frames["tip"].append(0.018 - p[ids[-1], 2].mean())
        frames["alpha"].append(
            w.reference_snapshot()["equivalent_plastic_strain"].mean()
            if plastic
            else 0.0
        )
        mag = 2.25 * min(1, t / 110) * min(1, max(0, (195 - t) / 45))
        frames["load"].append(mag)
        load = np.zeros_like(xyz)
        load[ids[-1], 2] = -mag / 16
        w.set_forces(load)
        sim.step()
    print(
        path.name, "tip", np.round(frames["tip"][::40], 4), "alpha", frames["alpha"][-1]
    )
    save(path, dt, frames, face=m.surface_triangles.numpy(), edges=ids)


def impact(path, snow):
    h = 0.016
    dx = h / 2
    x = (np.indices((22,) * 3).reshape(3, -1).T - 10.5) * dx
    x = x[np.linalg.norm(x, axis=1) < 0.086] + [0.38, 0.38, 0.357]
    v = np.tile([0.25, 0, -1.65], (len(x), 1))
    cfg = MPMSettings(
        nodes=49,
        spacing=h,
        dt=0.002,
        boundary=2,
        sweeps=8,
        active_node_capacity=8192,
    )
    material = MPMSnow() if snow else MPMClay()
    m = MPMCfg(positions=x, rest_volumes=dx**3, velocities=v, settings=cfg, material=material)
    model = SceneCfg(mpm={"block": m}, planes={"floor": PlaneCfg(offset=0.2)}).to_model()
    sim = Simulation(model, cfg=SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=8))
    sim.enable_graph()
    frames = {"q": [], "jp": [], "lo": []}
    m = sim.mpm
    for t in range(191):
        m.check()
        p = m.x.numpy()
        frames["q"].append(p)
        frames["jp"].append(m.plastic_volume.numpy().mean())
        frames["lo"].append(np.linalg.det(m.F.numpy().reshape(-1, 3, 3)).min())
        sim.step()
    print(
        "min height",
        np.min(frames["q"], axis=(0, 1)),
        "jp",
        frames["jp"][-1],
        "det",
        min(frames["lo"]),
    )
    save(path, cfg.dt, frames, dx=dx)


def tet(path, plastic):
    xyz = np.vstack((np.zeros(3), np.eye(3) * 0.1))
    m = SceneCfg(
        fem=MeshCfg(
            positions=xyz,
            tets=[[0, 1, 2, 3]],
            pinned=[0, 2, 3],
            solid=(100000.0, 0.3, 0.01),
            plasticity=Plasticity(yield_stress=1000, hardening=3000) if plastic else None,
        )
    ).to_model()
    dt = 0.002
    sim = Simulation(m, cfg=SimulationCfg(dt=dt, gravity=(0, 0, 0), sweeps=5))
    sim.enable_graph()
    frames = {"q": [], "face": [], "tip": [], "alpha": []}
    for t in range(99):
        w = sim.worlds[0]
        p = w.positions()
        frames["q"].append(p)
        frames["face"].append(w.model.surface_triangles.numpy())
        frames["tip"].append(p[p[:, 0].argmax(), 1])
        frames["alpha"].append(
            w.reference_snapshot()["equivalent_plastic_strain"].mean()
            if plastic
            else 0.0
        )
        f = np.zeros_like(p)
        if t < 24:
            f[1, 1] = 2
        w.set_forces(f)
        sim.step()
    print("residual", frames["tip"][96])
    save(path, dt, frames)


def rods(path, name):
    from enjade import RodCfg, ShellMaterial

    dt = 0.004
    if name == "twist":
        r = RodCfg(centerline=np.linspace([0.0, 0.0, 0.0], [0.0, 0.0, 0.2], 11), pinned=[0])
        scene = SceneCfg(rods={"rope": r})
    elif name == "cross":
        r = RodCfg(centerline=np.linspace([0, 0, 0.07], [0.16, 0, 0.07], 9))
        b = RodCfg(
            centerline=np.linspace([0.08, -0.08, 0.04], [0.08, 0.08, 0.04], 9), pinned=range(9)
        )
        scene = SceneCfg(rods={"rope": r, "support": b})
    elif name == "plate":
        r = RodCfg(centerline=np.linspace([0.08, 0.14, 0.15], [0.2, 0.14, 0.15], 9))
        shell = ClothCfg(
            geometry=TriangleMeshCfg(
                vertices=[[x, y, 0.12] for y in [0.04, 0.24] for x in [0.04, 0.24]],
                faces=[[0, 1, 2], [2, 1, 3]],
            ),
            material=ShellMaterial(),
        )
        scene = SceneCfg(rods={"rope": r}, fem=shell)
    else:
        r = RodCfg(centerline=np.linspace([0, 0, 0.035], [0.2, 0, 0.035], 11))
        scene = SceneCfg(rods={"rope": r}, planes={"floor": PlaneCfg()})
    sim = Simulation(scene, cfg=SimulationCfg(dt=dt, sweeps=8))
    s = sim.rod
    r = s.rods[0]
    if name == "twist":
        tau = np.zeros_like(r.x)
        tau[-1, 2] = r.stiffness[5] * 2.5
        s.set_load(gravity=0, torques=tau)
    frames = {"q": [], "R": [], "theta": [], "floor": []}
    for t in range({"twist": 48, "cross": 25, "plate": 30, "drop": 60}[name] + 1):
        if t:
            sim.step()
            s.download()
        frames["q"].append(np.vstack([a.x for a in s.rods]))
        frames["R"].append(np.vstack([a.R for a in s.rods]))
        frames["theta"].append(np.arctan2(r.R[-1, 1, 0], r.R[-1, 0, 0]))
        frames["floor"].append(
            sim.world.positions()[-4:] if name == "plate" else 0
        )
    save(path, dt, frames, radius=r.material.radius)


def main():
    cases = {
        "clay": partial(impact, snow=False),
        "snow": partial(impact, snow=True),
        "elastic": partial(beam, plastic=False),
        "j2": partial(beam, plastic=True),
        "crush": carton,
        "tet": partial(tet, plastic=False),
        "tetj2": partial(tet, plastic=True),
        **{k: partial(rods, name=k) for k in ("twist", "drop", "plate", "cross")},
    }
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("cases", nargs="+", choices=tuple(cases))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from enjade.backend.aot.dispatch import artifact_directory

    root = artifact_directory().parent
    hashes = {
        str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in root.rglob("*.so")
    }
    hashes["exporter"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output / "aot.json").write_text(json.dumps(hashes, indent=2))
    for name in args.cases:
        cases[name](args.output / name)


if __name__ == "__main__":
    main()
