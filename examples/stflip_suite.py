"""Controlled ST-FLIP experiments. The same fixtures also run against the original solver."""

import argparse
import gc
import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path
from time import perf_counter

import numpy as np
import numpy.typing as npt

from enjade import (
    ClothCfg,
    MeshCfg,
    MPMCfg,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
    STFLIPCfg,
    STFLIPSettings,
    TriangleMeshCfg,
)

CASES = [
    "thin",
    "still",
    "deep",
    "cylinder",
    "shake",
    "wave",
    "drop",
    "pool",
    "float",
    "bag",
    "paper",
    "gas",
    "mixed",
]


def aot_hashes():
    from enjade.backend.aot.dispatch import artifact_directory, runtime_library

    root = runtime_library().directory
    files = [
        root / "manifest.json",
        artifact_directory("pcg_artifacts") / "manifest.json",
        root / "solver__schedule_grid.so",
        root / "solver_stflip_transport.so",
        root / "solver_pressure.so",
        root / "solver_stflip_coupling.so",
    ]
    return {
        f"{path.parent.name}/{path.name}": hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def shell(size, origin, n, closed=False):
    points = {}
    faces = []
    for d in range(3):
        for side in (0, n):
            if side and d == 2 and not closed:
                continue
            u, v = (d + 1) % 3, (d + 2) % 3
            if not side:
                u, v = v, u
            for i, j in np.ndindex(n, n):
                quad = []
                for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                    key = [0] * 3
                    key[d], key[u], key[v] = side, a, b
                    quad.append(points.setdefault(tuple(key), len(points)))
                faces.extend((quad[:3], [quad[0], quad[2], quad[3]]))
    return np.array(list(points)) / n * size + origin, np.array(faces, dtype="i")


def cylinder():
    a = np.arange(32) * np.pi / 16
    ring = np.stack(
        [0.047 * np.cos(a) + 0.06, 0.047 * np.sin(a) + 0.06, a * 0 + 0.012], 1
    )
    q = np.vstack([ring, ring + [0, 0, 0.06], [0.06, 0.06, 0.012]])
    tri = []
    for i in range(32):
        j = (i + 1) % 32
        tri.extend([[i, j, j + 32], [i, j + 32, i + 32], [64, j, i]])
    return q, tri


def mixture(dt: float, local_dat: bool = True) -> SceneCfg:
    from enjade import CosseratMaterial, MPMClay, MPMSettings, RodCfg

    q = np.array(
        [
            [0.03, 0.06, 0.06],
            [0.06, 0.06, 0.06],
            [0.045, 0.09, 0.06],
            [0.045, 0.075, 0.032],
        ]
    )
    mesh = MeshCfg(
        positions=q,
        tets=[[0, 2, 1, 3]],
        mass=0.003,
        solid=(10000.0, 0.3, 0),
        pinned=[0, 1],
    )
    c = np.array([0.115, 0.07, 0.049])
    x = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.006 + c
    cfg = MPMSettings(
        nodes=18,
        spacing=0.012,
        dt=dt,
        boundary=1,
        gravity=(0, 0, -9.81),
        sweeps=5,
        local_dat=local_dat,
    )
    m = MPMCfg(positions=x, rest_volumes=0.006**3, settings=cfg, material=MPMClay())
    strand = RodCfg(
        material=CosseratMaterial(radius=0.005),
        centerline=np.linspace([0.032, 0.038, 0.043], [0.125, 0.038, 0.043], 8),
        pinned=[0, 7],
    )
    return SceneCfg(rods={"rod": strand}, fem=mesh, mpm={"clay": m})


def setup(
    case: str, hz: float, dx: float, refine: bool | str, legacy: bool
) -> tuple[Simulation, npt.NDArray[np.float64] | None, float]:
    dt = 1 / hz
    dp = dx / 2 if refine == "ppc" else 0.002 if refine else 0.003
    box = (0.12, 0.072, 0.12)
    shape = [
        0.12,
        0.072,
        {"thin": 0.006, "deep": 0.048, "wave": 0.024, "gas": 0.018}.get(case, 0.012),
    ]
    origin = np.zeros(3)
    opt = {
        "viscosity": 0.001,
        "surface_tension": 0.072,
        "contact_angle": 80,
        "hysteresis": 10,
        "shifts": 1,
        "flip": 0.85,
        "diagnostics": not refine,
    }
    duration = 1.6
    model = target = None
    scene = SceneCfg()
    if case == "wave":
        duration = 2.4
    if case in ("cylinder", "shake"):
        target, tri = cylinder()
        model = ClothCfg(
            geometry=TriangleMeshCfg(vertices=target, faces=tri),
            material=ShellMaterial(),
            pinned_vertices=range(len(target)),
        )
        box = (0.12, 0.12, 0.12)
        shape = [0.09, 0.09, 0.018]
        origin = [0.015, 0.015, 0.012]
        if case == "shake":
            duration = 3.2
    if case in ("bag", "paper"):
        box = (0.144, 0.12, 0.15)
        size = np.array([0.096, 0.072, 0.072])
        xyz = np.array([0.024, 0.024, 0.054])
        if case == "paper":
            from enjade import FibericFEM

            model = FibericFEM(
                thickness=0.002,
                young=3e5,
                longitudinal=1.0e6,
                transverse=4.0e5,
                membrane_damping_time=0.002,
                bending_damping_time=0.002,
            ).box(size, origin=xyz, divisions=7)
            # Support the fibre box on a fixed base.
            model.pin_where = lambda x, y, z: z < 0.055
        else:
            q, tri = shell(size, xyz, 5, True)
            model = ClothCfg(
                geometry=TriangleMeshCfg(vertices=q, faces=tri),
                material=ShellMaterial(
                    young=500000.0,
                    thickness=0.0015,
                    membrane_damping_time=0.008,
                    bending_damping_time=0.008,
                ),
                pinned_vertices=np.nonzero(q[:, 2] > 0.125)[0],
            )
        shape = [0.09, 0.066, 0.018]
        origin = [0.027, 0.027, 0.056]
        opt.update(
            coupling_iterations=4,
            relaxation=0.35,
            coupling_tolerance=0.025,
        )
        duration = 0.56
    if case == "float":
        from itertools import permutations

        q = np.indices((2, 2, 2)).reshape(3, -1).T * 0.024 + [0.048, 0.024, 0.043]
        tet = np.array([[0, a, a + b, 7] for a, b, _ in permutations([1, 2, 4])])
        neg = np.linalg.det(q[tet[:, 1:]] - q[tet[:, 0:1]]) < 0
        tet[neg] = tet[neg][:, [0, 2, 1, 3]]
        model = MeshCfg(
            positions=q, tets=tet, mass=0.024**3 * 620 / 8, solid=(20000.0, 0.3, 0.002)
        )
        shape[2] = 0.036
        opt.update(coupling_iterations=10, relaxation=0.18, coupling_tolerance=0.01)
        duration = 0.8
    if case == "mixed":
        scene = mixture(dt)
        box = (0.168, 0.12, 0.132)
        shape = [0.108, 0.066, 0.021]
        origin = [0.027, 0.018, 0.067]
        duration = 0.16
    if case == "gas":
        opt.update(air_density=1.2, pressure_iterations=160)
        duration = 0.16
    if case in ("drop", "pool", "gas"):
        duration = 0.32 if case != "gas" else 0.16
        box = (0.12, 0.12, 0.132)
        shape = [0.12, 0.12, 0.018]
    if model is not None:
        scene.fem = model
    x = (
        np.indices(np.rint(np.array(shape) / dp).astype(int)).reshape(3, -1).T + 0.5
    ) * dp + origin
    if case in ("cylinder", "shake"):
        x = x[np.linalg.norm(x[:, :2] - 0.06, axis=1) < 0.0455]
    if case == "wave":
        # First sloshing mode, initial elevation a cos(pi x/L).
        x[:, 2] *= 1 + 0.14 * np.cos(np.pi * x[:, 0] / box[0])
    v = x * 0
    if case in ("pool", "drop", "gas"):
        r = (np.indices((12,) * 3).reshape(3, -1).T - 5.5) * dp
        drop = r[np.linalg.norm(r, axis=1) < 0.015] + [0.06, 0.06, 0.095]
        x = drop if case == "drop" else np.vstack([x, drop])
        v = x * 0
        v[-len(drop) :, 2] = -1.0
    if case == "mixed":
        v[:, 2] = -0.35
    if legacy:
        opt.update(
            balanced=False,
            sparse=False,
            warm_start=False,
            cache_bins=False,
            sort_particles=False,
            polynomial_pcg=False,
            pressure_tolerance=0,
            coupling_tolerance=0,
            diagnostics=False,
        )
        opt = {
            k: v
            for k, v in opt.items()
            if k in {a.name for a in fields(STFLIPSettings)}
        }
    cfg = STFLIPSettings(box, dt, dx, dp, 0.37 * dp, **opt)
    scene.fluids = {"water": STFLIPCfg(positions=x, velocities=v, settings=cfg)}
    sim = Simulation(
        scene,
        cfg=SimulationCfg(
            dt=dt,
            sweeps=5 if scene.mpm else 8,
            gravity=cfg.gravity,
            solver=SolverSettings(
                hybrid_dat_coordinates="unit", inner=10, residual_forwarding=False
            ),
        ),
    )
    return sim, target, duration


def run(dest, case, hz, dx, refine, legacy, seconds, record_hz=25):
    dest.mkdir()
    sim, target, duration = setup(case, hz, dx, refine, legacy)
    f = sim.flow
    cfg = f.settings
    n = round((seconds or duration) * hz)
    count = len(f.x)
    vol = count * cfg.particle_spacing**3
    meta = {
        "case": case,
        "record_hz": record_hz,
        "hz": hz,
        "steps": n,
        "particles": count,
        "volume_ml": vol * 1.0e6,
        "settings": asdict(cfg),
    }
    if sim.world.model.has_solid:
        np.savez(dest / "mesh.npz", q=f.now.numpy(), tri=f.tri.numpy())
    if target is not None:
        np.save(dest / "targets.npy", target)
    np.savez(dest / "initial.npz", x=f.x.numpy(), v=f.v.numpy())
    rows = []
    tracks = []
    times = []
    ledger = []
    solid = []
    residual = []
    energy = []
    problem = None
    # Test every step, including runs where only the final state is archived.
    outside = np.zeros(count, bool)
    rim = np.zeros(count, bool)
    through = np.zeros(count, bool)
    last = f.x.numpy()
    center0 = np.array([0.06, 0.06, 0.012])
    maxz = float(last[:, 2].max())
    first = None
    for i in range(1, n + 1):
        t = i / hz
        if case == "shake":
            phase = min(t / 0.8, 1)
            d = 0.011 * np.sin(4 * np.pi * phase) * np.sin(np.pi * phase) ** 2
            f.world.set_targets(target + [d, 0, 0])
        start = perf_counter()
        try:
            sim.step()
            stat = f.check()
        except RuntimeError as exc:
            problem = str(exc)
            break
        times.append((perf_counter() - start) * 1000)
        r = stat.view("f")[7:]
        residual.append(float(np.sqrt(r[1] / max(r[0], 1.0e-25))))
        x = f.x.numpy()
        maxz = max(maxz, float(x[:, 2].max()))
        if case in ("cylinder", "shake"):
            center = f.now.numpy()[-1]
            # The centre of the particle must remain on the inside of
            # the 32-gon or go over the rim, 60 mm above its base.
            a = x - center
            b = last - center0
            side = (np.linalg.norm(a[:, :2], axis=1) > 0.047) | (a[:, 2] < 0)
            rim |= a[:, 2] >= 0.06
            wrong = side & ~rim
            if first is None and wrong.any():
                idx = np.nonzero(wrong)[0][0]
                first = [i, int(idx), b[idx].tolist(), a[idx].tolist()]
            through |= wrong
            outside |= side
            center0 = center
            last = x
        if refine and i != n and case != "wave":
            continue
        v = f.v.numpy()
        k = 0.5 * vol * 1000 * np.mean(np.sum(v * v, 1))
        u = vol * 9810 * np.mean(x[:, 2])
        energy.append((t, k, u))
        if getattr(cfg, "diagnostics", False):
            ledger.append(f.ledger.numpy())
        if i % max(1, round(hz / 125)) and i != n and i != 1:
            continue
        p = f.storage[1].numpy()[:, 1] * (1000 * dx * hz)
        ijk = np.clip(
            (x / dx).astype(int) + 1, 0, [f.args.nx - 1, f.args.ny - 1, f.args.nz - 1]
        )
        pressure = p[ijk[:, 0] + f.args.nx * (ijk[:, 1] + f.args.ny * ijk[:, 2])]
        wet = 0
        if case in ("bag", "paper"):
            wet = int((x[:, 2] < 0.027).sum())
        if case in ("cylinder", "shake"):
            wet = int(
                (
                    (np.linalg.norm(x[:, :2] - f.now.numpy()[-1, :2], axis=1) > 0.047)
                    | (x[:, 2] < 0.012)
                ).sum()
            )
        dz = 2 * (x[:, 2].mean() - (0.012 if case in ("cylinder", "shake") else 0))
        mode = 4 * np.mean(
            (x[:, 2] - x[:, 2].mean()) * np.cos(np.pi * x[:, 0] / cfg.box[0])
        )
        z = 0
        if sim.world.model.has_solid:
            q = f.now.numpy()
            if case == "mixed":
                q = q[f.world.model.mpm.nodes :]
            z = float(q[:, 2].mean())
            solid.append(q.copy())
        rows.append(
            [
                t,
                np.linalg.norm(v, axis=1).max(),
                x[:, 2].max(),
                dz,
                mode,
                wet,
                z,
                stat[0],
                getattr(f, "last_iterations", cfg.coupling_iterations),
                getattr(f, "last_relative_residual", None) or 0,
            ]
        )
        if not refine and (i % max(1, round(hz / record_hz)) == 0 or i == n):
            tracks.append((t, x, v, pressure))
    if not rows:
        meta.update(error=problem)
        (dest / "report.json").write_text(json.dumps(meta, indent=2))
        print(dest.name, problem, flush=True)
        return
    rows = np.array(rows)
    np.savetxt(
        dest / "data.csv",
        rows,
        delimiter=",",
        header="time,maxspeed,top,twice_mean_depth,mode,escaped,solid_z,active,iterations,residual",
        comments="",
    )
    np.savez(
        dest / "energy.npz", particle=energy, stages=ledger, ms=times, residual=residual
    )
    if tracks:
        t, x, v, p = zip(*tracks, strict=True)
        np.savez(dest / "samples.npz", t=t, q=x, v=v, pressure=p)
    if solid:
        np.savez(dest / "solid.npz", first=solid)
    meta.update(
        error=problem,
        median_ms=float(np.median(times)),
        pcg=float(np.median(residual)),
        peak=float(rows[:, 1].max()),
        height_mm=float(rows[-1, 3] * 1000),
        escaped=int(rows[:, 5].max()),
        solid_z=float(rows[-1, 6]),
        iterations=float(rows[:, 8].mean()),
        final_K=float(energy[-1][1]),
    )
    meta.update(
        above_rim=int(rim.sum()),
        ever_outside=int(outside.sum()),
        suspect=int(through.sum()),
        first_exit=first,
        peak_z=maxz,
    )
    if case == "wave":
        mode = rows[:, 4] - rows[-max(2, len(rows) // 4) :, 4].mean()
        edges = np.where((mode[:-1] > 0) & (mode[1:] <= 0))[0]
        k = np.pi / 0.12
        meta.update(
            theory=float(np.sqrt(9.81 * np.tanh(k * 0.024) / k)),
            phase_speed=float(0.24 / np.diff(rows[edges, 0]).mean())
            if len(edges) > 1
            else None,
        )
    if case in ("thin", "still", "deep"):
        depth = {"thin": 0.006, "still": 0.012, "deep": 0.048}[case]
        meta["head_volume_error_pct"] = float((rows[-1, 3] / depth - 1) * 100)
    (dest / "report.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(
        dest.name,
        problem or "ok",
        round(meta["median_ms"], 3),
        meta["escaped"],
        round(meta["height_mm"], 2),
        meta.get("phase_speed"),
        round(meta["solid_z"], 4),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--hz", nargs="+", type=int, default=[500, 250, 125])
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--record-hz", type=int, default=25)
    parser.add_argument("--resolution", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--mm", type=int, nargs="+")
    parser.add_argument(
        "--fixed-ppc",
        action="store_true",
        help="Refine particles with grid (8 per cell)",
    )
    a = parser.parse_args()
    if a.fixed_ppc:
        a.resolution = "ppc"
    a.dest.mkdir(parents=True)
    (a.dest / "aot.json").write_text(json.dumps(aot_hashes(), indent=2))
    for case in a.cases:
        for hz in a.hz:
            for mm in a.mm or ([6, 4, 3, 2] if a.resolution else [6]):
                run(
                    a.dest / f"{case}-{hz}-{mm}",
                    case,
                    hz,
                    mm * 0.001,
                    a.resolution,
                    a.legacy,
                    a.seconds,
                    a.record_hz,
                )
                gc.collect()
