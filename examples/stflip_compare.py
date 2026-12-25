"""Compare the original SI water fixtures at common physical step and sample times."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import water_impact as impact

from enjade import ContactSettings, Model, Simulation, SimulationCfg, SolverSettings
from enjade.common import runtime as gpu
from enjade.model.trajectory import KinematicJointTrajectory
from enjade.solver.stflip import STFLIP, STFLIPSettings


def pour(out, dt):
    from franka_pour import make_scene
    from mpm_scene import save_scene_inputs

    p, bridge, bodies, refs, meta = make_scene(refine=2)
    # The scripted final pose is stationary. Hold it up to one step beyond 260/60 s.
    frames = int(np.ceil(260 / (60 * dt)))
    t = np.arange(frames + 1) * dt * 60
    keys = np.stack([np.interp(t, np.arange(len(refs)), a) for a in refs.T], axis=1)
    controller = KinematicJointTrajectory(keys, steps_per_key=1)
    model = Model.mesh(
        [],
        bodies=bodies,
        joints=bridge,
        contact=ContactSettings(
            radius=0.0005,
            margin=0.003,
            stiffness=1e4,
            beta=1e5,
            friction=0.1,
            damping=0,
            capacity=32768,
        ),
    )
    sim = Simulation(
        model, cfg=SimulationCfg(dt=dt, sweeps=8, solver=SolverSettings(inner=5))
    )
    meta.update(
        case="pour",
        frames=frames,
        fps=round(1 / dt),
        dp=0.003,
        box=[0.60] * 3,
        reference_hz=60,
        steps_per_frame=1,
        origin=[0.0, 0.0, 0.0],
    )
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "controls.npy", keys)
    save_scene_inputs(out, meta, bodies)
    return p, sim, controller, meta


def run(out, case, engine, hz, args):
    if engine not in ("st", "flip"):
        raise ValueError("Choose st or flip")
    dt = 1 / hz
    sim = controller = None
    if case == "pour":
        p, sim, controller, meta = pour(out, dt)
        v = np.zeros_like(p)
    else:
        p, v, meta = impact.setup(case, True)
        impact.step_schedule(meta, hz)
        out.mkdir(parents=True, exist_ok=False)
        dist = impact.feed_distance(p, v, meta)

        def inlet(step):
            j = meta["n_pool"] + np.searchsorted(dist, step * dt * meta["speed"])
            if j < len(p):
                m.x[j:].copy_(np.asarray(p[j:] + v[j:] * step * dt, np.float32))
                m.render[j:].copy_(m.x[j:])
                m.v[j:].copy_(m.initial[1][j:])
                m.lag[j:].zero_()

    # Compare on physical steps even if the original film rate divides hz.
    meta["frames"] *= hz // meta["fps"]
    meta["fps"] = hz
    dp = meta["dp"]
    root = Path(__file__).resolve().parents[1] / "build/native"
    hashes = {
        str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in root.glob("*/manifest.json")
    }
    cfg = STFLIPSettings(
        tuple(meta["box"]),
        dt,
        args.pour_dx if case == "pour" else dp * 2,
        dp,
        0.0011 if case == "pour" else dp * 0.43,
        pressure_iterations=args.pcg,
        jitter=float(engine == "st"),
        flip=args.flip if args.flip is not None else (0.85 if case == "pour" else 0.95),
        shifts=int(case == "pour"),
        viscosity=args.viscosity,
        surface_tension=args.sigma,
        contact_angle=args.angle,
        hysteresis=args.hysteresis,
        air_density=args.air_density,
        coupling_iterations=args.coupling if sim is not None else 1,
    )
    m = STFLIP(p, v, cfg, simulation=sim, controller=controller)
    meta["settings"] = asdict(cfg)
    hashes["stflip.so"] = hashlib.sha256((root / "stflip.so").read_bytes()).hexdigest()
    meta.update(step_hz=hz, engine=engine, particles=len(p), aot=hashes)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    np.savez(out / "initial.npz", x=p, v=v, volume=dp**3)
    frames, velocities, poses, times, stats = [], [], [], [], []
    raw = []
    error = None
    origin = np.asarray(meta.get("origin", 0))
    for k in range(meta["frames"] + 1):
        if k:
            start = perf_counter()
            try:
                m.step()
                stats.append(m.check())
                if case not in ("pour", "dam"):
                    inlet(k)
                gpu.synchronize()
            except RuntimeError as exc:
                error = f"step {k}: {exc}"
                break
            times.append((perf_counter() - start) * 1000)
        q = m.render.numpy()
        frames.append((q - origin).astype(np.float32))
        velocities.append(m.v.numpy())
        if case == "pour":
            raw.append(m.x.numpy())
            poses.append(sim.worlds[0].body_pose.numpy())
    q = np.asarray(frames)
    vel = np.asarray(velocities)
    np.savez(
        out / "samples.npz", q=q, v=vel, poses=poses, raw=raw, stats=stats, ms=times
    )
    stats = {
        "error": error,
        "steps": len(times),
        "seconds": sum(times) * 0.001,
        "mean_ms": float(np.mean(times)) if times else None,
        "median_ms": float(np.median(times)) if times else None,
        "max_speed": float(np.linalg.norm(vel, axis=2).max()),
        "peak": float(q[:, :, 2].max()),
    }
    with np.load(out / "samples.npz") as data:
        diag = data["stats"]
    if len(diag):
        rz = diag.view("f")[:, 7:9]
        stats["median_rel_pcg"] = float(
            np.median(np.sqrt(rz[:, 1] / np.maximum(rz[:, 0], 1.0e-20)))
        )
    if case == "dam":
        front = q[:, :, 0].max(1)
        mask = front > meta["box"][0] - dp
        stop = int(mask.argmax()) if mask.any() else len(q)
        t = np.arange(stop) / hz
        valid = t > np.sqrt(0.3 / 9.81)
        stats.update(
            arrival_s=stop / hz if mask.any() else None,
            speed=float(np.polyfit(t[valid], front[:stop][valid], 1)[0])
            if valid.sum() > 1
            else None,
            runup=float(np.where(q[:, :, 0] > 1.56, q[:, :, 2], 0).max()),
        )
    elif case == "pour":
        from franka_pour import contained
        from enjade.common.particle_diagnostics import components
        from enjade.model.body_model import rotation

        for prefix, points in [("", q), ("raw_", np.asarray(raw))]:
            for name, id in [("source", 10), ("receiver", 11)]:
                com = np.array(meta[name + "_com"])
                r, h, th = meta[name + "_dimensions"]
                inside = np.stack(
                    [
                        contained(a, b, id, com, r, h, th)
                        for a, b in zip(points, poses, strict=True)
                    ]
                )
                stats[prefix + name] = int(inside[-1].sum())
                if name == "receiver":
                    _, sizes = components(points[-1][inside[-1]], 1.65 * dp)
                    stats[prefix + "largest"] = int(sizes.max(initial=0))
                # Track exits through the wall separately from legitimate rim exits.
                local = np.stack(
                    [
                        (a - b[id, :3]) @ rotation(b[id, 3:]) + com
                        for a, b in zip(points, poses, strict=True)
                    ]
                )
                rad = np.linalg.norm(local[:, :, :2], axis=2)
                if name == "receiver" and inside[-1].any():
                    heights = local[-1, inside[-1], 2] + h / 2 - th
                    stats[prefix + "depth_mm_p01_p50_p99"] = (
                        1000 * np.percentile(heights, [1, 50, 99])
                    ).tolist()
                # Conservative interior of the actual 32-sided shell.
                # Exclude a 0.1 mm band so roundoff near a rim isn't counted.
                embedded = (
                    (local[:, :, 2] > -h / 2 + 0.0001)
                    & (local[:, :, 2] < h / 2 - 0.0001)
                    & (rad < r * np.cos(np.pi / 32) - 0.0001)
                    & (
                        (rad > r - th + 0.0001)
                        | (local[:, :, 2] < -h / 2 + th - 0.0001)
                    )
                )
                stats[prefix + name + "_embedded"] = int(embedded.any(axis=0).sum())
                below = local[:, :, 2] < h / 2 - dp
                outside = (rad > r + 0.0001) | (local[:, :, 2] < -h / 2 - 0.0001)
                escaped = np.zeros(len(p), bool)
                wet = np.zeros(len(p), bool)
                for inc, low, outside_now in zip(inside, below, outside, strict=True):
                    wet = (wet | inc) & low
                    escaped |= wet & outside_now
                stats[prefix + name + "_suspect"] = int(escaped.sum())
    else:
        window = q[: int(0.24 * hz) + 1]
        r = np.linalg.norm(window[:, :, :2] - 0.108, axis=2)
        stats["crest"] = float(
            np.where((r >= 0.018) & (r <= 0.095), window[:, :, 2], 0).max()
            - meta["level"]
        )
    (out / "report.json").write_text(json.dumps(stats, indent=2))
    print(out.name, stats, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--cases", nargs="+", default=["dam", "fast", "slow", "pour"])
    ap.add_argument("--engines", nargs="+", default=["st"], choices=["st", "flip"])
    ap.add_argument("--hz", type=int, nargs="+", default=[250, 125])
    ap.add_argument("--pcg", type=int, default=40)
    ap.add_argument("--flip", type=float, default=None)
    ap.add_argument("--pour-dx", type=float, default=0.006)
    ap.add_argument("--viscosity", type=float, default=0.0)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--angle", type=float)
    ap.add_argument("--hysteresis", type=float, default=0.0)
    ap.add_argument("--air-density", type=float, default=0.0)
    ap.add_argument("--coupling", type=int, default=1)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for case in args.cases:
        for engine in args.engines:
            for hz in args.hz:
                run(args.output / f"{case}-{engine}-{hz}", case, engine, hz, args)
