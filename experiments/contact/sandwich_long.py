"""Long-horizon sandwich test via throughput.py --sandwich-long."""

import gc
import hashlib
import json
import time
from dataclasses import asdict

import numpy as np
import torch

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.solver.adjoint import MeshAdjoint

N = 600
WARM = 40
DT = 1 / 300
PLATE = slice(-100, None)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Sandwich:
    def __init__(self, name, out, cloth_scene, Targets, fixtures):
        self.name = name
        self.out = out
        scene, self.free, fabric = cloth_scene(name)
        with np.load(fixtures / f"{name}.npz") as data:
            self.x, self.v, self.y, self.base = (data[k][0] for k in ("x", "v", "y", "target"))
        assert self.base.shape == (40, 200, 3) and np.all(self.base[:, PLATE, 2] > 0)
        assert np.all(self.base == self.base[0])
        self.target = np.repeat(self.base[:1], N, axis=0)
        self.driver = Targets(self.target[None], self.free)
        cfg = SimulationCfg(
            dt=DT,
            sweeps=15,
            solver=SolverSettings(inner=20, linesearch=True, hybrid_dat_coordinates="auto"),
        )
        cache = 65536 if name == "press1" else 1048576
        self.capacity = (48000, 8192) if name == "press1" else (120000, 32768)
        write(
            out / "run.json",
            {
                "scene": name,
                "world": 0,
                "forward": asdict(cfg.solver),
                "sweeps": cfg.sweeps,
                "dt": cfg.dt,
                "inner_adjoint": 5,
                "steps": N,
                "warm": WARM,
                "cache": cache,
                "capacity": self.capacity,
                "material": str(fabric),
                "contact": str(scene.contact),
                "free": self.free,
                "initial": {
                    k: digest(v)
                    for k, v in zip(("x", "v", "y", "target"), (self.x, self.v, self.y, self.base))
                },
            },
        )
        self.sim = Simulation(scene, cfg=cfg, cache_capacity=cache)
        self.world = self.sim.world
        self.world.set_kinematics(self.x, self.v)
        self.world.set_targets(self.y)
        self.run = self.sim.capture_run(controller=self.driver, record=N)
        self.adj = MeshAdjoint(self.sim, inner=5)
        self.tape = []
        self.calls = 0

    def forward(self, path, record=True):
        start = time.perf_counter()
        if self.calls:
            self.run.reset()
            self.world.set_kinematics(self.x, self.v)
            self.world.set_targets(self.y)
        self.calls += 1
        targets = self.target.copy()
        targets[:, PLATE, :] += np.asarray(path, dtype=np.float32)[:, None, :] * 1.0e-3
        self.driver.poses[0].copy_(torch.from_numpy(targets))
        if record:
            for i in range(N):
                self.run.launch(1)
                if i == 0:
                    self.check(1)
                if i >= len(self.tape):
                    self.tape.append(self.adj.snapshot(capacity=self.capacity))
                else:
                    self.tape[i].refresh()
        else:
            self.run.launch(N)
        self.check(N)
        self.adj.check()
        raw = self.run.records[0].positions.numpy()[1:]
        if not np.isfinite(raw).all():
            raise RuntimeError("Nonfinite trajectory")
        self.last_hash = digest(raw)
        self.last_gap = float(np.max(np.abs(raw[:, self.free :] - targets)))
        # Mean over all free vertices, in mm relative to the fixture.
        mean = raw[:, : self.free].mean(1, dtype=np.float64)
        self.seconds = time.perf_counter() - start
        return (mean - self.x[: self.free].mean(0, dtype=np.float64)) * 1000

    def check(self, n):
        status = self.run.result()
        if status["error"] or status["completed"] != n:
            raise RuntimeError(status)
        if self.sim._solvers[0].assembly.data.diagnostic.numpy().any():
            raise RuntimeError("Forward assembly diagnostic")

    def reverse(self, seeds, trace=False):
        # Input is dL/d(mean cloth position) with both control and output
        # measured in mm. The two conversions between m and mm cancel.
        dq = torch.zeros(self.adj.shape, device="cuda")
        dv = torch.zeros_like(dq)
        seeds = torch.as_tensor(seeds, device="cuda", dtype=torch.float32) / self.free
        controls = torch.empty_like(seeds)
        states = []
        for i in reversed(range(N)):
            dq[: self.free] += seeds[i]
            g = self.tape[i].vjp(dq, dv)
            controls[i] = g.target[PLATE].sum(dim=0)
            dq, dv = g.position, g.velocity
            if trace:
                # State variables are (q, dt*v), excluding prescribed vertices.
                states.append(
                    torch.stack(
                        (
                            dq[: self.free].double().norm(),
                            dv[: self.free].double().norm() / DT,
                            g.target[PLATE].double().norm(),
                        )
                    )
                )
        self.adj.check()
        return controls.cpu().numpy().astype(float), (
            torch.stack(states).cpu().numpy() if trace else None
        )

    def probe(self, label):
        stats = {}
        for axis in (0, 2):
            seeds = np.zeros((N, 3))
            seeds[-1, axis] = 1
            controls, states = self.reverse(seeds, True)
            if not np.isfinite(controls).all() or not np.isfinite(states).all():
                raise RuntimeError("Nonfinite backward")
            gains = np.linalg.norm(states[:, :2], axis=1) * np.sqrt(self.free)
            if axis == 0:
                xgrad = controls[:, 0]
            plate = controls[::-1, axis]
            np.savetxt(
                self.out / f"{label}_{'xz'[axis // 2]}.csv",
                np.column_stack((np.arange(1, N + 1), states, gains, controls[::-1])),
                delimiter=",",
                header="backward_steps,dq_norm,dv_norm_over_dt,plate_vertex_norm,state_gain,plate_x,plate_y,plate_z",
                comments="",
            )
            stats[axis] = {
                "max_gain": float(gains.max()),
                "end_gain": float(gains[-1]),
                "abs_plate_max": float(abs(plate).max()),
                "plate_sum": float(plate.sum()),
                "abs_plate_sum": float(abs(plate).sum()),
            }
            print(self.name, label, axis, stats[axis], flush=True)
            for k in (1, 2, 4, 10, 40, 100, 300, N):
                print(k, gains[k - 1], plate[k - 1], flush=True)
        write(self.out / f"{label}.json", stats)
        return xgrad


def measure(name, out, cloth_scene, Targets, fixtures):
    out.mkdir()
    sim = Sandwich(name, out, cloth_scene, Targets, fixtures)
    base = np.zeros((N, 3))
    native = sim.forward(base, False)
    native_hash = sim.last_hash
    baseline = sim.forward(base)
    np.testing.assert_array_equal(native, baseline)
    assert sim.last_hash == native_hash
    print(name, "baseline", sim.seconds, sim.last_gap, baseline[-1], flush=True)
    write(
        out / "control.json",
        {"native": native_hash, "recorded": sim.last_hash, "plate_error_m": sim.last_gap},
    )
    sim.probe("static")
    motion = base.copy()
    motion[WARM:, 0] = 2 * (1 - np.cos(2 * np.pi * np.arange(1, N - WARM + 1) / (N - WARM)))
    moved = sim.forward(motion)
    print(name, "moved", sim.seconds, sim.last_gap, moved.max(0), moved[-1], flush=True)
    np.savez(out / "tracks.npz", plate=motion, cloth=moved, baseline=baseline)
    xgrad = sim.probe("moving")
    check_directional(sim, motion, xgrad)
    optimize(sim, baseline)
    del sim
    gc.collect()


def check_directional(sim, motion, xgrad):
    # Differentiate terminal mean X wrt the amplitude of a smooth pulse
    # that ends 400 frames early, and wrt a ramp that reaches the last frame.
    early = np.zeros(N)
    early[WARM:200] = np.sin(np.pi * np.arange(1, 161) / 160) ** 2
    late = np.zeros(N)
    late[-40:] = np.sin(0.5 * np.pi * np.arange(1, 41) / 40) ** 2
    rows = []
    for name, vec in (("early", early), ("late", late)):
        for eps in (0.02, 0.05):
            values = []
            for sign in (1, -1):
                perturbed = motion.copy()
                perturbed[:, 0] += sign * eps * vec
                values.append(float(sim.forward(perturbed, False)[-1, 0]))
            row = {
                "window": name,
                "epsilon_mm": eps,
                "adjoint": float(xgrad @ vec),
                "plus_mm": values[0],
                "minus_mm": values[1],
                "fd": (values[0] - values[1]) / (2 * eps),
            }
            rows.append(row)
            print(sim.name, "directional", row, flush=True)
            write(sim.out / "directions.json", rows)


def tracking_task():
    # Fixed lower plate. Upper plate moves in XY, starting and ending at rest.
    u = np.clip((np.arange(1, N + 1) - WARM) / (N - WARM), 0.0, 1.0)
    desired = np.stack(
        (1.8 * np.sin(2 * np.pi * u) * np.sin(np.pi * u), 1.4 * np.sin(np.pi * u) ** 2), axis=1
    )
    # Cubic Hermite interpolation with central differences for the interior
    # tangent, and zero endpoint slopes. Interior knot values are independent.
    segments = 14
    knots = np.eye(segments + 1)[:, 1:-1]
    slopes = np.zeros_like(knots)
    slopes[1:-1] = 0.5 * (knots[2:] - knots[:-2])
    idx = np.minimum((segments * u).astype(int), segments - 1)
    t = (segments * u - idx)[:, None]
    basis = (1 - 3 * t * t + 2 * t**3) * knots[idx] + (3 * t * t - 2 * t**3) * knots[idx + 1]
    basis += t * (1 - t) ** 2 * slopes[idx] + t * t * (t - 1) * slopes[idx + 1]
    return desired, basis


def optimize(sim, baseline):
    desired, basis = tracking_task()
    steps = N - WARM
    metric = basis.T @ basis / steps

    def path(knots):
        return np.column_stack((basis @ knots, np.zeros(N)))

    def errors(track):
        d = track[:, :2] - desired
        d[:WARM] = 0.0
        return d

    def loss(track):
        return 0.5 * float(np.sum(errors(track) ** 2)) / steps

    knots = np.zeros((basis.shape[1], 2))
    current = sim.forward(path(knots))
    np.testing.assert_array_equal(current, baseline)
    history = []
    saved = []
    accepted = []

    def log(knots, current, step, take):
        value = loss(current)
        row = {
            "eval": len(history),
            "step": step,
            "accepted": take,
            "loss": value,
            "position_hash": sim.last_hash,
            "rmse_mm": float(np.sqrt(2 * value)),
            "max_error_mm": float(np.linalg.norm(errors(current), axis=1).max()),
            "max_plate_mm": float(np.linalg.norm(path(knots), axis=1).max()),
            "tracking_error_m": sim.last_gap,
            "seconds": sim.seconds,
        }
        history.append(row)
        if take:
            saved.append(current)
            accepted.append(knots)
        print(sim.name, "opt", row, flush=True)
        write(sim.out / "optimization.json", history)
        np.savez(
            sim.out / "optimization.npz",
            knots=accepted,
            cloth=saved,
            goal=desired,
            plates=[path(q) for q in accepted],
            basis=basis,
        )

    log(knots, current, 0.0, True)
    step = 3.0
    for k in range(16):
        seeds = np.zeros((N, 3))
        seeds[:, :2] = errors(current) / steps
        start = time.perf_counter()
        grad, _ = sim.reverse(seeds)
        history[-1]["reverse_seconds"] = time.perf_counter() - start
        projected = basis.T @ grad[:, :2]
        # Whiten the path basis, using no measured forward derivatives.
        direction = -np.linalg.solve(metric, projected)
        if not np.isfinite(direction).all():
            raise RuntimeError("nonfinite tracking gradient")
        history[-1].update(gradient_norm=float(np.linalg.norm(projected)))
        np.savez(sim.out / f"gradient_{k}.npz", controls=grad, projected=projected, direction=direction)
        for _ in range(4):
            proposal = knots + step * direction
            if np.max(np.linalg.norm(path(proposal), axis=1)) > 8:
                step *= 0.5
                continue
            track = sim.forward(path(proposal))
            improved = loss(track) < loss(current)
            log(proposal, track, step, improved)
            if improved:
                knots, current = proposal, track
                step = min(4.0, step * 1.2)
                break
            step *= 0.5
        else:
            break
        if np.sqrt(2 * loss(current)) < 0.025:
            break
    recorded_hash = next(row["position_hash"] for row in reversed(history) if row["accepted"])
    final = sim.forward(path(knots), False)
    if recorded_hash != sim.last_hash:
        raise RuntimeError("Native replay differs from recorded trajectory")
    np.testing.assert_array_equal(current, final)
    print(sim.name, "verified", np.sqrt(2 * loss(final)), flush=True)
    write(
        sim.out / "replay.json",
        {
            "replay_hash": sim.last_hash,
            "rmse_mm": float(np.sqrt(2 * loss(final))),
            "accepted": len(saved) - 1,
            "verified": True,
        },
    )
