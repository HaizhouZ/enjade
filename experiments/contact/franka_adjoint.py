"""Differentiate the native first grasp. Entry point is throughput.py --franka-adjoint."""

import gc
import hashlib
import json
import time

import numpy as np
import torch
from maximal_scalar.supported_grasp import TiltedGrasp

from enjade.solver.adjoint import MeshAdjoint
from enjade.solver.joint_adjoint import SampledDriveAdjoint

N = 420
PATCH = np.array([1, 2, 3, 42, 43, 44, 83, 84, 85])
PAD = np.array([1942, 1946, 1974, 1978])
CAPACITY = (140000, 65536)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


class FailedRollout(RuntimeError):
    """A proposed trajectory failed the native physics checks."""


class Lift:
    def __init__(self, out, fold):
        self.out = out
        fold.run_tilted_fold(out / "native", first_grasp=True)
        with np.load(out / "native/prefix.npz") as f:
            self.base = f["q"]
            commands = f["commands"]
        self.model, _meta, reference, self.sim, self.driver = fold.setup()
        self.u0 = np.vstack([reference[0].astype(np.float32), commands[:, :, 0]])
        self.driver.set_joint_preload([7, 8], 0.025, 0.0003, -2.0)
        self.run = self.sim.capture_run(controller=self.driver, record=N)
        self.adj = MeshAdjoint(self.sim, inner=5)
        self.tape = []
        self.calls = 0
        self.goal = self.track(self.base)
        # The IK Jacobian just defines a smooth low-dimensional joint command basis.
        arm = TiltedGrasp(self.model, self.sim, self.driver, out)
        _, _, jac = arm.fk(self.u0[:, :7].astype(float))
        u = np.clip((np.arange(N + 1) - 196) / 200, 0, 1)
        self.bump = np.sin(np.pi * u) ** 2
        self.bump[u == 1] = 0
        self.basis = np.zeros((N + 1, 9, 3))
        self.basis[:, :7] = np.linalg.pinv(jac)[:, :, :3] * self.bump[:, None, None] * 0.001
        self.goal += self.bump[:, None] * np.array([10.0, 0.0, 20.0])
        write(
            out / "settings.json",
            {
                "steps": N,
                "dt": self.sim.dt,
                "pcg": 5,
                "capacity": CAPACITY,
                "patch": PATCH.tolist(),
                "native": digest(self.base),
                "commands": digest(self.u0),
                "fixture": fold.HASHES,
                "goal_delta_mm": [10, 0, 20],
            },
        )

    def track(self, q):
        return q[:, PATCH].mean(1, dtype=float) * 1000

    def loss(self, q):
        d = self.track(q)[197:397] - self.goal[197:397]
        return float(0.5 * np.sum(d * d) / len(d))

    def check(self, i):
        r = self.run.result()
        if r["error"]:
            raise FailedRollout(r)
        if r["completed"] != i or self.sim._solvers[0].assembly.data.diagnostic.numpy().any():
            raise RuntimeError(r)

    def forward(self, targets, record=True):
        t = time.perf_counter()
        if self.calls:
            self.tape.clear()
            self.sim.reset()
            self.run = self.sim.capture_run(controller=self.driver, record=N)
            self.adj = MeshAdjoint(self.sim, inner=5)
            gc.collect()
        self.calls += 1
        self.driver.targets[: N + 1].copy_(targets.astype(np.float32))
        if record:
            for i in range(N):
                self.run.launch(1)
                if i == 0:
                    self.check(1)
                self.tape.append(self.adj.snapshot(capacity=CAPACITY))
        else:
            self.run.launch(N)
        self.check(N)
        self.adj.check()
        r = self.run.records[0]
        q = r.positions.numpy()
        if not np.isfinite(q).all():
            raise RuntimeError("Nonfinite forward trajectory")
        changed = np.flatnonzero((targets.astype(np.float32) != self.u0).any(axis=1))
        n = int(changed[0]) if len(changed) else N + 1
        np.testing.assert_array_equal(q[:n], self.base[:n])
        np.testing.assert_array_equal(r.controls.numpy()[1:, :, 0], targets[1:].astype(np.float32))
        if record:
            self.poses = r.poses.numpy()
            self.targets = targets
        self.seconds = time.perf_counter() - t
        print(
            "forward",
            self.seconds,
            "rmse",
            np.sqrt(2 * self.loss(q)),
            "peak",
            self.track(q)[:, 2].max(),
            flush=True,
        )
        return q

    def reverse(self, q, slip=False):
        t = time.perf_counter()
        pd = SampledDriveAdjoint(self.adj, self.model.joints, self.poses)
        dq = torch.zeros(self.adj.shape, device="cuda")
        dv = torch.zeros_like(dq)
        effort = dq.new_empty((N, 9))
        seeds = np.zeros((N + 1, 3))
        seeds[197:397] = (self.track(q) - self.goal)[197:397] * 1000 / (200 * len(PATCH))
        if slip:
            _, seeds, palm = slip_loss(q, self.poses)
            palm = dq.new_tensor(palm)
        seeds = dq.new_tensor(seeds)
        ids = torch.as_tensor(PATCH, device="cuda")
        norms = []
        for i in range(N, 0, -1):
            dq[ids] += seeds[i]
            if slip:
                offset = self.adj.soft + 7 * 4
                dq[offset : offset + 4] += palm[i]
            dq, dv, effort[i - 1] = pd.vjp(self.tape[i - 1], i, dq, dv)
            norms.append(dq.norm())
        self.adj.check()
        grad = pd.targets(effort)
        # Independent feedforward preload ramps on the two fingers.
        opening = grad.new_tensor(self.targets[1:, 7:])
        grad[1:, 7:] += effort[:, 7:] * (2 / 0.0247) * ((opening > 0.0003) & (opening < 0.025))
        norms = torch.stack(norms).cpu().numpy()[::-1]
        grad = grad.cpu().numpy().astype(float)
        if not np.isfinite(grad).all():
            raise RuntimeError("Nonfinite drive pullback")
        self.reverse_seconds = time.perf_counter() - t
        print(
            "reverse",
            self.reverse_seconds,
            "norm",
            norms.max(),
            "joint max",
            abs(grad).max(0),
            flush=True,
        )
        return grad, norms


def measure(out, fold):
    sim = Lift(out, fold)
    q = sim.forward(sim.u0)
    np.testing.assert_array_equal(q, sim.base)
    print("native verified", flush=True)
    grad, norms = sim.reverse(q)
    np.savez(out / "backward.npz", grad=grad, norms=norms, basis=sim.basis, goal=sim.goal, u0=sim.u0)
    initial_seconds = sim.reverse_seconds
    optimize_grip(sim, q)
    check_directions(sim, grad)
    optimize(sim, q, grad, initial_seconds)


def check_directions(sim, grad):
    checks = []
    for name, direction in zip("xyz", sim.basis.transpose(2, 0, 1), strict=True):
        for eps in (0.25, 2.0):
            try:
                vals = [sim.loss(sim.forward(sim.u0 + s * eps * direction, False)) for s in [1, -1]]
            except FailedRollout as exc:
                checks.append({"direction": name, "epsilon": eps, "failure": exc.args[0]})
                write(sim.out / "directions.json", checks)
                continue
            row = {
                "direction": name,
                "epsilon": eps,
                "adjoint": float((grad * direction).sum()),
                "fd": (vals[0] - vals[1]) / (2 * eps),
                "loss": vals,
            }
            checks.append(row)
            print(row, flush=True)
            write(sim.out / "directions.json", checks)


def summarize(sim, q):
    path = sim.track(q)
    pad = q[:, PAD].mean(1, dtype=float) * 1000
    patch_distance = np.linalg.norm(pad - path, axis=1)
    return {
        "rmse_mm": float(np.sqrt(2 * sim.loss(q))),
        "peak_mm": float(path[:, 2].max()),
        "max_patch_pad_mm": float(patch_distance[196:397].max()),
        "end_patch_pad_mm": float(patch_distance[396]),
        "digest": digest(q),
    }


def optimize(sim, q, grad, initial_seconds):
    params = np.zeros(3)
    current = sim.u0
    history = [{"params": params.tolist(), "accepted": True, **summarize(sim, q)}]
    step = 12.0
    for k in range(8):
        if k:
            grad, norms = sim.reverse(q)
            np.savez(sim.out / f"reverse_{k}.npz", grad=grad, norms=norms)
        v = np.einsum("ti,tij->j", grad, sim.basis)
        history[-1].update(
            projected=v.tolist(), reverse_seconds=sim.reverse_seconds if k else initial_seconds
        )
        if np.linalg.norm(v) < 1e-10:
            break
        for _ in range(5):
            # Coordinate descent on the most sensitive component in mm.
            axis = np.argmax(abs(v))
            trial = params.copy()
            trial[axis] -= step * np.sign(v[axis])
            u = sim.u0 + sim.basis @ trial
            try:
                proposed = sim.forward(u)
            except FailedRollout as exc:
                history.append({"params": trial.tolist(), "accepted": False, "failure": exc.args[0]})
                write(sim.out / "optimization.json", history)
                step *= 0.5
                continue
            stats = summarize(sim, proposed)
            improved = sim.loss(proposed) < sim.loss(q) and stats["max_patch_pad_mm"] < 18.0
            row = {"params": trial.tolist(), "accepted": bool(improved), "seconds": sim.seconds, **stats}
            history.append(row)
            print("opt", row, flush=True)
            write(sim.out / "optimization.json", history)
            if improved:
                params, q, current = trial, proposed, u
                step = min(12.0, step * 1.3)
                break
            step *= 0.5
        else:
            break
        if step < 0.25 or sim.loss(q) < 0.5:
            break
    replay = sim.forward(current, False)
    np.testing.assert_array_equal(q, replay)
    np.testing.assert_array_equal(q[:197], sim.base[:197])
    np.savez_compressed(
        sim.out / "optimized.npz",
        q=q,
        targets=current.astype(np.float32),
        pose=sim.run.records[0].poses.numpy(),
        commands=sim.run.records[0].controls.numpy(),
        loads=sim.run.records[0].body_loads.numpy(),
        errors=sim.run.records[0].joint_errors.numpy(),
    )
    write(sim.out / "replay.json", {"verified": True, "baseline": digest(sim.base), **summarize(sim, q)})
    print("replay", summarize(sim, q), flush=True)


def slip_loss(q, poses):
    """Hand-frame patch drift in mm from lift onset to the scheduled release."""
    hand = poses[:, 7].astype(float)
    inv = np.linalg.inv(hand[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1))
    center = q[:, PATCH].mean(1, dtype=float)
    local = (inv @ (center - hand[:, :3])[..., None])[..., 0]
    drift = (local - local[180]) * 1000
    drift[:181] = 0.0
    err = np.linalg.norm(drift, axis=1)
    g = drift * 1000 / (N - 180)
    g[180] = -g.sum(0)
    dx = (inv.transpose(0, 2, 1) @ g[..., None])[..., 0]
    weights = np.column_stack((np.ones(N + 1), local))
    palm = -weights[:, :, None] * dx[:, None, :]
    return err, dx / len(PATCH), palm


def optimize_grip(sim, q):
    # Optimize two finger targets alone. Preserve the arm commands.
    u = np.clip((np.arange(N + 1) - 96) / 48, 0, 1)
    scale = u * u * (3 - 2 * u) * 0.001
    offsets = np.zeros(2)
    step = 0.25
    rows = []

    def stats(q):
        err = slip_loss(q, sim.poses)[0][181:]
        return {
            "slip_rms_mm": float(np.sqrt(np.mean(err**2))),
            "max_slip_mm": float(err.max()),
            "peak_mm": float(sim.track(q)[:, 2].max()),
            "digest": digest(q),
        }

    best = stats(q)
    rows.append({"offset_mm": offsets.tolist(), "accepted": True, **best})
    for k in range(6):
        grad, norms = sim.reverse(q, slip=True)
        np.savez(sim.out / f"grip_grad_{k}.npz", grad=grad, norms=norms)
        v = scale @ grad[:, 7:]
        rows[-1].update(projected=v.tolist(), reverse_seconds=sim.reverse_seconds)
        write(sim.out / "grip.json", rows)
        if np.linalg.norm(v) < 1e-10:
            break
        advanced = False
        for _ in range(4):
            trial = np.clip(offsets - step * v / np.linalg.norm(v), -0.299, 0.8).round(3)
            if np.allclose(trial, offsets):
                break
            command = sim.u0.copy()
            command[:, 7:] += scale[:, None] * trial
            try:
                proposed = sim.forward(command)
            except FailedRollout as exc:
                rows.append({"offset_mm": trial.tolist(), "accepted": False, "failure": exc.args[0]})
                write(sim.out / "grip.json", rows)
                step *= 0.5
                continue
            info = stats(proposed)
            take = info["slip_rms_mm"] < best["slip_rms_mm"] and info["peak_mm"] > 180
            rows.append({"offset_mm": trial.tolist(), "accepted": take, **info})
            print("grip", rows[-1], flush=True)
            write(sim.out / "grip.json", rows)
            if take:
                advanced = True
                q, best, offsets = proposed, info, trial
                step = min(0.35, step * 1.3)
                break
            step *= 0.5
        if not advanced:
            break
    command = sim.u0.copy()
    command[:, 7:] += scale[:, None] * offsets
    replay = sim.forward(command, False)
    np.testing.assert_array_equal(q, replay)
    np.savez_compressed(
        sim.out / "grip.npz",
        q=replay,
        pose=sim.run.records[0].poses.numpy(),
        targets=command,
        loads=sim.run.records[0].body_loads.numpy(),
        errors=sim.run.records[0].joint_errors.numpy(),
    )
    print("grip verified", best, flush=True)
    # Compare equal-size moves along and against the initial descent direction.
    v = np.array(rows[0]["projected"])
    checks = []
    for size in (0.025, 0.125, 0.25):
        losses = []
        for sign in (1, -1):
            probe = sim.u0.copy()
            probe[:, 7:] += scale[:, None] * (sign * size * v / np.linalg.norm(v))
            try:
                result = sim.forward(probe, False)
            except FailedRollout as exc:
                losses.append(exc.args[0])
                continue
            slip = slip_loss(result, sim.run.records[0].poses.numpy())[0][181:]
            losses.append(float(0.5 * np.mean(slip**2)))
        checks.append(
            {
                "mm": size,
                "adjoint": float(np.linalg.norm(v)),
                "fd": (losses[0] - losses[1]) / (2 * size)
                if all(isinstance(x, float) for x in losses)
                else None,
                "loss": losses,
            }
        )
        write(sim.out / "grip_directions.json", checks)


def replay_check(out, fold, source):
    """Perturb each finger after optimization, without changing either learned trajectory."""
    sim = Lift(out, fold)
    with np.load(source / "grip.npz") as grip, np.load(source / "optimized.npz") as arm:
        commands = {"baseline": sim.u0, "grip": grip["targets"], "arm": arm["targets"]}
        reference = {"baseline": sim.base, "grip": grip["q"], "arm": arm["q"]}
    combined = commands["arm"].copy()
    combined[:, 7:] = commands["grip"][:, 7:]
    commands["combined"] = combined
    phase = np.clip((np.arange(N + 1) - 96) / 48, 0, 1)
    ramp = phase * phase * (3 - 2 * phase) * 1.0e-6
    rows = []
    for name, command in commands.items():
        offsets = [(0, 0)]
        if name in ("baseline", "grip"):
            offsets.extend([(5, 0), (-5, 0), (0, 5), (0, -5), (20, 0), (-20, 0), (0, 20), (0, -20)])
        for delta in offsets:
            trial = command.copy()
            trial[:, 7:] += ramp[:, None] * np.array(delta)
            row = {"name": name, "um": delta, "command": digest(trial)}
            try:
                q = sim.forward(trial, False)
            except FailedRollout as exc:
                row["failure"] = exc.args[0]
            else:
                poses = sim.run.records[0].poses.numpy()
                if delta == (0, 0):
                    if name in reference:
                        np.testing.assert_array_equal(q, reference[name])
                        row["exact"] = True
                    else:
                        np.savez_compressed(out / "combined.npz", q=q, pose=poses, targets=trial)
                drift = slip_loss(q, poses)[0][181:]
                row.update(
                    **summarize(sim, q),
                    slip_rms_mm=float(np.sqrt(np.mean(drift**2))),
                    max_slip_mm=float(drift.max()),
                )
            rows.append(row)
            write(out / "checks.json", rows)
