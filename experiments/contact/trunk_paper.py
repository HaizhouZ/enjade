"""Position tracking on a plane with bilateral segment constraints and short shooting windows."""

import json
import time
from dataclasses import asdict

import numpy as np
import torch
from elephant import (
    ContactSettings,
    MeshAdjoint,
    Model,
    Simulation,
    SimulationCfg,
    SolverSettings,
    device,
)
from walking import sample, smooth

DT = 0.01
GAIN_BLEND_RADIUS = 4.0e-4  # metres, half gain at this error
TIP_GAINS = (0.55, 0.32, 0.06)  # proportional, derivative, integral
L = 2.617
B = 33
TIP = B * 20
TIP_SECTION = slice(15 * B, TIP + 1, 5 * B)  # proximal and distal centers
COMPLIANCE = 1.0e-10
STEPS = {"S": 173, "I": 101, "G": 221, "R": 269, "A": 289, "P": 197, "H": 413}


def geometry():
    # 21 cross sections. Four interior-face and twelve interior-tet
    # subdivisions under the clamp and at the ends of the links.
    pts = []
    cells = []
    for j in range(21):
        x = L * j / 20
        radius = (0.18 - 0.070 * j / 20) * (1.0 if j % 2 == 1 or j == 0 else 0.81)
        pts.append([x, 0.0, 0.0])
        for k in range(32):
            theta = k * np.pi / 16
            pts.append([x, radius * np.cos(theta), radius * np.sin(theta)])
        if j:
            for k in range(32):
                a, b, c = np.array(sorted([0, 1 + k, 1 + (k + 1) % 32])) + (j - 1) * B
                d, f, g = np.array([a, b, c]) + B
                cells.extend([[a, b, c, g], [a, b, g, f], [a, f, g, d]])
    for k in [0, 8, 16, 24]:
        start = k * 3
        a, b, c, d = cells[start]
        f = cells[start + 1][-1]
        h = len(pts)
        pts.append(np.mean([pts[i] for i in [a, b, d]], 0))
        cells[start] = [a, b, h, c]
        cells[start + 1] = [a, b, h, f]
        cells.extend([[a, d, h, c], [b, d, h, c], [a, d, h, f], [b, d, h, f]])
    for j in [4, 10, 16]:
        for k in [4, 12, 20, 28]:
            idx = j * 96 + k * 3
            a, b, c, d = cells[idx]
            h = len(pts)
            pts.append(np.mean([pts[i] for i in [a, b, c, d]], 0))
            cells[idx] = [a, b, c, h]
            cells.extend([[a, b, d, h], [a, c, d, h], [b, c, d, h]])
    p = np.array(pts)
    t = np.array(cells, dtype="i")
    assert p.shape == (709, 3) and t.shape == (1972, 4)
    vol = np.linalg.det(p[t[:, 1:]] - p[t[:, :1]]) / 6
    t[vol < 0] = t[vol < 0][:, [0, 2, 1, 3]]
    mass = np.bincount(t.ravel(), np.repeat(abs(vol) * 250, 4))
    faces = t[:, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]].reshape(-1, 3)
    _, idx, n = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    assert n.max() == 2
    return p, t, faces[idx[n == 1]], mass


class Cables:
    def __init__(self, p, mass, tets):
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import splu

        # Disjoint anchor pairs, 20 anchors per cable, four radial directions.
        ids = B * np.arange(1, 21)[:, None] + np.array([1, 9, 17, 25])
        delta = p[ids[1::2]] - p[ids[::2]]
        rest = np.linalg.norm(delta, axis=-1)
        self.rest = device(rest.ravel())
        self.weight = device(rest / rest.sum(0))
        # Rest-frame elastic metric for a coupled length projection.
        dm = p[tets[:, 1:]] - p[tets[:, :1]]
        inv = np.linalg.inv(dm)
        g = np.concatenate([-inv.sum(2, keepdims=True), inv], 2).transpose(0, 2, 1)
        V = abs(np.linalg.det(dm)) / 6
        mu = 1e5 / (2 * 1.2)
        lam = mu * 2 * 0.2 / 0.6
        H = (
            lam * np.einsum("nia,njb->niajb", g, g)
            + mu * np.einsum("nib,nja->niajb", g, g)
            + mu * np.einsum("nij,ab->niajb", g @ g.transpose(0, 2, 1), np.eye(3))
        )
        H = H.reshape(-1, 12, 12) * V[:, None, None]
        dof = (tets[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
        a, b = np.broadcast_arrays(dof[:, :, None], dof[:, None, :])
        K = coo_matrix((H.ravel(), (a.ravel(), b.ravel())), shape=(3 * len(p),) * 2).tocsc()
        K += diags(np.repeat(mass * 12.0, 3))
        D = np.zeros((40, len(p)))
        D[np.arange(40), ids[::2].ravel()] = -1
        D[np.arange(40), ids[1::2].ravel()] = 1
        J = (D[:, :, None] * (delta / rest[..., None]).reshape(40, 1, 3)).reshape(40, -1)
        Z = np.zeros_like(J.T)
        Z[3 * B :] = splu(K[3 * B :, 3 * B :]).solve(J[:, 3 * B :].T)
        self.Z = device(Z @ np.linalg.inv(J @ Z + COMPLIANCE * np.eye(40))).contiguous()
        self.D = device(D)
        self.P = self.D @ self.Z.view(-1, 120)

    def project(self, q, target, R):
        """Update after a native elastic step. Apply corrections in the root frame.

        Z spreads anchor impulses in the rest elastic metric. The nonlinear
        residual uses the current geometry, while the metric stays frozen.
        """
        x = (self.D @ q) @ R
        length = self.rest + (target * self.weight).flatten()
        history = []
        acc = 0.0
        for _ in range(6):
            norm = x.norm(dim=1).clamp_min(1.0e-7)
            history.append(x / norm[:, None])
            correction = length - norm
            x = x + (self.P.view(120, 40) @ correction).view(40, 3)
            acc = acc + correction
        q.add_((self.Z @ acc).view(-1, 3) @ R.T)
        return history, R

    def vjp(self, seed, aux):
        """Reverse the six projection passes, including changes in cable directions."""
        aux, R = aux
        g = self.Z.T @ (seed @ R).flatten()
        da = torch.zeros_like(aux[0])
        dl = 0.0
        for unit in aux[::-1]:
            dc = g + self.P.view(120, 40).T @ da.flatten()
            dl = dl + dc
            da = da - unit * dc[:, None]
        return seed + (self.D.T @ da) @ R.T, (dl.view(10, 4) * self.weight).sum(0)


class Window:
    def __init__(self, out, R0, dt=DT):
        self.dt = dt
        p, self.tets, tri, mass = geometry()
        self.clamp = device(p[:B])
        model = Model.mesh(
            p @ R0.T,
            triangles=tri,
            tets=self.tets,
            mass=mass,
            pinned=list(range(B)),
            solid=(1.0e5, 0.2, 0.0),
            contact=ContactSettings(self_contact=False, capacity=256),
        )
        model.save(out / "model.npz")
        cfg = SimulationCfg(
            dt=dt,
            sweeps=10,
            gravity=(0.0, 0.0, 0.0),
            solver=SolverSettings(
                inner=10, residual_forwarding=False, hybrid_dat_coordinates=None, linesearch=True
            ),
        )
        (out / "run.json").write_text(
            json.dumps(
                {
                    "cfg": asdict(cfg),
                    "length": L,
                    "compliance": COMPLIANCE,
                    "pcg_backward": 5,
                    "material": [100000, 0.2, 1000],
                    "segments": 10,
                },
                indent=2,
            )
        )
        self.sim = Simulation(model, cfg=cfg, cache_capacity=4096)
        self.sim.enable_graph()
        self.adj = MeshAdjoint(self.sim, inner=5)
        self.c = Cables(p, mass, self.tets)
        self.tape = []
        self.q = torch.from_dlpack(self.sim.world.position_data).reshape(-1, 3)
        self.v = torch.from_dlpack(self.sim.world.velocity).reshape(-1, 3)
        self.start = (self.q.clone(), self.v.clone())
        self.force = torch.from_dlpack(self.sim.world.force).reshape(-1, 3)
        self.alpha = 0.93 ** (dt / DT)  # preserve damping per second
        self.target = torch.from_dlpack(self.sim.world.target).reshape(-1, 3)

    def forward(self, x, R, base, record=True, controller=None, force=None, axis=1):
        self.control_tape = []
        if record and controller is not None:
            self.gain_shape = controller.gains.shape
        self.q.copy_(self.start[0])
        self.v.copy_(self.start[1])
        self.aux = []
        poses = []
        for i in range(len(x)):
            if controller is not None:
                measured = self.q[TIP_SECTION] if controller.matrix else self.q[TIP]
                if record:
                    x[i], tape = controller.record(x[i], measured, self.v[TIP], R[i])
                    self.control_tape.append(tape)
                else:
                    x[i] = controller(x[i], measured, self.v[TIP], R[i])
            if force is not None:
                self.force[TIP : TIP + B, axis].copy_(force[i] / B)
            self.target[:B].copy_(self.clamp @ R[i].T + base[i])
            old = self.q.clone()
            self.v.mul_(self.alpha)
            self.sim.step()
            if record:
                if len(self.tape) <= i:
                    self.tape.append(self.adj.snapshot(capacity=(20000, 0)))
                else:
                    self.tape[i].refresh()
            self.aux.append(self.c.project(self.q, x[i], R[i]))
            self.v.copy_((self.q - old) / self.dt)
            poses.append(self.q.clone())
        return torch.stack(poses)

    def backward(self, delta, truncate=None):
        """Differentiate tip tracking w.r.t. open-loop commands or scheduled gains.

        Truncation cuts state adjoints but keeps the forward trajectory intact.
        """
        dq = torch.zeros_like(self.q)
        dv = torch.zeros_like(dq)
        grad = []
        dbias = delta.new_zeros(4)
        dgains = delta.new_zeros(self.gain_shape) if self.control_tape else None
        for i in reversed(range(len(delta))):
            if truncate and i + 1 < len(delta) and (i + 1) % truncate == 0:
                dq.zero_()
                dv.zero_()
                dbias.zero_()
            dq[TIP] += delta[i]
            seed, gu = self.c.vjp(dq + dv / self.dt, self.aux[i])
            g = self.tape[i].vjp(seed)
            dq = g.position - dv / self.dt
            dv = g.velocity * self.alpha
            if self.control_tape:
                # Feedback observes the input of the step, before velocity decay.
                tape = self.control_tape[i]
                if tape is not None:
                    dp, dvel, dbias, dk = torch.autograd.grad(tape[:2], tape[2:], (gu, dbias))
                    dq[TIP_SECTION if dp.ndim == 2 else TIP] += dp
                    dv[TIP] += dvel
                    dgains += dk
            else:
                grad.append(gu)
        self.adj.check()
        if self.control_tape:
            return dgains
        return torch.stack(grad[::-1])


def schedule(word, dt=DT):
    centers = -np.arange(len(word)) * (2.6 / 7)
    phases = []
    ranges = []
    n = 0
    for k, ch in enumerate(word):
        y = centers[k]
        prev = centers[max(k - 1, 0)]
        nxt = centers[min(k + 1, len(word) - 1)]
        points = sample(ch, STEPS[ch]) * [0.45 / 0.096, 1 / 0.096]
        points[:, 0] += y
        u = np.arange(1, 136) / 135
        rise = 1 - smooth((u - 0.10) / 0.82)
        phases.append((rise, y + (prev - y) * 0.5 * (1 - smooth(u * 4)), None))
        u = smooth(np.arange(1, 81) / 80)[:, None]
        start = np.array([y, 0.0])
        phases.append((np.zeros(80), np.full(80, y), start + (points[0] - start) * u))
        ranges.append((n + 215, n + 215 + len(points)))
        phases.append((np.zeros(len(points)), np.full(len(points), y), points))
        u = smooth(np.arange(1, 76) / 75)[:, None]
        phases.append((np.zeros(75), np.full(75, y), points[-1] + u * (start - points[-1])))
        u = np.arange(1, 128) / 127
        phases.append(
            (smooth((u - 0.04) / 0.86), y + (nxt - y) * 0.5 * smooth((u - 0.75) * 4), None)
        )
        n += 417 + len(points)
    if dt == DT:
        return phases, ranges

    # Round cumulative phase boundaries so time error never accumulates.
    # Sample the original smoothed paths, preserving both ends of each stroke.
    sampled, intervals = [], []
    starts = {lo for lo, _ in ranges}
    elapsed = cursor = 0
    for down, station, points in phases:
        stop = round((elapsed + len(down)) * DT / dt)
        if elapsed in starts:
            intervals.append((cursor, stop))
        u = np.linspace(0, len(down) - 1, stop - cursor)
        idx = np.arange(len(down))
        if points is not None:
            points = np.column_stack([np.interp(u, idx, x) for x in points.T])
        sampled.append((np.interp(u, idx, down), np.interp(u, idx, station), points))
        elapsed += len(down)
        cursor = stop
    return sampled, intervals


def rotation(down):
    theta = -1.15 * down
    c, s = np.cos(theta), np.sin(theta)
    z = np.zeros_like(c)
    return np.array([[c, z, -s], [z, z + 1, z], [s, z, c]]).transpose(2, 0, 1)


RATE_WEIGHT = 0.02
TRACKING_TOL = 0.00015  # metres, RMS over every sample in the window


def rate_loss_grad(x, prev):
    """Penalize cable jumps, including the one across the window boundary."""
    rates = torch.diff(x, dim=0, prepend=prev[None])
    grad = rates.clone()
    grad[:-1] -= rates[1:]
    return rates.square().sum(), 2 * grad


def optimize_window(win, r, b, y, prev, slope, updates, reference):
    n = len(y)
    # Continue the previous window's mean rate to avoid repeatedly stopping
    # all four cables. At the start of the rollout this rate is zero.
    if reference:
        x = prev.repeat(n, 1)
    else:
        steps = torch.arange(1, n + 1, device=y.device)[:, None]
        x = (prev + steps * slope).clamp(-0.3, 0.55)
    q = win.forward(x, r, b)
    weight = 0.0 if reference else RATE_WEIGHT

    def score(poses, u):
        error = (poses[:, TIP] - y).square().sum() / n
        rates = torch.diff(u, dim=0, prepend=prev[None])
        objective = error + weight * rates.square().sum() / n
        return torch.stack((error, objective)).tolist()

    initial, value = score(q, x)
    tracking = initial
    lr = 3.0
    calls = 0
    for _ in range(updates):
        if reference:
            if tracking < 1.0e-4 or torch.linalg.norm(q[-1, TIP] - y[-1]).item() < 0.012:
                break
        elif tracking < TRACKING_TOL**2:
            break
        d = win.backward(2 * (q[:, TIP] - y) / n)
        _, rate_grad = rate_loss_grad(x, prev)
        u = (x - lr * (d + weight / n * rate_grad)).clamp(-0.3, 0.55)
        trial = win.forward(u, r, b)
        calls += 1
        trial_error, loss = score(trial, u)
        if loss < value:
            q, x, value, tracking = trial, u, loss, trial_error
        else:
            lr *= 0.5
            q = win.forward(x, r, b)
    return q, x, initial, tracking, calls


def matrix_initial(gains):
    """Isotropic initialization. The last three basis matrices vanish when straight."""
    weights = np.zeros((2, 3, 5))
    weights[:, :, :2] = np.array([TIP_GAINS, gains if gains is not None else TIP_GAINS])[:, :, None]
    return weights


def read_matrix(path):
    report = json.loads(path.read_text())
    if not isinstance(report, dict) or "matrix" not in report:
        raise ValueError("Expected a controller trained with --fit-tip-matrix")
    weights = np.asarray(report["matrix"], dtype=float)
    if weights.shape != (2, 3, 5) or not np.isfinite(weights).all():
        raise ValueError("Expected two finite 3 x 5 coefficient arrays")
    fallback = np.asarray(report.get("fallback", TIP_GAINS), dtype=float)
    if fallback.shape != (3,) or not np.isfinite(fallback).all():
        raise ValueError("Invalid fallback gains")
    return weights, fallback.tolist()


class TipFeedback:
    """Track a feedforward rollout with a causal tip PID in the clamp frame.

    Each call precedes the elastic step. The two preceding nominal tip positions
    define the reference velocity, using the same difference as Window.forward.
    Keep the integrator and sample index across window boundaries.
    """

    def __init__(self, c, nominal, dt=DT, gains=None, matrix=False):
        self.matrix = matrix
        self.activation = None
        self.fallback = TIP_GAINS
        if matrix:
            self.axis = nominal.new_tensor([1.0, 0.0, 0.0])
            self.axial = torch.outer(self.axis, self.axis)
            self.lateral = torch.eye(3, device=nominal.device, dtype=nominal.dtype) - self.axial
        self.gains = gains
        self.dt = dt
        # Linearization of the tip displacement with respect to total cable lengths.
        W = (
            torch.eye(4, device=c.Z.device, dtype=c.Z.dtype).repeat(len(c.weight), 1)
            * c.weight.flatten()[:, None]
        )
        J = c.Z[3 * TIP : 3 * TIP + 3] @ W
        self.inverse = J.T @ torch.linalg.inv(
            J @ J.T + 0.001 * torch.eye(3, device=J.device, dtype=J.dtype)
        )
        self.nominal = nominal
        self.step = 0
        self.bias = nominal.new_zeros(4)

    def task_matrices(self, tangent, blend):
        """Three 3x3 maps with shared coefficients under rotation about the clamp axis."""
        direction = tangent / tangent.norm().clamp_min(1.0e-6)
        b = self.lateral @ direction
        cross = torch.outer(self.axis, b)
        basis = torch.stack((self.axial, self.lateral, cross, cross.T, torch.outer(b, b)))
        w = torch.lerp(self.gains[0], self.gains[1], blend)
        return (w @ basis.flatten(1)).reshape(3, 3, 3)

    def task_terms(self, e, de, tangent, mix):
        """Return the integral increment and PD correction before mapping to cables."""
        if self.gains is None:
            kp, kd, ki = TIP_GAINS
            return ki * e, kp * e + kd * de
        norm2 = e.square().sum()
        blend = norm2 / (norm2 + GAIN_BLEND_RADIUS**2)
        if self.matrix and mix > 0:
            kp, kd, ki = self.task_matrices(tangent, blend)
            integral, pd = ki @ e, kp @ e + kd @ de
            if mix >= 1:
                return integral, pd
        high = self.fallback if self.matrix else self.gains
        kp, kd, ki = (a + (b - a) * blend for a, b in zip(TIP_GAINS, high, strict=True))
        if not self.matrix or mix <= 0:
            return ki * e, kp * e + kd * de
        return torch.lerp(ki * e, integral, float(mix)), torch.lerp(
            kp * e + kd * de, pd, float(mix)
        )

    def __call__(self, ff, p, v, R):
        i = self.step
        self.step += 1
        if i < 2:
            return ff
        # The sensor and reference both correspond to the previous step.
        mix = 1.0 if self.activation is None else self.activation[i - 1]
        tangent = None
        if self.matrix:
            if mix > 0:
                tangent = (p[1] - p[0]) @ R
            p = p[1]
        e = (self.nominal[i - 1] - p) @ R
        de = ((self.nominal[i - 1] - self.nominal[i - 2]) / self.dt - v) @ R * self.dt
        integral, pd = self.task_terms(e, de, tangent, mix)
        self.bias = (0.98 * self.bias + self.inverse @ integral).clamp(-0.035, 0.035)
        feedback = self.bias + self.inverse @ pd
        return (ff + feedback.clamp(-0.045, 0.045)).clamp(-0.30, 0.55)

    def record(self, ff, p, v, R):
        """Keep one local PID graph. Window.backward links the state adjoints."""
        if self.step < 2:
            return self(ff, p, v, R), None
        p = p.detach().clone().requires_grad_()
        v = v.detach().clone().requires_grad_()
        bias = self.bias.detach().requires_grad_()
        self.bias = bias
        cmd = self(ff.detach().clone(), p, v, R)
        if self.matrix and self.activation is not None and self.activation[self.step - 2] == 0:
            # Outside the writing interval only the fallback contributes.
            cmd = cmd + self.gains.sum() * 0
        tape = (cmd, self.bias, p, v, bias, self.gains)
        self.bias = self.bias.detach()
        return cmd.detach(), tape


# Identified on the first four glyphs at 100 Hz. These taps approximate the
# inverse transient response to a change in commanded length, in the fixed
# writing frame. Never filter the simulated positions used to measure error.
FEEDFORWARD_TAPS = (1.0, -1.20, 0.19, 0.16, 0.065)


def writing_weights(steps, ranges, dt):
    """Use the matrix only near writing, smoothly handing off during approach and return."""
    weights = np.zeros(steps)
    blend = round(0.20 / dt)
    for lo, hi in ranges:
        t = np.arange(lo - blend, hi + blend)
        weights[t] = smooth(np.minimum(t - lo + blend, hi + blend - 1 - t) / blend)
    return weights


def tracking_reference(tip, target, ranges, dt=DT):
    """Track the goal during writing and smoothly join the recorded pen lifts."""
    desired = tip.copy()
    w = writing_weights(len(tip), ranges, dt)
    desired += w[:, None] * (target - tip)
    return desired


def compensate(commands, residual, inverse):
    """Precompute a causal feedforward correction from the undisturbed run."""
    correction = FEEDFORWARD_TAPS[0] * residual
    for lag, gain in enumerate(FEEDFORWARD_TAPS[1:], start=1):
        correction[lag:] += gain * residual[:-lag]
    delta = (correction @ inverse.T).clamp(-0.045, 0.045)
    return (commands + delta).clamp(-0.30, 0.55)


def pulse_profile(steps, ranges, newtons, dt=DT):
    pulse = np.zeros(steps)
    for lo, hi in ranges:
        start = lo + (hi - lo) // 4
        # Average over the final partial step to preserve the 150 ms impulse.
        duration = 0.15 / dt
        weights = np.clip(duration - np.arange(np.ceil(duration)), 0, 1)
        pulse[start : start + len(weights)] = newtons * weights
    return pulse


def measure(
    out,
    word,
    updates,
    source,
    reference=False,
    feedback=False,
    tip_pulse=0.0,
    feedforward_only=False,
    dt=DT,
    tip_gains=None,
    fit_tip_gains=0,
    tip_axis="y",
    fit_matrix=False,
    matrix_path=None,
):
    if fit_matrix and (matrix_path or not fit_tip_gains):
        raise ValueError("Specify the training prefix for a new matrix")
    if matrix_path and (not feedback or fit_tip_gains or tip_gains is not None):
        raise ValueError("Load a matrix for feedback replay only")
    matrix_weights = None
    if matrix_path:
        matrix_weights, tip_gains = read_matrix(matrix_path)
    elif fit_matrix:
        matrix_weights = matrix_initial(tip_gains)
    matrix_mode = matrix_weights is not None
    axis = "xyz".index(tip_axis)
    compensated = feedback or feedforward_only
    if fit_tip_gains and not (
        feedback and 0 < fit_tip_gains <= len(word) and tip_pulse and updates > 0
    ):
        raise ValueError("Gain fitting requires a valid prefix, feedback, nonzero push and updates")
    if (compensated or tip_pulse) and not source:
        raise ValueError("Record an undisturbed feedforward rollout before using feedback or force")
    phases, ranges = schedule(word, dt)
    steps = sum(len(p[0]) for p in phases)
    replay = None
    if source:
        with np.load(source) as data:
            if float(data.get("dt", DT)) != dt:
                raise ValueError("Choose the same time step as the recorded rollout")
            if str(data["word"]) != word:
                raise ValueError("Select the recorded letters")
            if "pulse" in data and data["pulse"].any():
                raise ValueError("Use an undisturbed feedforward rollout as the reference")
            if data["commands"].shape != (steps, 4) or not np.array_equal(data["ranges"], ranges):
                raise ValueError("Incompatible command schedule")
            replay = device(data["commands"])
            if compensated:
                if any(bool(data[k]) for k in ("compensated", "feedback") if k in data):
                    raise ValueError("Start from the original optimized commands")
                recorded_q = data["q"]
                tip = recorded_q[:, TIP]
                nominal = device(tracking_reference(tip, data["target"], ranges, dt))
                residual = nominal - device(tip)
            if "rate_weight" in data:
                reference = float(data["rate_weight"]) == 0
    pulse = device(pulse_profile(steps, ranges, tip_pulse, dt))
    win = Window(out, rotation(np.ones(1))[0], dt)
    controller = None
    if compensated:
        tracker = TipFeedback(
            win.c, nominal, dt, device(matrix_weights) if matrix_mode else tip_gains, matrix_mode
        )
        if matrix_mode:
            tracker.fallback = tip_gains if tip_gains is not None else TIP_GAINS
            tracker.activation = writing_weights(steps, ranges, dt)
        replay = compensate(replay, residual, tracker.inverse)
        if fit_tip_gains:
            fitted = fit_gains(
                win,
                tracker,
                replay,
                recorded_q,
                phases,
                ranges[:fit_tip_gains],
                pulse,
                axis,
                updates,
                out,
            )
            if matrix_mode:
                matrix_weights = fitted
                tracker.gains = device(fitted)
            else:
                tip_gains = fitted
                tracker.gains = fitted
        if feedback:
            controller = tracker
    start = time.perf_counter()
    poses = []
    actions = []
    targets = []
    offset = 0
    trace = []
    # Commands are changes in total path length in metres. No reference
    # letter enters the initial controls or the prescribed root motion.
    prev = device(np.zeros(4))
    slope = torch.zeros_like(prev)
    for phase, (down, station, points) in enumerate(phases):
        R = device(rotation(down))
        base = device(np.stack((-0.18 * down, station, -0.08 * down), 1))
        target = np.zeros((len(down), 3))
        if points is not None:
            target[:, 0] = L
            target[:, 1:] = points
        targets.append(target)
        err = []
        evals = 0
        hold = prev
        for j in range(0, len(down), 5):
            r, b = R[j : j + 5], base[j : j + 5]
            if replay is not None:
                x = replay[offset : offset + len(r)].clone()
                q = win.forward(x, r, b, False, controller, pulse[offset : offset + len(r)], axis)
            elif points is None:
                x = (
                    hold[None, :]
                    * device(1 - smooth(np.arange(j + 1, j + 1 + len(r)) / (0.55 / dt)))[:, None]
                )
                q = win.forward(x, r, b, False)
            else:
                y = device(target[j : j + 5])
                q, x, initial, value, calls = optimize_window(
                    win, r, b, y, prev, slope, updates, reference
                )
                evals += calls
                err.append(value**0.5)
                trace.append((offset, len(r), initial, value, calls))
            offset += len(r)
            slope = (x[-1] - prev) / len(x)
            prev = x[-1]
            poses.append(q)
            actions.append(x)
            win.start = (win.q.clone(), win.v.clone())
        print(
            phase,
            len(down),
            round(np.mean(err), 5) if err else "-",
            evals,
            q[-1, TIP].cpu().numpy().round(3),
            prev.cpu().numpy().round(3),
            round(time.perf_counter() - start, 1),
            flush=True,
        )
    q = torch.cat(poses).cpu().numpy()
    for lo, hi in ranges:
        if np.ptp(q[lo:hi, :B], axis=0).max() > 1e-6:
            raise RuntimeError("Clamp moved")
    if source and not tip_pulse and not compensated:
        with np.load(source) as data:
            np.testing.assert_array_equal(q, data["q"])
            np.testing.assert_array_equal(torch.cat(actions).cpu().numpy(), data["commands"])
        print("Replay identical", flush=True)
    np.savez_compressed(
        out / "paper.npz",
        q=q,
        dt=dt,
        trace=np.asarray(trace).reshape(-1, 5),
        rate_weight=0.0 if reference else RATE_WEIGHT,
        tracking_tol=0.01 if reference else TRACKING_TOL,
        commands=torch.cat(actions).cpu().numpy(),
        feedback=feedback,
        tip_gains=tip_gains if tip_gains is not None else (),
        matrix=matrix_weights if matrix_mode else (),
        gain_blend_radius=GAIN_BLEND_RADIUS if tip_gains is not None or matrix_mode else 0.0,
        tip_axis=tip_axis,
        compensated=compensated,
        feedforward_taps=FEEDFORWARD_TAPS if compensated else (),
        pulse=pulse.cpu().numpy(),
        target=np.concatenate(targets),
        ranges=ranges,
        down=np.concatenate([p[0] for p in phases]),
        station=np.concatenate([p[1] for p in phases]),
        word=word,
    )


def fit_gains(win, tracker, commands, q, phases, ranges, pulse, axis, updates, out):
    """Truncated closed-loop adjoint on fixed writing intervals around the pushes."""
    start = time.perf_counter()
    initial = win.start
    samples = []
    # Warm up each segment from the recorded feedforward state. The integral
    # starts at zero here. Verification below replays the entire sequence.

    for glyph, (lo, hi) in enumerate(ranges):
        onset = lo + (hi - lo) // 4
        a = max(lo, onset - 3)
        b = min(hi, onset + round(0.38 / win.dt))
        down, station, _ = phases[5 * glyph + 2]
        R = device(rotation(down[a - lo : b - lo]))
        base = device(np.column_stack((np.zeros(b - a), station[a - lo : b - lo], np.zeros(b - a))))
        pos = device(q[a - 1])
        vel = (pos - device(q[a - 2])) / win.dt
        samples.append((a, b, R, base, (pos, vel)))
    count = sum(b - a for a, b, *_ in samples)
    weight = 0.65
    truncate = 4 if tracker.matrix else 7

    def objective(k, record=False):
        gains = device(k).requires_grad_(record)
        grad = torch.zeros_like(gains)
        loss = gains.new_zeros(())
        for a, b, R, base, state in samples:
            win.start = state
            tracker.step = a
            tracker.gains = gains
            tracker.bias = gains.new_zeros(4)
            poses = win.forward(commands[a:b].clone(), R, base, record, tracker, pulse[a:b], axis)
            e = poses[:, TIP] - tracker.nominal[a:b]
            dd = e[2:] - 2 * e[1:-1] + e[:-2]
            loss += (e.square().sum() + weight * dd.square().sum()) * (1.0e6 / count)
            if record:
                seed = e.clone()
                seed[:-2] += weight * dd
                seed[1:-1] -= 2 * weight * dd
                seed[2:] += weight * dd
                grad += win.backward(seed * (2.0e6 / count), truncate=truncate)
        return loss.item(), grad.cpu().numpy().astype(float)

    k = (
        tracker.gains.cpu().numpy().astype(float)
        if tracker.matrix
        else np.array(TIP_GAINS, dtype=float)
    )
    value, g = objective(k, True)
    # Finite differences only diagnose the initial direction. They do not drive updates.
    eps = 0.005
    if tracker.matrix:
        # Test the actual matrix gradient direction without 60 extra rollouts.
        direction = g / max(np.linalg.norm(g), 1.0e-16)
        fd = np.array(
            [(objective(k + eps * direction)[0] - objective(k - eps * direction)[0]) / (2 * eps)]
        )
        cosine = None
        scale = np.array([1.0, 1.0, 0.25])[:, None] * np.array([1.0, 1.0, 2.0, 2.0, 2.0])[None, :]
        upper = np.array([2.0, 1.0, 0.4])[:, None]
        lower = upper * np.array([0.0, 0.0, -1.0, -1.0, -1.0])
        step = 0.12
    else:
        fd = np.array(
            [(objective(k + s)[0] - objective(k - s)[0]) / (2 * eps) for s in eps * np.eye(3)]
        )
        cosine = float(np.dot(g, fd) / max(1.0e-16, np.linalg.norm(g) * np.linalg.norm(fd)))
        scale = np.array([1.0, 1.0, 0.25])
        lower, upper = 0.0, [2.0, 1.0, 0.4]
        step = 0.25
    print("PID check", value, np.linalg.norm(g), fd, cosine, flush=True)
    history = [(value, *k.flatten(), *g.flatten())]
    for i in range(updates):
        d = g * scale
        if not np.isfinite(d).all() or np.linalg.norm(d) < 1.0e-7:
            break
        trial = np.clip(k - step * scale * d / np.linalg.norm(d), lower, upper)
        next_loss, _ = objective(trial)
        if next_loss < value:
            k = trial
            value, g = objective(k, True)
            step *= 1.15
        else:
            step *= 0.5
        print("PID", i, value, np.linalg.norm(g), step, flush=True)
        history.append((value, *k.flatten(), *g.flatten()))
    report = {
        "samples": [[a, b] for a, b, *_ in samples],
        "fd": fd.tolist(),
        "epsilon": eps,
        "cosine": cosine,
        "jitter_weight": weight,
        "truncate": truncate,
        "blend_radius": GAIN_BLEND_RADIUS,
        "columns": ["loss_mm2", "kp", "kd", "ki", "grad_kp", "grad_kd", "grad_ki"],
        "history": history,
        "seconds": time.perf_counter() - start,
    }
    if tracker.matrix:
        report["matrix"] = k.tolist()
        report["fallback"] = tracker.fallback
        report["columns"] = ["loss_mm2"] + [
            f"{kind}_{endpoint}_{term}_{basis}"
            for kind in ("gain", "grad")
            for endpoint in ("small", "large")
            for term in ("p", "d", "i")
            for basis in ("axial", "lateral", "xb", "bx", "bb")
        ]
    (out / "gains.json").write_text(json.dumps(report, indent=2))
    win.start = initial
    tracker.step = 0
    tracker.bias = tracker.nominal.new_zeros(4)
    return k.tolist()
