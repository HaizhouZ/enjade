"""A four-tendon FEM trunk writing against a rigid wall. Distances are in metres."""

import gc
import json
import time
from dataclasses import asdict

import numpy as np
import torch

from enjade.common import runtime as gpu
from enjade.model.body_model import BodyModel
from enjade.model.scene import ContactSettings, Model
from enjade.solver.adjoint import MeshAdjoint
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings

M = 7
SIZE = 9
TIP = M * SIZE
N = 252
WARM = 60
DT = 1 / 240
WALL = 0.162
K = 55.0


def geometry(radii=(0.034, 0.020), nib=0.010):
    pts = []
    cells = []
    for j in range(M + 1):
        x = 0.15 * j / M
        r = radii[0] - (radii[0] - radii[1]) * j / M
        pts.append([x + (nib if j == M else 0), 0, 0])
        for i in range(8):
            a = i * np.pi / 4
            pts.append([x, r * np.cos(a), r * np.sin(a)])
        if j:
            for i in range(8):
                a, b, c = sorted([0, 1 + i, 1 + (i + 1) % 8])
                a, b, c = np.array([a, b, c]) + (j - 1) * SIZE
                d, e, f = np.array([a, b, c]) + SIZE
                cells.extend([[a, b, c, f], [a, b, f, e], [a, e, f, d]])
    pts = np.array(pts)
    cells = np.array(cells, dtype="i")
    det = np.linalg.det(pts[cells[:, 1:]] - pts[cells[:, :1]])
    cells[det < 0] = cells[det < 0][:, [0, 2, 1, 3]]
    mass = np.bincount(cells.ravel(), np.repeat(abs(det) / 24 * 800, 4))
    return pts, cells, mass


def surface(cells):
    faces = cells[:, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]].reshape(-1, 3)
    _, idx, n = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    tri = faces[idx[n == 1]]
    assert len(tri) == 16 * (M + 1) and TIP in tri
    return tri


def wall(width=0.14):
    h = np.array([0.012, width, 0.14])
    p = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]]) * h
    from scipy.spatial import ConvexHull

    faces = ConvexHull(p).simplices.copy()
    for face in faces:
        a, b, c = p[face]
        if np.cross(b - a, c - a) @ a < 0:
            face[1], face[2] = face[2], face[1]
    return BodyModel(
        p, faces, 2.0, np.eye(3) * 0.01, mode="static", translation=(WALL + h[0], 0, 0)
    )


def device(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


class Cables:
    def __init__(self, pts, mass):
        self.k = K
        self.bilateral = False
        self.drag = device(mass[:, None] * 35.0)
        self.ids = torch.as_tensor(
            1 + np.arange(4)[None, :] * 2 + np.arange(M + 1)[:, None] * SIZE, device="cuda"
        )
        self.length = self.lengths(device(pts))[1].sum(0)
        self.u = device(np.zeros((N, 4)))
        phase = np.clip(np.arange(N) / 32, 0, 1)
        self.base = device(0.0058 * phase**2 * (3 - 2 * phase))

    def lengths(self, q):
        x = q[self.ids]
        diff = x[1:] - x[:-1]
        ds = diff.norm(dim=-1).clamp_min(1e-7)
        return diff / ds[..., None], ds

    def bind_world(self, sim, index, clock):
        i = torch.from_dlpack(clock)[1:2]
        w = sim.worlds[index]
        q = torch.from_dlpack(w.position_data).reshape(-1, 3)
        v = torch.from_dlpack(w.velocity).reshape(-1, 3)
        f = torch.from_dlpack(w.force).reshape(-1, 3)
        target = torch.from_dlpack(w.target).reshape(-1, 3)

        def apply():
            with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
                e, ds = self.lengths(q)
                extension = ds.sum(0) - self.length + torch.index_select(self.u, 0, i)[0]
                tension = self.k * (extension if self.bilateral else torch.relu(extension))
                pulls = e * tension[None, :, None]
                f[: len(self.drag)] = -v[: len(self.drag)] * self.drag
                f[self.ids] += torch.cat((pulls[:1], pulls[1:] - pulls[:-1], -pulls[-1:]))
                if self.base.ndim == 1:
                    target[:SIZE, 0] = torch.index_select(self.base, 0, i)
                else:
                    target[:SIZE] = torch.index_select(self.base, 0, i)[0]

        return (apply,)


class Trunk:
    def __init__(self, out, kind, motion=None):
        self.kind = kind
        self.out = out
        out.mkdir()
        self.steps = N if motion is None else len(motion.base)
        pts, cells, mass = geometry() if motion is None else motion.geometry()
        solid = (45000, 0.34, 4.0) if motion is None else motion.solid
        self.cells = cells
        m = Model.mesh(
            pts,
            triangles=surface(cells),
            tets=cells,
            mass=mass,
            pinned=list(range(SIZE)),
            solid=solid,
            contact=ContactSettings(friction=0.035, capacity=4096),
            bodies=[wall() if motion is None else wall(motion.width)],
        )
        m.save(out / "model.npz")
        cfg = SimulationCfg(
            dt=DT,
            sweeps=5,
            gravity=(0.0, 0.0, 0.0),
            solver=SolverSettings(
                inner=10, hybrid_dat_coordinates=None, affine_bodies=kind == "abd", linesearch=True
            ),
        )
        (out / "run.json").write_text(
            json.dumps(
                {
                    "cfg": asdict(cfg),
                    "mode": kind,
                    "contact": asdict(m.contact),
                    "dt": DT,
                    "steps": self.steps,
                    "tip": TIP,
                    "wall": WALL,
                    "write_start": WARM + 1 if motion is None else motion.ranges,
                    "pcg_backward": 5,
                    "K": getattr(motion, "k", K),
                    "bilateral": getattr(motion, "bilateral", False),
                    "cache": 16384,
                },
                indent=2,
            )
        )
        self.sim = Simulation(m, cfg=cfg, cache_capacity=16384)
        self.driver = Cables(pts, mass)
        if motion is not None:
            self.driver.k = getattr(motion, "k", K)
            self.driver.bilateral = getattr(motion, "bilateral", False)
            self.driver.base = device(motion.base)
            self.driver.u = device(np.zeros((self.steps, 4)))
            self.driver.drag = device(mass[:, None] * motion.drag)
        self.run = self.sim.capture_run(controller=self.driver, record=self.steps)
        self.adj = MeshAdjoint(self.sim, inner=5)
        self.tape = []
        self.calls = 0

    def forward(self, u, record=True):
        if self.calls:
            self.run.reset()
        self.calls += 1
        self.driver.u.copy_(device(u))
        if record:
            for i in range(self.steps):
                self.run.launch(1)
                if i == 0:
                    self.run.result()
                if i >= len(self.tape):
                    self.tape.append(self.adj.snapshot(capacity=(5500, 64)))
                else:
                    self.tape[i].refresh()
        else:
            self.run.launch(self.steps)
        r = self.run.result()
        if r["error"] or r["completed"] != self.steps:
            raise RuntimeError(r)
        self.adj.check()
        rec = self.run.records[0]
        q = rec.positions.numpy()
        self.loads = rec.body_loads.numpy()
        self.force = rec.reactions.numpy()[:, :, :3]
        self.normal = rec.body_forces.numpy()
        if not np.isfinite(q).all() or self.sim._solvers[0].assembly.data.diagnostic.numpy().any():
            raise RuntimeError("Invalid forward")
        return q

    def validate(self, q, writing=slice(WARM + 1, None)):
        c = self.cells
        volumes = np.linalg.det(q[:, c[:, 1:]] - q[:, c[:, :1]])
        if not np.all(volumes > 0) or np.max(q[:, : TIP + SIZE, 0]) >= WALL:
            raise RuntimeError("Inverted element or wall penetration")
        if not np.all(self.loads[writing] > 1.0e-5):
            raise RuntimeError("Contact lost during writing")
        return float(np.min(volumes / volumes[:1]))

    def backward(self, q, delta):
        d = self.driver
        x = device(q[:-1])[:, d.ids]
        edges = x[:, 1:] - x[:, :-1]
        ds = edges.norm(dim=-1).clamp_min(1e-7)
        tangent = edges / ds[..., None]
        extension = ds.sum(1) - d.length + d.u
        k = d.k * (torch.ones_like(extension) if d.bilateral else (extension > 0))
        stress = (k * extension)[:, None, :, None] / ds[..., None]
        dq = torch.zeros(self.adj.shape, device="cuda")
        dv = torch.zeros_like(dq)
        gu = torch.empty_like(d.u)
        seeds = device(delta)
        for i in reversed(range(self.steps)):
            dq[TIP, 1:] += seeds[i]
            dq, dv, f, _ = self.tape[i].vjp(dq, dv)
            dv[: len(d.drag)] -= d.drag * f[: len(d.drag)]
            values = f[d.ids]
            a = values[:-1] - values[1:]
            e = tangent[i]
            work = (a * e).sum(-1, keepdim=True)
            gu[i] = k[i] * work.sum(0)[:, 0]
            # Differentiate the changing cable length and each segment direction.
            b = stress[i] * (a - e * work) + e * gu[i][None, :, None]
            dq[d.ids] += torch.cat((-b[:1], b[:-1] - b[1:], b[-1:]))
        self.adj.check()
        return gu.cpu().numpy()


PATHS = {
    "S": [
        (4, 4),
        (2, 6),
        (-2.5, 6),
        (-4, 4),
        (-4, 2),
        (-2, 0.8),
        (2, -0.6),
        (4, -2),
        (4, -4),
        (2, -6),
        (-2, -6),
        (-4, -4),
    ],
    "I": [(-3, 6), (3, 6), (0, 6), (0, -6), (-3, -6), (3, -6)],
    "G": [(4, 4), (2, 6), (-2, 6), (-4, 4), (-4, -4), (-2, -6), (2, -6), (4, -4), (4, 0), (1, 0)],
    "R": [(-4, -6), (-4, 6), (2, 6), (4, 4), (4, 2), (2, 0), (-4, 0), (-0.5, 0), (4, -6)],
    "A": [(-4, -6), (0, 6), (4, -6), (2.5, -1.5), (-2.5, -1.5)],
    "P": [(-4, -6), (-4, 6), (2, 6), (4, 4), (4, 2), (2, 0), (-4, 0)],
    "H": [(-4, 6), (-4, -6), (-4, 0), (4, 0), (4, 6), (4, -6)],
}


def task(letter):
    xy = np.array(PATHS[letter], float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    target = np.array([np.interp(np.linspace(0, s[-1], N - WARM), s, a) for a in xy.T]).T
    return target


def control(x):
    return 0.014 + np.column_stack((x, -x)) * 0.001


def optimize(sim, letter, updates):
    from scipy.ndimage import gaussian_filter1d

    target = task(letter)

    def err(q):
        return q[1 + WARM :, TIP, 1:] * 1000 - target

    def score(q):
        return float(np.sqrt(np.mean((err(q) ** 2).sum(1))))

    x = np.zeros((N, 2))
    q = sim.forward(control(x))
    raw = q.copy()
    values = [score(q)]
    start = time.perf_counter()
    history = []
    step = 3.0
    for it in range(updates):
        delta = np.zeros_like(x)
        delta[WARM:] = err(q)
        g = sim.backward(q, delta)
        history.append(g)
        direction = gaussian_filter1d(g[:, :2] - g[:, 2:], sigma=2, axis=0)
        magnitude = gaussian_filter1d(np.sum(direction**2, axis=1), sigma=6)
        direction /= (magnitude[:, None] + 0.01 * magnitude.mean() + 1e-18) ** 0.25
        direction[:24] = 0
        if not np.isfinite(direction).all():
            raise RuntimeError("Bad gradient")

        direction /= max(np.sqrt(np.mean(direction**2)), 1.0e-12)
        for _ in range(4):
            trial = np.clip(x - step * direction, -12.0, 12.0)
            prop = sim.forward(control(trial))
            print(
                sim.kind,
                letter,
                it,
                round(step, 4),
                round(values[-1], 4),
                "->",
                round(score(prop), 4),
                "load",
                np.min(sim.loads[1 + WARM :]),
                flush=True,
            )
            if score(prop) < values[-1] and np.all(sim.loads[WARM + 1 :] > 1.0e-5):
                q = prop
                x = trial
                values.append(score(q))
                step = min(3.0, step * 1.2)
                break
            step *= 0.5
        else:
            break
    replay = sim.forward(control(x), False)
    np.testing.assert_array_equal(q, replay)
    elapsed = time.perf_counter() - start
    sim.validate(replay)
    print("verified", sim.kind, letter, values[-1], len(values) - 1, elapsed, flush=True)
    np.savez_compressed(
        sim.out / f"{letter}.npz",
        q=q,
        commands=control(x),
        target=target,
        loss=values,
        loads=sim.loads,
        forces=sim.force,
        normal=sim.normal,
        baseline=raw,
        grad=history,
        elapsed=elapsed,
    )


def replay_check(sim, letter, source, native):
    """Replay the accepted controls and probe the first descent direction in native mode."""
    with np.load(source / sim.kind / f"{letter}.npz") as saved:
        np.testing.assert_array_equal(saved["baseline"], native)
        q = sim.forward(saved["commands"], False)
        np.testing.assert_array_equal(saved["q"], q)
        min_ratio = sim.validate(q)
        np.savez_compressed(
            sim.out / f"{letter}.npz",
            forces=sim.force,
            normal=sim.normal,
            loads=sim.loads,
            min_volume_ratio=min_ratio,
        )
        if not len(saved["grad"]):
            return
        # J = 0.5 sum ||tip_mm - target_mm||^2. Conversion from metres to
        # millimetres in the tip and in differential controls cancels.
        g = saved["grad"][0]
        grad = g[:, :2] - g[:, 2:]
        grad[:24] = 0
        direction = -grad / np.sqrt(np.mean(grad**2))
        target = saved["target"]

        def objective(alpha):
            poses = sim.forward(control(alpha * direction), False)
            return 0.5 * np.sum((poses[1 + WARM :, TIP, 1:] * 1000 - target) ** 2)

        step = 0.05
        fd = (objective(step) - objective(-step)) / (2 * step)
        print(
            "probe",
            sim.kind,
            letter,
            "adjoint",
            float((direction * grad).sum()),
            "central",
            float(fd),
            "min_volume_ratio",
            min_ratio,
            flush=True,
        )


def measure(out, kind, letters, updates, replay=None):
    for k in ["6d", "abd"] if kind == "both" else [kind]:
        sim = Trunk(out / k, k)
        u = control(np.zeros((N, 2)))
        native = sim.forward(u, False)
        np.testing.assert_array_equal(native, sim.forward(u))
        for letter in dict.fromkeys(letters):
            if replay:
                replay_check(sim, letter, replay, native)
            else:
                optimize(sim, letter, updates)
        torch.cuda.synchronize()
        del sim
        gc.collect()
