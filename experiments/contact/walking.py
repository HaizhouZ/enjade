"""A continuous wall-writing pass with prescribed head movement and an actuated FEM trunk."""

import gc
import time

import elephant as e
import numpy as np
from scipy.ndimage import gaussian_filter1d


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (10 + u * (-15 + 6 * u))


def sample(ch, n):
    p = np.array(e.PATHS[ch], float)
    if ch == "I":
        p = np.array([[0, 6], [0, -6]])
    if ch == "S":
        from scipy.interpolate import CubicSpline

        p = CubicSpline(
            np.arange(9),
            [
                [3.6, 4.6],
                [0.6, 6],
                [-3.5, 5],
                [-3.8, 2.1],
                [0, 0],
                [3.8, -2.1],
                [3.5, -5],
                [-0.6, -6],
                [-3.6, -4.6],
            ],
            axis=0,
        )(np.linspace(0, 8, 121))
    if ch == "G":
        t = np.linspace(0.75, np.pi * 2, 80)
        p = np.vstack([np.stack((4 * np.cos(t), 6 * np.sin(t)), 1), [0.5, 0]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, 1, n)
    u = u - 0.55 * np.sin(2 * np.pi * u) / (2 * np.pi)
    xy = np.stack([np.interp(d[-1] * u, d, x) for x in p.T], 1)
    return gaussian_filter1d(xy, 6, axis=0, mode="nearest") * [-0.008, 0.008]


class StrokeSchedule:
    """Targets and transfer phases shared by the two continuous writing experiments."""

    def schedule(self, word):
        self.word = word
        self.width = 0.11 * len(word) + 0.25
        self.ranges = []
        self.centers = (np.arange(len(word)) - (len(word) - 1) * 0.5) * -0.096
        self.centers -= self.centers[0]
        self.centers[1:] += 0.015
        self.centers[2:] += 0.015
        # Each row specifies the relative aim, lateral station, pitch blend and retraction.
        rows = []

        def lift(y):
            return np.array([0.0, 0.0, y, 1.0, 0.028])

        def connector(a, b, n):
            t = np.linspace(0, 1, n)[:, None]
            x = a + smooth((t - 0.08) / 0.84) * (b - a)
            f = smooth(t / 0.28) if a[3] == 0 else smooth((t - 0.72) / 0.28)
            x[:, 4:] = a[4] + f * (b[4] - a[4])
            rows.extend(x)

        last = lift(0.0)
        for j, (ch, y) in enumerate(zip(word, self.centers)):
            n = {"S": 432, "G": 432, "I": 252, "R": 552, "A": 480, "P": 432, "H": 576}[ch]
            q = sample(ch, n)
            mark = np.column_stack((q, np.full(n, y), np.zeros((n, 2))))
            if j:
                connector(last, lift(last[2]), 145)
                connector(lift(last[2]), lift(y), 100)
            connector(lift(y), mark[0], 160)
            lo = len(rows)
            rows.extend(mark)
            self.ranges.append((lo, len(rows)))
            last = mark[-1]
        connector(last, lift(last[2]), 170)
        a = np.array(rows)
        self.target = a[:, :2].copy()
        self.target[:, 0] += a[:, 2]
        self.station = a[:, 2]
        self.down = a[:, 3]
        self.mask = np.zeros(len(a), bool)
        for i, j in self.ranges:
            self.mask[i:j] = True
        return a

    def geometry(self):
        return self.pts @ self.R[0].T + self.root[0], self.cells, self.mass


class Motion(StrokeSchedule):
    solid = (60000, 0.32, 4.0)
    drag = 30.0

    def __init__(self, word):
        a = self.schedule(word)
        # Prescribe the coarse sweep at the root with lead for the compliant
        # response. Only the four tendon commands change during optimization.
        aim = 0.911 * a[:, :2] + 6.5 * gaussian_filter1d(a[:, :2], 4, order=1, axis=0)
        yz = aim * 0.87 / 0.157
        pitch = np.arcsin(yz[:, 1]) - 1.28 * a[:, 3]
        yaw = np.arcsin(yz[:, 0] / np.cos(pitch))
        cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        zero = np.zeros_like(cp)
        self.R = np.array(
            [[cy * cp, -sy, -cy * sp], [sy * cp, cy, -sy * sp], [sp, zero, cp]]
        ).transpose(2, 0, 1)
        self.root = np.stack(
            (
                0.0058 + 0.185 * (1 - cp * cy) * (1 - a[:, 3]) ** 3 - a[:, 4],
                a[:, 2] + aim[:, 0] * 0.13,
                aim[:, 1] * 0.13 - 0.012 * a[:, 3],
            ),
            axis=1,
        )
        self.pts, self.cells, self.mass = e.geometry((0.034, 0.017))
        self.base = self.pts[None, : e.SIZE] @ self.R.transpose(0, 2, 1) + self.root[:, None]
        self.u = aim * 65


def run(out, k, word, updates, source):
    m = Motion(word)
    sim = e.Trunk(out / k, k, m)

    def control(x):
        return 0.009 + 0.001 * np.column_stack((x, -x))

    x = m.u.copy()
    start = time.perf_counter()
    q = sim.forward(control(x), False)
    raw = q.copy()

    def errors(q):
        d = q[1:, e.TIP, 1:] * 1000 - m.target * 1000
        d[~m.mask] = 0
        return d

    def score(q):
        return np.sqrt(np.sum(errors(q) ** 2) / m.mask.sum())

    losses = [score(q)]
    print("baseline", len(q), losses[-1], time.perf_counter() - start, flush=True)
    if source:
        with np.load(source) as saved:
            if str(saved["word"]) != word:
                raise ValueError("Specify the recorded letters in order")
            np.testing.assert_array_equal(raw, saved["baseline"])
            x = (saved["commands"][:, :2] - 0.009) * 1000
            q = sim.forward(control(x), False)
            np.testing.assert_array_equal(q, saved["q"])
            losses.append(score(q))
            updates = 0
    if updates:
        np.testing.assert_array_equal(q, sim.forward(control(x)))
    step = 1.5
    for it in range(updates):
        g = sim.backward(q, errors(q))
        direction = gaussian_filter1d(g[:, :2] - g[:, 2:], sigma=4, axis=0)
        direction[m.down > 0.01] = 0
        direction /= max(np.sqrt(np.mean(direction[m.mask] ** 2)), 1e-10)
        if not np.isfinite(direction).all():
            raise RuntimeError("Bad gradient")
        for _ in range(4):
            y = np.clip(x - step * direction, -8.8, 8.8)
            trial = sim.forward(control(y))
            loss = score(trial)
            contact = sim.loads[1:][m.mask].min()
            print("step", it, step, loss, contact, time.perf_counter() - start, flush=True)
            if loss < losses[-1] and contact > 1e-5:
                x, q = y, trial
                losses.append(loss)
                step *= 1.12
                break
            step *= 0.5
        else:
            break
    if not source:
        np.testing.assert_array_equal(q, sim.forward(control(x), False))
    ratio = sim.validate(q, np.r_[False, m.mask])
    for (_, hi), (lo, _) in zip(m.ranges, m.ranges[1:]):
        if sim.loads[hi + 1 : lo + 1].min() > 1e-5:
            raise RuntimeError("Missing lift between letters")
    print("Minimum volume ratio", ratio)
    print("verified", k, losses, time.perf_counter() - start, flush=True)

    for i, j in m.ranges:
        p = q[1 + i : 1 + j, e.TIP]
        d = (p[:, 1:] - m.target[i:j]) * 1000
        load = sim.loads[i + 1 : j + 1]
        print(
            i,
            j,
            "err",
            np.round(np.sqrt(np.mean(d**2, 0)), 2),
            "contact",
            np.mean(load > 1e-5),
            "loads",
            load.min(),
            load.max(),
            "x",
            p[:, 0].min(),
            p[:, 0].max(),
            flush=True,
        )

    np.savez_compressed(
        sim.out / "walk.npz",
        q=q,
        loads=sim.loads,
        forces=sim.force,
        normal=sim.normal,
        target=m.target,
        base=m.base,
        root=m.root,
        station=m.station,
        down=m.down,
        ranges=m.ranges,
        word=word,
        commands=control(x),
        loss=losses,
        baseline=raw,
    )
    del sim
    gc.collect()


def walk(out, kind, word, updates, source=None):
    for k in ["6d", "abd"] if kind == "both" else [kind]:
        run(out, k, word, updates, source)
