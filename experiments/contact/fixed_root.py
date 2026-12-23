"""Trunk with a stationary clamp during each glyph, driven exclusively by four cable lengths."""

import gc

import elephant as e
import numpy as np
import walking
from scipy.ndimage import gaussian_filter1d


class Fixed(walking.StrokeSchedule):
    k = 85.0
    bilateral = True
    solid = (60000, 0.25, 3.0)
    drag = 25.0

    def __init__(self, word):
        self.schedule(word)
        # During writing, down == 0 and station is constant. No glyph
        # coordinates or derivatives enter the clamp transform.
        pitch = -1.28 * self.down
        cp, sp = np.cos(pitch), np.sin(pitch)
        zero = np.zeros_like(cp)
        self.R = np.array([[cp, zero, -sp], [zero, zero + 1, zero], [sp, zero, cp]]).transpose(
            2, 0, 1
        )
        self.root = np.stack(
            (0.0115 - 0.035 * walking.smooth(self.down * 5), self.station, -0.012 * self.down), 1
        )
        self.pts, self.cells, self.mass = e.geometry((0.028, 0.018), 0.018)
        self.base = self.pts[None, : e.SIZE] @ self.R.transpose(0, 2, 1) + self.root[:, None]
        # Warm start in millimetres. Lead the tip to compensate for drag.
        # Shorten all four paths more near the centre to maintain contact.
        self.aim = self.target.copy() * 1000
        self.aim[:, 0] -= self.station * 1000
        self.aim *= np.clip(1.0 - self.down[:, None], 0, 1)
        self.aim += gaussian_filter1d(self.aim, 5, axis=0, order=1) * 5
        self.scale = 1 - walking.smooth(self.down * 3)
        self.common = (46.0 - 0.0128 * np.sum(self.aim**2, 1)) * self.scale
        self.x = 0.60 * self.aim

    def control(self, x):
        return (self.common[:, None] + np.column_stack([x, -x])) * 0.001


def run(out, k, word, updates, source):
    m = Fixed(word)
    sim = e.Trunk(out / k, k, m)
    x = m.control(m.x)
    rest = sim.forward(m.control(np.zeros_like(m.x)), False)
    q = sim.forward(x, False)
    raw = q.copy()

    def err(q):
        delta = 1000 * (q[1:, e.TIP, 1:] - m.target)
        delta[~m.mask] = 0
        return delta

    def score(q):
        return float(np.sqrt(np.sum(err(q) ** 2) / m.mask.sum()))

    print("rest", score(rest), "warm", score(raw), "min", sim.loads[1:][m.mask].min(), flush=True)
    losses = [score(q)]
    if source:
        with np.load(source) as saved:
            if str(saved["word"]) != word:
                raise ValueError("Recorded letters differ")
            np.testing.assert_array_equal(saved["baseline"], q)
            np.testing.assert_array_equal(saved["rest"], rest)
            x = saved["commands"]
            q = sim.forward(x, False)
            np.testing.assert_array_equal(saved["q"], q)
            losses.append(score(q))
        updates = 0
    if updates:
        np.testing.assert_array_equal(q, sim.forward(x))
    step = 0.45
    for it in range(updates):
        g = sim.backward(q, err(q))
        # Independent cable controls. Suppress the more sensitive common
        # compression mode without removing it from the search space.
        d = gaussian_filter1d(g, sigma=3, axis=0)
        d -= 0.75 * d.mean(axis=1, keepdims=True)
        d[m.down > 0.01] = 0
        d /= max(np.sqrt(np.mean(d[m.mask] ** 2)), 1.0e-10)
        if not np.isfinite(d).all():
            raise RuntimeError("invalid direction")
        for _ in range(4):
            y = x - 0.001 * step * d
            trial = sim.forward(y)
            value = score(trial)
            load = sim.loads[1:][m.mask].min()
            print(it, step, value, load, flush=True)
            if value < losses[-1] and load > 1.0e-5:
                x, q = y, trial
                losses.append(value)
                step *= 0.65
                break
            step *= 0.5
        else:
            break
    if not source:
        np.testing.assert_array_equal(q, sim.forward(x, False))
    for i, j in m.ranges:
        if np.any(np.ptp(q[i + 1 : j + 1, : e.SIZE], axis=0) > 1.0e-7):
            raise RuntimeError("Root moved during a stroke")
    for (_, hi), (lo, _) in zip(m.ranges, m.ranges[1:]):
        if np.min(sim.loads[hi + 1 : lo + 1]) > 1e-5:
            raise RuntimeError("No lift between strokes")
    print("replay", sim.validate(q, np.r_[False, m.mask]), flush=True)

    def report(q, sim):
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

    report(q, sim)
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
        commands=x,
        baseline=raw,
        rest=rest,
        loss=losses,
    )
    del sim
    gc.collect()


def measure_fixed(out, kind, word, updates, source):
    for k in ["6d", "abd"] if kind == "both" else [kind]:
        run(out, k, word, updates, source)
