from vertex_lab.aot.dispatch import programs
# ruff: noqa: E402
"""Check actual GPU rigid path bounds and plane acceptance against sampled SO(3)."""

import json
import sys

from vertex_lab.model.data import BodyPhase

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import make_scene

from vertex_lab.model.body_model import rotation


def quat(theta):
    angle = np.linalg.norm(theta)
    return np.r_[
        np.cos(angle * 0.5), theta * (np.sin(angle * 0.5) / angle if angle else 0.5)
    ]


def main():
    sim = make_scene(planes=True)
    b = sim.runtime_batches[0]
    p = sim.solvers[0]
    owner = p.body_transition
    rigid = owner.data
    for stage in p.complete.prediction:
        stage()
    owner.states[BodyPhase.BEGIN.value]()
    rigid.anchor.copy_(rigid.committed)
    for stage in owner.anchor_calls:
        stage()
    w = sim.worlds[0]
    acceptance = p.dat
    detection = acceptance
    kernel = programs().contact.dat_refine.bind_kernel_planes(detection, w.model.analytic_collision)
    table = p.plane_table
    rng = np.random.default_rng(87)
    points = w.model.bodies[0].points.astype(np.float64)
    origin = w.model.bodies[0].translation.astype(np.float64)
    max_escape = 0.0
    max_pad_error = 0.0
    min_alpha = 1.0
    for _ in range(48):
        theta = rng.normal(size=3)
        theta *= rng.uniform(0.01, np.pi) / np.linalg.norm(theta)
        delta = rng.normal(size=3) * 0.03
        trial = rigid.committed.numpy()
        trial[0, 0, :3] = origin + delta
        trial[0, 0, 3:] = quat(theta)
        rigid.trial.copy_(np.asarray(trial))
        owner.states[BodyPhase.MOTION.value]()
        for stage in owner.curve_calls:
            stage()
        curve = (
            rigid.curve[0, w.model.soft_vertex_count : w.model.soft_vertex_count + 8]
            .cpu()
            .numpy()
        )
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        offset = np.min((points + origin) @ n) - rng.uniform(0.0, 0.01)
        table[0, 0, :3] = np.asarray(n.astype(np.float32))
        table[0, 0, 7] = offset
        acceptance.iteration.Caps.fill_(1)
        acceptance.iteration.Next.fill_(1)
        kernel()
        alpha = float(acceptance.iteration.Caps[0, w.n])
        min_alpha = min(min_alpha, alpha)
        end = points @ rotation(quat(theta)).T + origin + delta
        for t in np.linspace(0, 1, 201):
            x = points @ rotation(quat(t * theta)).T + origin + t * delta
            chord = (1 - t) * (points + origin) + t * end
            max_pad_error = max(
                max_pad_error,
                float(np.max(np.linalg.norm(x - chord, axis=1) - curve[:, 3] / 8)),
            )
            assert np.all(
                np.linalg.norm(x - (points + origin), axis=1) <= curve[:, 4] + 2e-7
            )
            s = t * alpha
            accepted = points @ rotation(quat(s * theta)).T + origin + s * delta
            max_escape = max(max_escape, float(np.max(offset - accepted @ n)))
        assert max_escape < 2e-7, max_escape
        assert max_pad_error < 2e-7, max_pad_error
    result = dict(
        status="pass",
        cases=48,
        samples_per_case=201,
        max_plane_escape=max_escape,
        max_pad_excess=max_pad_error,
        min_alpha=min_alpha,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
