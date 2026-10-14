# ruff: noqa: E402
"""Check actual GPU rigid path bounds and plane acceptance against sampled SO(3)."""

import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
import numpy as np
import torch
from check_rigid import make_scene
from vertex_lab.model.body_model import rotation


def quat(theta):
    angle = np.linalg.norm(theta)
    return np.r_[
        np.cos(angle * 0.5), theta * (np.sin(angle * 0.5) / angle if angle else 0.5)
    ]


def main():
    sim = make_scene()
    b = sim.runtime_batches[0]
    owner = b.rigid_bodies
    p = b.nonlocal_step
    p.complete.predict()
    owner.state("begin")
    owner.anchor.copy_(owner.committed)
    owner.publish(owner.anchor, p.anchor)
    w = sim.worlds[0]
    layout = b.compact_local.layout
    kernel = bind(
        load_kernel("model.body_dat.body_plane_dat_program"),
        scalars=(w.model.soft_vertex_count, 1),
    )
    table = torch.zeros((1, 1, 22), device="cuda")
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
        trial = owner.committed.cpu().numpy()
        trial[0, 0, :3] = origin + delta
        trial[0, 0, 3:] = quat(theta)
        owner.trial.copy_(torch.from_numpy(trial).cuda())
        owner.state("motion")
        owner.publish(owner.anchor, p.anchor, curve=True)
        curve = (
            owner.curve[0, w.model.soft_vertex_count : w.model.soft_vertex_count + 8]
            .cpu()
            .numpy()
        )
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        offset = np.min((points + origin) @ n) - rng.uniform(0.0, 0.01)
        table[0, 0, :3] = torch.from_numpy(n.astype(np.float32)).cuda()
        table[0, 0, 7] = offset
        kernel(
            b.compact_local.values["AllI"],
            b.compact_local.values["AllF"],
            owner.curve,
            table,
            owner.factor,
        )
        alpha = float(owner.factor[0, 0])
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
    Path("results/multi-rigid-body-design/curve.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result)


if __name__ == "__main__":
    main()
