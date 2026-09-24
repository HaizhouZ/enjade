# ruff: noqa: E402, E741
"""Algebra, native material outputs and fused history lifecycle gates."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / p) for p in ("src", "scripts")
]
from throughput import Work
from vertex_lab.tile_diagnostics import make_component
from vertex_lab.tile_material_state import make_material_state
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT


def algebra():
    rng = np.random.default_rng(70)
    error = 0.0
    for _ in range(2000):
        n, v, w = rng.normal(size=(3, 3))
        length = 10 ** rng.uniform(-6, 2)
        skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        expected = ((np.eye(3) - np.outer(n, n)) @ skew / length).T @ w
        actual = np.cross(w - n * np.dot(n, w), v) / length
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-8)
        error = max(
            error, float(np.max(abs(actual - expected)) / (1 + np.max(abs(expected))))
        )
    return dict(cases=2000, max_scaled_roundoff=error)


def bending():
    result = []
    for frame in (56, 110, 156):
        w = Work(Path(f"data/native-probes/probe_{frame}/sweep.npz"))
        I, F, Q, D, _, L, K = w.args
        ni, nf, nk = I.numel(), F.numel(), len(L)
        make_material_state(
            1, w.n, ni, nf, len(w.a["tri_indices"]), len(w.a["edge_indices"])
        )(I, F, Q)
        base = make_component(w.n, ni, nf, nk, 1, True)
        fast = make_component(w.n, ni, nf, nk, 1, True, contracted_bending=True)
        a = torch.zeros((w.n, 12), device="cuda")
        b = torch.zeros_like(a)
        errors = np.zeros(2)
        for color in range(w.nc):
            Q.copy_(device(w.a["trace_q"][color]))
            base(I, F, Q, D, L, K, a, color)
            fast(I, F, Q, D, L, K, b, color)
            av, bv = a.cpu().numpy(), b.cpu().numpy()
            np.testing.assert_allclose(av[:, :3], bv[:, :3], atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(av[:, 3:], bv[:, 3:], atol=5e-3, rtol=1e-5)
            errors = np.maximum(
                errors,
                [abs(av[:, :3] - bv[:, :3]).max(), abs(av[:, 3:] - bv[:, 3:]).max()],
            )
        result.append(
            dict(
                frame=frame, max_force_error_N=errors[0], max_H_error_N_per_m=errors[1]
            )
        )
    return result


def history():
    m = Model.load("data/original-grasp-v3/model.npz")
    sim = Simulation([m, m.clone()], sweeps=2)
    a = dict(np.load("data/native-probes/probe_156/sweep.npz"))
    for w in sim.worlds:
        w.args[2].copy_(device(a["reference"]))
        for key in ["old_q", "reference", "inertia"]:
            off = w.header[FLOAT[key]]
            w.args[1][off : off + 3 * w.n].copy_(device(a[key].ravel()))
    b = sim.runtime_batches[0]
    b.refresh(first=True)
    _, args, stages, _ = sim.groups[0]
    counts = [int(w.count[1]) for w in sim.worlds]
    fields = ["oldkeys", "oldnormals", "oldlam", "oldk", "oldcount", "history_table"]
    rng = np.random.default_rng(23)
    for wi, w in enumerate(sim.worlds):
        w.args[5][: counts[wi]].copy_(
            device(rng.uniform(-0.2, 0.2, (counts[wi], 3)).astype(np.float32))
        )
    initial = [args[k].clone() for k in [5, 6]]
    stages["dual"](*args, 0)
    b.snapshot_history()
    expected = [getattr(b, k).clone() for k in fields] + [
        args[5].clone(),
        args[6].clone(),
    ]
    for k, x in zip([5, 6], initial):
        args[k].copy_(x)
    b.finish_sweep()
    # Only rows below oldcount are history; unused capacity is intentionally untouched.
    for index, key in enumerate(fields):
        actual = getattr(b, key)
        if key in ("oldcount", "history_table"):
            torch.testing.assert_close(actual, expected[index], rtol=0, atol=0)
        else:
            for wi, count in enumerate(counts):
                torch.testing.assert_close(
                    actual[wi * m.contact.capacity : wi * m.contact.capacity + count],
                    expected[index][
                        wi * m.contact.capacity : wi * m.contact.capacity + count
                    ],
                    rtol=0,
                    atol=0,
                )
    for k, x in zip([5, 6], expected[-2:]):
        torch.testing.assert_close(args[k], x, rtol=0, atol=0)
    # The next-reference write set is independent of the dual read set.
    args[3].fill_(0.123)
    args[4].fill_(0.5)
    before_f = args[1].clone()
    b.state("reference")
    next_state = [args[k].clone() for k in (1, 3, 4)]
    args[1].copy_(before_f)
    args[3].fill_(0.123)
    args[4].fill_(0.5)
    for k, x in zip([5, 6], initial):
        args[k].copy_(x)
    b.finish_sweep(reference=True)
    for k, x in zip((1, 3, 4), next_state):
        torch.testing.assert_close(args[k], x, rtol=0, atol=0)
    for k, x in zip([5, 6], expected[-2:]):
        torch.testing.assert_close(args[k], x, rtol=0, atol=0)
    return dict(
        worlds=2,
        live_contacts=counts,
        dual_history_exact=True,
        next_reference_exact=True,
    )


if __name__ == "__main__":
    r = dict(algebra=algebra(), bending=bending(), history=history())
    Path("results/engineering-check.json").write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))
