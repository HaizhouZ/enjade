# ruff: noqa: E402
"""FP64 score oracle and restored trial probe on the current failing capture."""

import sys

sys.path[:0] = ["src", "tests/motosim", "tests/grasp"]
import argparse
import json
from pathlib import Path
import numpy as np
from state_snapshot import snapshot, restore
from vertex_lab.runtime import Simulation
from vertex_lab.model import Model
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from cheap_trial import install, ALPHAS


def cpu(x):
    return x.detach().cpu().numpy().copy()


def normal_work(h0, h1, lam, k, relax):
    f0 = np.maximum(0.0, lam + k * np.where(h0 < 0, h0, h0 - relax))
    f1 = np.maximum(0.0, lam + k * np.where(h1 < 0, h1, h1 - relax))
    a, b = np.maximum(0.0, lam), np.maximum(0.0, lam - k * relax)
    return (
        (f1 - f0) * (f1 + f0)
        + (a - b) * (a + b) * ((h1 >= 0).astype(float) - (h0 >= 0).astype(float))
    ) / (2 * k), f0


def check_normal_work():
    rng = np.random.default_rng(63)
    h = rng.uniform(-0.01, 0.01, 1000)
    k = rng.uniform(1e3, 1e4, 1000)
    lam = rng.uniform(-1, 1, 1000)
    relax = rng.uniform(0, 0.001, 1000)
    eps = 1e-9
    work, fn = normal_work(h, h + eps, lam, k, relax)
    np.testing.assert_allclose(work / eps, fn, rtol=1e-5, atol=6e-6)
    work0, _ = normal_work(h, h, lam, k, relax)
    np.testing.assert_array_equal(work0, 0)
    crossing, _ = normal_work(-eps * np.ones(1000), eps * np.ones(1000), lam, k, relax)
    assert np.max(abs(crossing)) < 1e-6


def oracle(e):
    b, pcg = e.batch, e.pcg
    v, model = b.compact_local.values, b.worlds[0].model
    ns = model.soft_vertex_count
    d, rhs, r = [
        cpu(t)[..., 0].astype(float) for t in (pcg.displacement, e.rhs, pcg.residual)
    ]
    q = cpu(e.dual.trial)[0].astype(float)
    poses = cpu(b.rigid_bodies.trial)[0].astype(float)
    direction = np.zeros_like(q)
    direction[:ns] = d[:ns]
    owners = model.data["vertex_body"]
    for body in range(len(model.bodies)):
        use = owners == body
        direction[use] = d[ns + 2 * body] + np.cross(
            d[ns + 2 * body + 1], q[use] - poses[body, :3]
        )
    count = int(v["ContactCounts"][0, 1].item())
    slots = cpu(v["SlotRows"])[0, :count]
    ids = cpu(v["SlotIds"])[0][:, slots].T
    weight = cpu(v["SlotWeights"])[0][:, slots].T.astype(float)
    data = cpu(v["ContactData"])[0][:, slots].T.astype(float)
    state = cpu(v["SlotState"])[0][:, slots].T.astype(float)
    response = cpu(v["ContactResponse"])[0][:, slots].T.astype(float)
    normal = data[:, 3:6]
    h = data[:, 15] - np.einsum(
        "ij,ij->i", normal, (weight[:, :, None] * q[ids]).sum(1)
    )
    s = np.einsum("ij,ij->i", normal, (weight[:, :, None] * direction[ids]).sum(1))
    lam = np.einsum("ij,ij->i", normal, state[:, :3])
    k, relax, tangent = state[:, 3], data[:, 14], response[:, 3] + response[:, 4]
    for p in range(e.dual.complete.plane.planes):
        active = cpu(v["PlaneActive"])[p, :, 0] != 0
        table = cpu(v["PlaneTable"])[0, p].astype(float)
        st = cpu(v["PlaneState"])[p, :, :, 0].astype(float)
        hh = table[3] - q[active] @ table[:3]
        ss = direction[active] @ table[:3]
        ll, kk = st[active, :3] @ table[:3], st[active, 3]
        rr = table[10] * cpu(v["PlaneDepth"])[p, active, 0]
        fn = np.maximum(0.0, ll + kk * np.where(hh < 0, hh, hh - rr))
        h, s, lam, k, relax, tangent = [
            np.r_[old, new]
            for old, new in zip(
                (h, s, lam, k, relax, tangent),
                (hh, ss, ll, kk, rr, np.where(fn > 0, kk, 0.0)),
            )
        ]
    fd, ad = np.sum(rhs * d), np.sum((rhs - r) * d)
    scores = []
    for alpha in ALPHAS:
        work, fn = normal_work(h, h - alpha * s, lam, k, relax)
        scores.append(
            -alpha * fd
            + 0.5 * alpha**2 * ad
            + np.sum(work + alpha * fn * s - 0.5 * alpha**2 * tangent * s * s)
        )
    return np.array(scores)


def main():
    check_normal_work()
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.directory / "run.json").read_text())
    m = Model.load(a.directory / "model.npz")
    sim = Simulation(
        [m],
        dt=meta["dt"],
        sweeps=20,
        gravity=meta["gravity"],
        cache_capacity=meta["cache_capacity"],
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    e = install(sim, 20)[0]
    e.enabled = False
    sim.enable_graph()
    for _ in range(11):
        sim.step()
    reference = np.load(a.directory / "trajectory.npz")["q"]
    np.testing.assert_array_equal(sim.worlds[0].positions(), reference[11])
    sim.graph = None
    rows = {}
    oldstate = e.dual.state

    def state(mode):
        if mode == "trial_step" and e.outer == 17:
            saved = snapshot(sim)
            time = sim.time
            expected = oracle(e)
            e.evaluate(*e.eval_args)
            e.select(*e.select_args, 17)
            actual = cpu(e.scores)[0]
            chosen = float(e.trace[0, 17, 0].item())
            np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-7)
            alpha = ALPHAS[int(np.argmin(expected))] if expected.min() < 0 else 0.0
            assert chosen == alpha, (chosen, alpha, actual, expected)
            rows.update(
                scores_gpu=actual.tolist(),
                scores_fp64=expected.tolist(),
                chosen_alpha=chosen,
            )
            # Evaluate true post-update force twice, restore before the baseline
            # is allowed to proceed to its original AL/DAT update.
            for label in ("cheap", "full"):
                if label == "full":
                    restore(sim, saved)
                    sim.time = time
                e.original_state("trial_step")
                b = e.batch
                b.rigid_bodies.state("trial")
                b.rigid_bodies.publish(b.rigid_bodies.trial, e.dual.trial)
                e.pcg.base.initialize_rf(*b.args, 0)
                rows[label + "_nonlinear_soft_rhs_N"] = float(
                    np.linalg.norm(cpu(e.pcg.residual)[: m.soft_vertex_count, :, 0])
                )
            restore(sim, saved)
            sim.time = time
        oldstate(mode)

    e.dual.state = state
    sim.step()
    np.testing.assert_array_equal(sim.worlds[0].positions(), reference[12])
    rows["trajectory_bitwise_unchanged"] = True
    Path("results/cheap-trial-frozen-check.json").write_text(json.dumps(rows, indent=2))
    print(rows)


if __name__ == "__main__":
    main()
