"""Dynamic runtime correctness gates, independent of frozen-sweep captures."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model, ContactSettings, cloth, tetrahedron
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import INT, FLOAT


def field(w, key):
    index = INT.get(key, FLOAT.get(key))
    return int(w.header[index])


def triangle_point(p, a, b, c):
    u, v = b - a, c - a
    uv = np.linalg.lstsq(np.stack([u, v], axis=1), p - a, rcond=None)[0]
    candidates = []
    if min(uv) >= 0 and sum(uv) <= 1:
        candidates.append(a + u * uv[0] + v * uv[1])
    for x, y in ((a, b), (b, c), (c, a)):
        t = np.clip(np.dot(p - x, y - x) / np.dot(y - x, y - x), 0, 1)
        candidates.append(x + t * (y - x))
    return min(candidates, key=lambda x: np.linalg.norm(p - x))


def edge_distance(a, b, c, d):
    a, b, c, d = [np.asarray(x, dtype=np.float64) for x in (a, b, c, d)]
    # Independent bounded least-squares oracle.
    from scipy.optimize import lsq_linear

    st = lsq_linear(
        np.stack([b - a, -(d - c)], axis=1), c - a, bounds=(0, 1), tol=1e-12
    ).x
    return np.linalg.norm(a + (b - a) * st[0] - c - (d - c) * st[1])


def run():
    results = {}
    begin = time.perf_counter()
    settings = ContactSettings(capacity=128, self_contact=False)
    model = Model.mesh([[0, 0, 0.5], [0.1, 0, 0.5]], mass=0.01, contact=settings)
    sim = Simulation([model, model.clone()], dt=0.01, sweeps=2, gravity=(0, 0, -9.81))
    sim.worlds[1].set_forces([[0.02, 0, 0], [0.02, 0, 0]])
    initial = [w.positions() for w in sim.worlds]
    sim.enable_graph()
    for w, x in zip(sim.worlds, initial):
        np.testing.assert_array_equal(w.positions(), x)
    for _ in range(20):
        sim.step()
    expected = model.rest.copy()
    expected[:, 2] += -9.81 * 0.01**2 * 20 * 21 / 2
    np.testing.assert_allclose(sim.worlds[0].positions(), expected, atol=2e-6, rtol=0)
    expected[:, 0] += 2 * 0.01**2 * 20 * 21 / 2
    np.testing.assert_allclose(sim.worlds[1].positions(), expected, atol=2e-6, rtol=0)
    results["analytic_motion_and_world_force_isolation"] = True
    before = sim.worlds[1].positions()
    replacement = Model.mesh(
        [[0, 0, 0.4], [0.1, 0, 0.4], [0, 0.1, 0.4]], mass=0.01, contact=settings
    )
    sim.replace_world(0, replacement, replacement.rest, np.zeros_like(replacement.rest))
    np.testing.assert_array_equal(sim.worlds[1].positions(), before)
    assert sim.graph is None and sim.worlds[0].oldcount.item() == 0
    sim.step()
    results["independent_topology_replacement"] = True
    pin = Model.mesh([[0, 0, 0.4]], pinned=[0], contact=settings)
    sim = Simulation([pin], sweeps=2)
    sim.worlds[0].set_targets([[0.01, 0, 0.41]])
    sim.step()
    np.testing.assert_allclose(
        sim.worlds[0].positions(), [[0.01, 0, 0.41]], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(
        sim.worlds[0].velocity.cpu().numpy(), [[2.4, 0, 2.4]], atol=3e-6, rtol=0
    )
    results["prescribed_motion"] = True
    rest_errors = []
    for model in (cloth(3, ground=False), tetrahedron()):
        model.planes = np.empty((0, 4), np.float32)
        model.contact.capacity = 128
        sim = Simulation([model], sweeps=5, gravity=(0, 0, 0))
        for _ in range(3):
            sim.step()
        error = float(np.max(abs(sim.worlds[0].positions() - model.rest)))
        assert error < 2e-7, error
        rest_errors.append(error)
    results["rest_errors_m"] = rest_errors
    q = np.array(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [0, 0.1, 0],
            [0.015, 0.012, 0.003],
            [0.085, 0.015, 0.003],
            [0.015, 0.09, 0.003],
        ],
        np.float32,
    )
    model = Model.mesh(
        q,
        [[0, 1, 2], [3, 4, 5]],
        membrane=(0, 0, 0),
        bending=(0, 0),
        contact=ContactSettings(capacity=256),
    )
    sim = Simulation([model], sweeps=1, gravity=(0, 0, 0))
    w = sim.worlds[0]
    w.state("predict")
    w.refresh()
    ni, nf = w.args[:2]
    count = int(w.count[1].item())
    keys = [tuple(k) for k in w.keys.cpu().numpy()[:count]]
    expected = set()
    tri = model.data["tri_indices"]
    edges = model.data["edge_indices"][:, 2:]
    for i, p in enumerate(q):
        for t, ids in enumerate(tri):
            if (
                i not in ids
                and np.linalg.norm(p - triangle_point(p, *q[ids]))
                < model.contact.margin
            ):
                expected.add((0, i, t))
    for i, (a, b) in enumerate(edges):
        for j, (c, d) in enumerate(edges):
            if (
                i < j
                and not {int(a), int(b)} & {int(c), int(d)}
                and edge_distance(*q[[a, b, c, d]]) < model.contact.margin
            ):
                expected.add((1, i, j))
    assert set(keys) == expected, (set(keys), expected)
    ids = (
        ni[field(w, "contact_ids") : field(w, "contact_ids") + count * 4]
        .cpu()
        .numpy()
        .reshape(-1, 4)
    )
    weights = (
        nf[field(w, "contact_weights") : field(w, "contact_weights") + count * 4]
        .cpu()
        .numpy()
        .reshape(-1, 4)
    )
    normals = (
        nf[field(w, "contact_normals") : field(w, "contact_normals") + count * 3]
        .cpu()
        .numpy()
        .reshape(-1, 3)
    )
    np.testing.assert_allclose(weights.sum(axis=1), 0, atol=2e-7)
    delta = (q[ids] * weights[:, :, None]).sum(axis=1)
    np.testing.assert_allclose(
        delta / np.linalg.norm(delta, axis=1)[:, None], normals, atol=2e-6
    )
    # Identity matching must survive nonzero multipliers and detector compaction order.
    w.args[5][:count].copy_(device(normals * 2))
    w.args[6][:count].fill_(2000)
    w.snapshot_history()
    w.refresh(first=True)
    n2 = (
        w.args[1][field(w, "contact_normals") : field(w, "contact_normals") + count * 3]
        .cpu()
        .numpy()
        .reshape(-1, 3)
    )
    np.testing.assert_allclose(
        w.args[5][:count].cpu().numpy(), n2 * 2 * 0.95 * 0.99, atol=2e-6
    )
    np.testing.assert_allclose(w.args[6][:count].cpu().numpy(), 1980, atol=1e-5)
    w.snapshot_history()
    w.refresh(first=False)
    np.testing.assert_allclose(w.args[6][:count].cpu().numpy(), 1980, atol=1e-5)
    # Correct CSR includes each endpoint once and no stale entries.
    offsets = (
        w.args[0][field(w, "contact_offsets") : field(w, "contact_offsets") + w.n + 1]
        .cpu()
        .numpy()
    )
    incidence = (
        w.args[0][field(w, "contact_inc") : field(w, "contact_inc") + count * 4]
        .cpu()
        .numpy()
    )
    ids = (
        w.args[0][field(w, "contact_ids") : field(w, "contact_ids") + count * 4]
        .cpu()
        .numpy()
        .reshape(-1, 4)
    )
    for v in range(w.n):
        assert set(incidence[offsets[v] : offsets[v + 1]]) == set(
            np.flatnonzero(ids.ravel() == v)
        )
    separated = q.copy()
    separated[3:, 2] += 1
    w.args[2].copy_(device(separated))
    w.refresh()
    assert w.count[1].item() == 0
    w.snapshot_history()
    w.args[2].copy_(device(q))
    w.refresh()
    np.testing.assert_array_equal(w.args[5][:count].cpu().numpy(), 0)
    results["VT_EE_geometry_history_and_CSR"] = {
        "contacts": count,
        "keys": sorted(expected),
    }
    # A crossing predictor must retain a distant VT pair for DAT.
    far = q.copy()
    far[3:, 2] = 0.1
    w.args[2].copy_(device(far))
    target = far.copy()
    target[3:, 2] = -0.1
    start = field(w, "inertia")
    w.args[1][start : start + w.n * 3].copy_(device(target.ravel()))
    w.refresh(predict=True)
    assert w.count[0].item() > 0
    results["swept_prediction_candidates"] = True
    m = Model.mesh(
        [[0, 0, 0.001], [0.02, 0, 0.001]],
        planes=[(0, 0, 1, 0)],
        contact=ContactSettings(capacity=1, self_contact=False),
    )
    sim = Simulation([m], sweeps=1)
    try:
        sim.step()
        raise AssertionError("Overflow silently accepted")
    except RuntimeError as error:
        assert "overflow" in str(error)
    results["capacity_overflow_rejected"] = True
    sim = Simulation([tetrahedron()], sweeps=10)
    sim.enable_graph()
    minimum = 1.0
    timings = []
    for _ in range(180):
        timings.append(sim.step()["complete_seconds"])
        q = sim.worlds[0].positions()
        minimum = min(minimum, float(q[:, 2].min()))
        assert np.linalg.det((q[1:] - q[0]).T) > 0
    assert minimum > -0.001, minimum
    assert abs(float(q[:, 2].min()) - 0.002) < 1e-4
    results["tet_drop"] = {
        "steps": 180,
        "minimum_z_m": minimum,
        "final_min_z_m": float(q[:, 2].min()),
        "median_complete_step_ms": float(np.median(timings[1:]) * 1000),
    }
    # Fully supported surface contact (all moving vertices are inside the base).
    model = Model.mesh(
        [
            [0, 0, 0.01],
            [0.2, 0, 0.01],
            [0, 0.2, 0.01],
            [0.02, 0.02, 0.013],
            [0.06, 0.02, 0.013],
            [0.02, 0.06, 0.013],
        ],
        [[0, 1, 2], [3, 4, 5]],
        pinned=[0, 1, 2],
        mass=0.001,
        contact=ContactSettings(capacity=256),
    )
    sim = Simulation([model], sweeps=10)
    sim.enable_graph()
    minimum = 1.0
    for _ in range(60):
        sim.step()
        q = sim.worlds[0].positions()
        minimum = min(minimum, float(q[3:, 2].min() - 0.01))
    assert minimum > 0.001, minimum
    results["dynamic_surface_contact"] = {"steps": 60, "minimum_separation_m": minimum}
    results["elapsed_seconds"] = time.perf_counter() - begin
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = run()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
