# ruff: noqa: E402
"""Damped deformations, exact tension curvature and zero-coefficient refresh."""

from pathlib import Path
import sys
import os
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth, tetrahedron
from vertex_lab.runtime import Simulation, device
from linearized_reference import element


PIPELINE = os.environ.get("VERTEX_TEST_PIPELINE", "linearized")


def finite_difference():
    m = cloth(2, ground=False)
    d = m.data
    d["tri_materials"][:, 2] = 0
    q = m.rest.astype(float)
    q[:, :2] *= 2.0
    q[:, 2] += q[:, 0] * 0.3
    _, h = element(d, q, m.rest, 1 / 480, 0, 0)
    ids = d["tri_indices"][0]
    fd = np.zeros_like(h)
    eps = 1e-7
    for j in range(9):
        p = q.copy()
        n = q.copy()
        p[ids[j // 3], j % 3] += eps
        n[ids[j // 3], j % 3] -= eps
        fd[:, j] = -(
            element(d, p, m.rest, 1 / 480, 0, 0)[0]
            - element(d, n, m.rest, 1 / 480, 0, 0)[0]
        ) / (2 * eps)
    np.testing.assert_allclose(h, fd, atol=1e-6, rtol=1e-5)
    return float(abs(h - fd).max())


def small(kind):
    m = cloth(3, ground=False) if kind == "cloth" else tetrahedron()
    key = "tri_materials" if kind == "cloth" else "tet_materials"
    m.data[key][:, 2] = 0.2
    m.contact.self_contact = False
    m.contact.capacity = 128
    s = Simulation([m], pipeline=PIPELINE, sweeps=1)
    w = s.worlds[0]
    group, args, stages, _ = s.groups[0]
    from vertex_lab.linearized_material import LinearizedLocal

    local = LinearizedLocal(group)
    w.args[2].copy_(
        device(
            m.rest
            + np.random.default_rng(87)
            .normal(0, 0.001, m.rest.shape)
            .astype(np.float32)
        )
    )
    s.runtime_batches[0].prepare_material()
    local.prepare(*args)
    compact = stages["local"]
    compact.prepare(*args)
    A = local.matrix[0].cpu().numpy().T.reshape(-1, 3, 3)
    rows = local.rows[0].cpu().numpy()
    cols = local.cols[0].cpu().numpy()
    idx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(rows, cols))}
    expected = np.zeros_like(A, dtype=float)
    force = np.zeros((w.n, 3))
    fp = w.args[1].cpu().numpy()
    old = fp[w.header[33] : w.header[33] + w.n * 3].reshape(-1, 3)
    for k, key2 in enumerate(("tri_indices", "edge_indices", "tet_indices")):
        for e, ids in enumerate(m.data[key2]):
            if min(ids) < 0:
                continue
            f, h = element(m.data, w.positions(), old, s.dt, k, e)
            for i, v in enumerate(ids):
                force[v] += f.reshape(-1, 3)[i]
                for j, u in enumerate(ids):
                    expected[idx[int(v), int(u)]] += h[
                        3 * i : 3 * i + 3, 3 * j : 3 * j + 3
                    ]
    np.testing.assert_allclose(A, expected, atol=5e-3, rtol=1e-5)
    if PIPELINE == "element_assembly" and hasattr(compact, "pairs"):
        canonical = compact.matrix[0].cpu().numpy().reshape(-1, 3, 3)
        selected = np.array([idx[tuple(p)] for p in compact.pairs[0]])
        np.testing.assert_allclose(canonical, expected[selected], rtol=1e-5, atol=5e-3)

    np.testing.assert_allclose(
        local.values[0, :3].cpu().numpy().T, force, atol=1e-5, rtol=1e-4
    )
    np.testing.assert_allclose(
        compact.values.cpu().numpy(), local.values.cpu().numpy(), rtol=1e-5, atol=5e-3
    )
    q0 = w.positions()
    delta = np.random.default_rng(43).normal(0, 1e-5, q0.shape).astype(np.float32)
    w.args[2].add_(device(delta))
    for color in range(w.nc):
        compact.probe(*args, color)
    expected_force = force.copy()
    np.add.at(
        expected_force,
        rows,
        -np.einsum("bij,bj->bi", expected, (w.positions() - q0)[cols]),
    )
    active = (m.data["particle_flags"] & 1) != 0
    np.testing.assert_allclose(
        compact.out[0].cpu().numpy()[active, :3],
        expected_force[active],
        rtol=1e-4,
        atol=1e-5,
    )
    # A refresh must clear previously nonzero element values.
    for material in ("tri_materials", "tet_materials", "edge_bending_properties"):
        w.update_material(material, w.model.data[material] * 0)
    local.prepare(*args)
    assert np.count_nonzero(local.matrix.cpu().numpy()) == 0
    assert np.count_nonzero(local.values.cpu().numpy()) == 0
    compact.prepare(*args)
    assert np.count_nonzero(compact.values.cpu().numpy()) == 0
    assert np.count_nonzero(compact.matrix.cpu().numpy()) == 0
    return dict(kind=kind, max_block_error=float(abs(A - expected).max()))


if __name__ == "__main__":
    result = dict(
        finite_difference_error=finite_difference(),
        cases=[small("cloth"), small("tet")],
    )
    print(result)
    Path(f"results/{PIPELINE}-small.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
