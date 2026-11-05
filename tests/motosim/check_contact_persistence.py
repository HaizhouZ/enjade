# ruff: noqa: E402, E741
"""Isolated lifetime transitions plus independent Schur/friction oracles."""

import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/performance"]
import numpy as np
from contact_response_reference import response_probe

from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import Simulation


def check(worlds):
    q = np.array([[0.25, 0.25, 0.003], [0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    m = Model.mesh(q, np.array([[1, 2, 3]], np.int32))
    m.contact.capacity = 16
    sim = Simulation(
        [m] * worlds,
        sweeps=1,
        gravity=(0, 0, 0),
        cache_capacity=1024,
    )
    return [check_batch(batch) for batch in sim.solvers]


def check_batch(b):
    worlds = b.integration.positions.shape[0]
    slots = b.contact
    t = vars(slots.history)
    w = slots.world_group[0]
    Q = b.integration.positions
    I = b.integration.integers

    def set_height(value):
        Q[:, point, 2] = value
        b.integration.trial[:, point, 2] = value

    # Locate the isolated point and its triangle in model input order.
    tri = I[0, w.header[Field.surface_tri_indices] :][:3].numpy().astype(np.int64)
    point = next(v for v in range(4) if v not in tri.tolist())
    ids = np.r_[point, tri].astype(np.int32)[None]
    meta = int(I[0, Field.contact_features])
    face = int(I[0, meta + 1])
    t["keys"][:, :, 0] = np.array([[point, face]], np.int32)
    t["ids"][:, :, 0] = ids
    t["weights"][:, :, 0] = np.array([[1, -0.5, -0.25, -0.25]], np.float32)
    t["data"][:, 3:5, 0] = np.array([[point, face]], np.int32).view(np.float32)
    state = t["state"]
    state[:, 0, 3] = 200
    state[:, 0, 6] = 1
    state[:, 0, 7] = 1
    episode = state[:, 0, 7]
    t["control"][:, 1] = 1
    t["previous"][:, 0] = 0
    t["rows"][:, 0] = 0
    t["free_count"].fill_(15)
    t["response_heads"][:, 3 * w.cap] = 0
    settings = b.integration.settings
    settings[:, :2] = 0.0005
    settings[:, 2] = 0.5
    settings[:, 3] = 0
    settings[:, 5] = 0
    settings[:, 4] = 0.95
    settings[:, 6] = 0.99
    settings[:, 7] = 100
    g = slots.search_pages
    g.Sizes.zero_()

    def refresh(first=0):
        b.integration.status.zero_()
        for stage in slots.refresh_calls[int(first)]:
            stage()

    finish = slots.finish

    refresh(1)
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    np.testing.assert_allclose(state[:, 0, 3].numpy(), 198)
    finish()
    refresh()
    np.testing.assert_allclose(state[:, 0, 3].numpy(), 198)
    # Only endpoint force renews an existing contact's episode.
    episode.fill_(0.02)
    state[:, 0, 2] = 1
    finish()
    np.testing.assert_array_equal(episode.numpy(), 1)
    episode.fill_(0.02)
    state[:, 0, :3] = 0
    set_height(0.000501)
    finish()
    np.testing.assert_allclose(episode.numpy(), 0.018, rtol=1e-6)
    set_height(0.003)
    state[:, 0, :3] = 0
    episode.fill_(1)
    if worlds > 1:
        episode[1:] = 0.0101
    finish()
    refresh()
    expected = np.zeros(worlds, np.int32)
    expected[0] = 1
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), expected)
    # Reset one known valid live record, then replay exactly 44 endpoint decays.
    t["control"][:, 1] = 1
    b.integration.status[:, 1] = 1
    t["rows"][:, 0] = 0
    t["previous"][:, 0] = 0
    t["free_count"].fill_(15)
    episode.fill_(1)
    graph = rt.Graph()
    with graph.capture():
        finish()
    episode.fill_(1)
    for _ in range(43):
        graph.replay()
    refresh()
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 1)
    graph.replay()
    np.testing.assert_allclose(episode.numpy(), 0.9**44, rtol=3e-6)
    set_height(0.0004)
    refresh()
    np.testing.assert_allclose(episode.numpy(), 0.9**44, rtol=3e-6)
    np.testing.assert_allclose(state[:, 0, 3].numpy(), 198)
    set_height(0.003)
    state[:, 0, :3] = 0
    episode.fill_(1)
    for _ in range(44):
        graph.replay()
    refresh()
    np.testing.assert_array_equal(b.integration.status[:, 1].numpy(), 0)
    np.testing.assert_array_equal(t["free_count"].numpy(), 16)
    np.testing.assert_array_equal(b.integration.status[:, 2].numpy(), 0)
    return dict(
        worlds=worlds,
        retirement_decays=44,
        warmstart=True,
        force_only_renewal=True,
        graph=True,
    )


def check_schur():
    """Independent scalar PDAL elimination and AVBD Coulomb-cone oracles."""
    W, n, cap = 8, 4, 16
    rng = np.random.default_rng(934)

    def gpu(a, dtype=rt.float32):
        return rt.tensor(a, device="cuda", dtype=dtype).contiguous()

    q = rt.zeros((W, n, 3))
    data = rt.zeros((W, 16, cap))
    ids = gpu(np.tile(np.arange(4)[None, :, None], (W, 1, cap)), rt.int32)
    weights = gpu(np.tile(np.array([1.0, -1.0, 0.0, 0.0])[None, :, None], (W, 1, cap)))
    state = rt.zeros((W, cap, 8))
    normal = rng.normal(size=(W, 3, cap))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    kn = rng.uniform(500, 2000, (W, cap))
    lam = rng.uniform(0.01, 1, (W, cap))
    depth = rng.uniform(0.001, 0.003, (W, cap))
    depth[:, ::2] = -0.004
    gamma = rng.uniform(0.011, 1, (W, cap))
    state[:, :, 7] = np.asarray(gamma, dtype=np.float32)
    episode = state[:, :, 7]
    data[:, 3:6] = np.asarray(normal, dtype=np.float32)
    normal32 = normal.astype(np.float32)
    nn = normal32[:, :, None, :] * normal32[:, None, :, :]
    data[:, 6:12] = np.asarray(
        nn[:, np.triu_indices(3)[0], np.triu_indices(3)[1]], dtype=np.float32
    )
    data[:, 15] = np.asarray(depth, dtype=np.float32)
    state[:, :, :3] = (normal * lam[:, None]).transpose(0, 2, 1).astype(np.float32)
    state[:, :, 4:7] = normal.transpose(0, 2, 1).astype(np.float32)
    state[:, :, 3] = np.asarray(kn, dtype=np.float32)
    pose = rt.zeros((1, 1, 7))
    output = rt.empty((cap, 14))
    area = rt.ones((cap,))
    kernel = response_probe(n, cap, 1, 16)

    def run():
        results = []
        for world in range(W):
            kernel(
                q[world],
                pose,
                *(value[world : world + 1] for value in (ids, weights, data, state)),
                area,
                output,
            )
            results.append(output.numpy()[:, 9:].T)
        return np.stack(results)

    out = run()
    # Explicit block elimination with the source's projection derivative d.
    for w in range(W):
        for c in range(cap):
            N = normal[w, :, c]
            k = kn[w, c]
            g = gamma[w, c]
            L = lam[w, c]
            P = max(0.0, L + k * depth[w, c])
            d = float(P > 0)
            D = g / k
            cross = -g * d * N
            # The approved zero-force gate removes the inactive primal curvature.
            H = np.outer(cross, cross) / D
            dual_rhs = -g * (P - L) / k
            force = g * d * L * N + cross * (dual_rhs / D)
            actual = out[w, 3, c] * np.eye(3) + out[w, 4, c] * np.outer(N, N)
            np.testing.assert_allclose(actual, H, rtol=2e-6, atol=2e-4)
            np.testing.assert_allclose(out[w, :3, c], force, rtol=1e-5, atol=3e-6)
    # Changing gamma scales force AND operator, leaving dual storage immutable.
    episode.copy_(episode.numpy() * 0.5)
    before = state.clone()
    half = run()
    np.testing.assert_array_equal(half, out * 0.5)
    assert np.array_equal(before.numpy(), state.numpy())
    # Retained but unloaded rows exert no tensile or friction force.
    assert np.count_nonzero(out[:, :3, ::2]) == 0
    # Positive friction keeps the existing isotropic loaded approximation,
    # and projection stays in the Coulomb cone after common episode scaling.
    data[:, 12] = 0.5
    state[:, :, 0] = state.numpy()[:, :, 0] + np.float32(0.3)
    out = run()
    N = data[:, 3:6].numpy()
    L = state.numpy()[:, :, :3].transpose(0, 2, 1)
    oldn = np.sum(N * L, axis=1)
    fn = np.maximum(0, oldn + state[:, :, 3].numpy() * depth)
    tangent = L - N * oldn[:, None]
    tangent *= np.minimum(
        1, 0.5 * fn / np.maximum(np.linalg.norm(tangent, axis=1), 1e-30)
    )[:, None]
    expected = (N * fn[:, None] + tangent) * episode.numpy()[:, None]
    np.testing.assert_allclose(out[:, :3], expected, rtol=1e-5, atol=3e-6)
    return dict(
        cases=W * cap,
        branches=2,
        normal_primal_schur_match=True,
        force_and_matrix_weighted=True,
        no_attraction=True,
        avbd_friction_cone=True,
    )


if __name__ == "__main__":
    result = [check(1), check(8), check_schur()]
    Path("results/contact-persistence/weighted-lifecycle.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result)
