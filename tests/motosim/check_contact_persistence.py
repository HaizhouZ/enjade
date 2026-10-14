# ruff: noqa: E402, E741
"""Isolated lifetime transitions plus independent Schur/friction oracles."""

import sys, json
from pathlib import Path

sys.path.insert(0, "src")
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field
import numpy as np
import torch
from vertex_lab.model.model import Model
from vertex_lab.solver.runtime import Simulation


def check(worlds):
    q = np.array([[0.25, 0.25, 0.003], [0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    m = Model.mesh(q, np.array([[1, 2, 3]], np.int32))
    m.contact.capacity = 16
    sim = Simulation(
        [m.clone() for _ in range(worlds)],
        sweeps=1,
        gravity=(0, 0, 0),
        cache_capacity=1024,
    )
    b = sim.runtime_batches[0]
    slots = b.contact_slots
    t = slots.tensors
    w = sim.worlds[0]
    Q = b.args[2].view(worlds, 4, 3)
    I = b.args[0].view(worlds, w.ni)
    # Models reorder vertices. Locate the isolated point and its triangle.
    tri = I[0, w.header[Field.surface_tri_indices] :][:3].long()
    point = next(v for v in range(4) if v not in tri.cpu().tolist())
    ids = torch.cat((torch.tensor([point], device="cuda"), tri)).int()
    meta = int(I[0, Field.contact_features])
    face = int(I[0, meta + 1])
    t["keys"][:, :, 0] = torch.tensor([point, face], device="cuda")
    t["ids"][:, :, 0] = ids
    t["weights"][:, :, 0] = torch.tensor([1, -0.5, -0.25, -0.25], device="cuda")
    t["data"][:, 3:5, 0] = torch.tensor(
        [point, face], device="cuda", dtype=torch.int32
    ).view(torch.float32)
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
    settings = b.storage["settings"]
    settings[:, :2] = 0.0005
    settings[:, 2] = 0.5
    settings[:, 3] = 0
    settings[:, 5] = 0
    settings[:, 4] = 0.95
    settings[:, 6] = 0.99
    settings[:, 7] = 100
    g = b.search_cache.grouped
    g.sizes.zero_()

    def refresh(first=0):
        b.storage["count"].zero_()
        slots.run("clear", first)
        g.responses.refresh(first)
        slots.run("retire")
        slots.run("birth")

    def finish():
        slots.run("finish")

    refresh(1)
    np.testing.assert_array_equal(b.storage["count"][:, 1].cpu(), 1)
    np.testing.assert_allclose(state[:, 0, 3].cpu(), 198)
    finish()
    refresh()
    np.testing.assert_allclose(state[:, 0, 3].cpu(), 198)
    # Endpoint force and closed-gap renewal.
    episode.fill_(0.02)
    state[:, 0, 2] = 1
    finish()
    np.testing.assert_array_equal(episode.cpu(), 1)
    episode.fill_(0.02)
    state[:, 0, :3] = 0
    Q[:, point, 2] = 0.0004
    finish()
    np.testing.assert_array_equal(episode.cpu(), 1)
    Q[:, point, 2] = 0.003
    state[:, 0, :3] = 0
    episode.fill_(1)
    if worlds > 1:
        episode[1:] = 0.0101
    finish()
    refresh()
    expected = np.zeros(worlds, np.int32)
    expected[0] = 1
    np.testing.assert_array_equal(b.storage["count"][:, 1].cpu(), expected)
    # Reset one known valid live record, then replay exactly 44 endpoint decays.
    t["control"][:, 1] = 1
    b.storage["count"][:, 1] = 1
    t["rows"][:, 0] = 0
    t["previous"][:, 0] = 0
    t["free_count"].fill_(15)
    episode.fill_(1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        finish()
    episode.fill_(1)
    for _ in range(43):
        graph.replay()
    refresh()
    np.testing.assert_array_equal(b.storage["count"][:, 1].cpu(), 1)
    graph.replay()
    np.testing.assert_allclose(episode.cpu(), 0.9**44, rtol=3e-6)
    Q[:, point, 2] = 0.0004
    refresh()
    np.testing.assert_array_equal(episode.cpu(), 1)
    np.testing.assert_allclose(state[:, 0, 3].cpu(), 198)
    Q[:, point, 2] = 0.003
    state[:, 0, :3] = 0
    episode.fill_(1)
    for _ in range(44):
        graph.replay()
    refresh()
    np.testing.assert_array_equal(b.storage["count"][:, 1].cpu(), 0)
    np.testing.assert_array_equal(t["free_count"].cpu(), 16)
    np.testing.assert_array_equal(b.storage["count"][:, 2].cpu(), 0)
    return dict(
        worlds=worlds,
        retirement_decays=44,
        warmstart=True,
        force_and_gap_renewal=True,
        graph=True,
    )


def check_schur():
    """Independent scalar PDAL elimination and AVBD Coulomb-cone oracles."""
    W, n, cap, ni = 8, 4, 16, 64
    rng = np.random.default_rng(934)

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(a, device="cuda", dtype=dtype).contiguous()

    I = gpu(np.zeros((W, ni)), torch.int32)
    q = gpu(np.zeros((W, 3 * n)))
    data = gpu(np.zeros((W, 16, cap)))
    response = torch.zeros((W, 5, cap), device="cuda")
    mask = gpu(np.ones((1, cap, W)), torch.uint32)
    rows = gpu(np.tile(np.arange(cap), (W, 1)), torch.int32)
    ids = gpu(np.tile(np.arange(4)[None, :, None], (W, 1, cap)), torch.int32)
    weights = gpu(np.tile(np.array([1.0, -1.0, 0.0, 0.0])[None, :, None], (W, 1, cap)))
    state = torch.zeros((W, cap, 8), device="cuda")
    count = gpu(np.tile([0, cap, 0], (W, 1)), torch.int32)
    normal = rng.normal(size=(W, 3, cap))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    kn = rng.uniform(500, 2000, (W, cap))
    lam = rng.uniform(0.01, 1, (W, cap))
    depth = rng.uniform(0.001, 0.003, (W, cap))
    depth[:, ::2] = -0.004
    gamma = rng.uniform(0.011, 1, (W, cap))
    state[:, :, 7] = gpu(gamma)
    episode = state[:, :, 7]
    data[:, 3:6] = gpu(normal)
    normal32 = normal.astype(np.float32)
    nn = normal32[:, :, None, :] * normal32[:, None, :, :]
    data[:, 6:12] = gpu(nn[:, np.triu_indices(3)[0], np.triu_indices(3)[1]])
    data[:, 15] = gpu(depth)
    state[:, :, :3] = gpu(normal * lam[:, None]).transpose(1, 2)
    state[:, :, 4:7] = gpu(normal).transpose(1, 2)
    state[:, :, 3] = gpu(kn)
    I[:, Field.contact_count] = cap
    pose = torch.zeros((W, 1, 7), device="cuda")
    inputs = torch.empty((W, cap, 20), device="cuda")
    kernel = bind(
        load_kernel("contact.contact_slots.slot_response_program", 128, False),
        scalars=(max(max(1, (n + 127) // 128), min((cap + 127) // 128, 128)),),
    )

    def run():
        kernel(
            I,
            q,
            data,
            response,
            mask,
            0,
            rows,
            ids,
            state,
            weights,
            count,
            pose,
            inputs,
        )
        out = response.cpu().numpy()
        published = inputs.cpu().numpy()
        np.testing.assert_array_equal(
            published[:, :, :4].view(np.int32), ids.cpu().numpy().transpose(0, 2, 1)
        )
        np.testing.assert_array_equal(
            published[:, :, 4:8], weights.cpu().numpy().transpose(0, 2, 1)
        )
        np.testing.assert_array_equal(
            published[:, :, 8:11], out[:, :3].transpose(0, 2, 1)
        )
        k = out[:, 4:5].astype(np.float64) * data[:, 6:12].cpu().numpy().astype(
            np.float64
        )
        k[:, [0, 3, 5]] += out[:, 3:4].astype(np.float64)
        np.testing.assert_array_equal(
            published[:, :, 11:17], k.astype(np.float32).transpose(0, 2, 1)
        )
        return out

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
            H_primal = g * k * (1 - d) * np.outer(N, N)
            H = H_primal + np.outer(cross, cross) / D
            dual_rhs = -g * (P - L) / k
            force = g * d * L * N + cross * (dual_rhs / D)
            actual = out[w, 3, c] * np.eye(3) + out[w, 4, c] * np.outer(N, N)
            np.testing.assert_allclose(actual, H, rtol=2e-6, atol=2e-4)
            np.testing.assert_allclose(out[w, :3, c], force, rtol=1e-5, atol=3e-6)
    # Changing gamma scales force AND operator, leaving dual storage immutable.
    episode.mul_(0.5)
    before = state.clone()
    half = run()
    np.testing.assert_array_equal(half, out * 0.5)
    assert torch.equal(before, state)
    # Retained but unloaded rows exert no tensile or friction force.
    assert np.count_nonzero(out[:, :3, ::2]) == 0
    # Positive friction keeps the existing isotropic loaded approximation,
    # and projection stays in the Coulomb cone after common episode scaling.
    data[:, 12] = 0.5
    state[:, :, 0] += 0.3
    out = run()
    N = data[:, 3:6].cpu().numpy()
    L = state[:, :, :3].transpose(1, 2).cpu().numpy()
    oldn = np.sum(N * L, axis=1)
    fn = np.maximum(0, oldn + state[:, :, 3].cpu().numpy() * depth)
    tangent = L - N * oldn[:, None]
    tangent *= np.minimum(
        1, 0.5 * fn / np.maximum(np.linalg.norm(tangent, axis=1), 1e-30)
    )[:, None]
    expected = (N * fn[:, None] + tangent) * episode.cpu().numpy()[:, None]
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
