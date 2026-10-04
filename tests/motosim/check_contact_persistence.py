# ruff: noqa: E402, E741
"""Production slot lifetime at an isolated VT, including graph replay and worlds."""

import sys
import json
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np
import torch
from vertex_lab.fields import Field
from vertex_lab.tile_contact_slots import make_slot_stage, make_slot_response
from vertex_lab.tile_contact_persistence import make_persistent_geometry


def check(worlds):
    n, cap = 4, 16
    layout = [0] * 55
    ni = 55
    for field, length in ((Field.dat_mask, n), (Field.particle_colors, n)):
        layout[field], ni = ni, ni + length
    nf = 0
    for field, length in (
        (Field.old_q, 3 * n),
        (Field.reference, 3 * n),
        (Field.dt, 1),
        (Field.length_scale, 1),
    ):
        layout[field], nf = nf, nf + length
    layout = tuple(layout)

    def zeros(shape, dtype=torch.float32):
        return torch.zeros(shape, dtype=dtype, device="cuda")

    def ints(shape):
        return zeros(shape, torch.int32)

    I, F = ints((worlds, ni)), zeros((worlds, nf))
    I[:, :55] = torch.tensor(layout, device="cuda")
    F[:, layout[Field.dt]] = 0.01
    F[:, layout[Field.length_scale]] = 1
    Q = torch.tensor(
        [[[0.25, 0.25, 0.003], [0, 0, 0], [1, 0, 0], [0, 1, 0]]], device="cuda"
    ).repeat(worlds, 1, 1)
    F[:, layout[Field.old_q] : layout[Field.old_q] + 12] = Q.flatten(1)
    counts, keys, settings = (
        ints((worlds, 3)),
        ints((worlds, cap, 3)),
        zeros((worlds, 14)),
    )
    settings[:, :2] = 0.0005
    settings[:, 2] = 0.5
    settings[:, 4] = 0.95
    settings[:, 6] = 0.99
    settings[:, 7] = 100
    sk, ids, weights, data, state = (
        ints((worlds, 3, cap)),
        ints((worlds, 4, cap)),
        zeros((worlds, 4, cap)),
        zeros((worlds, 16, cap)),
        zeros((worlds, 4, cap)),
    )
    ids[:, :, 0] = torch.tensor([1, 2, 3, 0], device="cuda")
    weights[:, :, 0] = torch.tensor([-0.5, -0.25, -0.25, 1], device="cuda")
    data[:, 5, 0] = 1
    state[:, 3, 0] = 200
    seen, free, free_count, previous = (
        ints((worlds, cap)),
        ints((worlds, cap)),
        ints((worlds,)),
        ints((worlds, cap)),
    )
    free_count.fill_(cap - 1)
    control, rows, births, table = (
        ints((worlds, 4)),
        ints((worlds, cap)),
        ints((worlds, cap)),
        ints((worlds, 2 * cap)),
    )
    control[:, 1] = 1
    table.fill_(cap)
    table[:, 0] = 0  # hash(0, 0, 0) = 0
    mask, degrees = zeros((1, cap, worlds), torch.uint32), ints((worlds, n + 1))
    mask[:, 0] = 1
    episode = zeros((worlds, cap))
    episode[:, 0] = 1
    args = [
        I,
        F,
        Q,
        zeros(Q.shape),
        zeros((worlds, n)),
        counts,
        keys,
        settings,
        sk,
        ids,
        weights,
        data,
        state,
        seen,
        free,
        free_count,
        previous,
        control,
        rows,
        births,
        table,
        mask,
        degrees,
        ints((worlds, n)),
        zeros((1, n, 6, worlds)),
        zeros((1, 4 * cap, 2, worlds)),
        ints((worlds, 4 * cap)),
        ints((worlds, n + 1)),
        episode,
    ]
    stages = {
        mode: make_slot_stage(worlds, n, ni, nf, cap, 1, layout, mode)
        for mode in ("clear", "retire", "finish")
    }
    retain = make_persistent_geometry(worlds, n, ni, nf, cap, 1, layout)
    retain_args = [
        I,
        F,
        Q,
        counts,
        keys,
        settings,
        sk,
        ids,
        weights,
        data,
        state,
        seen,
        control,
        rows,
        births,
        table,
        mask,
        degrees,
        previous,
        episode,
        zeros((worlds, 1, 10)),
        args[-2],
        ints((worlds, 1, 4)),
    ]

    def refresh(first=0):
        counts.zero_()
        stages["clear"](*args, first, 0)
        retain(*retain_args, first)
        stages["retire"](*args, first, 0)

    def finish():
        stages["finish"](*args, 0, 0)

    refresh(1)  # Out of detection range, yet still assembled and warmstarted.
    np.testing.assert_array_equal(counts[:, 1].cpu(), 1)
    np.testing.assert_allclose(state[:, 3, 0].cpu(), 198)
    np.testing.assert_array_equal(degrees[:, 1:].cpu(), 1)
    refresh(0)
    np.testing.assert_allclose(state[:, 3, 0].cpu(), 198)
    # A zero-force retained record has normal curvature but no force/tangent.
    response = zeros((worlds, 5, cap))
    make_slot_response(n, worlds, ni, cap, 1, bodies=1)(
        I,
        Q.flatten(1),
        data,
        response,
        mask,
        0,
        rows,
        ids,
        state,
        weights,
        counts,
        episode,
    )
    np.testing.assert_array_equal(response[:, :4, 0].cpu(), 0)
    np.testing.assert_allclose(response[:, 4, 0].cpu(), 198)
    # Force or trial closure renews the episode, independently of anchor detection.
    episode[:, 0] = 0.02
    state[:, 2, 0] = 1
    finish()
    np.testing.assert_array_equal(episode[:, 0].cpu(), 1)
    episode[:, 0] = 0.02
    state[:, :3, 0] = 0
    Q[:, 0, 2] = 0.0004
    finish()
    np.testing.assert_array_equal(episode[:, 0].cpu(), 1)
    Q[:, 0, 2] = 0.003
    state[:, :3, 0] = 0
    # Distinct worlds: world 0 has a full lease, others expire on next decay.
    if worlds > 1:
        episode[1:, 0] = 0.0101
    finish()
    refresh()
    expected = np.zeros(worlds, np.int32)
    expected[0] = 1
    np.testing.assert_array_equal(counts[:, 1].cpu(), expected)
    # Restore the compact fixture for exact 44-decay test in CUDA Graph.
    control[:, 1] = 1
    counts[:, 1] = 1
    free_count.fill_(cap - 1)
    episode[:, 0] = 1
    finish()  # Compile all stages before graph capture.
    episode[:, 0] = 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        finish()
    episode[:, 0] = 1
    for _ in range(43):
        graph.replay()
    refresh()
    np.testing.assert_array_equal(counts[:, 1].cpu(), 1)
    graph.replay()
    np.testing.assert_allclose(episode[:, 0].cpu(), 0.9**44, rtol=3e-6)
    # An expired but newly detected identity renews without resetting k.
    Q[:, 0, 2] = 0.0004
    refresh()
    np.testing.assert_array_equal(episode[:, 0].cpu(), 1)
    np.testing.assert_allclose(state[:, 3, 0].cpu(), 198)
    Q[:, 0, 2] = 0.003
    state[:, :3, 0] = 0
    episode[:, 0] = 1
    for _ in range(44):
        graph.replay()
    refresh()
    np.testing.assert_array_equal(counts[:, 1].cpu(), 0)
    np.testing.assert_array_equal(free_count.cpu(), cap)
    np.testing.assert_array_equal(counts[:, 2].cpu(), 0)
    return dict(
        worlds=worlds,
        retirement_decays=44,
        warmstart=True,
        zero_force_retained_normal_curvature=True,
        force_and_gap_renewal=True,
        graph=True,
    )


def check_schur():
    """Independent scalar PDAL elimination and AVBD Coulomb-cone oracles."""
    W, n, cap, ni = 8, 4, 16, 55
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
    state = torch.zeros((W, 4, cap), device="cuda")
    count = gpu(np.tile([0, cap, 0], (W, 1)), torch.int32)
    normal = rng.normal(size=(W, 3, cap))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    kn = rng.uniform(500, 2000, (W, cap))
    lam = rng.uniform(0.01, 1, (W, cap))
    depth = rng.uniform(0.001, 0.003, (W, cap))
    depth[:, ::2] = -0.004
    gamma = rng.uniform(0.011, 1, (W, cap))
    episode = gpu(gamma)
    data[:, 3:6] = gpu(normal)
    data[:, 15] = gpu(depth)
    state[:, :3] = gpu(normal * lam[:, None])
    state[:, 3] = gpu(kn)
    kernel = make_slot_response(n, W, ni, cap, 1, bodies=1)

    def run():
        kernel(I, q, data, response, mask, 0, rows, ids, state, weights, count, episode)
        return response.cpu().numpy()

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
    before = state.clone()
    episode.mul_(0.5)
    half = run()
    np.testing.assert_array_equal(half, out * 0.5)
    assert torch.equal(before, state)
    # Retained but unloaded rows exert no tensile or friction force.
    assert np.count_nonzero(out[:, :3, ::2]) == 0
    # Positive friction keeps the existing isotropic loaded approximation,
    # and projection stays in the Coulomb cone after common episode scaling.
    data[:, 12] = 0.5
    state[:, 0] += 0.3
    out = run()
    N = data[:, 3:6].cpu().numpy()
    L = state[:, :3].cpu().numpy()
    oldn = np.sum(N * L, axis=1)
    fn = np.maximum(0, oldn + state[:, 3].cpu().numpy() * depth)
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
