# ruff: noqa: E402, E741
"""GPU endpoint checks for analytic-plane DAT, independent of contact forces."""

import sys

sys.path.insert(0, "src")
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field
import numpy as np
from vertex_lab.common import runtime as rt


def check(worlds, bodies, planes, factory=None):
    if factory is None:

        def factory(worlds, n, ni, nf, layout, mode, tile=128, planes=0):
            return bind(
                load_kernel("solver.dual_state.dual_state_program", mode, tile),
                scalars=(planes,),
            )

    n, soft_n = 8, 6 if bodies else 8
    layout = {
        value: 0
        for name, value in vars(Field).items()
        if not name.startswith("_") and isinstance(value, int)
    }
    layout.update(
        {
            Field.reference: 0,
            Field.dat_gamma: 3 * n,
            Field.body_count: bodies,
            Field.soft_vertex_count: soft_n,
        }
    )
    layout = tuple(layout.get(i, 0) for i in range(max(layout) + 1))
    nf, ni = 3 * n + 1, len(layout)
    rng = np.random.default_rng(713)
    q = rng.uniform(0.01, 0.3, (worlds, n, 3)).astype("float32")
    q[:, 0, 2] = 0
    q[:, 1, 2] = 1e-9
    d = rng.uniform(-1, 1, q.shape).astype("float32")
    d[:, 0, 2] = -1
    d[:, 1, 2] = -1
    q[:, 2, 2] = 0
    d[:, 2, 2] = 1  # Motion away from a boundary stays unrestricted.
    mesh = rng.uniform(0.1, 1, (worlds, n)).astype("float32")
    table = np.zeros((worlds, max(1, planes), 22), dtype="float32")
    if planes:
        table[:, 0, 2] = 1
    if planes > 1:
        table[:, 1, :3] = np.array([1, 1, 1]) / np.sqrt(3)
        table[:, 1, 7] = 0.005
    f = np.zeros((worlds, nf), dtype="float32")
    f[:, : 3 * n] = q.reshape(worlds, -1)
    f[:, 3 * n] = 0.9
    gamma = float(f[0, 3 * n])
    alpha = mesh.astype(float).copy()
    for w in range(worlds):
        for v in range(soft_n):
            for p in range(planes):
                normal = table[w, p, :3].astype(float)
                budget = float(normal @ q[w, v] - table[w, p, 7])
                closing = float(-normal @ d[w, v])
                fraction = 1.0
                if budget < 0:
                    fraction = 0.0
                elif closing > budget:
                    root = budget / closing
                    fraction = max(0.0, min(1.0, gamma * root, root - 0.001))
                alpha[w, v] = min(alpha[w, v], fraction)
    expected = q.astype(float) + alpha[..., None] * d
    expected[:, soft_n:] = q[:, soft_n:]

    def gpu(x):
        return rt.tensor(x, device="cuda")

    I = gpu(np.zeros((worlds, ni), dtype="int32"))
    I[:, : len(layout)] = np.asarray(layout, dtype=np.int32)[None]
    F = gpu(f)
    Q = gpu(q)
    D = gpu(d)
    factors = gpu(mesh)
    q32 = rt.zeros((n, worlds, 4), device="cuda")
    trial = gpu(q + d)
    anchor = gpu(q)
    target = gpu(q)
    velocity = rt.zeros_like(Q)
    status = rt.zeros((worlds, 3), dtype=rt.int32, device="cuda")
    diagnostic = rt.zeros_like(status)
    kernel = factory(worlds, n, ni, nf, layout, "anchor_accept", planes=planes)
    kernel(
        I,
        F,
        Q,
        D,
        factors,
        q32,
        trial,
        anchor,
        target,
        velocity,
        status,
        diagnostic,
        gpu(table),
    )
    result = anchor.numpy()
    np.testing.assert_allclose(result, expected, atol=8e-8, rtol=2e-6)
    np.testing.assert_array_equal(trial.numpy(), q + d)
    np.testing.assert_array_equal(result[:, soft_n:], q[:, soft_n:])
    for p in range(planes):
        gaps = (
            np.einsum(
                "wvi,wi->wv",
                result[:, :soft_n].astype(float),
                table[:, p, :3].astype(float),
            )
            - table[:, p, 7, None]
        )
        assert gaps.min() >= -8e-8, gaps.min()
    assert not status.numpy().any()
    print(
        dict(
            worlds=worlds,
            bodies=bodies,
            planes=planes,
            max_error=float(abs(result - expected).max()),
        ),
        flush=True,
    )


if __name__ == "__main__":
    for config in [(1, 0, 0), (1, 0, 2), (8, 0, 2), (8, 1, 2)]:
        check(*config)
