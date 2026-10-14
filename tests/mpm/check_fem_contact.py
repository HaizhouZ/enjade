"""Oracles for condensed MPM hexahedral and contact-surface operators."""

# ruff: noqa: E402, E741
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.aot.backend import jit
from vertex_lab.model.mpm_fem import embedding_apply_program, hex_tangent_program
from vertex_lab.common.launch import bind
import numpy as np
from vertex_lab.common import runtime as rt


def main():
    rng = np.random.default_rng(52)

    def gpu(x):
        return rt.tensor(np.asarray(x), device="cuda", dtype=rt.float32)

    nn, h, count = 8, 0.1, 15
    nodes, cells = nn**3, (nn - 1) ** 3
    x = rng.uniform(0.16, 0.51, (count, 3))
    ids = rt.empty((count, 27), device="cuda", dtype=rt.int32)
    weights = rt.empty((count, 27), device="cuda")
    status = rt.zeros(1, device="cuda", dtype=rt.int32)
    bind(load_kernel("model.mpm_fem.embedding_program"), scalars=(nn, h))(
        gpu(x), ids, weights, status
    )
    assert status.item() == 0
    ii, ww = ids.numpy(), weights.numpy()
    q = np.indices((nn, nn, nn)).reshape(3, -1).T * h
    np.testing.assert_allclose(ww.sum(1), 1, atol=2e-7)
    np.testing.assert_allclose((q[ii] * ww[:, :, None]).sum(1), x, atol=1e-7)
    grid = gpu(rng.normal(size=(nodes, 3)))
    surface = rt.zeros((count, 3), device="cuda")
    jit(embedding_apply_program)(False)(ids, weights, grid, surface)
    force = gpu(rng.normal(size=(count, 3)))
    back = rt.zeros_like(grid)
    jit(embedding_apply_program)(True)(ids, weights, back, force)
    np.testing.assert_allclose(
        (grid.numpy() * back.numpy()).sum(),
        (surface.numpy() * force.numpy()).sum(),
        atol=2e-6,
    )
    print("PASS interpolation partition/affine reproduction and adjoint virtual work")
    F = np.array([[0.75, 0.12, 0], [0, 1.2, 0.05], [0, 0, 0.95]])
    S = np.broadcast_to(np.eye(3), (cells, 3, 3)).copy()
    C = np.zeros((cells, 23))
    C[:, 1] = 0.001
    cache = rt.zeros((cells, 90), device="cuda")
    mu, lam = 8000.0, 8000.0
    bind(jit(hex_tangent_program)(), scalars=(nn, h, mu, lam))(
        gpu(q @ F.T), gpu(S.reshape(-1, 9)), gpu(C), cache, status
    )
    assert status.item() == 0
    A = np.linalg.inv(F).T
    P = mu * F + (lam * np.log(np.linalg.det(F)) - mu) * A
    H = np.empty((9, 9))
    for i, j, k, l in np.ndindex(3, 3, 3, 3):
        H[3 * i + j, 3 * k + l] = (
            mu * (i == k) * (j == l)
            + lam * A[i, j] * A[k, l]
            + (mu - lam * np.log(np.linalg.det(F))) * A[i, l] * A[k, j]
        )
    ev, U = np.linalg.eigh(H)
    psd = (U * np.maximum(ev, 0)) @ U.T
    actual = cache.numpy()
    np.testing.assert_allclose(
        actual[:, :9],
        np.broadcast_to(0.001 * P.ravel(), (cells, 9)),
        rtol=2e-4,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        actual[:, 9:],
        np.broadcast_to(0.001 * psd.ravel(), (cells, 81)),
        rtol=2e-4,
        atol=8e-5,
    )
    assert np.linalg.eigvalsh(actual[:, 9:].reshape(-1, 9, 9)).min() > -1e-4
    print("PASS exact cell Piola stress and PSD constitutive tangent vs NumPy EVD")


if __name__ == "__main__":
    main()
