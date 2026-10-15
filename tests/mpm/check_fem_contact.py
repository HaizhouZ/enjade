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

    nn, h = 8, 0.125
    nodes, cells = nn**3, (nn - 1) ** 3
    x = np.vstack(
        (
            rng.uniform(0.16, 0.51, (15, 3)),
            [0.25, 0.28125, 0.296875],
            [0.28125, 0.25, 0.296875],
            [0.28125, 0.296875, 0.25],
            [0.28125, 0.28125, 0.28125],
            [0.3125, 0.3125, 0.3125],
            [0.25, 0.25, 0.25],
        )
    ).astype(np.float32)
    count = len(x)
    ids = rt.empty((count, 4), device="cuda", dtype=rt.int32)
    weights = rt.empty((count, 4), device="cuda")
    status = rt.zeros(1, device="cuda", dtype=rt.int32)
    bind(load_kernel("model.mpm_fem.embedding_program"), scalars=(nn, h))(
        gpu(x), ids, weights, status
    )
    assert status.item() == 0
    ii, ww = ids.numpy(), weights.numpy()
    q = np.indices((nn, nn, nn)).reshape(3, -1).T * h
    np.testing.assert_allclose(ww.sum(1), 1, atol=2e-7)
    assert ii.shape == (count, 4)
    assert np.all(ww >= 0)
    # Independent nearest-face oracle, including deterministic axis/side ties.
    for point, corners, weights_ in zip(x, ii, ww):
        base = np.floor(point / h).astype(int)
        fraction = point / h - base
        axis = np.argmin(np.minimum(fraction, 1 - fraction))
        expected_ids, expected_weights = [], []
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            corner = base.copy()
            corner[axis] += int(fraction[axis] > 0.5)
            tangents = [k for k in range(3) if k != axis]
            corner[tangents] += [a, b]
            expected_ids.append(np.ravel_multi_index(corner, (nn, nn, nn)))
            expected_weights.append(
                np.prod(
                    [
                        fraction[k] if bit else 1 - fraction[k]
                        for k, bit in zip(tangents, (a, b))
                    ]
                )
            )
        np.testing.assert_array_equal(corners, expected_ids)
        np.testing.assert_allclose(weights_, expected_weights, atol=8e-7)
        face = q[corners]
        assert len(np.unique(corners)) == 4
        assert np.all(face[:, axis] == face[0, axis])
        projected = (face * weights_[:, None]).sum(0)
        np.testing.assert_allclose(projected[tangents], point[tangents], atol=1e-7)
        assert abs(projected[axis] - point[axis]) <= 0.5 * h + 1e-7
    # General affine motion is evaluated at the projected face location, while
    # the sample retains its original geometric offset.
    linear = rng.normal(size=(3, 3))
    translation = rng.normal(size=3)
    affine = gpu(q @ linear.T + translation)
    predicted = rt.zeros((count, 3), device="cuda")
    jit(embedding_apply_program)(False)(ids, weights, affine, predicted)
    projected = (q[ii] * ww[:, :, None]).sum(1)
    np.testing.assert_allclose(
        predicted.numpy(), projected @ linear.T + translation, atol=3e-7
    )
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
    print("PASS four coplanar corners, bilinear weights and adjoint virtual work")
    F = np.array([[0.75, 0.12, 0], [0, 1.2, 0.05], [0, 0, 0.95]])
    S = np.broadcast_to(np.eye(3), (cells, 3, 3)).copy()
    C = np.zeros((cells, 23))
    C[:, 1] = 0.001
    cache = rt.zeros((cells, 90), device="cuda")
    mu, lam = 8000.0, 8000.0
    bind(jit(hex_tangent_program)(), scalars=(nn, h, gpu([mu, lam, 0, 0])))(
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
