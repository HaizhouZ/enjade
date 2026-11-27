"""Spectral constitutive projection against independent dense symmetric EVD."""

import numpy as np
from scipy.spatial.transform import Rotation
from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import programs
from cuda.bindings import driver as cuda
from cutlass import cute


def main():
    nn, h = 8, 0.1
    cells = (nn - 1) ** 3
    grid = np.indices((nn, nn, nn)).reshape(3, -1).T * h
    q = gpu.empty((nn**3, 3))
    stretch = gpu.tensor(np.tile(np.eye(3).ravel(), (cells, 1)), dtype="float32")
    centers = gpu.zeros((cells, 23))
    centers[:, 1] = 0.001
    cache = gpu.empty((cells, 90))
    status = gpu.zeros(1, dtype="int32")
    parameters = gpu.empty(4)
    displacement = gpu.zeros_like(q)
    def evaluate():
        programs().model.mpm_solver.hex_tangent(
            cute.runtime.from_dlpack(parameters).mark_layout_dynamic(leading_dim=0),
            cute.runtime.from_dlpack(centers).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(q).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(displacement).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(stretch).mark_layout_dynamic(leading_dim=1),
            cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=0),
            cute.runtime.from_dlpack(cache).mark_layout_dynamic(leading_dim=1),
            nn, h, cuda.CUstream(gpu.current_stream().cuda_stream))
    rng = np.random.default_rng(904)
    strains = [np.eye(3), np.diag([0.01, 0.9, 2]), np.diag([1, 1, 1.001])]
    for _ in range(25):
        left, right = Rotation.random(2, random_state=rng).as_matrix()
        singular = np.exp(rng.uniform(-1.5, 1.2, 3))
        strains.append(left @ np.diag(singular) @ right.T)
    maximum = 0
    for mu, lam in ((8000, 8000), (0, 50000)):
        parameters.copy_(np.array([mu, lam, 0, 0], np.float32))
        for F in strains:
            q.copy_((grid @ F.T).astype(np.float32))
            evaluate()
            inverse = np.linalg.inv(F).T
            coefficient = mu - lam * np.log(np.linalg.det(F))
            piola = mu * F - coefficient * inverse
            H = np.empty((9, 9))
            for i, j, k, ell in np.ndindex(3, 3, 3, 3):
                H[3 * i + j, 3 * k + ell] = (
                    mu * (i == k) * (j == ell)
                    + lam * inverse[i, j] * inverse[k, ell]
                    + coefficient * inverse[i, ell] * inverse[k, j]
                )
            eigenvalues, eigenvectors = np.linalg.eigh(H)
            expected = (
                (eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T * 0.001
            )
            values = cache.numpy()
            actual = values[:, 9:].reshape(-1, 9, 9)
            relative = np.max(np.linalg.norm(actual - expected, axis=(1, 2))) / max(
                np.linalg.norm(expected), 1
            )
            maximum = max(maximum, relative)
            assert relative < 3e-4, (mu, F, relative)
            stress_error = np.max(
                np.linalg.norm(values[:, :9] - 0.001 * piola.ravel(), axis=1)
            )
            assert stress_error < 3e-4 * max(np.linalg.norm(piola) * 0.001, 1), (
                stress_error
            )
            assert np.linalg.eigvalsh(actual).min() > -3e-6 * max(
                np.linalg.norm(expected), 1
            )
    assert status.item() == 0
    print(
        "PASS 56 elastic/liquid PSD cases, rotations, repeated and anisotropic stretches; max relative error",
        maximum,
    )


if __name__ == "__main__":
    main()
