"""Independent mass, derivative and invariance oracles for FP32 affine algebra.

NumPy is used only for offline reference arithmetic, never for simulation.
"""

import json
from pathlib import Path

import numpy as np
import tilelang

from vertex_lab.aot.backend import _compile_flags, _pass_configs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.affine import energy_program


def reference(q, target, parameters, dt):
    mass, inertia, coefficient = (
        parameters[0],
        parameters[1:10].reshape(3, 3),
        parameters[10],
    )
    moment = 0.5 * np.trace(inertia) * np.eye(3) - inertia
    metric = np.zeros((4, 4))
    metric[0, 0], metric[1:, 1:] = mass, moment
    M = np.kron(metric, np.eye(3)) / dt**2
    A = q[3:].reshape(3, 3).T
    C = A.T @ A - np.eye(3)
    delta = q - target
    energy = 0.5 * delta @ M @ delta + coefficient * np.sum(C * C)
    gradient = M @ delta
    gradient[3:] += (4 * coefficient * A @ C).T.ravel()
    # Build GN from the nine residual Jacobians rather than copying kernel algebra.
    J = np.zeros((9, 12))
    for i in range(3):
        for j in range(3):
            for a in range(3):
                J[3 * i + j, 3 + 3 * i + a] += A[a, j]
                J[3 * i + j, 3 + 3 * j + a] += A[a, i]
    GN = M + 2 * coefficient * J.T @ J
    return energy, gradient, GN


def main():
    rng = np.random.default_rng(782)
    count = 65  # Both partial and full GPU blocks.
    q = rng.normal(size=(count, 12)).astype(np.float32) * 0.08
    target = q.copy()
    parameters = np.zeros((count, 11), np.float32)
    for b in range(count):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        q[b, 3:] += rotation.T.ravel()
        target[b, 3:] = rotation.T.ravel()
        L = rng.normal(size=(3, 3)) * 0.02
        moment = L @ L.T + np.eye(3) * 0.001
        parameters[b, 0] = 0.5 + rng.random()
        parameters[b, 1:10] = (np.trace(moment) * np.eye(3) - moment).ravel()
        parameters[b, 10] = 0.1 + 1e3 * rng.random()
    dt = np.float32(0.02)
    kernel = tilelang.compile(
        energy_program(),
        target={"kind": "cuda", "arch": "sm_89"},
        execution_backend="tvm_ffi",
        compile_flags=_compile_flags,
        pass_configs=_pass_configs | {"tl.disable_thread_storage_sync": True},
    )
    root = Path("build/abd-complete")
    root.mkdir(exist_ok=True, parents=True)
    kernel.export_library(str(root / "energy.so"))
    assert b".f64" not in (root / "energy.so").read_bytes()
    output = [
        gpu.empty((count,)),
        gpu.empty((count, 12)),
        gpu.empty((count, 12, 12)),
        gpu.empty((count, 12, 12)),
    ]
    kernel(
        gpu.tensor(q), gpu.tensor(target), gpu.tensor(parameters), *output, float(dt)
    )
    energy, gradient, hessian, positive = [a.numpy() for a in output]
    errors = np.zeros(4)
    smallest = np.inf
    for b in range(count):
        x, y, p = (
            q[b].astype(float),
            target[b].astype(float),
            parameters[b].astype(float),
        )
        E, g, GN = reference(x, y, p, float(dt))
        eps = 1e-5
        H = np.column_stack(
            [
                (
                    reference(x + eps * np.eye(12)[i], y, p, dt)[1]
                    - reference(x - eps * np.eye(12)[i], y, p, dt)[1]
                )
                / (2 * eps)
                for i in range(12)
            ]
        )
        for i, (actual, expected) in enumerate(
            zip((energy[b], gradient[b], hessian[b], positive[b]), (E, g, H, GN))
        ):
            error = np.max(np.abs(actual - expected)) / max(
                1.0, np.max(np.abs(expected))
            )
            errors[i] = max(errors[i], error)
            np.testing.assert_allclose(actual, expected, atol=0.003, rtol=3e-5)
        smallest = min(smallest, np.linalg.eigvalsh(positive[b])[0])
        # Physical mass check: affine kinetic energy is the integral of |v+Adot X|².
        S = 0.5 * np.trace(p[1:10].reshape(3, 3)) * np.eye(3) - p[1:10].reshape(3, 3)
        velocity = rng.normal(size=12)
        Adot = velocity[3:].reshape(3, 3).T
        metric = np.zeros((4, 4))
        metric[0, 0], metric[1:, 1:] = p[0], S
        np.testing.assert_allclose(
            velocity @ np.kron(metric, np.eye(3)) @ velocity,
            p[0] * np.dot(velocity[:3], velocity[:3]) + np.trace(Adot @ S @ Adot.T),
            atol=1e-12,
        )
    assert smallest > 0
    result = dict(
        cases=count,
        fp64_in_device=False,
        relative_errors=dict(
            zip(("energy", "gradient", "hessian", "gauss_newton"), errors.tolist())
        ),
        minimum_positive_eigenvalue=float(smallest),
    )
    (root / "algebra.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
