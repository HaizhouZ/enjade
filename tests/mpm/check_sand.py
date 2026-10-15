"""Granular material: yield cone, objectivity, dissipation and volume identity."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind

import numpy as np
from vertex_lab.common import runtime as gpu
from scipy.spatial.transform import Rotation
from vertex_lab.model.mpm_lite import MPMSand


def main():
    m = MPMSand()
    _, parameters = m.device_values(1.0)
    mu, lam, alpha = parameters.numpy()[:3]
    base = np.array(
        [
            np.eye(3),
            0.98 * np.eye(3),
            1.02 * np.eye(3),
            np.diag([1.2, 0.9, 0.8]),
            [[0.98, 0.4, 0], [0, 0.98, 0], [0, 0, 0.98]],
            np.diag([0.995, 0.99, 0.99]),
        ],
        np.float32,
    )
    r = Rotation.from_rotvec([0.4, -0.3, 0.2]).as_matrix().astype(np.float32)
    x = np.concatenate([base, r @ base])
    f = gpu.tensor(x.reshape(-1, 9), device="cuda")
    jp = gpu.ones(len(x), device="cuda")
    status = gpu.zeros(1, device="cuda", dtype=gpu.int32)
    run = bind(load_kernel("model.mpm_kernels.relax_program"), scalars=(parameters,))
    run(f, jp, status)
    out = f.numpy().reshape(-1, 3, 3)
    assert status.item() == 0
    j = np.linalg.det(out)
    tau = mu * (out @ out.transpose(0, 2, 1) - np.eye(3)) + lam * np.log(j)[
        :, None, None
    ] * np.eye(3)
    tr = np.trace(tau, axis1=1, axis2=2)
    yield_f = (
        np.linalg.norm(tau - tr[:, None, None] / 3 * np.eye(3), axis=(1, 2))
        + alpha * tr
    )
    assert yield_f.max() < 0.03, yield_f

    def energy(a):
        log_j = np.log(np.linalg.det(a))
        return mu / 2 * ((a * a).sum((1, 2)) - 3) - mu * log_j + lam / 2 * log_j * log_j

    assert (energy(out) - energy(x)).max() < 0.02
    np.testing.assert_allclose(j * jp.numpy(), np.linalg.det(x), atol=2e-6)
    np.testing.assert_allclose(out[6:], r @ out[:6], atol=2e-6)
    np.testing.assert_allclose(out[:2], base[:2], atol=2e-6)
    expected_f, expected_jp = f.clone(), jp.clone()
    original = gpu.tensor(x.reshape(-1, 9), device="cuda")
    f.copy_(original)
    jp.fill_(1)
    graph = gpu.Graph()
    with graph.capture():
        run(f, jp, status)
    f.copy_(original)
    jp.fill_(1)
    graph.replay()
    np.testing.assert_allclose(f.numpy(), expected_f.numpy(), atol=2e-6, rtol=0)
    np.testing.assert_allclose(jp.numpy(), expected_jp.numpy(), atol=2e-6, rtol=0)
    print(
        "PASS yield, no-yield preservation, energy, objectivity, total volume",
        yield_f.max(),
    )


if __name__ == "__main__":
    main()
