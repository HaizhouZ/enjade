"""Liquid constitutive invariance, resampling, and volume-only history oracles."""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
import numpy as np
from vertex_lab.common import runtime as gpu
from vertex_lab.model.mpm_lite import MPMLite, MPMLiquid, MPMSettings


def main():
    sim = MPMLite(
        [[0.3, 0.3, 0.3]],
        [0.001],
        material=MPMLiquid(),
        settings=MPMSettings(nodes=8, spacing=0.1, gravity=(0, 0, 0)),
    )
    F = np.array([[1, 0.7, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    sim.F.copy_(gpu.tensor(F.reshape(1, 9), device="cuda"))
    sim.unload_grid()
    np.testing.assert_allclose(sim.centers[:, 14:].cpu(), 0, atol=1e-8)
    J = 0.94
    sim.F.copy_(gpu.tensor((F * J ** (1 / 3)).reshape(1, 9), device="cuda"))
    sim.unload_grid()
    centers = sim.centers.numpy()
    live = centers[:, 1] > 0
    expected = sim.material.bulk_modulus * np.log(J) * np.eye(3)
    actual = centers[live, 14:].reshape(-1, 3, 3) / centers[live, 1, None, None]
    np.testing.assert_allclose(
        actual, np.broadcast_to(expected, actual.shape), rtol=3e-5, atol=0.001
    )
    stretch = sim.stretch.numpy().reshape(-1, 3, 3)[live]
    np.testing.assert_allclose(
        stretch, np.broadcast_to(J ** (1 / 3) * np.eye(3), stretch.shape), atol=2e-6
    )
    sim.loaded.zero_()
    sim.load(sim.x, sim.v, sim.F, sim.G, sim.loaded, sim.status)
    sim.check()
    np.testing.assert_allclose(
        sim.F.numpy().reshape(3, 3), J ** (1 / 3) * np.eye(3), atol=2e-6
    )
    print(
        "PASS liquid: isochoric shear has zero stress; compressed pressure and cell reconstruction agree; load removes shear while preserving volume"
    )


def check_step_bound():

    nn, h = 8, 0.1
    n, cells = nn**3, (nn - 1) ** 3
    grid = np.indices((nn, nn, nn)).reshape(3, -1).T * h
    F = np.array([[0.9, 0.2, 0], [0, 1.1, 0.1], [0, 0, 0.95]])
    delta = np.diag([-2.0, 0.2, -0.3])
    q = gpu.tensor(grid @ F.T, device="cuda", dtype=gpu.float32)
    d = gpu.tensor(grid @ delta.T, device="cuda", dtype=gpu.float32)
    c = gpu.zeros((cells, 23), device="cuda")
    c[:, 1] = 0.001
    alpha = gpu.ones(1, device="cuda")
    bind(load_kernel("model.mpm_fem.hex_step_bound_program"), scalars=(nn, h))(
        q, d, c, alpha
    )
    expected = min(1.0, 0.9 / np.linalg.norm(np.linalg.solve(F, delta)))
    np.testing.assert_allclose(alpha.item(), expected, rtol=2e-5)
    for t in np.linspace(0, 1, 100):
        assert np.linalg.det(F + t * alpha.item() * delta) > 0
    joint = gpu.ones((n, 3, 1), device="cuda")
    before = d.clone()
    load_kernel("model.mpm_fem.scale_step_program")(d, joint, alpha)
    np.testing.assert_allclose(d.cpu(), before.numpy() * alpha.item(), atol=1e-7)
    np.testing.assert_allclose(joint.cpu(), alpha.item(), atol=1e-7)
    print(
        "PASS determinant-domain bound vs independent inverse/Frobenius oracle; joint correction scaling"
    )


if __name__ == "__main__":
    main()
    check_step_bound()
