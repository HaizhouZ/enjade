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


def check_contact_loading():
    """Accepted displacement owns velocity; center gradients still own history."""
    dt, h, nn = 1 / 240, 0.1, 8
    old = np.array([[0.3, 0.3, 0.3]], np.float32)
    accepted = np.array([[0.301, 0.298, 0.303]], np.float32)
    gradient = np.diag([-1.0, 2.0, 3.0]).astype(np.float32)
    history = np.diag([0.9, 1.1, 1.05]).astype(np.float32)
    # A discarded center-velocity position would leave the domain. It must
    # neither replace the accepted position nor trip its domain check.
    centers = np.tile(
        np.r_[1000.0, -1000.0, 500.0, gradient.ravel()], ((nn - 1) ** 3, 1)
    )
    centers = gpu.tensor(centers, dtype=gpu.float32)
    for volume_only in (False, True):
        run = bind(
            load_kernel("model.mpm_kernels.load_program", volume_only, True),
            scalars=(nn - 1, h, dt),
        )
        x = gpu.tensor(old)
        v = gpu.zeros_like(x)
        f = gpu.tensor(history.reshape(1, 9))
        g = gpu.empty_like(f)
        status = gpu.zeros(1, dtype=gpu.int32)
        target = gpu.tensor(accepted)
        run(x, v, f, g, centers, status, target)
        assert status.item() == 0
        np.testing.assert_array_equal(x.numpy(), accepted)
        np.testing.assert_allclose(v.numpy() * dt, accepted - old, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(g.numpy().reshape(3, 3), gradient, atol=1e-6)
        expected = (np.eye(3) + dt * gradient) @ history
        if volume_only:
            expected = np.eye(3) * np.linalg.det(expected) ** (1 / 3)
        np.testing.assert_allclose(f.numpy().reshape(3, 3), expected, atol=2e-6)
        x.copy_(old)
        f.copy_(history.reshape(1, 9))
        target.copy_(np.array([[0.3, 0.3, 0.049]], np.float32))
        run(x, v, f, g, centers, status, target)
        assert status.item() & 2, "Accepted position must retain the domain gate"
    print(
        "PASS contact position/velocity consistency, unchanged history and accepted-domain checks"
    )


if __name__ == "__main__":
    main()
    check_step_bound()
    check_contact_loading()
