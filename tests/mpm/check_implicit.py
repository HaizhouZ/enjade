"""Independent transfer, stress inversion and variational checks for MPM Lite."""

# ruff: noqa: E402, E741
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import torch
from vertex_lab.model.mpm_lite import MPMLite, MPMSettings


def energy(s):
    cfg = s.settings
    nn = cfg.nodes
    nc = nn - 1
    h = cfg.spacing
    dt = cfg.dt
    mass = s.grid_mass.cpu().numpy().astype(float)
    v = s.grid_v.cpu().numpy().astype(float)
    target = s.target.cpu().numpy().astype(float)
    C = s.centers.cpu().numpy().astype(float)
    S = s.stretch.cpu().numpy().astype(float).reshape(-1, 3, 3)
    indices = np.indices((nc, nc, nc)).reshape(3, -1).T
    L = np.broadcast_to(np.eye(3), (nc**3, 3, 3)).copy()
    for bits in np.ndindex(2, 2, 2):
        node = indices + bits
        ids = (node[:, 0] * nn + node[:, 1]) * nn + node[:, 2]
        g = (2 * np.array(bits) - 1) / (4 * h)
        L += dt * v[ids, :, None] * g[None, None, :]
    F = L @ S
    J = np.linalg.det(F)
    assert (J[C[:, 1] > 0] > 0).all()
    mu, lam = s.material.lame
    logJ = np.log(J)
    psi = mu / 2 * ((F * F).sum((1, 2)) - 3) - mu * logJ + lam / 2 * logJ**2
    return 0.5 * np.sum(mass[:, None] * (v - target) ** 2) + np.dot(C[:, 1], psi)


def derivatives():
    rng = np.random.default_rng(42)
    mu, lam = 8e3, 8e3
    dt = 0.002
    volume = 0.001
    F = np.eye(3) + rng.normal(size=(3, 3)) * 0.1
    b = rng.normal(size=3)

    def objective(d):
        f = (
            torch.tensor(F, dtype=torch.float64)
            + dt * d[:, None] * torch.tensor(b, dtype=torch.float64)[None, :]
        )
        l = torch.logdet(f)
        return volume * (mu / 2 * ((f * f).sum() - 3) - mu * l + lam / 2 * l * l)

    zero = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.functional.jacobian(objective, zero).numpy()
    H = torch.autograd.functional.hessian(objective, zero).numpy()
    logJ = np.log(np.linalg.det(F))
    a = np.linalg.solve(F.T, b)
    exact_grad = dt * volume * (mu * F @ b + (lam * logJ - mu) * a)
    exact_H = (
        dt
        * dt
        * volume
        * (mu * np.dot(b, b) * np.eye(3) + (mu + lam * (1 - logJ)) * np.outer(a, a))
    )
    np.testing.assert_allclose(gradient, exact_grad, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(H, exact_H, rtol=1e-11, atol=1e-11)
    direction = rng.normal(size=3)
    alpha = 0.7
    step = alpha * direction
    l = np.log(1 + dt * np.dot(step, a))
    delta = volume * (
        mu * dt * np.dot(step, F @ b)
        + 0.5 * mu * dt * dt * np.dot(step, step) * np.dot(b, b)
        + (lam * logJ - mu) * l
        + 0.5 * lam * l * l
    )
    actual = float((objective(torch.tensor(step)) - objective(zero)).detach())
    np.testing.assert_allclose(delta, actual, rtol=1e-10, atol=1e-11)
    print(
        "PASS gradient, exact local Hessian and line-search energy vs CPU autograd/direct energy"
    )


def main():
    derivatives()
    rng = np.random.default_rng(8)
    x = rng.uniform(0.32, 0.68, (96, 3)).astype(np.float32)
    A = np.array([[0.1, 0.2, 0], [-0.2, 0.1, 0.05], [0, 0, -0.1]], np.float32)
    shift = np.array([0.2, -0.1, 0.3], np.float32)
    volumes = rng.uniform(0.0001, 0.0003, len(x)).astype(np.float32)
    s = MPMLite(
        x,
        volumes,
        x @ A.T + shift,
        settings=MPMSettings(nodes=12, spacing=0.1, dt=0.001, sweeps=4, boundary=1),
    )
    F = np.eye(3)[None] + rng.normal(0, 0.025, (len(x), 3, 3))
    s.F.copy_(torch.tensor(F.reshape(-1, 9), dtype=torch.float32, device="cuda"))
    s.G.copy_(
        torch.tensor(
            np.broadcast_to(A, (len(x), 3, 3)).reshape(-1, 9).copy(), device="cuda"
        )
    )
    s.unload_grid()
    C = s.centers.cpu().numpy()
    S = s.stretch.cpu().numpy().reshape(-1, 3, 3)
    mu, lam = s.material.lame
    tau = mu * (F @ F.transpose(0, 2, 1) - np.eye(3)) + lam * np.log(np.linalg.det(F))[
        :, None, None
    ] * np.eye(3)
    np.testing.assert_allclose(
        C[:, 0].sum(), np.sum(volumes) * s.material.density, rtol=2e-6
    )
    np.testing.assert_allclose(C[:, 1].sum(), volumes.sum(), rtol=2e-6)
    np.testing.assert_allclose(
        C[:, 14:].sum(0).reshape(3, 3),
        (volumes[:, None, None] * tau).sum(0),
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        (C[:, 0, None] * C[:, 2:5]).sum(0),
        ((volumes * s.material.density)[:, None] * (x @ A.T + shift)).sum(0),
        rtol=2e-6,
        atol=2e-6,
    )
    active = C[:, 1] > 0
    reconstructed = mu * (
        S[active] @ S[active].transpose(0, 2, 1) - np.eye(3)
    ) + lam * np.log(np.linalg.det(S[active]))[:, None, None] * np.eye(3)
    expected = C[active, 14:].reshape(-1, 3, 3) / C[active, 1, None, None]
    np.testing.assert_allclose(reconstructed, expected, rtol=2e-4, atol=0.03)
    assert (np.linalg.eigvalsh(S[active]) > 0).all()
    coords = np.indices((12, 12, 12)).reshape(3, -1).T * 0.1
    mass = s.grid_mass.cpu().numpy()
    target = s.target.cpu().numpy()
    np.testing.assert_allclose(mass.sum(), s.mass.sum().item(), rtol=2e-6)
    np.testing.assert_allclose(
        target[mass > 0],
        (coords @ A.T + shift + s.settings.dt * np.array(s.settings.gravity))[mass > 0],
        rtol=1e-5,
        atol=1e-6,
    )
    values = [energy(s)]
    for _ in range(5):
        s.integrate_sweep()
        values.append(energy(s))
    assert np.all(np.diff(values) <= 1e-6), values
    assert values[-1] < values[0] - 1e-6, values
    print(
        "PASS extensive mass/volume/stress conservation; affine transfer; SPD stress reconstruction"
    )
    print("Grid objective by VBD sweep:", values)
    initial = [t.clone() for t in (s.x, s.v, s.F, s.G, s.status)]
    s.step(3)
    eager = s.snapshot()
    for t, b in zip((s.x, s.v, s.F, s.G, s.status), initial):
        t.copy_(b)
    s.enable_graph()
    for t, b in zip((s.x, s.v, s.F, s.G, s.status), initial):
        np.testing.assert_array_equal(t.cpu().numpy(), b.cpu().numpy())
    s.step(3)
    captured = s.snapshot()
    for key in ("x", "v", "F"):
        np.testing.assert_allclose(captured[key], eager[key], rtol=2e-4, atol=2e-5)
    assert np.linalg.det(captured["F"]).min() > 0
    s.F[0, :3] *= -1
    try:
        s.step()
    except RuntimeError:
        pass
    else:
        raise AssertionError("An inverted particle must latch a failure")
    print(
        "PASS graph capture restores particle state; eager/captured match within atomic-roundoff tolerance"
    )


if __name__ == "__main__":
    main()
