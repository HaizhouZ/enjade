import mpm_scenes
import numpy as np
from rotation_types import rotation_matrix
from scipy.spatial.transform import Rotation

from enjade import Simulation, SimulationCfg
from enjade.api import _compile
from enjade.backend import runtime as gpu
from enjade.domains.mpm.particles import MPMAlgo, MPMSand, MPMSettings


def test_particle_and_embedding_mass():
    cfg = MPMSettings(nodes=8, spacing=0.1, boundary=1)
    sand = MPMSand(density=1250.0)
    volume = np.array([0.00025, 0.0005], dtype=np.float32)
    m = MPMAlgo([[0.3, 0.3, 0.3], [0.4, 0.4, 0.4]], volume, material=sand, settings=cfg)
    model = _compile.mesh([], mpm=m)
    np.testing.assert_allclose(m.mass.numpy(expected=np.float32), volume * sand.density)
    assert isinstance(model.data.particle_mass, gpu.Tensor)
    np.testing.assert_allclose(
        model.data.particle_mass.numpy(expected=np.float32),
        sand.density * cfg.spacing**3 / 8,
    )
    before = m.parameters.numpy(expected=np.float32)
    m.snapshot()
    np.testing.assert_array_equal(m.parameters.numpy(expected=np.float32), before)


def test_contact_loading():
    """Accepted displacement owns velocity; center gradients still own history."""
    dt, h, nn = 1 / 240, 0.1, 8
    old = np.array([[0.3, 0.3, 0.3]], np.float32)
    accepted = np.array([[0.301, 0.298, 0.303]], np.float32)
    gradient = np.diag([-1.0, 2.0, 3.0]).astype(np.float32)
    history = np.diag([0.9, 1.1, 1.05]).astype(np.float32)
    # A discarded center-velocity position would leave the domain. It must
    # neither replace the accepted position nor trip its domain check.
    cfg = MPMSettings(nodes=nn, spacing=h, dt=dt, boundary=1)
    m = MPMAlgo(old, 0.001, material=MPMSand(), settings=cfg)
    sim = Simulation(
        _compile.mesh([], mpm=m), cfg=SimulationCfg(dt=dt, sweeps=cfg.sweeps)
    )
    m = sim.mpm
    assert m is not None
    assembly = mpm_scenes.grid_assembly(sim)
    for stage in assembly.transfer_in:
        stage()
    cells = m.centers.numpy(expected=np.float32)
    cells[:, 2:14] = np.r_[1000, -1000, 500, gradient.ravel()]
    m.centers.copy_(cells)
    x, v, f, g, status = m.x, m.v, m.F, m.G, m.status
    f.copy_(history.reshape(1, 9))
    target = sim.world.position_data[m.nodes : m.nodes + 1]
    target.copy_(accepted)
    run = assembly.transfer_out[2]
    run()
    assert status.item() == 0
    np.testing.assert_array_equal(x.numpy(expected=np.float32), accepted)
    np.testing.assert_allclose(
        v.numpy(expected=np.float32) * dt, accepted - old, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        g.numpy(expected=np.float32).reshape(3, 3), gradient, atol=1e-6
    )
    expected = (np.eye(3) + dt * gradient) @ history
    np.testing.assert_allclose(
        f.numpy(expected=np.float32).reshape(3, 3), expected, atol=2e-6
    )
    x.copy_(old)
    f.copy_(history.reshape(1, 9))
    target.copy_(np.array([[0.3, 0.3, 0.049]], np.float32))
    run()
    assert status.numpy(expected=np.int32).item() & 2, (
        "Accepted position must retain the domain gate"
    )


def test_sand():
    m = MPMSand()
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
    r = rotation_matrix(Rotation, [0.4, -0.3, 0.2]).astype(np.float32)
    x = np.concatenate([base, r @ base])
    sim = MPMAlgo(
        np.tile([0.3, 0.3, 0.3], (len(x), 1)),
        np.full(len(x), 0.001),
        material=m,
        settings=MPMSettings(nodes=8, spacing=0.1),
    )
    mu, lam, alpha = sim.parameters.numpy(expected=np.float32)[:3]
    f, jp, status = sim.F, sim.plastic_volume, sim.status
    f.copy_(x.reshape(-1, 9))
    assert sim.bulk is not None
    (run,) = sim.bulk.bind(sim.budget, prepare=False)
    run()
    out = f.numpy(expected=np.float32).reshape(-1, 3, 3)
    assert status.item() == 0
    j = np.linalg.det(out)
    pressure = j * ((mu + lam) * (j - 1) - mu)
    tau = mu * (out @ out.transpose(0, 2, 1)) + pressure[:, None, None] * np.eye(3)
    tr = np.trace(tau, axis1=1, axis2=2)
    deviator = tau - tr[:, None, None] / 3 * np.eye(3)
    yield_f = np.sqrt(np.sum(deviator**2, axis=(1, 2))) + alpha * tr
    assert yield_f.max() < 0.03, yield_f

    def energy(a: np.ndarray):
        delta = np.linalg.det(a) - 1
        return (
            mu / 2 * ((a * a).sum((1, 2)) - 3) - mu * delta + (mu + lam) / 2 * delta**2
        )

    assert (energy(out) - energy(x)).max() < 0.02
    np.testing.assert_allclose(
        j * jp.numpy(expected=np.float32), np.linalg.det(x), atol=2e-6
    )
    np.testing.assert_allclose(out[6:], r @ out[:6], atol=2e-6)
    np.testing.assert_allclose(out[:2], base[:2], atol=2e-6)
    expected_f, expected_jp = f.clone(), jp.clone()
    original = gpu.tensor(x.reshape(-1, 9), device="cuda")
    f.copy_(original)
    jp.fill_(1)
    graph = gpu.Graph()
    graph.capture(run)
    f.copy_(original)
    jp.fill_(1)
    graph.replay()
    np.testing.assert_allclose(
        f.numpy(expected=np.float32),
        expected_f.numpy(expected=np.float32),
        atol=2e-6,
        rtol=0,
    )
    np.testing.assert_allclose(
        jp.numpy(expected=np.float32),
        expected_jp.numpy(expected=np.float32),
        atol=2e-6,
        rtol=0,
    )
