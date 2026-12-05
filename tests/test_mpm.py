import numpy as np
from cuda.bindings import driver as cuda
from cutlass import cute
from scipy.spatial.transform import Rotation

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.model.particles import MPMAlgo, MPMLiquid, MPMSand, MPMSettings


def _check_liquid():
    sim = MPMAlgo(
        [[0.3, 0.3, 0.3]],
        [0.001],
        material=MPMLiquid(),
        settings=MPMSettings(nodes=8, spacing=0.1, gravity=(0, 0, 0)),
    )
    F = np.array([[1, 0.7, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    sim.F.copy_(gpu.tensor(F.reshape(1, 9), device="cuda"))
    for call in sim.unload:
        call()
    np.testing.assert_allclose(sim.centers[:, 14:].cpu(), 0, atol=1e-8)
    J = 0.94
    sim.F.copy_(gpu.tensor((F * J ** (1 / 3)).reshape(1, 9), device="cuda"))
    for call in sim.unload:
        call()
    centers = sim.centers.numpy()
    live = centers[:, 1] > 0
    expected = sim.material.bulk_modulus * np.log(J) * np.eye(3)
    actual = centers[live, 14:].reshape(-1, 3, 3) / centers[live, 1, None, None]
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=3e-5, atol=0.001)
    stretch = sim.stretch.numpy().reshape(-1, 3, 3)[live]
    np.testing.assert_allclose(stretch, np.broadcast_to(J ** (1 / 3) * np.eye(3), stretch.shape), atol=2e-6)
    sim.loaded.zero_()
    sim.load()
    sim.check()
    np.testing.assert_allclose(sim.F.numpy().reshape(3, 3), J ** (1 / 3) * np.eye(3), atol=2e-6)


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
    programs().model.mpm_solver.hex_step_bound(
        cute.runtime.from_dlpack(c).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(q).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(d).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(alpha).mark_layout_dynamic(leading_dim=0),
        nn,
        h,
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    expected = min(1.0, 0.9 / np.linalg.norm(np.linalg.solve(F, delta)))
    np.testing.assert_allclose(alpha.item(), expected, rtol=2e-5)
    for t in np.linspace(0, 1, 100):
        assert np.linalg.det(F + t * alpha.item() * delta) > 0
    joint = gpu.ones((1, n, 3), device="cuda")
    before = d.clone()
    displacement = d.view(n, 3, 1)
    programs().model.mpm_solver.scale_step(
        cute.runtime.from_dlpack(joint).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(displacement).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(alpha).mark_layout_dynamic(leading_dim=0),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    np.testing.assert_allclose(d.cpu(), before.numpy() * alpha.item(), atol=1e-7)
    np.testing.assert_allclose(joint.cpu(), alpha.item(), atol=1e-7)


def check_contact_loading():
    """Accepted displacement owns velocity; center gradients still own history."""
    dt, h, nn = 1 / 240, 0.1, 8
    old = np.array([[0.3, 0.3, 0.3]], np.float32)
    accepted = np.array([[0.301, 0.298, 0.303]], np.float32)
    gradient = np.diag([-1.0, 2.0, 3.0]).astype(np.float32)
    history = np.diag([0.9, 1.1, 1.05]).astype(np.float32)
    # A discarded center-velocity position would leave the domain. It must
    # neither replace the accepted position nor trip its domain check.
    centers = np.tile(np.r_[1000.0, -1000.0, 500.0, gradient.ravel()], ((nn - 1) ** 3, 1))
    centers = gpu.tensor(centers, dtype=gpu.float32)
    for volume_only in (False, True):
        x = gpu.tensor(old)
        v = gpu.zeros_like(x)
        f = gpu.tensor(history.reshape(1, 9))
        g = gpu.empty_like(f)
        status = gpu.zeros(1, dtype=gpu.int32)
        target = gpu.tensor(accepted)

        def run():
            programs().model.mpm_lite.load_particles(True)(
                cute.runtime.from_dlpack(x).mark_layout_dynamic(leading_dim=1),
                cute.runtime.from_dlpack(v).mark_layout_dynamic(leading_dim=1),
                cute.runtime.from_dlpack(f).mark_layout_dynamic(leading_dim=1),
                cute.runtime.from_dlpack(g).mark_layout_dynamic(leading_dim=1),
                cute.runtime.from_dlpack(centers).mark_layout_dynamic(leading_dim=1),
                cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=0),
                cute.runtime.from_dlpack(target).mark_layout_dynamic(leading_dim=1),
                volume_only,
                nn,
                h,
                dt,
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )

        run()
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
        run()
        assert status.item() & 2, "Accepted position must retain the domain gate"


def test_liquid():
    _check_liquid()
    check_step_bound()
    check_contact_loading()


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
    r = Rotation.from_rotvec([0.4, -0.3, 0.2]).as_matrix().astype(np.float32)
    x = np.concatenate([base, r @ base])
    sim = MPMAlgo(
        np.tile([0.3, 0.3, 0.3], (len(x), 1)),
        np.full(len(x), 0.001),
        material=m,
        settings=MPMSettings(nodes=8, spacing=0.1),
    )
    mu, lam, alpha = sim.parameters.numpy()[:3]
    f, jp, status = sim.F, sim.plastic_volume, sim.status
    f.copy_(x.reshape(-1, 9))
    run = sim.relax[0]
    run()
    out = f.numpy().reshape(-1, 3, 3)
    assert status.item() == 0
    j = np.linalg.det(out)
    tau = mu * (out @ out.transpose(0, 2, 1) - np.eye(3)) + lam * np.log(j)[:, None, None] * np.eye(3)
    tr = np.trace(tau, axis1=1, axis2=2)
    yield_f = np.linalg.norm(tau - tr[:, None, None] / 3 * np.eye(3), axis=(1, 2)) + alpha * tr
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
        run()
    f.copy_(original)
    jp.fill_(1)
    graph.replay()
    np.testing.assert_allclose(f.numpy(), expected_f.numpy(), atol=2e-6, rtol=0)
    np.testing.assert_allclose(jp.numpy(), expected_jp.numpy(), atol=2e-6, rtol=0)


def test_constitutive():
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
            nn,
            h,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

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
            expected = (eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T * 0.001
            values = cache.numpy()
            actual = values[:, 9:].reshape(-1, 9, 9)
            relative = np.max(np.linalg.norm(actual - expected, axis=(1, 2))) / max(
                np.linalg.norm(expected), 1
            )
            maximum = max(maximum, relative)
            assert relative < 3e-4, (mu, F, relative)
            stress_error = np.max(np.linalg.norm(values[:, :9] - 0.001 * piola.ravel(), axis=1))
            assert stress_error < 3e-4 * max(np.linalg.norm(piola) * 0.001, 1), stress_error
            assert np.linalg.eigvalsh(actual).min() > -3e-6 * max(np.linalg.norm(expected), 1)
    assert status.item() == 0
