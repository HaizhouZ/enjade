import numpy as np
import numpy.typing as npt
from cuda.bindings import driver as cuda

from enjade.api import _compile
from enjade.api.model import ContactSettings
from enjade.api.simulation import Simulation, SimulationCfg
from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import programs
from enjade.core.fields.spec import Field
from enjade.core.layout.data import TransitionPhase
from enjade.domains.mpm.particles import MPMAlgo, MPMClay, MPMSettings


def reference(
    g: npt.NDArray[np.float64],
    s: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    mu: float,
    fb: bool = True,
    frozen: bool = False,
) -> tuple[npt.NDArray[np.float64], ...]:
    # Independent force-variable residual and frozen block, using float64.
    fn = max(f[0], 0.0)
    r = np.hypot(g[0], s[0] * fn)
    w = 1 - g[0] / r if r else 0.0
    c = s[0] * (1 - s[0] * fn / r) if r else s[0]
    phi = r - g[0] - s[0] * fn
    if not fb:
        w, c = (1.0, 0.0) if g[0] <= s[0] * fn else (0.0, s[0])
        phi = -min(g[0], s[0] * fn)
    d = 1.01 * c + 0.01 * w * w * s[0]
    F = np.array([fn + phi / d, 0.0, 0.0])
    K = np.array([w / d, 0.0, 0.0])
    residual = np.array([-phi, 0.0, 0.0])
    D = np.array([d, 1.0, 1.0])
    W = np.array([w, 0.0, 0.0])
    radius_fn = max(f[0] if frozen else F[0], 0.0)
    if radius_fn > 0 and mu > 0:
        ft = np.array(f[1:], dtype=float, copy=True)
        ell = np.linalg.norm(ft)
        disk = mu * radius_fn
        if ell > disk:
            ft *= disk / ell
            ell = disk
        a = np.linalg.norm(g[1:])
        b = np.mean(s[1:]) * (disk - ell)
        radius = np.hypot(a, b)
        h = radius - b
        if b >= 0 and radius + b > 0:
            h = a * a / (radius + b)
        denominator = a + np.mean(s[1:]) * mu * radius_fn - radius
        if not fb:
            P = min(a, b)
            h = a - P
            denominator = np.mean(s[1:]) * ell + P
        e = np.mean(s[1:]) * h / denominator if denominator else 0.0
        D[1:] = 1.01 * e + 0.01 * s[1:]
        W[1:] = 1
        residual[1:] = g[1:] + e * ft
        F[1:] = ft - residual[1:] / D[1:]
        K[1:] = 1 / D[1:]
    return F, K, residual, D, W


def _check_plane_blocks(form: int) -> None:
    # Four geometric grid slots, two embedded samples and an independent FEM vertex.
    # Three grid rows are active. Row 2 is prescribed. The first sample repeats row 1.
    count, nodes = 7, 4
    header = np.zeros((1, 72), "int32")
    header[0, Field.particle_flags] = 65
    header[0, 65:] = [1, 1, 0, 0, 1, 1, 1]
    header[0, Field.contact_normal_form] = form
    header[0, Field.collision_thickness] = 3 * count
    header[0, Field.contact_area] = 4 * count
    header[0, Field.contact_area_enabled] = 1
    scalars = np.zeros((1, 5 * count), "float32")
    areas = np.array([0.5, 1.5, 2], "float32")
    scalars[0, -3:] = areas
    q = np.zeros((1, count, 3), "float32")
    q[0, 4:] = [
        [0.0002, 0.0003, -0.001],
        [-0.0003, 0.0001, -0.0005],
        [0.0001, -0.0002, -0.0008],
    ]
    mapped = np.array([[0, 1, 1, 2], [1, 2, -1, -1]], "int32")
    weights = np.array([[0.25, 0.2, 0.3, 0.25], [0.4, 0.6, 0, 0]], "float32")
    jacobian = np.array([[0.25, 0.5, 0, 0], [0, 0.4, 0, 0], [0, 0, 0, 1.0]])
    table = np.zeros((1, 1, 22), "float32")
    table[0, 0, [2, 8]] = [1, 0.5]
    history = np.zeros((1, count, 4, 1), "float32")
    history[0, :, 0, 0], history[0, :, 2, 0] = 0.1, 2.0
    scales = np.array([0.002, 0.003, 0.004], "float32")
    tangent = np.zeros((1, count, 2, 1), "float32")
    tangent[0, :, :, 0] = scales[1:]
    rows = np.zeros(4 * nodes + 1, "int32")
    rows[0:-1:4] = np.arange(nodes) * nodes
    rows[1::4] = rows[0:-1:4] + nodes
    metadata = np.zeros((nodes * nodes, 2), "int32")
    metadata[:, 0] = np.tile(np.arange(nodes), nodes)
    arrays = [
        header,
        scalars,
        q,
        table,
        np.ones((1, count, 1), "int32"),
        history,
        tangent,
        np.full((1, count, 1), scales[0], "float32"),
        np.arange(4, dtype="int32"),
        np.array([3, 4, 4], "int32"),
        mapped,
        weights,
        rows,
        metadata,
    ]
    inputs = [gpu.tensor(a) for a in arrays]
    coefficients = gpu.zeros(9 * nodes * nodes)
    inverse = gpu.zeros((3 * nodes, 6))
    rhs = gpu.zeros(3 * nodes)
    diagnostic = gpu.zeros((1, 1), dtype="int32")
    programs().domains.mpm.mpm_state.kernel.plane_blocks(
        inputs[0].as_cute(),
        inputs[1].as_cute(),
        inputs[2].as_cute(),
        inputs[3].as_cute(),
        inputs[4].as_cute(),
        inputs[5].as_cute(),
        inputs[6].as_cute(),
        inputs[7].as_cute(),
        inputs[8].as_cute(),
        inputs[9].as_cute(),
        inputs[10].as_cute(),
        inputs[11].as_cute(),
        inputs[12].as_cute(),
        inputs[13].as_cute(),
        count,
        1,
        coefficients.as_cute(),
        inverse.as_cute(),
        rhs.as_cute(),
        diagnostic.as_cute(),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    np.testing.assert_array_equal(diagnostic.numpy(), 0)

    frame = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.0]])
    dense = np.zeros((nodes, 3, nodes, 3))
    force = np.zeros((nodes, 3))
    for i, jac in enumerate(jacobian):
        f, k, *_ = reference(
            frame @ q[0, 4 + i],
            areas[i] * scales.astype(float),
            frame @ history[0, 4 + i, :3, 0],
            0.5,
            fb=abs(form) == 2,
            frozen=form < 0,
        )
        force += areas[i] * jac[:, None] * (frame.T @ f)
        dense += areas[i] * np.einsum(
            "i,ab,j->iajb", jac, frame.T @ np.diag(k) @ frame, jac
        )
    blocks = coefficients.numpy(expected=np.float32).reshape(nodes, nodes, 3, 3)
    pre = inverse.numpy(expected=np.float32).reshape(nodes, 3, 6)
    np.testing.assert_allclose(
        rhs.numpy(expected=np.float32).reshape(nodes, 3), force, rtol=5e-5, atol=1e-6
    )
    for i in range(nodes):
        np.testing.assert_allclose(
            pre[i, :, 3:], dense[i, :, i, :], rtol=5e-5, atol=1e-6
        )
        for j in range(nodes):
            np.testing.assert_allclose(
                blocks[i, j], dense[i, :, j, :] if j >= i else 0, rtol=5e-5, atol=1e-6
            )


def test_plane_blocks() -> None:
    for form in (1, 2, -1, -2):
        _check_plane_blocks(form)


def run(
    form: str, plane: bool
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.number]]:
    settings = MPMSettings(
        nodes=8, spacing=0.1, boundary=1, dt=1 / 240, gravity=(0, 0, 0), sweeps=8
    )
    mpm = MPMAlgo(
        [[0.35, 0.35, 0.301]],
        [0.001],
        [[0, 0, -0.5]],
        material=MPMClay(density=1000),
        settings=settings,
    )
    model = _compile.mesh(
        [],
        planes=[(0, 0, 1, 0.3)] if plane else [],
        contact=ContactSettings(normal_form=form, radius=0, margin=0.02, friction=0),
        mpm=mpm,
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=settings.dt, gravity=settings.gravity, sweeps=settings.sweeps
        ),
    )
    sim.step()
    snapshot = sim.world.contact_snapshot()
    forces = snapshot["lam"]
    if plane:
        depth = snapshot["params"][:, 5] - snapshot["position"][:, 2]
        np.testing.assert_allclose(snapshot["params"][:, 3], np.maximum(0, depth))
    assert sim.mpm is not None
    return sim.mpm.snapshot()["x"][0].copy(), forces


def test_plane_complementarity() -> None:
    for form in ("fb", "minmap"):
        (free, _), (constrained, forces) = run(form, False), run(form, True)
        assert np.isfinite(constrained).all()
        assert len(forces) and np.max(forces[:, 2]) > 0, (form, forces)
        assert constrained[2] > free[2] + 1e-5, (form, free, constrained)
        assert constrained[2] >= 0.3 - 1e-5, (form, constrained)


def _check_plane_dat(
    worlds: int,
    bodies: int,
    planes: int,
    rigid_disabled: bool = False,
    thickness: float = 0.0,
) -> None:
    n, soft_n = 8, 6 if bodies else 8
    rng = np.random.default_rng(713)
    q = rng.uniform(0.01, 0.3, (worlds, n, 3)).astype(np.float32)
    q[:, 0, 2], q[:, 1, 2] = 0, 1e-9
    d = rng.uniform(-1, 1, q.shape).astype(np.float32)
    d[:, :2, 2] = -1
    q[:, 2, 2], d[:, 2, 2] = 0, 1
    q[:, :3, 2] += thickness
    # A rigid vertex uses its curve direction, not the soft displacement.
    curve = np.zeros((worlds, n, 5), np.float32)
    curve[:, :, :3] = d
    table = np.zeros((worlds, planes, 22), np.float32)
    table[:, 0, 2] = 1
    if planes > 1:
        table[:, 1, :3] = np.array([1, 1, 1]) / np.sqrt(3)
        table[:, 1, 7] = 0.005
    I = np.zeros((worlds, 256), np.int32)
    I[:, Field.collision_thickness] = 3 * n + 1
    I[:, Field.dat_gamma] = 3 * n
    I[:, Field.vertex_body] = 128
    I[:, Field.soft_vertex_count] = soft_n
    I[:, Field.body_count] = bodies
    I[:, Field.rigid_dat_disabled] = rigid_disabled
    I[:, 128 : 128 + n] = -1
    if bodies:
        I[:, 128 + soft_n : 128 + n] = 0
    F = np.zeros((worlds, 4 * n + 1), np.float32)
    F[:, : 3 * n] = q.reshape(worlds, -1)
    F[:, 3 * n] = 0.9
    F[:, 3 * n + 1 :] = thickness
    expected = np.ones((worlds, n + bodies), np.float64)
    for w in range(worlds):
        for v in range(n):
            if rigid_disabled and v >= soft_n:
                continue
            owner = v if v < soft_n else n
            for p in range(planes):
                budget = float(
                    table[w, p, :3].astype(float) @ q[w, v]
                    - table[w, p, 7]
                    - np.float32(thickness)
                )
                closing = float(-table[w, p, :3].astype(float) @ d[w, v])
                fraction = 1.0
                if budget < 0:
                    fraction = 0.0
                elif closing > budget:
                    root = budget / closing
                    fraction = max(0, min(1, 0.9 * root, root - 0.001))
                expected[w, owner] = min(expected[w, owner], fraction)
    caps = gpu.ones((worlds, n + bodies))
    next_ = gpu.ones((worlds, n + bodies))
    integers, scalars, displacement = gpu.tensor(I), gpu.tensor(F), gpu.tensor(d)
    curve_data, plane_data = gpu.tensor(curve), gpu.tensor(table)
    body_anchor = gpu.zeros((worlds, bodies, 7))
    body_motion = gpu.zeros((worlds, bodies, 6))

    def generate(first: int) -> None:
        programs().solver.hybrid_dat.refinement.kernel.planes(False)(
            body_anchor.as_cute(2),
            curve_data.as_cute(2),
            body_motion.as_cute(2),
            integers.as_cute(1),
            displacement.as_cute(2),
            scalars.as_cute(1),
            plane_data.as_cute(2),
            caps.as_cute(1),
            next_.as_cute(1),
            planes,
            bodies,
            first,
            n,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )

    # Mixed grid acceptance owns the prefix. Only the independent FEM
    # tail and rigid vertices should write caps in this launch.
    for first in (n, soft_n, 3, 0):
        caps.fill_(1.0)
        next_.fill_(1.0)
        generate(first)
        tail = expected.copy()
        tail[:, :first] = 1
        if first == n:
            tail[:, n:] = 1
        np.testing.assert_allclose(
            caps.numpy(expected=np.float32), tail, atol=2e-7, rtol=3e-6
        )
        np.testing.assert_array_equal(
            caps.numpy(expected=np.float32), next_.numpy(expected=np.float32)
        )
    actual = caps.numpy(expected=np.float32)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=3e-6)
    np.testing.assert_array_equal(actual, next_.numpy(expected=np.float32))
    if planes == 1:
        assert actual[:, 2].min() == 1  # Separating motion is not truncated.
    if bodies and rigid_disabled:
        np.testing.assert_array_equal(actual[:, n:], 1)
    # Exercise the production anchor publication as well as cap generation.
    mesh_factors = rng.uniform(0.1, 1, (worlds, n)).astype(np.float32)
    expected_anchor = q.astype(np.float64).copy()
    for w in range(worlds):
        for v in range(soft_n):
            alpha = min(float(mesh_factors[w, v]), float(expected[w, v]))
            expected_anchor[w, v] += alpha * d[w, v]
    positions = gpu.tensor(q)
    anchor = gpu.tensor(q.copy())
    trial_factors = gpu.tensor(mesh_factors)
    status = gpu.zeros((worlds, 3), dtype=gpu.int32)
    aligned = gpu.zeros((n, worlds, 4))
    trial = gpu.tensor(q)
    target = gpu.tensor(q)
    velocity = gpu.zeros((worlds, n, 3))
    diagnostic = gpu.zeros((worlds, 3), dtype=gpu.int32)
    programs().solver.vertex.state.kernel.solver_dual_state_dual_state(
        TransitionPhase.ANCHOR_ACCEPT.value, 128
    )(
        diagnostic.as_cute(1),
        aligned.as_cute(2),
        anchor.as_cute(2),
        displacement.as_cute(2),
        trial_factors.as_cute(1),
        integers.as_cute(1),
        positions.as_cute(2),
        scalars.as_cute(1),
        status.as_cute(1),
        target.as_cute(2),
        trial.as_cute(2),
        velocity.as_cute(2),
        plane_data.as_cute(2),
        cuda.CUstream(gpu.current_stream().cuda_stream),
    )
    np.testing.assert_allclose(
        anchor.numpy(expected=np.float32), expected_anchor, atol=8e-7, rtol=3e-6
    )
    np.testing.assert_array_equal(positions.numpy(), anchor.numpy(expected=np.float32))
    np.testing.assert_array_equal(status.numpy(), 0)


def test_plane_dat() -> None:
    for config in (
        (1, 0, 1, False),
        (1, 0, 2, False),
        (8, 0, 2, False),
        (8, 1, 2, False),
        (8, 1, 2, True),
    ):
        _check_plane_dat(*config)
        _check_plane_dat(*config, thickness=0.001)
