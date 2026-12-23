"""Small, independent checks for the experimental cable constraint and schedule."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


@pytest.fixture
def trunk(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "experiments" / "contact")
    )
    import trunk_paper

    return trunk_paper


def test_trunk_schedule(trunk):
    phases, ranges = trunk.schedule("SIGGRAPH")
    assert sum(len(p[0]) for p in phases) == 5220
    assert sum(j - i for i, j in ranges) == 1884
    motion = np.concatenate([np.column_stack((a, b)) for a, b, _ in phases])
    for i, j in ranges:
        np.testing.assert_array_equal(np.ptp(motion[i:j], axis=0), np.zeros(2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA projection")
def test_projection_pullback(trunk):
    p, t, _, mass = trunk.geometry()
    c = trunk.Cables(p, mass, t)
    rng = np.random.default_rng(4)
    R = trunk.device(trunk.rotation(np.array([0.28]))[0])
    q = (trunk.device(p + rng.normal(0, 0.0002, p.shape)) @ R.T).requires_grad_()
    u = trunk.device([0.006, -0.007, 0.001, 0.008]).requires_grad_()
    out = q.clone()
    cache = c.project(out, u, R)
    seed = trunk.device(rng.normal(size=p.shape))
    expected = torch.autograd.grad((out * seed).sum(), (q, u))
    got = c.vjp(seed, cache)
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=2.0e-4, atol=3.0e-5)
    torch.testing.assert_close(out[: trunk.B], q[: trunk.B], rtol=0, atol=0)
    length = (c.D @ out).norm(dim=1)
    torch.testing.assert_close(length, c.rest + (c.weight * u).flatten(), atol=2.0e-6, rtol=0)


@pytest.mark.parametrize("length", [1, 3, 5])
def test_window_rate_gradient(trunk, length):
    # Compare against autograd including the jump from the last committed step.
    rng = np.random.default_rng(9)
    x = torch.tensor(rng.normal(size=(length, 4)), requires_grad=True)
    prev = torch.tensor(rng.normal(size=4))
    value, grad = trunk.rate_loss_grad(x.detach(), prev)
    expected = (x[0] - prev).square().sum() + (x[1:] - x[:-1]).square().sum()
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, x)[0])


def test_window_continues_rate(trunk):
    # A linearly varying command should continue unchanged through a partial
    # window. The reference optimizer instead repeats the last sample.
    class Identity:
        def forward(self, x, r, b):
            return x[:, :3].unsqueeze(1).expand(-1, trunk.TIP + 1, -1)

    prev = torch.tensor([0.001, 0.002, 0.003, 0.004])
    slope = prev * 0.1
    expected = prev + torch.arange(1, 4)[:, None] * slope
    args = Identity(), None, None, expected[:, :3], prev, slope
    _, x, _, loss, calls = trunk.optimize_window(*args, 20, False)
    torch.testing.assert_close(x, expected)
    assert loss == 0 and calls == 0
    _, baseline, _, _, _ = trunk.optimize_window(*args, 0, True)
    torch.testing.assert_close(baseline, prev.repeat(3, 1))


def test_last_sample_alone_does_not_stop_optimization(trunk):
    class Identity:
        def forward(self, x, r, b):
            return x[:, :3].unsqueeze(1).expand(-1, trunk.TIP + 1, -1)

        def backward(self, delta):
            return torch.nn.functional.pad(delta, (0, 1))

    # The endpoint is exact but all four interior frames miss by 12 mm.
    y = torch.zeros(5, 3)
    y[:-1, 0] = 0.012
    prev = torch.zeros(4)
    args = Identity(), None, None, y, prev, prev
    _, _, initial, value, calls = trunk.optimize_window(*args, 20, False)
    assert calls > 0 and value < initial / 100
    _, _, _, _, ref_calls = trunk.optimize_window(*args, 20, True)
    assert ref_calls == 0


def test_tip_feedback(trunk):
    from types import SimpleNamespace

    # Identity displacement map for the first three actuators.
    cables = SimpleNamespace(
        Z=torch.zeros(3 * (trunk.TIP + 1), 40), weight=torch.full((10, 4), 0.1)
    )
    cables.Z[-3:, :3] = 10 * torch.eye(3)
    nominal = torch.zeros(6, 3)
    nominal[1, 0] = 0.01
    nominal[2:] = 2.0  # Future samples must not affect step 2.
    ff = torch.full((4,), 0.01)
    R = torch.eye(3)

    def correct(position, velocity):
        control = trunk.TipFeedback(cables, nominal)
        for _ in range(2):
            torch.testing.assert_close(control(ff, position, velocity, R), ff)
        return control(ff, position, velocity, R)

    p = nominal[1]
    v = (p - nominal[0]) / trunk.DT
    torch.testing.assert_close(correct(p, v), ff)
    y = torch.tensor([0.0, 1.0, 0.0])
    for result in (correct(p + y * 0.001, v), correct(p, v + y * 0.1)):
        assert result[1] < ff[1]
        torch.testing.assert_close(result[[0, 2, 3]], ff[[0, 2, 3]])
    torch.testing.assert_close(correct(p + y, v)[1], ff[1] - 0.045)


def test_disturbances_confined_to_writing(trunk):
    phases, ranges = trunk.schedule("SIGGRAPH")
    pulse = trunk.pulse_profile(sum(len(p[0]) for p in phases), ranges, -10.0)
    assert np.count_nonzero(pulse) == 15 * len(ranges)
    for lo, hi in ranges:
        k = lo + (hi - lo) // 4
        np.testing.assert_array_equal(pulse[k : k + 15], np.full(15, -10.0))


def test_tracking_reference(trunk):
    phases, ranges = trunk.schedule("S")
    tip = np.ones((sum(len(p[0]) for p in phases), 3))
    target = tip * 3
    desired = trunk.tracking_reference(tip, target, ranges)
    lo, hi = ranges[0]
    np.testing.assert_array_equal(desired[lo:hi], target[lo:hi])
    np.testing.assert_array_equal(desired[: lo - 19], tip[: lo - 19])
    np.testing.assert_array_equal(desired[hi + 19 :], tip[hi + 19 :])
    assert np.all(np.diff(desired[lo - 20 : lo + 1], axis=0) > 0)
    assert np.all(np.diff(desired[hi - 1 : hi + 20], axis=0) < 0)


def test_feedforward_impulse(trunk):
    commands = torch.zeros(12, 4)
    residual = torch.zeros(12, 3)
    residual[4, 1] = 0.01
    inverse = torch.eye(4, 3)
    result = trunk.compensate(commands, residual, inverse)
    expected = torch.zeros_like(commands)
    expected[4:9, 1] = torch.tensor(trunk.FEEDFORWARD_TAPS) * 0.01
    torch.testing.assert_close(result, expected)
    assert commands.count_nonzero() == 0
    torch.testing.assert_close(
        trunk.compensate(commands, 100 * residual, inverse).abs().max(), torch.tensor(0.045)
    )


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04, 0.08])
def test_coarse_schedule(trunk, dt):
    baseline, intervals = trunk.schedule("SIGGRAPH")
    phases, ranges = trunk.schedule("SIGGRAPH", dt)
    count = sum(len(p[0]) for p in phases)
    assert abs(count * dt - 52.2) <= dt / 2 + 1e-9
    pulse = trunk.pulse_profile(count, ranges, 10.0, dt)
    for i, ((lo, hi), (a, b)) in enumerate(zip(ranges, intervals, strict=True)):
        assert abs(lo * dt - a * trunk.DT) <= dt / 2 + 1e-9
        assert abs(hi * dt - b * trunk.DT) <= dt / 2 + 1e-9
        assert pulse[lo:hi].sum() * dt == pytest.approx(1.5)
        down, station, points = phases[5 * i + 2]
        assert len(points) == hi - lo
        assert np.ptp(station) == np.ptp(down) == 0
        np.testing.assert_array_equal(points[[0, -1]], baseline[5 * i + 2][2][[0, -1]])


def test_replay_rejects_wrong_timestep(trunk, tmp_path):
    source = tmp_path / "paper.npz"
    np.savez(source, dt=0.04, word="S")
    with pytest.raises(ValueError, match="same time step"):
        trunk.measure(tmp_path, "S", 0, source, dt=0.02)


@pytest.mark.parametrize("truncate", [None, 4])
@pytest.mark.parametrize("matrix", [False, True])
def test_closed_loop_gain_pullback(trunk, truncate, matrix):
    """Compare the segmented VJP with direct autograd on a linear tip model."""
    from types import SimpleNamespace

    dtype = torch.float64
    generator = torch.Generator().manual_seed(13)
    dt, alpha = 0.02, 0.83
    gains = torch.tensor([0.78, 0.45, 0.07], dtype=dtype, requires_grad=True)
    ref = torch.randn((11, 3), generator=generator, dtype=dtype) * 0.0005
    cables = SimpleNamespace(
        Z=torch.zeros(3 * (trunk.TIP + 1), 40, dtype=dtype),
        weight=torch.full((10, 4), 0.1, dtype=dtype),
    )
    cables.Z[-3:, :3] = 10 * torch.eye(3, dtype=dtype)
    if matrix:
        weights = torch.tensor(trunk.matrix_initial(gains.detach().numpy()), dtype=dtype)
        weights[:, :, 2:] = torch.randn((2, 3, 3), generator=generator, dtype=dtype) * 0.15
        gains = weights.requires_grad_()
    direct = trunk.TipFeedback(cables, ref, dt, gains, matrix)
    recorded = trunk.TipFeedback(cables, ref, dt, gains, matrix)
    if matrix:
        direct.activation = recorded.activation = np.array(
            [0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.7, 0.0, 0.0, 0.0]
        )
    ff = torch.randn((len(ref), 4), generator=generator, dtype=dtype) * 0.0002
    R = torch.eye(3, dtype=dtype)
    p = ref.new_tensor([[-0.55, 0.24, -0.08], [0.0, 0.0, 0.0]])
    v = torch.zeros_like(p)
    link = ref.new_tensor([[0.4], [1.0]])
    positions = []
    tapes = []
    for i, u in enumerate(ff):
        if truncate and i and i % truncate == 0:
            p, v, direct.bias = p.detach(), v.detach(), direct.bias.detach()
        measured = p if matrix else p[1]
        cmd, tape = recorded.record(u, measured, v[1], R)
        tapes.append(tape)
        action = direct(u, measured, v[1], R)
        torch.testing.assert_close(action, cmd)
        # Linear integration followed by a displacement from three actuators.
        old = p
        p = p + alpha * dt * v + link * action[:3]
        v = (p - old) / dt
        positions.append(p[1])
    delta = torch.randn(ref.shape, generator=generator, dtype=dtype)
    expected = torch.autograd.grad((torch.stack(positions) * delta).sum(), gains)[0]
    step = SimpleNamespace(vjp=lambda seed: SimpleNamespace(position=seed, velocity=dt * seed))
    projection = SimpleNamespace(
        vjp=lambda seed, aux: (
            seed,
            torch.nn.functional.pad((seed[trunk.TIP_SECTION] * link).sum(0), (0, 1)),
        )
    )
    win = SimpleNamespace(
        q=ref.new_zeros(trunk.TIP + 1, 3),
        dt=dt,
        alpha=alpha,
        c=projection,
        aux=[None] * len(ref),
        control_tape=tapes,
        gain_shape=gains.shape,
        tape=[step] * len(ref),
        adj=SimpleNamespace(check=lambda: None),
    )
    got = trunk.Window.backward(win, delta, truncate)
    torch.testing.assert_close(got, expected, atol=1.0e-11, rtol=1.0e-9)


def test_task_matrix_rotation_and_coupling(trunk):
    from types import SimpleNamespace

    coeff = torch.tensor(trunk.matrix_initial([0.9, 0.42, 0.1]), dtype=torch.float64)
    cables = SimpleNamespace(
        Z=coeff.new_zeros(3 * (trunk.TIP + 1), 40), weight=coeff.new_full((10, 4), 0.1)
    )
    pid = trunk.TipFeedback(cables, coeff.new_zeros(3, 3), gains=coeff, matrix=True)
    tangent = coeff.new_tensor([0.9, 0.3, 0.2])
    eye = torch.eye(3, dtype=coeff.dtype)
    torch.testing.assert_close(
        pid.task_matrices(tangent, 1.0), coeff.new_tensor([0.9, 0.42, 0.1])[:, None, None] * eye
    )
    coeff[1, 0, 2:] = coeff.new_tensor([0.2, -0.17, 0.4])
    mat = pid.task_matrices(tangent, 1.0)
    assert mat[0, 0, 1].abs() > 0.01
    rot = coeff.new_tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    torch.testing.assert_close(pid.task_matrices(rot @ tangent, 1.0), rot @ mat @ rot.T)
    torch.testing.assert_close(pid.task_matrices(eye[0], 1.0)[0], 0.9 * eye)


def test_bad_matrix_file(trunk, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"matrix":[1,2,3]}')
    with pytest.raises(ValueError, match="coefficient"):
        trunk.read_matrix(path)
