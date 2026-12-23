"""Compare the frozen mesh adjoint against independent dense algebra."""

import numpy as np
import pytest
from solver_helpers import box, matrix, reference

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from enjade.model.scene import cloth
from enjade.solver.adjoint import MeshAdjoint
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


@pytest.mark.parametrize("mixed", [False, True])
def test_last_system_adjoint(mixed):
    model = cloth(9, size=0.16, height=0.1, pinned=True, ground=False)
    if mixed:
        model = model.with_bodies([box(center=(0.002, 0.003, 0.1208))])
    model.contact.capacity = 4096
    opts = SolverSettings(inner=10, affine_bodies=mixed, hybrid_dat_coordinates=None)
    sim = Simulation(model, cfg=SimulationCfg(dt=1 / 300, sweeps=5, solver=opts), cache_capacity=8192)
    sim.enable_graph()
    sim.step()
    forward = sim._solvers[0].pcg
    data = forward.assembly
    A, M, free = matrix(forward)
    buffers = [
        data.solution,
        data.rhs,
        data.residual,
        data.inverse,
        data.diagnostic,
        forward.history,
        data.soft_result,
        sim.world.position_data,
        sim.world.velocity,
    ]
    if mixed:
        assert np.any(A[-12:, :-12])
        buffers.extend((data.body_basis, data.body_direction))
    before = [x.numpy() for x in buffers]
    adj = MeshAdjoint(sim, inner=5)
    rng = np.random.default_rng(724)
    q, v = (
        torch.tensor(rng.normal(size=adj.shape), device="cuda", dtype=torch.float32) * scale
        for scale in (1.0, sim.dt)
    )
    b = (q + v / sim.dt).cpu().numpy().ravel().astype(np.float64)
    if mixed:
        B = data.body_basis.numpy()[0, 0].astype(np.float64)
        b[-12:] = B.T @ b[-12:]
    b[~free] = 0
    ref, r = reference(A, M, b, np.zeros_like(b), 5, int(mixed))
    out = adj.vjp(q, v)
    assert not adj.diagnostic.any()
    np.testing.assert_allclose(adj.solution.cpu().numpy().ravel(), ref, rtol=3e-4, atol=1e-7)
    np.testing.assert_allclose(adj.residual.cpu().numpy().ravel(), r, rtol=1e-3, atol=3e-5)
    if mixed:
        ref[-12:] = B @ ref[-12:]
        ref[-9:] = 0.0
    np.testing.assert_allclose(out.force.cpu().numpy().ravel(), ref, rtol=3e-4, atol=1e-7)
    tape = adj.snapshot()
    AA, MM, _ = matrix(tape.pcg)
    np.testing.assert_array_equal(AA, A)
    np.testing.assert_array_equal(MM, M)
    for got, want in zip(tape.vjp(q, v), out):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    for old, now in zip(before, buffers):
        np.testing.assert_array_equal(old, now.numpy())
    sim.step()
    for got, want in zip(tape.vjp(q, v), out):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    reserved = adj.snapshot(capacity=(data.capacity, model.contact.capacity))
    reserved.refresh()
    for got, want in zip(reserved.vjp(q, v), adj.vjp(q, v)):
        torch.testing.assert_close(got, want, rtol=1.0e-4, atol=1.0e-5)
    reserved.check()
    zero = adj.vjp(torch.zeros_like(q))
    assert all(not torch.count_nonzero(x) for x in zero)
    sim.reset()
    with pytest.raises(RuntimeError):
        adj.vjp(q)


def test_adjoint_requires_completed_frame_and_capacity():
    sim = Simulation(cloth(5, ground=False), cfg=SimulationCfg(dt=1 / 300, sweeps=5))
    adj = MeshAdjoint(sim)
    with pytest.raises(RuntimeError, match="Complete a step"):
        adj.snapshot()
    sim.step()
    adj.snapshot(capacity=(0, 0))
    with pytest.raises(RuntimeError, match="capacity failure"):
        adj.check()


def test_translation_velocity_commit():
    model = cloth(5, pinned=False, ground=False)
    model.contact.self_contact = False
    dt = 1 / 300
    sim = Simulation(model, cfg=SimulationCfg(dt=dt, sweeps=5))
    sim.step()
    adj = MeshAdjoint(sim, inner=10)
    # Uniform translation and velocity perturb no material strain.
    q = torch.zeros(adj.shape, device="cuda")
    q[:, 0] = 1 / len(q)
    v = torch.zeros_like(q)
    v[:, 1] = 1 / len(v)
    grad = adj.vjp(q, v)
    adj.check()
    # H a = g - r after a finite PCG budget. The uniform mode only sees
    # inertia, so the remaining residual must explain the translation error.
    r = adj.residual.sum(0)
    expected = q.sum(0) - r
    torch.testing.assert_close(grad.position.sum(0), expected, atol=2e-4, rtol=1e-5)
    torch.testing.assert_close(grad.velocity.sum(0), dt * expected + v.sum(0), atol=2e-5, rtol=1e-5)
    assert not torch.count_nonzero(grad.target)
