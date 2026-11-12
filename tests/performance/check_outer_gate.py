"""Native outer gate: graph/eager, mixed batches, live residuals and SI units."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/motosim"]
import numpy as np
from scenes import build

from vertex_lab.aot.dispatch import programs
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def check_concurrent_and_plane():
    # Independent batch WHILE handles coexist in a multi-stream captured graph.
    m, _ = build("free_flyer_drop")
    m.contact.normal_form = "al"  # This test exercises the AL outer gate.
    s = Simulation(
        [m.clone() for _ in range(4)],
        dt=1 / 120,
        sweeps=20,
        batch_execution="concurrent",
    )
    s.install_pcg(SolverSettings(inner=5, residual_forwarding=True, outer_atol=1e-3))
    s.enable_graph()
    for _ in range(3):
        s.step()
    assert all(
        solver.outer_gate.state[1].item() == 1 for solver in s.solvers
    )
    print("PASS four independent captured outer loops")
    # Analytic planes must participate in the same absolute AL projection gate.
    gate = s.solvers[0].outer_gate
    gate.assembly.residual.zero_()
    gate.integration.trial.zero_()
    gate.integration.anchor.zero_()
    plane = gate.plane
    plane.active.zero_()
    plane.active[0, 0, 0] = 1
    plane.state.zero_()
    plane.state[0, 0, 3, 0] = 1000
    plane.depth.zero_()
    plane.table.zero_()
    plane.table[0, 0, 2] = 1
    plane.table[0, 0, 3] = 0.002
    from vertex_lab.common.fields import Field

    offset = gate.old_q_offset
    gate.integration.scalars[:, offset : offset + 3] = 0
    gate.call_outer_metrics()
    np.testing.assert_allclose(gate.metrics[:, 3].cpu(), 0.002, rtol=1e-6)
    print("PASS analytic plane AL projection residual")


if "--concurrent-worker" in sys.argv:
    check_concurrent_and_plane()
    raise SystemExit(0)


for graph in (False, True):
    m, _ = build("free_flyer_drop")
    m.contact.normal_form = "al"  # This test exercises the AL outer gate.
    s = Simulation([m], dt=1 / 120, sweeps=20)
    s.install_pcg(SolverSettings(inner=5, residual_forwarding=True, outer_atol=1e-3))
    if graph:
        s.enable_graph()
    for i in range(3):
        s.step()
    gate = s.solvers[0].outer_gate
    print("free fall", graph, gate.state.tolist(), gate.metrics.tolist(), flush=True)
    assert gate.state[1].item() < 20


# Very strict tolerance must reproduce the fixed maximum, including RF history.
def trajectory(gated):
    m, _ = build("two_gripper_grasping")
    m.contact.normal_form = "al"
    s = Simulation([m, m], dt=1 / 120, sweeps=4)
    s.install_pcg(SolverSettings(
        inner=5, residual_forwarding=True,
        outer_atol=0 if gated else None,
        outer_torque_atol=0 if gated else 1e-5,
        outer_gap_atol=0 if gated else 1e-5,
    ))
    s.enable_graph()
    for _ in range(3):
        s.step()
    return np.stack([w.positions() for w in s.worlds]), s


q0, _ = trajectory(False)
q1, s = trajectory(True)
np.testing.assert_array_equal(q0, q1)
gate = s.solvers[0].outer_gate
assert gate.state[1].item() == 4
# Check current force components, torque rows, and gap explicitly; never PCG rho.
residual = gate.assembly.residual
residual.zero_()
gate.integration.trial.copy_(gate.integration.anchor)
gate.integration.status.zero_()
plane = gate.plane
plane.active.zero_()
gate.joint_data.response.zero_()
gate.joint_data.multiplier.zero_()
residual[0, 0, 0] = 2
residual[residual.shape[0] - 1, 1, 0] = 3
gate.call_outer_metrics()
np.testing.assert_allclose(gate.metrics[:, 0].cpu(), [2])
np.testing.assert_allclose(gate.metrics[:, 1].cpu(), [3])
gate.call_outer_control(1, 20, 0)
assert gate.state[0].item() == 1
residual.fill_(float("nan"))
gate.call_outer_metrics()
gate.call_outer_control(1, 20, 0)
assert gate.state[0].item() == 1
print(
    "PASS outer absolute metrics, mixed world gate and graph fixed-budget equivalence",
    flush=True,
)
# A force-balanced iterate with unfinished unilateral AL must not early-stop.
residual.zero_()
gate.integration.trial.zero_()
gate.integration.anchor.zero_()
slots = vars(gate.history)
slots["rows"].fill_(-1)
slots["rows"][:, 0] = 0
slots["ids"][:, :, 0] = -1
slots["ids"][:, 0, 0] = 0
slots["weights"][:, :, 0] = 0
slots["weights"][:, 0, 0] = 1
slots["state"][:, 0, :] = 0
slots["state"][:, 0, 3] = 1000
slots["data"][:, :, 0] = 0
slots["state"][:, 0, 6] = 1
slots["data"][:, 15, 0] = 0.002
slots["state"][:, 0, 7] = 1
gate.integration.status[:, 1] = 1
gate.call_outer_metrics()
gate.call_outer_control(1, 20, 0)
np.testing.assert_allclose(gate.metrics[:, 3].cpu(), 0.002, rtol=1e-6)
assert gate.state[0].item() == 1
# Force and torque unit conversion are distinct; a cm model must not gain 100x tolerance.
slots["state"][:, :, 7].zero_()
residual[0, 0, 0] = 200
residual[residual.shape[0] - 1, 1, 0] = 30000
gate.units_per_meter = 100.0
model = s.worlds[0].model
programs().solver.outer_gate.bind_kernel_outer_metrics(
    gate, model.analytic_collision, bool(model.bodies), bool(model.joints)
)()
np.testing.assert_allclose(gate.metrics[:, 0].cpu(), [2])
np.testing.assert_allclose(gate.metrics[:, 1].cpu(), [3])
print("PASS projected contact constraint and centimetre force/torque units", flush=True)
# Isolate the concurrent graph fixture from the preceding allocator and
# conditional-graph fixtures.
import subprocess

subprocess.run([sys.executable, __file__, "--concurrent-worker"], check=True)
