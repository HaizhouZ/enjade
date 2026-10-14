"""Native outer gate: graph/eager, mixed batches, live residuals and SI units."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/motosim"]
import numpy as np
from scenes import build
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def check_concurrent_and_plane():
    # Independent batch WHILE handles coexist in a multi-stream captured graph.
    m, _ = build("free_flyer_drop")
    s = Simulation(
        [m.clone() for _ in range(4)],
        dt=1 / 120,
        sweeps=20,
        group_size=1,
        batch_execution="concurrent",
    )
    install_dual_state_local_pcg(s, 5, residual_forwarding=True, outer_atol=1e-3)
    s.enable_graph()
    for _ in range(3):
        s.step()
    assert all(
        b.nonlocal_step.outer_gate.state[1].item() == 1 for b in s.runtime_batches
    )
    print("PASS four independent captured outer loops")
    # Analytic planes must participate in the same absolute AL projection gate.
    gate = s.runtime_batches[0].nonlocal_step.outer_gate
    p = gate.pcg
    p.residual.zero_()
    gate.owner.trial.zero_()
    gate.owner.anchor.zero_()
    plane = gate.owner.complete.plane
    plane.plane_active.zero_()
    plane.plane_active[0, 0, 0] = 1
    plane.plane_state.zero_()
    plane.plane_state[0, 0, 3, 0] = 1000
    plane.plane_depth.zero_()
    plane.table.zero_()
    plane.table[0, 0, 2] = 1
    plane.table[0, 0, 3] = 0.002
    from vertex_lab.common.fields import Field

    offset = int(gate.owner.batch.worlds[0].header[Field.old_q])
    gate.owner.batch.args[1].view(1, -1)[:, offset : offset + 3] = 0
    gate.measure_kernel(*gate.measure_args)
    np.testing.assert_allclose(gate.metrics[:, 3].cpu(), 0.002, rtol=1e-6)
    print("PASS analytic plane AL projection residual")


if "--concurrent-worker" in sys.argv:
    check_concurrent_and_plane()
    raise SystemExit(0)


for graph in (False, True):
    m, _ = build("free_flyer_drop")
    s = Simulation([m], dt=1 / 120, sweeps=20, group_size=1)
    install_dual_state_local_pcg(s, 5, residual_forwarding=True, outer_atol=1e-3)
    if graph:
        s.enable_graph()
    for i in range(3):
        s.step()
    gate = s.runtime_batches[0].nonlocal_step.outer_gate
    print("free fall", graph, gate.state.tolist(), gate.metrics.tolist(), flush=True)
    assert gate.state[1].item() < 20


# Very strict tolerance must reproduce the fixed maximum, including RF history.
def trajectory(gated):
    m, _ = build("two_gripper_grasping")
    s = Simulation([m, m], dt=1 / 120, sweeps=4, group_size=2)
    install_dual_state_local_pcg(
        s,
        5,
        residual_forwarding=True,
        **(
            {"outer_atol": 0, "outer_torque_atol": 0, "outer_gap_atol": 0}
            if gated
            else {}
        ),
    )
    s.enable_graph()
    for _ in range(3):
        s.step()
    return np.stack([w.positions() for w in s.worlds]), s


q0, _ = trajectory(False)
q1, s = trajectory(True)
np.testing.assert_array_equal(q0, q1)
gate = s.runtime_batches[0].nonlocal_step.outer_gate
assert gate.state[1].item() == 4
# Check current force components, torque rows, and gap explicitly; never PCG rho.
p = gate.pcg
p.residual.zero_()
gate.owner.trial.copy_(gate.owner.anchor)
gate.owner.batch.storage["count"].zero_()
plane = gate.owner.complete.plane
plane.plane_active.zero_()
p.body_owner.joints.response.zero_()
p.body_owner.joints.multiplier.zero_()
p.residual[0, 0, 0] = 2
p.residual[p.n - 1, 1, 0] = 3
gate.measure_kernel(*gate.measure_args)
np.testing.assert_allclose(gate.metrics[:, 0].cpu(), [2])
np.testing.assert_allclose(gate.metrics[:, 1].cpu(), [3])
gate.control(1, 20)
assert gate.state[0].item() == 1
p.residual.fill_(float("nan"))
gate.measure_kernel(*gate.measure_args)
gate.control(1, 20)
assert gate.state[0].item() == 1
print(
    "PASS outer absolute metrics, mixed world gate and graph fixed-budget equivalence",
    flush=True,
)
# A force-balanced iterate with unfinished unilateral AL must not early-stop.
p.residual.zero_()
gate.owner.trial.zero_()
gate.owner.anchor.zero_()
slots = gate.owner.batch.contact_slots.tensors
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
gate.owner.batch.storage["count"][:, 1] = 1
gate.measure_kernel(*gate.measure_args)
gate.control(1, 20)
np.testing.assert_allclose(gate.metrics[:, 3].cpu(), 0.002, rtol=1e-6)
assert gate.state[0].item() == 1
# Force and torque unit conversion are distinct; a cm model must not gain 100x tolerance.
slots["state"][:, :, 7].zero_()
p.residual[0, 0, 0] = 200
p.residual[p.n - 1, 1, 0] = 30000
args = list(gate.measure_args)
args[-1] = 100.0
gate.measure_kernel(*args)
np.testing.assert_allclose(gate.metrics[:, 0].cpu(), [2])
np.testing.assert_allclose(gate.metrics[:, 1].cpu(), [3])
print("PASS projected contact constraint and centimetre force/torque units", flush=True)
# Test the independent concurrent graph in a fresh process. Repeated fixtures
# can wrap PyTorch's finite stream pool while older graphs remain alive; that
# separate combined-simulation limitation is recorded, not hidden as a pass.
import subprocess

subprocess.run([sys.executable, __file__, "--concurrent-worker"], check=True)
