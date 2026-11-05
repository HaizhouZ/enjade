# ruff: noqa: E402
"""Rigid-only zero-force damping: mixed-contact BSR vs independent projection."""

from vertex_lab.solver.runtime import SolverSettings
import sys

sys.path[:0] = ["src", "tests/body", "tests/performance"]
import numpy as np
from check_rigid import box
from check_bsr_only import matrix, seed_contact_inputs
from vertex_lab.model.scene import cloth
from vertex_lab.solver.runtime import Simulation


def main():
    model = cloth(3, height=0.4, pinned=False, ground=False)
    model.contact.capacity = 256
    model = model.with_bodies([box(center=(0.2 * i, 0, 0.5)) for i in range(2)])
    simulation = Simulation(
        [model],
        dt=0.01,
        sweeps=1,
        gravity=(0, 0, 0),
        solver_options=SolverSettings(inner=5, residual_forwarding=True),
    )
    simulation.step()
    batch = simulation.runtime_batches[0]
    solver = simulation.solvers[0]
    assembly = solver.assembly
    pcg = solver.pcg
    body = solver.rigid_data
    slots = vars(solver.contact.history)
    soft = assembly.data.soft
    owners = model.data.vertex_body.numpy()
    vertices = [np.flatnonzero(owners == i)[:2] for i in range(2)]
    ids = np.array(
        [[0, 1, *vertices[0]], [2, 3, 4, 5], [*vertices[0], *vertices[1]]], np.int32
    )
    weights = np.array([[0.3, 0.7, -0.4, -0.6]] * 3, np.float32)
    count = len(ids)
    slots["rows"][0, :count] = np.arange(count)
    batch.integration.status[0, 1] = count
    slots["ids"][0, :, :count] = ids.T.copy()
    slots["weights"][0, :, :count] = weights.T.copy()
    slots["keys"][0, 0, :count] = 1
    slots["keys"][0, 1, :count] = np.arange(count)
    slots["control"][0] = np.array([1, count, count, 1], np.int32)
    slots["seen"][0, :count] = 1
    cap = assembly.data.cap
    geometry_n = assembly.data.geometry_n
    slots["free_count"][0] = cap - count
    slots["free"][0, : cap - count] = np.arange(count, cap)
    batch.degrees[0].copy_(
        np.r_[0, np.bincount(ids.ravel(), minlength=geometry_n)].astype(np.int32)
    )
    for call in assembly.refresh:
        call()
    q = batch.integration.positions[0].numpy()
    poses = body.trial.numpy()[0]
    normal = np.array([0.6, 0, 0.8], np.float32)
    normal_tensor = np.outer(normal, normal)
    for slot in range(count):
        slots["data"][0, 6:12, slot] = normal_tensor[np.triu_indices(3)]
    jacobians = []
    for row, row_weights in zip(ids, weights):
        J = np.zeros((3, 3 * pcg.nodes))
        for vertex, weight in zip(row, row_weights):
            if vertex < soft:
                J[:, 3 * vertex : 3 * vertex + 3] += weight * np.eye(3)
            else:
                owner = owners[vertex]
                start = 3 * soft + 6 * owner
                x, y, z = q[vertex] - poses[owner, :3]
                cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                J[:, start : start + 6] += weight * np.c_[np.eye(3), -cross]
        jacobians.append(J)

    def assemble(force, alpha, beta):
        response = np.zeros((cap, 5), np.float32)
        response[:count] = [*force, alpha, beta]
        seed_contact_inputs(solver, response)
        pcg.initialize()
        solver.body_transition.initialize()
        assembly()
        assert not assembly.data.diagnostic.numpy().any()
        return matrix(pcg)[0], assembly.data.rhs.numpy().copy()

    baseline, rhs0 = assemble(np.zeros(3), 0, 0)
    for force, alpha, beta in [(normal * 2, 3, 17), (np.zeros(3), 0, 17)]:
        actual, rhs = assemble(force, alpha, beta)
        expected = np.zeros_like(baseline)
        expected_rhs = np.zeros(3 * pcg.nodes)
        K = alpha * np.eye(3) + beta * normal_tensor
        for J in jacobians:
            expected_rhs += J.T @ force
            solve_J = J.copy()
            if not np.any(force):
                solve_J[:, : 3 * soft] = 0
            expected += solve_J.T @ K @ solve_J
        np.testing.assert_allclose(actual - baseline, expected, atol=3e-4, rtol=3e-5)
        np.testing.assert_allclose(rhs - rhs0, expected_rhs, atol=3e-6)
        np.testing.assert_allclose(actual, actual.T, atol=1e-6)
        assert np.linalg.eigvalsh(expected).min() > -1e-6
        if not np.any(force):
            np.testing.assert_allclose((actual - baseline)[: 3 * soft], 0, atol=3e-4)
            assert np.linalg.norm(expected[3 * soft :, 3 * soft :]) > 0
            assert np.linalg.norm(expected[3 * soft : 3 * soft + 6, 3 * soft + 6 :]) > 0
    assert batch.integration.status.numpy()[0, 1] == count
    print(
        "PASS soft-soft, soft-rigid, rigid-rigid: zero-force damping only in rigid subspace; loaded coupling, RHS, symmetry and PSD preserved"
    )


if __name__ == "__main__":
    main()
