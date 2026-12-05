# ruff: noqa: E402, E741
"""Compare production body force/action/preconditioner to explicit J^T K J."""

import argparse
import json
import sys
from pathlib import Path

from enjade.model.data import BodyPhase

sys.path[:0] = ["src", "tests/body", "tests/performance"]
import numpy as np
from check_rigid import make_scene

from enjade.model.body_model import rotation


def skew(r):
    x, y, z = r
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primitive", action="store_true")
    parser.add_argument("--contacts", type=int, default=3)
    args = parser.parse_args()
    if not 3 <= args.contacts <= 128:
        parser.error("contacts must be between 3 and 128")
    count = args.contacts
    if args.primitive:
        from check_rigid import box

        from enjade.model.scene import cloth
        from enjade.model.primitive import Primitive
        from enjade.solver.runtime import SolverSettings
        from enjade.solver.runtime import Simulation, SimulationCfg

        model = cloth(3, height=2.0, ground=False)
        model.data.particle_flags[:] = 0
        model.contact.capacity = 256
        bodies = [box(center=(0.2 * b, 0, 0.5)) for b in range(3)]
        for body in bodies:
            body.primitives = [Primitive.sphere(0.02)]
        sim = Simulation(
            model.with_bodies(bodies), cfg=SimulationCfg(dt=1 / 120, sweeps=3, solver=SolverSettings(inner=5)),
        cache_capacity=4096,
            )
    else:
        sim = make_scene()
    batch = sim.runtime_batches[0]
    pipeline = sim.solvers[0]
    body = pipeline.body_transition
    rigid = body.data
    local = batch.local_data
    pcg = pipeline.pcg
    assembly = pipeline.assembly
    rigid.mode.zero_()
    for stage in pipeline.complete.prediction:
        stage()
    body.states[BodyPhase.BEGIN.value]()
    # Rotated anisotropic inertia and a matching target isolate contact while
    # checking the frame convention used by the actual body operator.
    pose = rigid.committed.numpy()[0]
    rotations, inertias = [], []
    params = rigid.params.numpy()
    for b in range(3):
        axis = np.array([1 + b, 2 - b, 3.0])
        axis /= np.linalg.norm(axis)
        angle = 0.3 * (b + 1)
        pose[b, 3:] = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
        rotations.append(rotation(pose[b, 3:]))
        inertia_body = np.diag([2e-5, 3e-5, 4e-5]) * (1 + b * 0.2)
        params[0, b, 1:] = inertia_body.ravel()
        inertias.append(rotations[-1] @ inertia_body @ rotations[-1].T)
    rigid.params.copy_(params)
    rigid.trial.copy_(pose[None])
    inertia = np.zeros((1, 3, 12), np.float32)
    inertia[0, :, :3] = pose[:, :3]
    inertia[0, :, 3:] = np.array(rotations).reshape(3, 9)
    rigid.inertia.copy_(inertia)
    for stage in body.trial_calls:
        stage()
    ids = np.array([[9, 10, 17, 18], [11, 19, 25, 26], [9, 12, 13, 27]], np.int32)
    weights = np.array(
        [[0.3, 0.7, -0.4, -0.6], [1, -0.2, -0.3, -0.5], [0.8, 0.1, 0.1, -1]], np.float32
    )
    ids = np.resize(ids, (count, 4))
    weights = np.resize(weights, (count, 4))
    slots = batch.contact_history
    slots.rows[0, :count] = np.arange(count)
    batch.integration.status[0, 1] = count
    slots.ids[0, :, :count] = ids.T.copy()
    slots.weights[0, :, :count] = weights.T.copy()
    # Publish the production direct corner/support index for these synthetic rows.
    slots.keys[0, 0, :count] = 1
    slots.keys[0, 1, :count] = np.arange(count)
    slots.control[0] = np.array([1, count, count, 1])
    slots.seen[0, :count] = 1
    slots.free_count[0] = pcg.assembly.cap - count
    slots.free[0, : pcg.assembly.cap - count] = np.arange(count, pcg.assembly.cap)
    batch.degrees[0].copy_(
        np.r_[0, np.bincount(ids.ravel(), minlength=body.geometry_n)].astype(np.int32)
    )
    # Preserve setup-owned row starts/capacities; publish births into empty rows.
    for stage in assembly.refresh:
        stage()

    rng = np.random.default_rng(42)
    normals = rng.normal(size=(count, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    K = []
    B = []
    forces = rng.normal(size=(count, 3)).astype(np.float32)
    q = batch.integration.positions[0].numpy()
    owners = sim.worlds[0].model.data.vertex_body.numpy()
    for s in range(count):
        normal = normals[s]
        outer = np.outer(normal, normal)
        packed = outer[np.triu_indices(3)].astype(np.float32)
        slots.data[0, 6:12, s] = packed

        K.append((2 + s) * np.eye(3) + (17 + s) * outer)
        J = np.zeros((3, 18))
        for corner, (v, w) in enumerate(zip(ids[s], weights[s])):
            b = owners[v]
            position = q[v]
            if args.primitive:
                point = rng.normal(size=3).astype(np.float32) * 0.02
                slots.data[0, 16 + corner, s] = int(b) + 1
                slots.data[0, 20 + 3 * corner : 23 + 3 * corner, s] = (
                    point
                )
                position = pose[b, :3] + rotations[b] @ point
            J[:, 6 * b : 6 * b + 6] += (
                w * np.c_[np.eye(3), -skew(position - pose[b, :3])]
            )
        B.append(J)
    dt = sim.dt
    A = np.zeros((18, 18))
    rhs = np.zeros(18)
    for b, model in enumerate(sim.worlds[0].model.bodies):
        A[6 * b : 6 * b + 6, 6 * b : 6 * b + 6] = (
            np.block(
                [
                    [model.mass * np.eye(3), np.zeros((3, 3))],
                    [np.zeros((3, 3)), inertias[b]],
                ]
            )
            / dt**2
        )
    for J, k, f in zip(B, K, forces):
        A += J.T @ k @ J
        rhs += J.T @ f
    from check_bsr_only import matrix as assembled_matrix

    packed = np.zeros((1, pcg.assembly.cap, 20), np.float32)
    packed[0, :count, :4] = ids.view(np.float32)
    packed[0, :count, 4:8] = weights
    packed[0, :count, 8:11] = forces
    packed[0, :count, 11:17] = np.asarray(K)[:, *np.triu_indices(3)]
    batch.contact_inputs.copy_(packed)
    body.initialize()
    gpu_rhs = pcg.assembly.residual[body.soft_n :, :, 0].numpy().ravel()
    np.testing.assert_allclose(gpu_rhs, rhs, rtol=2e-5, atol=2e-6)
    inv = rigid.inverse[:, :, :, 0].numpy()
    for b in range(3):
        np.testing.assert_allclose(
            inv[b],
            np.linalg.inv(A[6 * b : 6 * b + 6, 6 * b : 6 * b + 6]),
            rtol=3e-5,
            atol=2e-6,
        )
    # Consume the actual dynamic BSR publication, including its body cross blocks.
    pcg.initialize()
    assembly()
    published, _, _ = assembled_matrix(pcg)
    published = published[body.soft_n * 3 :, body.soft_n * 3 :]
    np.testing.assert_allclose(published, A, rtol=3e-5, atol=2e-4)
    direction = rng.normal(size=18).astype(np.float32)
    actual = published @ direction
    np.testing.assert_allclose(actual, A @ direction, rtol=3e-5, atol=2e-4)
    assert np.linalg.norm(A[:6, 6:12]) > 0
    np.testing.assert_allclose(rhs.reshape(3, 6)[:, :3].sum(0), 0, atol=1e-6)
    pcg.history.zero_()
    pcg.solve()
    solved = pcg.assembly.displacement[body.soft_n :, :, 0].numpy().ravel()
    if count == 3:
        expected_solution = np.linalg.solve(A, rhs)
    else:
        # The larger fixture is not solved exactly in the fixed inner budget.
        # Compare the same finite PCG iteration against an independent matrix.
        from check_bsr_only import reference

        preconditioner = np.zeros_like(A)
        for b in range(3):
            block = slice(6 * b, 6 * b + 6)
            preconditioner[block, block] = np.linalg.inv(A[block, block])
        expected_solution, _ = reference(
            A,
            preconditioner,
            rhs,
            np.zeros(18),
            pcg.inner - int(pcg.residual_forwarding),
            True,
        )
    np.testing.assert_allclose(solved, expected_solution, rtol=2e-5, atol=2e-7)
    # Check the rotational inertia RHS against the scalar energy, independently
    # of the contact Jacobian oracle above. B is a matrix target, not a rotation.
    # Empty the active intervals without destroying their reserved addresses.
    pcg.assembly.contact_ends[0].copy_(local.contact_offsets[0][: body.geometry_n])
    target = inertia.copy()
    target[0, :, :3] += rng.normal(size=(3, 3)).astype(np.float32) * 0.01
    target[0, :, 3:] += rng.normal(size=(3, 9)).astype(np.float32) * 0.03
    rigid.inertia.copy_(target)
    from check_bsr_only import matrix as assembled_matrix
    body.initialize()
    inertial_force = pcg.assembly.residual[body.soft_n :, :, 0].numpy().ravel()
    fd_force = []
    for b, model in enumerate(sim.worlds[0].model.bodies):
        inertia_body = params[0, b, 1:].reshape(3, 3).astype(float)
        second_moment = np.trace(inertia_body) * 0.5 * np.eye(3) - inertia_body

        def energy(delta):
            angle = np.linalg.norm(delta[3:])
            cross = skew(delta[3:])
            exp = (
                (
                    np.eye(3)
                    + np.sin(angle) / angle * cross
                    + (1 - np.cos(angle)) / angle**2 * cross @ cross
                )
                if angle
                else np.eye(3)
            )
            rr = exp @ rotations[b] - target[0, b, 3:].reshape(3, 3)
            tt = pose[b, :3].astype(float) + delta[:3] - target[0, b, :3]
            return (
                model.mass * np.dot(tt, tt) + np.trace(rr @ second_moment @ rr.T)
            ) / (2 * dt**2)

        for k in range(6):
            delta = np.zeros(6)
            delta[k] = 1e-6
            fd_force.append(-(energy(delta) - energy(-delta)) / 2e-6)
    np.testing.assert_allclose(inertial_force, fd_force, rtol=5e-5, atol=1e-5)
    result = dict(
        status="pass",
        primitive=args.primitive,
        contacts=count,
        inertia_gradient_max_abs=float(np.max(np.abs(inertial_force - fd_force))),
        solution_max_abs=float(np.max(np.abs(solved - expected_solution))),
        force_max_abs=float(np.max(np.abs(gpu_rhs - rhs))),
        action_max_abs=float(np.max(np.abs(actual - A @ direction))),
        offdiag_norm=float(np.linalg.norm(A[:6, 6:12])),
    )
    # Retiring every contact must also remove rigid cross-body support.
    slots.previous[0, :count] = np.arange(count)
    slots.control[0] = np.array([2, count, 0, 1], np.int32)
    batch.integration.status[0, 1] = 0
    batch.degrees.zero_()
    assembly.call_retire()
    for stage in assembly.refresh:
        stage()
    assembly()
    assert not pcg.assembly.diagnostic.numpy().any()
    rows = pcg.assembly.rows.numpy()
    columns = pcg.assembly.metadata.numpy()[:, 0]
    for index in range(3):
        own = body.soft_n + 2 * index
        for row in (own, own + 1):
            np.testing.assert_array_equal(
                columns[rows[4 * row] : rows[4 * row + 1]], [own, own + 1]
            )
    result["retired_rigid_support"] = True
    out = Path(
        "results/primitive-geometry-attempt/operator.json"
        if args.primitive
        else "results/multi-rigid-body-design/operator.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
