# ruff: noqa: E402, E741
"""Compare production body force/action/preconditioner to explicit J^T K J."""

import json
from pathlib import Path
import sys

sys.path[:0] = ["src", "tests/body"]
import numpy as np
import torch
from check_rigid import make_scene
from vertex_lab.fields import Field
from vertex_lab.body_model import rotation
from vertex_lab.packing import incidence


def skew(r):
    x, y, z = r
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def main():
    sim = make_scene()
    batch = sim.runtime_batches[0]
    body = batch.rigid_bodies
    local = batch.compact_local
    pcg = local.pcg
    body.mode.zero_()
    pipeline = batch.nonlocal_step
    pipeline.complete.predict()
    body.state("begin")
    # Rotated anisotropic inertia and a matching target isolate contact while
    # checking the frame convention used by the actual body operator.
    pose = body.committed.cpu().numpy()[0]
    rotations, inertias = [], []
    params = body.params.cpu().numpy()
    for b in range(3):
        axis = np.array([1 + b, 2 - b, 3.0])
        axis /= np.linalg.norm(axis)
        angle = 0.3 * (b + 1)
        pose[b, 3:] = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
        rotations.append(rotation(pose[b, 3:]))
        inertia_body = np.diag([2e-5, 3e-5, 4e-5]) * (1 + b * 0.2)
        params[0, b, 1:] = inertia_body.ravel()
        inertias.append(rotations[-1] @ inertia_body @ rotations[-1].T)
    body.params.copy_(torch.from_numpy(params).cuda())
    body.trial.copy_(torch.from_numpy(pose[None]).cuda())
    inertia = np.zeros((1, 3, 12), np.float32)
    inertia[0, :, :3] = pose[:, :3]
    inertia[0, :, 3:] = np.array(rotations).reshape(3, 9)
    body.inertia.copy_(torch.from_numpy(inertia).cuda())
    body.publish(body.trial, pipeline.trial)
    ids = np.array([[9, 10, 17, 18], [11, 19, 25, 26], [9, 12, 13, 27]], np.int32)
    weights = np.array(
        [[0.3, 0.7, -0.4, -0.6], [1, -0.2, -0.3, -0.5], [0.8, 0.1, 0.1, -1]], np.float32
    )
    offsets, inc = incidence(ids, body.geometry_n)
    I = local.values["AllI"]
    layout = local.layout
    I[
        0, layout[Field.contact_offsets] : layout[Field.contact_offsets] + len(offsets)
    ] = torch.from_numpy(offsets).cuda()
    I[0, layout[Field.contact_inc] : layout[Field.contact_inc] + len(inc)] = (
        torch.from_numpy(inc).cuda()
    )
    slots = batch.contact_slots.tensors
    slots["rows"][0, :3] = torch.arange(3, device="cuda")
    batch.storage["count"][0, 1] = 3
    slots["ids"][0, :, :3] = torch.from_numpy(ids.T.copy()).cuda()
    slots["weights"][0, :, :3] = torch.from_numpy(weights.T.copy()).cuda()
    rng = np.random.default_rng(42)
    normals = rng.normal(size=(3, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    K = []
    B = []
    forces = rng.normal(size=(3, 3)).astype(np.float32)
    q = batch.args[2].view(1, body.geometry_n, 3)[0].cpu().numpy()
    owners = sim.worlds[0].model.data["vertex_body"]
    for s in range(3):
        normal = normals[s]
        outer = np.outer(normal, normal)
        packed = outer[np.triu_indices(3)].astype(np.float32)
        local.values["ContactData"][0, 6:12, s] = torch.from_numpy(packed).cuda()
        local.values["ContactResponse"][0, :, s] = torch.tensor(
            [*forces[s], 2.0 + s, 17.0 + s], device="cuda"
        )
        K.append((2 + s) * np.eye(3) + (17 + s) * outer)
        J = np.zeros((3, 18))
        for v, w in zip(ids[s], weights[s]):
            b = owners[v]
            J[:, 6 * b : 6 * b + 6] += w * np.c_[np.eye(3), -skew(q[v] - pose[b, :3])]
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
    body.local("init")
    gpu_rhs = pcg.residual[body.soft_n :, :, 0].cpu().numpy().ravel()
    np.testing.assert_allclose(gpu_rhs, rhs, rtol=2e-5, atol=2e-6)
    inv = body.inverse[:, :, :, 0].cpu().numpy()
    for b in range(3):
        np.testing.assert_allclose(
            inv[b],
            np.linalg.inv(A[6 * b : 6 * b + 6, 6 * b : 6 * b + 6]),
            rtol=3e-5,
            atol=2e-6,
        )
    direction = rng.normal(size=18).astype(np.float32)
    pcg.direction.zero_()
    pcg.direction[body.soft_n :, :, 0] = torch.from_numpy(
        direction.reshape(6, 3)
    ).cuda()
    body.local("action")
    actual = pcg.action[body.soft_n :, :, 0].cpu().numpy().ravel()
    np.testing.assert_allclose(actual, A @ direction, rtol=3e-5, atol=2e-4)
    assert np.linalg.norm(A[:6, 6:12]) > 0
    np.testing.assert_allclose(rhs.reshape(3, 6)[:, :3].sum(0), 0, atol=1e-6)
    # The action pass reused consumed response-force channels. Restore the
    # independently supplied force before initializing a second linear solve.
    local.values["ContactResponse"][0, :3, :3] = torch.from_numpy(
        forces.T.copy()
    ).cuda()
    body.local("init")
    pcg.reduce_kernels["init"](pcg.products, pcg.scalars, 0)
    for iteration in range(6):
        pcg.matrix_action()
        pcg.vector_kernels["final" if iteration == 5 else "update"](
            *pcg.vector_args, iteration % 2
        )
        if iteration != 5:
            pcg.reduce_kernels["update"](pcg.products, pcg.scalars, iteration % 2)
            pcg.vector_kernels["direction"](*pcg.vector_args, iteration % 2)
    solved = pcg.displacement[body.soft_n :, :, 0].cpu().numpy().ravel()
    expected_solution = np.linalg.solve(A, rhs)
    np.testing.assert_allclose(solved, expected_solution, rtol=2e-5, atol=2e-7)
    # Check the rotational inertia RHS against the scalar energy, independently
    # of the contact Jacobian oracle above. B is a matrix target, not a rotation.
    I[
        0,
        layout[Field.contact_offsets] : layout[Field.contact_offsets]
        + body.geometry_n
        + 1,
    ] = 0
    target = inertia.copy()
    target[0, :, :3] += rng.normal(size=(3, 3)).astype(np.float32) * 0.01
    target[0, :, 3:] += rng.normal(size=(3, 9)).astype(np.float32) * 0.03
    body.inertia.copy_(torch.from_numpy(target).cuda())
    body.local("init")
    inertial_force = pcg.residual[body.soft_n :, :, 0].cpu().numpy().ravel()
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
        inertia_gradient_max_abs=float(np.max(np.abs(inertial_force - fd_force))),
        solution_max_abs=float(np.max(np.abs(solved - expected_solution))),
        force_max_abs=float(np.max(np.abs(gpu_rhs - rhs))),
        action_max_abs=float(np.max(np.abs(actual - A @ direction))),
        offdiag_norm=float(np.linalg.norm(A[:6, 6:12])),
    )
    out = Path("results/multi-rigid-body-design/operator.json")
    out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
