# ruff: noqa: E402
"""Frozen-system diagnostic: sample existing and exact directions without adoption."""

import sys

sys.path[:0] = ["src", "tests/grasp", "tests/motosim"]
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from state_snapshot import snapshot
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.fields import Field

ap = argparse.ArgumentParser()
ap.add_argument("directory", type=Path)
ap.add_argument("--frame", type=int, default=11)
ap.add_argument("--outer", type=int, default=4)
ap.add_argument("--compare-rf", action="store_true")
a = ap.parse_args()
meta = json.loads((a.directory / "run.json").read_text())
m = Model.load(a.directory / "model.npz")
sim = Simulation(
    [m],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=meta["cache_capacity"],
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
sim.enable_graph()
saved_trajectory = np.load(a.directory / "trajectory.npz")
reference = saved_trajectory["q"]
if not 1 <= a.frame < len(reference):
    ap.error("frame must address a saved accepted step")


def replay_control(frame):
    if m.joints:
        target = sim.worlds[0].joint_control
        target.copy_(target.new_tensor(saved_trajectory["control"][frame - 1]))


for frame in range(1, a.frame):
    replay_control(frame)
    sim.step()
replay_control(a.frame)
np.testing.assert_array_equal(sim.worlds[0].positions(), reference[a.frame - 1])
sim.graph = None
b = sim.runtime_batches[0]
dual = b.nonlocal_step
pcg = b.compact_local.pcg
bodies = b.rigid_bodies
v = b.compact_local.values
n = m.soft_vertex_count
outer = 0
initial_rhs = None
initial_history = None


def cpu(x):
    return x.detach().cpu().numpy().copy()


original_init = pcg.initialize


def initialize(*args):
    global outer, initial_rhs, initial_history
    outer += 1
    original_init(*args)
    initial_rhs = cpu(pcg.residual).reshape(-1).astype(float)
    initial_history = cpu(pcg.history).reshape(-1).astype(float)


pcg.initialize = initialize
oldstate = dual.state
results = {}


def probe():
    saved = snapshot(sim)

    def reset():
        for t, old in saved:
            t.copy_(old)

    f0 = initial_rhs.copy()
    d = cpu(pcg.displacement).reshape(-1).astype(float)
    d[: 3 * n] = cpu(dual.state_args[3])[0, :n].reshape(-1)
    old_linear = cpu(pcg.residual).reshape(-1).astype(float)
    size = len(d)
    A = np.empty((size, size))
    for j in range(size):
        pcg.direction.zero_()
        pcg.direction.view(-1)[j] = 1
        pcg.base.matrix_action()
        A[:, j] = cpu(pcg.action).reshape(-1)
    reset()
    exact = np.linalg.solve((A + A.T) * 0.5, f0)
    # Dimensionless scaled residual uses the same frozen block inverse for every
    # sample, avoiding comparisons of unscaled force and torque norms.
    inv = cpu(pcg.inverse)[:n, :, 0]
    M = np.zeros_like(A)
    for i in range(n):
        block = np.zeros((3, 3))
        ix = np.triu_indices(3)
        block[ix] = inv[i]
        block[(ix[1], ix[0])] = inv[i]
        M[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = block
    for i, h in enumerate(cpu(pcg.body_inverse)[..., 0]):
        M[3 * n + 6 * i : 3 * n + 6 * i + 6, 3 * n + 6 * i : 3 * n + 6 * i + 6] = h
    rho0 = float(f0 @ M @ f0)
    count = int(v["ContactCounts"][0, 1].item())
    slots = v["SlotRows"][0, :count].long()
    normals = cpu(v["ContactData"][0, 3:6, slots]).T.astype(float)
    # PCG reuses these channels for K(Jp); evaluate the physical force before
    # classifying activity, then restore the complete frozen solver state.
    pcg.base.initialize_rf(*b.args, 0)
    np.testing.assert_allclose(cpu(pcg.residual).reshape(-1), f0, rtol=1e-6, atol=1e-6)
    response0 = cpu(v["ContactResponse"][0, :3, slots]).T.astype(float)
    reset()
    active0 = np.einsum("ij,ij->i", response0, normals) > 0
    ids = cpu(v["SlotIds"][0, :, slots]).T
    weights = cpu(v["SlotWeights"][0, :, slots]).T.astype(float)
    data = cpu(v["ContactData"][0, :, slots]).T.astype(float)
    contact_state = cpu(v["SlotState"][0, :, slots]).T.astype(float)
    keys = cpu(b.contact_slots.tensors["keys"][0, :, slots]).T
    q0 = cpu(dual.trial)[0].astype(float)
    gap0 = np.einsum("ij,ij->i", np.sum(weights[:, :, None] * q0[ids], axis=1), normals)
    table = cpu(v["PlaneTable"])[0].astype(float)
    plane_state = cpu(v["PlaneState"])[:, :n, :, 0].astype(float)
    plane_prior = cpu(v["PlaneDepth"])[:, :n, 0].astype(float)
    plane_live = cpu(v["PlaneActive"])[:, :n, 0] != 0

    def plane_response(q):
        depth = table[:, 3, None] - table[:, :3] @ q[:n].T
        eff = np.where(depth < 0, depth, depth - table[:, 10, None] * plane_prior)
        lam = np.einsum("pvi,pi->pv", plane_state[:, :, :3], table[:, :3])
        force = np.maximum(0, lam + plane_state[:, :, 3] * eff) * plane_live
        return depth, force

    plane_depth0, plane_force0 = plane_response(q0)
    body_pose0 = cpu(bodies.trial)[0].astype(float)
    owners = m.data["vertex_body"]
    response_coeff = cpu(v["ContactResponse"][0, 3:5, slots]).T.astype(float)
    offset = int(sim.worlds[0].header[Field.old_q])
    prior_q = cpu(b.args[1]).reshape(-1)[offset : offset + 3 * len(q0)].reshape(-1, 3)

    def mesh_scatter(forces):
        out = np.zeros((n, 3))
        for corner in range(4):
            live = (ids[:, corner] >= 0) & (ids[:, corner] < n)
            np.add.at(
                out, ids[live, corner], weights[live, corner, None] * forces[live]
            )
        return out

    def plane_vector(q, continuous=False):
        _, fn = plane_response(q)
        normal = table[:, :3]
        slip = q[None, :n] - prior_q[None, :n]
        ns = np.einsum("pvi,pi->pv", slip, normal)
        ln = np.einsum("pvi,pi->pv", plane_state[:, :, :3], normal)
        if continuous:
            depth = table[:, 3, None] - table[:, :3] @ q[:n].T
            fn = (
                np.maximum(
                    0,
                    ln
                    + plane_state[:, :, 3] * (depth - table[:, 10, None] * plane_prior),
                )
                * plane_live
            )
        tangent = plane_state[:, :, :3] - ln[:, :, None] * normal[:, None]
        tangent -= plane_state[:, :, 3, None] * (
            slip - ns[:, :, None] * normal[:, None]
        )
        tangent *= np.minimum(
            1,
            table[:, 8, None] * fn / np.maximum(np.linalg.norm(tangent, axis=2), 1e-30),
        )[:, :, None]
        force = fn[:, :, None] * normal[:, None] + tangent
        force -= (table[:, 9, None] * np.minimum(ns, 0) * (fn > 0))[
            :, :, None
        ] * normal[:, None]
        return np.sum(force * plane_live[:, :, None], axis=0)

    plane_vector0 = plane_vector(q0)
    directions = [("rf_pcg", d), ("direct_fp64", exact)]
    if a.compare_rf:
        history = initial_history
        image = A @ history
        curvature = float(history @ image)
        seed = history * (float(history @ f0) / curvature if curvature > 0 else 0)
        x, residual = np.zeros_like(f0), f0.copy()
        z = M @ residual
        direction = z.copy()
        rho = float(residual @ z)
        for _ in range(meta["inner"]):
            action = A @ direction
            denom = float(direction @ action)
            if denom <= 0 or rho <= 1e-28:
                break
            alpha = rho / denom
            x += alpha * direction
            residual -= alpha * action
            z = M @ residual
            next_rho = float(residual @ z)
            direction = z + (next_rho / rho) * direction
            rho = next_rho
        directions += [("rf_seed_only", seed), ("unseeded_same_actions_fp64", x)]
    rows = []
    scales = [0, 0.0001, 0.001, 0.01, 0.03125, 0.0625, 0.125, 0.25, 0.5, 0.75, 1]
    for label, step in directions:
        for alpha in scales:
            reset()
            dual.state_args[3][0, :n].copy_(
                torch.tensor(
                    (alpha * step[: 3 * n]).reshape(n, 3),
                    device="cuda",
                    dtype=torch.float32,
                )
            )
            pcg.displacement.copy_(
                torch.tensor(
                    (alpha * step).reshape(pcg.displacement.shape),
                    device="cuda",
                    dtype=torch.float32,
                )
            )
            oldstate("trial_step")
            bodies.state("trial")
            bodies.publish(bodies.trial, dual.trial)
            # Keep slots, normals, weights, lambda, stiffness and physical prior fixed.
            pcg.base.initialize_rf(*b.args, 0)
            f = cpu(pcg.residual).reshape(-1).astype(float)
            fc = cpu(v["ContactResponse"][0, :3, slots]).T.astype(float)
            active = np.einsum("ij,ij->i", fc, normals) > 0
            predicted = f0 - alpha * A @ step
            plane_depth, plane_force = plane_response(cpu(dual.trial)[0].astype(float))
            rows.append(
                dict(
                    direction=label,
                    alpha=alpha,
                    soft_rhs_N=float(np.linalg.norm(f[: 3 * n])),
                    predicted_soft_rhs_N=float(np.linalg.norm(predicted[: 3 * n])),
                    relative_scaled_rhs=float(np.sqrt(max(0, f @ M @ f) / rho0)),
                    linear_relative_scaled_rhs=float(
                        np.sqrt(max(0, predicted @ M @ predicted) / rho0)
                    ),
                    force_dot_direction=float(f @ step),
                    newly_active=int(np.sum(active & ~active0)),
                    deactivated=int(np.sum(~active & active0)),
                    plane_force_sum_N=float(plane_force.sum()),
                    plane_newly_active=int(
                        np.sum((plane_force > 0) & (plane_force0 == 0))
                    ),
                    plane_deactivated=int(
                        np.sum((plane_force == 0) & (plane_force0 > 0))
                    ),
                    plane_depth_branch_crossings=int(
                        np.sum((plane_depth < 0) != (plane_depth0 < 0))
                    ),
                    plane_branch_jump_bound_N=float(
                        np.sum(
                            plane_state[:, :, 3]
                            * table[:, 10, None]
                            * plane_prior
                            * ((plane_depth < 0) != (plane_depth0 < 0))
                        )
                    ),
                    max_soft_move_m=float(
                        np.linalg.norm(
                            (alpha * step[: 3 * n]).reshape(n, 3), axis=1
                        ).max()
                    ),
                )
            )
            if alpha == 1:
                q1 = cpu(dual.trial)[0].astype(float)
                linear_q = np.zeros_like(q0)
                linear_q[:n] = step[: 3 * n].reshape(n, 3)
                rigid_step = step[3 * n :].reshape(-1, 6)
                for body_index in range(len(m.bodies)):
                    use = owners == body_index
                    linear_q[use] = rigid_step[body_index, :3] + np.cross(
                        rigid_step[body_index, 3:], q0[use] - body_pose0[body_index, :3]
                    )
                relative = np.sum(
                    weights[:, :, None] * linear_q[np.maximum(ids, 0)], axis=1
                )
                knormal = np.sum(normals * relative, axis=1)
                mesh_action = (
                    response_coeff[:, :1] * relative
                    + response_coeff[:, 1:] * knormal[:, None] * normals
                )
                inactive_error = mesh_scatter(
                    mesh_action * ((~active0) & (~active))[:, None]
                )
                mesh_error = mesh_scatter(fc - response0 + mesh_action)
                plane_action = np.zeros((n, 3))
                for plane, normal in enumerate(table[:, :3]):
                    active_plane = (plane_force0[plane] > 0) & plane_live[plane]
                    k = plane_state[plane, :, 3] * active_plane
                    dp = linear_q[:n]
                    plane_action += k[:, None] * (
                        dp if table[plane, 8] > 0 else (dp @ normal)[:, None] * normal
                    )
                    ns0 = (q0[:n] - prior_q[:n]) @ normal
                    plane_action += (
                        table[plane, 9] * active_plane * (ns0 < 0) * (dp @ normal)
                    )[:, None] * normal
                plane_error = plane_vector(q1) - plane_vector0 + plane_action
                branch_error = (
                    plane_vector(q1) - plane_vector(q1, continuous=True)
                ) - (plane_vector0 - plane_vector(q0, continuous=True))
                error = (f - predicted)[: 3 * n].reshape(n, 3)
                bulk_error = error - mesh_error - plane_error
                rows[-1]["force_model_error"] = {
                    "total_L2_N": float(np.linalg.norm(error)),
                    "mesh_L2_N": float(np.linalg.norm(mesh_error)),
                    "mesh_stayed_inactive_action_L2_N": float(
                        np.linalg.norm(inactive_error)
                    ),
                    "mesh_stayed_inactive_rows": int(np.sum((~active0) & (~active))),
                    "plane_L2_N": float(np.linalg.norm(plane_error)),
                    "plane_depth_branch_force_error_L2_N": float(
                        np.linalg.norm(branch_error)
                    ),
                    "bulk_and_roundoff_L2_N": float(np.linalg.norm(bulk_error)),
                    "inactive_alignment_fraction": float(
                        np.sum(error * inactive_error)
                        / max(np.sum(error * error), 1e-30)
                    ),
                }
                if len(table) == 1:
                    normal = table[0, :3]
                    pe_n = (plane_error @ normal)[:, None] * normal
                    groups = {
                        "newly_active": (plane_force0[0] == 0) & (plane_force[0] > 0),
                        "deactivated": (plane_force0[0] > 0) & (plane_force[0] == 0),
                        "stayed_active": (plane_force0[0] > 0) & (plane_force[0] > 0),
                    }
                    rows[-1]["force_model_error"]["plane_normal_L2_N"] = float(
                        np.linalg.norm(pe_n)
                    )
                    rows[-1]["force_model_error"]["plane_tangent_L2_N"] = float(
                        np.linalg.norm(plane_error - pe_n)
                    )
                    rows[-1]["force_model_error"]["plane_by_activity_L2_N"] = {
                        label: float(np.linalg.norm(plane_error[use]))
                        for label, use in groups.items()
                    }
                gap1 = np.einsum(
                    "ij,ij->i", np.sum(weights[:, :, None] * q1[ids], axis=1), normals
                )
                fn = np.einsum("ij,ij->i", fc, normals)
                examples = []
                for index in np.argsort(fn)[-5:][::-1]:
                    examples.append(
                        dict(
                            key=keys[index].tolist(),
                            ids=ids[index].tolist(),
                            owners=m.data["vertex_body"][ids[index]].tolist(),
                            normal_force_N=float(fn[index]),
                            normal_force_before_N=float(
                                response0[index] @ normals[index]
                            ),
                            stiffness_N_m=float(contact_state[index, 3]),
                            multiplier_normal_N=float(
                                contact_state[index, :3] @ normals[index]
                            ),
                            radius_m=float(data[index, 15]),
                            gap_before_m=float(gap0[index]),
                            gap_after_m=float(gap1[index]),
                            relaxation_m=float(data[index, 14]),
                        )
                    )
                rows[-1]["strongest_contacts"] = examples
            print(rows[-1], flush=True)
    reset()
    np.testing.assert_array_equal(
        cpu(dual.trial),
        next(
            old.cpu().numpy()
            for t, old in saved
            if t.data_ptr() == dual.trial.data_ptr() and t.shape == dual.trial.shape
        ),
    )
    eig = np.linalg.eigvalsh((A + A.T) * 0.5)
    results.update(
        frame=a.frame,
        outer=a.outer,
        duplicates_unchanged=True,
        AL_and_geometry_frozen=True,
        rows=rows,
        spectrum=[float(eig[0]), float(eig[-1])],
        symmetry_relative=float(np.linalg.norm(A - A.T) / np.linalg.norm(A)),
        pcg_linear_soft_residual_N=float(np.linalg.norm((f0 - A @ d)[: 3 * n])),
        recurrence_soft_residual_N=float(np.linalg.norm(old_linear[: 3 * n])),
        f_dot_d=float(f0 @ d),
        dAd=float(d @ A @ d),
        direct_linear_residual=float(np.linalg.norm(f0 - A @ exact)),
    )
    np.savez_compressed(
        a.directory / f"overshoot-frame{a.frame}-outer{a.outer}-system.npz",
        operator=A,
        rhs=f0,
        pcg=d,
        direct=exact,
        preconditioner=M,
    )


def state(mode):
    if mode == "trial_step" and outer == a.outer:
        probe()
    oldstate(mode)


dual.state = state
sim.step()
np.testing.assert_array_equal(sim.worlds[0].positions(), reference[a.frame])
results["trajectory_bitwise_unchanged"] = True
(a.directory / f"overshoot-frame{a.frame}-outer{a.outer}-scan.json").write_text(
    json.dumps(results, indent=2) + "\n"
)
print("Restored trajectory bitwise identical", flush=True)
