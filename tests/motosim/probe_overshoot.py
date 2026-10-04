# ruff: noqa: E402
"""Frozen-system diagnostic: sample existing and exact directions without adoption."""

import sys

sys.path[:0] = ["src", "tests/grasp"]
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from state_snapshot import snapshot
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

ap = argparse.ArgumentParser()
ap.add_argument("directory", type=Path)
ap.add_argument("--frame", type=int, default=11)
ap.add_argument("--outer", type=int, default=4)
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
for _ in range(a.frame - 1):
    sim.step()
reference = np.load(a.directory / "trajectory.npz")["q"]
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


def cpu(x):
    return x.detach().cpu().numpy().copy()


original_init = pcg.initialize


def initialize(*args):
    global outer, initial_rhs
    outer += 1
    original_init(*args)
    initial_rhs = cpu(pcg.residual).reshape(-1).astype(float)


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
    rows = []
    scales = [0, 0.0001, 0.001, 0.01, 0.03125, 0.0625, 0.125, 0.25, 0.5, 0.75, 1]
    for label, step in [("rf_pcg", d), ("direct_fp64", exact)]:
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
                    max_soft_move_m=float(
                        np.linalg.norm(
                            (alpha * step[: 3 * n]).reshape(n, 3), axis=1
                        ).max()
                    ),
                )
            )
            if alpha == 1:
                q1 = cpu(dual.trial)[0].astype(float)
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
