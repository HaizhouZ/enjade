"""Independent CPU force and geometric accounting for passive cloth traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def material_forces(model, q, old, dt):
    tri = model["tri_indices"]
    p = model["tri_poses"].astype(float)
    area = model["tri_areas"].astype(float)
    mu, lam, damp = model["tri_materials"][:, :3].astype(float).T

    def deformation(x):
        return (
            np.stack((x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), -1) @ p
        )

    f, fo = deformation(q), deformation(old)
    cross = np.cross(f[:, :, 0], f[:, :, 1])
    jac = np.linalg.norm(cross, axis=1)
    normal = cross / jac[:, None]
    gj = np.stack((np.cross(f[:, :, 1], normal), np.cross(normal, f[:, :, 0])), -1)
    stress = mu[:, None, None] * f + ((mu + lam) * (jac - 1) - mu)[:, None, None] * gj
    metric = (np.swapaxes(f, -1, -2) @ f - np.swapaxes(fo, -1, -2) @ fo) / dt
    damping = 2 * damp[:, None, None] * (f @ metric)
    coeff = np.stack((-p.sum(1), p[:, 0], p[:, 1]), 1)
    forces = []
    for s in [stress, damping]:
        nodes = -area[:, None, None] * np.einsum("tij,tkj->tki", s, coeff)
        force = np.zeros_like(q)
        np.add.at(force, tri.reshape(-1), nodes.reshape(-1, 3))
        forces.append(force)
    # Autodifferentiation of the angle potential, independent of native gradient code.
    edge = model["edge_indices"]
    valid = np.all(edge >= 0, axis=1)
    edge = edge[valid]
    x = torch.tensor(q, dtype=torch.float64, requires_grad=True)
    previous = torch.tensor(old, dtype=torch.float64)

    def angle(pos):
        a, b, c, d = (pos[edge[:, i]] for i in range(4))
        n1 = torch.linalg.cross(c - a, d - a)
        n2 = torch.linalg.cross(d - b, c - b)
        e = d - c
        l1, l2, le = (torch.linalg.vector_norm(v, dim=-1) for v in (n1, n2, e))
        mask = (l1 >= 1e-6) & (l2 >= 1e-6) & (le >= 1e-6)
        n1 = n1 / l1.clamp(min=1e-30)[:, None]
        n2 = n2 / l2.clamp(min=1e-30)[:, None]
        eh = e / le.clamp(min=1e-30)[:, None]
        return torch.atan2(
            (torch.linalg.cross(n1, n2) * eh).sum(-1), (n1 * n2).sum(-1)
        ), mask

    theta, active = angle(x)
    prior, prior_active = angle(previous)
    rest = torch.tensor(model["edge_rest_angle"][valid].astype(float))
    k = torch.tensor(
        model["edge_bending_properties"][valid].astype(float)
        * model["edge_rest_length"][valid, None]
    )
    delta = torch.remainder(theta - prior + np.pi, 2 * np.pi) - np.pi
    energy = (
        0.5 * k[:, 0] * (theta - rest) ** 2 * active
        + 0.5 * k[:, 1] / dt * delta**2 * active * prior_active
    ).sum()
    forces.append(-torch.autograd.grad(energy, x)[0].numpy())
    return forces


def plane_forces(d, o, q, old):
    result = np.zeros_like(q)
    for pi, table in enumerate(d["plane_table"][o, 0].astype(float)):
        normal = table[:3]
        state = d["plane_state"][o, pi, :, :, 0].astype(float)
        active = d["plane_active"][o, pi, :, 0] != 0
        depth = table[3] - q @ normal
        eff = np.where(
            depth < 0, depth, depth - table[10] * d["plane_depth"][o, pi, :, 0]
        )
        slip = q - old
        oldn = state[:, :3] @ normal
        fn = np.maximum(0, oldn + state[:, 3] * eff) * active
        tangent = (
            state[:, :3]
            - oldn[:, None] * normal
            - state[:, 3, None] * (slip - (slip @ normal)[:, None] * normal)
        )
        tangent *= np.minimum(
            1, table[8] * fn / np.maximum(np.linalg.norm(tangent, axis=1), 1e-30)
        )[:, None]
        result += (
            fn[:, None] * normal
            + tangent
            + (-table[9] * np.minimum(slip @ normal, 0) * (fn > 0))[:, None] * normal
        )
    return result


def analyze(path):
    torch.set_num_threads(1)
    model = np.load(path / "model.npz")
    mass = model["particle_mass"].astype(float)
    rows = []
    for file in sorted(path.glob("deformation-*.npz")):
        d = np.load(file)
        frame = int(file.stem.split("-")[-1])
        vertices = d["vertices"]
        for o in range(20):
            q, old = d["q"][o, 0].astype(float), d["old_q"][o, 0].astype(float)
            elastic, damping, bending = material_forces(model, q, old, 1 / 120)
            inertia = (
                mass[:, None] * 120**2 * (d["inertial_target"][o, 0].astype(float) - q)
            )
            plane = plane_forces(d, o, q, old)
            mesh = d["mesh_force_parts"][o].astype(float).sum(1)
            rhs = d["rhs"][o, vertices, :, 0].astype(float)
            total = (elastic + damping + bending + inertia + plane)[vertices] + mesh
            error = np.linalg.norm(total - rhs, axis=-1)
            for j, v in enumerate(vertices):
                rows.append(
                    dict(
                        frame=frame,
                        outer=o,
                        vertex=int(v),
                        elastic_N=elastic[v].tolist(),
                        damping_N=damping[v].tolist(),
                        bending_N=bending[v].tolist(),
                        inertia_N=inertia[v].tolist(),
                        plane_N=plane[v].tolist(),
                        mesh_N=mesh[j].tolist(),
                        mesh_normal_N=d["mesh_normal_parts"][o, j]
                        .astype(float)
                        .sum(0)
                        .tolist(),
                        rhs_N=rhs[j].tolist(),
                        linear_residual_N=d["residual"][o, v, :, 0].tolist(),
                        accounting_error_N=float(error[j]),
                    )
                )
    result = dict(
        maximum_accounting_error_N=max(r["accounting_error_N"] for r in rows), rows=rows
    )
    (path / "deformation-analysis.json").write_text(json.dumps(result, indent=2))
    print("max force accounting error N", result["maximum_accounting_error_N"])
    for r in rows:
        if (
            r["frame"] == 261
            and r["outer"] == 19
            and r["vertex"] in (82, 83, 84, 123, 124)
        ):
            print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    analyze(parser.parse_args().path)
