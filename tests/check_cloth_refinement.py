"""Fixed-material refinement oracles; does not certify contact dynamics."""

# ruff: noqa: E402
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.model.cloth import rectangular_cloth_mesh


from vertex_lab.common.runtime import Tensor


def _host(value):
    """Explicit export for the independent host-side oracle."""
    return value.numpy() if isinstance(value, Tensor) else value


def bending_energy(model, x):
    active = _host(model.data.edge_indices)[:, 1] >= 0
    e = _host(model.data.edge_indices)[active]
    a, b, c, d = (x[e[:, i]] for i in range(4))
    n0 = np.cross(c - a, d - a)
    n1 = np.cross(d - b, c - b)
    n0 /= np.linalg.norm(n0, axis=1)[:, None]
    n1 /= np.linalg.norm(n1, axis=1)[:, None]
    edge = d - c
    edge /= np.linalg.norm(edge, axis=1)[:, None]
    theta = np.arctan2(np.sum(np.cross(n0, n1) * edge, axis=1), np.sum(n0 * n1, axis=1))
    # Same native energy coefficient used by bending_force.
    k = (
        _host(model.data.edge_bending_properties)[active, 0]
        * _host(model.data.edge_rest_length)[active]
    )
    return float(0.5 * np.sum(k * theta**2))


def measure(material, n, size=0.37):
    q, tri = rectangular_cloth_mesh((0, 0, 0), n=n, size=size)
    m = material.create_model(q, tri)
    q, tri = _host(q), _host(tri)
    # Evaluate homogeneous stretch with each triangle's own reference frame.
    x = q @ np.diag([1.1, 0.97, 1.0])
    F = np.stack(
        (x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), -1
    ) @ _host(m.data.tri_poses)
    metric = F.swapaxes(1, 2) @ F
    J = np.linalg.norm(np.cross(F[:, :, 0], F[:, :, 1]), axis=1)
    mu, lam, eta = _host(m.data.tri_materials)[:, :3].astype(float).T
    # Material preparation uses ln=mu+lambda, alpha=1+mu/ln.
    density = (
        0.5 * mu * (np.trace(metric, axis1=1, axis2=2) - 2)
        - mu * (J - 1)
        + 0.5 * (mu + lam) * (J - 1) ** 2
    )
    membrane = float(np.sum(_host(m.data.tri_areas) * density))
    # An affine symmetric velocity field gives this uniform rest metric rate,
    # transformed into each triangle's orthonormal rest basis through F.
    dF = np.stack(
        (
            (q @ np.diag([0.03, -0.01, 0]))[tri[:, 1]]
            - (q @ np.diag([0.03, -0.01, 0]))[tri[:, 0]],
            (q @ np.diag([0.03, -0.01, 0]))[tri[:, 2]]
            - (q @ np.diag([0.03, -0.01, 0]))[tri[:, 0]],
        ),
        -1,
    ) @ _host(m.data.tri_poses)
    F0 = np.stack(
        (q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]]), -1
    ) @ _host(m.data.tri_poses)
    rate = F0.swapaxes(1, 2) @ dF + dF.swapaxes(1, 2) @ F0
    dissipation = float(
        np.sum(_host(m.data.tri_areas) * eta * np.sum(rate * rate, axis=(1, 2)))
    )
    energies = []
    curvature = 3.0
    for angle in [0, np.pi / 4]:
        direction = np.array([np.cos(angle), np.sin(angle)])
        u = q[:, :2] @ direction
        v = q[:, :2] @ np.array([-direction[1], direction[0]])
        x = np.c_[
            np.sin(curvature * u) / curvature,
            v,
            (1 - np.cos(curvature * u)) / curvature,
        ]
        energies.append(bending_energy(m, x))
    return dict(
        grid=n,
        vertices=n * n,
        mass_kg=float(_host(m.data.particle_mass).astype(float).sum()),
        membrane_energy_J=membrane,
        metric_dissipation_W=dissipation,
        cylinder_axis_energy_J=energies[0],
        cylinder_diagonal_energy_J=energies[1],
        continuum_cylinder_energy_J=0.5
        * material.bending_rigidity
        * size**2
        * curvature**2,
        # A frozen, newly active plane trial: lambda=0, prior at zero depth,
        # current penetration=.1mm, with the existing k0=1600N/m per vertex.
        frozen_plane_trial_force_N=n * n * 1600 * 0.0001,
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "--output",
        type=Path,
        default=Path("results/cloth-refinement/material-audit.json"),
    )
    a = p.parse_args()
    cfg = json.loads(Path("configs/franka/fold-cloth.json").read_text())
    material = ShellMaterial(**cfg["material"])
    rows = [measure(material, n) for n in [21, 41, 75]]
    for key in ["mass_kg", "membrane_energy_J", "metric_dissipation_W"]:
        vals = np.array([r[key] for r in rows])
        np.testing.assert_allclose(vals, vals[-1], rtol=2e-5)
    np.testing.assert_allclose(
        rows[-1]["mass_kg"], material.areal_density * 0.37**2, rtol=1e-6
    )
    expected_membrane = 0.37**2 * (
        0.5
        * (material.membrane_modulus / (2 * (1 + material.poisson)))
        * (1.1**2 + 0.97**2 - 2)
        - (material.membrane_modulus / (2 * (1 + material.poisson))) * (1.1 * 0.97 - 1)
        + 0.5
        * (
            material.membrane_modulus * material.poisson / (1 - material.poisson**2)
            + material.membrane_modulus / (2 * (1 + material.poisson))
        )
        * (1.1 * 0.97 - 1) ** 2
    )
    np.testing.assert_allclose(
        rows[-1]["membrane_energy_J"], expected_membrane, rtol=2e-5
    )
    for r in rows:
        np.testing.assert_allclose(
            r["cylinder_axis_energy_J"] / r["continuum_cylinder_energy_J"],
            1 - 1 / (r["grid"] - 1),
            rtol=2e-5,
        )
    delta = {
        k: rows[1][k] / rows[2][k] - 1
        for k in [
            "mass_kg",
            "membrane_energy_J",
            "metric_dissipation_W",
            "cylinder_axis_energy_J",
            "cylinder_diagonal_energy_J",
        ]
    }
    result = dict(
        passed=True,
        scope="Static material quadrature and refinement; no dynamic/contact convergence claim",
        material=cfg["material"],
        rows=rows,
        grid41_vs75_relative_difference=delta,
        plane_probe="Analytic frozen initial AL normal force, all vertices active at identical 0.1mm penetration and zero prior depth; not a simulated support force.",
        known_limitations=[
            "Hinge bending retains triangulation/orientation bias.",
            "Per-contact AL coefficients have no area weighting.",
            "Equal iteration budgets do not imply equal solve error.",
        ],
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
