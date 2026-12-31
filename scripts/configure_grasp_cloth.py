"""Set membrane and bending properties independently on an existing grasp scene."""

from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from enjade.api.model import Model  # noqa: E402


def configure(
    source: Path,
    output: Path,
    membrane_modulus: float = 4000.0,
    poisson: float = 0.25,
    membrane_damping_time: float = 0.0002,
    bending_rigidity: float = 7.111111111111113e-7,
    bending_damping_time: float = 0.0005,
) -> None:
    values = np.array(
        [
            membrane_modulus,
            poisson,
            membrane_damping_time,
            bending_rigidity,
            bending_damping_time,
        ]
    )
    if (
        not np.isfinite(values).all()
        or membrane_modulus <= 0
        or not -1 < poisson < 0.5
        or min(membrane_damping_time, bending_rigidity, bending_damping_time) < 0
    ):
        raise ValueError("Invalid cloth material parameters")
    m = Model.load(source / "model.npz")
    original = m.clone()
    mo = dict(np.load(source / "motion.npz"))
    group = mo["group"]
    tri = m.data.tri_indices
    cloth = (group[tri] == 0).all(1)
    mu = membrane_modulus / (2 * (1 + poisson))
    lam = membrane_modulus * poisson / (1 - poisson**2)
    damp = membrane_damping_time * (lam + 2 * mu) / 4
    m.data.tri_materials[cloth, :3] = [mu, lam, damp]
    edges = m.data.edge_indices
    cloth_edges = (group[np.maximum(edges, 0)] == 0).all(1)
    active = cloth_edges & (edges >= 0).all(1)
    e = edges[active]
    x = m.rest.astype(float) / m.units_per_meter
    length = np.linalg.norm(x[e[:, 3]] - x[e[:, 2]], axis=1)
    area = (
        np.linalg.norm(
            np.cross(x[e[:, 2]] - x[e[:, 0]], x[e[:, 3]] - x[e[:, 0]]), axis=1
        )
        + np.linalg.norm(
            np.cross(x[e[:, 3]] - x[e[:, 1]], x[e[:, 2]] - x[e[:, 1]]), axis=1
        )
    ) / 2
    if np.any(area <= 0):
        raise ValueError("Degenerate cloth rest hinge")
    stiffness = bending_rigidity * length / area * m.units_per_meter
    m.data.edge_bending_properties[cloth_edges] = 0
    m.data.edge_bending_properties[active] = np.column_stack(
        [stiffness, stiffness * bending_damping_time]
    )
    m.name = f"{m.name}-cloth-Y{membrane_modulus:g}"
    m.validate()
    for name, value in vars(original.data).items():
        if name not in ["tri_materials", "edge_bending_properties"]:
            np.testing.assert_array_equal(value, vars(m.data)[name])
    np.testing.assert_array_equal(m.rest, original.rest)
    np.testing.assert_array_equal(
        m.data.tri_materials[~cloth], original.data.tri_materials[~cloth]
    )
    np.testing.assert_array_equal(
        m.data.edge_bending_properties[~cloth_edges],
        original.data.edge_bending_properties[~cloth_edges],
    )
    assert m.contact == original.contact
    output.mkdir(parents=True, exist_ok=False)
    m.save(output / "model.npz")
    for name in ["motion.npz", "structure.npz"]:
        if (source / name).exists():
            shutil.copy2(source / name, output / name)
    design = (
        json.loads((source / "design.json").read_text())
        if (source / "design.json").exists()
        else {}
    )
    design["cloth_inputs_unchanged"] = False
    design["cloth_material"] = dict(
        membrane_modulus_N_per_m=membrane_modulus,
        poisson=poisson,
        membrane_mu_N_per_m=mu,
        membrane_lambda_N_per_m=lam,
        membrane_damping_coefficient=damp,
        membrane_damping_time_s=membrane_damping_time,
        bending_rigidity_Nm=bending_rigidity,
        bending_damping_time_s=bending_damping_time,
        source=str(source.resolve()),
        reference_geometry_mass_motion_contact_unchanged=True,
        cloth_weight_N=float(m.data.particle_mass[group == 0].sum()) * 9.81,
        nominal_strain_under_weight_at_30mm_width=float(
            m.data.particle_mass[group == 0].sum()
        )
        * 9.81
        / (membrane_modulus * 0.03),
    )
    design["validation"] = "candidate; full grasp and strain acceptance pending"
    (output / "design.json").write_text(json.dumps(design, indent=2) + "\n")
    print(json.dumps(design["cloth_material"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "data/grasp-core-soft")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--membrane-modulus", type=float, default=4000.0)
    p.add_argument("--poisson", type=float, default=0.25)
    p.add_argument("--membrane-damping-time", type=float, default=0.0002)
    p.add_argument("--bending-rigidity", type=float, default=7.111111111111113e-7)
    p.add_argument("--bending-damping-time", type=float, default=0.0005)
    a = p.parse_args()
    configure(**vars(a))
