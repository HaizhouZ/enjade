# ruff: noqa: E402
"""Check ported input identity and revised grasp setup without loading MotoSim."""

import sys

sys.path[:0] = ["src", "tests/motosim"]
import hashlib
import json
from pathlib import Path

import numpy as np
from scenes import ASSETS, CASES, build, targets

from vertex_lab.common.runtime import Tensor


def _host(value):
    """Explicit export for the independent host-side oracle."""
    return value.numpy() if isinstance(value, Tensor) else value


def main():
    provenance = json.loads((ASSETS / "provenance.json").read_text())
    source = Path(provenance["source_root"])
    for name, sha in provenance["sha256"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == sha, name
    controls = np.array([targets(t) for t in np.linspace(0, 3.4, 409)])
    assert np.isfinite(controls).all()
    np.testing.assert_allclose(controls[:, 1], -controls[:, 2])
    assert np.min(controls[:, 2] - controls[:, 1] - 0.01) > 0.00079
    np.testing.assert_array_equal(targets(0), targets(0.15))
    np.testing.assert_array_equal(targets(0.5), targets(0.7))
    np.testing.assert_array_equal(targets(1.65), targets(2.0))
    for t in (0.15, 0.5, 0.7, 1.65, 2.0, 3.3):
        np.testing.assert_allclose(targets(t - 1e-7), targets(t + 1e-7), atol=1e-12)
    for name in CASES:
        model, meta = build(name)
        assert model.contact.damping == model.contact.plane_damping == 0
        assert model.contact.stiffness == (100 if name == "cloth_ground_box" else 1600)
        assert meta["outer"] == 20 and meta["rf"]
        assert meta["inner"] == (
            10 if name in ("two_gripper_grasping", "cloth_sandwich") else 5
        )
        if model.soft_vertex_count:
            assert model.soft_vertex_count == 121
            np.testing.assert_allclose(
                _host(model.data.particle_mass)[:121].sum(), 0.0004, rtol=1e-6
            )
            # Compare physical hinge angle energy to the source plate law.
            triangles = _host(model.data.tri_indices)
            for edge, length, prop in zip(
                _host(model.data.edge_indices),
                _host(model.data.edge_rest_length),
                _host(model.data.edge_bending_properties),
            ):
                if edge[1] < 0:
                    continue
                adjacent = np.isin(triangles, edge[2:]).sum(1) == 2
                area = _host(model.data.tri_areas)[adjacent].sum()
                angle = 0.37
                native_energy = 0.5 * prop[0] * length * angle**2
                source_energy = 0.5 * meta["bending_Nm"] * length**2 / area * angle**2
                np.testing.assert_allclose(native_energy, source_energy, rtol=2e-6)
        if name == "box_stacking":
            np.testing.assert_allclose([b.mass for b in model.bodies], [1, 1, 1])
            np.testing.assert_allclose(
                [b.translation[2] for b in model.bodies], [0.012, 0.035, 0.058]
            )
        if name == "two_gripper_grasping":
            assert len(model.bodies) == len(model.joints) == 6
            assert model.contact.margin == model.contact.radius == 0.0005
            np.testing.assert_allclose(_host(model.rest)[:121, 2], model.contact.radius)
            for first in (0, 3):
                np.testing.assert_allclose(
                    model.joints[first].effort,
                    sum(b.mass for b in model.bodies[first : first + 3]) * 9.81,
                )
                for b in model.bodies[first + 1 : first + 3]:
                    bottom = b.world_points()[:, 2].min()
                    np.testing.assert_allclose(bottom, 0.0025, atol=1e-8)
                    gather_bottom = bottom + targets(0.5)[0] - targets(0)[0]
                    np.testing.assert_allclose(gather_bottom, 0.0009, atol=1e-8)
            np.testing.assert_allclose(
                [b.mass for b in model.bodies], [0.45, 0.012, 0.012] * 2
            )
            np.testing.assert_allclose(
                [j.target for j in model.joints], list(targets(0)) * 2
            )
        model.validate()
        print(name, "input checks passed", meta["frames"], meta["dt"])
    print("Six scene inputs and revised grasp clearance/control contracts passed.")


if __name__ == "__main__":
    main()
