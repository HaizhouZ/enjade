# ruff: noqa: E402
"""Model contract: surface/elastic ownership, storage and physical unit conversion."""

import sys

sys.path[:0] = ["src", "tests/body"]
import tempfile
from pathlib import Path
import numpy as np
from check_rigid import box
from vertex_lab.model import cloth, Model


def main():
    source = cloth(3)
    body = box(center=(0.2, 0.3, 0.4), angular=(0.1, 0.2, 0.3))
    model = source.with_bodies([body, box("static", center=(-0.3, 0, 0))])
    assert model.soft_vertex_count == len(source.rest)
    for field in ("tri_indices", "edge_indices", "tet_indices"):
        np.testing.assert_array_equal(source.data[field], model.data[field])
    assert len(model.surface_triangles) == len(source.surface_triangles) + 24
    cm = model.to_length_unit("cm")
    back = cm.to_length_unit("m")
    np.testing.assert_allclose(cm.bodies[0].inertia, body.inertia * 1e4, rtol=2e-7)
    for a, b in zip(model.bodies, back.bodies):
        for key in (
            "points",
            "translation",
            "inertia",
            "quaternion",
            "velocity",
            "angular_velocity",
        ):
            np.testing.assert_allclose(
                getattr(a, key), getattr(b, key), rtol=2e-7, atol=1e-8
            )
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "model.npz"
        model.save(file)
        loaded = Model.load(file)
        np.testing.assert_array_equal(loaded.rest, model.rest)
        np.testing.assert_array_equal(
            loaded.data["vertex_body"], model.data["vertex_body"]
        )
        assert [b.mode for b in loaded.bodies] == ["dynamic", "static"]
    rigid = Model.mesh([], bodies=[body])
    assert rigid.soft_vertex_count == 0
    bad = model.clone()
    bad.data["particle_mass"][-1] = 1
    try:
        bad.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Proxy inertia was accepted")
    bad = model.clone()
    bad.data["tri_indices"][0, 0] = len(bad.rest) - 1
    try:
        bad.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Proxy material DOF was accepted")
    print("Model roundtrip, ownership, units, rigid-only and rejection checks passed")


if __name__ == "__main__":
    main()
