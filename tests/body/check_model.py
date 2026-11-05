# ruff: noqa: E402
"""Model contract: surface/elastic ownership, storage and physical unit conversion."""

import sys

sys.path[:0] = ["src", "tests/body"]
import tempfile
from pathlib import Path

import numpy as np
from check_rigid import box

from vertex_lab.common.runtime import Tensor
from vertex_lab.model.scene import Model, cloth


def _host(value):
    """Explicit export for the independent host-side oracle."""
    return value.numpy() if isinstance(value, Tensor) else value


def main():
    source = cloth(3)
    body = box(center=(0.2, 0.3, 0.4), angular=(0.1, 0.2, 0.3))
    model = source.with_bodies([body, box("static", center=(-0.3, 0, 0))])
    assert model.soft_vertex_count == len(_host(source.rest))
    for before, after in zip(
        (source.data.tri_indices, source.data.edge_indices, source.data.tet_indices),
        (model.data.tri_indices, model.data.edge_indices, model.data.tet_indices),
    ):
        np.testing.assert_array_equal(_host(before), _host(after))
    assert (
        len(_host(model.surface_triangles)) == len(_host(source.surface_triangles)) + 24
    )
    cm = model.to_length_unit("cm")
    back = cm.to_length_unit("m")
    np.testing.assert_allclose(cm.bodies[0].inertia, body.inertia * 1e4, rtol=2e-7)
    for a, b in zip(model.bodies, back.bodies):
        for before, after in zip(
            (a.points, a.translation, a.inertia, a.quaternion, a.velocity, a.angular_velocity),
            (b.points, b.translation, b.inertia, b.quaternion, b.velocity, b.angular_velocity),
        ):
            np.testing.assert_allclose(before, after, rtol=2e-7, atol=1e-8)
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "model.npz"
        model.save(file)
        loaded = Model.load(file)
        np.testing.assert_array_equal(_host(loaded.rest), _host(model.rest))
        np.testing.assert_array_equal(
            _host(loaded.data.vertex_body), _host(model.data.vertex_body)
        )
        assert [b.mode for b in loaded.bodies] == ["dynamic", "static"]
    rigid = Model.mesh([], bodies=[body])
    assert rigid.soft_vertex_count == 0
    bad = model.clone()
    bad.data.particle_mass[-1] = 1
    try:
        bad.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Proxy inertia was accepted")
    bad = model.clone()
    bad.data.tri_indices[0, 0] = len(_host(bad.rest)) - 1
    try:
        bad.validate()
    except ValueError:
        pass
    else:
        raise AssertionError("Proxy material DOF was accepted")
    print("Model roundtrip, ownership, units, rigid-only and rejection checks passed")


if __name__ == "__main__":
    main()
