"""Shape identity, local transforms, mixed meshes, serialization and length units."""

# ruff: noqa: E402
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box
from check_primitive_geometry import hull
from vertex_lab.model.body_model import BodyModel, rotation
from vertex_lab.model.primitive import Primitive, geometry_routes
from vertex_lab.model.model import Model
from vertex_lab.model.robot import load_urdf


def main():
    r = rotation([np.cos(0.3), 0, np.sin(0.3), 0])
    t = np.array([0.03, -0.01, 0.02])
    shapes = [
        Primitive.sphere(0.02),
        Primitive.box([0.02, 0.03, 0.04]),
        Primitive.capsule(0.01, 0.03),
        Primitive.cylinder(0.02, 0.03),
    ]
    shapes = [s.transformed(r, t) for s in shapes]
    body = BodyModel(
        [], [], 0.1, np.eye(3) * 1e-4, primitives=shapes, convex_parts=[hull()]
    )
    mixed = box(center=(0.4, 0, 0.2))
    mixed.primitives = [Primitive.sphere(0.01)]
    mixed.collision_faces = np.array([0, 1])
    m = Model.mesh([], bodies=[body, mixed])
    m.validate()
    proxies, _ = geometry_routes(m)
    assert len(proxies) == 6 and len(set(proxies)) == 6
    assert len(m.collision_triangles) == 8
    assert not set(proxies) & set(m.collision_triangles[:2].ravel())
    assert not len(m.bodies[0].triangles)
    scaled = m.to_length_unit("cm")
    scaled.validate()
    rng = np.random.default_rng(45)
    for a, b in zip(m.bodies[0].primitives, scaled.bodies[0].primitives):
        for d in rng.normal(size=(8, 3)):
            np.testing.assert_allclose(
                b.support(d), 100 * a.support(d), rtol=2e-6, atol=1e-6
            )
        np.testing.assert_allclose(
            b.radius_from_body_origin(), 100 * a.radius_from_body_origin(), rtol=2e-6
        )
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "model.npz"
        scaled.save(p)
        loaded = Model.load(p)
        assert [b.to_dict() for b in loaded.bodies] == [
            b.to_dict() for b in scaled.bodies
        ]
        np.testing.assert_array_equal(
            loaded.collision_triangles, scaled.collision_triangles
        )
        np.testing.assert_array_equal(loaded.collision_edges, scaled.collision_edges)
        mesh = Path(tmp) / "triangle.obj"
        mesh.write_text("v 0 0 0\nv .1 0 0\nv 0 .1 0\nf 1 2 3\n")
        urdf = Path(tmp) / "mixed.urdf"
        urdf.write_text(
            """<robot name="mixed"><link name="base"><inertial><origin xyz=".02 .01 0"/><mass value="1"/><inertia ixx=".01" iyy=".02" izz=".02" ixy="0" ixz="0" iyz="0"/></inertial><collision><origin xyz=".03 0 .1" rpy="0 .3 0"/><geometry><box size=".04 .06 .08"/></geometry></collision><collision><geometry><mesh filename="triangle.obj"/></geometry></collision></link></robot>"""
        )
        native = load_urdf(urdf).to_model()
        analytic = load_urdf(urdf, analytic=True).to_model()
        assert not native.analytic_collision and analytic.analytic_collision
        assert (
            len(native.collision_triangles) == 13
            and len(analytic.collision_triangles) == 2
        )
        p = analytic.bodies[0].primitives[0]
        np.testing.assert_allclose(p.translation, [0.01, -0.01, 0.1], atol=1e-7)
        np.testing.assert_allclose(p.size, [0.02, 0.03, 0.04], atol=1e-7)
    result = dict(
        status="pass",
        shapes=5,
        compound=True,
        mixed_mesh=True,
        no_render_mesh=True,
        units=True,
        save_load=True,
        urdf=True,
    )
    p = Path("results/primitive-geometry-attempt/inputs.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
