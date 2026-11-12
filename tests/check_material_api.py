"""CPU oracles for physical shell inputs and named scene construction."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model.cloth import rectangular_cloth_mesh  # noqa: E402
from vertex_lab.model.materials import ShellMaterial  # noqa: E402
from vertex_lab.model.scene import ContactSettings, Model  # noqa: E402
from vertex_lab.model.modeling import SceneBuilder  # noqa: E402


from vertex_lab.common.runtime import Tensor


def _host(value):
    """Explicit export for the independent host-side oracle."""
    return value.numpy() if isinstance(value, Tensor) else value


class ShellApiChecks(unittest.TestCase):
    def setUp(self):
        # A 2m square, split by a diagonal: each area is 2m².
        self.q, self.faces = rectangular_cloth_mesh((0, 0, 0), n=2, size=2)
        self.q, self.faces = _host(self.q), _host(self.faces)
        self.material = ShellMaterial(
            young=1200,
            poisson=0.25,
            thickness=0.01,
            density=100,
            membrane_damping_time=0.002,
            bending_damping_time=0.03,
        )

    def test_physical_compilation(self):
        m = self.material.create_model(self.q, self.faces, pinned_vertices=[0])
        np.testing.assert_allclose(_host(m.data.collision_thickness), 0.005)
        # Surface density is 1kg/m²; two triangles put 2/3kg at each corner.
        np.testing.assert_allclose(
            _host(m.data.particle_mass), [4 / 3, 2 / 3, 2 / 3, 4 / 3]
        )
        np.testing.assert_allclose(
            _host(m.data.tri_materials)[:, :3], [[4.8, 3.2, 0.0096]] * 2
        )
        self.assertEqual(_host(m.data.particle_flags).tolist(), [0, 1, 1, 1])
        interior = _host(m.data.edge_indices)[:, 1] >= 0
        b = 1200 * 0.01**3 / (12 * (1 - 0.25**2))
        np.testing.assert_allclose(
            _host(m.data.edge_bending_properties)[interior, 0], b * np.sqrt(8) / 4
        )
        np.testing.assert_allclose(
            _host(m.data.edge_bending_properties)[:, 1],
            _host(m.data.edge_bending_properties)[:, 0] * 0.03,
        )

    def test_thickness_scaling_and_independent_bending(self):
        p = self.material.to_dict()
        thick = ShellMaterial(**{**p, "thickness": 0.02})
        self.assertEqual(thick.areal_density, 2 * self.material.areal_density)
        self.assertEqual(thick.membrane_modulus, 2 * self.material.membrane_modulus)
        self.assertEqual(thick.bending_rigidity, 8 * self.material.bending_rigidity)
        fabric = ShellMaterial(**{**p, "bending_modulus": 0.0004})
        self.assertEqual(fabric.bending_rigidity, 0.0004)
        np.testing.assert_array_equal(
            _host(fabric.create_model(self.q, self.faces).data.tri_materials),
            _host(self.material.create_model(self.q, self.faces).data.tri_materials),
        )
        zero = ShellMaterial(bending_modulus=0).create_model(self.q, self.faces)
        self.assertFalse(_host(zero.data.edge_bending_properties).any())
        self.assertFalse(_host(zero.data.tri_materials)[:, 2].any())

    def test_multiple_instances_and_materials(self):
        builder = (
            SceneBuilder()
            .add_shell_material("a", **self.material.to_dict())
            .add_shell_material("b", **{**self.material.to_dict(), "young": 2400})
            .add_mesh("square", self.q, self.faces)
            .add_shell_object("first", "square", "a", pinned_vertices=[0])
            .add_shell_object("second", "square", "b", position=(0, 0, 1))
            .add_plane("ground", normal=(0, 0, 2), offset=-2)
        )
        m = builder.build()
        self.assertEqual(len(_host(m.rest)), 8)
        np.testing.assert_array_equal(_host(m.data.tri_indices)[2:], self.faces + 4)
        np.testing.assert_allclose(
            _host(m.data.tri_materials)[2:], _host(m.data.tri_materials)[:2] * 2
        )
        np.testing.assert_array_equal(
            _host(m.data.particle_flags), [0, 1, 1, 1, 1, 1, 1, 1]
        )
        np.testing.assert_array_equal(_host(m.planes), [[0, 0, 1, -1]])
        self.assertEqual(np.count_nonzero(_host(m.data.edge_indices)[:, 1] == -1), 8)
        m.validate()

    def test_ownership_and_contact_separation(self):
        builder = (
            SceneBuilder()
            .add_shell_material("m", thickness=0.02)
            .add_mesh("q", self.q, self.faces)
            .add_shell_object("o", "q", "m")
        )
        contact = ContactSettings(radius=0.0005)
        a = builder.build(contact=contact)
        self.q[:] = 5
        self.faces[:] = 0
        a.rest[:] = 9
        a.data.tri_materials[:] = 0
        a.contact.radius = 0.009
        b = builder.build(contact=contact)
        self.assertEqual(_host(b.rest)[0, 0], 0)
        self.assertGreater(_host(b.data.tri_materials)[0, 0], 0)
        self.assertEqual(b.contact.radius, 0.0005)
        self.assertEqual(b.contact.damping, 0)
        self.assertEqual(contact.radius, 0.0005)

    def test_units_and_serialization(self):
        params = json.loads(json.dumps(self.material.to_dict()))
        self.assertEqual(ShellMaterial(**params), self.material)
        m = self.material.create_model(self.q, self.faces)
        cm = m.to_length_unit("cm")
        np.testing.assert_allclose(_host(cm.data.collision_thickness), 0.5)
        np.testing.assert_array_equal(
            _host(cm.data.particle_mass), _host(m.data.particle_mass)
        )
        np.testing.assert_array_equal(
            _host(cm.data.tri_materials), _host(m.data.tri_materials)
        )
        np.testing.assert_allclose(
            _host(cm.data.edge_bending_properties),
            _host(m.data.edge_bending_properties) * 100,
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.npz"
            cm.save(path)
            loaded = Model.load(path)
            self.assertEqual(loaded.length_unit, "cm")
            expected = vars(cm.data)
            actual = vars(loaded.data)
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                np.testing.assert_array_equal(_host(actual[key]), _host(value))

    def test_shell_collision_thickness_cannot_be_disabled(self):
        with self.assertRaisesRegex(ValueError, "require collision_thickness"):
            Model.mesh(self.q, self.faces)
        with self.assertRaisesRegex(ValueError, "half-thickness must be positive"):
            Model.mesh(self.q, self.faces, collision_thickness=0)
        m = self.material.create_model(self.q, self.faces)
        m.data.collision_thickness[:] = 0
        with self.assertRaisesRegex(ValueError, "half-thickness must be positive"):
            m.validate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zero-shell.npz"
            m.save(path)
            with self.assertRaisesRegex(ValueError, "half-thickness must be positive"):
                Model.load(path)
            with np.load(path) as archive:
                arrays = {k: archive[k] for k in archive.files if k != "collision_thickness"}
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "half-thickness must be positive"):
                Model.load(path)

    def test_material_validation(self):
        for p in (
            {"young": 0},
            {"density": -1},
            {"thickness": 0},
            {"poisson": 0.5},
            {"poisson": -1},
            {"young": float("nan")},
            {"density": float("inf")},
            {"bending_modulus": -1},
            {"bending_modulus": float("nan")},
            {"membrane_damping_time": -1},
            {"bending_damping_time": -1},
            {"model": "stvk"},
        ):
            with self.subTest(p=p), self.assertRaises(ValueError):
                ShellMaterial(**p)
        with self.assertRaises(TypeError):
            ShellMaterial(orthotropic=True)

    def test_geometry_and_binding_validation(self):
        for q, f in (
            (self.q, self.faces.astype(float)),
            (self.q, [[0, 1, 4]]),
            (self.q, [[-1, 1, 2]]),
            (self.q, [[0, 1, 1]]),
            (np.zeros((4, 3)), self.faces),
            (np.r_[self.q, [[3, 3, 3]]], self.faces),
            (self.q * float("nan"), self.faces),
        ):
            with self.subTest(q=q, f=f), self.assertRaises(ValueError):
                self.material.create_model(q, f)
        for pins in ([-1], [4], [0.5], [[0]]):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                self.material.create_model(self.q, self.faces, pinned_vertices=pins)
        with self.assertRaises(ValueError):
            SceneBuilder().build()
        with self.assertRaisesRegex(ValueError, "unknown mesh"):
            SceneBuilder().add_shell_object("o", "missing", "m").build()
        with self.assertRaisesRegex(ValueError, "unknown shell material"):
            (
                SceneBuilder()
                .add_mesh("q", self.q, self.faces)
                .add_shell_object("o", "q", "missing")
                .build()
            )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            SceneBuilder().add_shell_material("a").add_shell_material("a")
        with self.assertRaises(ValueError):
            SceneBuilder().add_plane("p", normal=(0, 0, 0))


if __name__ == "__main__":
    unittest.main()
