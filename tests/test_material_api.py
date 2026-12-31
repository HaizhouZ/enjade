import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import TypeGuard, overload

import numpy as np
import numpy.typing as npt
from negative_helpers import expect_failure

import enjade as ej
from enjade import (
    ClothCfg,
    ContactSettings,
    Model,
    PlaneCfg,
    SceneCfg,
    ShellMaterial,
    SolidCfg,
    SolidMaterial,
    TriangleMeshCfg,
)
from enjade.api import _compile
from enjade.backend.runtime import Tensor
from enjade.domains.fem.cloth import rectangular_cloth_mesh


def _is_array(value: object) -> TypeGuard[npt.NDArray[np.generic]]:
    return isinstance(value, np.ndarray)


@overload
def _host[T: np.generic](value: object, expected: type[T]) -> npt.NDArray[T]: ...


@overload
def _host(value: object) -> object: ...


def _host(value: object, expected: type[np.generic] | None = None) -> object:
    """Explicit export for the independent host-side oracle."""
    if isinstance(value, Tensor):
        return value.numpy(expected=expected) if expected is not None else value.numpy()
    if expected is not None:
        if not _is_array(value):
            raise TypeError("Expected an array")
        return value.astype(expected, copy=False)
    return value


class SolidApiChecks(unittest.TestCase):
    def setUp(self):
        self.q = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -2]], np.float32
        )
        self.cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]], np.int32)

    def test_incident_volumes_and_explicit_mass_agree(self):
        material = SolidMaterial(density=24, young=1800, poisson=0.2, damping=0.01)
        solid = _compile.solid(material, self.q, self.cells, pinned_vertices=[0])
        expected = np.array([3, 3, 3, 1, 2], np.float32)
        np.testing.assert_allclose(
            _host(solid.data.particle_mass, np.float32), expected
        )
        explicit = ej.SceneCfg(
            fem=ej.MeshCfg(
                positions=self.q,
                tets=self.cells,
                mass=expected,
                solid=(1800, 0.2, 0.01),
                pinned=[0],
            )
        ).to_model()
        for key in ("particle_mass", "particle_flags", "tet_materials", "tri_indices"):
            np.testing.assert_array_equal(
                _host(getattr(solid.data, key)), _host(getattr(explicit.data, key))
            )
        self.assertEqual(len(solid.data.tri_indices), 6)
        self.assertEqual(SolidMaterial(**material.to_dict()), material)

    def test_density_and_scale(self):
        for scale, density in ((1, 24), (2, 12)):
            cfg = SolidCfg(
                vertices=self.q * scale,
                tets=self.cells,
                material=SolidMaterial(density=density),
            )
            model = SceneCfg(solids={"piece": cfg}).to_model()
            self.assertEqual(model.vertex_slice("piece"), slice(0, 5))
            self.assertAlmostEqual(
                float(_host(model.data.particle_mass, np.float32).sum()),
                density * scale**3 / 2,
            )

    def test_invalid_solid(self):
        for density in (0, -1, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                SolidMaterial(density=density)
        for cells in (
            self.cells.astype(float),
            [[0, 1, 2, 2**32 + 3]],
            [[0, 1, 2, 4]],
            [[0, 1, 2, 3]],
            [[0, 1, 2, 5]],
        ):
            with self.assertRaises(ValueError):
                _compile.solid(SolidMaterial(), self.q, cells)


class ShellApiChecks(unittest.TestCase):
    def setUp(self):
        # A 2m square, split by a diagonal: each area is 2m².
        q, faces = rectangular_cloth_mesh((0, 0, 0), n=2, size=2)
        self.q, self.faces = _host(q, np.float32), _host(faces, np.int32)
        self.material = ShellMaterial(
            young=1200,
            poisson=0.25,
            thickness=0.01,
            density=100,
            membrane_damping_time=0.002,
            bending_damping_time=0.03,
        )

    def test_physical_compilation(self):
        m = _compile.shell(self.material, self.q, self.faces, pinned_vertices=[0])
        np.testing.assert_allclose(_host(m.data.collision_thickness, np.float32), 0.005)
        # Surface density is 1kg/m²; two triangles put 2/3kg at each corner.
        np.testing.assert_allclose(
            _host(m.data.particle_mass, np.float32), [4 / 3, 2 / 3, 2 / 3, 4 / 3]
        )
        np.testing.assert_allclose(
            _host(m.data.tri_materials, np.float32)[:, :3], [[4.8, 3.2, 0.0096]] * 2
        )
        self.assertEqual(_host(m.data.particle_flags, np.int32).tolist(), [0, 1, 1, 1])
        interior = _host(m.data.edge_indices, np.int32)[:, 1] >= 0
        b = 1200 * 0.01**3 / (12 * (1 - 0.25**2))
        np.testing.assert_allclose(
            _host(m.data.edge_bending_properties, np.float32)[interior, 0],
            b * np.sqrt(8) / 4,
        )
        np.testing.assert_allclose(
            _host(m.data.edge_bending_properties, np.float32)[:, 1],
            _host(m.data.edge_bending_properties, np.float32)[:, 0] * 0.03,
        )

    def test_thickness_scaling_and_independent_bending(self):
        thick = replace(self.material, thickness=0.02)
        self.assertEqual(thick.areal_density, 2 * self.material.areal_density)
        self.assertEqual(thick.membrane_modulus, 2 * self.material.membrane_modulus)
        self.assertEqual(thick.bending_rigidity, 8 * self.material.bending_rigidity)
        fabric = replace(self.material, bending_modulus=0.0004)
        self.assertEqual(fabric.bending_rigidity, 0.0004)
        np.testing.assert_array_equal(
            _host(_compile.shell(fabric, self.q, self.faces).data.tri_materials),
            _host(_compile.shell(self.material, self.q, self.faces).data.tri_materials),
        )
        zero = _compile.shell(ShellMaterial(bending_modulus=0), self.q, self.faces)
        self.assertFalse(_host(zero.data.edge_bending_properties, np.float32).any())
        self.assertFalse(_host(zero.data.tri_materials, np.float32)[:, 2].any())

    def test_multiple_instances_and_materials(self):
        mesh = TriangleMeshCfg(vertices=self.q, faces=self.faces)
        scene = SceneCfg(
            cloth={
                "first": ClothCfg(
                    geometry=mesh,
                    material=self.material,
                    pin_where=lambda x, y, z: (x == x.min()) & (y == y.min()),
                ),
                "second": ClothCfg(
                    geometry=mesh,
                    position=(0, 0, 1),
                    material=replace(self.material, young=2400),
                ),
            },
            planes={"ground": PlaneCfg(normal=(0, 0, 2), offset=-2)},
        )
        m = scene.to_model()
        self.assertEqual(len(_host(m.rest, np.float32)), 8)
        np.testing.assert_array_equal(
            _host(m.data.tri_indices, np.int32)[2:], self.faces + 4
        )
        np.testing.assert_allclose(
            _host(m.data.tri_materials, np.float32)[2:],
            _host(m.data.tri_materials, np.float32)[:2] * 2,
        )
        np.testing.assert_array_equal(
            _host(m.data.particle_flags, np.int32), [0, 1, 1, 1, 1, 1, 1, 1]
        )
        np.testing.assert_array_equal(_host(m.planes, np.float32), [[0, 0, 1, -1]])
        self.assertEqual(
            np.count_nonzero(_host(m.data.edge_indices, np.int32)[:, 1] == -1), 8
        )
        m.validate()

    def test_ownership_and_contact_separation(self):
        contact = ContactSettings(radius=0.0005)
        scene = SceneCfg(
            contact=contact,
            cloth={
                "o": ClothCfg(
                    geometry=TriangleMeshCfg(vertices=self.q, faces=self.faces),
                    material=ShellMaterial(thickness=0.02),
                )
            },
        )
        a = scene.to_model()
        self.q[:] = 5
        self.faces[:] = 0
        a.rest[:] = 9
        a.data.tri_materials[:] = 0
        a.contact.radius = 0.009
        b = scene.to_model()
        self.assertEqual(_host(b.rest, np.float32)[0, 0], 0)
        self.assertGreater(_host(b.data.tri_materials, np.float32)[0, 0], 0)
        self.assertEqual(b.contact.radius, 0.0005)
        self.assertEqual(b.contact.damping, 0)
        self.assertEqual(contact.radius, 0.0005)

    def test_contact_law_round_trip(self):
        self.assertEqual(ContactSettings().normal_form, "fb")
        with self.assertRaisesRegex(ValueError, "normal_form"):
            ContactSettings(normal_form="unknown").validate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.npz"
            for law in ("fb", "minmap"):
                with self.subTest(law=law):
                    scene = SceneCfg(
                        contact=ContactSettings(normal_form=law),
                        cloth={
                            "sheet": ClothCfg(
                                geometry=TriangleMeshCfg(
                                    vertices=self.q, faces=self.faces
                                ),
                                material=self.material,
                            )
                        },
                    )
                    scene.to_model().save(path)
                    self.assertEqual(Model.load(path).contact.normal_form, law)

    def test_units_and_serialization(self):
        params = json.loads(json.dumps(self.material.to_dict()))
        self.assertEqual(ShellMaterial(**params), self.material)
        m = _compile.shell(self.material, self.q, self.faces)
        cm = m.to_length_unit("cm")
        np.testing.assert_allclose(_host(cm.data.collision_thickness, np.float32), 0.5)
        np.testing.assert_array_equal(
            _host(cm.data.particle_mass, np.float32),
            _host(m.data.particle_mass, np.float32),
        )
        np.testing.assert_array_equal(
            _host(cm.data.tri_materials, np.float32),
            _host(m.data.tri_materials, np.float32),
        )
        np.testing.assert_allclose(
            _host(cm.data.edge_bending_properties, np.float32),
            _host(m.data.edge_bending_properties, np.float32) * 100,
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
            ej.SceneCfg(
                fem=ej.MeshCfg(positions=self.q, triangles=self.faces)
            ).to_model()
        with self.assertRaisesRegex(ValueError, "half-thickness must be positive"):
            ej.SceneCfg(
                fem=ej.MeshCfg(
                    positions=self.q, triangles=self.faces, collision_thickness=0
                )
            ).to_model()
        m = _compile.shell(self.material, self.q, self.faces)
        m.data.collision_thickness[:] = 0
        with self.assertRaisesRegex(ValueError, "half-thickness must be positive"):
            m.validate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "zero-shell.npz"
            m.save(path)
            with self.assertRaisesRegex(ValueError, "half-thickness must be positive"):
                Model.load(path)
            with np.load(path) as archive:
                arrays = {
                    k: archive[k] for k in archive.files if k != "collision_thickness"
                }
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
            with self.subTest(p=p):
                expect_failure(ShellMaterial, ValueError, None, **p)
        expect_failure(ShellMaterial, TypeError, None, orthotropic=True)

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
            with self.subTest(q=q, f=f):
                expect_failure(_compile.shell, ValueError, None, self.material, q, f)
        for pins in ([-1], [4], [0.5], [[0]]):
            with self.subTest(pins=pins), self.assertRaises(ValueError):
                _compile.shell(self.material, self.q, self.faces, pinned_vertices=pins)
        with self.assertRaises(ValueError):
            SceneCfg().to_model()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            SceneCfg(cloth={"same": ClothCfg()}, planes={"same": PlaneCfg()}).to_model()
        with self.assertRaises(ValueError):
            SceneCfg(
                cloth={"sheet": ClothCfg()},
                planes={"floor": PlaneCfg(normal=(0, 0, 0))},
            ).to_model()
