"""Public ABD creation, serialization, units and actual GPU parameter binding."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "src"),
    str(Path(__file__).parent),
]
from check_rigid import box  # noqa: E402

from enjade.model.materials import AffineMaterial  # noqa: E402
from enjade.model.scene import Model, cloth  # noqa: E402
from enjade.solver.runtime import Simulation, SolverSettings, SimulationCfg  # noqa: E402


class AffineMaterialChecks(unittest.TestCase):
    def make_body(self, material, **options):
        reference = box()
        return material.create_body(
            reference.points,
            reference.triangles,
            mass=reference.mass,
            inertia=reference.inertia,
            **options,
        )

    def test_defaults_and_conversion(self):
        self.assertEqual(
            self.make_body(AffineMaterial()).to_dict(), box(center=(0, 0, 0)).to_dict()
        )
        material = AffineMaterial.from_stiffness(stiffness=2e9, volume=0.04**3)
        self.assertAlmostEqual(material.orthogonality_energy, 128000)
        self.assertEqual(
            AffineMaterial(**json.loads(json.dumps(material.to_dict()))), material
        )

    def test_options_and_ownership(self):
        material = AffineMaterial(orthogonality_energy=1234)
        velocity = np.array([1, 2, 3], dtype=np.float32)
        a = self.make_body(material, velocity=velocity, name="a", translation=(0, 0, 1))
        b = self.make_body(material, name="b")
        velocity[:] = 0
        a.points[:] = 0
        np.testing.assert_array_equal(a.velocity, [1, 2, 3])
        self.assertTrue(b.points.any())
        self.assertEqual(a.orthogonality_energy, b.orthogonality_energy)
        with self.assertRaises(TypeError):
            self.make_body(material, orthogonality_energy=999)

    def test_invalid_inputs(self):
        for value in (0, -1, float("nan"), float("inf"), 1e40, 1e-50):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AffineMaterial(orthogonality_energy=value)
        for field in ("stiffness", "volume"):
            for value in (0, -1, float("nan"), float("inf")):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    AffineMaterial.from_stiffness(
                        **{"stiffness": 1e9, "volume": 1e-3, field: value}
                    )

    def test_model_roundtrip_units_and_gpu_binding(self):
        body = self.make_body(
            AffineMaterial(orthogonality_energy=1234), translation=(0, 0, 1)
        )
        model = cloth(3).with_bodies([body])
        cm = model.to_length_unit("cm")
        self.assertEqual(cm.bodies[0].orthogonality_energy, 1234 * 100**2)
        self.assertEqual(model.bodies[0].orthogonality_energy, 1234)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "body.npz"
            cm.save(path)
            loaded = Model.load(path)
        self.assertEqual(loaded.bodies[0].to_dict(), cm.bodies[0].to_dict())
        simulation = Simulation(model, cfg=SimulationCfg(solver=SolverSettings(affine_bodies=True)))
        parameters = simulation.runtime_batches[0].rigid_data.parameters.numpy()
        self.assertEqual(float(parameters[0, 0, 10]), 1234)


if __name__ == "__main__":
    unittest.main()
