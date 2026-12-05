"""Rejected solver configurations leave the installed simulation untouched."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enjade import Simulation, SolverSettings


def model(form, mpm=None):
    return SimpleNamespace(contact=SimpleNamespace(normal_form=form), mpm=mpm, length_unit="m")


def simulation(models, options):
    sim = Simulation.__new__(Simulation)
    sim.worlds = [SimpleNamespace(model=m) for m in models]
    sim.pcg_options = options
    sim.device_run = object()
    sim.graph = None
    sim.time = 0
    sim.length_unit = "m"
    sim.runtime_batches = []
    return sim


class ConfigurationTests(unittest.TestCase):
    def test_contact_forms(self):
        for item in (model("fb"), model("minmap", object())):
            Simulation._validate_solver_configuration([item], SolverSettings())
        with self.assertRaises(TypeError):
            SolverSettings(coupled_contact=True)

    def test_incompatible_mpm(self):
        options = SolverSettings(affine_bodies=True)
        models = [model("fb"), model("minmap", object())]
        with self.assertRaises(ValueError):
            Simulation._validate_solver_configuration(models, options)
        sim = simulation(models[1:], options)
        device = sim.device_run
        with self.assertRaises(ValueError):
            sim._rebuild_solver()
        self.assertIs(sim.device_run, device)

    def test_failed_updates_are_atomic(self):
        affine = SolverSettings(affine_bodies=True)
        mpm = model("fb", object())
        for item, options in ((mpm, SolverSettings()), (model("fb"), affine)):
            with self.subTest(options=options):
                sim = simulation([item], options)
                world, device = sim.worlds[0], sim.device_run
                if item is mpm:
                    with self.assertWarns(RuntimeWarning), self.assertRaises(ValueError):
                        sim.solver_options = affine
                else:
                    with self.assertRaises(ValueError):
                        sim.replace_world(0, mpm, None, None)
                self.assertIs(sim.pcg_options, options)
                self.assertIs(sim.worlds[0], world)
                self.assertIs(sim.device_run, device)


if __name__ == "__main__":
    unittest.main()
