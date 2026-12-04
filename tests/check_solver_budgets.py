"""Host-only validation of public solver budgets and MPM effective settings."""
import sys
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.solver.runtime import Simulation, SolverComparison, SolverSettings


class SolverBudgetTests(unittest.TestCase):
    def test_mesh_preset(self):
        settings = SolverSettings.mesh_hybrid()
        self.assertEqual((settings.inner, settings.dat_max_passes), (10, 8))
        self.assertTrue(settings.joint_dat and settings.point_dat and settings.linesearch and settings.affine_bodies)
        self.assertEqual(settings.hybrid_dat_coordinates, "unit")
        self.assertEqual(settings.comparison, SolverComparison())
        with self.assertRaises(ValueError):
            SolverSettings.mesh_hybrid(coordinates=None)
        with self.assertRaises(ValueError):
            SolverSettings.mesh_hybrid(comparison=SolverComparison(global_ccd=True))
        with self.assertRaises(ValueError):
            SolverSettings(residual_forwarding=1)

    def test_inner_requires_positive_int32(self):
        for value in (True, 1.9, 0, -1, 2**31, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SolverSettings(inner=value)
        self.assertEqual(SolverSettings(inner=np.int64(3)).inner, 3)

    def test_simulation_rejects_invalid_budgets_before_device_setup(self):
        model = SimpleNamespace(length_unit="m", units_per_meter=1, mpm=None)
        for name in ("sweeps", "substeps"):
            for value in (True, 1.9, 0, -1, 2**31, float("nan")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    Simulation([model], **{name: value})

    def test_mpm_effective_settings(self):
        def make_sim(mpm_flags):
            sim = Simulation.__new__(Simulation)
            sim.graph, sim.time, sim.pcg_options = None, 0, None
            sim.worlds = [SimpleNamespace(model=SimpleNamespace(mpm=object() if flag else None))
                          for flag in mpm_flags]
            sim.runtime_batches = []
            sim._wait_for_device_run = lambda: None
            def rebuild():
                sim._solvers = [SimpleNamespace(pcg=SimpleNamespace(
                    residual_forwarding=sim.pcg_options.residual_forwarding and not flag))
                    for flag in mpm_flags]
            sim._rebuild_solver = rebuild
            return sim

        for flags, expected, requested in (([True], (False,), False),
                                           ([True, False], (False, True), True)):
            sim = make_sim(flags)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sim.install_pcg(SolverSettings())
            self.assertTrue(caught)
            self.assertEqual(sim.pcg_options.residual_forwarding, requested)
            self.assertEqual(tuple(o.residual_forwarding for o in sim.effective_pcg_options), expected)


if __name__ == "__main__":
    unittest.main()
