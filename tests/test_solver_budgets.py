import unittest
import warnings
from types import SimpleNamespace

import numpy as np

from enjade import Model, Simulation, SimulationCfg, SolverSettings
from enjade.solver.runtime import SolverComparison


class SolverBudgetTests(unittest.TestCase):
    def test_line_search_default(self):
        self.assertTrue(SimulationCfg().solver.linesearch)
        self.assertFalse(SolverSettings(linesearch=False).linesearch)
        self.assertFalse(SolverSettings.mesh_hybrid(linesearch=False).linesearch)

    def test_mesh_preset(self):
        settings = SolverSettings.mesh_hybrid()
        self.assertEqual((settings.inner, settings.dat_max_passes), (10, 8))
        self.assertTrue(
            settings.joint_dat and settings.point_dat and settings.linesearch and settings.affine_bodies
        )
        self.assertEqual(settings.hybrid_dat_coordinates, "unit")
        self.assertEqual(settings.comparison, SolverComparison())
        self.assertEqual(settings.linesearch_method, "endpoint")
        self.assertEqual(SolverSettings.mesh_hybrid(linesearch_method="integral").linesearch_method, "integral")
        with self.assertRaisesRegex(ValueError, "linesearch_method"):
            settings.linesearch_method = "invalid"
        self.assertEqual(settings.cloth_final_lp, "scalar")
        self.assertEqual(SolverSettings.mesh_hybrid(cloth_final_lp="component").cloth_final_lp, "component")
        with self.assertRaisesRegex(ValueError, "cloth_final_lp"):
            settings.cloth_final_lp = "unit"
        self.assertEqual(settings.cloth_final_lp, "scalar")
        with self.assertRaises(ValueError):
            SolverSettings.mesh_hybrid(coordinates=None)
        with self.assertRaises(ValueError):
            SolverSettings.mesh_hybrid(comparison=SolverComparison(global_ccd=True))
        with self.assertRaises(ValueError):
            SolverSettings(residual_forwarding=1)

    def test_direct_edits_validate_before_assignment(self):
        base = SolverSettings.mesh_hybrid()
        base.inner = 20
        with self.assertRaises(ValueError):
            base.inner = 0
        self.assertEqual(base.inner, 20)
        for field in ("joint_dat", "affine_bodies", "linesearch"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                setattr(base, field, 1)
        with self.assertRaises(ValueError):
            base.joint_dat = False
        self.assertTrue(base.joint_dat)

    def test_inner_requires_positive_int32(self):
        for value in (True, 1.9, 0, -1, 2**31, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SolverSettings(inner=value)
        self.assertEqual(SolverSettings(inner=np.int64(3)).inner, 3)

    def test_simulation_rejects_invalid_budgets_before_device_setup(self):
        model = Model.__new__(Model)
        model.length_unit, model.mpm = "m", None
        for value in (True, 1.9, 0, -1, 2**31, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Simulation(model, cfg=SimulationCfg(sweeps=value))

    def test_cloth_dat_selection(self):
        sim = Simulation.__new__(Simulation)
        model = SimpleNamespace(
            mpm=None,
            analytic_collision=False,
            joints=[],
            soft_vertex_count=3,
            contact=SimpleNamespace(self_contact=True),
            bodies=[],
            data=SimpleNamespace(tri_indices=[0], dat_group=None),
            planes=[],
        )
        sim.worlds = [SimpleNamespace(model=model)]
        defaults = SolverSettings()
        for bodies in ([], [SimpleNamespace(mode="static")]):
            model.bodies = bodies
            for planes in ([], np.array([[0.0, 0.0, 1.0, 0.0]])):
                model.planes = planes
                cfg = sim._effective_settings(defaults)
                self.assertEqual((cfg.hybrid_dat_coordinates, cfg.dat_max_passes), ("unit", 8))
                self.assertFalse(cfg.point_dat)
        self.assertEqual(defaults.hybrid_dat_coordinates, "auto")
        for comparison in (
            SolverSettings(hybrid_dat_coordinates=None, dat_max_passes=2),
            SolverSettings(comparison=SolverComparison(global_ccd=True)),
        ):
            self.assertIsNone(sim._effective_settings(comparison).hybrid_dat_coordinates)
        model.bodies[0].mode = "dynamic"
        self.assertIsNone(sim._effective_settings(defaults).hybrid_dat_coordinates)

    def test_mpm_effective_settings(self):
        def make_sim(mpm_flags):
            sim = Simulation.__new__(Simulation)
            sim.time, sim.pcg_options, sim._capture = 0, None, None
            sim.worlds = [
                SimpleNamespace(model=SimpleNamespace(
                    mpm=object() if flag else None, soft_vertex_count=1, analytic_collision=True,
                    contact=SimpleNamespace(reference_area=False),
                )) for flag in mpm_flags
            ]
            sim.runtime_batches = []

            def rebuild():
                sim._solvers = [
                    SimpleNamespace(
                        pcg=SimpleNamespace(
                            residual_forwarding=sim.pcg_options.residual_forwarding and not flag
                        )
                    )
                    for flag in mpm_flags
                ]

            sim._rebuild_solver = rebuild
            return sim

        for flags, expected, requested in (([True], (False,), False), ([True, False], (False, True), True)):
            sim = make_sim(flags)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                sim.solver_options = SolverSettings()
            self.assertTrue(caught)
            self.assertEqual(sim.pcg_options.residual_forwarding, requested)
            with self.assertWarnsRegex(RuntimeWarning, "dependent grid"):
                resolved = sim.effective_pcg_options
            self.assertEqual(tuple(o.residual_forwarding for o in resolved), expected)
            self.assertEqual(tuple(o.linesearch for o in resolved), expected)


def model(form, mpm=None):
    return SimpleNamespace(contact=SimpleNamespace(normal_form=form), mpm=mpm, length_unit="m")


def simulation(models, options):
    sim = Simulation.__new__(Simulation)
    sim.worlds = [SimpleNamespace(model=m) for m in models]
    sim.pcg_options = options
    sim._capture = object()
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
