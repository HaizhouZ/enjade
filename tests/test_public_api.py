import pickle
import unittest
from copy import copy, deepcopy
from dataclasses import replace

import numpy as np
import pytest

import enjade
from enjade.model.scene import cloth
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


class PublicApiTests(unittest.TestCase):
    def test_pin_by_local_position(self):
        vertices = [(-0.15, 0, 0), (0.15, 0, 0), (0, 0, -0.2)]
        for _ in range(3):
            vertices = vertices[1:] + vertices[:1]
            scene = enjade.SceneCfg(
                cloth={
                    "scarf": enjade.ClothCfg(
                        geometry=enjade.TriangleMeshCfg(vertices=vertices, faces=[(0, 1, 2)]),
                        position=(0, 0, 0.4),
                        pin_where=lambda x, y, z: z > 1,
                    ),
                }
            )
            with self.assertRaisesRegex(ValueError, "no vertices"):
                scene.to_model()
            scene.cloth["scarf"].pin_where = lambda x, y, z: z >= -0.005
            flags = scene.to_model().data.particle_flags.numpy()
            self.assertEqual(flags.tolist(), [int(z < 0) for x, y, z in vertices])

    def test_legacy_entry_points_are_gone(self):
        self.assertFalse(hasattr(enjade, "SceneBuilder"))
        model = enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg()}).to_model()
        for old_option in ("dt", "sweeps", "gravity", "solver_options"):
            with self.subTest(option=old_option), self.assertRaises(TypeError):
                enjade.Simulation(model, **{old_option: None})

    def test_exports(self):
        for name in enjade.__all__:
            with self.subTest(name=name):
                self.assertIn(name, dir(enjade))
                self.assertEqual(getattr(enjade, name).__name__, name)
        with self.assertRaises(AttributeError):
            getattr(enjade, "unknown_option")

    def test_settings_snapshot(self):
        settings = enjade.SolverSettings()
        settings.inner = 10
        sim = enjade.Simulation(
            enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg()}).to_model(),
            cfg=enjade.SimulationCfg(solver=settings),
        )
        settings.inner = 20
        self.assertEqual(sim.effective_pcg_options[0].inner, 10)
        sim.solver_options = settings
        self.assertEqual(sim.effective_pcg_options[0].inner, 20)

    def test_edit_solver_settings(self):
        sim = enjade.Simulation(enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg()}).to_model())
        options = sim.solver_options
        self.assertEqual(sim.dat_report()["cloth_final_lp"], "scalar")
        options.cloth_final_lp = "component"
        self.assertEqual(sim.dat_report()["cloth_final_lp"], "component")
        options.inner = 10
        options.linesearch = True
        self.assertEqual(options.hybrid_dat_coordinates, "auto")
        self.assertEqual(sim.effective_pcg_options[0], replace(options, hybrid_dat_coordinates="unit"))
        for snapshot in (copy(options), deepcopy(options), pickle.loads(pickle.dumps(options))):
            self.assertEqual(snapshot, options)
            snapshot.inner = 12
            self.assertEqual(snapshot.inner, 12)
            self.assertEqual(options.inner, 10)
        with self.assertRaises(ValueError):
            options.inner = 0
        self.assertEqual(options.inner, 10)
        sim.enable_graph()
        with self.assertRaises(ValueError):
            options.inner = 8
        self.assertEqual(options.inner, 10)
        sim.step()
        sim.sweeps = 2
        with self.assertRaisesRegex(RuntimeError, "enable_graph"):
            sim.step()
        sim.enable_graph()
        sim.step()
        self.assertAlmostEqual(sim.time, 2 * sim.dt)
        with self.assertRaises(AttributeError):
            sim.dt = 0.1

    def test_replication(self):
        model = enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg(position=(0, 0, 0.2))}).to_model()
        sim = enjade.Simulation(model, num_envs=4, cfg=enjade.SimulationCfg(sweeps=5))
        self.assertEqual((sim.num_envs, sim.batch_execution), (4, "concurrent"))
        forces = sim.worlds[0].positions() * 0
        forces[:, 0] = 0.001
        sim.worlds[0].set_forces(forces)
        sim.step()
        self.assertGreater(sim.worlds[0].positions()[:, 0].mean(), sim.worlds[1].positions()[:, 0].mean())
        sim.reset()
        self.assertEqual(sim.num_envs, 4)
        for n in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                enjade.Simulation(model, num_envs=n)
        with self.assertRaises(TypeError):
            enjade.Simulation([model], num_envs=2)

    def test_single_model_only(self):
        model = enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg()}).to_model()
        for invalid in ([model], [model, model], iter([model]), lambda i: model):
            with self.subTest(value=invalid), self.assertRaisesRegex(TypeError, "one SceneCfg or Model"):
                enjade.Simulation(invalid)
        self.assertEqual(enjade.Simulation(model=model).num_envs, 1)


@pytest.mark.parametrize("size", [9, 21, 41, 63])
@pytest.mark.parametrize("mode", ["unit", None])
def test_precompiled_hybrid_grid_sizes(size, mode):
    """Exercise both dispatch branches and the large-component scratch path."""
    import numpy as np

    # Hold edge length fixed so density does not change the contact workload per vertex.
    mesh = enjade.ClothGridCfg(vertices_per_side=size, size=0.03 * (size - 1))
    scene = enjade.SceneCfg(cloth={"sheet": enjade.ClothCfg(geometry=mesh, position=(0, 0, 0.2))})
    sim = enjade.Simulation(
        scene, cfg=enjade.SimulationCfg(solver=enjade.SolverSettings(hybrid_dat_coordinates=mode))
    )
    sim.step()
    assert np.isfinite(sim.worlds[0].positions()).all()
    del sim


@pytest.mark.parametrize("coordinates", ["unit", "mm"])
def test_cloth_final_plane_cap(coordinates):
    """At oblique impact only the shared fraction limits tangential progress."""
    def motion(**options):
        solver = SolverSettings(hybrid_dat_coordinates=coordinates, **options)
        sim = Simulation(cloth(3, height=0.002, pinned=False),
                         cfg=SimulationCfg(dt=1 / 120, sweeps=1, solver=solver))
        initial = sim.world.positions().copy()
        sim.world.set_kinematics(initial, np.tile(np.float32([1, 0, -2]), (9, 1)))
        sim.step()
        return (sim.world.positions() - initial)[4]

    scalar = motion()
    component = motion(cloth_final_lp="component")
    np.testing.assert_allclose(scalar[2], component[2], atol=1e-7)
    assert -0.0015 <= scalar[2] < 0
    assert 0 < scalar[0] < component[0]


def _check_state_ownership(ground):
    model = cloth(3, height=0.05, pinned=False, ground=ground)
    model.contact.capacity = 128
    simulation = Simulation(
        model, num_envs=2, cfg=SimulationCfg(sweeps=2, solver=SolverSettings(linesearch=True))
    )
    saved = []
    for batch, solver in zip(simulation.runtime_batches, simulation._solvers, strict=True):
        assert solver.integration is batch.integration
        assert solver.contact.integration is batch.integration
        assert solver.plane.data is batch.plane_data
        assert batch.plane_data.table.shape[1] == int(ground)
    for index, world in enumerate(simulation.worlds):
        world.contact_history.state.fill_(index + 1)
        world.plane_history.state.fill_(index + 3)
        saved.append((world.contact_history.state.numpy(), world.plane_history.state.numpy()))
        assert world.plane_history.state.shape[0] == int(ground)
    simulation.solver_options = SolverSettings(inner=6, linesearch=True)
    for world, (slots, planes) in zip(simulation.worlds, saved, strict=True):
        np.testing.assert_array_equal(world.contact_history.state.numpy(), slots)
        np.testing.assert_array_equal(world.plane_history.state.numpy(), planes)
    simulation.worlds[1].contact_history.state[0, 0] = 9
    simulation.worlds[0].contact_history.state.fill_(7)
    assert float(simulation.worlds[1].contact_history.state.numpy()[0, 0]) == 9
    simulation.reset()
    for world in simulation.worlds:
        np.testing.assert_array_equal(world.contact_history.state.numpy(), 0)
        np.testing.assert_array_equal(world.plane_history.state.numpy(), 0)
    histories = [
        (
            world.contact_history.state.numpy(),
            world.plane_history.state.numpy(),
        )
        for world in simulation.worlds
    ]
    run = simulation.capture_run(record=10)
    for world, (slots, planes) in zip(simulation.worlds, histories, strict=True):
        np.testing.assert_array_equal(world.contact_history.state.numpy(), slots)
        np.testing.assert_array_equal(world.plane_history.state.numpy(), planes)
    run.launch(10)
    result = run.result()
    assert result["completed"] == 10 and result["error"] == 0, result


def test_state_ownership():
    for ground in (False, True):
        _check_state_ownership(ground)


@pytest.mark.parametrize("normal_form", ["fb", "minmap"])
def test_friction_limit_stages(normal_form, tmp_path):
    """The contact law and final projection must be independently selectable."""
    from enjade.common.fields import Field

    model = cloth(3, height=0.002, pinned=False)
    assert model.contact.freeze_friction_limit == "assembly"
    model.contact.normal_form = normal_form
    law = 2 if normal_form == "fb" else 1
    for mode, form, recovery in (
        ("assembly", -law, 0), ("neither", law, 0),
        ("both", -law, 1), ("recovery", law, 1),
    ):
        model.contact.freeze_friction_limit = mode
        path = tmp_path / f"{mode}.npz"
        model.save(path)
        loaded = enjade.Model.load(path)
        assert loaded.contact.freeze_friction_limit == mode
        sim = Simulation(loaded)
        header = sim.world.integers[:8].numpy()
        assert header[Field.contact_normal_form] == form
        assert header[Field.freeze_friction_recovery] == recovery
    model.contact.freeze_friction_limit = "invalid"
    with pytest.raises(ValueError, match="freeze_friction_limit"):
        model.validate()


def test_step_settings_validate_edits_before_assignment():
    sim = Simulation(cloth(5), cfg=SimulationCfg(sweeps=3))
    sim.enable_graph()
    for value in (True, 1.9, 0, -1, 2**31, float("nan")):
        with pytest.raises(ValueError):
            sim.sweeps = value
    with pytest.raises(ValueError):
        sim.batch_execution = "typo"
    assert (sim.sweeps, sim.batch_execution) == (3, "serial")
    sim.step()
