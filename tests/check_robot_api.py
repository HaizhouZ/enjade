"""Test named access through the public URDF and shell APIs."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from enjade import ClothCfg, ClothGridCfg, Model, PlaneCfg, SceneCfg, Simulation, SimulationCfg, TriangleMeshCfg, URDFCfg


class RobotTests(unittest.TestCase):
    def test_scene_and_batch_controls(self):
        scene = SceneCfg(robot=URDFCfg(path=ROOT / "tests/robot/fixtures/arm.urdf"))
        cfg = SimulationCfg(dt=1/120, sweeps=5)
        cfg.solver.inner = 10
        sim = Simulation(scene, cfg=cfg, num_envs=2)
        cfg.solver.inner = 3
        self.assertEqual(sim.solver_options.inner, 10)
        self.assertEqual(sim.dt, 1/120)
        sim.set_joint_control("shoulder", target=[-0.3, 0.3], kp=20, kd=1)
        sim.step()
        np.testing.assert_array_equal(
            sim.body_poses("tool"), [w.body_pose_by_name("tool") for w in sim.worlds]
        )
        np.testing.assert_array_equal(
            sim.joint_positions("shoulder", device="cuda").numpy(),
            [w.joint_position("shoulder") for w in sim.worlds],
        )
        a, b = sim.joint_positions("shoulder")
        self.assertLess(a, b)
        sim.reset()
        np.testing.assert_allclose(sim.joint_positions("shoulder"), 0, atol=1e-6)
        scene.planes = {"floor": PlaneCfg()}
        scene.cloth = {
            "sheet": ClothCfg(position=(0.3, 0, 0.15)),
            "scarf": ClothCfg(
                geometry=TriangleMeshCfg(
                    vertices=[(-0.1, 0, 0), (0.1, 0, 0), (0, 0, -0.1)],
                    faces=[(0, 1, 2)],
                ),
                position=(0.7, 0, 0.2),
            ),
        }
        model = scene.to_model()
        self.assertEqual(model.vertex_slice("sheet"), slice(0, 121))
        self.assertEqual(model.shell_names, ("sheet", "scarf"))
        self.assertIn("shoulder", model.joint_names)
        self.assertIn("tool", model.body_names)
        self.assertEqual(model.body_id("tool"), model.body_id("lower"))
        batch = Simulation(scene, cfg=cfg, num_envs=2)
        batch.step()
        for read in ("positions", "velocities"):
            expected = [getattr(w, read)("sheet") for w in batch.worlds]
            actual = getattr(batch, read)("sheet", device="cuda")
            np.testing.assert_array_equal(actual.numpy(), expected)

    def test_solver_edits_preserve_drives(self):
        scene = SceneCfg(robot=URDFCfg(path=ROOT / "tests/robot/fixtures/arm.urdf"))
        sim = Simulation(scene, num_envs=2)
        sim.set_joint_control("shoulder", target=[-0.3, 0.3], kp=20, kd=1)
        world = sim.worlds[0]
        controls = world.joint_snapshot()["control"].copy()
        sim.solver_options.inner = 10
        np.testing.assert_array_equal(world.joint_snapshot()["control"], controls)
        solver = sim.solvers[0]
        with self.assertRaisesRegex(ValueError, "Point DAT"):
            sim.solver_options.point_dat = True
        self.assertIs(sim.solvers[0], solver)
        self.assertFalse(sim.solver_options.point_dat)
        np.testing.assert_array_equal(world.joint_snapshot()["control"], controls)
        sim.step()
        a, b = sim.joint_positions("shoulder")
        self.assertLess(a, b)

    def test_named_access(self):
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "tests/robot/fixtures/arm.urdf"),
            cloth={
                "sheet": ClothCfg(geometry=ClothGridCfg(vertices_per_side=5), position=(0, 0, 0.2)),
                "other": ClothCfg(geometry=ClothGridCfg(vertices_per_side=4), position=(0.5, 0, 0.2)),
            },
        )
        model = scene.to_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "arm.npz"
            model.save(path)
            saved = Model.load(path)
            self.assertEqual(saved.body_id("tool"), saved.body_id("lower"))
            self.assertEqual(saved.vertex_slice("other"), slice(25, 41))
        sim = Simulation(model, cfg=SimulationCfg(dt=1/120, sweeps=5))
        world = sim.world
        world.set_joint_control("shoulder", target=0.3, kp=20, kd=1)
        sim.step()
        self.assertAlmostEqual(world.joint_position("shoulder"),
                               world.joint_snapshot()["state"][model.joint_id("shoulder"), 0])
        np.testing.assert_array_equal(world.body_pose_by_name("tool"),
                                      world.body_snapshot()["pose"][model.body_id("lower")])
        np.testing.assert_array_equal(world.positions("other"), world.positions()[25:41])
        with self.assertRaises(KeyError):
            world.set_joint_control("tool_mount", target=0)
        with self.assertRaises(KeyError):
            world.body_pose_by_name("world")
        with self.assertRaises(ValueError):
            _ = Simulation(model, num_envs=2).world


if __name__ == "__main__":
    unittest.main()
