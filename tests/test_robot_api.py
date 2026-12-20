import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from configure_grasp_cloth import configure
from grasp_input import (
    DEFAULT_PROFILE,
    load_input,
    save_run_config,
    sha256,
    verify_saved_input,
)
from simulate_dual_local_pcg import parse_args
from simulate_grasp import trace_outer

from enjade import (
    ClothCfg,
    ClothGridCfg,
    Model,
    PlaneCfg,
    SceneCfg,
    Simulation,
    SimulationCfg,
    TriangleMeshCfg,
    URDFCfg,
)
from enjade.model.scene import ContactSettings, cloth

ROOT = Path(__file__).resolve().parents[1]


class RobotTests(unittest.TestCase):
    def test_scene_and_batch_controls(self):
        scene = SceneCfg(robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf"))
        cfg = SimulationCfg(dt=1 / 120, sweeps=5)
        cfg.solver.inner = 10
        sim = Simulation(scene, cfg=cfg, num_envs=2)
        cfg.solver.inner = 3
        self.assertEqual(sim.solver_options.inner, 10)
        self.assertEqual(sim.dt, 1 / 120)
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
        scene = SceneCfg(robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf"))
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

    def test_joint_diagnostics_only_read_requested_poses(self):
        scene = SceneCfg(robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf"))
        for affine in (False, True):
            with self.subTest(affine=affine):
                cfg = SimulationCfg()
                cfg.solver.affine_bodies = affine
                sim = Simulation(scene, cfg=cfg)
                world = sim.world
                sim.step()
                poses = world.body_snapshot()
                with patch.object(type(world), "body_snapshot", side_effect=AssertionError):
                    joints = world.joint_snapshot()
                for phase in ("trial", "anchor"):
                    expected = [
                        j.affine_joint_residual(poses[phase]) if affine else j.joint_geometry(poses[phase])[0]
                        for j in world.model.joints
                    ]
                    np.testing.assert_array_equal(joints[phase + "_residual"], expected)
                position = sim.joint_positions("shoulder")
                self.assertEqual(position.shape, (1,))
                expected = world.joint_position("shoulder")
                self.assertEqual(position[0], expected)
                position[:] = 77
                self.assertEqual(world.joint_position("shoulder"), expected)

    def test_eager_trace_is_scoped(self):
        sim = Simulation(cloth(4), cfg=SimulationCfg(sweeps=2))
        solver = sim._solvers[0]
        stages = []
        with trace_outer(solver, stages.append):
            sim.step()
        with self.assertRaisesRegex(RuntimeError, "trace failure"):
            with trace_outer(solver, stages.append):
                raise RuntimeError("trace failure")
        self.assertNotIn("prepare_outer", vars(solver))
        self.assertNotIn("finish_outer", vars(solver))
        sim.step()
        self.assertEqual(stages, ["refresh", "trial_step", "anchor_accept"] * 2)

    def test_named_access(self):
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf"),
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
        sim = Simulation(model, cfg=SimulationCfg(dt=1 / 120, sweeps=5))
        world = sim.world
        world.set_joint_control("shoulder", target=0.3, kp=20, kd=1)
        sim.step()
        self.assertAlmostEqual(
            world.joint_position("shoulder"), world.joint_snapshot()["state"][model.joint_id("shoulder"), 0]
        )
        np.testing.assert_array_equal(
            world.body_pose_by_name("tool"), world.body_snapshot()["pose"][model.body_id("lower")]
        )
        np.testing.assert_array_equal(world.positions("other"), world.positions()[25:41])
        with self.assertRaises(KeyError):
            world.set_joint_control("tool_mount", target=0)
        with self.assertRaises(KeyError):
            world.body_pose_by_name("world")
        with self.assertRaises(ValueError):
            _ = Simulation(model, num_envs=2).world


class GraspInputTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.scene = root / "source"
        self.profile = root / "profile.json"
        spec = json.loads(DEFAULT_PROFILE.read_text())
        model = cloth(4).to_length_unit("cm")
        model.contact = ContactSettings(**spec["contact_model_units"])
        model.save(root / "model.npz")
        np.savez(root / "motion.npz", group=np.zeros(len(model.rest), np.int32))
        with redirect_stdout(StringIO()):
            configure(root, self.scene)
        spec["source"] = dict(
            directory=str(self.scene),
            sha256={name: sha256(self.scene / name) for name in ("model.npz", "motion.npz")},
        )
        self.profile.write_text(json.dumps(spec))

    def test_historical_recipe(self):
        model, motion, identity = load_input(self.profile)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "Y200-lowdamp"
            configure(
                self.scene,
                path,
                membrane_modulus=200,
                membrane_damping_time=0.000002,
            )
            old = Model.load(path / "model.npz")
        group = motion["group"]
        cloth_tri = (group[old.data.tri_indices] == 0).all(1)
        cloth_edge = (group[np.maximum(old.data.edge_indices, 0)] == 0).all(1)
        old.data.tri_materials[cloth_tri, :2] *= 2
        old.data.edge_bending_properties[cloth_edge, 0] *= 100
        old.contact.beta = 100
        old.contact.plane_friction = 0.7
        old.contact.plane_damping = 0
        for key, value in vars(old.data).items():
            np.testing.assert_array_equal(value, vars(model.data)[key], err_msg=key)
        np.testing.assert_array_equal(old.rest, model.rest)
        np.testing.assert_array_equal(old.planes, model.planes)
        self.assertEqual(old.contact, model.contact)
        self.assertEqual(identity["profile_id"], "grasp-high-stiffness-v1")
        self.assertEqual(model.to_length_unit("m").contact.beta, 10000)

    def test_defaults_and_explicit_custom_input(self):
        args = parse_args(["--output", "unused"])
        self.assertEqual((args.outer, args.inner, args.dt), (20, 5, 1 / 120))
        self.assertTrue(args.residual_forwarding)
        self.assertFalse(parse_args(["--output", "unused", "--no-residual-forwarding"]).residual_forwarding)
        _, _, identity = load_input(scene=self.scene)
        self.assertEqual(identity["profile_id"], "custom-scene")
        self.assertIsNone(identity["profile"])
        with self.assertRaises(ValueError):
            load_input(DEFAULT_PROFILE, self.scene)

    def test_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            spec = json.loads(self.profile.read_text())
            spec["source"]["sha256"]["model.npz"] = "0" * 64
            profile = path / "invalid.json"
            profile.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                load_input(profile)
            model, motion, identity = load_input(self.profile)
            model.save(path / "model.npz")
            np.savez_compressed(path / "motion.npz", **motion)
            config = save_run_config(path, model, motion, identity, parse_args(["--output", str(path)]))
            report = dict(
                profile_id=identity["profile_id"],
                model_physics_sha256=config["effective"]["model_physics_sha256"],
                run_config_sha256=sha256(path / "run-config.json"),
            )
            verify_saved_input(path, report)
            with (path / "model.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Saved input was modified"):
                verify_saved_input(path, report)
