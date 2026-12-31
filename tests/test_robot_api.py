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
from solver_helpers import cloth

from enjade import (
    ClothCfg,
    ClothGridCfg,
    Model,
    PlaneCfg,
    SceneCfg,
    Simulation,
    SimulationCfg,
    SolverSettings,
    TriangleMeshCfg,
    URDFCfg,
)
from enjade.api.model import ContactSettings

ROOT = Path(__file__).resolve().parents[1]


class RobotTests(unittest.TestCase):
    def test_initial_turns_survive_save_step_and_reset(self):
        path = ROOT / "experiments/robot/fixtures/arm.urdf"
        for angle in (3.2508, -2 * np.pi - 0.3):
            scene = SceneCfg(
                robot=URDFCfg(path=path, joint_positions={"shoulder": angle})
            )
            model = scene.to_model()
            # The zero drive target must not determine the initial angle.
            self.assertEqual(model.joints[0].target, 0)
            with tempfile.TemporaryDirectory() as d:
                saved = Path(d) / "turns.npz"
                model.save(saved)
                model = Model.load(saved)
            for affine in (False, True):
                cfg = SimulationCfg(solver=SolverSettings(affine_bodies=affine))
                sim = Simulation(model, cfg=cfg, num_envs=2)
                run = sim.capture_run(joint_io="position")
                joint_io = run.joint_io
                assert joint_io is not None
                initial = joint_io.qpos.numpy(expected=np.float32)
                np.testing.assert_allclose(initial[:, 0], angle, atol=1e-6)
                np.testing.assert_array_equal(joint_io.qvel.numpy(), 0)
                self.assertEqual(run.launch(2).result()["error"], 0)
                np.testing.assert_allclose(
                    joint_io.qpos.numpy(expected=np.float32)[:, 0], angle, atol=0.01
                )
                run.reset()
                np.testing.assert_array_equal(
                    joint_io.qpos.numpy(expected=np.float32), initial
                )

    def test_link_frames_and_native_views(self):
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf")
        )
        model = scene.to_model()
        np.testing.assert_allclose(
            model.link_frames["upper"], [-0.1, 0, 0, 1, 0, 0, 0], atol=1e-12
        )
        self.assertIn("tool", model.link_frames)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "arm.npz"
            model.save(path)
            restored = Model.load(path)
        self.assertEqual(model.link_frames, restored.link_frames)
        self.assertAlmostEqual(
            restored.to_length_unit("cm").link_frames["upper"][0], -10
        )
        sim = Simulation(scene, cfg=SimulationCfg(dt=1 / 120, sweeps=5), num_envs=2)
        run = sim.capture_run(joint_io="position")
        stage = run.bind_articulation_reset()
        self.assertIs(stage, run.bind_articulation_reset())
        self.assertEqual(tuple(stage.pose.shape), (2, 2, 7))
        with self.assertRaises(ValueError):
            run.bind_contact_wrench([0, 2])
        query = run.bind_contact_wrench([0, 1])
        query.origins.zero_()
        query.refresh()
        np.testing.assert_array_equal(query.wrench.numpy(), 0)
        np.testing.assert_array_equal(query.count.numpy(), 0)

    def test_joint_projection_matches_urdf_and_velocity(self):
        path = ROOT / "experiments/robot/fixtures/arm.urdf"
        self._check_joint_projection(path, SceneCfg(robot=URDFCfg(path=path)))

    def test_joint_projection_from_saved_model(self):
        path = ROOT / "experiments/robot/fixtures/arm.urdf"
        scene = SceneCfg(robot=URDFCfg(path=path))
        with tempfile.TemporaryDirectory() as d:
            compiled = Path(d) / "arm.npz"
            scene.to_model().save(compiled)
            model = Model.load(compiled)
        self._check_joint_projection(path, model)

    def _check_joint_projection(self, path: Path, source: SceneCfg | Model) -> None:
        sim = Simulation(source, cfg=SimulationCfg(dt=1 / 120, sweeps=5), num_envs=2)
        run = sim.capture_run(joint_io="position")
        stage = run.bind_articulation_reset()
        q = np.array([0.5, -0.2], np.float32)
        v = np.array([0.7, 0.3], np.float32)
        stage.mask.copy_(np.array([True, False]))
        stage.qpos.copy_(np.stack([q, q]))
        stage.qvel.copy_(np.stack([v, v]))
        gravity = sim.worlds[0].gravity.numpy().copy()
        rigid = sim.runtime_batches[0].rigid_data
        assert rigid is not None
        mass = rigid.params[0, :, 0].numpy().copy()
        stage.gravity.zero_()
        stage.mass.fill_(1.0)
        stage.gains.zero_()
        other = sim.worlds[1].body_pose.numpy()
        stage.commit_joints()

        def centers(values: np.ndarray) -> np.ndarray:
            angles: dict[str, float] = dict(
                zip(("shoulder", "elbow"), map(float, values), strict=True)
            )
            model = SceneCfg(
                robot=URDFCfg(path=path, joint_positions=angles)
            ).to_model()
            return np.array([body.translation for body in model.bodies])

        w = sim.worlds[0]
        np.testing.assert_allclose(
            w.body_pose.numpy(expected=np.float32)[:, :3], centers(q), atol=1e-6
        )
        expected = (centers(q + v * 0.001) - centers(q - v * 0.001)) / 0.002
        np.testing.assert_allclose(
            w.body_velocity.numpy(expected=np.float32), expected, atol=5e-5
        )
        np.testing.assert_array_equal(sim.worlds[1].body_pose.numpy(), other)

        # The existing trajectory driver and a joint reset must produce identical poses.
        from enjade.backend import runtime as gpu
        from enjade.execution.trajectory import (
            KinematicControlAlgo,
            KinematicJointTrajectory,
        )

        batch = sim.runtime_batches[0]
        jd = batch.joint_data
        assert jd is not None and batch.rigid_data is not None
        target = batch.rigid_data.target.clone()
        drive = KinematicControlAlgo(
            KinematicJointTrajectory(np.stack((q, q))),
            batch.integration.status,
            jd.ids,
            jd.frames,
            jd.control,
            target,
            sim.dt,
            gpu.zeros((2,), dtype=gpu.int32),
        )
        drive.call()
        np.testing.assert_allclose(
            target.numpy(expected=np.float32)[0],
            w.body_pose.numpy(expected=np.float32),
            atol=1e-6,
        )
        sim.reset()
        assert sim.runtime_batches[0] is batch
        np.testing.assert_array_equal(w.gravity.numpy(), gravity)
        np.testing.assert_array_equal(batch.rigid_data.params[0, :, 0].numpy(), mass)

    def test_cuda_contact_slots_are_borrowed(self):
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf")
        )
        sim = Simulation(scene, cfg=SimulationCfg(dt=1 / 120, sweeps=5), num_envs=1)
        w = sim.world
        assert w.contact_history is not None
        with patch.object(
            type(w.contact_history.state), "numpy", side_effect=AssertionError
        ):
            raw = w.contact_snapshot(device="cuda", forces_only=True)
            self.assertIs(raw["state"], w.contact_history.state)
            self.assertEqual(raw["lam"].data_ptr(), raw["state"].data_ptr())
            self.assertIsNotNone(raw["weights"].as_cute())
            self.assertNotIn("data", raw)
            self.assertIn("data", w.contact_snapshot(device="cuda"))
        with self.assertRaises(ValueError):
            w.contact_snapshot(device="other")
        self.assertIsInstance(w.contact_snapshot()["lam"], np.ndarray)

    def test_scene_and_batch_controls(self):
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf")
        )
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
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf")
        )
        sim = Simulation(scene, num_envs=2)
        sim.set_joint_control("shoulder", target=[-0.3, 0.3], kp=20, kd=1)
        world = sim.worlds[0]
        controls = world.joint_snapshot()["control"].copy()
        sim.solver_options.inner = 10
        np.testing.assert_array_equal(world.joint_snapshot()["control"], controls)
        solver = sim.execution.solvers[0]
        with self.assertRaisesRegex(ValueError, "Point DAT"):
            sim.solver_options.point_dat = True
        self.assertIs(sim.execution.solvers[0], solver)
        self.assertFalse(sim.solver_options.point_dat)
        np.testing.assert_array_equal(world.joint_snapshot()["control"], controls)
        sim.step()
        a, b = sim.joint_positions("shoulder")
        self.assertLess(a, b)

    def test_joint_diagnostics_only_read_requested_poses(self):
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf")
        )
        for affine in (False, True):
            with self.subTest(affine=affine):
                cfg = SimulationCfg()
                cfg.solver.affine_bodies = affine
                sim = Simulation(scene, cfg=cfg)
                world = sim.world
                sim.step()
                poses = world.body_snapshot()
                with patch.object(
                    type(world), "body_snapshot", side_effect=AssertionError
                ):
                    joints = world.joint_snapshot()
                for phase in ("trial", "anchor"):
                    expected = [
                        j.affine_joint_residual(poses[phase])
                        if affine
                        else j.joint_geometry(poses[phase])[0]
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
        solver = sim.execution.solvers[0]
        stages: list[str] = []
        with trace_outer(solver, stages.append):
            sim.step()
        with (
            self.assertRaisesRegex(RuntimeError, "trace failure"),
            trace_outer(solver, stages.append),
        ):
            raise RuntimeError("trace failure")
        self.assertNotIn("prepare_outer", vars(solver))
        self.assertNotIn("finish_outer", vars(solver))
        sim.step()
        self.assertEqual(stages, ["refresh", "trial_step", "anchor_accept"] * 2)

    def test_named_access(self):
        scene = SceneCfg(
            robot=URDFCfg(path=ROOT / "experiments/robot/fixtures/arm.urdf"),
            cloth={
                "sheet": ClothCfg(
                    geometry=ClothGridCfg(vertices_per_side=5), position=(0, 0, 0.2)
                ),
                "other": ClothCfg(
                    geometry=ClothGridCfg(vertices_per_side=4), position=(0.5, 0, 0.2)
                ),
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
            world.joint_position("shoulder"),
            world.joint_snapshot()["state"][model.joint_id("shoulder"), 0],
        )
        np.testing.assert_array_equal(
            world.body_pose_by_name("tool"),
            world.body_snapshot()["pose"][model.body_id("lower")],
        )
        np.testing.assert_array_equal(
            world.positions("other"), world.positions()[25:41]
        )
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
        model = (
            SceneCfg(
                cloth={"cloth": ClothCfg(geometry=ClothGridCfg(vertices_per_side=4))}
            )
            .to_model()
            .to_length_unit("cm")
        )
        model.contact = ContactSettings(**spec["contact_model_units"])
        model.save(root / "model.npz")
        np.savez(root / "motion.npz", group=np.zeros(len(model.rest), np.int32))
        with redirect_stdout(StringIO()):
            configure(root, self.scene)
        spec["source"] = {
            "directory": str(self.scene),
            "sha256": {
                name: sha256(self.scene / name) for name in ("model.npz", "motion.npz")
            },
        }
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
        assert isinstance(old.data.tri_indices, np.ndarray)
        assert isinstance(old.data.edge_indices, np.ndarray)
        assert isinstance(old.data.tri_materials, np.ndarray)
        assert isinstance(old.data.edge_bending_properties, np.ndarray)
        cloth_tri = (group[np.asarray(old.data.tri_indices, dtype=np.int32)] == 0).all(
            1
        )
        cloth_edge = (
            group[np.maximum(np.asarray(old.data.edge_indices, dtype=np.int32), 0)] == 0
        ).all(1)
        old.data.tri_materials[cloth_tri, :2] *= 2
        old.data.edge_bending_properties[cloth_edge, 0] *= 100
        old.contact.plane_friction = 0.7
        old.contact.plane_damping = 0
        for key, value in vars(old.data).items():
            np.testing.assert_array_equal(value, vars(model.data)[key], err_msg=key)
        np.testing.assert_array_equal(old.rest, model.rest)
        np.testing.assert_array_equal(old.planes, model.planes)
        self.assertEqual(old.contact, model.contact)
        self.assertEqual(identity["profile_id"], "grasp-high-stiffness-v1")

    def test_defaults_and_explicit_custom_input(self):
        args = parse_args(["--output", "unused"])
        self.assertEqual((args.outer, args.inner, args.dt), (20, 5, 1 / 120))
        self.assertTrue(args.residual_forwarding)
        self.assertFalse(
            parse_args(
                ["--output", "unused", "--no-residual-forwarding"]
            ).residual_forwarding
        )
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
            from enjade.api._archive import save_arrays

            save_arrays(path / "motion.npz", motion, compressed=True)
            config = save_run_config(
                path, model, motion, identity, parse_args(["--output", str(path)])
            )
            report = {
                "profile_id": identity["profile_id"],
                "model_physics_sha256": config["effective"]["model_physics_sha256"],
                "run_config_sha256": sha256(path / "run-config.json"),
            }
            verify_saved_input(path, report)
            with (path / "model.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Saved input was modified"):
                verify_saved_input(path, report)


def test_mjcf_analytic_articulation(tmp_path: Path):
    import pytest

    pytest.importorskip("mujoco")
    from enjade import MJCFCfg

    path = tmp_path / "arm.xml"
    path.write_text("""<mujoco><worldbody><body name="base">
        <geom type="box" size=".1 .1 .05"/>
        <body name="arm" pos="0 0 .2">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size=".02 .06" quat="1 0 1 0"/>
        </body>
    </body></worldbody></mujoco>""")
    arm = SceneCfg(robot=MJCFCfg(path=path, analytic=True)).to_model()
    assert arm.joint_id("hinge") == 0
    (capsule,) = arm.bodies[arm.body_id("arm")].primitives
    np.testing.assert_allclose(capsule.rotation[:, 2], [1, 0, 0], atol=1e-6)
    assert arm.analytic_collision


def test_mjcf_compiled_frames_and_geometry(tmp_path: Path):
    import pytest

    mj = pytest.importorskip("mujoco")
    from enjade import MJCFCfg

    path = tmp_path / "offset.xml"
    path.write_text("""<mujoco>
      <asset><mesh name="cube" scale="2 3 4"
        vertex="0 0 0  1 0 0  1 1 0  0 1 0  0 0 1  1 0 1  1 1 1  0 1 1"/></asset>
      <worldbody><body name="base" pos="2 0 0">
        <geom type="mesh" mesh="cube"/>
        <body name="arm" pos="0 0 .2">
          <joint name="hinge" type="hinge" ref="90" pos="1 0 0" axis="0 0 1"/>
          <geom type="capsule" size=".1" fromto="0 0 0 1 0 0"/>
          <body name="slider">
            <joint name="slide" type="slide" ref=".25" axis="1 0 0"/>
            <geom type="sphere" size=".05"/>
          </body>
        </body>
      </body></worldbody></mujoco>""")
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    for coords in (None, (0.0, 0.0), (np.pi / 2, 0.25), (-0.5, 0.1)):
        data.qpos[:] = model.qpos0 if coords is None else coords
        mj.mj_forward(model, data)
        initial: dict[str, float] | None = (
            None if coords is None else dict(zip(("hinge", "slide"), coords))
        )
        robot = SceneCfg(
            robot=MJCFCfg(path=path, analytic=True, joint_positions=initial)
        ).to_model()
        poses = np.array(
            [np.r_[body.translation, body.quaternion] for body in robot.bodies]
        )
        for joint, q in zip(robot.joints, data.qpos, strict=True):
            np.testing.assert_allclose(joint.joint_geometry(poses)[2], q, atol=1e-6)
        base, arm = (robot.bodies[robot.body_id(k)] for k in ("base", "arm"))
        np.testing.assert_allclose(np.ptp(base.points, axis=0), [2, 3, 4], atol=1e-6)
        for name in ("base", "arm", "slider"):
            body = robot.bodies[robot.body_id(name)]
            np.testing.assert_allclose(
                np.asarray(body.translation, dtype=np.float64),
                data.body(name).xipos,
                atol=1e-6,
            )
        (capsule,) = arm.primitives
        np.testing.assert_allclose(abs(capsule.rotation[:, 2]), [1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(
            robot.joints[0].child_position, [0.5, 0, 0], atol=1e-6
        )


def test_mjcf_unnamed_siblings(tmp_path: Path):
    import pytest

    pytest.importorskip("mujoco")
    from enjade import MJCFCfg

    path = tmp_path / "siblings.xml"
    path.write_text("""<mujoco><worldbody><body name="root">
        <geom type="sphere" size=".1"/>
        <body pos="1 0 0"><joint name="a"/><geom type="sphere" size=".1"/></body>
        <body pos="2 0 0"><joint name="b"/><geom type="sphere" size=".1"/></body>
    </body></worldbody></mujoco>""")
    model = SceneCfg(robot=MJCFCfg(path=path, analytic=True)).to_model()
    assert len(model.bodies) == 3
    assert set(model.joint_names) == {"a", "b"}


def test_mjcf_fixed_names_and_collision_geometry(tmp_path: Path):
    import pytest

    pytest.importorskip("mujoco")
    from enjade import MJCFCfg

    path = tmp_path / "fixed.xml"
    for fuse, joint in (("true", "hinge"), ("false", "base_to_tool_fixed")):
        path.write_text(f"""<mujoco><compiler fusestatic="{fuse}"/><worldbody>
          <body name="base"><geom type="sphere" size=".05"/>
            <body name="child" pos="0 0 1"><joint name="{joint}"/><geom type="sphere" size=".05"/></body>
            <body name="tool" pos="1 0 0"><geom type="sphere" size=".05"/></body>
          </body></worldbody></mujoco>""")
        model = SceneCfg(robot=MJCFCfg(path=path, analytic=True)).to_model()
        assert model.body_id("tool") == model.body_id("base")
        assert sum(len(body.collision_shapes) for body in model.bodies) == 3
        assert model.joint_names == (joint,)


def test_mjcf_sibling_masks(tmp_path: Path):
    import mujoco

    from enjade import MJCFCfg

    path = tmp_path / "masks.xml"
    path.write_text("""<mujoco><worldbody><body name="root">
        <geom type="sphere" size=".1"/>
        <body name="a" pos="1 0 0"><joint/><geom type="sphere" size=".1"/></body>
        <body name="b" pos="1.15 0 0"><joint/>
            <geom type="sphere" size=".1" contype="2" conaffinity="2"/>
        </body>
    </body></worldbody></mujoco>""")
    ref = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(ref)
    mujoco.mj_forward(ref, d)
    assert d.ncon == 0
    sim = Simulation(SceneCfg(robot=MJCFCfg(path=path, analytic=True)))
    sim.step()
    assert not len(sim.world.contact_snapshot()["keys"])


def test_urdf_does_not_drop_transmissions(tmp_path: Path):
    import pytest

    path = tmp_path / "drive.urdf"
    path.write_text("""<robot name="arm">
      <link name="a"/><link name="b"/>
      <joint name="elbow" type="continuous"><parent link="a"/><child link="b"/></joint>
      <transmission name="gear"><type>transmission_interface/SimpleTransmission</type>
      <joint name="elbow"/><actuator name="motor"><mechanicalReduction>30</mechanicalReduction></actuator>
      </transmission></robot>""")
    with pytest.raises(ValueError, match="transmission"):
        SceneCfg(robot=URDFCfg(path=path)).to_model()
