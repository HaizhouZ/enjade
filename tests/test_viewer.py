import math
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

import numpy as np

from enjade import (
    ClothCfg,
    ClothGridCfg,
    ContactSettings,
    PlaneCfg,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
    URDFCfg,
)
from enjade.api.viewer import Viewer


class PointerViewer(Viewer):
    """Drive real viewer input between event delivery and the simulation step."""

    def pick(self, body: int) -> tuple[float, float, float]:
        vertex = np.flatnonzero(self._vertex_bodies[0] == body)[0]
        x, y, z = self.meshes[0].vertices[vertex]
        return float(x), float(y), float(z)

    def drag_event(
        self,
        phase: str,
        start: tuple[float, float, float],
        end: tuple[float, float, float],
    ) -> None:
        self._pointer_drag(0, None, 1, phase, start, end)

    def sample_force(self, body: int) -> tuple[float, np.ndarray]:
        self._apply_drag()
        try:
            return float(self._drag_body_mass[0][body]), self.sim.world.body_force[
                body
            ].numpy()
        finally:
            self._restore_drag()

    def change_method(self, method: Literal["DAT", "CCD"]) -> None:
        self.method_input.value = method
        self._apply_iteration_budget()


class ViewerTests(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("yourdfpy") and find_spec("trimesh"), "requires robot extra"
    )
    def test_robot_surface(self):
        urdf = (
            Path(__file__).parents[1]
            / "experiments"
            / "robot"
            / "fixtures"
            / "arm.urdf"
        )
        model = SceneCfg(robot=URDFCfg(path=urdf)).to_model()
        self.assertEqual(len(model.data.tri_indices), 0)
        sim = Simulation(model, cfg=SimulationCfg(sweeps=5))
        with PointerViewer(sim, port=18762) as view:
            self.assertEqual(len(view.meshes[0].faces), len(model.surface_triangles))
            body = model.body_id("lower")
            start = view.pick(body)
            end = (start[0] + 0.1, start[1], start[2])
            view.drag_event("start", start, start)
            self.assertTrue(view.drag)
            self.assertEqual(view.selected_body, body)
            original = sim.world.body_force.numpy()
            view.drag_event("update", start, end)
            connected_mass = sum(
                body.mass for body in model.bodies if body.mode == "dynamic"
            )
            mass, force = view.sample_force(body)
            self.assertAlmostEqual(mass, connected_mass)
            expected_force = connected_mass * view.force_gain * (np.array(end) - start)
            np.testing.assert_allclose(force, expected_force, atol=1e-4)
            sim.set_joint_control("shoulder", target=0.3, kp=20, kd=1)
            view.step_once()
            view.update()
            self.assertGreater(sim.time, 0)
            self.assertGreater(sim.world.joint_position("shoulder"), 0)
            np.testing.assert_array_equal(sim.world.body_force.numpy(), original)
            view.drag_event("end", start, end)
            self.assertFalse(view.drag)

    def test_switch_truncation(self):
        sim = Simulation(SceneCfg(cloth={"sheet": ClothCfg(position=(0, 0, 0.15))}))
        original = sim.pcg_options
        with PointerViewer(
            sim, port=18765, asynchronous=True, iteration_controls=True
        ) as view:
            for method in ("CCD", "DAT"):
                assert sim.device_run is not None
                sim.device_run.launch(1).result()
                before = sim.world.positions().copy()
                clock, world = sim.time, sim.world
                view.change_method(method)
                self.assertIs(sim.world, world)
                self.assertEqual(sim.time, clock)
                np.testing.assert_array_equal(sim.world.positions(), before)
                self.assertEqual(
                    sim.using_ccd, method == "CCD", view.solver_status.content
                )
                assert sim.device_run is not None
                sim.device_run.launch(1).result()
                self.assertGreater(sim.time, 0)
            self.assertEqual(sim.pcg_options, original)

    def test_async_viewer_reset(self):
        sim = Simulation(SceneCfg(cloth={"sheet": ClothCfg(position=(0, 0, 0.15))}))
        initial = sim.world.positions()
        with Viewer(sim, port=18765, asynchronous=True) as view:
            for _ in range(2):
                view.step_once()
                view.update(publish=False)
                self.assertEqual(sim.time, 0)
                deadline = time.monotonic() + 5
                while sim.time == 0:
                    self.assertLess(time.monotonic(), deadline)
                    view.update(publish=False)
                    time.sleep(0.001)
                self.assertGreater(view.fps, 0)
                self.assertLess(sim.world.positions()[0, 2], initial[0, 2])
                view.reset()
                np.testing.assert_array_equal(sim.world.positions(), initial)
                self.assertEqual(sim.time, 0)
                self.assertTrue(view.paused)
                self.assertEqual(view.run.label, "Run")
            view.set_running(True)
            view.reset()
            self.assertFalse(view.paused)
            self.assertEqual(view.run.label, "Pause")

    def _step_async(self, view: Viewer, sim: Simulation):
        before = sim.time
        view.step_once()
        view.update(publish=False)
        deadline = time.monotonic() + 5
        while sim.time == before and not sim.failed:
            self.assertLess(time.monotonic(), deadline)
            view.update(publish=False)
            time.sleep(0.001)
        self.assertFalse(sim.failed)

    def test_async_drag_retains_and_releases_force(self):
        sim = Simulation(SceneCfg(cloth={"sheet": ClothCfg(position=(0, 0, 0.15))}))
        with Viewer(sim, port=18767, asynchronous=True) as view:
            view.select_vertex(60)
            view.set_drag(True)
            view.set_target(view.drag_target + np.array([0.02, 0, 0]))
            original = sim.world.force[60].numpy()
            self._step_async(view, sim)
            self.assertGreater(sim.world.force[60].numpy()[0], original[0])
            view.set_drag(False)
            np.testing.assert_array_equal(sim.world.force[60].numpy(), original)

    def test_async_kinematic_cloth_drag_holds_and_releases(self):
        sim = Simulation(SceneCfg(cloth={"sheet": ClothCfg(position=(0, 0, 0.15))}))
        with Viewer(
            sim, port=18768, asynchronous=True, kinematic_cloth_drag=True
        ) as view:
            vertex = 60
            initial = sim.world.positions()
            target = initial[vertex] + np.array([0, 0, 0.01])
            original_target = sim.world.target[vertex].numpy()
            view.select_vertex(vertex)
            view.set_drag(True)
            view.set_target(target)
            self._step_async(view, sim)
            self.assertGreater(sim.world.positions()[vertex, 2], initial[vertex, 2])
            self.assertLess(sim.world.positions()[vertex, 2], target[2])
            for _ in range(12):
                self._step_async(view, sim)
            for _ in range(4):
                self._step_async(view, sim)
                np.testing.assert_allclose(
                    sim.world.positions()[vertex], target, atol=1e-6, rtol=0
                )
            self.assertLess(sim.world.positions()[0, 2], initial[0, 2])

            view.set_drag(False)
            np.testing.assert_array_equal(
                sim.world.target[vertex].numpy(), original_target
            )
            self._step_async(view, sim)
            self.assertLess(sim.world.positions()[vertex, 2], target[2] - 1e-5)

    def test_contact_overlays_and_fps_plot(self):
        scene = SceneCfg(
            planes={"floor": PlaneCfg()},
            cloth={
                "sheet": ClothCfg(position=(0, 0, 0.02)),
            },
        )
        sim = Simulation(scene, cfg=SimulationCfg(dt=0.01, sweeps=5))
        with Viewer(sim, port=18766) as view:
            view.contacts_input.value = True
            view.forces_input.value = True
            for _ in range(18):
                sim.step()
            view.update()
            self.assertTrue(view.contact_points.visible)
            self.assertGreater(len(view.contact_points.points), 0)
            self.assertGreater(len(view.contact_forces.points), 0)
            self.assertTrue(np.any(np.diff(view.contact_forces.points, axis=1)))
            deadline = time.monotonic() + 5
            while view.fps_plot.data[1][-1] <= 0:
                self.assertLess(time.monotonic(), deadline)
                view.update()
                time.sleep(0.001)
            self.assertGreater(view.fps_plot.data[1][-1], 0)
            view.contacts_input.value = False
            view.forces_input.value = False
            view.update()
            self.assertFalse(view.contact_points.visible)
            self.assertFalse(view.contact_forces.visible)

    def test_kinematic_drag_bounds_motion_from_the_accepted_position(self):
        scene = SceneCfg(
            planes={"floor": PlaneCfg()},
            cloth={
                "sheet": ClothCfg(position=(0, 0, 0.001)),
            },
        )
        sim = Simulation(scene)
        with Viewer(sim, port=18768, kinematic_cloth_drag=True) as view:
            vertex = 60
            rest = sim.world.positions()
            faces = view.meshes[0].faces
            neighbors = np.unique(faces[(faces == vertex).any(axis=1)])
            edges = rest[neighbors] - rest[vertex]
            distances = np.sqrt(np.sum(edges * edges, axis=1))
            limit = 0.2 * distances[distances > 0].min()
            view.select_vertex(vertex)
            view.set_drag(True)
            view.set_target(sim.world.positions()[vertex] - np.array([0, 0, 0.2]))
            for _ in range(12):
                accepted = sim.world.positions()[vertex]
                view.step_once()
                view.update(publish=False)
                command = sim.world.target[vertex].numpy(expected=np.float32)
                self.assertLessEqual(math.dist(command, accepted), limit + 1e-7)
            self.assertGreater(sim.world.positions()[vertex, 2], 0)

    def test_configured_viewer_startup_and_fps(self):
        scene = SceneCfg(cloth={"sheet": ClothCfg(position=(0, 0, 0.15))})
        cfg = SimulationCfg(log_startup=True, viewer=True, viewer_port=18763)
        with self.assertLogs("enjade", level="INFO") as startup:
            sim = Simulation(scene, cfg=cfg, num_envs=2)
        self.addCleanup(sim.close_viewer)
        viewer = sim.viewer
        assert viewer is not None
        self.assertIn("2 environments", startup.output[0])
        self.assertIn(viewer.url, startup.output[-1])
        with urlopen(viewer.url, timeout=5) as response:
            self.assertEqual(response.status, 200)
        self.assertEqual(sim.fps, 0)
        first = sim.step()
        self.assertAlmostEqual(sim.fps, 1 / first["complete_seconds"])
        self.assertEqual(viewer.fps, sim.fps)
        self.assertIn(f"{sim.fps:.0f}", viewer.fps_display.content)
        viewer.show_all.value = False
        viewer.select_world(1)
        self.assertEqual(viewer.world_input.value, "1")
        self.assertEqual([mesh.visible for mesh in viewer.meshes], [False, True])
        viewer.reset()
        self.assertEqual(viewer.fps, 0)
        sim.close_viewer()
        self.assertIsNone(sim.viewer)

    def test_interaction(self):
        scene = SceneCfg(
            planes={"floor": PlaneCfg()},
            contact=ContactSettings(friction=0.4),
            cloth={
                "sheet": ClothCfg(
                    geometry=ClothGridCfg(vertices_per_side=9),
                    material=ShellMaterial(young=1e5),
                    position=(0, 0, 0.2),
                    pin_where=lambda x, y, z: (
                        (y == y.min()) & (np.abs(x) == np.abs(x).max())
                    ),
                )
            },
        )
        sim = Simulation(
            scene,
            num_envs=2,
            cfg=SimulationCfg(sweeps=5, solver=SolverSettings(inner=10)),
        )
        with Viewer(sim, port=18761) as view:
            with urlopen(
                f"http://127.0.0.1:{view.server.get_port()}", timeout=5
            ) as response:
                self.assertEqual(response.status, 200)
            view.select_world(1)
            view.select_vertex(0)
            view.set_drag(True)
            self.assertFalse(view.drag)
            view.select_vertex(40)
            world = sim.worlds[1]
            forces = np.full((81, 3), 1e-5, np.float32)
            world.set_forces(forces)
            view.update()
            self.assertEqual(sim.time, 0)
            np.testing.assert_array_equal(world.force.numpy(), forces)
            view.set_drag(True)
            view.set_target(view.drag_target + view.offsets[1] + np.array([0, 0, 0.01]))
            view.step_once()
            view.update()
            self.assertGreater(sim.time, 0)
            np.testing.assert_array_equal(world.force.numpy(), forces)
            self.assertGreater(
                world.positions()[40, 2], sim.worlds[0].positions()[40, 2]
            )
            view.reset()
            view.update()
            self.assertEqual(sim.time, 0)
            self.assertFalse(view.drag)
