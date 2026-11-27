"""Viser interaction. Callbacks enqueue actions; physics mutates on one thread."""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import partial
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING

import numpy as np
import cuda.bindings.driver as cuda
import viser

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.model.mesh import tensor

if TYPE_CHECKING:
    from vertex_lab.solver.runtime import Simulation


class Viewer:
    def __init__(self, simulation: Simulation, port: int = 8080, graph: bool = True):
        self.sim: Simulation = simulation
        self.graph: bool = graph
        self.units_per_meter: float = simulation.worlds[0].model.units_per_meter
        self.commands: SimpleQueue[Callable[[], None]] = SimpleQueue()
        self.server: viser.ViserServer = viser.ViserServer(
            host="127.0.0.1", port=port, label="vertex_lab"
        )
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid(
            "/ground", width=2, height=2, cell_size=0.05, section_size=0.25
        )
        self.paused: bool = True
        self.single: bool = False
        self.drag: bool = False
        self.selected_world: int = 0
        flags = tensor(simulation.worlds[0].model.data.particle_flags, gpu.int32)
        selected = np.flatnonzero(flags.numpy() & 1)
        self.selected_vertex: int = int(selected[0]) if len(selected) else 0
        self.force_gain: float = 2.0
        self.materials: list[tuple[gpu.Tensor, gpu.Tensor, gpu.Tensor]] = [
            (
                tensor(w.model.data.tri_materials).clone(),
                tensor(w.model.data.tet_materials).clone(),
                tensor(w.model.data.edge_bending_properties).clone(),
            )
            for w in simulation.worlds
        ]
        self.drag_target: np.ndarray = np.zeros(3)
        self.offsets: list[np.ndarray] = [
            np.array([0.4 * i, 0, 0]) for i in range(len(simulation.worlds))
        ]
        self.meshes: list[viser.MeshHandle] = []
        for i, w in enumerate(simulation.worlds):
            self.meshes.append(
                self.server.scene.add_mesh_simple(
                    f"/world{i}",
                    w.positions() / self.units_per_meter,
                    tensor(w.model.data.tri_indices, gpu.int32).numpy(),
                    color=(80, 170, 230),
                    side="double",
                    position=self.offsets[i],
                )
            )
        self.status: viser.GuiMarkdownHandle = self.server.gui.add_markdown(
            "Paused. Start or single-step; drag applies a spring force to the selected free vertex."
        )
        self.run: viser.GuiCheckboxHandle = self.server.gui.add_checkbox("Run", False)
        self.server.gui.add_button("Single step").on_click(
            lambda e: self.commands.put(self.step_once)
        )
        self.server.gui.add_button("Reset").on_click(
            lambda e: self.commands.put(self.reset)
        )
        self.server.gui.add_dropdown(
            "World", [str(i) for i in range(len(simulation.worlds))]
        ).on_update(
            lambda e: self.commands.put(partial(self.select_world, int(e.target.value)))
        )
        self.server.gui.add_slider(
            "Vertex",
            0,
            max(w.n for w in simulation.worlds) - 1,
            1,
            self.selected_vertex,
        ).on_update(
            lambda e: self.commands.put(
                partial(self.select_vertex, int(e.target.value))
            )
        )
        self.drag_input: viser.GuiCheckboxHandle = self.server.gui.add_checkbox(
            "Apply drag force", False
        )
        self.server.gui.add_slider(
            "Drag stiffness (N/m)", 0.0, 20.0, 0.1, 2.0
        ).on_update(
            lambda e: self.commands.put(partial(self.set_gain, float(e.target.value)))
        )
        self.server.gui.add_slider(
            "Material stiffness scale", 0.1, 3.0, 0.1, 1.0
        ).on_update(
            lambda e: self.commands.put(
                partial(self.set_material, float(e.target.value))
            )
        )
        self.gizmo: viser.TransformControlsHandle = (
            self.server.scene.add_transform_controls(
                "/drag",
                scale=0.08,
                disable_rotations=True,
                position=simulation.worlds[0].positions()[self.selected_vertex]
                / self.units_per_meter,
            )
        )
        self.run.on_update(
            lambda e: self.commands.put(partial(self.set_running, bool(e.target.value)))
        )
        self.drag_input.on_update(
            lambda e: self.commands.put(partial(self.set_drag, bool(e.target.value)))
        )
        self.gizmo.on_update(
            lambda e: self.commands.put(
                partial(self.set_target, np.array(e.target.position))
            )
        )

        @self.server.on_client_connect
        def connected(client):
            client.camera.position = (0.45, -0.5, 0.4)
            client.camera.look_at = (0, 0, 0.1)

    def set_running(self, running: bool):
        self.paused = not running

    def step_once(self):
        self.single = True

    def reset(self):
        self.paused = True
        self.single = False
        self.run.value = False
        self.sim.reset()
        self.status.content = "Time 0.0000 s | Paused after reset"
        if self.graph:
            self.sim.enable_graph()
        self.drag = False
        self.drag_input.value = False

    def select_world(self, world: int):
        self.selected_world = world
        self.selected_vertex = min(self.selected_vertex, self.sim.worlds[world].n - 1)

    def select_vertex(self, vertex: int):
        self.selected_vertex = min(vertex, self.sim.worlds[self.selected_world].n - 1)

    def set_drag(self, enabled: bool):
        self.drag = enabled
        world = self.sim.worlds[self.selected_world]
        self.drag_target = world.positions()[self.selected_vertex].copy()
        self.gizmo.position = (
            self.drag_target / self.units_per_meter + self.offsets[self.selected_world]
        )

    def set_material(self, scale: float):
        world = self.sim.worlds[self.selected_world]
        tri, tet, bending = (
            base if len(base) else None for base in self.materials[self.selected_world]
        )
        world.update_material(
            tri_materials=tri,
            tet_materials=tet,
            edge_bending_properties=bending,
            stiffness_scale=scale,
        )

    def set_gain(self, gain: float):
        self.force_gain = gain

    def set_target(self, target: np.ndarray):
        self.drag_target = (
            target - self.offsets[self.selected_world]
        ) * self.units_per_meter

    def update(self, publish=True):
        while True:
            try:
                command = self.commands.get_nowait()
            except Empty:
                break
            command()
        for i, w in enumerate(self.sim.worlds):
            if self.drag and i == self.selected_world:
                programs().model.preparation.drag_force(
                    w.position_data.as_cute(1), w.integers.as_cute(0), w.force.as_cute(1), self.selected_vertex,
                    self.force_gain,
                    self.drag_target[0], self.drag_target[1], self.drag_target[2],
                    cuda.CUstream(gpu.current_stream().cuda_stream),
                )
            else:
                w.force.zero_()
        if not self.paused or self.single:
            self.single = False
            try:
                result = self.sim.step()
                self.status.content = f"Time {self.sim.time:.4f} s | complete step {result['complete_seconds'] * 1000:.2f} ms | {len(self.sim.worlds)} independent worlds"
            except (RuntimeError, FloatingPointError) as error:
                self.paused = True
                self.run.value = False
                self.status.content = f"Paused after error: {error}. Reset required."
        if publish:
            for mesh, w in zip(self.meshes, self.sim.worlds):
                mesh.vertices = np.asarray(w.positions() / self.units_per_meter, dtype=np.float32)


def serve(simulation, port=8080, graph=True):
    view = Viewer(simulation, port, graph)
    print(f"Viser: http://127.0.0.1:{view.server.get_port()}", flush=True)
    try:
        last_publish = 0.0
        while True:
            start = time.perf_counter()
            publish = start - last_publish >= 1 / 30
            view.update(publish=publish)
            if publish:
                last_publish = start
                # Physics follows its timestep, independently of the display rate.
            interval = 1 / 60 if view.paused else simulation.dt * simulation.substeps
            time.sleep(max(0, interval - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        view.server.stop()
