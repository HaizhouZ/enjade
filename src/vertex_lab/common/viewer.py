"""Viser interaction. Callbacks enqueue actions; physics mutates on one thread."""

import time
from queue import Empty, SimpleQueue

import numpy as np
import viser
from vertex_lab.model.preparation import tensor, operation
from vertex_lab.common import runtime as gpu


class Viewer:
    def __init__(self, simulation, port=8080):
        self.sim = simulation
        self.units_per_meter = simulation.worlds[0].model.units_per_meter
        self.commands = SimpleQueue()
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="vertex_lab")
        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid(
            "/ground", width=2, height=2, cell_size=0.05, section_size=0.25
        )
        self.paused = True
        self.single = False
        self.drag = False
        self.selected_world = 0
        flags = simulation.worlds[0].model.data["particle_flags"].numpy()
        selected = np.flatnonzero(flags & 1)
        self.selected_vertex = int(selected[0]) if len(selected) else 0
        self.force_gain = 2.0
        self.materials = [
            {
                k: tensor(w.model.data[k]).clone()
                for k in ("tri_materials", "tet_materials", "edge_bending_properties")
            }
            for w in simulation.worlds
        ]
        self.drag_target = np.zeros(3)
        self.offsets = [
            np.array([0.4 * i, 0, 0]) for i in range(len(simulation.worlds))
        ]
        self.meshes = []
        for i, w in enumerate(simulation.worlds):
            self.meshes.append(
                self.server.scene.add_mesh_simple(
                    f"/world{i}",
                    w.positions() / self.units_per_meter,
                    tensor(w.model.data["tri_indices"], gpu.int32).numpy(),
                    color=(80, 170, 230),
                    side="double",
                    position=self.offsets[i],
                )
            )
        self.status = self.server.gui.add_markdown(
            "Paused. Start or single-step; drag applies a spring force to the selected free vertex."
        )
        self.run = self.server.gui.add_checkbox("Run", False)
        self.step_button = self.server.gui.add_button("Single step")
        self.reset_button = self.server.gui.add_button("Reset")
        self.world_input = self.server.gui.add_dropdown(
            "World", [str(i) for i in range(len(simulation.worlds))]
        )
        self.vertex_input = self.server.gui.add_slider(
            "Vertex",
            0,
            max(w.n for w in simulation.worlds) - 1,
            1,
            self.selected_vertex,
        )
        self.drag_input = self.server.gui.add_checkbox("Apply drag force", False)
        self.gain_input = self.server.gui.add_slider(
            "Drag stiffness (N/m)", 0.0, 20.0, 0.1, 2.0
        )
        self.material_input = self.server.gui.add_slider(
            "Material stiffness scale", 0.1, 3.0, 0.1, 1.0
        )
        self.material_input.on_update(
            lambda e: self.commands.put(("material", float(e.target.value)))
        )
        self.gizmo = self.server.scene.add_transform_controls(
            "/drag",
            scale=0.08,
            disable_rotations=True,
            position=simulation.worlds[0].positions()[self.selected_vertex]
            / self.units_per_meter,
        )
        self.run.on_update(lambda e: self.commands.put(("run", bool(e.target.value))))
        self.step_button.on_click(lambda e: self.commands.put(("step", None)))
        self.reset_button.on_click(lambda e: self.commands.put(("reset", None)))
        self.world_input.on_update(
            lambda e: self.commands.put(("world", int(e.target.value)))
        )
        self.vertex_input.on_update(
            lambda e: self.commands.put(("vertex", int(e.target.value)))
        )
        self.drag_input.on_update(
            lambda e: self.commands.put(("drag", bool(e.target.value)))
        )
        self.gain_input.on_update(
            lambda e: self.commands.put(("gain", float(e.target.value)))
        )
        self.gizmo.on_update(
            lambda e: self.commands.put(("target", np.array(e.target.position)))
        )

        @self.server.on_client_connect
        def connected(client):
            client.camera.position = (0.45, -0.5, 0.4)
            client.camera.look_at = (0, 0, 0.1)

    def update(self, graph=True, publish=True):
        while True:
            try:
                action, value = self.commands.get_nowait()
            except Empty:
                break
            if action == "run":
                self.paused = not value
            elif action == "step":
                self.single = True
            elif action == "reset":
                self.paused = True
                self.single = False
                self.run.value = False
                self.sim.reset()
                self.status.content = "Time 0.0000 s | Paused after reset"
                if graph:
                    self.sim.enable_graph()
                self.drag = False
                self.drag_input.value = False
            elif action == "world":
                self.selected_world = value
                self.selected_vertex = min(
                    self.selected_vertex, self.sim.worlds[value].n - 1
                )
            elif action == "vertex":
                self.selected_vertex = min(
                    value, self.sim.worlds[self.selected_world].n - 1
                )
            elif action == "drag":
                self.drag = value
                w = self.sim.worlds[self.selected_world]
                self.drag_target = w.positions()[self.selected_vertex].copy()
                self.gizmo.position = (
                    self.drag_target / self.units_per_meter
                    + self.offsets[self.selected_world]
                )
            elif action == "material":
                w = self.sim.worlds[self.selected_world]
                for key, base in self.materials[self.selected_world].items():
                    values = base.clone()
                    if len(values):
                        operation("scale_columns")(
                            values, 1 if key == "edge_bending_properties" else 2, value
                        )
                    w.update_material(key, values)
            elif action == "gain":
                self.force_gain = value
            elif action == "target":
                self.drag_target = (
                    value - self.offsets[self.selected_world]
                ) * self.units_per_meter
        for i, w in enumerate(self.sim.worlds):
            if self.drag and i == self.selected_world:
                operation("drag_force")(
                    w.args[2],
                    tensor(w.model.data["particle_flags"], gpu.int32),
                    w.public_order,
                    w.force,
                    self.selected_vertex,
                    self.force_gain,
                    *self.drag_target,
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
                mesh.vertices = w.positions() / self.units_per_meter


def serve(simulation, port=8080, graph=True):
    view = Viewer(simulation, port)
    print(f"Viser: http://127.0.0.1:{view.server.get_port()}", flush=True)
    try:
        last_publish = 0.0
        while True:
            start = time.perf_counter()
            publish = start - last_publish >= 1 / 30
            view.update(graph, publish=publish)
            if publish:
                last_publish = start
            # Physics follows its timestep, independently of the display rate.
            interval = 1 / 60 if view.paused else simulation.dt * simulation.substeps
            time.sleep(max(0, interval - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        view.server.stop()
