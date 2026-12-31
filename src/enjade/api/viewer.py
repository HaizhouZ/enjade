"""Viser interaction. Callbacks enqueue actions; physics mutates on one thread."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from functools import partial
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Protocol

import numpy as np
from cuda.bindings import runtime as cudart
from kCuteDSL.core import allow_host_comm

try:
    import viser
    from viser import transforms, uplot
except ModuleNotFoundError as exc:
    if exc.name != "viser":
        raise
    raise ImportError("Install EnJade with the [viewer] extra to use Viser.") from exc

from enjade.api.viewer_controls import (
    VisualMeshes,
    contact_overlays,
    display_controls,
    force_segments,
)
from enjade.api.viewer_video import ViewerVideo
from enjade.backend import runtime as gpu
from enjade.core.fields.spec import Field

if TYPE_CHECKING:
    from enjade.api.model import Model
    from enjade.api.simulation import Simulation
    from enjade.api.world import World


class _RowNorm(Protocol):
    def __call__(self, values: np.ndarray, /, *, axis: int) -> np.ndarray: ...


_row_norm: _RowNorm = np.linalg.norm


def _cloth_tessellation(faces: np.ndarray, count: int):
    """Add shared edge midpoints for display without adding simulation vertices."""
    pairs = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, inverse = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    ab, bc, ca = (inverse.reshape(-1, 3) + count).T
    a, b, c = faces.T
    refined = np.column_stack((a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca))
    return refined.reshape(-1, 3), edges


def _drag_masses(model: Model):
    """Total dynamic mass of the joint-connected group for each body."""
    parent = list(range(len(model.bodies)))

    def root(index: int):
        while parent[index] != index:
            index = parent[index]
        return index

    dynamic = [body.mode == "dynamic" for body in model.bodies]
    for joint in model.joints:
        a, b = joint.parent, joint.child
        if a >= 0 and dynamic[a] and dynamic[b]:
            parent[root(a)] = root(b)
    masses = np.zeros(len(parent))
    for i, body in enumerate(model.bodies):
        if dynamic[i]:
            masses[root(i)] += body.mass
    return np.array([masses[root(i)] for i in range(len(parent))])


class Viewer:
    """Interactive mesh viewer. Call update on the simulation thread and close when done."""

    def __init__(
        self,
        simulation: Simulation,
        port: int = 8080,
        graph: bool = True,
        *,
        asynchronous: bool = False,
        visual_meshes: VisualMeshes = (),
        drag_strength: float = 120.0,
        drag_strength_limit: float = 300.0,
        cloth_drag_radius: float = 0.0,
        cloth_drag_force_limit: float = 0.18,
        iteration_controls: bool = False,
        cloth_visual_detail: bool = False,
        kinematic_cloth_drag: bool = False,
    ):
        if not 0 <= drag_strength <= drag_strength_limit or not np.isfinite(
            drag_strength_limit
        ):
            raise ValueError("Drag strength must be within the configured finite range")
        if drag_strength_limit == 0:
            raise ValueError("Drag strength limit must be positive")
        if not 1 <= port <= 65535:
            raise ValueError("Viser port must be in the range 1..65535")
        if simulation.device_run is not None:
            raise ValueError("Reset the device run before starting the viewer")
        if any(
            not (w.flow or w.mpm or len(w.model.surface_triangles))
            for w in simulation.worlds
        ):
            raise ValueError("Viewer requires triangles or particles in every world")
        if iteration_controls and not asynchronous:
            raise ValueError("Live solver settings require an asynchronous viewer")
        if not np.isfinite(cloth_drag_force_limit) or cloth_drag_force_limit <= 0:
            raise ValueError("Cloth drag force limit must be finite and positive")
        self._cloth_drag_radius = cloth_drag_radius
        self._cloth_drag_force_limit = cloth_drag_force_limit
        self._cloth_drag_weights: np.ndarray | None = None
        self._kinematic_cloth_drag = kinematic_cloth_drag
        self._drag_pin = None
        self._applied_pin_target = None
        self._pin_step_limit = 0.0
        self._pointer_offset = None
        self._async = asynchronous
        self._pending = False
        self._waiting_for_gpu = False
        self._async_seconds = 0.0
        self._next_frame = 0.0
        self._event = None
        self._recording: ViewerVideo | None = None
        self._recording_client: int | None = None
        if asynchronous:
            self._device_run = simulation.capture_run()
            self._stream = gpu.Stream()
            self._event = gpu.cuda_call(
                cudart.cudaEventCreateWithFlags, cudart.cudaEventDisableTiming
            )
        elif graph and simulation.graph is None:
            simulation.enable_graph()
        self.sim: Simulation = simulation
        self.graph: bool = graph
        self.units_per_meter: float = simulation.worlds[0].model.units_per_meter
        self.commands: SimpleQueue[Callable[[], None]] = SimpleQueue()
        self.server: viser.ViserServer = viser.ViserServer(
            host="127.0.0.1", port=port, label="EnJade"
        )

        @self.server.on_client_disconnect
        async def release_disconnected_client(client: viser.ClientHandle):
            self.commands.put(partial(self._release_client, client.client_id))

        self.server.scene.set_up_direction("+z")
        self.server.scene.add_grid(
            "/ground", width=2, height=2, cell_size=0.05, section_size=0.25
        )
        self._last_publish = 0.0
        self._stepping = False
        self._closed = False
        self.paused: bool = True
        self.single: bool = False
        self.drag: bool = False
        self.selected_world: int = 0
        self.selected_body: int | None = None
        self._drag_local = None
        self._drag_client: int | None = None
        self._fps_history: deque[tuple[float, float]] = deque(maxlen=120)
        self._next_plot = 0.0
        self._next_contact_publish = 0.0
        self._step_ms = 0.0
        self._error_message = None
        self._applied_drag: tuple[gpu.Tensor, np.ndarray] | None = None
        self._drag_sample: tuple[float, np.ndarray] | None = None
        self._next_drag_update = 0.0
        self._last_plot_time = 0.0
        flags = gpu.host_array(simulation.worlds[0].model.data.particle_flags, np.int32)
        selected = np.flatnonzero(flags & 1)
        self.selected_vertex: int = int(selected[0]) if len(selected) else 0
        self.force_gain: float = 2.0
        self.drag_target: np.ndarray = np.zeros(3)
        positions = [w.positions() / self.units_per_meter for w in simulation.worlds]
        visible: list[np.ndarray] = []
        for w, q in zip(simulation.worlds, positions, strict=True):
            xyz = [q[w.mpm.nodes :] if w.mpm is not None else q]
            if w.flow is not None and w.n:
                with allow_host_comm(
                    reason="Export accepted poses and samples to the interactive viewer"
                ):
                    xyz.append(
                        w.flow.render.numpy(expected=np.float32) / self.units_per_meter
                    )
            visible.append(np.concatenate(xyz))
        span = max(float(np.ptp(q, axis=0).max()) for q in visible)
        spacing = max(0.1, 1.25 * span)
        columns = int(np.ceil(np.sqrt(len(positions))))
        self.offsets = [
            spacing * np.array([i % columns, i // columns, 0.0])
            for i in range(len(positions))
        ]
        bounds = np.concatenate(
            [q + offset for q, offset in zip(visible, self.offsets)]
        )
        center = (bounds.min(0) + bounds.max(0)) / 2
        distance = max(0.2, float(np.ptp(bounds, axis=0).max()))
        self.meshes: list[viser.MeshHandle] = []
        self._cloth_meshes: list[viser.MeshHandle | None] = []
        self._cloth_geometry: list[
            tuple[np.ndarray, np.ndarray, np.ndarray] | None
        ] = []
        self._particle_views: list[dict[str, viser.PointCloudHandle]] = []
        self._models = [w.model for w in simulation.worlds]
        for i, w in enumerate(simulation.worlds):
            clouds: dict[str, viser.PointCloudHandle] = {}
            samples: list[tuple[str, gpu.Tensor, float, tuple[int, int, int]]] = []
            if w.flow is not None:
                samples.append(
                    (
                        "flow",
                        w.flow.render,
                        w.flow.settings.particle_spacing,
                        (60, 145, 242),
                    )
                )
            if w.mpm is not None:
                samples.append(("mpm", w.mpm.x, w.mpm.settings.spacing, (204, 153, 99)))
            for kind, points, h, color in samples:
                with allow_host_comm(
                    reason="Export accepted poses and samples to the interactive viewer"
                ):
                    clouds[kind] = self.server.scene.add_point_cloud(
                        f"/{kind}{i}",
                        points.numpy(expected=np.float32) / self.units_per_meter,
                        color,
                        point_size=h / self.units_per_meter,
                        position=self.offsets[i],
                    )
            self._particle_views.append(clouds)
            faces = gpu.host_array(w.model.surface_triangles, np.int32)
            soft_count = w.model.soft_vertex_count
            cloth_mesh = None
            cloth_geometry = None
            if visual_meshes and soft_count:
                is_cloth = (faces < soft_count).all(axis=1)
                cloth_faces = faces[is_cloth]
                cloth_vertices = positions[i][:soft_count]
                display_faces = cloth_faces
                if cloth_visual_detail:
                    refined, edges = _cloth_tessellation(cloth_faces, soft_count)
                    cloth_geometry = cloth_faces, refined, edges
                    display_faces = refined
                    cloth_vertices = np.concatenate(
                        (cloth_vertices, cloth_vertices[edges].mean(axis=1))
                    )
                cloth_mesh = self.server.scene.add_mesh_simple(
                    f"/cloth{i}",
                    cloth_vertices,
                    display_faces,
                    color=(60, 139, 153),
                    side="double",
                    position=self.offsets[i],
                )
                self._bind_pointer_drag(cloth_mesh, i, soft_only=True)
                faces = faces[~is_cloth]
            self._cloth_meshes.append(cloth_mesh)
            self._cloth_geometry.append(cloth_geometry)
            self.meshes.append(
                self.server.scene.add_mesh_simple(
                    f"/world{i}",
                    positions[i],
                    faces,
                    color=(80, 170, 230),
                    side="double",
                    position=self.offsets[i],
                )
            )
        self._drag_body_mass = [_drag_masses(w.model) for w in simulation.worlds]
        self._vertex_bodies: list[np.ndarray] = []
        for i, (mesh, world) in enumerate(
            zip(self.meshes, simulation.worlds, strict=True)
        ):
            body_ids = world.model.data.vertex_body
            self._vertex_bodies.append(
                np.full(world.n, -1, dtype=np.int32)
                if body_ids is None
                else gpu.host_array(body_ids, np.int32)
            )
            if world.n and len(world.model.surface_triangles):
                self._bind_pointer_drag(mesh, i)
        self._visuals: list[list[tuple[int, viser.MeshHandle]]] = [
            [] for _ in simulation.worlds
        ]
        for i, handles in enumerate(self._visuals):
            for k, (body, vertices, faces, color) in enumerate(visual_meshes):
                mesh = self.server.scene.add_mesh_simple(
                    f"/visual{i}/mesh{k}", vertices, faces, color=color, side="double"
                )
                self._bind_pointer_drag(mesh, i, body)
                handles.append((body, mesh))
        mode = (
            "Realtime simulation (async GPU)" if asynchronous else "Realtime simulation"
        )
        self.server.gui.add_markdown(f"**Mode · {mode}**")
        self.status = self.server.gui.add_markdown("**Paused**　0.00 s")
        self.fps_display = self.server.gui.add_markdown("**Simulation FPS**　—")
        axis: uplot.Axis = {
            "font": "11px Arial",
            "stroke": "#7b8983",
            "grid": {"stroke": "#7b898328", "width": 1},
            "ticks": {"show": False},
        }
        self.fps_plot = self.server.gui.add_uplot(
            data=(np.array([-12.0, 0.0]), np.zeros(2)),
            series=(
                {},
                {
                    "label": "FPS",
                    "stroke": "#39ad78",
                    "width": 2,
                    "fill": "#39ad781e",
                    "points": {"show": False},
                },
            ),
            height=78,
            legend={"show": True, "live": True},
            cursor={"y": False, "drag": {"setScale": False, "x": False, "y": False}},
            scales={"x": {"time": False, "range": (-12, 0)}, "y": {"range": (0, None)}},
            axes=({"show": False}, {**axis, "size": 28, "space": 24}),
            padding=(8, 8, 4, 0),
        )
        self.run = self.server.gui.add_button("Run")
        self.run.on_click(lambda e: self.commands.put(self._toggle_running))
        self.server.gui.add_button("Single step").on_click(
            lambda e: self.commands.put(self.step_once)
        )
        self.server.gui.add_button("Reset").on_click(
            lambda e: self.commands.put(self.reset)
        )
        self._record_button = self.server.gui.add_button("Record video")
        self._record_button.on_click(
            lambda e: (
                self.commands.put(partial(self._toggle_recording, e.client_id))
                if e.client_id is not None
                else None
            )
        )
        self.world_input = self.server.gui.add_dropdown(
            "World",
            [str(i) for i in range(len(simulation.worlds))],
            visible=simulation.num_envs > 1,
        )
        self.world_input.on_update(
            lambda e: (
                self.commands.put(partial(self.select_world, int(e.target.value)))
                if e.client is not None
                else None
            )
        )
        self.show_all = self.server.gui.add_checkbox(
            "Show all worlds", True, visible=simulation.num_envs > 1
        )
        self.show_all.on_update(
            lambda e: (
                self.commands.put(self._update_world_visibility)
                if e.client is not None
                else None
            )
        )
        with self.server.gui.add_folder("Display"):
            (
                self.mesh_mode,
                self.wireframe_input,
                self.contacts_input,
                self.forces_input,
            ) = display_controls(self.server.gui, visual=bool(visual_meshes))
            for control in (self.mesh_mode, self.wireframe_input):
                control.on_update(
                    lambda e: (
                        self.commands.put(self._update_world_visibility)
                        if e.client is not None
                        else None
                    )
                )
            if not kinematic_cloth_drag or any(
                mass.any() or world.model.mpm is not None
                for mass, world in zip(
                    self._drag_body_mass, simulation.worlds, strict=True
                )
            ):
                self.server.gui.add_slider(
                    "Drag strength",
                    0.0,
                    drag_strength_limit,
                    min(1.0, drag_strength_limit / 20),
                    drag_strength,
                ).on_update(
                    lambda e: self.commands.put(
                        partial(self.set_gain, float(e.target.value))
                    )
                )
        if iteration_controls:
            with self.server.gui.add_folder("Solver"):
                active = "CCD" if simulation.using_ccd else "DAT"
                self.method_input = self.server.gui.add_dropdown(
                    "Truncation", ("DAT", "CCD"), initial_value=active
                )
                self.outer_input = self.server.gui.add_number(
                    "Outer iterations", simulation.sweeps, min=1, max=50, step=1
                )
                self.inner_input = self.server.gui.add_number(
                    "PCG iterations",
                    simulation.solver_options.inner,
                    min=1,
                    max=200,
                    step=1,
                )
                self.server.gui.add_button("Apply solver settings").on_click(
                    lambda e: self.commands.put(self._apply_iteration_budget)
                )
                self.solver_status = self.server.gui.add_markdown(
                    f"Active · {active} · {simulation.sweeps} outer / {simulation.solver_options.inner} PCG"
                )
        self.force_gain = drag_strength
        self.contact_points, self.contact_forces = contact_overlays(self.server.scene)
        self._update_world_visibility()
        self._publish_visuals()

        self.server.initial_camera.position = center + distance * np.array(
            [1.1, -1.5, 1.0]
        )
        self.server.initial_camera.look_at = center

    @property
    def url(self) -> str:
        """Local address for opening Viser in a browser."""
        return f"http://127.0.0.1:{self.server.get_port()}"

    @property
    def fps(self) -> float:
        """Simulation steps per second from the most recent completed step."""
        if self._async:
            return 1 / self._async_seconds if self._async_seconds else 0.0
        return self.sim.fps

    def close(self):
        """Stop the local HTTP and WebSocket server."""
        if not self._closed:
            if self._event is not None:
                if self._pending:
                    with allow_host_comm(
                        reason="Wait for the viewer stream before releasing frame buffers"
                    ):
                        self._stream.synchronize()
                self._restore_drag()
                gpu.cuda_call(cudart.cudaEventDestroy, self._event)
            self._release_drag_pin()
            if self._recording is not None:
                self._recording.stop.set()
            self.server.stop()
            self._closed = True
        if self.sim.viewer is self:
            self.sim.viewer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc: object):
        self.close()

    def set_running(self, running: bool):
        self.paused = not running
        self.run.label = "Pause" if running else "Run"

    def _toggle_running(self):
        self.set_running(self.paused)

    def step_once(self):
        self.single = True

    def _toggle_recording(self, client_id: int):
        client = self.server.get_clients().get(client_id)
        if client is None:
            return
        if self._recording is None:

            def done(video: bytes | None, error: str | None):
                self.commands.put(
                    partial(self._finish_recording, client_id, video, error)
                )

            try:
                self._recording = ViewerVideo(client, done)
            except RuntimeError as error:
                client.add_notification(
                    "Recording unavailable", str(error), color="red"
                )
                return
            self._recording_client = client_id
            self._record_button.label = "Stop and download"
            self._record_button.color = "red"
            self._recording.thread.start()
        elif self._recording_client == client_id:
            self._recording.stop.set()
            self._record_button.label = "Encoding MP4…"
            self._record_button.disabled = True

    def _finish_recording(self, client_id: int, video: bytes | None, error: str | None):
        self._recording = None
        self._recording_client = None
        self._record_button.label = "Record video"
        self._record_button.color = None
        self._record_button.disabled = False
        client = self.server.get_clients().get(client_id)
        if client is not None:
            if video:
                filename = time.strftime("enjade-video-%Y%m%d-%H%M%S.mp4")
                client.send_file_download(filename, video, save_immediately=True)
            else:
                client.add_notification(
                    "No video saved",
                    error or "The recording ended before the first frame.",
                    color="red",
                )

    def _release_client(self, client_id: int):
        self._release_client_drag(client_id)
        if self._recording_client == client_id and self._recording is not None:
            self._recording.stop.set()

    def reset(self):
        if self._pending:
            self.commands.put(self.reset)
            return
        self.single = False
        self.set_drag(False)
        use_ccd = self.sim.using_ccd
        self.sim.reset()
        self._step_ms = 0.0
        self._error_message = None
        self.status.content = (
            "**Paused**　0.00 s" if self.paused else "**Running**　0.00 s"
        )
        self.fps_display.content = "**Simulation FPS**　—"
        self._fps_history.clear()
        self._last_plot_time = 0.0
        self._next_plot = 0.0
        self.fps_plot.data = (np.array([-12.0, 0.0]), np.zeros(2))
        if self._async:
            self._device_run = self.sim.capture_run()
            self._device_run.set_global_ccd(use_ccd)
            self._async_seconds = 0.0
            self._next_frame = 0.0
        elif self.graph:
            self.sim.enable_graph()
        self._drag_client = None
        self.set_drag(False)
        self._publish()

    def select_world(self, world: int):
        if not 0 <= world < len(self.sim.worlds):
            raise IndexError("Invalid viewer world")
        if world != self.selected_world:
            self.set_drag(False)
        self.selected_world = world
        self.world_input.value = str(world)
        self._update_world_visibility()

    def _update_world_visibility(self):
        mode = self.mesh_mode.value
        for i, mesh in enumerate(self.meshes):
            shown = self.show_all.value or i == self.selected_world
            for cloud in self._particle_views[i].values():
                cloud.visible = shown
            mesh.visible = (
                shown and bool(self.sim.worlds[i].n) and mode in ("Collision", "Both")
            )
            mesh.opacity = 0.32 if mode == "Both" else 1.0
            mesh.wireframe = self.wireframe_input.value
            cloth = self._cloth_meshes[i]
            if cloth is not None:
                cloth.visible = shown
                cloth.wireframe = self.wireframe_input.value
                geometry = self._cloth_geometry[i]
                if geometry is not None:
                    self._publish_cloth(
                        i, cloth.vertices[: self.sim.worlds[i].model.soft_vertex_count]
                    )
            for _, visual in self._visuals[i]:
                visual.visible = shown and mode in ("Visual", "Both")
                visual.wireframe = self.wireframe_input.value
        self._last_publish = 0.0

    def _bind_pointer_drag(
        self,
        mesh: viser.MeshHandle,
        world: int,
        body: int | None = None,
        *,
        soft_only: bool = False,
    ):
        @mesh.on_drag
        async def drag(event: viser.SceneNodeDragEvent[viser.MeshHandle]):
            self.commands.put(
                partial(
                    self._pointer_drag,
                    world,
                    body,
                    event.client_id,
                    event.phase,
                    event.start_position,
                    event.end_position,
                    soft_only=soft_only,
                )
            )

    @staticmethod
    def _body_transform(world: World[gpu.Tensor], body: int):
        with allow_host_comm(
            reason="Export accepted poses and samples to the interactive viewer"
        ):
            pose = world.body_pose[body].numpy(expected=np.float32)
        if world.body_dofs == 12:
            matrix = pose[3:].reshape(3, 3).T
        else:
            from enjade.core.layout.body_model import rotation

            matrix = rotation(pose[3:])
        return pose[:3], matrix

    def _pointer_drag(
        self,
        index: int,
        body: int | None,
        client: int,
        phase: str,
        start: tuple[float, float, float],
        end: tuple[float, float, float],
        *,
        soft_only: bool = False,
    ):
        if phase == "start":
            if self._drag_client is not None:
                return
            self.select_world(index)
            world = self.sim.worlds[index]
            point = (np.asarray(start) - self.offsets[index]) * self.units_per_meter
            if body is None:
                first = 0
                if soft_only:
                    cloth = self._cloth_meshes[index]
                    assert cloth is not None
                    vertices = cloth.vertices[: world.model.soft_vertex_count]
                else:
                    vertices = self.meshes[index].vertices
                    if self._cloth_meshes[index] is not None:
                        first = world.model.soft_vertex_count
                        vertices = vertices[first:]
                distance = vertices - point / self.units_per_meter
                vertex = first + int(
                    np.argmin(np.einsum("ij,ij->i", distance, distance))
                )
                self.select_vertex(vertex)
                body = int(self._vertex_bodies[index][vertex])
                if body < 0:
                    body = None
            self.selected_body = body
            if body is not None:
                translation, matrix = self._body_transform(world, body)
                self._drag_local = np.linalg.lstsq(
                    matrix, point - translation, rcond=None
                )[0]
            self.set_drag(True)
            if self.drag:
                self._drag_client = client
                if self._drag_pin is not None:
                    self._pointer_offset = self.drag_target - point
                self._set_pointer_target(np.asarray(end))
        elif phase == "end":
            self._release_client_drag(client)
        elif client == self._drag_client:
            self._set_pointer_target(np.asarray(end))

    def _set_pointer_target(self, target: np.ndarray):
        self.set_target(target)
        if self._pointer_offset is not None:
            self.drag_target += self._pointer_offset

    def _release_client_drag(self, client: int):
        if client == self._drag_client:
            self.set_drag(False)

    def _drag_position(self, world: World[gpu.Tensor]):
        if self.selected_body is not None:
            translation, matrix = self._body_transform(world, self.selected_body)
            return (
                translation
                if self._drag_local is None
                else translation + matrix @ self._drag_local
            )
        with allow_host_comm(
            reason="Export accepted poses and samples to the interactive viewer"
        ):
            return world.position_data[self.selected_vertex].numpy(expected=np.float32)

    def select_vertex(self, vertex: int):
        world = self.sim.worlds[self.selected_world]
        self.selected_vertex = max(0, min(vertex, world.n - 1))
        self.selected_body = None
        self._drag_local = None
        self.set_drag(self.drag)

    def set_drag(self, enabled: bool):
        if self._pending:
            self.commands.put(partial(self.set_drag, enabled))
            return
        self._release_drag_pin()
        self._pointer_offset = None
        if self._async:
            self._restore_drag()
            self._drag_sample = None
            self._next_drag_update = 0.0
        world = self.sim.worlds[self.selected_world]
        if enabled and self.selected_body is not None:
            enabled = world.model.bodies[self.selected_body].mode == "dynamic"
        elif enabled:
            flags = world.model.data.particle_flags
            enabled = self.selected_vertex < len(flags) and bool(
                int(flags[self.selected_vertex]) & 1
            )
        self.drag = enabled
        self._cloth_drag_weights = None
        if enabled:
            self.drag_target = self._drag_position(world).copy()
        if (
            enabled
            and self.selected_body is None
            and self._kinematic_cloth_drag
            and world.model.mpm is None
            and self.selected_vertex < world.model.soft_vertex_count
        ):
            vertex = self.selected_vertex
            faces = gpu.host_array(world.model.surface_triangles, np.uint32)
            neighbors = np.unique(faces[(faces == vertex).any(axis=1)]).astype(np.intp)
            neighbors = neighbors[neighbors != vertex]
            rest = gpu.host_array(world.model.rest, np.float32)
            edge_lengths = _row_norm(rest[neighbors] - rest[vertex], axis=1)
            positive = edge_lengths[edge_lengths > 0]
            self._pin_step_limit = (
                0.2 * positive.min() if len(positive) else 0.001 * self.units_per_meter
            )
            flag = world.integers[world.header[Field.particle_flags] + vertex]
            with allow_host_comm(
                reason="Export accepted poses and samples to the interactive viewer"
            ):
                original = flag.numpy()
            target = world.target[vertex]
            with allow_host_comm(
                reason="Export accepted poses and samples to the interactive viewer"
            ):
                self._drag_pin = (
                    flag,
                    original,
                    target,
                    target.numpy(expected=np.float32),
                )
            target.copy_(self.drag_target)
            self._applied_pin_target = self.drag_target.copy()
            flag.copy_(np.asarray(int(original) & ~1, dtype=np.int32))
        elif enabled and self.selected_body is None and self._cloth_drag_radius > 0:
            count = world.model.soft_vertex_count
            rest = gpu.host_array(world.model.rest[:count], np.float32)
            distance = _row_norm(rest - rest[self.selected_vertex], axis=1)
            radius = self._cloth_drag_radius * self.units_per_meter
            weights = np.maximum(1 - distance / radius, 0)
            weights *= (
                gpu.host_array(world.model.data.particle_flags[:count], np.int32) & 1
            )
            self._cloth_drag_weights = (weights / weights.sum())[:, None]
        if not enabled:
            self._drag_client = None
            self._drag_local = None

    def _release_drag_pin(self):
        if self._drag_pin is not None:
            flag, original, target, previous_target = self._drag_pin
            target.copy_(previous_target)
            flag.copy_(original)
            self._drag_pin = None
            self._applied_pin_target = None

    def _apply_iteration_budget(self):
        if self._pending:
            self.commands.put(self._apply_iteration_budget)
            return
        method = self.method_input.value
        outer = int(self.outer_input.value)
        inner = int(self.inner_input.value)
        try:
            self._device_run.set_global_ccd(method == "CCD")
            self._device_run.set_iteration_budget(outer=outer, inner=inner)
        except (RuntimeError, ValueError, OSError) as error:
            self.solver_status.content = str(error)
            return
        self.solver_status.content = f"Active · {method} · {outer} outer / {inner} PCG"

    def set_gain(self, gain: float):
        self.force_gain = gain

    def set_target(self, target: np.ndarray):
        self.drag_target = (
            target - self.offsets[self.selected_world]
        ) * self.units_per_meter

    def _apply_drag(self):
        if not self.drag:
            return
        if self._drag_pin is not None:
            world = self.sim.worlds[self.selected_world]
            with allow_host_comm(
                reason="Export accepted poses and samples to the interactive viewer"
            ):
                accepted = world.position_data[self.selected_vertex].numpy(
                    expected=np.float32
                )
            delta = self.drag_target - accepted
            distance = np.linalg.norm(delta)
            # Contact acceptance can shorten the previous target. Bound this
            # step from the committed position so rejected motion cannot build up.
            target = np.asarray(
                self.drag_target
                if distance <= self._pin_step_limit
                else accepted + delta * (self._pin_step_limit / distance),
                dtype=np.float32,
            )
            if self._applied_pin_target is None or not np.array_equal(
                target, self._applied_pin_target
            ):
                self._applied_pin_target = target
                self._drag_pin[2].copy_(self._applied_pin_target)
            return
        # Keep the force resident across asynchronous submittals. Sample the
        # grab point at interaction rate rather than reading it on every step.
        if self._async:
            now = time.perf_counter()
            if now < self._next_drag_update:
                return
            self._next_drag_update = now + 1 / 30
        world = self.sim.worlds[self.selected_world]
        position = self._drag_position(world)
        offset = self.drag_target - position
        if self.selected_body is None:
            if self._cloth_drag_weights is None:
                force = world.force[self.selected_vertex]
                drag_force = self.force_gain * offset
            else:
                force = world.force[: world.model.soft_vertex_count]
                pull = self.force_gain * offset
                magnitude = np.linalg.norm(pull)
                limit = self._cloth_drag_force_limit * self.units_per_meter
                drag_force = self._cloth_drag_weights * (
                    pull * min(1.0, limit / max(magnitude, 1e-12))
                )
        else:
            body = self.selected_body
            force = world.body_force[body]
            if self._async:
                velocity = np.zeros(3)
                if self._drag_sample is not None:
                    time_prev, position_prev = self._drag_sample
                    dt = self.sim.time - time_prev
                    if dt > 0:
                        velocity = (position - position_prev) / dt
                self._drag_sample = self.sim.time, position
            else:
                with allow_host_comm(
                    reason="Export accepted poses and samples to the interactive viewer"
                ):
                    velocity = world.body_velocity[body, :3].numpy(expected=np.float32)
            acceleration = (
                self.force_gain * offset - 1.4 * np.sqrt(self.force_gain) * velocity
            )
            acceleration_limit = 60 * self.units_per_meter
            magnitude = np.linalg.norm(acceleration)
            if magnitude > acceleration_limit:
                acceleration *= acceleration_limit / magnitude
            drag_force = self._drag_body_mass[self.selected_world][body] * acceleration
        if self._applied_drag is None:
            with allow_host_comm(
                reason="Export accepted poses and samples to the interactive viewer"
            ):
                self._applied_drag = force, force.numpy(expected=np.float32)
        target, original = self._applied_drag
        target.copy_((original + drag_force).astype(np.float32))

    def _restore_drag(self):
        if self._applied_drag is not None:
            force, original = self._applied_drag
            force.copy_(original)
            self._applied_drag = None

    def _step(self):
        self._apply_drag()
        try:
            return self.sim.step()["complete_seconds"]
        finally:
            self._restore_drag()

    def _launch_step(self):
        self._async_start = time.perf_counter()
        self._waiting_for_gpu = False
        self._next_frame = self._async_start + self.sim.dt
        self._apply_drag()
        try:
            with gpu.stream(self._stream):
                assert self._event is not None
                self._device_run.launch(1)
                gpu.cuda_call(
                    cudart.cudaEventRecord, self._event, self._stream.cuda_stream
                )
        except Exception:
            self._restore_drag()
            raise
        self._pending = True

    def _complete_step(self):
        assert self._event is not None
        (status,) = cudart.cudaEventQuery(self._event)
        if status == cudart.cudaError_t.cudaErrorNotReady:
            if (
                not self._waiting_for_gpu
                and time.perf_counter() - self._async_start >= 0.25
            ):
                self.status.content = f"**Waiting for GPU step**　{self.sim.time:.2f} s"
                self._waiting_for_gpu = True
            return False
        gpu.cuda_call(lambda: (status,))
        self._pending = False
        result = self._device_run.result()
        if result["error"]:
            if "worlds" in result:
                details = ", ".join(
                    f"world {i} at frame {clock['failed_frame']}"
                    for i, clock in enumerate(result["worlds"])
                    if clock["error"]
                )
            else:
                details = f"frame {result['failed_frame']}"
            raise RuntimeError(f"Device error {result['error']} at {details}")
        self._async_seconds = time.perf_counter() - self._async_start
        self._show_step_time(self._async_seconds)
        return True

    def _pause_after_error(self, error: Exception):
        self.set_running(False)
        self.single = False
        self.set_drag(False)
        self._error_message = f"**Simulation paused**　{error}. Reset to continue."
        self.status.content = self._error_message

    def _show_step_time(self, seconds: float):
        self._step_ms = seconds * 1000

    def update(self, publish: bool = True):
        if self._pending:
            try:
                if not self._complete_step():
                    return
            except RuntimeError as error:
                self._pause_after_error(error)
        while True:
            try:
                command = self.commands.get_nowait()
            except Empty:
                break
            command()
        if publish and self._async:
            self._publish()
        if self.single or (not self.paused and time.perf_counter() >= self._next_frame):
            self.single = False
            self._stepping = True
            try:
                if self._async:
                    self._launch_step()
                else:
                    self._show_step_time(self._step())
                    if publish:
                        self._publish()
            except (RuntimeError, FloatingPointError) as error:
                self._pause_after_error(error)
            finally:
                self._stepping = False
        elif publish and not self._async:
            self._publish()

    def _publish_cloth(self, index: int, vertices: np.ndarray):
        cloth = self._cloth_meshes[index]
        assert cloth is not None
        geometry = self._cloth_geometry[index]
        if geometry is None:
            cloth.vertices = vertices
            return
        faces, refined, edges = geometry
        with self.server.atomic():
            if self.mesh_mode.value == "Visual" and not self.wireframe_input.value:
                cloth.vertices = np.concatenate(
                    (vertices, vertices[edges].mean(axis=1))
                )
                cloth.faces = refined
            else:
                cloth.faces = faces
                cloth.vertices = vertices

    def _publish_visuals(self):
        for i, handles in enumerate(self._visuals):
            if not handles or not handles[0][1].visible:
                continue
            with allow_host_comm(
                reason="Export accepted poses and samples to the interactive viewer"
            ):
                poses = self.sim.worlds[i].body_pose.numpy(expected=np.float32)
            if poses.shape[1] == 12:
                matrices = poses[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)
                u, _, vh = np.linalg.svd(matrices)
                u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
                quaternions = transforms.SO3.from_matrix(u @ vh).wxyz
            else:
                quaternions = poses[:, 3:]
            for body, handle in handles:
                handle.position = (
                    poses[body, :3] / self.units_per_meter + self.offsets[i]
                )
                handle.wxyz = quaternions[body]

    def _publish_contacts(self, now: float, positions: np.ndarray | None):
        was_visible = self.contact_points.visible, self.contact_forces.visible
        self.contact_points.visible = self.contacts_input.value
        self.contact_forces.visible = self.forces_input.value
        visible = self.contact_points.visible, self.contact_forces.visible
        if not any(visible):
            return
        if self.drag and visible == was_visible and now < self._next_contact_publish:
            return
        self._next_contact_publish = now + 0.1
        index = self.selected_world
        world = self.sim.worlds[index]
        if not world.n:
            return
        analytic = world.model.analytic_collision
        contacts = world.contact_snapshot(forces_only=not analytic)
        ids = contacts["ids"].astype(np.intp, copy=False)
        # Positive weights locate the point on the side receiving the force.
        weights = np.where(ids >= 0, np.maximum(contacts["weights"], 0), 0)
        total = weights.sum(axis=1)
        valid = total > 0
        if analytic:
            points = contacts["position"][valid] / self.units_per_meter
        else:
            vertices = (
                world.positions() / self.units_per_meter
                if positions is None
                else positions
            )
            points = np.einsum(
                "ij,ijk->ik", weights[valid], vertices[ids[valid].clip(min=0)]
            )
            points /= total[valid, None]
        points += self.offsets[index]
        if self.contact_points.visible:
            self.contact_points.points = points
        if self.contact_forces.visible:
            forces = contacts["lam"][valid] / self.units_per_meter
            self.contact_forces.points = force_segments(points, forces)

    def _publish(self):
        now = time.perf_counter()
        self._last_publish = now
        if now >= self._next_plot:
            self._next_plot = now + 0.1
            if self.sim.time != self._last_plot_time:
                self._last_plot_time = self.sim.time
                self._fps_history.append((now, self.fps))
                times, fps = np.array(self._fps_history).T
                self.fps_plot.data = (times - now, fps)
                self.fps_display.content = f"**Simulation FPS**　{self.fps:.0f}"
            state = "Paused" if self.paused else "Running"
            drag = "　· Dragging" if self.drag else ""
            self.status.content = self._error_message or (
                f"**{state}**　{self.sim.time:.2f} s　·　{self._step_ms:.1f} ms{drag}"
            )
        selected_positions = None
        for index, (mesh, cloth, world) in enumerate(
            zip(self.meshes, self._cloth_meshes, self.sim.worlds, strict=True)
        ):
            if self._models[index] is not world.model:
                faces = gpu.host_array(world.model.surface_triangles, np.uint32)
                if cloth is not None:
                    soft = (faces < world.model.soft_vertex_count).all(axis=1)
                    cloth.faces = faces[soft]
                    self._cloth_geometry[index] = None
                    faces = faces[~soft]
                mesh.faces = faces
                self._models[index] = world.model
                ids = world.model.data.vertex_body
                self._vertex_bodies[index] = (
                    gpu.host_array(ids, np.int32)
                    if ids is not None
                    else np.full(world.n, -1, np.int32)
                )
            for kind, cloud in self._particle_views[index].items():
                if cloud.visible:
                    if kind == "flow":
                        assert world.flow is not None
                        points = world.flow.render
                    else:
                        assert world.mpm is not None
                        points = world.mpm.x
                    with allow_host_comm(
                        reason="Export accepted poses and samples to the interactive viewer"
                    ):
                        cloud.points = (
                            points.numpy(expected=np.float32) / self.units_per_meter
                        )
            if mesh.visible or (cloth is not None and cloth.visible):
                positions = world.positions() / self.units_per_meter
                if index == self.selected_world:
                    selected_positions = positions
                if mesh.visible:
                    mesh.vertices = positions.astype(np.float32, copy=False)
                if cloth is not None and cloth.visible:
                    self._publish_cloth(
                        index, positions[: world.model.soft_vertex_count]
                    )
        self._publish_visuals()
        self._publish_contacts(now, selected_positions)

    def publish_if_due(self):
        if self._stepping:
            return
        now = time.perf_counter()
        if now - self._last_publish >= 1 / 30:
            self._publish()

    def serve(self) -> None:
        """Run the display loop until the viewer is interrupted."""
        print(f"Viser: {self.url}", flush=True)
        try:
            while True:
                start = time.perf_counter()
                # A pending GPU step can defer publication. Keep it due until
                # update can actually send the completed frame.
                self.update(publish=start - self._last_publish >= 1 / 30)
                if self._async:
                    interval = 0.001 if self._pending or not self.paused else 1 / 60
                else:
                    interval = 1 / 60 if self.paused else self.sim.dt
                time.sleep(max(0, interval - (time.perf_counter() - start)))
        except KeyboardInterrupt:
            pass
        finally:
            self.close()


def serve(view: Viewer) -> None:
    view.serve()
