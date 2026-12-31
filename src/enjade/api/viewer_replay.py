"""Viser playback for saved rigid and deformable surfaces."""

import json
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from queue import SimpleQueue
from typing import Protocol

import numpy as np
import viser

from enjade.api.viewer_controls import (
    VisualMeshes,
    contact_overlays,
    display_controls,
    force_segments,
)


class _SurfaceTree(Protocol):
    def query_ball_point(
        self, centers: np.ndarray, radii: np.ndarray, /
    ) -> np.ndarray: ...


class _Triangles(Protocol):
    def closest_point(
        self, triangles: np.ndarray, points: np.ndarray, /
    ) -> np.ndarray: ...


def _near_surface(vertices: np.ndarray, triangles: np.ndarray, radius: float):
    """Find vertices within radius of a triangle, including its edges."""
    from scipy.spatial import cKDTree
    from trimesh import triangles as geometry

    return _near_faces(vertices, triangles, radius, cKDTree(vertices), geometry)


def _near_faces(
    vertices: np.ndarray,
    triangles: np.ndarray,
    radius: float,
    tree: _SurfaceTree,
    geometry: _Triangles,
):
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    groups = tree.query_ball_point(centers, radii + radius)
    ids = np.concatenate(groups).astype(np.intp)
    if not len(ids):
        return ids
    faces = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    samples = vertices[ids]
    nearest = geometry.closest_point(triangles[faces], samples)
    return np.unique(ids[np.linalg.norm(nearest - samples, axis=1) <= radius])


def _contact_frames(
    recording: Path, q: np.ndarray, faces: np.ndarray, rigid_faces: np.ndarray, n: int
):
    """Use saved force rows when available. Geometry alone cannot recover force."""
    path = recording / "contacts.npz"
    if not path.exists():
        path = recording / "finger-contacts.npz"
    if path.exists():
        with np.load(path) as data:
            rows = {
                key: data[key]
                for key in data.files
                if key.endswith(("_ids", "_weights", "_lam"))
            }

        def recorded(i: int):
            prefix = f"frame_{i}_"
            if prefix + "ids" not in rows:
                return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
            ids, weights, forces = (
                rows[prefix + name] for name in ("ids", "weights", "lam")
            )
            weights = np.where(ids >= 0, np.maximum(weights, 0), 0)
            total = weights.sum(1)
            valid = (total > 0) & np.any(forces != 0, axis=1)
            points = np.einsum(
                "ij,ijk->ik", weights[valid], q[i, ids[valid].clip(min=0)]
            )
            return points / total[valid, None], forces[valid]

        return recorded, True

    with np.load(recording / "model.npz") as model:
        radius = json.loads(str(model["metadata"]))["contact"]["radius"]
        thickness = model["collision_thickness"]
        planes = model["planes"]
    soft = np.unique(faces)
    rigid = n + np.unique(rigid_faces)
    gap = radius + thickness[soft].max() + thickness[rigid].max()

    @lru_cache(maxsize=256)
    def proximity(i: int):
        x = q[i]
        near = [
            soft[_near_surface(x[soft], x[rigid_faces + n], gap)],
            rigid[_near_surface(x[rigid], x[faces], gap)],
        ]
        for plane in planes:
            near.append(
                soft[x[soft] @ plane[:3] - plane[3] <= thickness[soft] + radius]
            )
        return x[np.unique(np.concatenate(near))], None

    return proximity, False


def serve_recording(
    port: int,
    title: str,
    q: np.ndarray,
    pose: np.ndarray,
    rotations: np.ndarray,
    dt: float,
    n: int,
    faces: np.ndarray,
    rigid_faces: np.ndarray,
    visuals: VisualMeshes,
    *,
    recording: Path,
    eye: tuple[float, float, float],
    center: tuple[float, float, float],
    cell: float,
    phase: Callable[[int], str],
    initial_speed: str = "1×",
):
    last = len(q) - 1
    server = viser.ViserServer(
        host="127.0.0.1", port=port, label=f"EnJade · {title} replay"
    )
    scene, gui = server.scene, server.gui
    scene.set_up_direction("+z")
    scene.add_grid("/ground", width=2, height=2, cell_size=cell, section_size=5 * cell)
    server.initial_camera.position = eye
    server.initial_camera.look_at = center
    cloth = scene.add_mesh_simple(
        "/cloth", q[0, :n], faces, color=(46, 137, 180), side="double"
    )
    collision = scene.add_mesh_simple(
        "/collision",
        q[0, n:],
        rigid_faces,
        side="double",
        color=(235, 169, 61),
        visible=False,
    )
    visuals_handles: list[viser.MeshHandle] = []
    links = [
        scene.add_frame(f"/robot/{j}", show_axes=False) for j in range(pose.shape[1])
    ]
    for k, (j, vertices, triangles, color) in enumerate(visuals):
        visuals_handles.append(
            scene.add_mesh_simple(
                f"/robot/{j}/mesh{k}", vertices, triangles, color=color, side="double"
            )
        )

    gui.add_markdown(f"**{title} · Replay**　{last} steps · {last * dt:.2f} s")
    contact_frame, has_forces = _contact_frames(recording, q, faces, rigid_faces, n)
    dots, arrows = contact_overlays(scene, point_size=cell * 0.16)
    commands = SimpleQueue[int | str]()
    run = gui.add_button("Pause")
    run.on_click(lambda e: commands.put("toggle"))
    gui.add_button("Single step").on_click(lambda e: commands.put("step"))
    gui.add_button("Reset").on_click(lambda e: commands.put("reset"))
    loop = gui.add_checkbox("Loop", initial_value=True)
    speed = gui.add_dropdown(
        "Speed", ("0.1×", "0.25×", "0.5×", "1×", "2×"), initial_value=initial_speed
    )
    frame = gui.add_slider("Frame", min=0, max=last, step=1, initial_value=0)
    status = gui.add_markdown("")
    with gui.add_folder("Display"):
        mode, wire, contacts, forces = display_controls(gui, recorded_forces=has_forces)

    @frame.on_update
    def scrub(event: viser.GuiEvent[viser.GuiSliderHandle[int]]):
        if event.client_id is not None:
            commands.put(int(event.target.value))

    cursor, previous = 0.0, time.monotonic()
    playing = True
    shown = None
    print(f"Replay http://127.0.0.1:{server.get_port()}", flush=True)
    while True:
        now = time.monotonic()
        if playing and server.get_clients():
            cursor += (now - previous) * float(speed.value[:-1]) / dt
            if cursor > last:
                if loop.value:
                    cursor = 0.0
                else:
                    cursor = last
                    playing = False
        previous = now
        while not commands.empty():
            action = commands.get()
            if action == "toggle":
                playing = not playing
                if playing and cursor >= last:
                    cursor = 0
            elif action == "reset":
                cursor = 0
            else:
                playing = False
                cursor = (
                    min(last, round(cursor) + 1) if action == "step" else int(action)
                )
        i = round(cursor)
        display = (mode.value, wire.value, contacts.value, forces.value)
        state = (i, playing, display)
        if state != shown:
            overlay = contact_frame(i) if contacts.value or forces.value else None
            with server.atomic():
                run.label = "Pause" if playing else "Run"
                frame.value = i
                cloth.vertices = q[i, :n]
                if shown is None or display != shown[2]:
                    cloth.wireframe = collision.wireframe = wire.value
                    collision.visible = mode.value != "Visual"
                    collision.opacity = 0.32 if mode.value == "Both" else 1.0
                    for mesh in visuals_handles:
                        mesh.wireframe = wire.value
                    for node in links:
                        node.visible = mode.value != "Collision"
                    dots.visible = contacts.value
                    arrows.visible = forces.value
                if collision.visible:
                    collision.vertices = q[i, n:]
                if mode.value != "Collision":
                    for j, node in enumerate(links):
                        node.position = pose[i, j, :3]
                        node.wxyz = rotations[i, j]
                if overlay is not None:
                    points, vectors = overlay
                    if dots.visible:
                        dots.points = points
                    if arrows.visible and vectors is not None:
                        arrows.points = force_segments(points, vectors)
                status.content = f"**{i * dt:.2f} s**　·　{phase(i)}"
            shown = state
        time.sleep(1 / 60)
