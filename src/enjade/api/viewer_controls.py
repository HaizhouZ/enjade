"""Viser controls shared by live simulation and recorded playback."""

from collections.abc import Sequence

import numpy as np
import viser

type VisualMeshes = Sequence[tuple[int, np.ndarray, np.ndarray, tuple[int, int, int]]]


def display_controls(
    gui: viser.GuiApi, *, visual: bool = True, recorded_forces: bool = True
):
    modes = ("Visual", "Collision", "Both") if visual else ("Collision",)
    mesh = gui.add_dropdown("Mesh", modes)
    wire = gui.add_checkbox("Wireframe", False)
    contacts = gui.add_checkbox("Contacts", False)
    forces = gui.add_checkbox(
        "Contact forces",
        False,
        disabled=not recorded_forces,
        hint=None if recorded_forces else "No contact forces in this recording.",
    )
    if not recorded_forces:
        gui.add_markdown(
            "Contacts show surface proximity. Contact forces were not recorded."
        )
    return mesh, wire, contacts, forces


def contact_overlays(scene: viser.SceneApi, *, point_size: float = 0.017):
    points = scene.add_point_cloud(
        "/contacts",
        np.empty((0, 3), np.float32),
        (255, 175, 56),
        point_size=point_size,
        point_shape="circle",
        visible=False,
    )
    forces = scene.add_line_segments(
        "/contact_forces",
        np.empty((0, 2, 3), np.float32),
        (255, 105, 71),
        thickness=2.2,
        thickness_units="screen",
        visible=False,
    )
    return points, forces


def force_segments(points: np.ndarray, forces: np.ndarray):
    """One metre per 1000 N, clipped for readability on impact."""
    lengths = np.linalg.norm(forces, axis=1)
    arrows = forces * (0.001 * np.minimum(1, 200 / np.maximum(lengths, 1)))[:, None]
    return np.stack((points, points + arrows), axis=1)
