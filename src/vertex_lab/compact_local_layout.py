"""Warp-constrained incidence layout, independent of scene/particle count."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionLayout:
    material_parts: int
    contact_parts: int
    serial_rounds: int
    material_lanes: int


def action_layout(steps, centers, worlds, contact_parts):
    """Shorten incidence chains without adding material execution warps.

    Keep center/world ownership and the existing grid. Split each vertex's
    ordered incidences across otherwise idle lanes of its owner warp, bounded
    by the padded incidence extent. Patches with two fully occupied material
    workers keep their original layout. Contact work uses the same warp lane
    budget; its full CSR is still consumed through a deterministic loop.
    """
    lanes_per_owner = max(2, 32 // (centers * worlds))
    needed = max(2, 1 << (max(1, steps) - 1).bit_length())
    workers = min(needed, lanes_per_owner)
    return ActionLayout(
        material_parts=workers,
        contact_parts=min(contact_parts, lanes_per_owner),
        serial_rounds=(steps + workers - 1) // workers,
        material_lanes=centers * worlds * workers,
    )


def world_lane_tile(worlds):
    """Select one of two shipped lane layouts; batch extents stay runtime data."""
    return 1 if worlds < 4 else 8


def material_world_lane_tile(worlds):
    """Contiguous one-world apply or the prebuilt strided eight-lane layout."""
    return 1 if worlds == 1 else 8
