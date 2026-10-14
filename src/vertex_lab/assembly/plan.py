"""Native assembly descriptors; numerical preparation is owned by the GPU."""

import ctypes

from vertex_lab.assembly.preparation import build_compact_static_plan, material_plan

__all__ = ["Assembly", "ContactIndex", "build_compact_static_plan", "material_plan"]

ptrs = [
    "elements",
    "offsets",
    "inc",
    "dest",
    "q",
    "prior0",
    "prior1",
    "F",
    "I",
    "coff",
    "cinc",
    "ids",
    "weights",
    "response",
    "data",
    "pose",
    "plane_state",
    "plane_active",
    "plane_depth",
    "plane_table",
    "body_mass",
    "body_mode",
    "body_plane",
    "joint_ids",
    "joint_jac",
    "joint_weight",
    "body_inverse",
    "coefficient_offsets",
    "coefficient_sources",
    "force_offsets",
    "force_sources",
    "element_blocks",
    "contact_inputs",
    "slot_rows",
    "body_ranges",
    "joint_offsets",
    "joint_entries",
    "body_partial",
    "joint_partial",
    "block_targets",
    "block_bounds",
    "block_offsets",
    "block_sources",
    "native_args",
    "resident_offsets",
    "resident_elements",
    "resident_inc",
    "contact_sources",
    "contact_ends",
]


ints = [
    "membrane_elements",
    "native_nf",
    "native_ni",
    "element_block_count",
    "joints",
    "soft",
    "cap",
    "body_offset",
    "mass_offset",
    "inertia_offset",
    "old_offset",
    "area_offset",
    "planes",
    "geometry_n",
]


class Assembly(ctypes.Structure):
    _fields_ = (
        [(x, ctypes.c_void_p) for x in ptrs]
        + [(x, ctypes.c_int) for x in ints]
        + [("dt", ctypes.c_float), ("length_scale", ctypes.c_float)]
    )


class ContactIndex(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "keys",
            "rows",
            "counts",
            "control",
            "seen",
            "plane_counts",
            "corner_counts",
            "free",
            "free_count",
            "previous",
            "rank",
            "cursor",
            "corner_work",
            "old_offsets",
            "bits",
            "degrees",
            "material_rows",
            "material_cols",
            "reserve",
            "arena",
        )
    ] + [(name, ctypes.c_int) for name in ("nodes", "words", "pool")]
