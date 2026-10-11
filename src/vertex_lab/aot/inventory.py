"""Explicit build inventory. Entries contain operation/hardware choices only."""

from dataclasses import dataclass
from .dispatch import Program


@dataclass(frozen=True)
class Entry:
    name: str
    program: Program
    choices: tuple


def inventory():
    from vertex_lab.kernel_api import _programs

    result = []

    def add(name, operation, *args, **kwargs):
        program = _programs[operation]
        result.append(Entry(name, program, program.choices(*args, **kwargs)))

    def extra(name, module, factory, parameters=(), defaults=(), args=()):
        program = Program(module, factory, parameters, defaults)
        result.append(Entry(name, program, program.choices(*args)))

    # False is the retained ABI discriminator of the native contact kernels.
    add("contact_action_0", "tile_contact_action.contact_action_program", False)
    add("body_chunks_0", "tile_body_local.body_chunks_program", "init", False, False)
    for cached in (False, True):
        for rf in (False, True):
            add(
                f"body_action_{int(cached)}_{int(rf)}_0",
                "tile_body_action.body_action_program",
                cached,
                rf,
                False,
            )

    for kind in (0, 1):
        for curved in (False, True):
            add(
                f"retained_grow_warp_{kind}_{int(curved)}",
                "retained_dat.tile_search_cache.query_grow_warp_program",
                kind,
                128,
                curved,
            )
    extra("plane_table", "tile_plane_store", "plane_table_program")
    extra("plane_count", "tile_plane_store", "plane_count_program")
    for name, operation in (
        ("outer_metrics", "tile_outer_gate.outer_metrics_program"),
        ("outer_control", "tile_outer_gate.outer_control_program"),
        ("response_publish", "tile_contact_dedup.response_publish_program"),
        ("material_tables", "tile_material_tables.material_tables_program"),
        ("material_state", "tile_material_state.material_state_program"),
        ("health", "tile_runtime.health_program"),
        ("slot_response", "tile_contact_slots.slot_response_program"),
        ("contact_area", "tile_contact_area.contact_area_program"),
        ("prefix_tiles", "tile_contact_prefix.prefix_tiles_program"),
        ("prefix_totals", "tile_contact_prefix.prefix_totals_program"),
        ("prefix_add", "tile_contact_prefix.prefix_add_program"),
        ("refresh_tiles", "tile_nonlocal_refresh.refresh_tiles_program"),
        ("refresh_scan", "tile_nonlocal_refresh.refresh_scan_program"),
        ("refresh_scatter", "tile_nonlocal_refresh.refresh_scatter_program"),
    ):
        add(name, operation)
    for name in ("refresh_tiles", "refresh_scan", "refresh_scatter"):
        add("reuse_" + name, "tile_nonlocal_refresh.reuse_" + name + "_program")
    for name in ("serial_contact_order", "parallel_contact_order"):
        add("reuse_" + name, "tile_contact_order.reuse_" + name + "_program")
    for dtype in ("uint16", "uint32"):
        add(
            "material_prior_" + ("u16" if dtype == "uint16" else "u32"),
            "tile_material_tables.material_prior_program",
            dtype,
        )
    for flag in (False, True):
        add(
            f"persistent_geometry_{int(flag)}",
            "tile_contact_persistence.persistent_geometry_program",
            flag,
        )
        add(
            f"compact_apply_{int(flag)}",
            "tile_compact_apply.compact_apply_program",
            flag,
        )
        add(
            f"indexed_apply_{int(flag)}",
            "tile_indexed_apply.indexed_apply_program",
            flag,
        )
    for mode in ("predict", "reference", "velocity"):
        add(f"state_{mode}", "tile_runtime.state_program", mode)
    for mode in ("clear", "history", "prefix", "scatter"):
        add(f"contacts_{mode}", "tile_runtime.contacts_program", mode)
    for mode in ("clear", "retire", "birth", "finish"):
        add(f"slot_{mode}", "tile_contact_slots.slot_stage_program", mode)
    add(
        "slot_clear_dedup",
        "tile_contact_slots.slot_stage_program",
        "clear",
        response_dedup=True,
    )
    for dedup in (False, True):
        add(
            f"slot_clear_reset_{int(dedup)}",
            "tile_contact_slots.slot_stage_program",
            "clear_reset",
            response_dedup=dedup,
        )
    add("retained_initialize_counts", "retained_dat.tile_initialize.initialize_program")
    for threads in (32, 64, 128, 256, 512, 1024):
        for empty in (False, True):
            add(
                f"retained_prepare_{threads}_{int(empty)}",
                "retained_dat.tile_relative_accept.prepare_program",
                threads,
                empty,
            )
    add("retained_relax_count", "retained_dat.tile_relative_accept.relax_count_program")
    for kind in (0, 1):
        for flag in (False, True):
            add(
                f"query_{kind}_{int(flag)}",
                "retained_dat.tile_search_cache.group_query_program",
                kind,
                flag,
            )
            add(
                f"slot_geometry_{kind}_{int(flag)}",
                "tile_contact_geometry.slot_geometry_program",
                kind,
                cache_dat_geometry=flag,
            )
            add(f"refit_{kind}_{int(flag)}", "tile_spatial.refit_program", kind, flag)
    for mode in ("prediction", "continue", "final"):
        add(f"vertex_{mode}", "tile_vertex_complete.vertex_complete_program", mode)
    for mode in ("prediction", "dual", "dual_anchor"):
        add(
            f"vertex_dual_state_{mode}",
            "tile_vertex_complete.vertex_complete_program",
            mode,
            update_search=False,
            plane_predict=mode == "prediction",
        )
    for mode in ("begin", "prepare", "dual", "commit"):
        add(f"joint_{mode}", "tile_joint.joint_state_program", mode)
    for mode in ("init", "action"):
        add(f"joint_contribute_{mode}", "tile_joint.joint_contribute_program", mode)
    for rf in (False, True):
        add(f"body_reduce_{int(rf)}", "tile_body_local.body_reduce_program", "init", rf)
    for mode in ("begin", "trial", "motion", "anchor", "commit"):
        add(f"body_{mode}", "tile_body_state.body_state_program", mode)
    for mode in ("trial_step", "trial_bind", "anchor_bind", "anchor_accept", "commit"):
        add(f"dual_{mode}", "tile_dual_local_pcg.dual_state_program", mode)
    for kind in (0, 1):
        add(
            f"prepared_state_{kind}",
            "tile_prepared_material.material_state_program",
            kind,
        )
    return result
