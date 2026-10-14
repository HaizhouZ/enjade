"""Explicit build inventory. Entries contain operation/hardware choices only."""

from dataclasses import dataclass
from vertex_lab.aot.dispatch import Program


@dataclass(frozen=True)
class Entry:
    name: str
    program: Program
    choices: tuple


def inventory():
    from vertex_lab.aot.kernel_api import _programs

    result = []

    def add(name, operation, *args, **kwargs):
        program = _programs[operation]
        result.append(Entry(name, program, program.choices(*args, **kwargs)))

    def extra(name, module, factory, parameters=(), defaults=(), args=()):
        program = Program(module, factory, parameters, defaults)
        result.append(Entry(name, program, program.choices(*args)))

    add("response_publish_fused", "contact.tile_contact_dedup.response_publish_fused_program")
    add("response_birth", "contact.tile_contact_slots.response_birth_program")

    # Geometry selection is static; native triangle kernels keep their arithmetic.
    add("contact_action_0", "solver.tile_local_pcg.contact_action_program", False)
    add("body_chunks_0", "model.tile_body_local.body_chunks_program", "init", False, False)
    for kind in (0, 1):
        for curved in (False, True):
            add(
                f"retained_grow_warp_{kind}_{int(curved)}",
                "contact.retained_dat.tile_search_cache.query_grow_warp_program",
                kind,
                128,
                curved,
            )
    extra("plane_table", "assembly.tile_plane_store", "plane_table_program")
    extra("plane_count", "assembly.tile_plane_store", "plane_count_program")
    for name, operation in (
        ("outer_metrics", "solver.tile_outer_gate.outer_metrics_program"),
        ("outer_control", "solver.tile_outer_gate.outer_control_program"),
        ("response_publish", "contact.tile_contact_dedup.response_publish_program"),
        ("material_tables", "model.tile_material_tables.material_tables_program"),
        ("material_state", "model.tile_material_state.material_state_program"),
        ("health", "solver.tile_runtime.health_program"),
        ("slot_response", "contact.tile_contact_slots.slot_response_program"),
        ("contact_area", "contact.tile_contact_area.contact_area_program"),
        ("prefix_tiles", "contact.tile_contact_prefix.prefix_tiles_program"),
        ("prefix_totals", "contact.tile_contact_prefix.prefix_totals_program"),
        ("prefix_add", "contact.tile_contact_prefix.prefix_add_program"),
        ("refresh_tiles", "contact.tile_nonlocal_refresh.refresh_tiles_program"),
        ("refresh_scan", "contact.tile_nonlocal_refresh.refresh_scan_program"),
        ("refresh_scatter", "contact.tile_nonlocal_refresh.refresh_scatter_program"),
    ):
        add(name, operation)
    for name in ("refresh_tiles", "refresh_scan", "refresh_scatter"):
        add("reuse_" + name, "contact.tile_nonlocal_refresh.reuse_" + name + "_program")
    for name in ("serial_contact_order", "parallel_contact_order"):
        add("reuse_" + name, "contact.tile_contact_order.reuse_" + name + "_program")
    for dtype in ("uint16", "uint32"):
        add(
            "material_prior_" + ("u16" if dtype == "uint16" else "u32"),
            "model.tile_material_tables.material_prior_program",
            dtype,
        )
    add("persistent_geometry", "contact.tile_contact_persistence.persistent_geometry_program", False)
    for flag in (False, True):
        add(
            f"compact_apply_{int(flag)}",
            "solver.tile_compact_apply.compact_apply_program",
            flag,
        )
        add(
            f"indexed_apply_{int(flag)}",
            "solver.tile_indexed_apply.indexed_apply_program",
            flag,
        )
    for mode in ("predict", "reference", "velocity"):
        add(f"state_{mode}", "solver.tile_runtime.state_program", mode)
    for clear in (True,False):
        add("prediction_membership_"+str(int(clear)),"solver.tile_runtime.prediction_membership_program",clear)
    for mode in ("clear", "retire", "birth", "finish"):
        add(f"slot_{mode}", "contact.tile_contact_slots.slot_stage_program", mode)
    add("slot_clear_reset", "contact.tile_contact_slots.slot_stage_program", "clear_reset")
    add("retained_initialize_counts", "contact.retained_dat.tile_initialize.initialize_program")
    for threads in (32, 64, 128, 256, 512, 1024):
        for empty in (False, True):
            add(
                f"retained_prepare_{threads}_{int(empty)}",
                "contact.retained_dat.tile_relative_accept.prepare_program",
                threads,
                empty,
            )
    add("retained_relax_count", "contact.retained_dat.tile_relative_accept.relax_count_program")
    for kind in (0, 1):
        for flag in (False, True):
            add(
                f"query_{kind}_{int(flag)}",
                "contact.retained_dat.tile_search_cache.group_query_program",
                kind,
                flag,
            )
            add(f"refit_{kind}_{int(flag)}", "contact.tile_spatial.refit_program", kind, flag)
    for mode in ("prediction", "continue", "final"):
        add(f"vertex_{mode}", "solver.tile_vertex_complete.vertex_complete_program", mode)
    for mode in ("prediction", "dual", "dual_anchor"):
        add(
            f"vertex_dual_state_{mode}",
            "solver.tile_vertex_complete.vertex_complete_program",
            mode,
            update_search=False,
            plane_predict=mode == "prediction",
        )
    for mode in ("begin", "prepare", "dual", "commit"):
        add(f"joint_{mode}", "model.tile_joint.joint_state_program", mode)
    for mode in ("init", "action"):
        add(f"joint_contribute_{mode}", "model.tile_joint.joint_contribute_program", mode)
    add("body_reduce_0", "model.tile_body_local.body_reduce_program", "init", False)
    for mode in ("begin", "trial", "motion", "anchor", "commit"):
        add(f"body_{mode}", "model.tile_body_state.body_state_program", mode)
    for mode in ("trial_step", "trial_bind", "anchor_bind", "anchor_accept", "commit"):
        add(f"dual_{mode}", "solver.tile_dual_local_pcg.dual_state_program", mode)
    for entry in tuple(result):
        if "analytic" in entry.program.parameters:
            choices = list(entry.choices)
            choices[entry.program.parameters.index("analytic")] = True
            result.append(
                Entry(entry.name + "_analytic", entry.program, tuple(choices))
            )
    return result
