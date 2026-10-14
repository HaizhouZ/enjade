"""Host-only kernel bindings. Numerical device programs are build-time imports.

Scene dimensions and physical parameters bind runtime buffers/scalars. Only the
explicit operation and hardware choices below select precompiled executables.
"""

from vertex_lab.aot.dispatch import Program
from vertex_lab.aot.dispatch import bind
from vertex_lab.common.fields import Field
import torch

_programs = {
    "contact.tile_nonlocal_refresh.reuse_refresh_tiles_program": Program(
        "contact.tile_nonlocal_refresh", "reuse_refresh_tiles_program", ("tile",), (256,)
    ),
    "contact.tile_nonlocal_refresh.reuse_refresh_scan_program": Program(
        "contact.tile_nonlocal_refresh", "reuse_refresh_scan_program", (), ()
    ),
    "contact.tile_nonlocal_refresh.reuse_refresh_scatter_program": Program(
        "contact.tile_nonlocal_refresh", "reuse_refresh_scatter_program", ("tile",), (128,)
    ),
    "contact.tile_contact_order.reuse_serial_contact_order_program": Program(
        "contact.tile_contact_order", "reuse_serial_contact_order_program", ("tile",), (128,)
    ),
    "contact.tile_contact_order.reuse_parallel_contact_order_program": Program(
        "contact.tile_contact_order", "reuse_parallel_contact_order_program", (), ()
    ),
    "solver.tile_outer_gate.outer_metrics_program": Program(
        "solver.tile_outer_gate", "outer_metrics_program", ("analytic",), (False,)
    ),
    "solver.tile_outer_gate.outer_control_program": Program(
        "solver.tile_outer_gate", "outer_control_program"
    ),
    "model.tile_body_dat.body_dat_program": Program(
        "model.tile_body_dat", "body_dat_program", (), (), "jit"
    ),
    "model.tile_body_dat.body_plane_dat_program": Program(
        "model.tile_body_dat", "body_plane_dat_program", (), (), "jit"
    ),
    "model.tile_body_local.body_chunks_program": Program(
        "model.tile_body_local",
        "body_chunks_program",
        ("mode", "cached", "analytic"),
        (False, False),
        "jit",
    ),
    "model.tile_body_local.body_reduce_program": Program(
        "model.tile_body_local", "body_reduce_program", ("mode", "rf"), (False,), "jit"
    ),
    "model.tile_body_state.body_state_program": Program(
        "model.tile_body_state", "body_state_program", ("mode",), (), "jit"
    ),
    "model.tile_body_state.body_points_program": Program(
        "model.tile_body_state", "body_points_program", ("mode",), (), "jit"
    ),
    "solver.tile_compact_apply.compact_apply_program": Program(
        "solver.tile_compact_apply",
        "compact_apply_program",
        ("sparse", "vertices", "world_tile"),
        (True, 32, 8),
        "jit",
    ),
    "assembly.tile_compact_material.generic_local_program": Program(
        "assembly.tile_compact_material",
        "generic_local_program",
        (
            "id_dtype",
            "material_kinds",
            "pcg",
            "rf",
            "bodies",
            "contact_parts",
            "cached_contacts",
            "centers",
            "material_parts",
            "init_phase",
            "patch",
            "world_tile",
        ),
        (False, False, False, 2, False, 8, 2, "", False, 1),
        "compact_jit",
    ),
    "solver.tile_local_pcg.contact_action_program": Program(
        "solver.tile_local_pcg", "contact_action_program", ("analytic",), (False,), "jit"
    ),
    "contact.tile_contact_area.contact_area_program": Program(
        "contact.tile_contact_area", "contact_area_program", (), (), "jit"
    ),
    "contact.tile_contact_dedup.response_geometry_program": Program(
        "contact.tile_contact_dedup",
        "response_geometry_program",
        ("kind", "analytic", "dat"),
        (False, False),
        "jit",
    ),
    "contact.tile_contact_dedup.response_publish_fused_program": Program(
        "contact.tile_contact_dedup",
        "response_publish_fused_program",
        ("analytic",),
        (False,),
        "jit",
    ),
    "contact.tile_contact_slots.response_birth_program": Program(
        "contact.tile_contact_slots", "response_birth_program", ("analytic",), (False,), "jit"
    ),
    "contact.tile_contact_dedup.response_publish_program": Program(
        "contact.tile_contact_dedup", "response_publish_program", ("analytic",), (False,), "jit"
    ),
    "contact.tile_contact_geometry.prediction_geometry_program": Program(
        "contact.tile_contact_geometry",
        "prediction_geometry_program",
        ("kind", "tile"),
        (128,),
        "jit",
    ),

    "contact.tile_contact_order.serial_contact_order_program": Program(
        "contact.tile_contact_order", "serial_contact_order_program", ("tile",), (128,), "jit"
    ),
    "contact.tile_contact_order.stage_survivors_program": Program(
        "contact.tile_contact_order", "stage_survivors_program", (), (), "jit"
    ),
    "contact.tile_contact_order.parallel_contact_order_program": Program(
        "contact.tile_contact_order", "parallel_contact_order_program", (), (), "jit"
    ),
    "contact.tile_contact_persistence.persistent_geometry_program": Program(
        "contact.tile_contact_persistence",
        "persistent_geometry_program",
        ("analytic",),
        (False,),
        "jit",
    ),
    "contact.tile_contact_prefix.prefix_tiles_program": Program(
        "contact.tile_contact_prefix", "prefix_tiles_program", ("tile",), (256,), "jit"
    ),
    "contact.tile_contact_prefix.prefix_totals_program": Program(
        "contact.tile_contact_prefix", "prefix_totals_program", (), (), "jit"
    ),
    "contact.tile_contact_prefix.prefix_add_program": Program(
        "contact.tile_contact_prefix", "prefix_add_program", ("tile",), (256,), "jit"
    ),

    "contact.tile_contact_slots.slot_stage_program": Program(
        "contact.tile_contact_slots",
        "slot_stage_program",
        ("mode", "tile", "analytic"),
        (128, False),
        "jit",
    ),
    "contact.tile_contact_slots.slot_response_program": Program(
        "contact.tile_contact_slots",
        "slot_response_program",
        ("response_tile", "analytic"),
        (128, False),
        "jit",
    ),
    "contact.tile_dat_geometry.geometry_dat_program": Program(
        "contact.tile_dat_geometry", "geometry_dat_program", ("tile",), (128,), "jit"
    ),
    "solver.tile_dual_local_pcg.dual_state_program": Program(
        "solver.tile_dual_local_pcg", "dual_state_program", ("mode", "tile"), (128,), "jit"
    ),
    "solver.tile_dual_transition.dual_transition_program": Program(
        "solver.tile_dual_transition",
        "dual_transition_program",
        ("mode", "threads"),
        (),
        "jit",
    ),
    "contact.tile_grouped_cache.group_commit_program": Program(
        "contact.tile_grouped_cache",
        "group_commit_program",
        ("wide", "tile"),
        (False, 128),
        "jit",
    ),
    "contact.tile_grouped_cache.group_prefix_program": Program(
        "contact.tile_grouped_cache", "group_prefix_program", ("tile",), (256,), "jit"
    ),
    "contact.tile_grouped_cache.group_scatter_program": Program(
        "contact.tile_grouped_cache",
        "group_scatter_program",
        ("wide", "tile"),
        (False, 128),
        "jit",
    ),
    "contact.tile_grouped_cache.group_filter_program": Program(
        "contact.tile_grouped_cache",
        "group_filter_program",
        ("wide", "tile"),
        (False, 128),
        "jit",
    ),
    "solver.tile_indexed_apply.indexed_apply_program": Program(
        "solver.tile_indexed_apply",
        "indexed_apply_program",
        ("contiguous", "vertices", "world_tile"),
        (True, 8, 8),
        "jit",
    ),
    "model.tile_joint.joint_state_program": Program(
        "model.tile_joint", "joint_state_program", ("mode",), (), "jit"
    ),
    "model.tile_joint.joint_contribute_program": Program(
        "model.tile_joint", "joint_contribute_program", ("mode",), (), "jit"
    ),
    "model.tile_material_state.material_state_program": Program(
        "model.tile_material_state", "material_state_program", ("tile",), (256,), "jit"
    ),
    "model.tile_material_tables.material_tables_program": Program(
        "model.tile_material_tables", "material_tables_program", (), (), "jit"
    ),
    "model.tile_material_tables.material_prior_program": Program(
        "model.tile_material_tables", "material_prior_program", ("id_dtype",), (), "jit"
    ),
    "model.tile_mpm_fem.embedding_program": Program(
        "model.tile_mpm_fem", "embedding_program", (), (), "jit"
    ),
    "model.tile_mpm_fem.embedding_apply_program": Program(
        "model.tile_mpm_fem", "embedding_apply_program", ("transpose",), (False,), "jit"
    ),
    "model.tile_mpm_fem.hex_tangent_program": Program(
        "model.tile_mpm_fem", "hex_tangent_program", (), (), "jit"
    ),
    "model.tile_mpm_fem.surface_condense_program": Program(
        "model.tile_mpm_fem", "surface_condense_program", ("action",), (False,), "jit"
    ),
    "model.tile_mpm_fem.lift_direction_program": Program(
        "model.tile_mpm_fem", "lift_direction_program", (), (), "jit"
    ),
    "model.tile_mpm_fem.hex_accumulate_program": Program(
        "model.tile_mpm_fem", "hex_accumulate_program", ("action",), (False,), "jit"
    ),
    "model.tile_mpm_fem.products_program": Program(
        "model.tile_mpm_fem", "products_program", (), (), "jit"
    ),
    "model.tile_mpm_fem.bridge_state_program": Program(
        "model.tile_mpm_fem", "bridge_state_program", ("finish",), (False,), "jit"
    ),
    "model.tile_mpm_fem.hex_step_bound_program": Program(
        "model.tile_mpm_fem", "hex_step_bound_program", (), (), "jit"
    ),
    "model.tile_mpm_fem.scale_step_program": Program(
        "model.tile_mpm_fem", "scale_step_program", (), (), "jit"
    ),
    "model.tile_mpm_lite.unload_program": Program(
        "model.tile_mpm_lite", "unload_program", (), (), "jit"
    ),
    "model.tile_mpm_lite.centers_program": Program(
        "model.tile_mpm_lite", "centers_program", (), (), "jit"
    ),
    "model.tile_mpm_lite.nodes_program": Program(
        "model.tile_mpm_lite", "nodes_program", (), (), "jit"
    ),
    "model.tile_mpm_lite.integrate_program": Program(
        "model.tile_mpm_lite", "integrate_program", (), (), "jit"
    ),
    "model.tile_mpm_lite.load_centers_program": Program(
        "model.tile_mpm_lite", "load_centers_program", (), (), "jit"
    ),
    "model.tile_mpm_lite.load_program": Program(
        "model.tile_mpm_lite", "load_program", ("volume_only",), (False,), "jit"
    ),
    "model.tile_mpm_sand.relax_program": Program(
        "model.tile_mpm_sand", "relax_program", (), (), "jit"
    ),
    "contact.tile_nonlocal_refresh.refresh_tiles_program": Program(
        "contact.tile_nonlocal_refresh", "refresh_tiles_program", ("tile",), (256,), "jit"
    ),
    "contact.tile_nonlocal_refresh.refresh_scan_program": Program(
        "contact.tile_nonlocal_refresh", "refresh_scan_program", (), (), "jit"
    ),
    "contact.tile_nonlocal_refresh.refresh_scatter_program": Program(
        "contact.tile_nonlocal_refresh", "refresh_scatter_program", ("tile",), (128,), "jit"
    ),
    "solver.tile_outer_finish.outer_finish_program": Program(
        "solver.tile_outer_finish",
        "outer_finish_program",
        ("threads", "analytic"),
        (False,),
        "jit",
    ),
    "contact.tile_parallel_dat.parallel_dat_program": Program(
        "contact.tile_parallel_dat",
        "parallel_dat_program",
        ("prepare", "pairs"),
        (False, 32),
        "jit",
    ),
    "contact.tile_parallel_dat.final_dat_program": Program(
        "contact.tile_parallel_dat", "final_dat_program", ("pairs",), (32,), "jit"
    ),
    "assembly.tile_plane_store.plane_table_program": Program(
        "assembly.tile_plane_store", "plane_table_program", (), (), "jit"
    ),
    "assembly.tile_plane_store.plane_count_program": Program(
        "assembly.tile_plane_store", "plane_count_program", (), (), "jit"
    ),
    "solver.tile_runtime.state_program": Program(
        "solver.tile_runtime", "state_program", ("mode", "tile"), (256,), "jit"
    ),
    "solver.tile_runtime.prediction_membership_program": Program(
        "solver.tile_runtime","prediction_membership_program",("clear","tile"),(False,128),"jit"
    ),

    "solver.tile_runtime.health_program": Program(
        "solver.tile_runtime", "health_program", ("tile",), (256,), "jit"
    ),
    "contact.tile_search_cache.group_query_program": Program(
        "contact.tile_search_cache",
        "group_query_program",
        ("kind", "tight_leaves", "tile"),
        (False, 128),
        "jit",
    ),
    "contact.tile_search_cache.group_pair_filter_program": Program(
        "contact.tile_search_cache",
        "group_pair_filter_program",
        ("kind", "tile"),
        (128,),
        "jit",
    ),
    "contact.tile_search_cache.query_grow_program": Program(
        "contact.tile_search_cache", "query_grow_program", ("kind", "tile"), (128,), "jit"
    ),
    "contact.tile_search_cache.query_refit_program": Program(
        "contact.tile_search_cache",
        "query_refit_program",
        ("kind", "leaf", "tile"),
        (128,),
        "jit",
    ),
    "contact.tile_search_guard.guard_tiles_program": Program(
        "contact.tile_search_guard", "guard_tiles_program", ("tile",), (256,), "jit"
    ),
    "contact.tile_search_guard.coverage_publish_program": Program(
        "contact.tile_search_guard", "coverage_publish_program", (), (), "jit"
    ),
    "contact.tile_spatial.refit_program": Program(
        "contact.tile_spatial", "refit_program", ("kind", "leaf", "tile"), (128,), "jit"
    ),
    "solver.tile_vertex_complete.vertex_complete_program": Program(
        "solver.tile_vertex_complete",
        "vertex_complete_program",
        ("mode", "tile", "update_search", "plane_predict", "analytic"),
        (128, True, False, False),
        "jit",
    ),
    "solver.tile_vertex_complete.predict_planes_program": Program(
        "solver.tile_vertex_complete",
        "predict_planes_program",
        ("swept", "tile"),
        (False, 128),
        "jit",
    ),
    "contact.retained_dat.tile_contact_geometry.prediction_geometry_program": Program(
        "contact.retained_dat.tile_contact_geometry",
        "prediction_geometry_program",
        ("kind", "tile", "fused", "cached_projection", "aggregate", "analytic"),
        (128, False, False, True, False),
        "jit",
    ),
    "contact.retained_dat.tile_dat_geometry.geometry_dat_program": Program(
        "contact.retained_dat.tile_dat_geometry",
        "geometry_dat_program",
        ("tile",),
        (128,),
        "jit",
    ),
    "contact.retained_dat.tile_grouped_cache.group_commit_program": Program(
        "contact.retained_dat.tile_grouped_cache",
        "group_commit_program",
        ("wide", "tile"),
        (False, 128),
        "jit",
    ),
    "contact.retained_dat.tile_grouped_cache.group_prefix_program": Program(
        "contact.retained_dat.tile_grouped_cache",
        "group_prefix_program",
        ("tile",),
        (256,),
        "jit",
    ),
    "contact.retained_dat.tile_grouped_cache.group_scatter_program": Program(
        "contact.retained_dat.tile_grouped_cache",
        "group_scatter_program",
        ("wide", "tile"),
        (False, 128),
        "jit",
    ),
    "contact.retained_dat.tile_grouped_cache.group_filter_program": Program(
        "contact.retained_dat.tile_grouped_cache",
        "group_filter_program",
        ("wide", "tile", "aggregate", "analytic"),
        (False, 128, True, False),
        "jit",
    ),
    "contact.retained_dat.tile_grouped_cache.group_prefix_tiles_program": Program(
        "contact.retained_dat.tile_grouped_cache",
        "group_prefix_tiles_program",
        ("tile",),
        (256,),
        "jit",
    ),
    "contact.retained_dat.tile_grouped_cache.group_prefix_offsets_program": Program(
        "contact.retained_dat.tile_grouped_cache",
        "group_prefix_offsets_program",
        ("tile",),
        (256,),
        "jit",
    ),
    "contact.retained_dat.tile_parallel_dat.parallel_dat_program": Program(
        "contact.retained_dat.tile_parallel_dat",
        "parallel_dat_program",
        ("prepare", "pairs"),
        (False, 32),
        "jit",
    ),
    "contact.retained_dat.tile_parallel_dat.final_dat_program": Program(
        "contact.retained_dat.tile_parallel_dat", "final_dat_program", ("pairs",), (32,), "jit"
    ),
    "contact.retained_dat.tile_relative_accept.vectors_program": Program(
        "contact.retained_dat.tile_relative_accept",
        "vectors_program",
        ("mode", "analytic"),
        (False,),
        "jit",
    ),
    "contact.retained_dat.tile_relative_accept.pairs_program": Program(
        "contact.retained_dat.tile_relative_accept",
        "pairs_program",
        ("prepare", "cached_projection"),
        (False,),
        "jit",
    ),
    "contact.retained_dat.tile_initialize.initialize_program": Program(
        "contact.retained_dat.tile_initialize", "initialize_program", (), (), "jit"
    ),
    "contact.retained_dat.tile_relative_accept.relax_count_program": Program(
        "contact.retained_dat.tile_relative_accept",
        "relax_count_program",
        (),
        (),
        "grouped_jit",
    ),
    "contact.retained_dat.tile_relative_accept.relax_program": Program(
        "contact.retained_dat.tile_relative_accept", "relax_program", (), (), "grouped_jit"
    ),
    "contact.retained_dat.tile_relative_accept.prepare_program": Program(
        "contact.retained_dat.tile_relative_accept",
        "prepare_program",
        ("threads", "empty_mesh", "analytic"),
        (False, False),
        "jit",
    ),
    "contact.retained_dat.tile_search_cache.group_query_program": Program(
        "contact.retained_dat.tile_search_cache",
        "group_query_program",
        ("kind", "curved", "tile", "analytic"),
        (False, 128, False),
        "jit",
    ),
    "contact.retained_dat.tile_search_cache.group_pair_filter_program": Program(
        "contact.retained_dat.tile_search_cache",
        "group_pair_filter_program",
        ("kind", "tile", "aggregate", "analytic"),
        (128, True, False),
        "jit",
    ),
    "contact.retained_dat.tile_search_cache.query_grow_warp_program": Program(
        "contact.retained_dat.tile_search_cache",
        "query_grow_warp_program",
        ("kind", "tile", "curved", "analytic"),
        (128, False, False),
        "jit",
    ),
    "contact.retained_dat.tile_search_cache.query_grow_program": Program(
        "contact.retained_dat.tile_search_cache",
        "query_grow_program",
        ("kind", "tile", "curved", "analytic"),
        (128, False, False),
        "jit",
    ),
    "contact.retained_dat.tile_search_cache.query_refit_program": Program(
        "contact.retained_dat.tile_search_cache",
        "query_refit_program",
        ("kind", "leaf", "tile", "curved", "analytic"),
        (128, False, False),
        "jit",
    ),
    "contact.retained_dat.tile_search_cache.query_grow_small_program": Program(
        "contact.retained_dat.tile_search_cache",
        "query_grow_small_program",
        ("kind", "curved", "packed", "analytic"),
        (False, True, False),
        "grouped_jit",
    ),
    "contact.retained_dat.tile_search_guard.guard_tiles_program": Program(
        "contact.retained_dat.tile_search_guard",
        "guard_tiles_program",
        ("tile", "curved", "analytic"),
        (256, False, False),
        "jit",
    ),
    "contact.retained_dat.tile_spatial.refit_program": Program(
        "contact.retained_dat.tile_spatial",
        "refit_program",
        ("kind", "leaf", "tile", "curved", "analytic"),
        (128, False, False),
        "jit",
    ),
    "contact.retained_dat.integration.reset_program": Program(
        "contact.retained_dat.integration", "reset_program", ("reset_sizes",), (True,), "jit"
    ),
    "contact.retained_dat.integration.header_program": Program(
        "contact.retained_dat.integration", "header_program", (), (), "jit"
    ),
    "contact.retained_dat.integration.empty_refresh_program": Program(
        "contact.retained_dat.integration", "empty_refresh_program", (), (), "jit"
    ),
}


def make_body_dat(worlds, n, ni, nf, bodies, cap):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["model.tile_body_dat.body_dat_program"](),
        scalars=(min(max(1, 128 // worlds) if n <= 1024 else 8, (cap + 127) // 128),),
    )


def make_body_plane_dat(worlds, n, soft_n, bodies, ni, nf, layout, planes):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["model.tile_body_dat.body_plane_dat_program"](), scalars=(soft_n, planes)
    )


def make_body_chunks(
    worlds,
    n,
    soft_n,
    bodies,
    ni,
    nf,
    cap,
    layout,
    chunks,
    planes,
    mode,
    cached=False,
):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["model.tile_body_local.body_chunks_program"](
            mode, cached, bool(layout[Field.shape_geometry])
        ),
        scalars=(planes,),
    )


def make_body_reduce(
    worlds,
    bodies,
    soft_n,
    chunks,
    nf,
    layout,
    products,
    offset,
    mode,
    rf=False,
    joints=0,
    joint_entries=1,
):
    return _programs["model.tile_body_local.body_reduce_program"](mode, rf)


def make_body_state(worlds, bodies, soft_n, nf, layout, mode):
    kernel = _programs["model.tile_body_state.body_state_program"](mode)
    dt_offset = layout[Field.dt]

    def launch(*args):
        kernel(*args, dt_offset)

    return launch


def make_body_points(worlds, bodies, n, soft_n, ni, nf, layout, mode):
    return _programs["model.tile_body_state.body_points_program"](mode)


def make_compact_apply(
    worlds, n, ni, nf, layout, sparse=True, vertices=32, world_tile=8
):
    return _programs["solver.tile_compact_apply.compact_apply_program"](
        sparse, vertices, world_tile
    )


def make_generic_local(
    n,
    worlds,
    ni,
    nf,
    cap,
    layout,
    geo_counts,
    mat_counts,
    element_counts,
    geometry_scales,
    material_scales,
    id_dtype,
    sentinel,
    material_kinds,
    colors,
    blocks,
    steps,
    planes,
):
    return bind(
        _programs["assembly.tile_compact_material.generic_local_program"](
            id_dtype, material_kinds
        )
    )


def make_contact_action(worlds, n, soft_n, bodies, ni, cap, layout):
    """Legacy binding to one runtime-sized coupled contact operator."""
    return _programs["solver.tile_local_pcg.contact_action_program"](
        bool(layout[Field.shape_geometry])
    )


def make_contact_area(worlds, n, ni, nf, cap, layout):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_contact_area.contact_area_program"](),
        scalars=(max(1, min((cap + 127) // 128, (n + 127) // 128)),),
    )


def make_response_geometry(worlds, n, ni, nf, cap, cache_cap, kind, analytic=False, dat=False):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_contact_dedup.response_geometry_program"](kind, analytic, dat),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, 3),
            4: (worlds, cap, 2),
            5: (worlds, 14),
        },
        scalars=(max(1, 128 // worlds),),
    )


def make_response_publish(worlds, n, ni, nf, cap, colors, layout, *, fused=False):
    operation = (
        "contact.tile_contact_dedup.response_publish_fused_program"
        if fused
        else "contact.tile_contact_dedup.response_publish_program"
    )
    kernel = _programs[operation](bool(layout[Field.shape_geometry]))
    jobs = min((cap + 127) // 128, max(1, 128 // worlds))

    def launch(*args):
        return kernel(*args, jobs)

    return launch


def make_prediction_geometry(cache_cap, cap, kind, n, nf, ni, tile, worlds):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_contact_geometry.prediction_geometry_program"](kind, tile),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, 3),
            4: (worlds, cap, 2),
            5: (worlds, 14),
        },
    )


def make_contact_order(worlds, n, ni, cap, layout, tile=128, preserve_csr=False):
    if n <= 1024:
        stage = make_stage_survivors(worlds, n, ni, cap, layout)
        parallel = make_parallel_contact_order(
            worlds, n, ni, cap, layout, preserve_csr=preserve_csr
        )

        def order(integers, keys, control, old_offsets, rank, work, births):
            stage(integers, control, old_offsets, work)
            parallel(integers, keys, control, old_offsets, rank, work, births)

        return order
    return make_serial_contact_order(
        worlds, n, ni, cap, layout, tile, preserve_csr=preserve_csr
    )


def make_serial_contact_order(worlds, n, ni, cap, layout, tile=128, preserve_csr=False):
    return _programs[
        "contact.tile_contact_order."
        + ("reuse_" if preserve_csr else "")
        + "serial_contact_order_program"
    ](tile)


def make_stage_survivors(worlds, n, ni, cap, layout):
    return _programs["contact.tile_contact_order.stage_survivors_program"]()


def make_parallel_contact_order(worlds, n, ni, cap, layout, preserve_csr=False):
    return _programs[
        "contact.tile_contact_order."
        + ("reuse_" if preserve_csr else "")
        + "parallel_contact_order_program"
    ]()


def make_persistent_geometry(worlds, n, ni, nf, cap, colors, layout):
    kernel = _programs["contact.tile_contact_persistence.persistent_geometry_program"](
        bool(layout[Field.shape_geometry])
    )
    jobs = max(1, min((cap + 127) // 128, 128 // worlds))

    def launch(*args):
        return kernel(*args, jobs)

    return launch


def make_prefix_tiles(worlds, n, ni, tile=256):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_contact_prefix.prefix_tiles_program"](tile),
        views={0: (worlds, ni), 1: (worlds, n + 1)},
    )


def make_prefix_totals(worlds, n, ni, cap, tile=256):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_contact_prefix.prefix_totals_program"](),
        views={0: (worlds, ni), 1: (worlds, 3)},
        scalars=(cap,),
    )


def make_prefix_add(worlds, n, ni, tile=256):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_contact_prefix.prefix_add_program"](tile),
        views={0: (worlds, ni)},
        scalars=(n,),
    )


class ContactPrefix:
    def __init__(self, worlds, n, ni, cap):
        blocks = (n + 256) // 256
        self.totals = torch.empty((worlds, blocks), dtype=torch.int32, device="cuda")
        self.bases = torch.empty_like(self.totals)
        self.tiles = make_prefix_tiles(worlds, n, ni)
        self.scan = make_prefix_totals(worlds, n, ni, cap)
        self.add = make_prefix_add(worlds, n, ni)

    def __call__(self, *args):
        self.tiles(args[0], args[11], self.totals)
        self.scan(args[0], args[2], self.totals, self.bases)
        self.add(args[0], self.bases)


def make_slot_stage(
    worlds, n, ni, nf, cap, colors, layout, mode, tile=128
):
    """Scene dimensions are runtime data; stage and tile select the executable."""
    jobs = max(1, (n + tile - 1) // tile)
    jobs = max(jobs, min((cap + tile - 1) // tile, max(1, 128 // worlds)))
    kernel = _programs["contact.tile_contact_slots.slot_stage_program"](
        mode,
        tile,
        bool(layout[Field.shape_geometry]),
    )

    def launch(*args):
        kernel(*args, jobs)

    return launch


def make_response_birth(worlds, n, cap, layout):
    jobs = max((n + 127) // 128, min((cap + 127) // 128, max(1, 128 // worlds)))
    return bind(
        _programs["contact.tile_contact_slots.response_birth_program"](
            bool(layout[Field.shape_geometry])
        ),
        scalars=(jobs,),
    )


def make_slot_response(n, worlds, ni, cap, colors, bodies=0, analytic=False):
    from vertex_lab.aot.dispatch import bind

    jobs = max(1, (n + 127) // 128)
    jobs = max(jobs, min((cap + 127) // 128, 128))
    return bind(
        _programs["contact.tile_contact_slots.slot_response_program"](128, analytic),
        scalars=(jobs,),
    )


def make_geometry_dat(worlds, n, ni, nf, cap, tile=128):
    return _programs["contact.tile_dat_geometry.geometry_dat_program"](tile)


def make_dual_state(worlds, n, ni, nf, layout, mode, tile=128, planes=0):
    kernel = _programs["solver.tile_dual_local_pcg.dual_state_program"](mode, tile)

    def launch(*args):
        kernel(*args, planes)

    return launch


def make_dual_transition(
    worlds, n, ni, nf, bodies, soft_n, layout, planes, mode, threads
):
    return bind(
        _programs["solver.tile_dual_transition.dual_transition_program"](mode, threads),
        scalars=(planes,),
    )


def make_group_commit(
    worlds, n, ni, cap, groups, triangles, nodes, wide=False, tile=128
):
    return bind(
        _programs["contact.tile_grouped_cache.group_commit_program"](wide, tile),
        views={0: (worlds, ni)},
        scalars=(_group_jobs(n, cap, tile, worlds), triangles),
    )


def make_group_prefix(worlds, groups, tile=256):
    return _programs["contact.tile_grouped_cache.group_prefix_program"](tile)


def make_group_scatter(worlds, n, cap, groups, wide=False, tile=128):
    return bind(
        _programs["contact.tile_grouped_cache.group_scatter_program"](wide, tile),
        scalars=(_group_jobs(n, cap, tile, worlds),),
    )


def make_group_filter(
    worlds, n, ni, cap, groups, triangles, wide=False, tile=128, length_scale=1.0
):
    return bind(
        _programs["contact.tile_grouped_cache.group_filter_program"](wide, tile),
        views={0: (worlds, ni), 1: (worlds, n, 3), 2: (worlds, 14)},
        scalars=(_group_jobs(n, cap, tile, worlds), triangles, length_scale),
    )


def _group_jobs(n, cap, tile, worlds):
    jobs = max(1, (n + tile - 1) // tile)
    return jobs


def make_indexed_apply(
    worlds,
    n,
    ni,
    nf,
    layout,
    max_color_vertices,
    max_prescribed,
    contiguous=True,
    vertices=8,
    world_tile=8,
):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["solver.tile_indexed_apply.indexed_apply_program"](
            contiguous, vertices, world_tile
        ),
        scalars=(max_color_vertices,),
    )


def make_joint_state(worlds, bodies, joints, nf, layout, mode):
    kernel = _programs["model.tile_joint.joint_state_program"](mode)
    dt_offset = layout[Field.dt]

    def launch(*args):
        kernel(*args, dt_offset)

    return launch


def make_joint_contribute(worlds, bodies, joints, soft_n, mode):
    kernel = _programs["model.tile_joint.joint_contribute_program"](mode)

    def launch(*args):
        kernel(*args, soft_n)

    return launch


def make_material_state(worlds, n, ni, nf, nt, ne, tile=256, nz=0):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["model.tile_material_state.material_state_program"](tile),
        views={0: (worlds, ni), 1: (worlds, nf), 2: (worlds, n, 3)},
        scalars=(nt, ne, nz),
    )


def make_material_tables(
    worlds, nf, layout, geo_counts, mat_counts, geometry_scales, material_scales
):
    return _programs["model.tile_material_tables.material_tables_program"]()


def make_material_prior(
    n, worlds, ni, nf, layout, geo_counts, element_counts, geometry_scales, id_dtype
):
    return _programs["model.tile_material_tables.material_prior_program"](id_dtype)


def make_embedding(count, nn, h):
    return bind(_programs["model.tile_mpm_fem.embedding_program"](), scalars=(nn, h))


def make_embedding_apply(count, nodes, transpose=False):
    return bind(
        _programs["model.tile_mpm_fem.embedding_apply_program"](transpose), scalars=()
    )


def make_hex_tangent(nn, h, mu, lam, geometry_n):
    return bind(
        _programs["model.tile_mpm_fem.hex_tangent_program"](), scalars=(nn, h, mu, lam)
    )


def make_surface_condense(nodes, surface, solver_n, dt, action=False, geometry_n=0):
    return bind(
        _programs["model.tile_mpm_fem.surface_condense_program"](action), scalars=(dt,)
    )


def make_lift_direction(nodes, surface, solver_n):
    return bind(_programs["model.tile_mpm_fem.lift_direction_program"](), scalars=(nodes,))


def make_hex_accumulate(nn, h, solver_n, ni, layout, action=False):
    return bind(
        _programs["model.tile_mpm_fem.hex_accumulate_program"](action), scalars=(nn, h)
    )


def make_products(n, products):
    return bind(_programs["model.tile_mpm_fem.products_program"](), scalars=())


def make_bridge_state(
    nn, h, dt, boundary, surface, geometry_n, ni, nf, layout, gravity, finish=False
):
    return bind(
        _programs["model.tile_mpm_fem.bridge_state_program"](finish),
        scalars=(nn, h, dt, boundary, gravity[0], gravity[1], gravity[2]),
    )


def make_hex_step_bound(nn, h, geometry_n):
    return bind(_programs["model.tile_mpm_fem.hex_step_bound_program"](), scalars=(nn, h))


def make_scale_step(geometry_n, solver_n):
    return bind(_programs["model.tile_mpm_fem.scale_step_program"](), scalars=())


def make_unload(n, nc, h, mu, lam):
    return bind(_programs["model.tile_mpm_lite.unload_program"](), scalars=(nc, h, mu, lam))


def make_centers(cells, mu, lam):
    return bind(_programs["model.tile_mpm_lite.centers_program"](), scalars=(mu, lam))


def make_nodes(nn, h, dt, gravity, boundary):
    return bind(
        _programs["model.tile_mpm_lite.nodes_program"](),
        scalars=(nn, h, dt, gravity[0], gravity[1], gravity[2], boundary),
    )


def make_integrate(nn, h, dt, mu, lam, boundary):
    return bind(
        _programs["model.tile_mpm_lite.integrate_program"](),
        scalars=(nn, h, dt, mu, lam, boundary),
    )


def make_load_centers(nn, h):
    return bind(_programs["model.tile_mpm_lite.load_centers_program"](), scalars=(nn, h))


def make_load(n, nc, h, dt, volume_only=False):
    return bind(
        _programs["model.tile_mpm_lite.load_program"](volume_only), scalars=(nc, h, dt)
    )


def make_relax(n, mu, lam, alpha):
    return bind(_programs["model.tile_mpm_sand.relax_program"](), scalars=(mu, lam, alpha))


def make_refresh_tiles(cap, n, ni, tile, worlds, layout, preserve_csr=False):
    from vertex_lab.aot.dispatch import bind

    size = 1 << (2 * cap - 1).bit_length()
    jobs = (n + tile) // tile
    if n <= 1024 or preserve_csr:
        jobs = max(jobs, min((size + tile - 1) // tile, max(1, 128 // worlds)))
    return bind(
        _programs[
            "contact.tile_nonlocal_refresh."
            + ("reuse_" if preserve_csr else "")
            + "refresh_tiles_program"
        ](tile),
        views={0: (worlds, ni), 1: (worlds, n + 1)},
        scalars=(jobs,),
    )


def make_refresh_scan(cap, n, ni, tile, worlds, preserve_csr=False):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs[
            "contact.tile_nonlocal_refresh."
            + ("reuse_" if preserve_csr else "")
            + "refresh_scan_program"
        ](),
        views={0: (worlds, ni), 1: (worlds, 3)},
        scalars=(cap,),
    )


def make_refresh_scatter(cap, layout, n, ni, tile, worlds, preserve_csr=False):
    from vertex_lab.aot.dispatch import bind

    jobs = max(1, (n + tile - 1) // tile)
    if n <= 1024 or preserve_csr:
        jobs = max(jobs, min((cap + tile - 1) // tile, max(1, 128 // worlds)))
    return bind(
        _programs[
            "contact.tile_nonlocal_refresh."
            + ("reuse_" if preserve_csr else "")
            + "refresh_scatter_program"
        ](tile),
        scalars=(jobs,),
    )


def make_outer_finish(worlds, n, ni, nf, cap, planes, layout, threads):
    return _programs["solver.tile_outer_finish.outer_finish_program"](
        threads, bool(layout[Field.shape_geometry])
    )


def make_parallel_dat(worlds, n, ni, nf, cap, prepare=False, pairs=32):
    return _programs["contact.tile_parallel_dat.parallel_dat_program"](prepare, pairs)


def make_final_dat(cap, n, nf, ni, pairs, worlds):
    return _programs["contact.tile_parallel_dat.final_dat_program"](pairs)


def make_plane_table():
    return _programs["assembly.tile_plane_store.plane_table_program"]()


def make_plane_count():
    return _programs["assembly.tile_plane_store.plane_count_program"]()


def make_state(n, ni, nf, mode, tile=256, worlds=1):
    from vertex_lab.aot.dispatch import bind

    shapes = (
        ((worlds, ni), (worlds, nf))
        + ((worlds, n, 3),) * 5
        + ((worlds, n), (worlds, 3))
    )
    return bind(
        _programs["solver.tile_runtime.state_program"](mode, tile),
        views=dict(enumerate(shapes)),
    )


def make_prediction_membership(worlds,n,ni,cap,clear):
    return bind(_programs["solver.tile_runtime.prediction_membership_program"](clear),scalars=(cap,max(1,min((max(n,cap)+127)//128,128//worlds)),))


def make_health(n, cap, tile=256, worlds=1):
    from vertex_lab.aot.dispatch import bind

    shapes = (
        (worlds, n, 3),
        (worlds, n, 3),
        (worlds, cap, 3),
        (worlds, cap),
        (worlds, 3),
    )
    return bind(
        _programs["solver.tile_runtime.health_program"](tile), views=dict(enumerate(shapes))
    )


def make_group_query(
    cache_cap,
    cap,
    interleave,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    node_offset,
    tile,
    total_nodes,
    worlds,
    tight_leaves=False,
    query_vertices=None,
    query_ids=None,
):
    from vertex_lab.aot.dispatch import argument_names

    kernel = _programs["contact.tile_search_cache.group_query_program"](
        kind, tight_leaves, tile
    )
    planned = "QueryIds" in argument_names(kernel)
    if planned and query_ids is None:
        raise ValueError("BVH query requires prepared primitive IDs")
    result = bind(
        kernel,
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, n, 3),
            4: (worlds, 3),
            5: (worlds, cap, 2),
            6: (worlds, 14),
            7: (worlds, nn, 4),
            8: (worlds, nn, 2, 3),
        },
        scalars=(
            (n if query_vertices is None else query_vertices) if kind == 0 else ne,
            node_offset,
        )
        + ((query_ids,) if planned else ()),
    )

    result.leaf_pairs = kind == 1 and "QueryLeafPairs" in argument_names(kernel)
    return result


def make_group_pair_filter(
    cache_cap,
    cap,
    groups,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    tile,
    total_nodes,
    triangles,
    worlds,
    tight_leaves=False,
):
    jobs = max(1, ((n if kind == 0 else ne) + tile - 1) // tile)
    from vertex_lab.aot.dispatch import argument_names

    kernel = _programs["contact.tile_search_cache.group_pair_filter_program"](kind, tile)
    result = bind(
        kernel,
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, n, 3),
            4: (worlds, 3),
            5: (worlds, cap, 2),
            6: (worlds, 14),
            7: (worlds, nn, 4),
            8: (worlds, nn, 2, 3),
        },
        scalars=(jobs, triangles)
        + ((int(tight_leaves),) if "tight_leaves" in argument_names(kernel) else ()),
    )

    result.leaf_pairs = kind == 1 and "tight_leaves" in argument_names(kernel)
    return result


def make_query_grow(kind, leaves, n, ni, nn, node_offset, tile, total_nodes, worlds):
    return bind(
        _programs["contact.tile_search_cache.query_grow_program"](kind, tile),
        views={
            0: (worlds, ni),
            1: (worlds, n, 3),
            2: (worlds, nn, 4),
            3: (worlds, leaves),
            5: (worlds, nn, 2, 3),
        },
        scalars=(node_offset,),
    )


def make_query_refit(count, kind, leaf, n, nf, ni, nn, tile, worlds):
    return bind(
        _programs["contact.tile_search_cache.query_refit_program"](kind, leaf, tile),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, nn, 4),
            4: (worlds, count),
            5: (worlds, nn, 2, 3),
        },
    )


def make_guard_tiles(worlds, n, force=False, tile=256):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_search_guard.guard_tiles_program"](tile),
        views={0: (worlds, n, 3), 2: (worlds, 14)},
        scalars=(int(force),),
    )


def make_coverage_publish(force, groups, n, ni, tile, worlds):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_search_guard.coverage_publish_program"](),
        views={0: (worlds, 14)},
        scalars=(int(force),),
    )


class CacheGuard:
    def __init__(self, worlds, n, partial, force=False, tile=256, *, integers):
        self.integers = integers
        self.partial = partial
        self.tiles = make_guard_tiles(worlds, n, force, tile)

    def __call__(self, q, anchor, settings, saved, dirty, control, slack):
        self.tiles(
            q,
            anchor,
            settings,
            saved,
            dirty,
            control,
            self.partial,
            slack,
            self.integers,
        )
        self.publish(settings, saved, control, self.partial)


def make_refit(n, ni, nf, nn, count, kind, leaf, tile=128, worlds=1):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.tile_spatial.refit_program"](kind, leaf, tile),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, nn, 4),
            4: (worlds, count),
            5: (worlds, nn, 2, 3),
        },
    )


def make_vertex_complete(
    layout,
    mode,
    n,
    nf,
    ni,
    planes,
    tile,
    worlds,
    update_search=True,
    plane_predict=False,
):
    kernel = _programs["solver.tile_vertex_complete.vertex_complete_program"](
        mode, tile, update_search, plane_predict, bool(layout[Field.shape_geometry])
    )

    def launch(*args):
        values = list(args)
        values[19] = values[19].view(worlds, 14)
        kernel(*values)

    return launch


def make_predict_planes(layout, n, nf, ni, planes, swept, tile, worlds):
    return bind(
        _programs["solver.tile_vertex_complete.predict_planes_program"](swept, tile),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, n, 3),
            4: (worlds, n, 3),
            5: (worlds, n, 3),
            6: (worlds, n, 3),
            7: (worlds, n),
            8: (worlds, 3),
        },
    )


def retained_make_prediction_geometry(
    cache_cap,
    cap,
    kind,
    n,
    nf,
    ni,
    tile,
    worlds,
    dat_cap,
    bodies=0,
    fused=False,
    cached_projection=False,
    layout=None,
):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.retained_dat.tile_contact_geometry.prediction_geometry_program"](
            kind,
            tile,
            fused,
            cached_projection,
            True,
            bool(layout[Field.shape_geometry]),
        ),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, 3),
            4: (worlds, cap, 2),
            5: (worlds, 14),
            10: (worlds, 14),
        },
    )


def retained_make_geometry_dat(worlds, n, ni, nf, cap, tile=128):
    return _programs["contact.retained_dat.tile_dat_geometry.geometry_dat_program"](tile)


def retained_make_group_commit(
    worlds, n, ni, cap, groups, triangles, nodes, wide=False, tile=128
):
    return bind(
        _programs["contact.retained_dat.tile_grouped_cache.group_commit_program"](wide, tile),
        views={0: (worlds, ni)},
        scalars=(retained__group_jobs(n, cap, tile, worlds), triangles),
    )


def retained_make_group_prefix(worlds, groups, tile=256):
    return _programs["contact.retained_dat.tile_grouped_cache.group_prefix_program"](tile)


def retained_make_group_scatter(
    worlds, n, cap, groups, wide=False, tile=128, *, ni, triangles
):
    return bind(
        _programs["contact.retained_dat.tile_grouped_cache.group_scatter_program"](wide, tile),
        views={0: (worlds, ni)},
        scalars=(retained__group_jobs(n, cap, tile, worlds), triangles),
    )


def retained_make_group_filter(
    worlds, n, ni, cap, groups, triangles, wide=False, tile=128, analytic=False
):
    return bind(
        _programs["contact.retained_dat.tile_grouped_cache.group_filter_program"](
            wide, tile, analytic=analytic
        ),
        views={0: (worlds, ni), 1: (worlds, n, 3), 2: (worlds, 14), 11: (worlds, 14)},
        scalars=(retained__group_jobs(n, cap, tile, worlds), triangles),
    )


def retained_make_group_prefix_tiles(worlds, groups, tile=256):
    return _programs["contact.retained_dat.tile_grouped_cache.group_prefix_tiles_program"](tile)


def retained_make_group_prefix_offsets(worlds, groups, tile=256, *, capacity):
    return bind(
        _programs["contact.retained_dat.tile_grouped_cache.group_prefix_offsets_program"](tile),
        scalars=(capacity,),
    )


def retained__group_jobs(n, cap, tile, worlds):
    jobs = max(1, (n + tile - 1) // tile)
    jobs = max(jobs, min((cap + tile - 1) // tile, max(1, 128 // worlds)))
    return jobs


def retained_make_parallel_dat(worlds, n, ni, nf, cap, prepare=False, pairs=32):
    return _programs["contact.retained_dat.tile_parallel_dat.parallel_dat_program"](
        prepare, pairs
    )


def retained_make_final_dat(cap, n, nf, ni, pairs, worlds):
    return _programs["contact.retained_dat.tile_parallel_dat.final_dat_program"](pairs)


def retained_make_vectors(worlds, n, bodies, ni, nf, planes, mode, analytic=False):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.retained_dat.tile_relative_accept.vectors_program"](mode, analytic),
        scalars=(planes,),
    )


def retained_make_pairs(
    worlds, n, bodies, ni, nf, cap, prepare, cached_projection=False
):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.retained_dat.tile_relative_accept.pairs_program"](
            prepare, cached_projection
        ),
        scalars=(min((cap + 127) // 128, max(8, 128 // worlds)),),
    )


def retained_make_initialize():
    return _programs["contact.retained_dat.tile_initialize.initialize_program"]()


def retained_make_relax_count():
    return _programs["contact.retained_dat.tile_relative_accept.relax_count_program"]()


def retained_make_relax(worlds, n, bodies, ni, nf, cap):
    return _programs["contact.retained_dat.tile_relative_accept.relax_program"]()


def retained_make_prepare(
    worlds,
    n,
    bodies,
    ni,
    original_ni,
    nf,
    planes,
    threads,
    empty_mesh=False,
    analytic=False,
):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.retained_dat.tile_relative_accept.prepare_program"](
            threads, empty_mesh, analytic
        ),
        scalars=(planes,),
    )


def retained_make_group_query(
    cache_cap,
    cap,
    interleave,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    node_offset,
    tile,
    total_nodes,
    worlds,
    curved=False,
    query_vertices=None,
    query_plan=None,
    analytic=False,
):
    """Bind runtime scene extents to a fixed per-world traversal program."""
    kernel = _programs["contact.retained_dat.tile_search_cache.group_query_program"](
        kind, curved, tile, analytic=analytic
    )
    # Old installed artifacts remain valid numerical references; the new ABI
    # consumes topology data without a runtime compiler or alternate search.
    from vertex_lab.aot.dispatch import argument_names

    planned = "QueryPlan" in argument_names(kernel)
    if planned and query_plan is None:
        raise ValueError("Planned query requires immutable topology descriptors")
    extra = (query_plan,) if planned else ()
    shapes = {
        0: (worlds, ni),
        1: (worlds, nf),
        2: (worlds, n, 3),
        3: (worlds, n, 3),
        4: (worlds, 3),
        5: (worlds, cap, 2),
        6: (worlds, 14),
        7: (worlds, nn, 4),
        8: (worlds, nn, 2, 3),
        19: (worlds, 14),
    }

    def launch(*args):
        values = list(args)
        for i, shape in shapes.items():
            values[i] = values[i].view(shape)
        kernel(
            *values,
            (n if query_vertices is None else query_vertices) if kind == 0 else ne,
            node_offset,
            *extra,
        )

    launch.leaf_pairs = kind == 1 and "QueryLeafPairs" in argument_names(kernel)
    return launch


def retained_make_group_pair_filter(
    cache_cap,
    cap,
    groups,
    kind,
    n,
    ne,
    nf,
    ni,
    nn,
    tile,
    total_nodes,
    triangles,
    worlds,
    search_delta=None,
    analytic=False,
):
    jobs = max(1, ((n if kind == 0 else ne) + tile - 1) // tile)
    if n <= 1024:
        jobs = max(jobs, min((cache_cap + tile - 1) // tile, max(1, 128 // worlds)))
    from vertex_lab.aot.dispatch import argument_names

    kernel = _programs["contact.retained_dat.tile_search_cache.group_pair_filter_program"](
        kind, tile, analytic=analytic
    )
    extra = (search_delta,) if "SearchDelta" in argument_names(kernel) else ()
    if extra and search_delta is None:
        raise ValueError(
            "Symmetric EE filtering requires the current search displacement"
        )
    result = bind(
        kernel,
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, n, 3),
            4: (worlds, 3),
            5: (worlds, cap, 2),
            6: (worlds, 14),
            7: (worlds, nn, 4),
            8: (worlds, nn, 2, 3),
            21: (worlds, 14),
        },
        scalars=(jobs, triangles) + extra,
    )

    result.leaf_pairs = kind == 1 and "SearchDelta" in argument_names(kernel)
    return result


def retained_make_query_grow(
    kind,
    leaves,
    n,
    ni,
    nn,
    node_offset,
    tile,
    total_nodes,
    worlds,
    depth,
    curved=False,
    aggregate=True,
    analytic=False,
):
    return bind(
        _programs[
            "contact.retained_dat.tile_search_cache.query_grow_warp_program"
            if aggregate
            else "contact.retained_dat.tile_search_cache.query_grow_program"
        ](kind, tile, curved, analytic=analytic),
        views={
            0: (worlds, ni),
            1: (worlds, n, 3),
            2: (worlds, nn, 4),
            3: (worlds, leaves),
            5: (worlds, nn, 2, 3),
        },
        scalars=(node_offset,),
    )


def retained_make_query_refit(
    count, kind, leaf, n, nf, ni, nn, tile, worlds, curved=False, analytic=False
):
    return bind(
        _programs["contact.retained_dat.tile_search_cache.query_refit_program"](
            kind, leaf, tile, curved, analytic=analytic
        ),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, nn, 4),
            4: (worlds, count),
            5: (worlds, nn, 2, 3),
        },
    )


def retained_make_query_grow_small(
    kind,
    leaves,
    n,
    ni,
    nn,
    node_offset,
    tile,
    total_nodes,
    worlds,
    depth,
    curved=False,
    level_lengths=None,
    analytic=False,
):
    import torch

    lengths = tuple(level_lengths) if level_lengths is not None else (nn,) * depth
    ranges = torch.tensor(
        [(count, sum(lengths[:level])) for level, count in enumerate(lengths)],
        dtype=torch.int32,
        device="cuda",
    )
    return bind(
        _programs["contact.retained_dat.tile_search_cache.query_grow_small_program"](
            kind, curved, level_lengths is not None, analytic=analytic
        ),
        views={
            0: (worlds, ni),
            1: (worlds, n, 3),
            2: (worlds, nn, 4),
            3: (worlds, leaves),
            5: (worlds, nn, 2, 3),
        },
        scalars=(ranges, node_offset),
    )


def retained_make_guard_tiles(
    worlds, n, force=False, tile=256, dynamic_radius=True, curved=False, analytic=False
):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.retained_dat.tile_search_guard.guard_tiles_program"](
            tile, curved, analytic
        ),
        views={0: (worlds, n, 3), 1: (worlds, n, 3), 6: (worlds, 14)},
        scalars=(int(force), int(dynamic_radius)),
    )


class retained_CacheGuard:
    def __init__(
        self,
        worlds,
        n,
        partial,
        curve,
        force=False,
        tile=256,
        curved=False,
        *,
        integers,
        scalars,
        pose,
        body_motion,
        analytic=False,
    ):
        self.geometry = (scalars, pose, body_motion)
        self.integers = integers
        self.partial = partial
        self.curve = curve
        self.tiles = retained_make_guard_tiles(
            worlds, n, force, tile, curved=curved, analytic=analytic
        )

    def __call__(
        self,
        q,
        d,
        delta,
        motion,
        cached_motion,
        anchor,
        settings,
        saved,
        dirty,
        control,
        slack,
    ):
        self.tiles(
            q,
            d,
            delta,
            motion,
            cached_motion,
            anchor,
            settings,
            saved,
            dirty,
            control,
            self.partial,
            slack,
            self.curve,
            self.integers,
            *self.geometry,
        )
        self.publish(settings, saved, control, self.partial)


def retained_make_refit(
    n, ni, nf, nn, count, kind, leaf, tile=128, worlds=1, curved=False, analytic=False
):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.retained_dat.tile_spatial.refit_program"](
            kind, leaf, tile, curved, analytic=analytic
        ),
        views={
            0: (worlds, ni),
            1: (worlds, nf),
            2: (worlds, n, 3),
            3: (worlds, nn, 4),
            4: (worlds, count),
            5: (worlds, nn, 2, 3),
        },
    )


def retained_make_reset(worlds, ni, cap, reset_sizes=True):
    return _programs["contact.retained_dat.integration.reset_program"](reset_sizes)


def retained_make_header(worlds, ni, cap):
    from vertex_lab.aot.dispatch import bind

    return bind(_programs["contact.retained_dat.integration.header_program"](), scalars=(cap,))


def retained_make_empty_refresh(worlds, n, ni, cap, layout):
    from vertex_lab.aot.dispatch import bind

    return bind(
        _programs["contact.retained_dat.integration.empty_refresh_program"](), scalars=(n, cap)
    )
