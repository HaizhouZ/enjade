"""Validate the complete hybrid AOT inventory before loading native modules."""
import hashlib
import json
from pathlib import Path


def verify_hybrid_inventory(directory, ordinary, architecture):
    directory = Path(directory)
    names = {
        "component": ("component_parallel", "grouped_components", "expand_source", "publish_component",
                      "publish_grouped", "initialize_precise", "certify_live", "merge_status", "initialize_scalar_candidate", "publish_scalar"),
        "global_simplex": ("global_simplex", "scalar_global_simplex", "scalar_route"),
        "subset_simplex": ("subset_simplex",),
        "search": tuple(f"{name}_{kind}_{suffix}_{analytic}" for kind in (0, 1)
                        for name, suffix in (("refit", "true_128_true"),
                                             ("group_query", "true"),
                                             ("query_grow_small", "true"))
                        for analytic in ("false", "true")),
        "assembly": ("decompose_modes", "prepare", "joint_rows", "select_endpoints", "endpoint_rows", "analytic_endpoint_rows", "analytic_plane_inputs", "analytic_plane_rows", "analytic_support_jobs", "select_analytic_endpoints",
                     "pack_owner", "pack_analytic_owner", "prepare_objective", "restore_mm", "accept_spatial", "append_scalar", "scalar_sparse"),
        "screening": ("scalar_corner_gate", "upper_corner", "upper_fallback_gate", "large_screen_gate", "propagate",
                      "large_certificate_gate", "admission_gate", "mark_violated",
                      "reset_leaders", "compose_selected", "check_all_rows", "predict_start", "predict_setup",
                      "predict_dual", "predict_primal"),
        "batch_admission": ("prepare_sparse_rows", "prepare_scalar_rows", "check_upper_corner", "close_movable_columns", "compact_columns",
                            "select_and_compact_rows", "decode_component_rows", "join_component_rows",
                            "plan_component_groups", "gather_component_columns", "compact_working_rows",
                            "live_price", "live_nominate", "live_pairs", "restrict_components", "live_pack", "live_gate",
                            "classify_prepared", "measure_components", "subset_initial_rows", "subset_mark_movable", "subset_check_missing",
                            "compact_subset_rows", "subset_route", "subset_publish"),
    }
    manifest_path = directory / "hybrid_dat_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Missing CuTe hybrid DAT inventory; build the hybrid_dat_kernels CMake target")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or manifest.get("architecture") != architecture:
        raise RuntimeError("CuTe hybrid DAT inventory has an incompatible ABI or GPU architecture")
    inventory = manifest.get("modules")
    if not isinstance(inventory, dict) or set(inventory) != set(names):
        raise RuntimeError("Incomplete CuTe hybrid DAT module inventory")
    if ordinary.get("architecture") != manifest["architecture"]:
        raise RuntimeError("Ordinary and hybrid DAT AOT architectures disagree")
    kernels = ordinary.get("kernels", {})
    for name, entries in names.items():
        info = inventory[name]
        if not isinstance(info, dict) or info.get("file") != f"solver__hybrid_dat_{name}.so":
            raise RuntimeError(f"Missing CuTe hybrid DAT module {name} in inventory")
        path = directory / info["file"]
        if not path.is_file():
            raise RuntimeError(f"Missing CuTe hybrid DAT artifact: {path}")
        data = path.read_bytes()
        if len(data) != info.get("bytes") or hashlib.sha256(data).hexdigest() != info.get("sha256"):
            raise RuntimeError(f"CuTe hybrid DAT module {name} does not match its inventory")
        prefix = ("solver_hybrid_dat_assembly_" if name == "assembly" else
                  "solver_hybrid_dat_search_" if name == "search" else "solver_hybrid_dat_")
        exported = info.get("entries")
        if not isinstance(exported, list) or any(prefix + entry not in exported for entry in entries):
            raise RuntimeError(f"CuTe hybrid DAT module {name} is missing a required entry")
        matched = [entry for entry in kernels.values() if entry.get("file") == info["file"]]
        if (not matched or {entry.get("entry") for entry in matched} != set(exported)
                or any(entry.get("sha256") != info["sha256"] or entry.get("bytes") != info["bytes"]
                       for entry in matched)):
            raise RuntimeError(f"Ordinary AOT inventory is stale for hybrid DAT module {name}; rebuild cute_kernels")
