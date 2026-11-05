"""Audit compiled joint-block kernels, including implicit library FP64 operations."""

import json
import re

from vertex_lab.aot.dispatch import artifact_directory


def main():
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    checked = []
    required = {
        "model.joint_block.path_program",
        "model.joint_block.coverage_program",
        "model.joint_block.rows_program",
        "model.joint_block.primitive_program",
        "model.joint_block.publish_program",
        "model.joint_block.propagate_program",
        "model.joint_block.finish_program",
        "contact.dat_refine.prepare_program",
        "contact.dat_refine.bounds_program",
        "contact.dat_refine.gather_program",
        "contact.dat_refine.scan_geometry_program",
        "contact.dat_search.dat_guard_tiles_program",
        "contact.dat_search.group_query_program",
        "contact.dat_search.group_pair_filter_program",
        "contact.dat_search.query_grow_warp_program",
        "solver.dual_state_local_pcg.dual_state_program",
    }
    for name, entry in manifest["kernels"].items():
        operation = entry.get("operation")
        if operation not in required:
            continue
        data = (directory / entry["file"]).read_bytes()
        assert b".entry " in data, f"Cannot inspect embedded PTX: {name}"
        assert not re.search(rb"\.f64\b", data), f"FP64 in generated kernel: {name}"
        checked.append(operation)
    assert required <= set(checked), required - set(checked)
    print(f"FP32 joint-block artifact audit: {len(checked)} kernels passed")


if __name__ == "__main__":
    main()
