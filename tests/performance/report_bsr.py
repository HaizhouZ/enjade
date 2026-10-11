"""Report local-solve throughput from Nsight graph intervals, not GPU timers."""

import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(__doc__)
p.add_argument("root", type=Path)
a = p.parse_args()
selected = "upper_direct_fused_coeff_vector"
rows = []
for folder in ("final", "scale"):
    for path in sorted((a.root / folder).glob("*.timing.json")):
        timing = json.loads(path.read_text())
        case = path.name.removesuffix(".timing.json")
        checks = json.loads((path.parent / case / "checks.json").read_text())
        n, w = checks["soft_vertices"], checks["worlds"]
        variants = {}
        for label in checks["errors"]:
            ms = timing[f"measure/{label}/complete"]["median_ms"]
            variants[label] = dict(
                local_world_solves_per_second=1000 * w / ms,
                effective_vertex_actions_per_second=1000
                * w
                * n
                * checks["actions_per_solve"]
                / ms,
                complete_median_ms=ms,
            )
        ratios = {
            label: variants[label]["local_world_solves_per_second"]
            / variants["matrixfree"]["local_world_solves_per_second"]
            for label in variants
        }
        vectors = {}
        for label in (
            "full",
            "upper",
            "full_scalar_packed",
            "full_vector_packed",
            "full_coeff_vector",
            "upper_vector_packed",
            "upper_coeff_vector",
        ):
            ms = timing[f"measure/{label}/spmv"]["median_ms"]
            vectors[label] = dict(
                median_us=ms * 1000, vertex_actions_per_second=1000 * w * n / ms
            )
        errors = checks["errors"]
        rows.append(
            dict(
                group=folder,
                case=case,
                vertices=n,
                worlds=w,
                variants=variants,
                throughput_ratio=ratios,
                vectors=vectors,
                same_world_geometry=checks["world_geometry_bitwise_equal"],
                geometry_hash=checks["q_sha256"][0],
                max_action_soft_relative=max(
                    value.get("soft_relative", 0)
                    for values in errors.values()
                    for key, value in values.items()
                    if key.startswith("action")
                ),
                max_displacement_relative=max(
                    values["displacement"]["relative"] for values in errors.values()
                ),
                max_history_relative=max(
                    values["history"]["relative"] for values in errors.values()
                ),
            )
        )
for row in rows:
    siblings = [
        r
        for r in rows
        if r["group"] == row["group"]
        and r["case"].split("-w")[0] == row["case"].split("-w")[0]
        and r["worlds"] == 1
    ]
    if not siblings:
        continue
    one = siblings[0]
    row["scaling_efficiency"] = {
        label: row["variants"][label]["local_world_solves_per_second"]
        / one["variants"][label]["local_world_solves_per_second"]
        / row["worlds"]
        for label in ("matrixfree", selected)
    }
    if row["group"] == "final":
        assert row["geometry_hash"] == one["geometry_hash"]
(a.root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
for row in rows:
    b = row["variants"]["matrixfree"]["local_world_solves_per_second"]
    v = row["variants"][selected]["local_world_solves_per_second"]
    print(row["group"], row["case"], f"{b:.1f} -> {v:.1f} world-local/s; {v / b:.3f}x")
print(
    "Maximum errors",
    max(r["max_action_soft_relative"] for r in rows),
    max(r["max_displacement_relative"] for r in rows),
    max(r["max_history_relative"] for r in rows),
)
