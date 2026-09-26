"""Summarize fixed-256-world tile shapes; no simulation or profiler execution."""

import hashlib
import json
from pathlib import Path
from local_counter_metrics import counters


r = json.loads(Path("results/world-tiles-check-256.json").read_text())
rows = {}
for width in (32, 16, 8):
    name = "direct-fp32" if width == 32 else f"direct-w{width}-fp32"
    prefix = (
        "results/storage-direct-fp32"
        if width == 32
        else f"results/storage-directw{width}-fp32"
    )
    resource = r["resources"][name]
    for ext, key in ((".cu", "source_sha256"), (".cubin", "cubin_sha256")):
        assert (
            hashlib.sha256(Path(prefix + ext).read_bytes()).hexdigest() == resource[key]
        )
    for e in r["fixed_local"][name]:
        assert e["max_abs"] == 0 and e["nonfinite"] == 0
    for e in r["one_sweep"][name]:
        for field in ("factors", "positions"):
            assert e[field]["max_abs"] == 0 and e[field]["nonfinite"] == 0
    rows[str(width)] = dict(
        worlds_per_block=width,
        vertices_per_block=128 // width,
        median_8_local_ms=r["median_ms"][name],
        samples_ms=r["samples_ms"][name],
        resource=resource,
        grid=r["grid_by_variant"][name],
        topology=r["tile_metadata"].get(
            name,
            dict(
                descriptor_bytes=r["direct_setup"]["descriptor_bytes"],
                valid_incidence_slots=123576,
                total_incidence_slots=r["direct_setup"]["descriptor_bytes"] // 40,
            ),
        ),
        color0=counters(f"results/direct-w{width}-fp32-pipeline-256-c0-focused.csv"),
        proposal_position_factor_max_error=0,
    )
result = dict(
    worlds=256,
    precision="FP32",
    shapes=rows,
    scope="Five alternating eight fixed-Q local timings; all8 per-color proposal/DAT/position GPU checks. Color0 counters use four application-replay passes each, unlocked clock/cache. Not complete sweep timing or full simulation.",
    inference="Smaller world tiles retain118registers and four resident CTAs. They split one warp across2/4 vertices, increasing heterogeneous paths and address streams; measured instructions and padding are reported, not a separately isolated causal attribution.",
    adoption=False,
)
Path("results/world-tiles-summary.json").write_text(json.dumps(result, indent=2) + "\n")
p = Path("docs/records/world-pack-results.json")
doc = json.loads(p.read_text())
doc["world_tile_experiment"] = result
p.write_text(json.dumps(doc, indent=2) + "\n")
print(json.dumps(rows, indent=2))
