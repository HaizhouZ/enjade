"""Summarize the bounded total-world × thread-count GPU scan."""

import hashlib
import json
from pathlib import Path
from local_counter_metrics import counters

rows = []
for worlds in (64, 128, 256):
    r = json.loads(Path(f"results/thread-tiles-check-{worlds}.json").read_text())
    assert r["worlds"] == worlds and r["allocated_worlds"] == 256
    for threads in (64, 128, 256):
        name = "direct-fp32" if threads == 128 else f"direct-t{threads}-fp32"
        prefix = (
            "results/storage-direct-fp32"
            if threads == 128
            else f"results/storage-directt{threads}-fp32"
        )
        resource = r["resources"][name]
        for ext, key in ((".cu", "source_sha256"), (".cubin", "cubin_sha256")):
            assert (
                hashlib.sha256(Path(prefix + ext).read_bytes()).hexdigest()
                == resource[key]
            )
        for e in r["fixed_local"][name]:
            assert e["max_abs"] == 0 and e["nonfinite"] == 0
        for e in r["one_sweep"][name]:
            for field in ("positions", "factors"):
                assert e[field]["max_abs"] == 0 and e[field]["nonfinite"] == 0
        ms = r["median_ms"][name]
        samples = r["samples_ms"][name]
        rows.append(
            dict(
                worlds=worlds,
                threads=threads,
                worlds_per_block=32,
                vertices_per_block=threads // 32,
                median_8_local_ms=ms,
                samples_ms=samples,
                sample_min_ms=min(samples),
                sample_max_ms=max(samples),
                aggregate_world_local_sweeps_per_second=worlds * 1000 / ms,
                registers=resource["registers"],
                local_bytes=resource["local_bytes"],
                shared_bytes=resource["static_shared_bytes"],
                register_limited_blocks_per_sm=65536 // (threads * 120),
                grid=r["grid_by_variant"][name],
                topology=r["tile_metadata"].get(name, {}),
                proposal_position_factor_max_error=0,
                source_sha256=resource["source_sha256"],
                cubin_sha256=resource["cubin_sha256"],
            )
        )
profile = {}
for threads in (64, 128):
    path = Path(f"results/direct-t{threads}-fp32-pipeline-64-c0-focused.csv")
    profile[f"64worlds_{threads}threads"] = (
        counters(path)
        if path.exists()
        else dict(
            unavailable="Application replay terminated by4GiB host reserve; partial capture rejected"
        )
    )
profile["256worlds_128threads"] = counters(
    "results/direct-w32-fp32-pipeline-256-c0-focused.csv"
)
result = dict(
    rows=rows,
    color0=profile,
    allocation="All cases retain256-world oracle/input allocation; grid.y2/4/8selects64/128/256active worlds. This is an active-work scan, not a memory footprint scan.",
    scope="Five alternating fixed-Q eight-color local timings per case; one full per-color local/DAT/apply quality check. Not complete-sweep timing or end-to-end throughput. FP32 and original laws/order unchanged.",
    limitations="Unlocked clocks/cache, substantial sample spread. Independent counter captures use observed-clock peak; do not interpret small median differences as stable optima. Active prefix has per-world varying materials but captured common geometry/contact topology.",
    adoption=False,
)
Path("results/thread-tiles-summary.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
p = Path("docs/records/world-pack-results.json")
r = json.loads(p.read_text())
r["thread_total_experiment"] = result
p.write_text(json.dumps(r, indent=2) + "\n")
print(json.dumps(result, indent=2))
