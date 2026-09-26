"""Record isolated address and topology-load experiments from GPU evidence."""

import hashlib
import json
from pathlib import Path
from local_counter_metrics import counters

baseline = counters("results/direct-w32-fp32-pipeline-256-c0-focused.csv")
static = json.loads(Path("results/instruction-static.json").read_text())
variants = {}
for kind, name, prefix in (
    ("address", "direct-address-fp32", "storage-directaddress-fp32"),
    ("records", "direct-records-fp32", "storage-directrecords-fp32"),
):
    check = json.loads(Path(f"results/{kind}-check-256.json").read_text())
    resource = check["resources"][name]
    for ext, key in ((".cu", "source_sha256"), (".cubin", "cubin_sha256")):
        assert (
            hashlib.sha256(Path("results/" + prefix + ext).read_bytes()).hexdigest()
            == resource[key]
        )
    for e in check["fixed_local"][name]:
        assert e["max_abs"] == 0 and e["nonfinite"] == 0
    for e in check["one_sweep"][name]:
        for field in ("positions", "factors"):
            assert e[field]["max_abs"] == 0 and e[field]["nonfinite"] == 0
    c = counters(f"results/direct-{kind}-fp32-pipeline-256-c0-focused.csv")
    assert c["flops"] == baseline["flops"]
    old = check["median_ms"]["direct-fp32"]
    new = check["median_ms"][name]
    variants[kind] = dict(
        resources=resource,
        check=check,
        color0=c,
        median_time_reduction=1 - new / old,
        issued_reduction=1 - c["issued_million"] / baseline["issued_million"],
        baseline_median_8local_ms=old,
        median_8local_ms=new,
    )
r = dict(
    variants=variants,
    original_direct_color0=baseline,
    static_instruction_sites=static,
    scope="256independent-material worlds, native110 common geometry/topology/contact. Five alternating eight fixed-Q local timings per experiment; GPU proposals and one evolving local/DAT/apply sweep checked. No full-substep timing/dynamics or default adoption.",
    counter_scope="One color0 per candidate, four application-replay passes with file buffers. Baseline is the same saved direct binary/input, from an earlier capture. Clocks/cache unlocked; paired time samples establish bounded timing evidence, not cross-capture duration.",
    address_result="Instruction gate failed despite fewer registers. Signed bounded views101registers; unsigned diagnostic105registers increased static address instruction sites327to825. Neither adopted.",
    records_result="Topology-only layout [entry,vertex,12] stores10original int32 fields plus2alignment fields, replacing [entry,10,vertex]. Values, order and numerical buffers unchanged; rebuild with topology. Metadata size grows20%, no per-sweep repack. Check measured counters and sample variability before broader adoption.",
    outstanding=[
        "Half-peak and full throughput targets remain unmet",
        "Long dynamics/runtime integration not performed",
        "Residency remains four128-thread blocks for both candidates",
        "FP16 precision and automatic topology/material invalidation remain open",
    ],
    adoption=False,
)
Path("results/instruction-reduction-summary.json").write_text(
    json.dumps(r, indent=2) + "\n"
)
p = Path("docs/records/world-pack-results.json")
doc = json.loads(p.read_text())
doc["instruction_reduction_experiment"] = r
p.write_text(json.dumps(doc, indent=2) + "\n")
print(
    json.dumps(
        {
            k: {
                f: v[f]
                for f in (
                    "median_8local_ms",
                    "baseline_median_8local_ms",
                    "median_time_reduction",
                    "issued_reduction",
                    "color0",
                )
            }
            for k, v in variants.items()
        },
        indent=2,
    )
)
