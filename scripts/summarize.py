"""Verify the final evidence and write a compact, Git-friendly summary."""

from pathlib import Path
import hashlib
import json
import numpy as np
import tilelang
import torch

root = Path(__file__).resolve().parents[1]
read = lambda p: json.loads(p.read_text())
checks = {}
timings = {}
gains = {}
paired = {}
for f in [56, 110, 156]:
    c = read(root / f"results/final-check{f}/checks.json")
    assert c["lanes"] == 8 and c["blocks"] == 24 and c["threads"] == 256
    assert c["native_final_position_m"]["max_abs"] < 1e-7
    assert c["native_final_lambda_N"]["max_abs"] < 1e-5
    assert c["native_final_k"]["max_abs"] < 1e-4
    assert max(r["local_displacement_m"]["max_abs"] for r in c["colors"]) < 1e-7
    assert max(r["DAT_factor"]["max_abs"] for r in c["colors"]) < 5e-6
    assert all(v["max_abs"] == 0 for v in c["split_fused"].values())
    checks[f] = c
    t = read(root / f"results/final-latency{f}/summary.json")
    assert t["exact_variants"] and t["repeats"] == 501
    timings[f] = t
    gains[f] = 100 * (
        1
        - t["summary"]["fused_graph"]["gpu_us"]["p50"]
        / t["summary"]["split_graph"]["gpu_us"]["p50"]
    )
    samples = read(root / f"results/final-latency{f}/samples.json")
    a = [r["gpu_us"] for r in samples if r["method"] == "split_graph"]
    b = [r["gpu_us"] for r in samples if r["method"] == "fused_graph"]
    paired[f] = float(np.median(np.array(a) - b))
dat = read(root / "results/dat-checks.json")
assert len(dat) == 9 and sum(r["truncated"] > 0 for r in dat) == 7
resources = read(root / "results/final-resources/resources.json")
for row in resources:
    assert row["grid_blocks"] <= row["cooperative_grid_capacity"]
external = read(root / "data/native-probes/settings.json")["sources"]
for path, want in external.items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == want
sources = {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
    for folder in ["src", "scripts", "tests"]
    for p in (root / folder).rglob("*")
    if p.suffix in [".py", ".cuh"]
}
summary = dict(
    date="2026-09-24",
    scope="One prepared original sweep: 8 colors, per-color solve/DAT and final dual. Not a complete physical timestep.",
    environment=dict(
        tilelang=tilelang.__version__,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
    ),
    launch=dict(blocks=24, threads=256, lanes_per_vertex=8),
    checks=checks,
    DAT=dat,
    resources=resources,
    timings=timings,
    graph_p50_reduction_percent=gains,
    paired_median_saved_us=paired,
    external_sources_unchanged=external,
    experiment_sources=sources,
    limitations=[
        "No collision refresh/predictor/contact preparation/history packing in measured scope.",
        "No complete dynamic/grasp or changed-timestep validation.",
        "Desktop clocks and scheduling not locked; p99 is a sample statistic, not a deadline guarantee.",
        "Numerics are inline CUDA helpers; TileLang provides color/stage loops, work distribution and barriers.",
        "Both compared paths already keep local force/Hessian intermediates in registers; this is the incremental benefit of fusing across colors.",
    ],
)
(root / "docs/records/results.json").write_text(json.dumps(summary, indent=2) + "\n")
print(
    "Verified 24 native color checks, 3 exact split/fused sweeps, 9 DAT cases, 3 x 501 x 4 latency samples and cooperative residency."
)
for f in [56, 110, 156]:
    s = timings[f]["summary"]
    print(
        f,
        "split/fused graph p50",
        s["split_graph"]["gpu_us"]["p50"],
        s["fused_graph"]["gpu_us"]["p50"],
        "saved%",
        gains[f],
        "paired us",
        paired[f],
    )
