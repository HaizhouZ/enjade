"""Maintained whole-frame production cost ledger (no kernel-only speed claims).

Example:
  PYTHONPATH=src .venv/bin/python tests/performance/production_cost.py \
    --output results/production-cost/current.json
Use the identical --input for all Franka comparisons. Recording and model loading
are outside steady-state timing. A failed replay is saved but never ranked.
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from profile_scenes import ROOT, capture_operations, load_case

from enjade.aot.dispatch import runtime_library
from enjade.common import runtime as gpu
from enjade.common.packing import snapshot_storages
from enjade.model.scene import Model
from enjade.solver.runtime import Simulation, SimulationCfg


def source_identity():
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*")):
        if path.is_file() and path.suffix in (".py", ".h", ".cuh", ".cpp"):
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    manifest = runtime_library().directory / "manifest.json"
    return dict(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        source_sha256=digest.hexdigest(),
        artifact_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--case", default="franka_2fold")
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        help="Frozen model input for G1 or another isolated fixture",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--dat-max-passes", type=int, default=8)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=20)
    parser.add_argument(
        "--record",
        action="store_true",
        help="Separate correctness capture; not ranked as timing",
    )
    args = parser.parse_args()
    if min(args.repeats, args.chunk) < 1:
        parser.error("repeats and chunk must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.model:
        model = Model.load(args.model)
        metadata = dict(
            case=args.case,
            frames=args.frames or 250,
            dt=args.dt or 0.02,
            outer=20,
            inner=5,
            input_model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        )
        controller = None
    else:
        model, metadata, controller = load_case(args.case, args.input)
    frames = args.frames or metadata["frames"]
    dt = args.dt or metadata["dt"]
    options = dict(
        inner=metadata["inner"],
        residual_forwarding=True,
        dat_max_passes=args.dat_max_passes,
        linesearch=True,
        joint_dat=bool(model.joints),
        affine_bodies=True,
    )
    simulation = Simulation(
        model, cfg=SimulationCfg(dt=dt, sweeps=metadata["outer"], solver=options)
    )
    setup_seconds = time.perf_counter() - started
    operations = []
    started = time.perf_counter()
    with capture_operations(operations):
        run = simulation.capture_run(
            controller=controller, record=frames if args.record else 0
        )
    capture_seconds = time.perf_counter() - started
    saved = snapshot_storages(simulation.capture_tensors() + [run.state])
    samples, statuses = [], []
    repeats = 1 if args.record else args.repeats + 1
    for repeat in range(repeats):
        for dst, value in saved:
            dst.copy_(value)
        gpu.synchronize()
        for first in range(0, frames, args.chunk):
            count = min(args.chunk, frames - first)
            started = time.perf_counter()
            run.launch(count)
            gpu.synchronize()
            elapsed = 1000 * (time.perf_counter() - started)
            if repeat > 0:
                samples.append(
                    dict(repeat=repeat, first=first + 1, last=first + count, ms=elapsed)
                )
        status = run.result()
        statuses.append(status)
        print("production", repeat, status, flush=True)
        if status["error"] or status["completed"] != frames:
            break
    completed = all(s["error"] == 0 and s["completed"] == frames for s in statuses)
    ranked = completed and not args.record and len(statuses) == repeats
    ranges = {"all": (1, frames)}
    if args.case == "franka_2fold" and frames == 1260:
        ranges.update(first=(1, 600), second=(601, 1260), dense_release=(1081, 1260))
    groups = {}
    if ranked:
        for name, (first, last) in ranges.items():
            timings = []
            for repeat in range(1, repeats):
                selected = [
                    s
                    for s in samples
                    if s["repeat"] == repeat
                    and first <= s["first"]
                    and s["last"] <= last
                ]
                if (
                    sum(s["last"] - s["first"] + 1 for s in selected)
                    != last - first + 1
                ):
                    raise ValueError(
                        "Chunk boundaries must align with the reported frame ranges"
                    )
                timings.append(sum(s["ms"] for s in selected) / (last - first + 1))
            groups[name] = dict(median_ms=float(np.median(timings)), samples_ms=timings)
    stage_launches = {}
    for operation in operations:
        stage = operation["stage"]
        stage_launches[stage] = stage_launches.get(stage, 0) + 1
    report = dict(
        schema=1,
        identity=source_identity(),
        inputs=metadata,
        options=options,
        dt=dt,
        requested_frames=frames,
        outer=metadata["outer"],
        setup_seconds=setup_seconds,
        capture_seconds=capture_seconds,
        warmup_full_runs=0 if args.record else 1,
        repeats=args.repeats,
        recording=args.record,
        timing_valid=ranked,
        statuses=statuses,
        samples=samples,
        groups=groups,
        captured_stage_launches=stage_launches,
        scope="Entire GPU frame graph and launch/synchronization per chunk; no recording in ranked timing",
        physical_validation="Separate regression required; completion alone does not prove correct grasp or no jitter",
    )
    report["device"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    if args.record:
        trajectory = args.output.with_suffix(".npz")
        np.savez_compressed(
            trajectory, **{k: v.numpy() for k, v in run.records[0].items()}
        )
        report["trajectory"] = str(trajectory.resolve())
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(groups, indent=2), flush=True)
    if not completed:
        if options["joint_dat"]:
            block = simulation.solvers[0].joint_acceptance
            # Failure-only export, after the run has been excluded from timing.
            np.savez_compressed(
                args.output.with_suffix(".failure.npz"),
                **{
                    name: value.numpy()
                    for name, value in block.values.items()
                    if isinstance(value, gpu.Tensor)
                },
            )
        raise SystemExit("Failed production replay: report saved, timing excluded")


if __name__ == "__main__":
    main()
