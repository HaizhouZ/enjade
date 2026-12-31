"""Run all 25 fixed GPU benchmarks from the local EnJade build."""

import argparse
import csv
import hashlib
import json
import math
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
G1 = HERE / "fixtures/throughput/g1.npz"
G1_SHA = "ccfaca3646fcc042c88a25d90e5f0ed872e9d5a4f4847f8facdccdceef3cc149"
G1_WINDOWS = [("same", n) for n in (1, 16, 64, 128, 256, 512)] + [("mixed", 128), ("stagger", 128)]


def read(path):
    return json.loads(path.read_text())


def replay(script, out, *options):
    cmd = [sys.executable, "-su", HERE / script, "--output", out, *options]
    with out.with_suffix(".log").open("w") as log:
        log.write(shlex.join(map(str, cmd)) + "\n")
        log.flush()
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
            for line in p.stdout:
                log.write(line)
                if "world-steps/s" in line:
                    print(line, end="")
            if p.wait():
                raise SystemExit(f"{script} failed. See {log.name}")


def diagnostic_signature(stats: object, previous: str | None = None) -> tuple[str, str]:
    """Keep a full digest. Recognize only a provably additive schema change."""
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    current = digest(stats)
    if previous is not None and previous != current:
        def prior_schema(item):
            if isinstance(item, list):
                return [prior_schema(v) for v in item]
            if isinstance(item, dict):
                return {k: prior_schema(v) for k, v in item.items()
                        if not (k == "contact_models" and "pcg" in item and isinstance(v, dict))}
            return item

        if digest(prior_schema(stats)) == previous:
            return current, "+contact_models"
    return current, ""


def signature(path, row, previous=None):
    """Hash arrays and diagnostics separately from timings and build metadata."""
    digest = hashlib.sha256()
    robot = row["scene"] == "franka"
    folders = [path / str(i) for i in range(int(row["worlds"]))] if robot else [path]
    for folder in folders:
        with np.load(folder / "trajectory.npz") as arrays:
            for key in sorted(arrays.files):
                x = arrays[key]
                digest.update(str((key, x.dtype, x.shape)).encode())
                digest.update(x.tobytes())
    if robot:
        data = read(path / "report.json")
        stats = [data[k] for k in ("transport", "execution_report", "dat", "status", "solver")]
    elif row["scene"] == "g1":
        stats = [read(path / name) for name in ("execution.json", "status.json", "dat.json")]
    else:
        stats = []
        for i in range(int(row["repeats"])):
            data = read(path / f"{i}.json")
            stats.append([data[k] for k in ("status", "warm", "final", "sha256")])
    return digest.hexdigest(), *diagnostic_signature(stats, previous)


def mesh_cases(out, reference_dir, joint_io):
    args = ["--compare", reference_dir] if reference_dir else []
    if joint_io:
        args.append("--joint-io")
    replay("throughput.py", out / "mesh", *args)
    with (out / "mesh/summary.csv").open() as f:
        for row in csv.DictReader(f):
            yield out / "mesh" / row["id"], row


def g1_cases(out, previous, joint_io, linesearch):
    if hashlib.sha256(G1.read_bytes()).hexdigest() != G1_SHA:
        raise ValueError(f"Changed G1 input: {G1}")
    for window, n in G1_WINDOWS:
        name = f"g1-{window}-{n}"
        path = out / name
        print(f"Running {name} ...")
        replay("maximal_scalar/shared_scenes.py", path, "g1", "--production-impact", G1,
               "--outer", "5", "--inner", "10", "--worlds", str(n),
               *([] if linesearch else ["--impact-no-linesearch"]),
               "--inner-rtol", "1e-4", "--outer-speed", ".01", "--g1-primitive-motion",
               "--g1-window", window, "--check-replicas", *(["--joint-io"] if joint_io else []))
        execution = read(path / "execution.json")
        # Only the batch allocation varies. Keep the full on-disk signature.
        for report in execution:
            del report["share"], report["concurrent"]
        status = read(path / "status.json")
        clocks = status.get("worlds", [status])
        if len(clocks) != n or any(c["completed"] != 100 or c["error"] or c["remaining"] for c in clocks):
            raise RuntimeError(f"{name}: incomplete clocks")
        dat = read(path / "dat.json")
        if len(execution) != n:
            raise RuntimeError(f"{name}: missing world reports")
        if n == 1:
            single = execution
            single_dat = dat
        if execution != single * n or dat != single_dat or dat["final_dual"][0]:
            raise RuntimeError(f"{name}: unexpected solver counts or DAT status")
        timing = read(path / "timing.json")
        if previous:
            config, old = (read(base / name / "run.json") for base in (out, previous))
            for key in ("frames", "settings", "contact_form", "dt", "worlds", "outer", "freeze_friction_limit"):
                if config[key] != old[key]:
                    raise ValueError(f"{name}: changed comparison setting {key}")
            prior = read(previous / name / "timing.json")
            if any(timing.get(k) != prior.get(k) for k in ("window", "measured", "offsets")):
                raise ValueError(f"{name}: changed timing window")
        yield path, dict(id=name, scene="g1", worlds=n, clock="gpu", early=True,
                         frames=timing.get("measured", 100), fps=timing["world_steps_s"],
                         p95_ms=timing.get("p95_ms", ""))


def check_results(summary: Path, expected: set[str], max_regression: float | None) -> None:
    """Check every workload independently, without averaging across scenes."""
    with summary.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected) or {r["id"] for r in rows} != expected:
        raise SystemExit("Incomplete benchmark inventory")
    errors, declines = [], []
    for row in rows:
        mode = "early" if row["early"] == "True" else "fixed"
        label = f"{row['scene']} {row['id']} (n={row['worlds']}, {mode})"
        if row["matches"] == "False":
            errors.append(label)
        if row["change_pct"] and float(row["change_pct"]) < 0:
            declines.append((float(row["change_pct"]), label))
    if declines:
        print("Throughput below reference:")
        for pct, label in sorted(declines):
            print(f"  {pct:+7.2f}%  {label}")
    if errors:
        raise SystemExit("Changed trajectories or solver records: " + ", ".join(errors))
    if max_regression is not None and any(
        -pct > max_regression and not math.isclose(-pct, max_regression, rel_tol=0, abs_tol=1e-12)
        for pct, _ in declines
    ):
        raise SystemExit(f"Throughput regression exceeded {max_regression:g}%")
    print(f"Completed {len(rows)} cases")


def main():
    parser = argparse.ArgumentParser(prog="./benchmark", description=__doc__)
    parser.add_argument("--joint-io", action=argparse.BooleanOptionalAction, default=True,
                        help="Use hybrid joint buffers on articulated cases (default on)")
    parser.add_argument("--g1-linesearch", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable G1 trial line search (default on)")
    parser.add_argument("--suite", choices=("all", "mesh", "g1"), default="all",
                        help="17 cloth/Franka cases, 8 G1 cases or both (default)")
    parser.add_argument("--output", type=Path, help="New directory (default results/benchmark-<time>-<id>)")
    parser.add_argument("--compare", type=Path, help="Previous ./benchmark output with the requested cases")
    parser.add_argument("--max-regression", type=float, metavar="PCT",
                        help="Fail if any case loses more than PCT percent throughput vs --compare")
    parser.add_argument("--build", action="store_true", help="Rebuild the configured build/cmake first")
    args = parser.parse_args()
    previous = args.compare.resolve() if args.compare else None
    if args.max_regression is not None and (not previous or not 0 <= args.max_regression < 100):
        parser.error("--max-regression requires --compare and a percentage in [0, 100)")
    required = set()
    if args.suite != "g1":
        required.update(c["id"] for c in read(HERE / "fixtures/throughput/baseline.json")["cases"])
    if args.suite != "mesh":
        required.update(f"g1-{w}-{n}" for w, n in G1_WINDOWS)
    mesh_reference = previous / "mesh" if previous else None
    if previous:
        if not (previous / "summary.csv").is_file():
            parser.error("comparison directory must contain summary.csv")
        with (previous / "summary.csv").open() as f:
            reference = {r["id"]: r for r in csv.DictReader(f)}
        if not required.issubset(reference):
            parser.error("comparison is missing cases: " + ", ".join(sorted(required - reference.keys())))
        if args.suite == "mesh" and (previous / "manifest.json").is_file():
            # Original throughput.py exports keep the raw arrays alongside their CSV.
            mesh_reference = previous
            for name in required:
                ref = reference[name]
                ref["trajectory"], ref["diagnostics"], _ = signature(previous / name, ref)
        for name in required:
            ref = reference[name]
            if not ref.get("trajectory") or not ref.get("diagnostics"):
                parser.error(f"{name}: missing trajectory or diagnostic hashes")
            if not math.isfinite(float(ref["fps"])) or float(ref["fps"]) <= 0:
                parser.error(f"{name}: invalid reference throughput")
    if args.build:
        subprocess.run(["cmake", "--build", ROOT / "build/cmake", "--parallel", "3"], check=True)
    for folder in ("artifacts", "pcg_artifacts"):
        if not (ROOT / "build/native" / folder / "manifest.json").is_file():
            parser.error(f"Missing build/native/{folder}/manifest.json. See docs/build.md")
    if args.output:
        out = args.output.resolve()
        if out.exists():
            parser.error(f"Output already exists: {out}")
        out.mkdir(parents=True)
    else:
        (ROOT / "results").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("benchmark-%Y%m%d-%H%M%S-"),
                                    dir=ROOT / "results"))
    print(f"Results: {out}")
    info = dict(suite=args.suite, joint_io=args.joint_io, g1_linesearch=args.g1_linesearch,
                python=sys.executable, max_regression=args.max_regression,
                compare=str(previous) if previous else None,
                started=datetime.now().astimezone().isoformat())
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    fields = "id scene worlds early clock frames fps p95_ms min_lift_mm max_drift_mm".split()
    checks = ["trajectory", "diagnostics"]
    suites = []
    if args.suite != "g1":
        suites.append(mesh_cases(out, mesh_reference, args.joint_io))
    if args.suite != "mesh":
        suites.append(g1_cases(out, previous, args.joint_io, args.g1_linesearch))
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields + ["reference_fps", "change_pct", "matches"] + checks + ["schema_change"])
        writer.writeheader()
        for suite in suites:
            for path, data in suite:
                row = {k: data.get(k, "") for k in fields}
                name, fps = row["id"], float(row["fps"])
                prior = reference[name]["diagnostics"] if previous else None
                row["trajectory"], row["diagnostics"], row["schema_change"] = signature(path, data, prior)
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError(f"{name}: invalid throughput")
                if row["scene"] == "g1":
                    if row["worlds"] == 1:
                        single_hash = row["trajectory"]
                    elif row["trajectory"] != single_hash:
                        raise RuntimeError(f"{name}: trajectory differs from single-world replay")
                detail = ""
                if previous:
                    ref = reference[name]
                    pct = 100 * (fps / float(ref["fps"]) - 1)
                    diff = [k for k in checks if ref[k] != row[k]
                            and not (k == "diagnostics" and row["schema_change"])]
                    row.update(reference_fps=ref["fps"], change_pct=pct, matches=not diff)
                    detail = f"{pct:+7.1f}%  " + ("changed " + ", ".join(diff) if diff else "matched")
                    if row["schema_change"]:
                        detail += "  schema " + row["schema_change"]
                writer.writerow(row)
                f.flush()
                if previous or row["scene"] == "g1":
                    print(f"{name:<20} {fps:10.1f} world-steps/s  {row['clock']:4} {detail}".rstrip())
    print(f"Summary: {out / 'summary.csv'}")
    check_results(out / "summary.csv", required, args.max_regression)


if __name__ == "__main__":
    main()
