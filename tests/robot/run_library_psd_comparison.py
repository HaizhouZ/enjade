"""Run the library comparison serially, warming JIT before Nsight injection.

Preparation: sweep_membrane_psd.py prepare. Numerical gates:
check_library_psd.py for each structured candidate. Results are append-only;
completed reports are reused, incomplete output directories require inspection.
"""

import json
from pathlib import Path
import subprocess

ROOT = Path("results/library-psd-comparison")
METHODS = (
    "motosim-structured",
    "libuipc-analytic",
    "ipc-abs-analytic",
    "old-normal",
    "analytic",
)
PYTHON = ".venv/bin/python"


def command(args, log):
    print("RUN", " ".join(args), flush=True)
    with log.open("w") as stream:
        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=True)


def profiler(path):
    return [
        "nsys",
        "profile",
        "--trace=cuda",
        "--sample=none",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--cuda-graph-trace=node",
        "--force-overwrite=true",
        "-o",
        str(path),
    ]


def main():
    for name in METHODS:
        root = ROOT / name
        if name not in ("old-normal", "analytic"):
            assert json.loads((root / "verification.json").read_text())["passed"]
        common = [
            PYTHON,
            "tests/robot/replay_saved_grasp.py",
            "--source",
            str(root / "src"),
            "--dat-passes",
            "4",
            "--grasp-metrics",
            "--timing",
        ]
        if not (root / "run/report.json").exists():
            if not (root / "warmup/report.json").exists():
                command(
                    common + ["--output", str(root / "warmup"), "--frames", "1"],
                    root / "warmup.log",
                )
            command(
                profiler(root / "profile")
                + common
                + ["--output", str(root / "run"), "--profile-frame", "60"],
                root / "run.log",
            )
        report = json.loads((root / "run/report.json").read_text())
        assert report["frames"] == 204 and report["error"] is None, (
            name,
            report["error"],
        )
        print(
            "COMPLETE",
            name,
            {k: report[k] for k in ("frames", "grasp_passed", "peak_stretch")},
            flush=True,
        )
    for name in METHODS:
        root = ROOT / name
        if not (root / "precontact/report.json").exists():
            command(
                [
                    PYTHON,
                    "tests/robot/replay_membrane_precontact.py",
                    "--source",
                    str(root / "src"),
                    "--output",
                    str(root / "precontact"),
                ],
                root / "precontact.log",
            )
        print("PRECONTACT_COMPLETE", name, flush=True)
    for name in METHODS:
        root = ROOT / name
        common = [
            PYTHON,
            "tests/robot/profile_library_psd.py",
            "--source",
            str(root / "src"),
        ]
        if not (root / "material-profile.json").exists():
            command(
                common + ["--output", str(root / "material-warmup.json")],
                root / "material-warmup.log",
            )
            command(
                profiler(root / "material-profile")
                + common
                + ["--output", str(root / "material-profile.json")],
                root / "material-profile.log",
            )
        print("MATERIAL_COMPLETE", name, flush=True)
    command([PYTHON, "tests/robot/summarize_library_psd.py"], ROOT / "summarize.log")
    print("COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    main()
