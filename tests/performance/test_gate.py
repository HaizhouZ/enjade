"""Paired, order-balanced GPU comparison. Never update a baseline on success."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import TypedDict

import numpy as np
import pytest


class Metrics(TypedDict):
    steps: int
    ms: float
    samples: list[float]
    allocated_bytes: int
    dt: float
    sweeps: int
    settings: str


class CaseReport(TypedDict):
    change_percent: float
    status: str
    ratios: list[float]
    max_error: dict[str, float]
    memory_warning: bool


def verdict(ratios: list[float]) -> str:
    if median(ratios) <= 1.03:
        return "pass"
    if len(ratios) < 9:
        return "repeat"
    # Under a 50/50 sign null, P(at least eight of nine) = 10/512.
    if median(ratios) > 1.05 and sum(x > 1.03 for x in ratios) >= 8:
        return "fail"
    return "warn"


def manifest(root: Path) -> dict[str, str]:
    native = root / "build/native"
    files = sorted(native.rglob("*.so"))
    if not files:
        raise FileNotFoundError(native)
    return {
        str(f.relative_to(native)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
    }


def measure(root: Path, folder: Path, long: bool) -> dict[str, Metrics]:
    native = root / "build/native"
    paths = [
        root / "src",
        Path(__file__).resolve().parents[1],
        root / "examples",
        os.environ.get("PYTHONPATH", ""),
    ]
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        VERTEX_NATIVE_DIR=str(native),
        VERTEX_KERNEL_LIBRARY=str(native / "artifacts"),
    )
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().with_name("measure.py")),
        str(folder),
    ]
    subprocess.run(cmd + (["long"] if long else []), cwd=root, env=env, check=True)
    return json.loads((folder / "metrics.json").read_text())


def compare(roots: dict[str, Path], out: Path, long: bool) -> None:
    info: dict[str, object] = {
        name: {"root": str(root), "aot": manifest(root)} for name, root in roots.items()
    }
    for name, root in roots.items():
        digest = hashlib.sha256()
        for f in sorted((root / "src").rglob("*.py")):
            digest.update(
                str(f.relative_to(root)).encode()
                + b"\0"
                + hashlib.sha256(f.read_bytes()).digest()
            )
        root_info = info[name]
        assert isinstance(root_info, dict)
        root_info["python_sha256"] = digest.hexdigest()
    info["device"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        text=True,
    )
    info["visible"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    (out / "inputs.json").write_text(json.dumps(info, indent=2))
    ratios: dict[str, list[float]] = {}
    report: dict[str, CaseReport] = {}
    for i in range(9):
        order = list(roots)[:: 1 if i % 2 == 0 else -1]
        pair = {k: measure(roots[k], out / f"{k}-{i}", long) for k in order}
        a, b = pair["base"], pair["candidate"]
        if not a or a.keys() != b.keys() or (i and ratios.keys() != a.keys()):
            raise ValueError("Incomplete workload set")
        for case, ref in a.items():
            cur = b[case]
            for key in ("dt", "settings", "sweeps", "steps"):
                if ref[key] != cur[key]:
                    raise ValueError(f"{case} changed {key}")
            for run in (ref, cur):
                if not all(
                    np.isfinite(t) and t > 0 for t in [run["ms"], *run["samples"]]
                ):
                    raise ValueError(f"{case} invalid timing")
            previous = report.get(case)
            errors = previous["max_error"] if previous else {}
            with (
                np.load(out / f"base-{i}/{case}.npz") as left,
                np.load(out / f"candidate-{i}/{case}.npz") as right,
            ):
                if set(left.files) != set(right.files):
                    raise ValueError(f"{case} changed state layout")
                for name in left.files:
                    if name.startswith("end-"):
                        # Velocities reconstructed from float32 position differences carry ULP / dt noise.
                        atol = 2e-6
                        if name.startswith("end-velocities-"):
                            x = left[name.replace("end-velocities-", "positions-")]
                            unit = (
                                float(np.spacing(np.float32(abs(x).max()))) / ref["dt"]
                            )
                            rms = float(
                                np.sqrt(
                                    np.mean(
                                        np.square(
                                            np.asarray(
                                                left[name] - right[name],
                                                dtype=np.float64,
                                            )
                                        )
                                    )
                                )
                            )
                            if rms > atol + unit:
                                raise ValueError(f"{case} {name} RMS drift {rms}")
                            # Bound a single trajectory separately from the ensemble.
                            atol += ref["steps"] * unit
                        errors[name] = max(
                            errors.get(name, 0),
                            float(abs(left[name] - right[name]).max()),
                        )
                        np.testing.assert_allclose(
                            left[name],
                            right[name],
                            rtol=2e-5,
                            atol=atol,
                            err_msg=case + name,
                        )
                    else:
                        np.testing.assert_array_equal(
                            left[name], right[name], err_msg=case + name
                        )
            samples = ratios.setdefault(case, [])
            samples.append(cur["ms"] / ref["ms"])
            report[case] = {
                "change_percent": round(100 * (median(samples) - 1), 2),
                "status": verdict(samples),
                "ratios": samples,
                "max_error": errors,
                "memory_warning": (previous["memory_warning"] if previous else False)
                or cur["allocated_bytes"]
                > max(0, ref["allocated_bytes"]) * 1.1 + 2**24,
            }
        (out / "summary.json").write_text(json.dumps(report, indent=2))
        print(i + 1, {k: v["change_percent"] for k, v in report.items()}, flush=True)
        if i >= 4 and all(v["status"] == "pass" for v in report.values()):
            break
    failed = [k for k, v in report.items() if v["status"] == "fail"]
    if failed:
        raise AssertionError(f"Performance regression: {failed}")


def test_gpu_performance(pytestconfig: pytest.Config, tmp_path: Path) -> None:
    base = os.getenv("ENJADE_PERF_BASE")
    long = bool(pytestconfig.getoption("--long"))
    out = pytestconfig.getoption("--perf-out") or tmp_path / "performance"
    out.mkdir(parents=True)
    if base:
        compare(
            {
                "base": Path(base).resolve(),
                "candidate": Path(__file__).resolve().parents[2],
            },
            out,
            long,
        )
    from diagnose import probe

    (out / "diagnostics.json").write_text(
        json.dumps(probe(), allow_nan=False, indent=2)
    )
