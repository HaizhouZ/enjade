"""Replay the recovered best BSR+burst path with all native nonlocal stages."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vertex_lab.burst import artifact_directory  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--worlds", default="1", help="Comma-separated replay counts; e.g. 1,8,16"
    )
    p.add_argument("--output", type=Path, default=ROOT / "results/burst-recovery")
    p.add_argument("--reuse-snapshot", action="store_true")
    args = p.parse_args()
    counts = [int(x) for x in args.worlds.split(",")]
    if not counts or min(counts) < 1 or max(counts) > 16:
        p.error("Recovery replay supports 1 to 16 worlds.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Templates are versioned; captures, binaries and measurements are disposable.
    shutil.copytree(
        Path(__file__).with_name("burst"),
        out,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    artifacts = artifact_directory()
    mapping = {
        "probe.so": "probe.so",
        "reused_burst.so": "reused/burst.so",
        "csr_burst.so": "csr-native/burst.so",
        "publish.so": "csr-live/publish.so",
        "direct.so": "csr-live/direct_contact_rows_sparse.so",
        "burst.so": "bsr-live/burst.so",
        "assemble.so": "bsr-live/assemble.so",
        "body-manifest.json": "bsr-live/body-manifest.json",
    }
    mapping.update(
        {
            f"body_fused_{mode}.so": f"bsr-live/body_fused_{mode}.so"
            for mode in ("trial_step", "anchor_bind", "anchor_accept")
        }
    )
    for src, dest in mapping.items():
        source = artifacts / src
        if not source.is_file():
            raise RuntimeError(
                "Build offline first: PYTHONPATH=src python -m vertex_lab.burst.build --with-reference"
            )
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (out / "extension").mkdir(exist_ok=True)
    library = ROOT / "src/vertex_lab/aot/artifacts"
    runner = [
        sys.executable,
        str(ROOT / "tests/performance/run_precompiled.py"),
        str(library),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    if not args.reuse_snapshot:
        subprocess.run(
            runner + [str(out / "capture_snapshot.py")], cwd=ROOT, env=env, check=True
        )
    elif not all(
        (out / file).is_file()
        for file in ("frozen.npz", "extension/state.pt", "extension/plan.pkl")
    ):
        raise RuntimeError("Missing recovery snapshot; omit --reuse-snapshot.")
    env.update(
        BURST_MULTI="1",
        BURST_LIVE="1",
        BURST_DIRECT="1",
        BURST_DIRECT_LIB="direct_contact_rows_sparse.so",
        BURST_FRAME="1",
        BURST_SYM="1",
        BURST_STATE_FUSION="1",
        BURST_RECOVERY_WORLDS=str(max(counts)),
        BURST_RECOVERY_COUNTS=args.worlds,
    )
    subprocess.run(
        runner + [str(out / "reused/capture.py")], cwd=ROOT, env=env, check=True
    )
    report = json.loads((out / "recovery.json").read_text())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
