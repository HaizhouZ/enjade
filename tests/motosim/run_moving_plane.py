# ruff: noqa: E402
"""Run the authorized moving-plane experiment through unchanged scenario runners."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

sys.path[:0] = ["src", "scripts", "tests/motosim"]
from moving_plane_dat import IDENTITY, install


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("script", choices=["grasp", "motosim", "profile"])
    args, rest = ap.parse_known_args()
    install()
    import grasp_input

    save = grasp_input.save_run_config

    def save_experiment(*a, **kw):
        config = save(*a, **kw)
        config["implementation"]["dat_acceptance"] = IDENTITY
        config["implementation"]["moving_plane_source_sha256"] = hashlib.sha256(
            Path(__file__).with_name("moving_plane_dat.py").read_bytes()
        ).hexdigest()
        (Path(a[0]) / "run-config.json").write_text(json.dumps(config, indent=2) + "\n")
        return config

    grasp_input.save_run_config = save_experiment
    script = {
        "grasp": "scripts/simulate_dual_local_pcg.py",
        "motosim": "tests/motosim/run.py",
        "profile": "tests/motosim/profile_contact_optimization.py",
    }[args.script]
    output = (
        Path(rest[rest.index("--output") + 1])
        if args.script != "profile"
        else Path(rest[1])
    )
    sys.argv = [script, *rest]
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        if output.exists():
            meta = dict(
                dat_acceptance=IDENTITY,
                production_acceptance=False,
                stages=2,
                contract="docs/contracts/dat-moving-plane-experiment.md",
                source_sha256=hashlib.sha256(
                    Path(__file__).with_name("moving_plane_dat.py").read_bytes()
                ).hexdigest(),
            )
            (output / "moving-plane-experiment.json").write_text(
                json.dumps(meta, indent=2) + "\n"
            )
            if (output / "run.json").exists():
                run = json.loads((output / "run.json").read_text())
                run["dat_acceptance"] = IDENTITY
                (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
