"""Execute the ported suite sequentially and retain failures alongside passes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from scenes import CASES


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--outer", type=int, default=20)
    ap.add_argument("--inner", type=int, default=5)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in a.cases:
        out = a.output / case
        with (a.output / f"{case}.log").open("w") as log:
            result = subprocess.run(
                [
                    sys.executable,
                    "tests/motosim/run.py",
                    case,
                    "--output",
                    str(out),
                    "--outer",
                    str(a.outer),
                    "--inner",
                    str(a.inner),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            if (out / "trajectory.npz").exists():
                audit = subprocess.run(
                    [sys.executable, "tests/motosim/audit.py", str(out)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                if a.render:
                    subprocess.run(
                        [sys.executable, "tests/motosim/render.py", str(out)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            else:
                audit = None
        rows.append(
            dict(
                case=case,
                solver_exit_code=result.returncode,
                audit_exit_code=None if audit is None else audit.returncode,
                passed=result.returncode == 0
                and audit is not None
                and audit.returncode == 0,
            )
        )
        (a.output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(rows[-1], flush=True)
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
