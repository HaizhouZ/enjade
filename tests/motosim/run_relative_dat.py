# ruff: noqa: E402
"""Isolated relative-motion DAT experiment around unchanged scenario runners."""

import argparse
import json
from pathlib import Path
import runpy
import sys
import numpy as np

sys.path[:0] = ["src", "scripts", "tests/motosim"]
from vertex_lab.contact.retained_dat.owner import RetainedDAT
from vertex_lab.common.fields import Field


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("script", choices=["grasp", "motosim"])
    args, runner_args = parser.parse_known_args()
    if args.passes < 1:
        parser.error("positive passes required")
    original_init = RetainedDAT.__init__
    owners = []

    def initialize(self, *a, **kw):
        original_init(self, *a, **kw)
        self.relative_accept.passes = args.passes
        owners.append(self)

    RetainedDAT.__init__ = initialize
    output = Path(runner_args[runner_args.index("--output") + 1])
    script = (
        "scripts/simulate_dual_local_pcg.py"
        if args.script == "grasp"
        else "tests/motosim/run.py"
    )
    sys.argv = [script, *runner_args]
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        if output.exists():
            for number, owner in enumerate(owners):
                b = owner.batch
                if int(b.storage["count"][0, 2].item()) & 32:
                    ii = owner.dat_i[0].cpu().numpy()
                    nc, start = (
                        int(ii[Field.candidate_count]),
                        int(ii[Field.dat_candidates]),
                    )
                    f = b.args[1].view(b.size, -1)[0].cpu().numpy()
                    n = b.worlds[0].n
                    np.savez_compressed(
                        output / f"relative-failure-{number}.npz",
                        pairs=ii[start : start + 5 * nc].reshape(-1, 5),
                        geometry=owner.geometry[0, :nc].cpu().numpy(),
                        coefficients=owner.relative_accept.coefficients[0, :nc]
                        .cpu()
                        .numpy(),
                        q=f[ii[Field.reference] : ii[Field.reference] + 3 * n].reshape(
                            -1, 3
                        ),
                        delta=b.args[3].view(b.size, n, 3)[0].cpu().numpy(),
                        factors=owner.relative_accept.next[0].cpu().numpy(),
                        storage_order=b.worlds[0].storage_order,
                    )
            (output / "relative-dat-experiment.json").write_text(
                json.dumps(
                    dict(
                        production_acceptance=True,
                        acceptance_passes=args.passes,
                        old_truncation_computed_but_discarded=False,
                        contract="docs/contracts/dual-state-dat-motion-experiment.md",
                    ),
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
