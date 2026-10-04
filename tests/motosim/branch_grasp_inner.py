# ruff: noqa: E402
"""Higher-inner diagnostic from the exact same pre-stop state, without parameter edits."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path[:0] = ["src", "tests/motosim"]
from moving_plane_dat import install
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frame", type=int, default=156)
    ap.add_argument("--inner", type=int, default=20)
    ap.add_argument("--end", type=int, default=204)
    a = ap.parse_args()
    install()
    meta = json.loads((a.directory / "report.json").read_text())
    model = Model.load(a.directory / "model.npz")
    motion = dict(np.load(a.directory / "motion.npz"))
    saved = np.load(a.directory / "trajectory.npz")
    sim = Simulation(
        [model],
        dt=meta["dt"],
        sweeps=meta["outer"],
        cache_capacity=meta["cache_capacity"],
    )
    install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=meta["rf"])
    sim.enable_graph()
    w = sim.worlds[0]
    q = [w.positions()]
    for frame in range(1, a.end + 1):
        target = model.rest.copy()
        for side in (1, 2):
            target[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        w.set_targets(target)
        if frame == a.frame:
            sim.graph = None
            for batch in sim.runtime_batches:
                batch.compact_local.pcg.base.inner = a.inner
            sim.enable_graph()
            np.testing.assert_array_equal(w.positions(), saved["q"][frame - 1])
        sim.step()
        q.append(w.positions())
        if frame < a.frame:
            np.testing.assert_array_equal(q[-1], saved["q"][frame])
        if frame % 30 == 0:
            print(frame, flush=True)
    stem = a.directory / f"branch-f{a.frame}-inner{a.inner}"
    np.savez_compressed(stem.with_suffix(".npz"), q=np.asarray(q), dt=meta["dt"])
    stem.with_suffix(".json").write_text(
        json.dumps(
            dict(
                branch_frame=a.frame,
                initial_prefix_bitwise=True,
                outer=meta["outer"],
                inner_before=meta["inner"],
                inner_after=a.inner,
                physics_unchanged=True,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
