"""Bounded evolving grasp check; GPU solves only, diagnostics are readback."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.compact_local import CompactLocal
from vertex_lab.tile_backend import kernel_resources
from check_compact_runtime import make_oracle
from simulate_grasp import metrics, volumes


def run(a):
    model = Model.load(a.scene / "model.npz")
    with np.load(a.scene / "motion.npz") as f:
        motion = {k: f[k].copy() for k in f.files}
    with np.load(a.native / "all-particles.npz") as f:
        q, v = f["q"][a.frame - 1].copy(), f["v"][a.frame - 1].copy()
    goal = model.rest.copy()
    for side in (1, 2):
        goal[motion["group"] == side] += (
            motion["targets"][a.frame, side - 1] - motion["targets"][0, side - 1]
        )
    sim = Simulation(
        [model.clone() for _ in range(a.worlds)],
        pipeline="split" if a.pipeline == "split" else "compact2",
        sweeps=2 if a.pipeline == "paired" else 50,
        dt=1 / 480,
    )
    if a.pipeline == "direct":
        make_oracle(sim)
    local_metadata = []
    if a.pipeline in ("compact2", "paired"):
        for batch in sim.runtime_batches:
            local = batch.compact_local
            resources = {}
            for name in local.local_names:
                kernel = local.kernels[name][0]
                assert re.search(
                    r"__launch_bounds__\(\d+, 6\)", kernel.get_kernel_source()
                )
                # This fixture's shared partial-sum array determines its allocation.
                resources[name] = kernel_resources(
                    kernel, 24 * 8 * 2 * local.worlds * 4
                )
            local_metadata.append(
                dict(order=local.local_names, hashes=local.hashes, resources=resources)
            )
    comparisons = []
    if a.pipeline == "paired":
        assert len(sim.groups) == 1
        group, args, stages, _ = sim.groups[0]
        local = stages["local"]
        oracle = CompactLocal(
            group, args, sim.runtime_batches[0].storage["count"], oracle=True
        )

        def prepare(*args):
            local.prepare()
            oracle.prepare()

        def refresh(*args):
            local.refresh()
            oracle.refresh()

        def compare(*args):
            incoming = args[3].clone()
            local(*args)
            proposal = args[3].clone()
            args[3].copy_(incoming)
            oracle(*args)
            error = float((proposal - args[3]).abs().max().item())
            assert error < 1e-6, error
            comparisons.append(error)
            args[3].copy_(proposal)

        def apply(*args):
            local.apply(*args)
            oracle.values["Q16"].copy_(local.values["Q16"])

        def prediction_apply(*args):
            local.prediction_apply(*args)
            oracle.values["Q16"].copy_(local.values["Q16"])

        stages.update(
            material_prepare=prepare,
            contact_prepare=refresh,
            local=compare,
            apply=apply,
            prediction_apply=prediction_apply,
        )
    for w in sim.worlds:
        w.set_kinematics(q, v)
        w.set_targets(goal)
        w.state("drive")
    if a.pipeline != "paired":
        sim.enable_graph()
    torch.cuda.synchronize()
    rest_volume = volumes(model.rest, motion["tet"])
    print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
    rows, states = [], []
    for step in range(1 if a.pipeline == "paired" else 3):
        timing = sim.step()
        row = metrics(sim.worlds[0], motion, rest_volume, a.frame)
        row.update(step=step, complete_ms=timing["complete_seconds"] * 1000)
        row["world_position_difference_m"] = max(
            float(abs(w.positions() - sim.worlds[0].positions()).max())
            for w in sim.worlds
        )
        assert all(np.isfinite(w.positions()).all() for w in sim.worlds)
        assert row["max_root_error_m"] == 0, row
        states.append(sim.worlds[0].positions())
        rows.append(row)
        print(json.dumps(row), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output.with_suffix(".npz"), q=np.array(states))
    a.output.write_text(
        json.dumps(
            dict(
                pipeline=a.pipeline,
                worlds=a.worlds,
                sweeps=sim.sweeps,
                dt=1 / 480,
                same_state_local_max_error_m=max(comparisons, default=None),
                same_state_local_calls=len(comparisons),
                source_frame=a.frame - 1,
                target_frame=a.frame,
                rows=rows,
                local_metadata=local_metadata,
                scope="Three evolving substeps from recorded contact state; not a full grasp-success test.",
            ),
            indent=2,
        )
        + "\n"
    )
    print("VERTEX_GPU_EXECUTION_END", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "--pipeline",
        choices=("compact2", "direct", "split", "paired"),
        default="compact2",
    )
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--scene", type=Path, default=Path("data/original-grasp-v3"))
    p.add_argument("--native", type=Path, default=Path("data/native-probes"))
    p.add_argument("--frame", type=int, default=110)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
