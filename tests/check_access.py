"""Native local equivalence and independent reference-layout invalidation."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT
from vertex_lab.local_access import RestLocal
from vertex_lab.tile_worlds import make_world_stage


def run():
    results = []
    model = Model.load("data/original-grasp-v3/model.npz")
    for frame in (56, 110, 156):
        a = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
        sim = Simulation([model.clone(), model.clone()], sweeps=1)
        for w in sim.worlds:
            w.args[2].copy_(device(a["reference"]))
            for key in ("old_q", "reference", "inertia"):
                start = w.header[FLOAT[key]]
                w.args[1][start : start + 3 * w.n].copy_(device(a[key].ravel()))
        batch = sim.runtime_batches[0]
        batch.prepare_material()
        batch.refresh(first=True)
        group, args, _, nc = sim.groups[0]
        w = group[0]
        blocks = max(
            (int(np.bincount(model.data["particle_colors"]).max()) + 15) // 16,
            (w.n + 127) // 128,
        )
        base = make_world_stage(
            2,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            w.cap,
            "local",
            vertices=16,
            blocks=blocks,
            inferred=True,
            prepared=True,
            contracted_bending=True,
        )
        indexed = make_world_stage(
            2,
            w.n,
            w.ni,
            w.nf,
            w.cap,
            w.cap,
            "local",
            vertices=16,
            blocks=blocks,
            inferred=True,
            prepared=True,
            contracted_bending=True,
            reuse_indices=True,
        )
        soa = RestLocal(group)
        positions = RestLocal(group, positions=True)
        positions.prepare(*args)
        errors = {"indexed": 0.0, "soa": 0.0, "positions": 0.0}
        for changed in (False, True):
            if changed:
                for key, scale in (("tri_poses", 1.01), ("tet_poses", 0.99)):
                    group[1].update_material(key, group[1].model.data[key] * scale)
            soa.prepare(*args)
            positions.prepare(*args)
            nt = len(model.data["tri_indices"])
            for wi, world in enumerate(group):
                expected = np.r_[
                    world.model.data["tri_poses"].reshape(nt, 4).T.ravel(),
                    world.model.data["tet_poses"].reshape(-1, 9).T.ravel(),
                ]
                np.testing.assert_array_equal(soa.rest[wi].cpu().numpy(), expected)
            for color in range(nc):
                args[2].copy_(device(a["trace_q"][color]).expand(2, -1, -1))
                args[3].zero_()
                base(*args, color)
                expected = args[3].clone()
                for name, fn in (
                    ("indexed", indexed),
                    ("soa", soa),
                    ("positions", positions),
                ):
                    args[3].zero_()
                    if hasattr(fn, "prepare_positions"):
                        fn.prepare_positions(args[2])
                    fn(*args, color)
                    torch.testing.assert_close(args[3], expected, atol=1e-7, rtol=1e-4)
                    errors[name] = max(
                        errors[name], float((args[3] - expected).abs().max())
                    )
        results.append(
            dict(
                frame=frame,
                worlds=2,
                original_and_mutated_reference_checks=16,
                max_displacement_error_m=errors,
            )
        )
    Path("results/access-check.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
