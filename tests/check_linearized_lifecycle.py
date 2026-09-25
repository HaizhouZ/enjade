"""Changed iteration: compare batching/capture against its own isolated worlds."""

import os
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.runtime import Simulation, device
from vertex_lab.model import cloth, tetrahedron


PIPELINE = os.environ.get("VERTEX_TEST_PIPELINE", "linearized")


def model(kind):
    m = cloth(4, ground=False) if kind == "cloth" else tetrahedron()
    m.planes = np.empty((0, 4), np.float32)
    m.contact.self_contact = False
    m.contact.capacity = 128
    if kind == "tet":
        m.data["tet_materials"][:, 2] = 0.2
    return m


rows = []
for kind in ("cloth", "tet"):
    m = model(kind)
    batch = Simulation([m.clone(), m.clone()], sweeps=5, pipeline=PIPELINE)
    singles = [Simulation([m.clone()], sweeps=5, pipeline=PIPELINE) for _ in range(2)]
    error = 0.0
    for phase in ("deformed", "material", "zero", "replacement", "reset"):
        for sim in (batch, *singles):
            for w in sim.worlds:
                if phase == "deformed":
                    q = w.positions()
                    q[-1] += [0.001, -0.002, 0.003]
                    w.args[2].copy_(device(q))
                if phase in ("material", "zero"):
                    key = "tri_materials" if kind == "cloth" else "tet_materials"
                    w.update_material(
                        key, w.model.data[key] * (0.8 if phase == "material" else 0)
                    )
                    key = "tri_poses" if kind == "cloth" else "tet_poses"
                    w.update_material(key, w.model.data[key] * 1.015)
                if phase == "replacement":
                    break
            if phase == "replacement":
                for i in range(len(sim.worlds)):
                    replacement = model(kind)
                    replacement.data["particle_colors"][0] = 4
                    sim.replace_world(
                        i,
                        replacement,
                        replacement.rest,
                        np.zeros_like(replacement.rest),
                    )
            if phase == "reset":
                sim.reset()
        # Distinct material values per world, with independent matching singles.
        if phase == "material":
            key = "tri_materials" if kind == "cloth" else "tet_materials"
            for w in (batch.worlds[1], singles[1].worlds[0]):
                w.update_material(key, w.model.data[key] * 0.9)
        batch.enable_graph()
        batch.step()
        for i, single in enumerate(singles):
            single.step()
            qa, qb = batch.worlds[i].positions(), single.worlds[0].positions()
            np.testing.assert_allclose(qa, qb, rtol=1e-5, atol=1e-7)
            error = max(error, float(abs(qa - qb).max()))
    row = dict(kind=kind, phases=5, max_position_error_m=error)
    print(row, flush=True)
    rows.append(row)
Path(f"results/{PIPELINE}-lifecycle.json").write_text(json.dumps(rows, indent=2) + "\n")
