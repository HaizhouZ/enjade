"""Independent material edits, topology/color replacement and odd-color publication."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth
from vertex_lab.runtime import Simulation


def scene(n, odd=False):
    m = cloth(n, ground=False)
    m.contact.self_contact = False
    m.contact.capacity = 128
    if odd:
        nc = int(m.data["particle_colors"].max()) + 1
        m.data["particle_colors"][0] = nc if nc % 2 == 0 else nc + 1
    return m


parser = argparse.ArgumentParser()
parser.add_argument(
    "--pipelines",
    nargs="+",
    default=[
        "deferred",
        "neighborhood",
        "deferred_neighborhood",
        "offsets",
        "cooperative",
        "stream",
        "assembly",
        "bound",
    ],
)
parser.add_argument(
    "--vertex-order", default="original", choices=["original", "color_spatial"]
)
parser.add_argument(
    "--output", type=Path, default=Path("results/pipeline-lifecycle.json")
)
options = parser.parse_args()
rows = []
for pipeline in options.pipelines:
    base = Simulation([scene(4), scene(4)], sweeps=3, pipeline="split")
    fast = Simulation(
        [scene(4), scene(4)],
        sweeps=3,
        pipeline=pipeline,
        vertex_order=options.vertex_order,
    )
    error = 0.0
    for phase in ("initial", "material", "replacement", "reset"):
        for sim in (base, fast):
            if phase == "material":
                w = sim.worlds[1]
                w.update_material("tri_poses", w.model.data["tri_poses"] * 1.01)
                w.update_material("tri_materials", w.model.data["tri_materials"] * 0.9)
                w.update_material(
                    "edge_bending_properties",
                    w.model.data["edge_bending_properties"] * 1.1,
                )
                w.update_material(
                    "edge_rest_angle", w.model.data["edge_rest_angle"] + 0.01
                )
                w.update_material(
                    "edge_rest_length", w.model.data["edge_rest_length"] * 1.02
                )
            elif phase == "replacement":
                m = scene(5, odd=True)
                sim.replace_world(1, m, m.rest, np.zeros_like(m.rest))
                assert sim.worlds[1].nc % 2 == 1
            elif phase == "reset":
                sim.reset()
            sim.enable_graph()
            sim.step()
        for a, b in zip(base.worlds, fast.worlds):
            qa, qb = a.positions(), b.positions()
            np.testing.assert_allclose(qa, qb, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(
                a.velocities(), b.velocities(), rtol=1e-5, atol=1e-5
            )
            error = max(error, float(abs(qa - qb).max()))
    rows.append(dict(pipeline=pipeline, phases=4, max_position_error_m=error))
    print(rows[-1], flush=True)
options.output.write_text(json.dumps(rows, indent=2) + "\n")
