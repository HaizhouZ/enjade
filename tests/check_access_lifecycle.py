"""Access variants retain independent material edits, reset and replacement."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth
from vertex_lab.runtime import Simulation


def scene(n):
    m = cloth(n, ground=False)
    m.contact.self_contact = False
    m.contact.capacity = 128
    return m


def run():
    rows = []
    for schedule in ("indexed", "soa", "positions", "contiguous"):
        base = Simulation([scene(4), scene(4)], sweeps=2, local_schedule="contracted")
        fast = Simulation([scene(4), scene(4)], sweeps=2, local_schedule=schedule)
        error = 0.0
        for phase in ("initial", "material", "replacement", "reset"):
            for sim in (base, fast):
                if phase == "material":
                    w = sim.worlds[1]
                    w.update_material("tri_poses", w.model.data["tri_poses"] * 1.01)
                    w.update_material(
                        "tri_materials", w.model.data["tri_materials"] * 0.9
                    )
                elif phase == "replacement":
                    m = scene(5)
                    sim.replace_world(1, m, m.rest, np.zeros_like(m.rest))
                elif phase == "reset":
                    sim.reset()
                sim.enable_graph()
                sim.step()
            for a, b in zip(base.worlds, fast.worlds):
                qa, qb = a.positions(), b.positions()
                np.testing.assert_allclose(qa, qb, rtol=1e-5, atol=1e-7)
                error = max(error, float(abs(qa - qb).max()))
        rows.append(dict(schedule=schedule, phases=4, max_position_error_m=error))
    try:
        Simulation([scene(4)], local_schedule="positions", dat_fused=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Unpublished position-copy combination was accepted")
    Path("results/access-lifecycle.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
