"""GPU evolving compact2 versus identical-encoding direct assembly; no CPU solver."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth, tetrahedron
from vertex_lab.runtime import Simulation
from vertex_lab.compact_local import CompactLocal


def make_oracle(sim):
    sim._compact_oracle = True
    for (group, args, stages, _), batch in zip(sim.groups, sim.runtime_batches):
        local = CompactLocal(group, args, batch.storage["count"], oracle=True)
        batch.compact_local = local
        stages.update(
            local=local,
            material_prepare=local.prepare,
            contact_prepare=local.refresh,
            apply=local.apply,
            prediction_apply=local.prediction_apply,
        )


def scene():
    m = cloth(4, height=0.001, pinned=False, ground=True)
    m.contact.self_contact = False
    m.contact.capacity = 128
    return m


def run(a):
    models = [scene() for _ in range(a.worlds)]
    if a.tet:
        models = [tetrahedron(height=0.001) for _ in models]
        for m in models:
            m.contact.capacity = 128
            m.contact.self_contact = False
    models[-1].data["tri_materials"] *= 0.9
    print("COMPACT_RUNTIME_BUILD", flush=True)
    fast = Simulation(models, sweeps=3, dt=1 / 480)
    assert fast.pipeline == "compact2"
    control = Simulation(models, sweeps=3, dt=1 / 480, pipeline="compact2")
    make_oracle(control)
    print("COMPACT_RUNTIME_CAPTURE", flush=True)
    for s in (fast, control):
        s.enable_graph()
    print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
    rows = []
    for step in range(3):
        for s in (fast, control):
            s.step()
        delta = max(
            float((x.args[2] - y.args[2]).abs().max().item())
            for x, y in zip(fast.worlds, control.worlds)
        )
        counts = [int(w.count[1].item()) for w in fast.worlds]
        assert delta < 2e-5, (step, delta)
        assert all(np.isfinite(w.positions()).all() for w in fast.worlds)
        rows.append(dict(step=step, max_position_error_m=delta, contacts=counts))
    assert max(rows[0]["contacts"]) > 0, "Contact oracle must not be empty"
    if a.lifecycle:
        print("VERTEX_GPU_EXECUTION_END", flush=True)
        for phase in ("remove", "birth", "material", "replacement", "reset"):
            for s in (fast, control):
                if phase in ("remove", "birth"):
                    for w in s.worlds:
                        q = w.positions()
                        q[:, 2] += 0.1 if phase == "remove" else -0.1
                        w.set_kinematics(q, np.zeros_like(q))
                elif phase == "material":
                    w = s.worlds[-1]
                    key = "tet_materials" if a.tet else "tri_materials"
                    w.update_material(key, w.model.data[key] * 0.8)
                elif phase == "replacement":
                    m = scene()
                    # Same storage sizes, different topology/color binding group.
                    m.data["particle_colors"] = (m.data["particle_colors"] + 1) % int(
                        m.data["particle_colors"].max() + 1
                    )
                    s.replace_world(len(s.worlds) - 1, m, m.rest, np.zeros_like(m.rest))
                    s.enable_graph()
                elif phase == "reset":
                    s.reset()
                    s.enable_graph()
                s.step()
            delta = max(
                float((x.args[2] - y.args[2]).abs().max().item())
                for x, y in zip(fast.worlds, control.worlds)
            )
            counts = [int(w.count[1].item()) for w in fast.worlds]
            assert delta < 2e-5, (phase, delta)
            if phase == "remove":
                assert max(counts) == 0, counts
            if phase == "birth":
                assert max(counts) > 0, counts
            rows.append(dict(phase=phase, max_position_error_m=delta, contacts=counts))
            print("COMPACT_PHASE", rows[-1], flush=True)
    out = dict(
        rows=rows,
        worlds=a.worlds,
        tet=a.tet,
        hashes=[x[2]["local"].hashes for x in fast.groups],
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out), flush=True)
    print("VERTEX_GPU_EXECUTION_END", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", type=int, default=2)
    p.add_argument("--tet", action="store_true")
    p.add_argument("--lifecycle", action="store_true")
    p.add_argument(
        "--output", type=Path, default=Path("results/compact-runtime-smoke.json")
    )
    run(p.parse_args())
