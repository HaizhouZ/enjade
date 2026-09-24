"""Cache lifecycle: physical snapshots, degeneracy, material edits and replacement."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import FLOAT
from vertex_lab.tile_worlds import make_world_stage


def read(w, key, shape):
    start = w.header[FLOAT[key]]
    return w.args[1][start : start + int(np.prod(shape))].cpu().numpy().reshape(shape)


def check(w):
    x = read(w, "old_q", (w.n, 3)).astype(np.float64)
    ids = w.model.data["tri_indices"]
    p = w.model.data["tri_poses"].astype(np.float64)
    f = np.stack((x[ids[:, 1]] - x[ids[:, 0]], x[ids[:, 2]] - x[ids[:, 0]]), axis=2) @ p
    expected = np.stack(
        (
            (f[:, :, 0] ** 2).sum(1),
            (f[:, :, 0] * f[:, :, 1]).sum(1),
            (f[:, :, 1] ** 2).sum(1),
        ),
        axis=1,
    )
    np.testing.assert_allclose(
        read(w, "prior_tri_metric", expected.shape), expected, atol=1e-6, rtol=2e-6
    )
    edges = w.model.data["edge_indices"]
    result = read(w, "prior_edge_angle", (len(edges), 2))
    expected_angle = np.zeros_like(result, dtype=np.float64)
    for e, ids in enumerate(edges):
        if min(ids) < 0:
            continue
        a, b, c, d = x[ids]
        n1, n2, edge = np.cross(c - a, d - a), np.cross(d - b, c - b), d - c
        norms = [np.linalg.norm(t) for t in (n1, n2, edge)]
        if min(norms) < 1e-6:
            continue
        n1, n2, edge = [t / length for t, length in zip((n1, n2, edge), norms)]
        expected_angle[e] = [
            np.arctan2(np.dot(np.cross(n1, n2), edge), np.dot(n1, n2)),
            1,
        ]
    np.testing.assert_array_equal(result[:, 1], expected_angle[:, 1])
    np.testing.assert_allclose(result[:, 0], expected_angle[:, 0], atol=1e-6, rtol=1e-6)


def run():
    m = cloth(3, ground=False)
    m.contact.capacity = 128
    cached = Simulation([m, m.clone()], sweeps=5, substeps=2)
    plain = Simulation([m, m.clone()], sweeps=5, substeps=2)
    # Explicit uncached numerical control; same runtime preparation/scheduling.
    for group, args, stages, nc in plain.groups:
        w = group[0]
        stages["local"] = make_world_stage(
            len(group),
            w.n,
            w.ni,
            w.nf,
            w.cap,
            w.cap,
            "local",
            blocks=w.blocks,
            prepared=False,
        )
    for sim in (cached, plain):
        q = sim.worlds[0].positions()
        q[:, 2] += np.linspace(0, 0.005, len(q)) ** 2 * 100
        sim.worlds[0].args[2].copy_(device(q))
        sim.enable_graph()
    errors = []
    for step in range(10):
        if step == 4:
            for sim in (cached, plain):
                w = sim.worlds[0]
                w.update_material("tri_poses", w.model.data["tri_poses"] * 1.01)
                w.update_material("tri_materials", w.model.data["tri_materials"] * 1.2)
        cached.step()
        plain.step()
        for a, b in zip(cached.worlds, plain.worlds):
            check(a)
            error = float(abs(a.positions() - b.positions()).max())
            assert error < 1e-6, error
            errors.append(error)
    # Exact collapsed prior geometry must set invalid, with no stale old angle.
    w = cached.worlds[0]
    start = w.header[FLOAT["old_q"]]
    w.args[1][start : start + 3 * w.n].zero_()
    cached.runtime_batches[0].prepare_material()
    check(w)
    assert not read(w, "prior_edge_angle", (len(w.model.data["edge_indices"]), 2)).any()
    replacement = cloth(4, ground=False)
    replacement.contact.capacity = 128
    cached.replace_world(
        0, replacement, replacement.rest, np.zeros_like(replacement.rest)
    )
    cached.enable_graph()
    cached.step()
    for w in cached.worlds:
        check(w)
    return dict(
        dynamic_substeps=20,
        worlds=2,
        max_cached_uncached_position_error_m=max(errors),
        physical_prior_numpy_oracle=True,
        degenerate_prior=True,
        graph_material_edit=True,
        topology_replacement=True,
    )


if __name__ == "__main__":
    result = run()
    Path("results/material-state-check.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
