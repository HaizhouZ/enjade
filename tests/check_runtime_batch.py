"""Independent world topology, history and replacement under batched preparation."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import cloth
from vertex_lab.runtime import World, Simulation, device
from vertex_lab.packing import FLOAT
from check_runtime_search import read_rows


def run():
    first = cloth(5)
    first.contact.capacity = 4096
    second = first.clone()
    # Primitive identity/adjacency and spatial ordering differ at identical layout.
    for key in ("tri_indices", "tri_poses", "tri_materials", "tri_areas"):
        second.data[key] = second.data[key][::-1].copy()
    second.rest[:, 0] *= -1
    second.contact.friction = 0.7
    second.contact.stiffness = 730
    sim = Simulation([first, second], sweeps=2, sparse_apply=True)
    assert len(sim.runtime_batches) == 1
    refs = [World(m, sparse_apply=True) for m in (first, second)]
    rng = np.random.default_rng(992)
    checks = 0
    for case in range(4):
        for wi, (w, ref) in enumerate(zip(sim.worlds, refs)):
            q = w.model.rest.copy()
            q[:, :2] *= 0.1 if case % 2 else 1
            q += rng.normal(0, 0.003, q.shape).astype(np.float32)
            inertia = q + rng.normal(0, 0.012, q.shape).astype(np.float32)
            for item in (w, ref):
                item.args[2].copy_(device(q))
                for name, x in [("reference", q), ("old_q", q), ("inertia", inertia)]:
                    start = item.header[FLOAT[name]]
                    item.args[1][start : start + x.size].copy_(device(x.ravel()))
        for predict in (False, True):
            sim.runtime_batches[0].refresh(first=case == 0, predict=predict)
            for w, ref in zip(sim.worlds, refs):
                ref.refresh(first=case == 0, predict=predict)
                actual, expected = read_rows(w), read_rows(ref)
                assert actual["dat"] == expected["dat"]
                assert actual["keys"] == expected["keys"]
                for key in (
                    "contact_weights",
                    "contact_normals",
                    "contact_params",
                    "lam",
                    "k",
                ):
                    np.testing.assert_array_equal(actual[key], expected[key])
                # Identity-derived history values are independent of atomic row order.
                for item in (w, ref):
                    count = int(item.count[1])
                    keys = item.keys[:count].cpu().numpy()
                    item.args[5][:count].copy_(
                        device(
                            np.repeat(
                                (keys[:, 1:2] % 7 * 0.01).astype(np.float32), 3, axis=1
                            )
                        )
                    )
                    item.args[6][:count].copy_(
                        device((800 + keys[:, 1] % 17).astype(np.float32))
                    )
                ref.snapshot_history()
                checks += 1
            sim.runtime_batches[0].snapshot_history()
    # Replacing one world must preserve all surviving state/history, including aliases.
    survivor = sim.worlds[1]
    before = [x.cpu().numpy().copy() for x in survivor.args]
    history = [
        getattr(survivor, k).cpu().numpy().copy()
        for k in ("oldkeys", "oldlam", "history_table")
    ]
    replacement = cloth(3, ground=False)
    replacement.contact.capacity = 128
    sim.replace_world(0, replacement, replacement.rest, np.zeros_like(replacement.rest))
    for x, y in zip(survivor.args, before):
        np.testing.assert_array_equal(x.cpu().numpy(), y)
    for k, y in zip(("oldkeys", "oldlam", "history_table"), history):
        np.testing.assert_array_equal(getattr(survivor, k).cpu().numpy(), y)
    assert len(sim.runtime_batches) == 2
    # Different per-world forces and contacts survive capture and repeated substeps.
    m = cloth(3)
    m.contact.capacity = 128
    batched = Simulation([m, m.clone()], sweeps=2, sparse_apply=True)
    separate = Simulation([m, m.clone()], sweeps=2, group_size=1, sparse_apply=True)
    for s in (batched, separate):
        force = np.zeros_like(m.rest)
        force[:, 0] = 0.00001
        s.worlds[1].set_forces(force)
        s.enable_graph()
    for _ in range(10):
        batched.step()
        separate.step()
    error = max(
        float(abs(x.positions() - y.positions()).max())
        for x, y in zip(batched.worlds, separate.worlds)
    )
    assert error < 1e-7, error
    tiny = cloth(3)
    tiny.contact.capacity = 1
    tiny.contact.self_contact = False
    isolated = Simulation([tiny, tiny.clone()], sweeps=1, sparse_apply=True)
    low = tiny.rest.copy()
    low[:, 2] = 0.0
    isolated.worlds[0].args[2].copy_(device(low))
    try:
        isolated.step()
    except RuntimeError as failure:
        assert "overflow" in str(failure)
    else:
        raise AssertionError("Batched overflow was not rejected")
    assert int(isolated.worlds[0].count[2]) & 1
    assert int(isolated.worlds[1].count[2]) == 0
    return dict(
        identity_geometry_history_checks=checks,
        independent_topology=True,
        overflow_world_isolation=True,
        replacement_survivor_exact=True,
        graph_dynamic_max_error_m=error,
    )


if __name__ == "__main__":
    result = run()
    Path("results/runtime-batch-check.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))
