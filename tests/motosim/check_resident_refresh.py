"""Refresh transaction equivalence at identical loaded and empty input states."""

# ruff: noqa: E402
import argparse
import sys

sys.path[:0] = ["src", "tests/motosim", "tests/grasp"]
import numpy as np
from scenes import build, control
from state_snapshot import snapshot, restore
from vertex_lab.runtime import Simulation
from vertex_lab.fields import Field
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.compact_local_resident import ResidentLocal
from vertex_lab.contact_refresh_resident import ResidentContactRefresh

p = argparse.ArgumentParser(__doc__)
p.add_argument("--case", default="box_stacking")
p.add_argument("--frame", type=int, default=30)
p.add_argument("--outer", type=int, default=5)
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--lookup-buckets", type=int)
a = p.parse_args()
m, meta = build(a.case)
sim = Simulation(
    [m.clone() for _ in range(a.worlds)],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=meta.get("cache_capacity", 262144),
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
b = sim.runtime_batches[0]
d = b.nonlocal_step
rf = b.compact_local.pcg
resident = ResidentLocal(rf)
assert resident.eligible
rf.solve = resident
candidate = ResidentContactRefresh(d)
assert candidate.eligible
if a.lookup_buckets is not None:
    from vertex_lab.tile_contact_refresh_resident import make_resident_refresh

    assert a.lookup_buckets > 0 and a.lookup_buckets & (a.lookup_buckets - 1) == 0
    world = b.worlds[0]
    candidate.kernel = make_resident_refresh(
        b.size,
        world.n,
        world.ni,
        world.nf,
        world.cap,
        d.retained_dat.batch.search_cache.capacity,
        world.nc,
        b.contact_slots.layout,
        a.lookup_buckets,
    )
sim.enable_graph()
for frame in range(1, a.frame):
    for w in sim.worlds:
        control(w, a.case, frame * meta["dt"])
    sim.step()
sim.graph = None
native = d.refresh
calls = 0


class Ready(Exception):
    pass


def stop(first):
    global calls
    calls += 1
    if calls == a.outer:
        raise Ready()
    native(first)


d.refresh = stop
for w in sim.worlds:
    control(w, a.case, a.frame * meta["dt"])
try:
    sim.step()
except Ready:
    pass
d.refresh = native
assert calls == a.outer
saved = snapshot(sim)
slots = b.contact_slots.tensors


def output():
    ints = b.args[0].view(a.worlds, -1).cpu().numpy()
    count = b.storage["count"].cpu().numpy()
    data = {
        k: v.cpu().numpy().copy()
        for k, v in slots.items()
        if k
        in (
            "rows",
            "keys",
            "ids",
            "weights",
            "data",
            "state",
            "episode",
            "control",
            "free_count",
        )
    }
    response = b.contact_slots.response.cpu().numpy()
    all_rows = []
    all_csr = []
    for wi in range(a.worlds):
        rows = data["rows"][wi, : count[wi, 1]]
        keys = data["keys"][wi][:, rows].T
        order = np.lexsort(keys.T[::-1])
        rows = rows[order]
        keys = keys[order]
        assert len(np.unique(keys, axis=0)) == len(keys)
        canonical = {"keys": keys, "episode": data["episode"][wi, rows]}
        for k in ("ids", "weights", "data", "state"):
            canonical[k] = data[k][wi][:, rows].T
        canonical["response"] = response[wi][:, rows].T
        all_rows.append(canonical)
        offsets = ints[wi, int(b.compact_local.layout[Field.contact_offsets]) :][
            : m.rest.shape[0] + 1
        ]
        span = ints[wi, int(b.compact_local.layout[Field.contact_inc]) :][: offsets[-1]]
        cs = []
        for v in range(len(m.rest)):
            entries = span[offsets[v] : offsets[v + 1]]
            key = np.column_stack((data["keys"][wi][:, entries // 4].T, entries % 4))
            if len(key):
                assert np.array_equal(key, key[np.lexsort(key.T[::-1])])
            cs.append(key)
        all_csr.append(cs)
    return count, all_rows, all_csr, data["free_count"]


def compare(ref, got):
    np.testing.assert_array_equal(ref[0], got[0])
    np.testing.assert_array_equal(ref[3], got[3])
    for wi in range(a.worlds):
        for k in ref[1][wi]:
            x, y = ref[1][wi][k], got[1][wi][k]
            if x.dtype.kind in "iu":
                np.testing.assert_array_equal(x, y)
            else:
                np.testing.assert_allclose(x, y, rtol=2e-6, atol=1e-8)
        for vertex, (x, y) in enumerate(zip(ref[2][wi], got[2][wi])):
            np.testing.assert_array_equal(x, y, err_msg=f"world {wi} vertex {vertex}")


native(a.outer == 1)
b.compact_local._run("contact_response", 0)
reference = output()
restore(sim, saved)
d.contact_refresh = candidate
native(a.outer == 1)
actual = output()
compare(reference, actual)
restore(sim, saved)
native(a.outer == 1)
compare(actual, output())
print(
    "PASS",
    a.case,
    "worlds",
    a.worlds,
    "frame",
    a.frame,
    "outer",
    a.outer,
    "counts",
    reference[0].tolist(),
    flush=True,
)
