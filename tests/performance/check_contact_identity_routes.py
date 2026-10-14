# ruff: noqa: E402
import sys
import json

sys.path[:0] = ["src", "tests/grasp"]
import numpy as np
from vertex_lab.common import runtime as rt
from vertex_lab.model.model import Model, cloth
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from state_snapshot import snapshot, restore


def case(bsr, worlds):
    base = cloth(3, size=0.04, height=0.2, pinned=False, ground=False)
    q = np.concatenate((base.rest, base.rest + [0.003, 0.002, 0.1])).astype(np.float32)
    faces = np.concatenate(
        (base.data["tri_indices"], base.data["tri_indices"] + len(base.rest))
    )
    m = Model.mesh(q, faces, pinned=range(9), name="two-layer-contact")
    m.contact.capacity = 512
    s = Simulation([m] * worlds, sweeps=3, gravity=(0, 0, 0), cache_capacity=4096)
    if bsr:
        install_dual_state_local_pcg(s, 5, residual_forwarding=True)
    initial = q.copy()
    initial[9:, 2] = 0.2003
    for w in s.worlds:
        w.set_kinematics(initial, np.zeros_like(initial))
    s.enable_graph()
    saved = snapshot(s)
    traces = []
    for repeat in range(2):
        restore(s, saved)
        counts = []
        for frame in range(8):
            s.step()
            for b in s.runtime_batches:
                slots = b.contact_slots.tensors
                for wi in range(b.size):
                    count = int(slots["control"][wi, 1])
                    counts.append(count)
                    live = slots["rows"][wi, :count].numpy().astype(np.int64)
                    keys = slots["keys"].numpy()[wi][:, live].T
                    assert len(set(map(tuple, keys))) == count, (
                        bsr,
                        worlds,
                        repeat,
                        frame,
                        count,
                        keys.tolist(),
                        slots["rows"][wi, :count].tolist(),
                    )
                    cap = b.worlds[0].cap
                    assert np.all(
                        (
                            np.asarray(slots["response_heads"][wi, : 3 * cap])
                            == np.asarray(-1)
                        )
                    )
                    assert np.all(
                        (
                            np.asarray(
                                slots["response_geometry"].view(rt.int32)[wi, :, 8:10]
                            )
                            == np.asarray(-1)
                        )
                    )
                    assert int(slots["response_heads"][wi, 4 * b.worlds[0].cap]) == 0, (
                        bsr,
                        worlds,
                        frame,
                        count,
                        slots["response_heads"][wi, 4 * b.worlds[0].cap].item(),
                        slots["control"][wi].tolist(),
                    )
                    assert not any(
                        x in slots for x in ("table", "table_entries", "response_raw")
                    )
                    assert not any(
                        hasattr(b.worlds[wi], x)
                        for x in (
                            "oldkeys",
                            "oldnormals",
                            "oldlam",
                            "oldk",
                            "oldcount",
                            "history_table",
                        )
                    )
        traces.append(np.stack([w.positions() for w in s.worlds]))
        assert max(counts) > 0, counts
    np.testing.assert_array_equal(*traces)
    print(
        json.dumps(
            dict(
                bsr=bsr,
                worlds=worlds,
                frames=8,
                replays=2,
                contact_min=min(counts),
                contact_max=max(counts),
            )
        ),
        flush=True,
    )


for bsr, worlds in ((False, 1), (False, 2), (True, 1)):
    case(bsr, worlds)
