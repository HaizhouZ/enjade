# ruff: noqa: E402
import json
import sys

sys.path[:0] = ["src", "tests/grasp"]
import numpy as np
from state_snapshot import restore, snapshot

from enjade.common import runtime as rt
from enjade.model.scene import Model, cloth
from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg


def case(worlds):
    base = cloth(3, size=0.04, height=0.2, pinned=False, ground=False)
    rest = base.rest.numpy()
    q = np.concatenate((rest, rest + [0.003, 0.002, 0.1])).astype(np.float32)
    faces = np.concatenate(
        (
            base.data.tri_indices.numpy(),
            base.data.tri_indices.numpy() + len(base.rest),
        )
    )
    m = Model.mesh(q, faces, collision_thickness=0.0001, pinned=range(9), name="two-layer-contact")
    m.contact.capacity = 512
    s = Simulation(m, num_envs=worlds, cfg=SimulationCfg(sweeps=3, gravity=(0, 0, 0), solver=SolverSettings(inner=5, residual_forwarding=True)), cache_capacity=4096,
                   )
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
            for b in s.solvers:
                slots = vars(b.contact.history)
                for wi in range(b.integration.positions.shape[0]):
                    count = int(slots["control"][wi, 1])
                    counts.append(count)
                    live = slots["rows"][wi, :count].numpy().astype(np.int64)
                    keys = slots["keys"].numpy()[wi][:, live].T
                    assert len(set(map(tuple, keys))) == count, (
                        worlds,
                        repeat,
                        frame,
                        count,
                        keys.tolist(),
                        slots["rows"][wi, :count].tolist(),
                    )
                    cap = b.contact.world_group[0].cap
                    assert np.all(
                        (
                            slots["response_heads"][wi, : 3 * cap].numpy()
                            == np.asarray(-1)
                        )
                    )
                    assert np.all(
                        (
                            slots["response_geometry"]
                            .view(rt.int32)[wi, :, 8:10]
                            .numpy()
                            == np.asarray(-1)
                        )
                    )
                    assert int(slots["response_heads"][wi, 4 * b.contact.world_group[0].cap]) == 0, (
                        worlds,
                        frame,
                        count,
                        slots["response_heads"][wi, 4 * b.contact.world_group[0].cap].item(),
                        slots["control"][wi].tolist(),
                    )
                    assert not any(
                        x in slots for x in ("table", "table_entries", "response_raw")
                    )
                    assert not any(
                        hasattr(b.contact.world_group[wi], x)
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
                worlds=worlds,
                frames=8,
                replays=2,
                contact_min=min(counts),
                contact_max=max(counts),
            )
        ),
        flush=True,
    )


for worlds in (1, 2):
    case(worlds)
