"""Native regression output for same-outer geometry reuse; compare two libraries."""

# ruff: noqa: E402
import argparse
from pathlib import Path
import sys

sys.path[:0] = ["src", "scripts", "tests/motosim"]
import numpy as np
import torch
from vertex_lab.fields import Field
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.runtime import Simulation
from scenes import build, control

p = argparse.ArgumentParser(__doc__)
p.add_argument("--case", choices=("soft", "mixed"), required=True)
p.add_argument("--worlds", type=int, default=1)
p.add_argument("--frames", type=int, default=4)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--reference", type=Path)
a = p.parse_args()
if a.case == "soft":
    from baseline_fixture import build as soft_build

    s = soft_build(a.worlds, 20)
else:
    m, meta = build("two_gripper_grasping")
    s = Simulation(
        [m.clone() for _ in range(a.worlds)],
        dt=meta["dt"],
        sweeps=20,
        gravity=meta["gravity"],
        group_size=a.worlds,
        cache_capacity=32768,
    )
install_dual_state_local_pcg(s, 5, residual_forwarding=True)
s.enable_graph()
output = {}
for frame in range(1, a.frames + 1):
    for wi, world in enumerate(s.worlds):
        if a.case == "mixed":
            # Different controls also check world isolation in packed execution.
            control(
                world, "two_gripper_grasping", frame * meta["dt"] * (1 + wi * 0.001)
            )
    s.step()
    if frame in (1, a.frames):
        for world in s.worlds:
            count = int(world.contact_slot_control[1])
            rows = world.contact_slot_rows[:count].long()
            ids = world.contact_slot_ids[:, rows].flatten().long()
            ids = ids[ids >= 0]
            expected = torch.bincount(ids, minlength=world.n)
            start = int(world.header[Field.contact_offsets])
            offsets = world.args[0][start : start + world.n + 1].long()
            torch.testing.assert_close(offsets[1:] - offsets[:-1], expected)
            assert int(offsets[0]) == 0
    output[f"q_{frame}"] = np.asarray([w.positions() for w in s.worlds])
for wi, world in enumerate(s.worlds):
    for key, value in world.contact_snapshot().items():
        if key != "slots":
            output[f"contact_{wi}_{key}"] = value
    for key, value in world.body_snapshot().items():
        output[f"body_{wi}_{key}"] = value
a.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.output, **output)
if a.reference:
    ref = np.load(a.reference)
    assert set(ref.files) == set(output)
    for key, value in output.items():
        np.testing.assert_array_equal(value, ref[key], err_msg=key)
print("PASS", a.case, a.worlds, "worlds", a.frames, "frames", "reference", a.reference)
