# ruff: noqa: E402
"""Unique current records, history transitions and frozen-response oracle.

Duplicate producer geometry is checked before deduplication by
check_contact_identity_geometry.py. Old ABI conversion is test-only.
"""

import sys
import os
import json
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("--baseline-artifacts", type=Path)
args = parser.parse_args()
sys.path.insert(0, "src")
import numpy as np
from vertex_lab.common import runtime as rt

sys.path.append("tests/body")
from vertex_lab.model.model import cloth
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.aot.library import Library
from vertex_lab.common.launch import bind
from vertex_lab.aot.dispatch import argument_names
from vertex_lab.model.primitive import Primitive
from check_rigid import box

library = Library(args.baseline_artifacts or Path("build/native/artifacts"))
analytic = bool(os.getenv("ANALYTIC"))
area = bool(os.getenv("AREA"))
m = cloth(5, size=0.06, height=0.5203, pinned=False, ground=False)
m.contact.capacity = 1024
body = box("kinematic")
if analytic:
    body.primitives = [
        Primitive.capsule(0.02, 0.01, translation=[0, 0, -0.01])
        if os.getenv("CAPSULE")
        else Primitive.sphere(0.02)
    ]
m = m.with_bodies([body])
m.contact.reference_area = 1e-4 if area else 0
s = Simulation([m], sweeps=3, cache_capacity=4096)
install_dual_state_local_pcg(s, 5, residual_forwarding=True)
b = s.runtime_batches[0]
dual = b.nonlocal_step
slots = b.contact_slots
local = b.compact_local
rekeys = 0
original = dual.refresh
checked = 0
unique_total = 0
prior = {}
kept = 0
retained_only = []
produced = {}
dedup = dual.retained_dat.response_dedup
publish = dedup.publish


def inspect_publish(call):
    def invoke(*arguments):
        # Publication consumes the live index entries.
        produced["heads"] = dedup.heads.numpy()[0].copy()
        return call(*arguments)

    return invoke


dedup.publish = tuple(inspect_publish(call) for call in publish)
jobs = max((s.worlds[0].n + 127) // 128, min((1024 + 127) // 128, 128))
oracle = bind(
    library.resolve("contact.contact_slots.slot_response_program", (128, analytic)),
    scalars=(jobs,),
)


def refresh(first):
    global checked, unique_total, prior, kept, retained_only, rekeys
    old_history = slots.tensors["state"][0].numpy().copy()
    old_keys = slots.tensors["keys"][0].numpy().copy()
    old_ids = slots.tensors["ids"][0].numpy().copy()
    old_weights = slots.tensors["weights"][0].numpy().copy()
    original(first)
    dedup = dual.retained_dat.response_dedup
    heads = produced["heads"]
    cap = slots.cap
    assert np.all((np.asarray(dedup.heads[0, : 3 * cap]) == np.asarray(-1)))
    assert np.all(
        (np.asarray(dedup.geometry.view(rt.int32)[0, :, 8:10]) == np.asarray(-1))
    )
    free_count = int(slots.tensors["free_count"][0])
    free_slots = slots.tensors["free"][0, :free_count].numpy().astype(np.int64)
    assert np.all(
        (
            np.asarray(
                slots.tensors["order_rank"].numpy()[0].reshape(cap, 4)[free_slots]
            )
            == np.asarray(-1)
        )
    )
    extent = int(heads[4 * cap])
    positions = heads[3 * cap : 3 * cap + extent]
    records = np.zeros((extent, 4), dtype=np.int32)
    records[:, :2] = heads[: 2 * cap].reshape(cap, 2)[positions]
    owners = heads[2 * cap + positions]
    for j, owner in enumerate(owners):
        records[j, 2] = (
            -1
            if owner < 0
            else int(owner)
            if tuple(old_keys[:, owner]) == tuple(records[j, :2])
            else -2 - int(owner)
        )
    g = dedup.geometry
    geom = g.numpy()[0, positions]

    groups = {}
    for i, key in enumerate(records[:extent, :2]):
        groups.setdefault(tuple(key), []).append(i)
    unique_total += extent
    count = int(b.storage["count"][0, 1])
    live = slots.tensors["rows"][0, :count].numpy().astype(np.int64)
    keys = slots.tensors["keys"].numpy()[0][:, live].T
    assert len(set(map(tuple, keys))) == count
    assert count == extent, (count, extent)
    current = {tuple(key): int(slot) for key, slot in zip(keys, live)}
    new_history = slots.tensors["state"][0].numpy()
    new_ids = slots.tensors["ids"][0].numpy()
    new_weights = slots.tensors["weights"][0].numpy()
    settings = b.storage["settings"][0].numpy()
    offsets = local.pcg.arrays["contact_offsets"].numpy()
    ends = local.pcg.arrays["contact_ends"].numpy()
    entries = local.pcg.current_contact_sources().numpy()
    sources = [[] for _ in range(b.worlds[0].n)]
    for slot in current.values():
        for h in range(4):
            v = int(new_ids[h, slot])
            if v >= 0:
                sources[v].append(slot * 4 + h)
    current_keys = slots.tensors["keys"][0].numpy()
    for v, codes in enumerate(sources):
        expected = sorted(
            codes, key=lambda code: (*current_keys[:, code // 4], code % 4)
        )
        assert entries[offsets[v] : ends[v]].tolist() == expected, (
            checked,
            v,
            "stale or unordered BSR sources",
        )

    for key, slot in current.items():
        offered = np.flatnonzero(
            (records[:extent, 0] == key[0])
            & (records[:extent, 1] == key[1])
            & (records[:extent, 2] == -2 - slot)
        )
        if len(offered) and tuple(old_keys[:, slot]) != key:
            rekeys += 1
            a = old_history[slot].copy()
            n = new_history[slot, 4:7]
            orientation = sum(
                float(old_weights[h, slot]) * float(new_weights[j, slot])
                for h in range(4)
                for j in range(4)
                if new_ids[j, slot] >= 0 and old_ids[h, slot] == new_ids[j, slot]
            )
            if orientation < 0:
                a[:3] *= -1
                a[4:7] *= -1
            expected = np.zeros(3)
            stiff = float(settings[7])
            if np.dot(a[4:7], n) > 0.5:
                ln = max(0, float(np.dot(a[:3], a[4:7])))
                tangent = a[:3] - ln * a[4:7]
                tangent -= np.dot(tangent, n) * n
                tangent *= min(
                    1, float(settings[2]) * ln / max(np.linalg.norm(tangent), 1e-30)
                )
                expected = (ln * n + tangent) * (
                    settings[4] * settings[6] if first else 1
                )
                stiff = max(stiff, float(a[3]) * (settings[6] if first else 1))
            np.testing.assert_allclose(
                new_history[slot, :3], expected, rtol=2e-5, atol=2e-7
            )
            np.testing.assert_allclose(new_history[slot, 3], stiff, rtol=2e-6)
            assert int(slots.tensors["seen"][0, slot]) == int(
                slots.tensors["control"][0, 0]
            )

    for key, slot in current.items():
        if key in prior and np.any(
            (records[:extent, 0] == key[0])
            & (records[:extent, 1] == key[1])
            & (records[:extent, 2] == prior[key])
        ):
            assert prior[key] == slot
            kept += 1
    prior = current
    discovered = {
        tuple(key)
        for key, source in zip(records[:extent, :2], records[:extent, 2])
        if source < 0
    }
    distances = {key: float(geom[rows[0], 7]) for key, rows in groups.items()}
    for key, slot in current.items():
        if key not in discovered and distances[key] < float(
            b.storage["settings"][0, 0]
        ):
            force = slots.inputs[0, slot, 8:11].numpy()
            if np.linalg.norm(force) > 1e-8:
                retained_only.append(
                    dict(
                        refresh=checked,
                        key=key,
                        distance=distances[key],
                        force=force.tolist(),
                    )
                )
    # Compare publication to a separately compiled frozen-response kernel.
    values = dict(
        local.values,
        color=0,
        AllQ=dual.trial.flatten(1),
        ContactResponse=rt.empty_like(slots.response),
        ContactInputs=rt.empty_like(slots.inputs),
    )
    values["BodyPose"] = dual.bodies.trial
    # Old oracle requires a mask even for its single-color fixture.
    values["ColorMask"] = rt.ones(
        (1, slots.cap, b.size), dtype=rt.uint32, device="cuda"
    )
    names = argument_names(oracle)
    if "SlotEpisode" in names:
        hist = slots.tensors["state"]
        data = slots.tensors["data"].clone()
        data[:, 3:6] = hist.numpy()[:, :, 4:7].transpose(0, 2, 1)
        for j, (a, bb) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
            data[:, 6 + j] = data.numpy()[:, 3 + a] * data.numpy()[:, 3 + bb]
        values.update(
            ContactData=data,
            SlotState=rt.tensor(hist.numpy()[:, :, :4].transpose(0, 2, 1)),
            SlotEpisode=hist[:, :, 7].contiguous(),
        )
    oracle(*(values[name] for name in names))
    if not area:
        np.testing.assert_allclose(
            slots.inputs.numpy()[0, live, 4:17],
            values["ContactInputs"].numpy()[0, live, 4:17],
            rtol=2e-5,
            atol=2e-7,
        )
    assert np.isfinite(np.asarray(slots.inputs.numpy()[0, live, 4:17])).all()
    checked += 1


dual.refresh = refresh
for frame in range(5):
    if frame == 3:
        s.worlds[0].set_body_target(0, [0.005, 0, 0.5], [1, 0, 0, 0])
    s.step()
print(
    json.dumps(
        dict(
            analytic=analytic,
            area=area,
            refreshes=checked,
            unique_records=unique_total,
            survivor_checks=kept,
            retained_only_in_radius=len(retained_only),
        ),
        default=lambda x: x.item(),
    ),
    flush=True,
)

assert rekeys > 0, "Fixture must exercise a feature transition"
print("verified history transitions", rekeys)
