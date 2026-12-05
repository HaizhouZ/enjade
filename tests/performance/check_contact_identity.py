# ruff: noqa: E402
"""Unique current records, history transitions and frozen-response oracle.

"""

import json
import os
import sys

sys.path.insert(0, "src")
import numpy as np

from enjade.common import runtime as rt
from enjade.common.fields import Field

sys.path.append("tests/body")
from check_rigid import box
from contact_response_reference import response_inputs

from enjade.model.scene import cloth
from enjade.model.primitive import Primitive
from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg

analytic = bool(os.getenv("ANALYTIC"))
area = bool(os.getenv("AREA"))
m = cloth(5, size=0.06, height=0.525, pinned=False, ground=False)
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
s = Simulation(m, cfg=SimulationCfg(sweeps=3, solver=SolverSettings(inner=5, residual_forwarding=True)), cache_capacity=4096,
               )
b = s.solvers[0]
dual = b
slots = b.contact
local = b.assembly
rekeys = 0
original = dual.refresh_calls
assemble = dual.assemble_outer
checked = 0
unique_total = 0
prior = {}
kept = 0
retained_only = []
produced = {}
publication = slots


def refresh(first):
    old_history = vars(slots.history)["state"][0].numpy().copy()
    old_keys = vars(slots.history)["keys"][0].numpy().copy()
    old_ids = vars(slots.history)["ids"][0].numpy().copy()
    old_weights = vars(slots.history)["weights"][0].numpy().copy()
    stages = original[first]
    for stage in stages[:3]:
        stage()
    heads = publication.history.response_heads.numpy()[0].copy()
    for stage in stages[3:]:
        stage()
    return old_history, old_keys, old_ids, old_weights, heads


def compare(first):
    global checked, unique_total, prior, kept, retained_only, rekeys
    old_history, old_keys, old_ids, old_weights, heads = pending
    assemble(first)
    cap = slots.history.ids.shape[2]
    assert np.all(
        (vars(publication.history)["response_heads"][0, : 3 * cap].numpy() == np.asarray(-1))
    )
    assert np.all(
        (
            vars(publication.history)["response_geometry"].view(rt.int32)[0, :, 8:10].numpy()
            == np.asarray(-1)
        )
    )
    free_count = int(vars(slots.history)["free_count"][0])
    free_slots = vars(slots.history)["free"][0, :free_count].numpy().astype(np.int64)
    assert np.all(
        (
            np.asarray(
                vars(slots.history)["order_rank"].numpy()[0].reshape(cap, 4)[free_slots]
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
    g = vars(publication.history)["response_geometry"]
    geom = g.numpy()[0, positions]

    groups = {}
    for i, key in enumerate(records[:extent, :2]):
        groups.setdefault(tuple(key), []).append(i)
    unique_total += extent
    count = int(b.integration.status[0, 1])
    live = vars(slots.history)["rows"][0, :count].numpy().astype(np.int64)
    keys = vars(slots.history)["keys"].numpy()[0][:, live].T
    assert len(set(map(tuple, keys))) == count
    assert count == extent, (count, extent)
    current = {tuple(key): int(slot) for key, slot in zip(keys, live)}
    new_history = vars(slots.history)["state"][0].numpy()
    new_ids = vars(slots.history)["ids"][0].numpy()
    new_weights = vars(slots.history)["weights"][0].numpy()
    settings = b.integration.settings[0].numpy()
    offsets = local.local.contact_offsets.numpy()[0]
    ends = local.data.contact_ends.numpy()[0]
    entries = local.data.contact_sources.numpy()[0]
    sources = [[] for _ in range(slots.world_group[0].n)]
    for slot in current.values():
        for h in range(4):
            v = int(new_ids[h, slot])
            if v >= 0:
                sources[v].append(slot * 4 + h)
    current_keys = vars(slots.history)["keys"][0].numpy()
    for v, codes in enumerate(sources):
        expected = sorted(
            codes, key=lambda code: (*current_keys[:, code // 4], code % 4)
        )
        assert entries[offsets[v] : ends[v]].tolist() == expected, (
            checked,
            v,
            "stale or unordered BSR sources", entries[offsets[v]:ends[v]].tolist(), expected, count, extent,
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
                    settings[4] * settings[6] if first and not (ln > 0 and int(b.integration.integers[0, Field.preserve_contact_force])) else 1
                )
                stiff = max(stiff, float(a[3]) * (settings[6] if first else 1))
            np.testing.assert_allclose(
                new_history[slot, :3], expected, rtol=2e-5, atol=2e-7
            )
            np.testing.assert_allclose(new_history[slot, 3], stiff, rtol=2e-6)
            assert int(vars(slots.history)["seen"][0, slot]) == int(
                vars(slots.history)["control"][0, 0]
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
            b.integration.settings[0, 0]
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
    reference_rows, expected = response_inputs(b)
    np.testing.assert_array_equal(reference_rows, live)
    np.testing.assert_allclose(
        slots.inputs.numpy()[0, live, 8:17], expected, rtol=2e-5, atol=2e-7
    )
    assert np.isfinite(np.asarray(slots.inputs.numpy()[0, live, 4:17])).all()
    checked += 1


def capture(first):
    global pending
    pending = refresh(first)

dual.refresh_outer = capture
dual.assemble_outer = compare
for frame in range(16):
    if frame == 7:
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
