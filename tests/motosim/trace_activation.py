# ruff: noqa: E402
"""Trace stable contact identities from frame zero without changing the solver."""

import sys

sys.path.insert(0, "src")
import argparse
import json
from pathlib import Path
import numpy as np
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

ap = argparse.ArgumentParser()
ap.add_argument("directory", type=Path)
a = ap.parse_args()
meta = json.loads((a.directory / "run.json").read_text())
model = Model.load(a.directory / "model.npz")
sim = Simulation(
    [model],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=meta["cache_capacity"],
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
# No graph warmup: record every evaluated contact state from frame zero.
b = sim.runtime_batches[0]
pcg = b.compact_local.pcg
local = b.compact_local
v = local.values
last_active = {}
last_off = {}
previous = {}
before = {}
frame = 0
outer = 0
target = []
stages = []


def cpu(x):
    return x.detach().cpu().numpy().copy()


def snapshot(stage):
    count = int(v["ContactCounts"][0, 1].item())
    slots = v["SlotRows"][0, :count].long()
    keys = cpu(b.contact_slots.tensors["keys"][0, :, slots]).T
    response = cpu(v["ContactResponse"][0, :3, slots]).T.astype(float)
    normals = cpu(v["ContactData"][0, 3:6, slots]).T.astype(float)
    loaded = np.einsum("ij,ij->i", response, normals) > 0
    ids = cpu(v["SlotIds"][0, :, slots]).T
    weights = cpu(v["SlotWeights"][0, :, slots]).T.astype(float)
    state = {tuple(map(int, k)): bool(on) for k, on in zip(keys, loaded)}
    point = dict(frame=frame, outer=outer, stage=stage)
    if stage == "post_trial" and frame == 11 and outer == 4:
        contact_data = cpu(v["ContactData"][0, :, slots]).T.astype(float)
        contact_state = cpu(v["SlotState"][0, :, slots]).T.astype(float)
        trial_q = cpu(b.args[2]).reshape(-1, 3).astype(float)
        anchor_q = cpu(b.nonlocal_step.anchor)[0].astype(float)
        for idx, (key, on) in enumerate(state.items()):
            if on and not before.get(key, False):
                old = last_active.get(key)
                force = np.zeros((model.soft_vertex_count, 3))
                for corner in range(4):
                    vertex = int(ids[idx, corner])
                    if 0 <= vertex < model.soft_vertex_count:
                        force[vertex] += weights[idx, corner] * response[idx]
                trial_relative = np.sum(
                    weights[idx, :, None] * trial_q[np.maximum(ids[idx], 0)], axis=0
                )
                anchor_relative = np.sum(
                    weights[idx, :, None] * anchor_q[np.maximum(ids[idx], 0)], axis=0
                )
                trial_gap = float(normals[idx] @ trial_relative)
                anchor_gap = float(normals[idx] @ anchor_relative)
                radius = float(contact_data[idx, 15])
                depth = radius - trial_gap
                effective_depth = (
                    depth if depth < 0 else depth - float(contact_data[idx, 14])
                )
                oldn = float(contact_state[idx, :3] @ normals[idx])
                kn = float(contact_state[idx, 3])
                fn = float(response[idx] @ normals[idx])
                target.append(
                    dict(
                        ids=ids[idx].tolist(),
                        weights=weights[idx].tolist(),
                        contact_radius_m=radius,
                        trial_normal_gap_m=trial_gap,
                        anchor_normal_gap_m=anchor_gap,
                        trial_depth_m=depth,
                        effective_depth_m=effective_depth,
                        initial_depth_bias_m=float(contact_data[idx, 14]),
                        stiffness_N_per_m=kn,
                        old_normal_multiplier_N=oldn,
                        penetration_force_N=kn * effective_depth,
                        normal_force_N=fn,
                        tangential_force_N=float(
                            np.linalg.norm(response[idx] - fn * normals[idx])
                        ),
                        response_N=response[idx].tolist(),
                        key=list(key),
                        category="reactivated" if old else "first_activation",
                        last_active=old,
                        last_off=last_off.get(key),
                        normal=normals[idx].tolist(),
                        normal_alignment=None
                        if old is None
                        else float(normals[idx] @ np.array(old["normal"])),
                        soft_force_l2_N=float(np.linalg.norm(force)),
                    )
                )
    # Track disappearance as an inactive interval, without deleting history.
    for key, on in previous.items():
        if on and key not in state:
            last_off[key] = dict(**point, reason="candidate_absent")
    for idx, (key, on) in enumerate(state.items()):
        if on:
            last_active[key] = dict(**point, normal=normals[idx].tolist())
        elif previous.get(key, False):
            last_off[key] = dict(**point, reason="zero_normal_force")
    previous.clear()
    previous.update(state)
    stages.append(dict(**point, candidates=count, active=int(loaded.sum())))
    return state


original_init = pcg.initialize


def initialize(*args):
    global outer, before
    outer += 1
    original_init(*args)
    before = snapshot("assembly")


pcg.initialize = initialize
original_finish = b.contact_slots.finish


def measure(stage):
    backup = v["ContactResponse"].clone()
    try:
        local._run("contact_response", 0)
        snapshot(stage)
    finally:
        v["ContactResponse"].copy_(backup)


def finish(reference=False):
    measure("post_trial")
    original_finish(reference)
    measure("post_dual")


b.contact_slots.finish = finish
reference = np.load(a.directory / "trajectory.npz")["q"]
for frame in range(1, 12):
    outer = 0
    sim.step()
    np.testing.assert_array_equal(sim.worlds[0].positions(), reference[frame])
    print("frame", frame, "bitwise unchanged", flush=True)
counts = {
    k: sum(t["category"] == k for t in target)
    for k in ["first_activation", "reactivated"]
}
result = dict(
    frame=11,
    outer=4,
    identity="(kind,left,right), not reusable slot",
    snapshots="all assembly, post-trial/pre-dual and post-dual states from frame 1",
    trajectory_bitwise_unchanged=True,
    total=len(target),
    counts=counts,
    reactivated_same_frame=sum(
        t["last_active"] is not None and t["last_active"]["frame"] == 11 for t in target
    ),
    reactivated_normal_alignment_le_half=sum(
        t["normal_alignment"] is not None and t["normal_alignment"] <= 0.5
        for t in target
    ),
    contacts=target,
    stages=stages,
)
assert len(target) == 237, len(target)
quantities = [
    "trial_depth_m",
    "effective_depth_m",
    "trial_normal_gap_m",
    "anchor_normal_gap_m",
    "contact_radius_m",
    "stiffness_N_per_m",
    "old_normal_multiplier_N",
    "penetration_force_N",
    "normal_force_N",
    "tangential_force_N",
]
result["force_depth_statistics"] = {
    name: dict(
        zip(
            ["min", "median", "p95", "max"],
            map(float, np.quantile([t[name] for t in target], [0, 0.5, 0.95, 1])),
        )
    )
    for name in quantities
}
result["max_force_formula_error_N"] = max(
    abs(
        t["normal_force_N"]
        - max(0, t["old_normal_multiplier_N"] + t["penetration_force_N"])
    )
    for t in target
)
force = np.zeros((model.soft_vertex_count, 3))
normal_force = np.zeros_like(force)
incidence = np.zeros(model.soft_vertex_count, dtype=int)
for t in target:
    for vertex, weight in zip(t["ids"], t["weights"]):
        if 0 <= vertex < model.soft_vertex_count and weight != 0:
            force[vertex] += weight * np.array(t["response_N"])
            normal_force[vertex] += weight * t["normal_force_N"] * np.array(t["normal"])
            incidence[vertex] += 1
peak = int(np.linalg.norm(force, axis=1).argmax())
result["assembled_new_contact_force"] = dict(
    l2_N=float(np.linalg.norm(force)),
    normal_l2_N=float(np.linalg.norm(normal_force)),
    tangential_l2_N=float(np.linalg.norm(force - normal_force)),
    peak_vertex=peak,
    peak_vertex_force_N=float(np.linalg.norm(force[peak])),
    peak_vertex_incident_contacts=int(incidence[peak]),
    sum_pair_normal_forces_N=sum(t["normal_force_N"] for t in target),
)
(a.directory / "activation-history.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
print(
    {k: value for k, value in result.items() if k not in ["contacts", "stages"]},
    flush=True,
)
