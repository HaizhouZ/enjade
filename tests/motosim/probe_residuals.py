# ruff: noqa: E402
"""Frozen-assembly force ablations; restore the full system before advancing."""

import sys

sys.path[:0] = ["src", "tests/motosim"]
import argparse
import json
from pathlib import Path
import numpy as np
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation
from vertex_lab.fields import Field
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg

ap = argparse.ArgumentParser()
ap.add_argument("directory", type=Path)
ap.add_argument("--frame", type=int, default=11)
a = ap.parse_args()
meta = json.loads((a.directory / "run.json").read_text())
m = Model.load(a.directory / "model.npz")
sim = Simulation(
    [m],
    dt=meta["dt"],
    sweeps=meta["outer"],
    gravity=meta["gravity"],
    cache_capacity=meta["cache_capacity"],
)
install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
cheap = None
if meta.get("cheap_trial", False):
    from cheap_trial import install

    cheap = install(sim, meta["outer"])[0]
sim.enable_graph()
for _ in range(a.frame - 1):
    sim.step()
reference = np.load(a.directory / "trajectory.npz")["q"]
np.testing.assert_array_equal(sim.worlds[0].positions(), reference[a.frame - 1])
sim.graph = None
b = sim.runtime_batches[0]
dual = b.nonlocal_step
pcg = b.compact_local.pcg
values = b.compact_local.values
layout = b.compact_local.layout
rows = []
saved = []
physical_response = [None]


def cpu(t):
    return t.detach().cpu().numpy().copy()


def summary(f):
    return dict(
        l2_N=float(np.linalg.norm(f)),
        max_vertex_N=float(np.linalg.norm(f, axis=1).max()),
        net_N=f.sum(0).tolist(),
    )


original = pcg.initialize


def initialize(*args):
    original(*args)
    full = cpu(pcg.residual)[: m.soft_vertex_count, :, 0].astype(float)
    parts = {}
    for key, label in [("Mat0", "membrane"), ("Mat1", "bending")]:
        table = values[key]
        old = table.clone()
        try:
            table.zero_()
            original(*args)
            parts[label] = full - cpu(pcg.residual)[: m.soft_vertex_count, :, 0].astype(
                float
            )
        finally:
            table.copy_(old)
    original(*args)
    np.testing.assert_array_equal(cpu(pcg.residual)[: m.soft_vertex_count, :, 0], full)
    f = cpu(b.args[1]).reshape(-1)
    q = cpu(dual.trial)[0, : m.soft_vertex_count].astype(float)
    start = layout[Field.inertia]
    target = f[start : start + 3 * m.soft_vertex_count].reshape(-1, 3).astype(float)
    mass = m.data["particle_mass"][: m.soft_vertex_count].astype(float)
    parts["inertia"] = (target - q) * mass[:, None] / meta["dt"] ** 2
    parts["contact"] = full - parts["inertia"] - parts["membrane"] - parts["bending"]
    rows.append(
        dict(
            outer=len(rows) + 1,
            rhs=summary(full),
            **{k: summary(v) for k, v in parts.items()},
            trial_anchor_max_m=float(
                np.linalg.norm(
                    q - cpu(dual.anchor)[0, : m.soft_vertex_count], axis=1
                ).max()
            ),
        )
    )
    saved.append(dict(rhs=full, trial=q, **parts))
    count = int(cpu(values["ContactCounts"])[0, 1])
    ids_rows = cpu(values["SlotRows"])[0, :count]
    ids = cpu(values["SlotIds"])[0][:, ids_rows].T
    weights = cpu(values["SlotWeights"])[0][:, ids_rows].T.astype(float)
    response = cpu(values["ContactResponse"])[0, :3][:, ids_rows].T.astype(float)
    normals = cpu(values["ContactData"])[0, 3:6][:, ids_rows].T.astype(float)
    loaded = np.einsum("ij,ij->i", response, normals) > 0
    owners = m.data["vertex_body"][np.maximum(ids, 0)]
    names = np.where(
        np.any(owners == 1, axis=1),
        "top",
        np.where(np.any(owners == 0, axis=1), "bottom", "self"),
    )
    groups = {}
    assembled = np.zeros_like(full)
    for name in ["top", "bottom", "self"]:
        mask = names == name
        force = np.zeros_like(full)
        for corner in range(4):
            use = mask & (ids[:, corner] >= 0) & (ids[:, corner] < m.soft_vertex_count)
            np.add.at(
                force, ids[use, corner], weights[use, corner, None] * response[use]
            )
        assembled += force
        groups[name] = dict(**summary(force), loaded_rows=int(np.sum(mask & loaded)))
    rows[-1]["contact_groups"] = groups
    rows[-1]["unassigned_plane_roundoff"] = summary(parts["contact"] - assembled)
    physical_response[0] = response.copy()


pcg.initialize = initialize
oldstate = dual.state


def state(mode):
    if mode == "trial_step":
        r = cpu(pcg.residual)[: m.soft_vertex_count, :, 0]
        rows[-1]["linear_residual"] = summary(r)
        rows[-1]["proposal_max_m"] = float(
            np.linalg.norm(
                cpu(dual.state_args[3])[0, : m.soft_vertex_count], axis=1
            ).max()
        )
        print(rows[-1], flush=True)
    oldstate(mode)
    if mode == "trial_step" and cheap is not None:
        rows[-1]["cheap_alpha"] = float(cheap.trace[0, len(rows) - 1, 0].item())
        rows[-1]["cheap_scores"] = cpu(cheap.scores)[0].tolist()


dual.state = state


def current_rhs():
    names = [
        "PcgInv",
        "PcgResidual",
        "PcgDirection",
        "PcgDisplacement",
        "PcgDiagnostic",
        "ContactH",
        "ContactResponse",
        "BodyInverse",
        "BodyPartial",
        "RFSeed",
        "RFScalars",
    ]
    backups = {k: values[k].clone() for k in names}
    try:
        original(*b.args, 0)
        result = summary(cpu(pcg.residual)[: m.soft_vertex_count, :, 0])
        count = int(cpu(values["ContactCounts"])[0, 1])
        slots = cpu(values["SlotRows"])[0, :count]
        normals = cpu(values["ContactData"])[0, 3:6][:, slots].T.astype(float)
        before = physical_response[0]
        after = cpu(values["ContactResponse"])[0, :3][:, slots].T.astype(float)
        old_active = np.einsum("ij,ij->i", before, normals) > 0
        new_active = np.einsum("ij,ij->i", after, normals) > 0
        ids = cpu(values["SlotIds"])[0][:, slots].T
        weights = cpu(values["SlotWeights"])[0][:, slots].T.astype(float)
        new_force = np.zeros((m.soft_vertex_count, 3))
        for corner in range(4):
            use = (
                (~old_active)
                & new_active
                & (ids[:, corner] >= 0)
                & (ids[:, corner] < m.soft_vertex_count)
            )
            np.add.at(
                new_force, ids[use, corner], weights[use, corner, None] * after[use]
            )
        result["newly_active_rows"] = int(np.sum((~old_active) & new_active))
        result["deactivated_rows"] = int(np.sum(old_active & (~new_active)))
        result["newly_active_soft_force"] = summary(new_force)
        return result
    finally:
        for k, value in backups.items():
            values[k].copy_(value)


original_finish = b.contact_slots.finish


def finish(reference=False):
    rows[-1]["nonlinear_before_mesh_dual"] = current_rhs()
    original_finish(reference)
    rows[-1]["nonlinear_after_mesh_dual"] = current_rhs()


b.contact_slots.finish = finish
original_advance_anchor = dual.advance_anchor


def advance_anchor(*args, **kwargs):
    original_advance_anchor(*args, **kwargs)
    if saved:
        saved[-1]["trial_after"] = cpu(dual.trial)[0].copy()
        saved[-1]["anchor_after"] = cpu(dual.anchor)[0].copy()


dual.advance_anchor = advance_anchor
sim.step()
np.testing.assert_array_equal(sim.worlds[0].positions(), reference[a.frame])
(a.directory / f"residual-frame{a.frame}.json").write_text(
    json.dumps(
        dict(
            frame=a.frame,
            trajectory_bitwise_unchanged=True,
            scope="Soft force components; subtraction of FP32 assemblies limits small-component accuracy. Inertia includes the gravity predictor. Linear residual is the PCG recurrence residual.",
            rows=rows,
        ),
        indent=2,
    )
    + "\n"
)
np.savez_compressed(
    a.directory / f"residual-frame{a.frame}.npz",
    **{k: np.array([s[k] for s in saved]) for k in saved[0]},
)
