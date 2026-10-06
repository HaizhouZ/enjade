"""Passive per-outer cloth state, force and contact trace at unchanged 20x5."""

# ruff: noqa: E402, E741
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_franka_fingers as comparison
import numpy as np
import torch
from vertex_lab.fields import Field

FRAMES = {185, 190, 200, 205, 218, 240, 250, 260, 261, 262, 270, 272}
_original = comparison.install_dual_state_local_pcg


def install(sim, *args, **kwargs):
    result = _original(sim, *args, **kwargs)
    batch = sim.runtime_batches[0]
    local = batch.compact_local
    rf = local.pcg
    dual = batch.nonlocal_step
    w = sim.worlds[0]
    model = w.model
    n = w.n
    tri = model.data["tri_indices"]
    selected = np.array([82, 83, 84, 123, 124, 165, 166])
    selected = np.unique(tri[np.any(np.isin(tri, selected), axis=1)])
    vertices = torch.as_tensor(selected, device="cuda", dtype=torch.long)
    slots_per_vertex = 512
    lane = torch.arange(slots_per_vertex, device="cuda")[None, :]
    out = Path(sys.argv[sys.argv.index("--output") + 1])
    F = local.values["AllF"]
    Q = local.values["AllQ"].view(1, n, 3)
    I = local.values["AllI"][0]
    owner = I[local.layout[Field.vertex_body] : local.layout[Field.vertex_body] + n]
    sources = dict(
        q=Q,
        old_q=F[:, local.layout[Field.old_q] : local.layout[Field.old_q] + 3 * n].view(
            1, n, 3
        ),
        inertial_target=F[
            :, local.layout[Field.inertia] : local.layout[Field.inertia] + 3 * n
        ].view(1, n, 3),
        rhs=rf.residual,
        plane_state=local.values["PlaneState"],
        plane_active=local.values["PlaneActive"],
        plane_depth=local.values["PlaneDepth"],
        plane_table=local.values["PlaneTable"],
    )
    data = {
        k: torch.empty((20, *v.shape), device=v.device, dtype=v.dtype)
        for k, v in sources.items()
    }
    data.update(
        residual=torch.empty_like(data["rhs"]),
        displacement=torch.empty_like(data["rhs"]),
        trial=torch.empty((21, *dual.trial.shape), device="cuda"),
        anchor=torch.empty((21, *dual.anchor.shape), device="cuda"),
        mesh_force_parts=torch.empty(
            (20, len(selected), slots_per_vertex, 3), device="cuda"
        ),
        mesh_normal_parts=torch.empty(
            (20, len(selected), slots_per_vertex, 3), device="cuda"
        ),
        mesh_owner=torch.empty(
            (20, len(selected), slots_per_vertex), device="cuda", dtype=torch.int32
        ),
        mesh_count=torch.empty((20, len(selected)), device="cuda", dtype=torch.int32),
    )
    counters = [0, 0]
    init, solve, advance = rf.initialize, rf.solve, dual.advance_anchor

    def initialized(*a):
        init(*a)
        o = counters[0]
        for key, value in sources.items():
            data[key][o].copy_(value)
        start = I[local.layout[Field.contact_offsets] + vertices]
        count = I[local.layout[Field.contact_offsets] + vertices + 1] - start
        valid = lane < count[:, None]
        idx = torch.where(valid, start[:, None] + lane, 0)
        entry = I[local.layout[Field.contact_inc] + idx]
        slot, corner = entry // 4, entry % 4
        weight = local.values["SlotWeights"][0, corner, slot] * valid
        force = local.values["ContactResponse"][0, :3, slot].permute(1, 2, 0)
        normal = local.values["ContactData"][0, 3:6, slot].permute(1, 2, 0)
        ids = local.values["SlotIds"][0, :, slot]
        owners = torch.where(ids >= 0, owner[ids.clamp(min=0)], -2).amax(dim=0)
        data["mesh_force_parts"][o].copy_(weight[:, :, None] * force)
        data["mesh_normal_parts"][o].copy_(
            weight[:, :, None] * (force * normal).sum(-1)[:, :, None] * normal
        )
        data["mesh_owner"][o].copy_(torch.where(valid, owners, -2))
        data["mesh_count"][o].copy_(count)

    def solved():
        solve()
        o = counters[0]
        data["residual"][o].copy_(rf.residual)
        data["displacement"][o].copy_(rf.displacement)
        counters[0] = (o + 1) % 20

    def advanced(*a, **kw):
        advance(*a, **kw)
        o = counters[1]
        data["trial"][o].copy_(dual.trial)
        data["anchor"][o].copy_(dual.anchor)
        counters[1] = (o + 1) % 21

    rf.initialize, rf.solve, dual.advance_anchor = initialized, solved, advanced
    step = sim.step

    def stepped(*a, **kw):
        value = step(*a, **kw)
        frame = round(sim.time * 120)
        if frame in FRAMES:
            arrays = {key: val.cpu().numpy() for key, val in data.items()}
            assert arrays["mesh_count"].max() <= slots_per_vertex, (
                "Audit contact capacity exceeded"
            )
            np.savez_compressed(
                out / f"deformation-{frame:04d}.npz",
                **arrays,
                vertices=selected,
                public_order=w.public_order,
            )
        return value

    sim.step = stepped
    sim.deformation_trace = data
    return result


if __name__ == "__main__":
    comparison.install_dual_state_local_pcg = install
    comparison.main()
