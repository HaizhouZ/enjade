"""Install the sole PCG local solver using the existing color lifecycle."""

import torch
from vertex_lab.common.packing import INT
from vertex_lab.solver.pcg import PCG


def install_local_pcg(simulation, inner=5, *, residual_forwarding=False):
    """Change only color data and local. Install before advancing/capturing.

    Rebuilding via the existing runtime is necessary because its unchanged
    kernels specialize on color count. No nonlocal method is wrapped/replaced.
    """
    if simulation.graph is not None or simulation.time != 0:
        raise ValueError("Install local PCG before the first step and graph capture")
    if inner < 1:
        raise ValueError("inner must be positive")
    if any(len(w.model.data["tet_indices"]) for w in simulation.worlds):
        raise ValueError("PCG does not yet assemble tetrahedral materials")
    # BSR consumes contiguous world-owned arrays through the existing batching API.
    simulation.group_size = 1
    for w in simulation.worlds:
        integers = w.args[0]
        n = w.n
        integers[1] = 1
        w.header[1] = 1
        for field in ("particle_colors",):
            start = int(w.header[INT[field]])
            integers[start : start + n].zero_()
        for field in ("color_offsets", "update_offsets"):
            start = int(w.header[INT[field]])
            integers[start : start + w.nc + 1].fill_(n)
            integers[start] = 0
        for field in ("color_ids", "update_ids"):
            start = int(w.header[INT[field]])
            integers[start : start + n].copy_(
                torch.arange(n, device="cuda", dtype=torch.int32)
            )
        w.nc = 1
        w.blocks = max(1, (n + 39) // 40, (n + 319) // 320)
    simulation._group()
    for (group, _, stages, _), batch in zip(
        simulation.groups, simulation.runtime_batches
    ):
        local = batch.compact_local
        if group[0].model.bodies:
            from vertex_lab.model.body_runtime import RigidBodies

            batch.rigid_bodies = local.body_owner = RigidBodies(batch)
        # Existing nonlocal owners keep the same local object and buffers.
        local.pcg = PCG(batch, inner, residual_forwarding=residual_forwarding)
        assert stages["local"] is local
    return simulation
