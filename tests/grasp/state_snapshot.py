"""Snapshot and restore native grasp state for graph replay checks."""

import torch


def snapshot(sim):
    tensors = []
    for w in sim.worlds:
        tensors.extend(w.args)
        tensors.extend(v for v in vars(w).values() if isinstance(v, torch.Tensor))
    for b in sim.runtime_batches:
        tensors.extend(b.args)
        tensors.extend(b.storage.values())
        tensors.extend(b.compact_local.values.values())
        for owner in (
            b.search_cache,
            b.search_cache.grouped,
            b.contact_slots,
            b.nonlocal_refresh,
        ):
            tensors.extend(
                v for v in vars(owner).values() if isinstance(v, torch.Tensor)
            )
        for nodes, bounds, *_ in b.trees:
            tensors.extend([nodes, bounds])
    unique = {
        (t.data_ptr(), t.numel(), t.element_size()): t
        for t in tensors
        if isinstance(t, torch.Tensor)
    }
    return [(t, t.clone()) for t in unique.values()]


def restore(sim, saved):
    for t, old in saved:
        t.copy_(old)
    sim.time = 0
    sim.failed = False
    torch.cuda.synchronize()
