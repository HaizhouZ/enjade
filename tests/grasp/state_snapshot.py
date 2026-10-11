"""Snapshot and restore native grasp state for graph replay checks."""

import torch


def snapshot(sim, *, host=False):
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
    # Capture each allocation once: packed tensors and per-world views alias.
    # Cloning every view made large profiling snapshots multiply GPU usage.
    unique = {}
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            continue
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr(), storage.nbytes())
        if storage.nbytes() and key not in unique:
            unique[key] = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                storage, 0, (storage.nbytes(),), (1,)
            )
    required = sum(t.numel() for t in unique.values() if t.is_cuda)
    free, _ = torch.cuda.mem_get_info()
    if not host and required > free * 0.6:
        raise RuntimeError(
            f"Refusing snapshot of {required} bytes with {free} GPU bytes free"
        )
    return [(t, t.cpu().clone() if host else t.clone()) for t in unique.values()]


def restore(sim, saved):
    for t, old in saved:
        t.copy_(old)
    sim.time = 0
    sim.failed = False
    torch.cuda.synchronize()
