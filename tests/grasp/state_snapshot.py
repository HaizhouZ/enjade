"""Snapshot and restore native grasp state for graph replay checks."""

from vertex_lab.common import runtime as gpu


def snapshot(sim, *, host=False):
    tensors = []
    for w in sim.worlds:
        tensors.extend(w.args)
        tensors.extend(v for v in vars(w).values() if isinstance(v, gpu.Tensor))
    for b in sim.runtime_batches:
        tensors.extend(b.args)
        tensors.extend(b.storage.values())
        tensors.extend(b.compact_local.values.values())
        for owner in (
            b.nonlocal_step.retained_dat.batch.search_cache,
            b.nonlocal_step.retained_dat.batch.search_cache.grouped,
            b.contact_slots,
        ):
            tensors.extend(v for v in vars(owner).values() if isinstance(v, gpu.Tensor))
        for nodes, bounds, *_ in b.trees:
            tensors.extend([nodes, bounds])
    # Capture each allocation once: packed tensors and per-world views alias.
    # Cloning every view made large profiling snapshots multiply GPU usage.
    unique = {}
    for tensor in tensors:
        if not isinstance(tensor, gpu.Tensor):
            continue
        storage = tensor.allocation
        key = (storage.device, storage.data_ptr())
        if storage.numel() and key not in unique:
            unique[key] = storage
    required = sum(t.numel() * t.element_size() for t in unique.values())
    free, _ = gpu.checked(gpu.cu.cudaMemGetInfo())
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
    gpu.synchronize()
