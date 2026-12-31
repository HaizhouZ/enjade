"""Snapshot and restore native grasp state for graph replay checks."""

from enjade.backend import runtime as gpu


def snapshot(sim, *, host=False):
    tensors = []
    for w in sim.worlds:
        tensors.extend(v for v in vars(w).values() if isinstance(v, gpu.Tensor))
        if w.plane_history is not None:
            tensors.extend(v for v in vars(w.plane_history).values() if isinstance(v, gpu.Tensor))
    for b, solver in zip(sim.runtime_batches, sim.execution.solvers, strict=True):
        if b.contact_history is not None:
            tensors.extend(b.contact_history.buffers())
        for owner in (
            b.integration,
            b.local_data,
            b.plane_data,
            b.rigid_data,
            b.joint_data,
            solver.assembly.data,
            solver.pcg.workspace,
            solver.dat,
            solver.dat.search_data,
            solver.dat.candidates,
            solver.dat.iteration,
        ):
            if owner is not None:
                tensors.extend(v for v in vars(owner).values() if isinstance(v, gpu.Tensor))
        tensors.extend(solver.dat.search_data.bounds)
        tensors.extend(nodes for nodes, _ in solver.dat.search_data.trees)
    # Avoid cloning identical views more than once. Distinct overlapping views
    # are restored from the same instant and therefore agree on shared elements.
    unique = {}
    for tensor in tensors:
        if not isinstance(tensor, gpu.Tensor):
            continue
        key = (tensor.device, tensor.data_ptr(), tensor.shape, tensor.strides, tensor.dtype)
        if tensor.numel() and key not in unique:
            unique[key] = tensor
    required = sum(t.numel() * t.element_size() for t in unique.values())
    free, _ = gpu.memory_info()
    if not host and required > free * 0.6:
        raise RuntimeError(
            f"Refusing snapshot of {required} bytes with {free} GPU bytes free"
        )
    return [(t, gpu.tensor(t, device="cpu") if host else t.clone()) for t in unique.values()]


def restore(sim, saved):
    for t, old in saved:
        t.copy_(old)
    sim.time = 0
    sim.failed = False
    gpu.synchronize()
