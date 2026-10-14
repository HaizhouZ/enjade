"""One backup per allocation for aliased world/batch capture state."""

import torch


def snapshot_storages(tensors):
    """Preserve aliases/strides by restoring raw bytes into their original storage."""
    saved = []
    seen = set()
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr(), storage.nbytes())
        if key in seen or not storage.nbytes():
            continue
        seen.add(key)
        view = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
            storage, 0, (storage.nbytes(),), (1,)
        )
        saved.append((view, view.clone()))
    return saved
