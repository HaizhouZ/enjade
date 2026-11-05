"""Portable kernel-input captures: NumPy arrays and JSON scalars, without pickle."""

import json

import numpy as np

from vertex_lab.common.runtime import Tensor


def save(path, entry, arguments, values):
    arrays, scalars = {}, {}
    for name, value in zip(arguments, values):
        if isinstance(value, Tensor):
            arrays[name] = value.numpy()
        else:
            scalars[name] = value
    metadata = dict(entry=entry, arguments=arguments, scalars=scalars)
    np.savez(path, metadata=np.asarray(json.dumps(metadata)), **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        values = dict(metadata["scalars"])
        values.update((name, data[name]) for name in data.files if name != "metadata")
    return values
