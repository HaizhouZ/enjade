"""Write NumPy archives with the same format across supported NumPy versions."""

from collections.abc import Mapping
from os import PathLike, fspath
from typing import IO
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from numpy.typing import NDArray


def save_arrays(
    path: str | PathLike[str] | IO[bytes],
    arrays: Mapping[str, NDArray[np.generic]],
    *,
    compressed: bool = False,
) -> None:
    """Save named arrays as an NPZ, rejecting object arrays on all NumPy versions."""
    destination = fspath(path) if isinstance(path, (str, PathLike)) else path
    if isinstance(destination, str) and not destination.endswith(".npz"):
        destination += ".npz"
    compression = ZIP_DEFLATED if compressed else ZIP_STORED
    with ZipFile(
        destination, mode="w", compression=compression, allowZip64=True
    ) as archive:
        for name, value in arrays.items():
            with archive.open(name + ".npy", mode="w", force_zip64=True) as output:
                np.save(output, value, allow_pickle=False)
