"""The internal NPZ writer matches NumPy while forbidding object pickles."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from enjade.api._archive import save_arrays


@pytest.mark.parametrize("compressed", [False, True])
def test_archive_matches_numpy(compressed: bool, tmp_path: Path) -> None:
    matrix = np.asfortranarray(np.arange(12, dtype=np.float32).reshape(3, 4))
    metadata = np.array('{"name": "scene"}')
    integer = np.arange(3, dtype=np.int32)
    expected, actual = BytesIO(), BytesIO()
    if compressed:
        np.savez_compressed(expected, matrix=matrix, metadata=metadata, integer=integer)
    else:
        np.savez(expected, matrix=matrix, metadata=metadata, integer=integer)
    arrays = {"matrix": matrix, "metadata": metadata, "integer": integer}
    save_arrays(actual, arrays, compressed=compressed)
    assert actual.getvalue() == expected.getvalue()
    assert not actual.closed
    save_arrays(tmp_path / "output", arrays, compressed=compressed)
    assert (tmp_path / "output.npz").read_bytes() == expected.getvalue()


def test_archive_rejects_object_arrays() -> None:
    with pytest.raises(ValueError, match="Object arrays cannot be saved"):
        save_arrays(BytesIO(), {"unsafe": np.array([object()], dtype=object)})
