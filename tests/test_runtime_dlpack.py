import ctypes
import gc
import weakref

import pytest

from enjade.backend import runtime as gpu


def test_dlpack_destructor_is_independent_of_shared_ctypes_signature(
    monkeypatch: pytest.MonkeyPatch,
):
    # A consumer can install a py_object signature after enjade imported.
    # The capsule destructor still receives a raw pointer.
    monkeypatch.setattr(
        ctypes.pythonapi.PyCapsule_IsValid,
        "argtypes",
        [ctypes.py_object, ctypes.c_char_p],
    )
    monkeypatch.setattr(
        ctypes.pythonapi.PyCapsule_GetPointer,
        "argtypes",
        [ctypes.py_object, ctypes.c_char_p],
    )
    array = gpu.empty((4,), device="cpu")
    allocation = weakref.ref(array.allocation)
    capsule = array.__dlpack__()
    del array
    assert allocation() is not None
    del capsule
    gc.collect()
    assert allocation() is None


def test_flat_descriptor_belongs_to_view():
    import pytest

    storage = gpu.empty((5, 4), device="cpu")
    left, right = storage[:2], storage[2:]
    flat = right.cute_flat
    assert flat is right.cute_flat
    assert flat is not left.cute_flat
    assert flat is not right.as_cute()
    assert flat.shape == (12,)
    row = storage[1]
    assert row.cute_flat is row.as_cute()
    with pytest.raises(ValueError, match="contiguous"):
        _ = storage[:, :2].cute_flat

    allocation = weakref.ref(storage.allocation)
    del storage, left, right, row
    gc.collect()
    assert allocation() is not None
    del flat
    gc.collect()
    assert allocation() is None
