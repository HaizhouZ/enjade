import ctypes
import gc
import weakref

from enjade.common import runtime as gpu


def test_dlpack_destructor_is_independent_of_shared_ctypes_signature(monkeypatch):
    # A consumer can install a py_object signature after enjade imported.
    # The capsule destructor still receives a raw pointer.
    monkeypatch.setattr(
        ctypes.pythonapi.PyCapsule_IsValid, "argtypes",
        [ctypes.py_object, ctypes.c_char_p],
    )
    monkeypatch.setattr(
        ctypes.pythonapi.PyCapsule_GetPointer, "argtypes",
        [ctypes.py_object, ctypes.c_char_p],
    )
    array = gpu.empty((4,), device="cpu")
    allocation = weakref.ref(array._allocation)
    capsule = array.__dlpack__()
    del array
    assert allocation() is not None
    del capsule
    gc.collect()
    assert allocation() is None
