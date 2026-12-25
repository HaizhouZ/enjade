"""Deterministic CUDA assembly of paired shell interface forces."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from enjade.aot.dispatch import native_fields, native_pointers, solver_library
from enjade.common import runtime as gpu


class _Args(ct.Structure):
    _fields_ = native_fields(
        (ct.c_int, "count n"),
        (ct.c_double, "stiffness start end"),
        (ct.c_void_p, "pairs rows order shape geometry peak values error"),
    )


@lru_cache
def _launch():
    return solver_library(
        "cohesion", cohesive_launch=[ct.POINTER(_Args), ct.c_int] + [ct.c_void_p] * 4
    ).cohesive_launch


class Interface:
    def __init__(self, layer):
        self.launch = _launch()
        pairs = layer._pairs
        offset = np.r_[0, np.cumsum(np.bincount(pairs.ravel(), minlength=layer._size))]
        if offset[-1] > np.iinfo(np.int32).max:
            raise ValueError("Too many interface corners")
        geometry = np.column_stack(
            (layer.area, layer._height, layer._tangent.reshape(-1, 6))
        )
        self.pairs = gpu.tensor(pairs, dtype="int32")
        self.rows = gpu.tensor(offset, dtype="int32")
        self.order = gpu.tensor(np.argsort(pairs.ravel(), kind="stable"), dtype="int32")
        self.shape = (
            None if layer._layout.shape is None else gpu.tensor(layer._layout.shape)
        )
        self.geometry = gpu.tensor(geometry)
        self.peak = gpu.empty(layer.peak.shape, dtype="float64")
        self.values = gpu.empty((len(pairs), 6, 3), dtype="float64")
        self.error = gpu.zeros((1,), dtype="int32")
        self.size = layer._size
        self.extra = None
        # All geometry and history pointers remain stable until a topology rebind.
        self.args = _Args(
            len(pairs), self.size, 0, 0, 0,
            *native_pointers(self.pairs, self.rows, self.order, self.shape, self.geometry,
                             self.peak, self.values, self.error),
        )

    def evaluate(self, law, x, load=None, external=0.0):
        if (
            x.shape != (self.size, 3)
            or x.dtype != "float32"
            or not x.is_contiguous()
        ):
            raise ValueError("Expected contiguous float32 shell positions")
        extra = None
        if load is not None:
            if (
                load.shape != x.shape
                or load.dtype != x.dtype
                or not load.is_contiguous()
            ):
                raise ValueError("Expected contiguous float32 shell forces")
            if not np.isscalar(external) or external != 0:
                if self.extra is None:
                    self.extra = gpu.empty(x.shape, dtype="float64")
                self.extra.copy_(np.broadcast_to(external, x.shape))
                extra = self.extra.data_ptr()
        args = self.args
        args.stiffness = law.stiffness
        args.start, args.end = law.thresholds
        self.error.zero_()
        self.launch(
            ct.byref(args),
            ct.sizeof(args),
            x.data_ptr(),
            None if load is None else load.data_ptr(),
            extra,
            gpu.current_stream().cuda_stream,
        )
        status = self.error.item()
        if status & 1:
            raise ValueError("Invalid cohesive triangle")
        if status & 2:
            raise ValueError("Nonfinite cohesive load")
