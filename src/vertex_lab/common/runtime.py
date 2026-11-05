"""TVM runtime tensors, streams and device-owned graph execution.

Tensor views retain native storage ownership. No DLPack conversion, compiler
imports, runtime compilation, or tensor arithmetic implementation lives here.
"""

import ctypes
import gc
import math
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from numbers import Integral

import numpy as np
import tvm_ffi

from vertex_lab.aot.library import load_runtime

float32, int32, int8, uint8 = "float32", "int32", "int8", "uint8"
uint16, uint32, int64, float16 = "uint16", "uint32", "int64", "float16"


@lru_cache(maxsize=1)
def _storage_kernels():
    from vertex_lab.aot.dispatch import programs

    storage = programs().common.storage
    return {
        np.dtype(np.int8): (storage.copy.int8, storage.fill.int8),
        np.dtype(np.uint8): (storage.copy.uint8, storage.fill.uint8),
        np.dtype(np.int16): (storage.copy.int16, storage.fill.int16),
        np.dtype(np.uint16): (storage.copy.uint16, storage.fill.uint16),
        np.dtype(np.int32): (storage.copy.int32, storage.fill.int32),
        np.dtype(np.uint32): (storage.copy.uint32, storage.fill.uint32),
        np.dtype(np.int64): (storage.copy.int64, storage.fill.int64),
        np.dtype(np.uint64): (storage.copy.uint64, storage.fill.uint64),
        np.dtype(np.float16): (storage.copy.float16, storage.fill.float16),
        np.dtype(np.float32): (storage.copy.float32, storage.fill.float32),
        np.dtype(np.float64): (storage.copy.float64, storage.fill.float64),
    }


@lru_cache(maxsize=None)
def native(name):
    load_runtime()
    return tvm_ffi.get_global_func(name)


def _device(value="cuda"):
    return value if isinstance(value, tvm_ffi.Device) else tvm_ffi.device(str(value))


def strides(shape):
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


class Tensor(tvm_ffi.Tensor):
    """The native Tensor, with the simulator's storage views and transfer methods."""

    def __len__(self):
        return self.shape[0]

    def data_ptr(self):
        return native("vertex.tensor_pointer")(self)

    def element_size(self):
        return np.dtype(self.dtype).itemsize

    def _view(self, shape, steps, offset=0):
        # Compilation may have registered another Tensor class with TVM FFI.
        tvm_ffi.core._set_class_tensor(Tensor)
        return native("vertex.tensor_view")(
            self,
            tvm_ffi.Shape(shape),
            tvm_ffi.Shape(steps),
            offset,
        )

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], str):
            if not self.is_contiguous():
                raise ValueError("Reinterpreting a Tensor requires contiguous storage")
            dtype = shape[0]
            if np.dtype(self.dtype) == np.dtype(dtype):
                return self
            dims = list(self.shape)
            dims[-1] = dims[-1] * self.element_size() // np.dtype(dtype).itemsize
            tvm_ffi.core._set_class_tensor(Tensor)
            return native("runtime.TVMTensorCreateView")(
                self,
                tvm_ffi.Shape(dims),
                tvm_ffi.dtype(dtype),
                0,
            )
        shape = (
            tuple(shape[0])
            if len(shape) == 1 and isinstance(shape[0], (tuple, list))
            else shape
        )
        if -1 in shape:
            total = -math.prod(shape)
            if total == 0 or self.numel() % total:
                raise ValueError("Tensor reshape has incompatible size")
            shape = tuple(self.numel() // total if n == -1 else n for n in shape)
        if math.prod(shape) != self.numel() or not self.is_contiguous():
            raise ValueError("Tensor view requires compatible contiguous storage")
        return self._view(shape, strides(shape))

    reshape = view

    def flatten(self, start_dim=0, end_dim=-1):
        end_dim %= self.ndim
        shape = (
            self.shape[:start_dim]
            + (math.prod(self.shape[start_dim : end_dim + 1]),)
            + self.shape[end_dim + 1 :]
        )
        return self.view(shape)

    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        if any(not isinstance(k, (Integral, slice)) for k in keys):
            raise TypeError("Advanced indexing belongs in explicit host diagnostics")
        if len(keys) > self.ndim:
            raise IndexError("Too many Tensor indices")
        shape, steps, offset = [], [], 0
        for dim, step, k in zip(
            self.shape, self.strides, keys + (slice(None),) * (self.ndim - len(keys))
        ):
            if isinstance(k, Integral):
                index = int(k + dim if k < 0 else k)
                if not 0 <= index < dim:
                    raise IndexError("Tensor index out of bounds")
                offset += index * step
            else:
                start, stop, stride = k.indices(dim)
                if stride <= 0:
                    raise ValueError("Tensor views require positive strides")
                offset += start * step
                shape.append(max(0, (stop - start + stride - 1) // stride))
                steps.append(step * stride)
        return self._view(tuple(shape), tuple(steps), offset)

    def __setitem__(self, key, value):
        target = self[key]
        target.copy_(value) if isinstance(
            value, (Tensor, np.ndarray)
        ) else target.fill_(value)

    def select(self, axis, index):
        if not -self.ndim <= axis < self.ndim:
            raise IndexError("Tensor axis out of bounds")
        axis %= self.ndim
        return self[(slice(None),) * axis + (index,)]

    @property
    def T(self):
        return self._view(tuple(reversed(self.shape)), tuple(reversed(self.strides)))

    def copy_(self, source):
        if isinstance(source, Tensor):
            if self.shape != source.shape or self.dtype != source.dtype:
                raise ValueError("Tensor copies require matching shapes and types")
            if not self.numel():
                return self
            if self.is_contiguous() and source.is_contiguous():
                native("vertex.tensor_copy")(source, self, current_stream().cuda_stream)
                if (
                    source.device.dlpack_device_type() == 1
                    or self.device.dlpack_device_type() == 1
                ):
                    current_stream().synchronize()
            elif (
                self.ndim <= 2
                and self.device.dlpack_device_type() != 1
                and source.device.dlpack_device_type() != 1
                and self.numel()
            ):
                _storage_kernels()[np.dtype(self.dtype)][0](
                    source._storage_matrix(), self._storage_matrix()
                )
            elif self.numel():
                for i in range(self.shape[0]):
                    self[i].copy_(source[i])
        else:
            values = np.asarray(source, dtype=self.dtype)
            if values.shape != self.shape:
                values = np.broadcast_to(values, self.shape)
            if not self.numel():
                return self
            if self.is_contiguous():
                values = np.ascontiguousarray(values)
                current_stream().synchronize()
                native("runtime.TVMTensorCopyFromBytes")(
                    self, ctypes.c_void_p(values.ctypes.data), values.nbytes
                )
            elif self.numel():
                for i in range(self.shape[0]):
                    self[i].copy_(values[i])
        return self

    def fill_(self, value):
        if not self.numel():
            return self
        if self.device.dlpack_device_type() == 1:
            return self.copy_(np.full(self.shape, value, self.dtype))
        if self.is_contiguous() or self.ndim <= 2:
            bits = int(
                np.asarray(value, dtype=self.dtype).view(
                    f"int{8 * self.element_size()}"
                )
            )
            _storage_kernels()[np.dtype(self.dtype)][1](self._storage_matrix(), bits)
        else:
            for i in range(self.shape[0]):
                self[i].fill_(value)
        return self

    def _storage_matrix(self):
        if self.ndim == 2:
            return self
        if self.is_contiguous():
            return self.view(1, self.numel())
        return self._view((1, self.numel()), (0, self.strides[0]))

    def zero_(self):
        return self.fill_(0)

    def clone(self):
        return empty(self.shape, dtype=self.dtype, device=self.device).copy_(self)

    def __deepcopy__(self, memo):
        result = self.clone()
        memo[id(self)] = result
        return result

    def contiguous(self):
        return self if self.is_contiguous() else self.clone()

    def cpu(self):
        return (
            self
            if self.device.dlpack_device_type() == 1
            else empty(self.shape, dtype=self.dtype, device="cpu").copy_(self)
        )

    def numpy(self):
        values = np.empty(self.shape, dtype=self.dtype)
        if not self.numel():
            return values
        current_stream().synchronize()
        native("runtime.TVMTensorCopyToBytes")(
            self.contiguous(), ctypes.c_void_p(values.ctypes.data), values.nbytes
        )
        return values

    def __array__(self, dtype=None, copy=None):
        if self.device.dlpack_device_type() != 1:
            raise TypeError("GPU Tensor requires explicit .numpy() export")
        return np.asarray(self.numpy(), dtype=dtype)

    def tolist(self):
        return self.numpy().tolist()

    def item(self):
        return self.numpy().item()

    def __int__(self):
        return int(self.item())

    def __float__(self):
        return float(self.item())

    def __bool__(self):
        return bool(self.item())


def empty(shape, *, dtype=float32, device="cuda"):
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    tvm_ffi.core._set_class_tensor(Tensor)
    return native("runtime.TVMTensorAllocWithScope")(
        tvm_ffi.Shape(shape),
        tvm_ffi.dtype(dtype),
        _device(device),
        None,
    )


def tensor(values, *, dtype=None, device="cuda"):
    if isinstance(values, Tensor):
        if dtype is not None and str(dtype) != values.dtype:
            raise TypeError("Tensor dtype conversion requires a device kernel")
        return empty(values.shape, dtype=values.dtype, device=device).copy_(values)
    values = np.asarray(values, dtype=dtype)
    return empty(values.shape, dtype=values.dtype, device=device).copy_(values)


def full(shape, value, *, dtype=float32, device="cuda"):
    return empty(shape, dtype=dtype, device=device).fill_(value)


def zeros(shape, *, dtype=float32, device="cuda"):
    return empty(shape, dtype=dtype, device=device).zero_()


def ones(shape, *, dtype=float32, device="cuda"):
    return empty(shape, dtype=dtype, device=device).fill_(1)


def empty_like(source):
    return empty(source.shape, dtype=source.dtype, device=source.device)


def zeros_like(source):
    return empty_like(source).zero_()


def ones_like(source):
    return empty_like(source).fill_(1)


def stack(values, dim=0):
    source = values[0]
    dim %= source.ndim + 1
    result = empty(
        source.shape[:dim] + (len(values),) + source.shape[dim:],
        dtype=source.dtype,
        device=source.device,
    )
    for i, value in enumerate(values):
        result.select(dim, i).copy_(value)
    return result


def cat(values, dim=0):
    source = values[0]
    shape = list(source.shape)
    shape[dim] = sum(x.shape[dim] for x in values)
    result = empty(shape, dtype=source.dtype, device=source.device)
    offset = 0
    for value in values:
        result[
            (slice(None),) * dim + (slice(offset, offset + value.shape[dim]),)
        ].copy_(value)
        offset += value.shape[dim]
    return result


def _device_attribute(target, kind):
    # DeviceAttrKind comes from TVM runtime/device_api.h, not a vendor enum.
    return native("runtime.GetDeviceAttr")(
        target.dlpack_device_type(), target.index, kind
    )


@dataclass(frozen=True, slots=True)
class DevicePropertiesData:
    major: int
    minor: int
    max_threads_per_block: int
    shared_memory_per_block: int
    multi_processor_count: int
    max_threads_per_sm: int
    shared_memory_per_sm: int
    shared_memory_per_block_optin: int


@lru_cache(maxsize=None)
def device_properties(device=None):
    target = _device("cuda" if device is None else device)
    major, minor = map(int, _device_attribute(target, 4).split("."))
    max_threads, shared_per_sm, shared_optin = native("vertex.device_residency")(
        target.index
    )
    return DevicePropertiesData(
        major=major,
        minor=minor,
        max_threads_per_block=_device_attribute(target, 1),
        shared_memory_per_block=_device_attribute(target, 3),
        multi_processor_count=_device_attribute(target, 7),
        max_threads_per_sm=max_threads,
        shared_memory_per_sm=shared_per_sm,
        shared_memory_per_block_optin=shared_optin,
    )


_active = ContextVar("vertex_cuda_stream", default=None)


class Stream:
    device: tvm_ffi.Device
    cuda_stream: int
    _free: Callable[[tvm_ffi.Device, int], None]
    owned: bool = False

    def __init__(self, target="cuda", handle=None):
        self.device = _device(target)
        self._free = native("runtime.Device_StreamFree")
        if handle is None:
            self.cuda_stream = native("runtime.Device_StreamCreate")(self.device)
            self.owned = True
        else:
            self.cuda_stream = handle

    def wait_stream(self, other):
        native("runtime.Device_StreamSyncFromTo")(
            self.device, other.cuda_stream, self.cuda_stream
        )

    def synchronize(self):
        native("runtime.Device_StreamSync")(self.device, self.cuda_stream)

    def __del__(self):
        if self.owned:
            self._free(self.device, self.cuda_stream)


@lru_cache(maxsize=1)
def default_stream():
    return Stream(handle=0)


def current_stream():
    return _active.get() or default_stream()


@contextmanager
def stream(value):
    token = _active.set(value)
    try:
        with tvm_ffi.use_raw_stream(value.device, value.cuda_stream):
            yield
    finally:
        _active.reset(token)


def synchronize():
    native("vertex.device_synchronize")()


def memory_info():
    target = current_stream().device
    # TVM: available global memory, total global memory. Do not cache free bytes.
    return _device_attribute(target, 15), _device_attribute(target, 14)


def profiler(start):
    native("vertex.profiler")(start)


def is_current_stream_capturing():
    return native("vertex.stream_capturing")(current_stream().cuda_stream)


class Graph:
    """TVM-owned executable, retaining its capture stream and resources."""

    stream: Stream
    _begin: Callable[[int], None]
    _end: Callable[[], None]
    _abort: Callable[[], None]
    _launch: Callable[[int], None]

    def __init__(self):
        self.stream = Stream()
        self._begin, self._end, self._abort, self._launch = native("vertex.graph")()

    @contextmanager
    def capture(self):
        caller = current_stream()
        self.stream.wait_stream(caller)
        collect = gc.isenabled()
        gc.disable()
        try:
            with stream(self.stream):
                self._begin(self.stream.cuda_stream)
                try:
                    yield
                except BaseException:
                    self._abort()
                    raise
                else:
                    self._end()
        finally:
            caller.wait_stream(self.stream)
            if collect:
                gc.enable()

    def replay(self):
        self._launch(current_stream().cuda_stream)


class ConditionalMode(Enum):
    IF = 0
    WHILE = 1


@contextmanager
def conditional(kind: ConditionalMode, capture_stream, prepare=None):
    """Append a device-controlled conditional body through the TVM backend."""
    parent = current_stream().cuda_stream
    handle = native("vertex.conditional_handle")(parent)
    if prepare is not None:
        prepare(handle)
    node = native("vertex.conditional_begin")(
        kind.value, parent, capture_stream.cuda_stream, handle
    )
    success = False
    try:
        with stream(capture_stream):
            yield handle
        success = True
    finally:
        native("vertex.conditional_end")(
            parent, capture_stream.cuda_stream, node, success
        )
