"""Native TVM tensors and streams; CUDA graph execution where TVM has no wrapper.

Tensor views retain native storage ownership. No DLPack conversion, compiler
imports, runtime compilation, or tensor arithmetic implementation lives here.
"""

import ctypes
import gc
import math
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from numbers import Integral
from types import SimpleNamespace

import numpy as np
import tvm_ffi
from cuda.bindings import driver, runtime as cu

from vertex_lab.aot.library import load_runtime

float32, int32, int8, uint8 = "float32", "int32", "int8", "uint8"
uint16, uint32, int64, float16 = "uint16", "uint32", "int64", "float16"


def checked(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA operation failed: {result[0]}")
    values = result[1:]
    return values[0] if len(values) == 1 else values


@lru_cache(maxsize=None)
def native(name):
    load_runtime()
    return tvm_ffi.get_global_func(name)


def _tensor(name, *args):
    # The offline compiler can register its own Tensor class after this module
    # loads. Native allocations/views must still return our storage interface.
    tvm_ffi.core._set_class_tensor(Tensor)
    return native(name)(*args)


def device(value="cuda"):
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

    @property
    def allocation(self):
        return getattr(self, "_allocation", self)

    def _view(self, shape, steps, offset=0):
        result = _tensor(
            "vertex.tensor_view",
            self,
            tvm_ffi.Shape(shape),
            tvm_ffi.Shape(steps),
            offset,
        )
        result._allocation = self.allocation
        return result

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], str):
            if not self.is_contiguous():
                raise ValueError("Reinterpreting a Tensor requires contiguous storage")
            dtype = shape[0]
            dims = list(self.shape)
            dims[-1] = dims[-1] * self.element_size() // np.dtype(dtype).itemsize
            result = _tensor(
                "runtime.TVMTensorCreateView",
                self,
                tvm_ffi.Shape(dims),
                tvm_ffi.dtype(dtype),
                0,
            )
            result._allocation = self.allocation
            return result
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
        return self[(slice(None),) * axis + (index,)]

    @property
    def T(self):
        return self._view(tuple(reversed(self.shape)), tuple(reversed(self.strides)))

    def copy_(self, source):
        if isinstance(source, Tensor):
            if self.shape != source.shape or self.dtype != source.dtype:
                raise ValueError("Tensor copies require matching shapes and types")
            if self.is_contiguous() and source.is_contiguous():
                native("vertex.tensor_copy")(source, self, current_stream().cuda_stream)
                if (
                    source.device.dlpack_device_type() == 1
                    or self.device.dlpack_device_type() == 1
                ):
                    current_stream().synchronize()
            elif (
                self.ndim == source.ndim == 2
                and self.strides[1] == source.strides[1] == 1
                and self.strides[0] >= self.shape[1]
                and source.strides[0] >= source.shape[1]
                and self.device.dlpack_device_type() != 1
                and source.device.dlpack_device_type() != 1
                and self.numel()
            ):
                descriptor = driver.CUDA_MEMCPY2D()
                descriptor.srcMemoryType = driver.CUmemorytype.CU_MEMORYTYPE_DEVICE
                descriptor.dstMemoryType = driver.CUmemorytype.CU_MEMORYTYPE_DEVICE
                descriptor.srcDevice, descriptor.dstDevice = (
                    source.data_ptr(),
                    self.data_ptr(),
                )
                descriptor.srcPitch = source.strides[0] * source.element_size()
                descriptor.dstPitch = self.strides[0] * self.element_size()
                descriptor.WidthInBytes = self.shape[1] * self.element_size()
                descriptor.Height = self.shape[0]
                checked(
                    driver.cuMemcpy2DAsync(descriptor, current_stream().cuda_stream)
                )
            elif self.numel():
                for i in range(self.shape[0]):
                    self[i].copy_(source[i])
        else:
            values = np.asarray(source, dtype=self.dtype)
            if values.shape != self.shape:
                values = np.broadcast_to(values, self.shape)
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
        if not self.is_contiguous():
            if (
                self.ndim == 2
                and self.strides[-1] == 1
                and self.strides[0] >= self.shape[1]
                and self.element_size() == 4
            ):
                bits = int(np.asarray(value, dtype=self.dtype).view(np.uint32))
                checked(
                    driver.cuMemsetD2D32Async(
                        self.data_ptr(),
                        self.strides[0] * 4,
                        bits,
                        self.shape[1],
                        self.shape[0],
                        current_stream().cuda_stream,
                    )
                )
            else:
                for i in range(self.shape[0]):
                    self[i].fill_(value)
        elif value == 0 or self.element_size() == 1:
            checked(
                cu.cudaMemsetAsync(
                    self.data_ptr(),
                    int(value) & 255,
                    self.numel() * self.element_size(),
                    current_stream().cuda_stream,
                )
            )
        elif self.element_size() == 4:
            bits = int(np.asarray(value, dtype=self.dtype).view(np.uint32))
            checked(
                driver.cuMemsetD32Async(
                    self.data_ptr(), bits, self.numel(), current_stream().cuda_stream
                )
            )
        else:
            raise TypeError("Unsupported fill dtype")
        return self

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
        current_stream().synchronize()
        values = np.empty(self.shape, dtype=self.dtype)
        if not self.numel():
            return values
        native("runtime.TVMTensorCopyToBytes")(
            self.contiguous(), ctypes.c_void_p(values.ctypes.data), values.nbytes
        )
        return values

    def detach(self):
        return self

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
    return _tensor(
        "runtime.TVMTensorAllocWithScope",
        tvm_ffi.Shape(shape),
        tvm_ffi.dtype(dtype),
        globals()["device"](device),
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


def zeros(shape, **options):
    return full(shape, 0, **options)


def ones(shape, **options):
    return full(shape, 1, **options)


def empty_like(source):
    return empty(source.shape, dtype=source.dtype, device=source.device)


def zeros_like(source):
    return zeros(source.shape, dtype=source.dtype, device=source.device)


def ones_like(source):
    return full(source.shape, 1, dtype=source.dtype, device=source.device)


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


@lru_cache(maxsize=None)
def device_properties(device=None):
    index = 0 if device is None else globals()["device"](device).index
    props = checked(cu.cudaGetDeviceProperties(index))
    return SimpleNamespace(
        multi_processor_count=props.multiProcessorCount,
        major=props.major,
        minor=props.minor,
        max_threads_per_block=props.maxThreadsPerBlock,
        max_threads_per_sm=props.maxThreadsPerMultiProcessor,
        shared_memory_per_block=props.sharedMemPerBlock,
        shared_memory_per_sm=props.sharedMemPerMultiprocessor,
        shared_memory_per_block_optin=props.sharedMemPerBlockOptin,
    )


_active = ContextVar("vertex_cuda_stream", default=None)


class Stream:
    def __init__(self, device="cuda", handle=None):
        self.device = globals()["device"](device)
        self._free = native("runtime.Device_StreamFree")
        self.owned = handle is None
        self.cuda_stream = (
            native("runtime.Device_StreamCreate")(self.device) if self.owned else handle
        )

    def wait_stream(self, other):
        native("runtime.Device_StreamSyncFromTo")(
            self.device, other.cuda_stream, self.cuda_stream
        )

    def synchronize(self):
        native("runtime.Device_StreamSync")(self.device, self.cuda_stream)

    def __del__(self):
        if getattr(self, "owned", False):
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
    checked(cu.cudaDeviceSynchronize())


def is_current_stream_capturing():
    return (
        checked(cu.cudaStreamIsCapturing(current_stream().cuda_stream))
        != cu.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone
    )


class Graph:
    """Fixed-step graph, retaining its capture stream and native graph ownership."""

    def __init__(self):
        self._destroy_exec = cu.cudaGraphExecDestroy
        self._destroy_graph = cu.cudaGraphDestroy
        self.stream = Stream()
        self.graph = self.executable = None

    @contextmanager
    def capture(self):
        caller = current_stream()
        self.stream.wait_stream(caller)
        collect = gc.isenabled()
        gc.disable()
        try:
            with stream(self.stream):
                checked(
                    cu.cudaStreamBeginCapture(
                        self.stream.cuda_stream,
                        cu.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal,
                    )
                )
                try:
                    yield
                finally:
                    self.graph = checked(
                        cu.cudaStreamEndCapture(self.stream.cuda_stream)
                    )
            self.executable = checked(cu.cudaGraphInstantiateWithFlags(self.graph, 0))
        finally:
            caller.wait_stream(self.stream)
            if collect:
                gc.enable()

    def replay(self):
        checked(cu.cudaGraphLaunch(self.executable, current_stream().cuda_stream))

    def __del__(self):
        if self.executable is not None:
            self._destroy_exec(self.executable)
        if self.graph is not None:
            self._destroy_graph(self.graph)


@contextmanager
def conditional(kind, capture_stream, prepare=None):
    """Append a device-controlled conditional body to the current capture."""
    parent = current_stream().cuda_stream
    graph = checked(cu.cudaStreamGetCaptureInfo(parent))[2]
    handle = checked(cu.cudaGraphConditionalHandleCreate(graph, 1, 1))
    if prepare is not None:
        prepare(int(handle))
    dependencies = checked(cu.cudaStreamGetCaptureInfo(parent))[3]
    params = cu.cudaGraphNodeParams()
    params.type = cu.cudaGraphNodeType.cudaGraphNodeTypeConditional
    params.conditional.handle = handle
    params.conditional.type = getattr(
        cu.cudaGraphConditionalNodeType, "cudaGraphCondType" + kind
    )
    params.conditional.size = 1
    node = checked(
        cu.cudaGraphAddNode(graph, dependencies, None, len(dependencies), params)
    )
    checked(
        cu.cudaStreamBeginCaptureToGraph(
            capture_stream.cuda_stream,
            params.conditional.phGraph_out[0],
            None,
            None,
            0,
            cu.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed,
        )
    )
    try:
        with stream(capture_stream):
            yield int(handle)
    finally:
        checked(cu.cudaStreamEndCapture(capture_stream.cuda_stream))
    checked(
        cu.cudaStreamUpdateCaptureDependencies(
            parent,
            [node],
            None,
            1,
            cu.cudaStreamUpdateCaptureDependenciesFlags.cudaStreamSetCaptureDependencies,
        )
    )


@contextmanager
def trace(name):
    # NVTX is profiling only; loading its C runtime does not affect simulation.
    lib = _nvtx()
    lib.nvtxRangePushA(name.encode())
    try:
        yield
    finally:
        lib.nvtxRangePop()


@lru_cache(maxsize=1)
def _nvtx():
    from importlib.metadata import distribution

    package = distribution("nvidia-nvtx")
    library = next(
        path
        for path in package.files
        if path.name in ("libnvtx3interop.so.1", "libnvToolsExt.so.1")
    )
    return ctypes.CDLL(str(package.locate_file(library)))
