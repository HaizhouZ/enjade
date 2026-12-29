"""CUDA tensors, streams and device-owned graph execution.

Tensor views retain native storage ownership and expose the DLPack protocol.
Compilation and tensor arithmetic do not occur here.
"""

import ctypes
import errno
import gc
import math
import os
import re
import socket
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from functools import cached_property, lru_cache
from numbers import Integral
from threading import Lock, local
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from cutlass.base_dsl.jit_executor import JitCompiledFunction

import numpy as np
import cuda.bindings.runtime as cudart
import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute


_device_memset = {1: cuda.cuMemsetD8Async, 2: cuda.cuMemsetD16Async, 4: cuda.cuMemsetD32Async}


float32, int32, int8, uint8 = "float32", "int32", "int8", "uint8"
uint16, uint32, int64, float16 = "uint16", "uint32", "int64", "float16"


@lru_cache(maxsize=1)
def _storage_kernels():
    from enjade.aot.dispatch import programs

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


class CudaExecutionError(RuntimeError):
    """A device execution fault requiring a CUDA worker restart."""

    def __init__(self, operation, code):
        self.operation = operation
        self.code = int(code)
        super().__init__(f"CUDA execution error {self.code} reported by {operation}")


# CUDA driver_types.h marks these errors as requiring process restart.
# Launch configuration, resource and ordinary argument errors are recoverable.
_FATAL_CUDA_ERRORS = frozenset(
    int(code)
    for code in (
        cudart.cudaError_t.cudaErrorContained,
        cudart.cudaError_t.cudaErrorIllegalAddress,
        cudart.cudaError_t.cudaErrorLaunchTimeout,
        cudart.cudaError_t.cudaErrorAssert,
        cudart.cudaError_t.cudaErrorHardwareStackError,
        cudart.cudaError_t.cudaErrorIllegalInstruction,
        cudart.cudaError_t.cudaErrorMisalignedAddress,
        cudart.cudaError_t.cudaErrorInvalidAddressSpace,
        cudart.cudaError_t.cudaErrorInvalidPc,
        cudart.cudaError_t.cudaErrorLaunchFailure,
        cudart.cudaError_t.cudaErrorTensorMemoryLeak,
        cudart.cudaError_t.cudaErrorMpsClientTerminated,
        cudart.cudaError_t.cudaErrorExternalDevice,
    )
)


def _check_execution_error(operation, code):
    if int(code) in _FATAL_CUDA_ERRORS:
        raise CudaExecutionError(operation, code)


def raise_cuda_error(operation, code):
    """Report a nonzero cudaError_t returned by a native solver entry."""
    _check_execution_error(operation, code)
    raise RuntimeError(f"{operation} failed with CUDA error {code}")


def _cuda(function, *args):
    result = function(*args)
    if int(result[0]) != 0:
        _check_execution_error(getattr(function, "__name__", type(function).__name__), result[0])
        raise RuntimeError(f"CUDA call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


@dataclass(frozen=True, slots=True)
class Device:
    index: int = 0
    kind: str = "cuda"

    def dlpack_device_type(self):
        return 1 if self.kind == "cpu" else 2

    def __str__(self):
        return self.kind if self.kind == "cpu" else f"cuda:{self.index}"


_gpu_lock_mutex = Lock()
_gpu_process_locks: dict[str, ExitStack] = {}


def gpu_pci_bus_id(device: str | Device | None = None) -> str:
    """Return the physical PCI bus ID (e.g. '0000:01:00.0') for a CUDA device."""
    index = int(_cuda(cudart.cudaGetDevice)) if device is None else _device(device).index
    raw = _cuda(cudart.cudaDeviceGetPCIBusId, 32, index)
    if isinstance(raw, bytes):
        return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip().lower()
    return str(raw).split("\x00", 1)[0].strip().lower()


def _acquire_file_lock(bus_id: str) -> int:
    safe_id = re.sub(r"[^0-9a-zA-Z_.-]", "_", bus_id)
    path = os.path.join(tempfile.gettempdir(), f"enjade-gpu-{safe_id}.lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
            raise BlockingIOError(exc.errno, exc.strerror) from None
        raise
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    except OSError:
        pass
    return fd


def acquire_gpu_process_lock(device: str | Device | None = None) -> str | None:
    """Enforce single EnJade process ownership per physical GPU (cross-platform).

    Prevents concurrent multi-process CUDA Graph execution on the same GPU,
    which triggers an NVIDIA R580 + Ada cross-process GPCCLIENT_GCC Xid 31 fault.
    Set ENJADE_ALLOW_MULTI_PROCESS=1 to bypass for driver verification.
    """
    if os.environ.get("ENJADE_ALLOW_MULTI_PROCESS", "").strip().lower() in ("1", "true", "yes"):
        return None
    bus_id = gpu_pci_bus_id(device)
    with _gpu_lock_mutex:
        if bus_id in _gpu_process_locks:
            return bus_id
        with ExitStack() as locks:
            # The Linux socket spans TMPDIRs and users. Keep the file lock for
            # older processes and for shared directories across network namespaces.
            try:
                if sys.platform == "linux":
                    sock = locks.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
                    sock.bind(f"\0enjade-gpu-{bus_id}")
                try:
                    fd = _acquire_file_lock(bus_id)
                except PermissionError:
                    if sys.platform != "linux":
                        raise
                else:
                    locks.callback(os.close, fd)
            except OSError as exc:
                if not isinstance(exc, BlockingIOError) and exc.errno != errno.EADDRINUSE:
                    raise
                raise RuntimeError(
                    f"GPU {bus_id} is already in use by another EnJade process. "
                    "Use a single process with larger num_envs, assign a separate GPU via "
                    "CUDA_VISIBLE_DEVICES, or set ENJADE_ALLOW_MULTI_PROCESS=1 to override."
                ) from None
            _gpu_process_locks[bus_id] = locks.pop_all()
        return bus_id


def _device(value: str | Device = "cuda") -> Device:
    if isinstance(value, Device):
        return value
    value = str(value)
    if value == "cpu":
        return Device(0, "cpu")
    if value == "cuda":
        return Device(0, "cuda")
    if value.startswith("cuda:"):
        return Device(int(value.split(":", 1)[1]), "cuda")
    raise ValueError(f"Unsupported device: {value}")


class _Allocation:
    def __init__(self, nbytes, device, *, sparse=False):
        self.device = device
        self.nbytes = nbytes
        self.host = None
        if device.kind == "cpu":
            self.host = np.empty(max(nbytes, 1), dtype=np.uint8)
            self.address = self.host.ctypes.data
        else:
            _cuda(cudart.cudaSetDevice, device.index)
            if sparse and _device_attribute(device, cudart.cudaDeviceAttr.cudaDevAttrConcurrentManagedAccess):
                # Fault in a short working prefix before graph replay. The tail
                # remains demand-paged even for worst-case contact capacities.
                self.address = int(_cuda(cudart.cudaMallocManaged, max(nbytes, 1), 1))
                stream = _active.get()
                if nbytes and (stream is None or stream.device.index == device.index):
                    location = cudart.cudaMemLocation()
                    location.type = cudart.cudaMemLocationType.cudaMemLocationTypeDevice
                    location.id = device.index
                    _cuda(cudart.cudaMemPrefetchAsync, self.address, min(nbytes, 128 << 10),
                          location, 0, stream.cuda_stream if stream else 0)
            else:
                self.address = int(_cuda(cudart.cudaMalloc, max(nbytes, 1)))

    def __del__(self, _set_device=cudart.cudaSetDevice, _free=cudart.cudaFree):
        if self.device.kind == "cuda" and getattr(self, "address", 0):
            _set_device(self.device.index)
            _free(self.address)
            self.address = 0


# CUDA graphs store raw addresses. The graph, rather than the transient
# capture callback, owns the allocations referenced by its commands.
_capture_storage: ContextVar[set[_Allocation] | None] = ContextVar(
    "vertex_capture_storage", default=None
)


def strides(shape):
    return _contiguous_strides(tuple(shape))


@lru_cache(maxsize=512)
def _contiguous_strides(shape):
    shape = tuple(map(int, shape))
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


@lru_cache(maxsize=64)
def _dtype_name(dtype: np.dtype) -> str:
    return dtype.name


class Tensor:
    """The native Tensor, with the simulator's storage views and transfer methods."""

    def __init__(self, allocation, shape, dtype, steps=None, byte_offset=0):
        self._allocation = allocation
        self.shape = tuple(shape)
        self.strides = tuple(strides(self.shape) if steps is None else steps)
        self.dtype = _dtype_name(np.dtype(dtype))
        self.device = allocation.device
        self.ndim = len(self.shape)
        self._offset = int(byte_offset)
        self._cute_views: dict[int, cute.Tensor] = {}

    def __len__(self):
        return self.shape[0]

    def numel(self):
        return math.prod(self.shape)

    def is_contiguous(self):
        return self.numel() == 0 or all(size <= 1 or step == expected for size, step, expected in zip(self.shape, self.strides, strides(self.shape)))

    def _retain_for_capture(self):
        resources = _capture_storage.get()
        if resources is not None:
            resources.add(self._allocation)

    def data_ptr(self):
        self._retain_for_capture()
        return self._allocation.address + self._offset

    def as_cute(self, leading_dim: int | None = None) -> cute.Tensor:
        """Cache descriptors per layout. Row-major tensors default to their last axis."""
        if leading_dim is None:
            leading_dim = self.ndim - 1
        if leading_dim not in self._cute_views:
            self._cute_views[leading_dim] = cute.runtime.from_dlpack(self).mark_layout_dynamic(
                leading_dim=leading_dim
            )
            # BoundLaunch can be constructed before capture and invoked
            # without another call to Tensor.as_cute().
            setattr(self._cute_views[leading_dim], "_vertex_allocation", self._allocation)
        self._retain_for_capture()
        return self._cute_views[leading_dim]

    @property
    def cute_flat(self) -> cute.Tensor:
        self._retain_for_capture()
        return self._cute_flat

    @cached_property
    def _cute_flat(self) -> cute.Tensor:
        """Share a rank-one AOT descriptor across consumers of this exact view."""
        # The same allocation can have multiple offsets, shapes and dtypes.
        # Keep ownership local to the view, including after a solver rebind.
        if self.strides == (1,):
            return self.as_cute(0)
        return self.view(-1).as_cute(0)

    @property
    def cute_pointer(self) -> cute.Pointer:
        self._retain_for_capture()
        return self._cute_pointer

    @cached_property
    def _cute_pointer(self) -> cute.Pointer:
        """Expose the address of this view and keep its allocation alive."""
        dtype = cutlass.Boolean if self.dtype == "bool" else cutlass.dtype(self.dtype.capitalize())
        space = cute.AddressSpace.gmem if self.device.kind == "cuda" else cute.AddressSpace.generic
        pointer = cute.runtime.make_ptr(dtype, self.data_ptr(), space, assumed_align=self.element_size())
        # CuTe stores the address only. A bound launch may outlive the source view.
        setattr(pointer, "_vertex_allocation", self._allocation)
        return pointer

    def element_size(self):
        return np.dtype(self.dtype).itemsize

    def _view(self, shape, steps, offset=0):
        if len(shape) != len(steps) or any(x < 0 for x in (*shape, *steps)) or offset < 0:
            raise ValueError("Invalid tensor view")
        byte_offset = self._offset + offset * self.element_size()
        last = byte_offset + (sum((n - 1) * step for n, step in zip(shape, steps)) + 1) * self.element_size()
        if math.prod(shape) and last > self._allocation.nbytes:
            raise ValueError("Tensor view exceeds storage")
        return Tensor(self._allocation, shape, self.dtype, steps, byte_offset)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], str):
            if not self.is_contiguous():
                raise ValueError("Reinterpreting a Tensor requires contiguous storage")
            dtype = shape[0]
            if np.dtype(self.dtype) == np.dtype(dtype):
                return self
            dims = list(self.shape)
            if not dims:
                raise ValueError("Reinterpreting a scalar Tensor is unsupported")
            size = dims[-1] * self.element_size()
            itemsize = np.dtype(dtype).itemsize
            if size % itemsize or self._offset % itemsize:
                raise ValueError("Tensor view dtype has incompatible size or alignment")
            dims[-1] = size // itemsize
            return Tensor(self._allocation, dims, dtype, strides(dims), self._offset)
        shape = (
            tuple(shape[0])
            if len(shape) == 1 and isinstance(shape[0], (tuple, list))
            else shape
        )
        if shape.count(-1) > 1 or any(n < -1 for n in shape):
            raise ValueError("Tensor reshape has incompatible size")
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
                size = self.numel() * self.element_size()
                if self.device.kind == source.device.kind == "cpu":
                    ctypes.memmove(self.data_ptr(), source.data_ptr(), size)
                else:
                    owner = current_stream()
                    _cuda(cudart.cudaMemcpyAsync, self.data_ptr(), source.data_ptr(), size,
                          cudart.cudaMemcpyKind.cudaMemcpyDefault, owner.cuda_stream)
                    if self.device.kind == "cpu" or source.device.kind == "cpu":
                        owner.synchronize()
            elif self.ndim <= 2 and self.device.kind == source.device.kind == "cuda":
                source_matrix = source._storage_matrix()
                target_matrix = self._storage_matrix()
                _storage_kernels()[np.dtype(self.dtype)][0](
                    source_matrix.cute_pointer,
                    target_matrix.cute_pointer,
                    target_matrix.shape[0], target_matrix.shape[1],
                    source_matrix.strides[0], source_matrix.strides[1],
                    target_matrix.strides[0], target_matrix.strides[1],
                    cuda.CUstream(current_stream().cuda_stream),
                )
            else:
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
                if self.device.kind == "cpu":
                    ctypes.memmove(self.data_ptr(), values.ctypes.data, values.nbytes)
                else:
                    # A pageable H2D cudaMemcpy can return after staging on
                    # the default stream. Nonblocking consumers need the DMA
                    # ordered on their stream. Retain the host array until done.
                    owner = current_stream()
                    _cuda(cudart.cudaMemcpyAsync, self.data_ptr(), values.ctypes.data,
                          values.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                          owner.cuda_stream)
                    owner.synchronize()
            else:
                for i in range(self.shape[0]):
                    self[i].copy_(values[i])
        return self

    def fill_(self, value):
        if not self.numel():
            return self
        if self.device.dlpack_device_type() == 1:
            return self.copy_(np.full(self.shape, value, self.dtype))
        contiguous = self.is_contiguous()
        if contiguous or self.ndim <= 2:
            itemsize = self.element_size()
            value_bits = np.asarray(value, dtype=self.dtype)
            if contiguous and itemsize in _device_memset:
                bits = int(value_bits.view(f"u{itemsize}"))
                _cuda(_device_memset[itemsize], self.data_ptr(), bits, self.numel(), current_stream().native_handle)
                return self
            bits = int(value_bits.view(f"i{itemsize}"))
            matrix = self._storage_matrix()
            _storage_kernels()[np.dtype(self.dtype)][1](
                self.cute_pointer,
                matrix.shape[0], matrix.shape[1], matrix.strides[0], matrix.strides[1], bits,
                cuda.CUstream(current_stream().cuda_stream),
            )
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
        if self.device.kind == "cuda" and self.is_contiguous():
            size = self.numel() * self.element_size()
            if size:
                _cuda(cudart.cudaMemsetAsync, self.data_ptr(), 0, size, current_stream().cuda_stream)
            return self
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
        source = self.contiguous()
        if source.device.kind == "cpu":
            ctypes.memmove(values.ctypes.data, source.data_ptr(), values.nbytes)
        else:
            owner = current_stream()
            _cuda(cudart.cudaMemcpyAsync, values.ctypes.data, source.data_ptr(), values.nbytes,
                  cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, owner.cuda_stream)
            owner.synchronize()
        return values

    def __dlpack_device__(self):
        return self.device.dlpack_device_type(), self.device.index

    def __dlpack__(self, stream=None, *, max_version=None, dl_device=None, copy=None):
        if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
            raise BufferError("DLPack device transfer is not supported")
        if copy:
            return self.clone().__dlpack__(stream=stream)
        if stream is not None and self.device.kind == "cuda":
            source = current_stream().cuda_stream
            destination = int(stream)
            if destination != -1 and destination != source and not (destination == 1 and source == 0):
                event = _cuda(cudart.cudaEventCreateWithFlags, cudart.cudaEventDisableTiming)
                try:
                    _cuda(cudart.cudaEventRecord, event, source)
                    _cuda(cudart.cudaStreamWaitEvent, destination, event, 0)
                finally:
                    _cuda(cudart.cudaEventDestroy, event)
        return _dlpack_capsule(self)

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


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int),
                ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLDeleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", _DLDeleter)]


@_DLDeleter
def _dlpack_release(managed, _is_finalizing=sys.is_finalizing):
    if _is_finalizing():
        return
    holder = ctypes.cast(managed.contents.manager_ctx, ctypes.py_object).value
    _decref(holder)


# A shared ctypes.pythonapi attribute can be reconfigured by another
# DLPack binding imported later. Keep private signatures for raw pointers
# passed by the capsule destructor and retain the GIL in every call.
_capsule_new = ctypes.PYFUNCTYPE(
    ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
)(("PyCapsule_New", ctypes.pythonapi))
_capsule_valid = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_IsValid", ctypes.pythonapi)
)
_capsule_get = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)
_incref = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("Py_IncRef", ctypes.pythonapi))
_decref = ctypes.PYFUNCTYPE(None, ctypes.py_object)(("Py_DecRef", ctypes.pythonapi))

@ctypes.CFUNCTYPE(None, ctypes.c_void_p)
def _dlpack_capsule_destructor(capsule, _is_finalizing=sys.is_finalizing):
    # Shutdown clears module globals before CuTe releases its cached capsules.
    if _is_finalizing():
        return
    if _capsule_valid(capsule, b"dltensor"):
        pointer = _capsule_get(capsule, b"dltensor")
        if pointer:
            _dlpack_release(ctypes.cast(pointer, ctypes.POINTER(_DLManagedTensor)))


class _DLPackOwner:
    def __init__(self, value):
        # The capsule owns storage, not Tensor: cached descriptors must not form
        # a cycle through the manually retained DLPack owner.
        self.value = value._allocation
        self.capsule_destructor = _dlpack_capsule_destructor
        self.shape = (ctypes.c_int64 * value.ndim)(*value.shape)
        self.strides = (ctypes.c_int64 * value.ndim)(*value.strides)
        dtype = np.dtype(value.dtype)
        code = {"i": 0, "u": 1, "f": 2, "b": 6}.get(dtype.kind)
        if code is None:
            raise TypeError(f"Unsupported DLPack dtype: {dtype}")
        tensor = _DLTensor(value.data_ptr(), _DLDevice(*value.__dlpack_device__()), value.ndim,
                           _DLDataType(code, dtype.itemsize * 8, 1), self.shape, self.strides, 0)
        self.managed = _DLManagedTensor(tensor, id(self), _dlpack_release)


def _dlpack_capsule(value):
    owner = _DLPackOwner(value)
    _incref(owner)
    try:
        return _capsule_new(ctypes.addressof(owner.managed), b"dltensor", ctypes.cast(_dlpack_capsule_destructor, ctypes.c_void_p))
    except BaseException:
        _decref(owner)
        raise


def empty(shape, *, dtype=float32, device="cuda", sparse=False):
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    if any((type(n) is not int and not isinstance(n, Integral)) or n < 0 for n in shape):
        raise ValueError("Tensor dimensions must be nonnegative integers")
    target = _device(device)
    shape = tuple(map(int, shape))
    return Tensor(_Allocation(math.prod(shape) * np.dtype(dtype).itemsize, target, sparse=sparse), shape, dtype)


def host_array(values, dtype=None):
    """Read model data on the host, reusing NumPy storage when possible."""
    if isinstance(values, Tensor):
        values = values.numpy()
    return np.asarray(values, dtype=dtype)


def tensor(values, *, dtype=None, device="cuda"):
    if isinstance(values, Tensor):
        if dtype is not None and str(dtype) != values.dtype:
            raise TypeError("Tensor dtype conversion requires a device kernel")
        return empty(values.shape, dtype=values.dtype, device=device).copy_(values)
    values = np.asarray(values, dtype=dtype)
    return empty(values.shape, dtype=values.dtype.name, device=device).copy_(values)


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
    return int(_cuda(cudart.cudaDeviceGetAttribute, kind, target.index))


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
    attr = cudart.cudaDeviceAttr
    return DevicePropertiesData(
        major=_device_attribute(target, attr.cudaDevAttrComputeCapabilityMajor),
        minor=_device_attribute(target, attr.cudaDevAttrComputeCapabilityMinor),
        max_threads_per_block=_device_attribute(target, attr.cudaDevAttrMaxThreadsPerBlock),
        shared_memory_per_block=_device_attribute(target, attr.cudaDevAttrMaxSharedMemoryPerBlock),
        multi_processor_count=_device_attribute(target, attr.cudaDevAttrMultiProcessorCount),
        max_threads_per_sm=_device_attribute(target, attr.cudaDevAttrMaxThreadsPerMultiProcessor),
        shared_memory_per_sm=_device_attribute(target, attr.cudaDevAttrMaxSharedMemoryPerMultiprocessor),
        shared_memory_per_block_optin=_device_attribute(target, attr.cudaDevAttrMaxSharedMemoryPerBlockOptin),
    )


_active = ContextVar("vertex_cuda_stream", default=None)


class Stream:
    def __init__(self, target: str | Device = "cuda", handle=None):
        self.device = _device(target)
        if self.device.kind != "cuda":
            raise ValueError("CUDA streams require a CUDA device")
        _cuda(cudart.cudaSetDevice, self.device.index)
        self.owned = handle is None
        self.cuda_stream = int(_cuda(cudart.cudaStreamCreate)) if handle is None else int(handle)
        self.native_handle = cuda.CUstream(self.cuda_stream)

    def wait_stream(self, other):
        if self is other:
            return
        event = _cuda(cudart.cudaEventCreateWithFlags, cudart.cudaEventDisableTiming)
        try:
            _cuda(cudart.cudaEventRecord, event, other.cuda_stream)
            _cuda(cudart.cudaStreamWaitEvent, self.cuda_stream, event, 0)
        finally:
            _cuda(cudart.cudaEventDestroy, event)

    def synchronize(self):
        _cuda(cudart.cudaStreamSynchronize, self.cuda_stream)

    def __del__(self, _destroy=cudart.cudaStreamDestroy):
        if getattr(self, "owned", False):
            _destroy(self.cuda_stream)



@lru_cache(maxsize=1)
def default_stream():
    return Stream(handle=0)


def current_stream():
    return _active.get() or default_stream()


class BoundLaunch:
    """Prepare immutable AOT arguments once and launch on the caller's CUDA stream."""

    def __init__(self, kernel, *arguments):
        function = cast("JitCompiledFunction", kernel)
        self._arguments = arguments  # Own the tensor and pointer descriptors.
        packed, self._adapters = function.generate_execution_args(*arguments, cuda.CUstream(0))
        self._fixed = tuple(packed[:-1])
        self._function = function
        self._thread = local()

    def _launch_args(self):
        try:
            return self._thread.launch
        except AttributeError:
            executor = self._function.to()
            # CuTe export_to_c emits void** arguments ending in &stream and &cuda_status.
            # A submitter may run concurrently with the same binding on another stream.
            status = ctypes.c_int32()
            argv = (ctypes.c_void_p * (len(self._fixed) + 2))(
                *self._fixed, None, ctypes.addressof(status)
            )
            self._thread.launch = (executor.capi_func, argv, status)
            return self._thread.launch

    @classmethod
    def from_arguments(cls, kernel, arguments):
        """Bind now and refresh when a caller replaces a runtime argument."""
        bound = cls(kernel, *arguments())

        def submit():
            nonlocal bound
            values = arguments()
            if values != bound._arguments:
                bound = cls(kernel, *values)
            bound()

        return submit

    def __call__(self) -> None:
        resources = _capture_storage.get()
        if resources is not None:
            for argument in self._arguments:
                storage = getattr(argument, "_vertex_allocation", None)
                if storage is not None:
                    resources.add(storage)
        invoke, argv, status = self._launch_args()
        argv[-2] = current_stream().native_handle.getPtr()
        invoke(argv)
        if status.value:
            _check_execution_error("AOT kernel launch", status.value)
            from cutlass.base_dsl.runtime.cuda import create_cuda_runtime_error

            raise create_cuda_runtime_error(status.value)

    def with_handle(self, handle: int) -> None:
        """Set the final int64 conditional handle for this launch."""
        if not handle:
            return self()
        _, argv, _ = self._launch_args()
        condition = ctypes.c_int64(handle)
        original = argv[-3]
        argv[-3] = ctypes.addressof(condition)
        try:
            self()
        finally:
            argv[-3] = original


@contextmanager
def stream(value):
    token = _active.set(value)
    try:
        yield
    finally:
        _active.reset(token)


def synchronize():
    _cuda(cudart.cudaDeviceSynchronize)


def memory_info():
    return _cuda(cudart.cudaMemGetInfo)


def is_current_stream_capturing():
    status = _cuda(cudart.cudaStreamIsCapturing, current_stream().cuda_stream)
    return int(status) != int(cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone)


@lru_cache(maxsize=1)
def _graph_library():
    from enjade.aot.library import load_runtime

    lib = load_runtime()
    lib.vertex_graph_create.restype = ctypes.c_void_p
    lib.vertex_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.vertex_graph_begin.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.vertex_graph_end.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.vertex_graph_launch.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.vertex_graph_launch_batch.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int, ctypes.c_int64,
    ]
    lib.vertex_capture_tail.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p)]
    lib.vertex_capture_depend.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int]
    lib.vertex_conditional_handle.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64)]
    lib.vertex_conditional_begin.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
                                             ctypes.c_uint64, ctypes.POINTER(ctypes.c_int64)]
    lib.vertex_conditional_next.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.vertex_conditional_end.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    return lib


def _graph_check(error, operation="CUDA graph operation"):
    if error:
        _check_execution_error(operation, error)
        raise RuntimeError(f"CUDA graph operation failed: {error}")


def independent(left, right):
    """Record independent work under one predecessor, then join both tails."""
    if not is_current_stream_capturing():
        left()
        right()
        return
    lib = _graph_library()
    stream_id = current_stream().cuda_stream
    start, tail = ctypes.c_void_p(), ctypes.c_void_p()
    _graph_check(lib.vertex_capture_tail(stream_id, start))
    left()
    _graph_check(lib.vertex_capture_tail(stream_id, tail))
    if not start.value or not tail.value or tail.value == start.value:
        right()
        return
    _graph_check(lib.vertex_capture_depend(stream_id, start, 0))
    right()
    _graph_check(lib.vertex_capture_depend(stream_id, tail, 1))


_capture_gc_lock = Lock()
_capture_gc_users = 0
_restore_gc = False


@contextmanager
def _suspend_capture_gc():
    # A finalizer on a capturing thread may call cudaFree. GC is process-wide.
    global _capture_gc_users, _restore_gc
    with _capture_gc_lock:
        if _capture_gc_users == 0:
            _restore_gc = gc.isenabled()
            gc.disable()
        _capture_gc_users += 1
    try:
        yield
    finally:
        with _capture_gc_lock:
            _capture_gc_users -= 1
            if _capture_gc_users == 0 and _restore_gc:
                gc.enable()


# Child streams record conditional bodies only. Each capture owns its idle
# streams, so sibling bodies can reuse them without joining world execution.
_capture_streams: ContextVar[list[Stream] | None] = ContextVar("capture_streams", default=None)


def conditional_stream() -> Stream | None:
    """Defer child stream selection to capture when pooling is enabled."""
    if os.environ.get("ENJADE_POOL_CAPTURE_STREAMS") == "1":
        return None
    return Stream()


class Graph:
    """CUDA graph retaining its capture stream and resources."""

    def __init__(self):
        acquire_gpu_process_lock("cuda")
        self.stream = Stream()
        self._library = _graph_library()
        self._graph = self._library.vertex_graph_create()
        if not self._graph:
            raise MemoryError("CUDA graph allocation failed")

    def __del__(self):
        graph = getattr(self, "_graph", None)
        if graph:
            self._library.vertex_graph_destroy(graph)
            self._graph = None

    @contextmanager
    def capture(self):
        caller = current_stream()
        self.stream.wait_stream(caller)
        token = _capture_streams.set([])
        storage = set()
        scope = _capture_storage.set(storage)
        try:
            with _suspend_capture_gc(), stream(self.stream):
                _graph_check(self._library.vertex_graph_begin(self._graph, self.stream.cuda_stream))
                try:
                    yield
                except BaseException:
                    self._library.vertex_graph_end(self._graph, 0)
                    raise
                else:
                    _graph_check(self._library.vertex_graph_end(self._graph, 1))
                    self._storage = storage
        finally:
            _capture_storage.reset(scope)
            _capture_streams.reset(token)
            caller.wait_stream(self.stream)

    _parts: tuple["Graph", ...] = ()

    def capture_frames(self, frames, concurrent, previous=None, edited=None):
        """Each independent executable retains its own stream and captured storage."""
        parts = []
        token = _concurrent.set(concurrent)
        try:
            for i, frame in enumerate(frames):
                if previous is not None and i != edited:
                    parts.append(previous._parts[i])
                else:
                    part = Graph()
                    with part.capture():
                        frame()
                    parts.append(part)
        finally:
            _concurrent.reset(token)
        self._parts = tuple(parts)
        self._handles = (ctypes.c_void_p * len(parts))(*(p._graph for p in parts))
        self._concurrent = concurrent

    def replay(self):
        caller = current_stream().cuda_stream
        if self._parts:
            error = self._library.vertex_graph_launch_batch(
                self._handles, len(self._parts), self._concurrent, caller,
            )
        else:
            error = self._library.vertex_graph_launch(self._graph, caller)
        _graph_check(error, "cudaGraphLaunch")


class ConditionalMode(Enum):
    IF = 0
    WHILE = 1


# runtime.cc encodes IF and WHILE as 0 and 1. A SWITCH uses its branch
# count, with at most ten branches (nine thresholds in solver.run._row_gate).
_MAX_SWITCH_BRANCHES = 10


@contextmanager
def _capture_conditional(kind, capture_stream, prepare):
    library = _graph_library()
    parent = current_stream().cuda_stream
    idle = None
    if capture_stream is None:
        idle = _capture_streams.get()
        capture_stream = idle.pop() if idle else Stream(current_stream().device)
    child = capture_stream.cuda_stream
    handle = ctypes.c_uint64()
    _graph_check(library.vertex_conditional_handle(parent, ctypes.byref(handle)))
    if prepare is not None:
        prepare(handle.value)
    # Slot zero holds the parent node. Remaining slots are SWITCH branch graphs.
    nodes = (ctypes.c_int64 * max(1, kind))()
    _graph_check(library.vertex_conditional_begin(kind, parent, child, handle.value, nodes))
    success = False
    try:
        with stream(capture_stream):
            yield handle.value, nodes
        success = True
    finally:
        error = library.vertex_conditional_end(parent, child, nodes[0], int(success))
        if success:
            _graph_check(error)
            if idle is not None:
                idle.append(capture_stream)


@contextmanager
def conditional(kind: ConditionalMode, capture_stream, prepare=None):
    """Append a device-controlled CUDA conditional body."""
    with _capture_conditional(kind.value, capture_stream, prepare) as (handle, _):
        yield handle


def graph_switch(branch, prepare, calls):
    """Append a SWITCH. prepare writes one zero-based branch index on the parent stream."""
    count = len(calls)
    if not 2 <= count <= _MAX_SWITCH_BRANCHES:
        raise ValueError(f"A graph switch requires 2 to {_MAX_SWITCH_BRANCHES} branches")
    with _capture_conditional(count, branch, prepare) as (_, nodes):
        library = _graph_library()
        for i, call in enumerate(calls):
            if i:
                _graph_check(library.vertex_conditional_next(current_stream().cuda_stream, nodes[i]))
            call()


_concurrent = ContextVar("concurrent_worlds", default=False)


@contextmanager
def concurrent_worlds():
    token = _concurrent.set(True)
    try:
        yield
    finally:
        _concurrent.reset(token)


def is_concurrent_capture() -> bool:
    """Whether independent worlds are being captured for concurrent replay."""
    return _concurrent.get() and is_current_stream_capturing()


def by_contact_count(status, bind, maximum, *, rows_per_block=128, other=None, grid=None):
    """Bind the mesh grid for grid-stride work or dispatch by live row count."""
    if grid:
        # Only callers with grid-stride loops opt in. LP and reductions stay native.
        return bind(min(maximum, max(1, grid * 128 // rows_per_block)))
    if maximum <= 1 or status.shape[0] != 1:
        return bind(maximum)
    count = status[0, 1:2] if status.ndim == 2 else status
    second = count if other is None else other
    # Reserve the final branch for the full grid, even above 512 blocks.
    sizes = [1]
    while 2 * sizes[-1] < maximum and len(sizes) < _MAX_SWITCH_BRANCHES - 1:
        sizes.append(2 * sizes[-1])
    sizes.append(maximum)
    calls = tuple(map(bind, sizes))
    branch = conditional_stream()

    def prepare(handle):
        from enjade.aot.dispatch import programs

        programs().solver.run.row_gate(
            count.cute_pointer, second.cute_pointer, rows_per_block,
            len(calls) - 1, handle, current_stream().native_handle,
        )

    def launch():
        # A lone stream cannot hide a graph branch when no other world can use the freed SMs.
        if not is_concurrent_capture():
            return calls[-1]()
        graph_switch(branch, prepare, calls)

    return launch
