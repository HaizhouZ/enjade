"""CUDA tensors, streams and device-owned graph execution.

Tensor views retain native storage ownership and expose the DLPack protocol.
Compilation and tensor arithmetic do not occur here.
"""

from __future__ import annotations

import ctypes
import errno
import gc
import math
import os
import re
import socket
import sys
import tempfile
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from functools import cache, cached_property, lru_cache
from numbers import Integral
from threading import Lock, local
from typing import TYPE_CHECKING, Protocol, overload
from weakref import finalize

from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike, DTypeLike, NDArray

from enjade.backend.aot.library import native_pointer

if TYPE_CHECKING:
    from enjade.backend.aot.library import NativeKernel, NativeStream

import cuda.bindings.driver as cuda
import cuda.bindings.runtime as cudart
import cutlass
import numpy as np
from cutlass import cute
from kCuteDSL.aot import CudaEvent, CudaGraphRunner, CudaStream, is_graph_capturing

_device_memset = {
    1: cuda.cuMemsetD8Async,
    2: cuda.cuMemsetD16Async,
    4: cuda.cuMemsetD32Async,
}


float32, int32, int8, uint8 = "float32", "int32", "int8", "uint8"
uint16, uint32, int64, float16 = "uint16", "uint32", "int64", "float16"


@lru_cache(maxsize=1)
def storage_kernels():
    from enjade.backend.aot.dispatch import programs

    storage = programs().backend.storage.kernel
    # Copy and fill move raw bits. Only the word size changes the device code.
    return {
        1: (storage.copy_int8, storage.fill_int8),
        2: (storage.copy_int16, storage.fill_int16),
        4: (storage.copy_int32, storage.fill_int32),
        8: (storage.copy_int64, storage.fill_int64),
    }


class CudaExecutionError(RuntimeError):
    """A device execution fault requiring a CUDA worker restart."""

    def __init__(self, operation: str, code: int) -> None:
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


def _check_execution_error(operation: str, code: int) -> None:
    if int(code) in _FATAL_CUDA_ERRORS:
        raise CudaExecutionError(operation, code)


def raise_cuda_error(operation: str, code: int) -> None:
    """Report a nonzero cudaError_t returned by a native solver entry."""
    _check_execution_error(operation, code)
    raise RuntimeError(f"{operation} failed with CUDA error {code}")


@overload
def cuda_call[*Args](
    function: Callable[[*Args], tuple[int]], /, *args: *Args
) -> tuple[()]: ...
@overload
def cuda_call[T, *Args](
    function: Callable[[*Args], tuple[int, T]], /, *args: *Args
) -> T: ...
@overload
def cuda_call[T, U, *Args](
    function: Callable[[*Args], tuple[int, T, U]], /, *args: *Args
) -> tuple[T, U]: ...
def cuda_call[*Args](
    function: Callable[[*Args], tuple[int, *tuple[object, ...]]], /, *args: *Args
) -> object:
    result = function(*args)
    if int(result[0]) != 0:
        _check_execution_error(
            getattr(function, "__name__", type(function).__name__), result[0]
        )
        raise RuntimeError(f"CUDA call failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def _host_copy(dst: int, src: int, size: int, *, upload: bool) -> None:
    """Enqueue on the consumer stream and retain host storage until DMA completes."""
    if is_graph_capturing():
        raise RuntimeError("Host transfers are forbidden during CUDA Graph capture")
    owner = current_stream()
    with allow_host_comm(
        reason="Finish DMA before the caller can release host storage"
    ):
        cuda_call(
            cudart.cudaMemcpyAsync,
            dst,
            src,
            size,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
            if upload
            else cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            owner.cuda_stream,
        )
        owner.synchronize()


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
    index = (
        int(cuda_call(cudart.cudaGetDevice))
        if device is None
        else _device(device).index
    )
    raw = cuda_call(cudart.cudaDeviceGetPCIBusId, 32, index)
    return raw.split(b"\x00", 1)[0].decode("ascii", errors="replace").strip().lower()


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
    if os.environ.get("ENJADE_ALLOW_MULTI_PROCESS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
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
                    sock = locks.enter_context(
                        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                    )
                    sock.bind(f"\0enjade-gpu-{bus_id}")
                try:
                    fd = _acquire_file_lock(bus_id)
                except PermissionError:
                    if sys.platform != "linux":
                        raise
                else:
                    locks.callback(os.close, fd)
            except OSError as exc:
                if (
                    not isinstance(exc, BlockingIOError)
                    and exc.errno != errno.EADDRINUSE
                ):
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
    def __init__(self, nbytes: int, device: Device, *, sparse: bool = False) -> None:
        self.device = device
        self.nbytes = nbytes
        self.host = None
        if device.kind == "cpu":
            self.host = np.empty(max(nbytes, 1), dtype=np.uint8)
            self.address = self.host.ctypes.data
        else:
            cuda_call(cudart.cudaSetDevice, device.index)
            if sparse and _device_attribute(
                device, cudart.cudaDeviceAttr.cudaDevAttrConcurrentManagedAccess
            ):
                # Fault in a short working prefix before graph replay. The tail
                # remains demand-paged even for worst-case contact capacities.
                self.address = int(
                    cuda_call(cudart.cudaMallocManaged, max(nbytes, 1), 1)
                )
                stream = _active.get()
                if nbytes and (stream is None or stream.device.index == device.index):
                    location = cudart.cudaMemLocation()
                    location.type = cudart.cudaMemLocationType.cudaMemLocationTypeDevice
                    location.id = device.index
                    cuda_call(
                        cudart.cudaMemPrefetchAsync,
                        self.address,
                        min(nbytes, 128 << 10),
                        location,
                        0,
                        stream.cuda_stream if stream else 0,
                    )
            else:
                self.address = int(cuda_call(cudart.cudaMalloc, max(nbytes, 1)))

    def __del__(
        self,
        _set_device: Callable[[int], tuple[cudart.cudaError_t]] = cudart.cudaSetDevice,
        _free: Callable[[int], tuple[cudart.cudaError_t]] = cudart.cudaFree,
    ):
        if self.device.kind == "cuda" and getattr(self, "address", 0):
            _set_device(self.device.index)
            _free(self.address)
            self.address = 0


# CUDA graphs store raw addresses. The graph, rather than the transient
# capture callback, owns the allocations referenced by its commands.
_capture_storage: ContextVar[set[_Allocation] | None] = ContextVar(
    "vertex_capture_storage", default=None
)


def strides(shape: Iterable[int]) -> tuple[int, ...]:
    return _contiguous_strides(tuple(shape))


@lru_cache(maxsize=512)
def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    shape = tuple(map(int, shape))
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


type Shape = int | Sequence[int]
type Scalar = float | int | np.generic
type Index = int | slice


def _bind_storage(descriptor: cute.Tensor | cute.Pointer, storage: _Allocation) -> None:
    """Attach the storage lifetime to the external descriptor retained by BoundLaunch."""
    vars(descriptor)["_vertex_allocation"] = storage


class Tensor:
    """The native Tensor, with the simulator's storage views and transfer methods."""

    def __init__(
        self,
        allocation: _Allocation,
        shape: Sequence[int],
        dtype: DTypeLike,
        steps: Sequence[int] | None = None,
        byte_offset: int = 0,
    ) -> None:
        self._allocation = allocation
        self.shape = tuple(shape)
        self.strides = tuple(strides(self.shape) if steps is None else steps)

        self.dtype = np.dtype(dtype).name
        self.device = allocation.device
        self.ndim = len(self.shape)
        self._offset = int(byte_offset)
        self._cute_views: dict[int, cute.Tensor] = {}

    @property
    def allocation(self) -> _Allocation:
        """Storage shared by all strided views of the same tensor."""
        return self._allocation

    def __len__(self) -> int:
        return self.shape[0]

    def numel(self) -> int:
        return math.prod(self.shape)

    def is_contiguous(self) -> bool:
        return self.numel() == 0 or all(
            size <= 1 or step == expected
            for size, step, expected in zip(
                self.shape, self.strides, strides(self.shape)
            )
        )

    def _retain_for_capture(self) -> None:
        resources = _capture_storage.get()
        if resources is not None:
            resources.add(self._allocation)

    def data_ptr(self) -> int:
        self._retain_for_capture()
        return self._allocation.address + self._offset

    def as_cute(self, leading_dim: int | None = None) -> cute.Tensor:
        """Cache descriptors per layout. Row-major tensors default to their last axis."""
        if leading_dim is None:
            leading_dim = self.ndim - 1
        if leading_dim not in self._cute_views:
            self._cute_views[leading_dim] = cute.runtime.from_dlpack(
                self
            ).mark_layout_dynamic(leading_dim=leading_dim)
            # BoundLaunch can be constructed before capture and invoked
            # without another call to Tensor.as_cute().
            _bind_storage(self._cute_views[leading_dim], self._allocation)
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
        dtype = (
            cutlass.Boolean
            if self.dtype == "bool"
            else cutlass.dtype(self.dtype.capitalize())
        )
        space = (
            cute.AddressSpace.gmem
            if self.device.kind == "cuda"
            else cute.AddressSpace.generic
        )
        pointer = native_pointer(
            dtype, self.data_ptr(), space, assumed_align=self.element_size()
        )
        # CuTe stores the address only. A bound launch may outlive the source view.
        _bind_storage(pointer, self._allocation)
        return pointer

    def element_size(self) -> int:
        return np.dtype(self.dtype).itemsize

    def strided_view(
        self, shape: Sequence[int], steps: Sequence[int], offset: int = 0
    ) -> Tensor:
        if (
            len(shape) != len(steps)
            or any(x < 0 for x in (*shape, *steps))
            or offset < 0
        ):
            raise ValueError("Invalid tensor view")
        byte_offset = self._offset + offset * self.element_size()
        last = (
            byte_offset
            + (sum((n - 1) * step for n, step in zip(shape, steps)) + 1)
            * self.element_size()
        )
        if math.prod(shape) and last > self._allocation.nbytes:
            raise ValueError("Tensor view exceeds storage")
        return Tensor(self._allocation, shape, self.dtype, steps, byte_offset)

    def column(self) -> Tensor:
        """Expose a strided vector as a column with a unit-stride minor axis."""
        if self.ndim != 1:
            raise ValueError("A column view requires a vector")
        return self.strided_view((self.shape[0], 1), (self.strides[0], 1))

    def view(self, *dimensions: int | str | Sequence[int]) -> Tensor:
        if len(dimensions) == 1 and isinstance(dimensions[0], str):
            if not self.is_contiguous():
                raise ValueError("Reinterpreting a Tensor requires contiguous storage")
            dtype = dimensions[0]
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
        if len(dimensions) == 1 and isinstance(dimensions[0], (tuple, list)):
            shape = tuple(dimensions[0])
        else:
            axes: list[int] = []
            for dim in dimensions:
                if isinstance(dim, (str, Sequence)):
                    raise TypeError("A reshape requires integer dimensions")
                axes.append(dim)
            shape = tuple(axes)
        if shape.count(-1) > 1 or any(n < -1 for n in shape):
            raise ValueError("Tensor reshape has incompatible size")
        if -1 in shape:
            total = -math.prod(shape)
            if total == 0 or self.numel() % total:
                raise ValueError("Tensor reshape has incompatible size")
            shape = tuple(self.numel() // total if n == -1 else n for n in shape)
        if math.prod(shape) != self.numel() or not self.is_contiguous():
            raise ValueError("Tensor view requires compatible contiguous storage")
        return self.strided_view(shape, strides(shape))

    reshape = view

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor:
        end_dim %= self.ndim
        shape = (
            self.shape[:start_dim]
            + (math.prod(self.shape[start_dim : end_dim + 1]),)
            + self.shape[end_dim + 1 :]
        )
        return self.view(shape)

    def __getitem__(self, key: Index | tuple[Index, ...]) -> Tensor:
        keys = key if isinstance(key, tuple) else (key,)
        if any(not isinstance(k, (Integral, slice)) for k in keys):
            raise TypeError("Advanced indexing belongs in explicit host diagnostics")
        if len(keys) > self.ndim:
            raise IndexError("Too many Tensor indices")
        shape: list[int] = []
        steps: list[int] = []
        offset = 0
        for dim, step, k in zip(
            self.shape, self.strides, keys + (slice(None),) * (self.ndim - len(keys))
        ):
            if not isinstance(k, slice):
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
        return self.strided_view(tuple(shape), tuple(steps), offset)

    def __setitem__(
        self,
        key: Index | tuple[Index, ...],
        value: Tensor | NDArray[np.generic] | Scalar,
    ) -> None:
        target = self[key]
        target.copy_(value) if isinstance(
            value, (Tensor, np.ndarray)
        ) else target.fill_(value)

    def select(self, axis: int, index: int) -> Tensor:
        if not -self.ndim <= axis < self.ndim:
            raise IndexError("Tensor axis out of bounds")
        axis %= self.ndim
        return self[(slice(None),) * axis + (index,)]

    @property
    def T(self) -> Tensor:
        return self.strided_view(
            tuple(reversed(self.shape)), tuple(reversed(self.strides))
        )

    def copy_(self, source: Tensor | ArrayLike) -> Tensor:
        if isinstance(source, Tensor):
            if self.shape != source.shape or self.dtype != source.dtype:
                raise ValueError("Tensor copies require matching shapes and types")
            if not self.numel():
                return self
            if self.is_contiguous() and source.is_contiguous():
                size = self.numel() * self.element_size()
                if self.device.kind == source.device.kind == "cpu":
                    ctypes.memmove(self.data_ptr(), source.data_ptr(), size)
                elif self.device.kind == "cpu" or source.device.kind == "cpu":
                    _host_copy(
                        self.data_ptr(),
                        source.data_ptr(),
                        size,
                        upload=source.device.kind == "cpu",
                    )
                else:
                    cuda_call(
                        cudart.cudaMemcpyAsync,
                        self.data_ptr(),
                        source.data_ptr(),
                        size,
                        cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                        current_stream().cuda_stream,
                    )
            elif self.ndim <= 2 and self.device.kind == source.device.kind == "cuda":
                source_matrix = source._storage_matrix()
                target_matrix = self._storage_matrix()
                storage_kernels()[self.element_size()][0](
                    source_matrix.cute_pointer,
                    target_matrix.cute_pointer,
                    target_matrix.shape[0],
                    target_matrix.shape[1],
                    source_matrix.strides[0],
                    source_matrix.strides[1],
                    target_matrix.strides[0],
                    target_matrix.strides[1],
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
                    _host_copy(
                        self.data_ptr(), values.ctypes.data, values.nbytes, upload=True
                    )
            else:
                for i in range(self.shape[0]):
                    self[i].copy_(values[i])
        return self

    def fill_(self, value: Scalar) -> Tensor:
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
                cuda_call(
                    _device_memset[itemsize],
                    self.data_ptr(),
                    bits,
                    self.numel(),
                    current_stream().native_handle,
                )
                return self
            bits = int(value_bits.view(f"i{itemsize}"))
            matrix = self._storage_matrix()
            storage_kernels()[self.element_size()][1](
                self.cute_pointer,
                matrix.shape[0],
                matrix.shape[1],
                matrix.strides[0],
                matrix.strides[1],
                bits,
                cuda.CUstream(current_stream().cuda_stream),
            )
        else:
            for i in range(self.shape[0]):
                self[i].fill_(value)
        return self

    def _storage_matrix(self) -> Tensor:
        if self.ndim == 2:
            return self
        if self.is_contiguous():
            return self.view(1, self.numel())
        return self.strided_view((1, self.numel()), (0, self.strides[0]))

    def zero_(self) -> Tensor:
        if self.device.kind == "cuda" and self.is_contiguous():
            size = self.numel() * self.element_size()
            if size:
                cuda_call(
                    cudart.cudaMemsetAsync,
                    self.data_ptr(),
                    0,
                    size,
                    current_stream().cuda_stream,
                )
            return self
        return self.fill_(0)

    def clone(self) -> Tensor:
        return empty(self.shape, dtype=self.dtype, device=self.device).copy_(self)

    def __deepcopy__(self, memo: dict[int, object]) -> Tensor:
        result = self.clone()
        memo[id(self)] = result
        return result

    def contiguous(self) -> Tensor:
        return self if self.is_contiguous() else self.clone()

    @overload
    def numpy(self) -> NDArray[np.generic]: ...

    @overload
    def numpy[T: np.generic](self, *, expected: type[T]) -> NDArray[T]: ...

    def numpy(self, *, expected: type[np.generic] | None = None) -> NDArray[np.generic]:
        if expected is not None and np.dtype(expected) != np.dtype(self.dtype):
            raise TypeError(f"Expected {np.dtype(expected)}, received {self.dtype}")
        values = np.empty(self.shape, dtype=self.dtype)
        if not self.numel():
            return values
        source = self.contiguous()
        if source.device.kind == "cpu":
            ctypes.memmove(values.ctypes.data, source.data_ptr(), values.nbytes)
        else:
            _host_copy(
                values.ctypes.data, source.data_ptr(), values.nbytes, upload=False
            )
        return values

    def __dlpack_device__(self):
        return self.device.dlpack_device_type(), self.device.index

    def __dlpack__(
        self,
        stream: int | None = None,
        *,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> object:
        if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
            raise BufferError("DLPack device transfer is not supported")
        if copy:
            return self.clone().__dlpack__(stream=stream)
        if stream is not None and self.device.kind == "cuda":
            source = current_stream().cuda_stream
            destination = int(stream)
            if (
                destination != -1
                and destination != source
                and not (destination == 1 and source == 0)
            ):
                event = cuda_call(
                    cudart.cudaEventCreateWithFlags, cudart.cudaEventDisableTiming
                )
                try:
                    cuda_call(cudart.cudaEventRecord, event, source)
                    cuda_call(cudart.cudaStreamWaitEvent, destination, event, 0)
                finally:
                    cuda_call(cudart.cudaEventDestroy, event)
        return _dlpack_capsule(self)

    def __array__(self, dtype: DTypeLike | None = None, copy: bool | None = None):
        if self.device.dlpack_device_type() != 1:
            raise TypeError("GPU Tensor requires explicit .numpy() export")
        with allow_host_comm(reason="Expose CPU tensor storage as a NumPy array"):
            return np.asarray(self.numpy(), dtype=dtype)

    def tolist(self):
        with allow_host_comm(reason="Export requested tensor values as a Python list"):
            return self.numpy().tolist()

    def item(self) -> Scalar:
        with allow_host_comm(reason="Export tensor contents to a Python scalar"):
            return self.numpy().item()

    def __int__(self) -> int:
        with allow_host_comm(reason="Export tensor contents to a Python scalar"):
            return int(self.item())

    def __float__(self) -> float:
        with allow_host_comm(reason="Export tensor contents to a Python scalar"):
            return float(self.item())

    def __bool__(self) -> bool:
        with allow_host_comm(reason="Export tensor contents to a Python scalar"):
            return bool(self.item())


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLDeleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DLDeleter),
]


class _ManagedPointer(Protocol):
    @property
    def contents(self) -> _DLManagedTensor: ...


@_DLDeleter
def _dlpack_release(
    managed: _ManagedPointer,
    _is_finalizing: Callable[[], bool] = sys.is_finalizing,
):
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
def _dlpack_capsule_destructor(
    capsule: int, _is_finalizing: Callable[[], bool] = sys.is_finalizing
):
    # Shutdown clears module globals before CuTe releases its cached capsules.
    if _is_finalizing():
        return
    if _capsule_valid(capsule, b"dltensor"):
        pointer = _capsule_get(capsule, b"dltensor")
        if pointer:
            _dlpack_release(ctypes.cast(pointer, ctypes.POINTER(_DLManagedTensor)))


class _DLPackOwner:
    def __init__(self, value: Tensor):
        # The capsule owns storage, not Tensor: cached descriptors must not form
        # a cycle through the manually retained DLPack owner.
        self.value = value.allocation
        self.capsule_destructor = _dlpack_capsule_destructor
        self.shape = (ctypes.c_int64 * value.ndim)(*value.shape)
        self.strides = (ctypes.c_int64 * value.ndim)(*value.strides)
        dtype = np.dtype(value.dtype)
        code = {"i": 0, "u": 1, "f": 2, "b": 6}.get(dtype.kind)
        if code is None:
            raise TypeError(f"Unsupported DLPack dtype: {dtype}")
        tensor = _DLTensor(
            value.data_ptr(),
            _DLDevice(*value.__dlpack_device__()),
            value.ndim,
            _DLDataType(code, dtype.itemsize * 8, 1),
            self.shape,
            self.strides,
            0,
        )
        self.managed = _DLManagedTensor(tensor, id(self), _dlpack_release)


def _dlpack_capsule(value: Tensor) -> object:
    owner = _DLPackOwner(value)
    _incref(owner)
    try:
        return _capsule_new(
            ctypes.addressof(owner.managed),
            b"dltensor",
            ctypes.cast(_dlpack_capsule_destructor, ctypes.c_void_p),
        )
    except BaseException:
        _decref(owner)
        raise


def empty(
    shape: Shape,
    *,
    dtype: DTypeLike = float32,
    device: str | Device = "cuda",
    sparse: bool = False,
) -> Tensor:
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    if any(
        (type(n) is not int and not isinstance(n, Integral)) or n < 0 for n in shape
    ):
        raise ValueError("Tensor dimensions must be nonnegative integers")
    target = _device(device)
    shape = tuple(map(int, shape))
    return Tensor(
        _Allocation(math.prod(shape) * np.dtype(dtype).itemsize, target, sparse=sparse),
        shape,
        dtype,
    )


@overload
def host_array[T: np.generic](
    values: Tensor | ArrayLike, dtype: type[T]
) -> NDArray[T]: ...
@overload
def host_array(
    values: Tensor | ArrayLike, dtype: DTypeLike | None = None
) -> NDArray[np.generic]: ...
def host_array(
    values: Tensor | ArrayLike, dtype: DTypeLike | None = None
) -> NDArray[np.generic]:
    """Read model data on the host, reusing NumPy storage when possible."""
    if isinstance(values, Tensor):
        with allow_host_comm(
            reason="Materialize model data for CPU compilation or serialization"
        ):
            values = values.numpy()
    return np.asarray(values, dtype=dtype)


def tensor(
    values: Tensor | ArrayLike,
    *,
    dtype: DTypeLike | None = None,
    device: str | Device = "cuda",
) -> Tensor:
    if isinstance(values, Tensor):
        if dtype is not None and str(dtype) != values.dtype:
            raise TypeError("Tensor dtype conversion requires a device kernel")
        return empty(values.shape, dtype=values.dtype, device=device).copy_(values)
    values = np.asarray(values, dtype=dtype)
    return empty(values.shape, dtype=values.dtype.name, device=device).copy_(values)


def full(
    shape: Shape,
    value: Scalar,
    *,
    dtype: DTypeLike = float32,
    device: str | Device = "cuda",
) -> Tensor:
    return empty(shape, dtype=dtype, device=device).fill_(value)


def zeros(
    shape: Shape, *, dtype: DTypeLike = float32, device: str | Device = "cuda"
) -> Tensor:
    return empty(shape, dtype=dtype, device=device).zero_()


def ones(
    shape: Shape, *, dtype: DTypeLike = float32, device: str | Device = "cuda"
) -> Tensor:
    return empty(shape, dtype=dtype, device=device).fill_(1)


def empty_like(source: Tensor) -> Tensor:
    return empty(source.shape, dtype=source.dtype, device=source.device)


def zeros_like(source: Tensor) -> Tensor:
    return empty_like(source).zero_()


def ones_like(source: Tensor) -> Tensor:
    return empty_like(source).fill_(1)


def stack(values: Sequence[Tensor], dim: int = 0) -> Tensor:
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


def cat(values: Sequence[Tensor], dim: int = 0) -> Tensor:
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


def _device_attribute(target: Device, kind: cudart.cudaDeviceAttr) -> int:
    return int(cuda_call(cudart.cudaDeviceGetAttribute, kind, target.index))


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


@cache
def device_properties(device: Device | None = None):
    target = _device("cuda" if device is None else device)
    attr = cudart.cudaDeviceAttr
    return DevicePropertiesData(
        major=_device_attribute(target, attr.cudaDevAttrComputeCapabilityMajor),
        minor=_device_attribute(target, attr.cudaDevAttrComputeCapabilityMinor),
        max_threads_per_block=_device_attribute(
            target, attr.cudaDevAttrMaxThreadsPerBlock
        ),
        shared_memory_per_block=_device_attribute(
            target, attr.cudaDevAttrMaxSharedMemoryPerBlock
        ),
        multi_processor_count=_device_attribute(
            target, attr.cudaDevAttrMultiProcessorCount
        ),
        max_threads_per_sm=_device_attribute(
            target, attr.cudaDevAttrMaxThreadsPerMultiProcessor
        ),
        shared_memory_per_sm=_device_attribute(
            target, attr.cudaDevAttrMaxSharedMemoryPerMultiprocessor
        ),
        shared_memory_per_block_optin=_device_attribute(
            target, attr.cudaDevAttrMaxSharedMemoryPerBlockOptin
        ),
    )


_active: ContextVar[Stream | None] = ContextVar("vertex_cuda_stream", default=None)


class Stream:
    def __init__(
        self, target: str | Device = "cuda", handle: int | None = None
    ) -> None:
        self.device = _device(target)
        if self.device.kind != "cuda":
            raise ValueError("CUDA streams require a CUDA device")
        cuda_call(cudart.cudaSetDevice, self.device.index)
        self.driver = (
            CudaStream.create(self.device.index)
            if handle is None
            else CudaStream.from_raw(handle)
        )
        self.cuda_stream = self.driver.handle
        self.native_handle: NativeStream = cuda.CUstream(self.cuda_stream)
        self.owned = handle is None

    def wait_stream(self, other: Stream) -> None:
        if self.cuda_stream != other.cuda_stream:
            # No dependency to enqueue for a completed producer. Capture must
            # always record the edge, even if the producer is idle right now.
            if not is_graph_capturing():
                (status,) = cuda.cuStreamQuery(other.native_handle)
                if status == cuda.CUresult.CUDA_SUCCESS:
                    return
                if status != cuda.CUresult.CUDA_ERROR_NOT_READY:
                    raise_cuda_error("cuStreamQuery", int(status))
            with CudaEvent() as fence:
                fence.record(other.driver).wait(self.driver)

    def synchronize(self) -> None:
        with allow_host_comm(
            reason="Complete the explicitly requested stream synchronization"
        ):
            self.driver.synchronize()

    def __del__(
        self,
        _destroy: Callable[[int], tuple[cudart.cudaError_t]] = cudart.cudaStreamDestroy,
    ):
        if getattr(self, "owned", False):
            _destroy(self.cuda_stream)


@lru_cache(maxsize=1)
def default_stream() -> Stream:
    return Stream(handle=0)


def current_stream() -> Stream:
    return _active.get() or default_stream()


def launch_parameters(kernel: NativeKernel) -> tuple[str, ...]:
    """Read the checked AOT signature once when binding a simulation."""
    from enjade.backend.aot.dispatch import runtime_library

    return runtime_library().arguments[id(kernel)]


class BoundLaunch:
    """Prepare immutable AOT arguments once and launch on the caller's CUDA stream."""

    def __init__(self, kernel: NativeKernel, *arguments: object):
        self._arguments = arguments  # Own the tensor and pointer descriptors.
        packed, self._adapters = kernel.generate_execution_args(
            *arguments, cuda.CUstream(0)
        )
        self._fixed = tuple(packed[:-1])
        self._function = kernel
        self._thread = local()

    def has_argument(self, value: object) -> bool:
        """Check whether this launch retains the exact argument object."""
        return any(argument is value for argument in self._arguments)

    def with_last_argument(self, value: object) -> BoundLaunch:
        """Bind a different final operand without sharing the launch argument cache."""
        if not self._arguments:
            raise ValueError("A zero-argument launch has no final operand")
        return BoundLaunch(self._function, *self._arguments[:-1], value)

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
    def from_arguments(
        cls, kernel: NativeKernel, arguments: Callable[[], tuple[object, ...]]
    ) -> Callable[[], None]:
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
                if isinstance(storage, _Allocation):
                    resources.add(storage)
        invoke, argv, status = self._launch_args()
        argv[-2] = current_stream().native_handle.getPtr()
        invoke(argv)
        if status.value:
            raise_cuda_error("AOT kernel launch", status.value)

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
def stream(value: Stream) -> Generator[None]:
    token = _active.set(value)
    try:
        yield
    finally:
        _active.reset(token)


def synchronize() -> None:
    if is_graph_capturing():
        raise RuntimeError(
            "Device synchronization is forbidden during CUDA Graph capture"
        )
    with allow_host_comm(reason="Wait for all streams at the requested device barrier"):
        cuda_call(cudart.cudaDeviceSynchronize)


def memory_info():
    return cuda_call(cudart.cudaMemGetInfo)


def is_current_stream_capturing() -> bool:
    status = cuda_call(cudart.cudaStreamIsCapturing, current_stream().cuda_stream)
    return int(status) != int(
        cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusNone
    )


@lru_cache(maxsize=1)
def _graph_library():
    from enjade.backend.aot.library import load_runtime

    lib = load_runtime()
    lib.vertex_capture_tail.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p)]
    lib.vertex_capture_depend.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_int]
    lib.vertex_conditional_handle.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.vertex_conditional_begin.argtypes = [
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.vertex_conditional_next.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.vertex_conditional_end.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
    ]
    return lib


def check_graph_result(error: int, operation: str = "CUDA graph operation"):
    if error:
        _check_execution_error(operation, error)
        raise RuntimeError(f"CUDA graph operation failed: {error}")


def independent(left: Callable[[], object], right: Callable[[], object]) -> None:
    """Record independent work under one predecessor, then join both tails."""
    if not is_current_stream_capturing():
        left()
        right()
        return
    lib = _graph_library()
    stream_id = current_stream().cuda_stream
    start, tail = ctypes.c_void_p(), ctypes.c_void_p()
    check_graph_result(lib.vertex_capture_tail(stream_id, start))
    left()
    check_graph_result(lib.vertex_capture_tail(stream_id, tail))
    if not start.value or not tail.value or tail.value == start.value:
        right()
        return
    check_graph_result(lib.vertex_capture_depend(stream_id, start, 0))
    right()
    check_graph_result(lib.vertex_capture_depend(stream_id, tail, 1))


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
_capture_streams: ContextVar[list[Stream] | None] = ContextVar(
    "capture_streams", default=None
)


def conditional_stream() -> Stream | None:
    """Defer child stream selection to capture when pooling is enabled."""
    if os.environ.get("ENJADE_POOL_CAPTURE_STREAMS") == "1":
        return None
    return Stream()


class Graph:
    """One kCuteDSL executable per independent frame, with device-side stream joins."""

    _parts: tuple[Graph, ...] = ()
    _runner: CudaGraphRunner | None = None

    def __init__(self):
        acquire_gpu_process_lock("cuda")
        self.stream = Stream()

    def capture(self, record: Callable[[], object]) -> None:
        if self._runner is not None or self._parts:
            raise RuntimeError("A graph can be captured only once")
        request: tuple[Stream, Callable[[], object]] | None = (current_stream(), record)
        runner = CudaGraphRunner(stream=self.stream.driver, warmup_iters=1)
        storage: set[_Allocation] = set()

        def enqueue(target: CudaStream) -> None:
            if request is None:
                raise RuntimeError("Capture callback has already been released")
            caller, submit = request
            # Warm up the stream dependency only. A simulation step mutates
            # history, consumes input and may contain capture-only conditionals.
            if not is_graph_capturing():
                with CudaEvent() as ready:
                    ready.record(caller.driver).wait(target)
                return
            token = _capture_streams.set([])
            scope = _capture_storage.set(storage)
            try:
                submit()
            finally:
                _capture_storage.reset(scope)
                _capture_streams.reset(token)

        with ExitStack() as rollback:
            rollback.callback(runner.close)
            try:
                with _suspend_capture_gc(), stream(self.stream):
                    runner.capture(enqueue)
            finally:
                # The runner retains its callback. Release the borrowed owner
                # and caller stream when recording finishes, including on abort.
                request = None
            # Close before Python unloads the CUDA driver module, including at exit.
            finalize(self, runner.close)
            rollback.pop_all()
        self._storage = storage
        self._runner = runner

    def capture_frames(
        self,
        frames: Iterable[Callable[[], object]],
        concurrent: bool,
        previous: Graph | None = None,
        edited: int | None = None,
    ) -> None:
        """Each independent executable retains its own stream and captured storage."""
        parts: list[Graph] = []
        token = _concurrent.set(concurrent)
        try:
            for i, frame in enumerate(frames):
                if previous is not None and i != edited:
                    parts.append(previous._parts[i])
                else:
                    part = Graph()
                    part.capture(frame)
                    parts.append(part)
        finally:
            _concurrent.reset(token)
        self._parts = tuple(parts)
        self._concurrent = concurrent

    def _submit(self) -> None:
        if self._runner is None:
            raise RuntimeError("Cannot replay an uncaptured CUDA graph")
        self._runner.replay()

    def replay(self) -> None:
        caller = current_stream()
        if self._parts and self._concurrent:
            # Fork from one caller event. Queue every independent frame before
            # joining, including the successful prefix on submission failure.
            submitted = 0
            with CudaEvent() as ready:
                ready.record(caller.driver)
                try:
                    for part in self._parts:
                        ready.wait(part.stream.driver)
                        part._submit()
                        submitted += 1
                finally:
                    for i in range(submitted):
                        caller.wait_stream(self._parts[i].stream)
            return
        for part in self._parts or (self,):
            part.stream.wait_stream(caller)
            part._submit()
            caller.wait_stream(part.stream)


class ConditionalMode(Enum):
    IF = 0
    WHILE = 1


# runtime.cc encodes IF and WHILE as 0 and 1. A SWITCH uses its branch
# count, with at most ten branches (nine thresholds in solver.run._row_gate).
_MAX_SWITCH_BRANCHES = 10


@contextmanager
def _capture_conditional(
    kind: int, capture_stream: Stream | None, prepare: Callable[[int], object] | None
) -> Generator[tuple[int, ctypes.Array[ctypes.c_int64]], None, None]:
    library = _graph_library()
    parent = current_stream().cuda_stream
    idle = None
    if capture_stream is None:
        idle = _capture_streams.get()
        capture_stream = idle.pop() if idle else Stream(current_stream().device)
    child = capture_stream.cuda_stream
    handle = ctypes.c_uint64()
    check_graph_result(library.vertex_conditional_handle(parent, ctypes.byref(handle)))
    if prepare is not None:
        prepare(handle.value)
    # Slot zero holds the parent node. Remaining slots are SWITCH branch graphs.
    nodes = (ctypes.c_int64 * max(1, kind))()
    check_graph_result(
        library.vertex_conditional_begin(kind, parent, child, handle.value, nodes)
    )
    success = False
    try:
        with stream(capture_stream):
            yield handle.value, nodes
        success = True
    finally:
        error = library.vertex_conditional_end(parent, child, nodes[0], int(success))
        if success:
            check_graph_result(error)
            if idle is not None:
                idle.append(capture_stream)


@contextmanager
def conditional(
    kind: ConditionalMode,
    capture_stream: Stream | None,
    prepare: Callable[[int], object] | None = None,
) -> Generator[int, None, None]:
    """Append a device-controlled CUDA conditional body."""
    with _capture_conditional(kind.value, capture_stream, prepare) as (handle, _):
        yield handle


def graph_switch(
    branch: Stream | None,
    prepare: Callable[[int], object],
    calls: Sequence[Callable[[], object]],
) -> None:
    """Append a SWITCH. prepare writes one zero-based branch index on the parent stream."""
    count = len(calls)
    if not 2 <= count <= _MAX_SWITCH_BRANCHES:
        raise ValueError(
            f"A graph switch requires 2 to {_MAX_SWITCH_BRANCHES} branches"
        )
    with _capture_conditional(count, branch, prepare) as (_, nodes):
        library = _graph_library()
        for i, call in enumerate(calls):
            if i:
                check_graph_result(
                    library.vertex_conditional_next(
                        current_stream().cuda_stream, nodes[i]
                    )
                )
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


def by_contact_count(
    status: Tensor,
    bind: Callable[[int], Callable[[], object]],
    maximum: int,
    *,
    rows_per_block: int = 128,
    other: Tensor | None = None,
    grid: int | None = None,
) -> Callable[[], object]:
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

    def prepare(handle: int):
        from enjade.backend.aot.dispatch import programs

        programs().execution.loop_control.kernel.run_row_gate(
            count.cute_pointer,
            second.cute_pointer,
            rows_per_block,
            len(calls) - 1,
            handle,
            current_stream().native_handle,
        )

    def launch():
        # A lone stream cannot hide a graph branch when no other world can use the freed SMs.
        if not is_concurrent_capture():
            return calls[-1]()
        graph_switch(branch, prepare, calls)

    return launch
