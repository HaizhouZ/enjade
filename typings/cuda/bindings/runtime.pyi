"""Used portion of the cuda-bindings 13.5.0 Cython runtime API."""

from enum import IntEnum

class cudaError_t(IntEnum):
    cudaErrorContained = 226
    cudaErrorNotReady = 600
    cudaErrorIllegalAddress = 700
    cudaErrorLaunchTimeout = 702
    cudaErrorAssert = 710
    cudaErrorHardwareStackError = 714
    cudaErrorIllegalInstruction = 715
    cudaErrorMisalignedAddress = 716
    cudaErrorInvalidAddressSpace = 717
    cudaErrorInvalidPc = 718
    cudaErrorLaunchFailure = 719
    cudaErrorTensorMemoryLeak = 721
    cudaErrorMpsClientTerminated = 810
    cudaErrorExternalDevice = 911

class cudaDeviceAttr(IntEnum):
    cudaDevAttrMaxThreadsPerBlock = 1
    cudaDevAttrMaxSharedMemoryPerBlock = 8
    cudaDevAttrMultiProcessorCount = 16
    cudaDevAttrMaxThreadsPerMultiProcessor = 39
    cudaDevAttrComputeCapabilityMajor = 75
    cudaDevAttrComputeCapabilityMinor = 76
    cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81
    cudaDevAttrConcurrentManagedAccess = 89
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97

class cudaStreamCaptureStatus(IntEnum):
    cudaStreamCaptureStatusNone = 0

class cudaMemcpyKind(IntEnum):
    cudaMemcpyHostToDevice = 1
    cudaMemcpyDeviceToHost = 2
    cudaMemcpyDeviceToDevice = 3

class cudaMemLocationType(IntEnum):
    cudaMemLocationTypeDevice = 1

class cudaEvent_t:
    def __int__(self) -> int: ...

class cudaMemLocation:
    type: cudaMemLocationType
    id: int

cudaEventDisableTiming: int

def cudaSetDevice(device: int) -> tuple[cudaError_t]: ...
def cudaGetDevice() -> tuple[cudaError_t, int]: ...
def cudaDeviceGetPCIBusId(length: int, device: int) -> tuple[cudaError_t, bytes]: ...
def cudaDeviceGetAttribute(
    attr: cudaDeviceAttr, device: int
) -> tuple[cudaError_t, int]: ...
def cudaDeviceSynchronize() -> tuple[cudaError_t]: ...
def cudaFree(devPtr: int) -> tuple[cudaError_t]: ...
def cudaMalloc(size: int) -> tuple[cudaError_t, int]: ...
def cudaMallocManaged(size: int, flags: int) -> tuple[cudaError_t, int]: ...
def cudaMemGetInfo() -> tuple[cudaError_t, int, int]: ...
def cudaMemPrefetchAsync(
    devPtr: int,
    count: int,
    location: cudaMemLocation,
    flags: int,
    stream: int | cudaStream_t,
) -> tuple[cudaError_t]: ...
def cudaMemsetAsync(
    devPtr: int, value: int, count: int, stream: int | cudaStream_t
) -> tuple[cudaError_t]: ...
def cudaMemcpyAsync(
    dst: int, src: int, count: int, kind: cudaMemcpyKind, stream: int | cudaStream_t
) -> tuple[cudaError_t]: ...
def cudaEventCreateWithFlags(flags: int) -> tuple[cudaError_t, cudaEvent_t]: ...
def cudaEventCreate() -> tuple[cudaError_t, cudaEvent_t]: ...
def cudaEventRecord(
    event: cudaEvent_t, stream: int | cudaStream_t
) -> tuple[cudaError_t]: ...
def cudaEventDestroy(event: cudaEvent_t) -> tuple[cudaError_t]: ...
def cudaEventQuery(event: cudaEvent_t) -> tuple[cudaError_t]: ...
def cudaEventSynchronize(event: cudaEvent_t) -> tuple[cudaError_t]: ...
def cudaEventElapsedTime(
    start: cudaEvent_t, end: cudaEvent_t
) -> tuple[cudaError_t, float]: ...
def cudaStreamIsCapturing(
    stream: int | cudaStream_t,
) -> tuple[cudaError_t, cudaStreamCaptureStatus]: ...
def cudaStreamDestroy(stream: int | cudaStream_t) -> tuple[cudaError_t]: ...
def cudaStreamWaitEvent(
    stream: int | cudaStream_t, event: cudaEvent_t, flags: int
) -> tuple[cudaError_t]: ...

class cudaStream_t:
    def __int__(self) -> int: ...

cudaStreamNonBlocking: int

def cudaStreamCreateWithFlags(flags: int) -> tuple[cudaError_t, cudaStream_t]: ...
def cudaStreamSynchronize(stream: int | cudaStream_t) -> tuple[cudaError_t]: ...
def cudaMemcpy(
    dst: int, src: int, count: int, kind: cudaMemcpyKind
) -> tuple[cudaError_t]: ...
