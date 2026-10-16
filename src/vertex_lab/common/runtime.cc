// TVM runtime ownership of storage views and host device/graph operations.
#include <cuda_profiler_api.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/tensor.h>

namespace {
namespace ffi = tvm::ffi;

void check(cudaError_t error) {
  TVM_FFI_CHECK(error == cudaSuccess, RuntimeError)
      << cudaGetErrorString(error);
}

cudaStream_t stream(int64_t handle) {
  return reinterpret_cast<cudaStream_t>(handle);
}

void *pointer(const ffi::Tensor &tensor) {
  return static_cast<char *>(tensor.data_ptr()) + tensor.byte_offset();
}

struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaStream_t capture_stream = nullptr;
  bool capturing = false;

  ~Graph() {
    // Destruction cannot throw, including after an invalidated capture.
    if (capturing)
      cudaStreamEndCapture(capture_stream, &graph);
    if (executable)
      cudaGraphExecDestroy(executable);
    if (graph)
      cudaGraphDestroy(graph);
  }

  void call(const ffi::String &operation, int64_t handle) {
    if (operation == "begin") {
      TVM_FFI_CHECK(!capturing && !graph && !executable, RuntimeError)
          << "A graph can only be captured once";
      capture_stream = stream(handle);
      check(
          cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeGlobal));
      capturing = true;
    } else if (operation == "end" || operation == "abort") {
      TVM_FFI_CHECK(capturing, RuntimeError) << "Graph is not capturing";
      auto error = cudaStreamEndCapture(capture_stream, &graph);
      capturing = false;
      if (operation == "abort") {
        if (graph)
          cudaGraphDestroy(graph);
        graph = nullptr;
        return;
      }
      check(error);
      check(cudaGraphInstantiateWithFlags(&executable, graph, 0));
    } else if (operation == "launch") {
      TVM_FFI_CHECK(executable != nullptr, RuntimeError)
          << "Graph has no executable";
      check(cudaGraphLaunch(executable, stream(handle)));
    } else {
      TVM_FFI_THROW(ValueError) << "Unknown graph operation: " << operation;
    }
  }
};

struct Capture {
  cudaStreamCaptureStatus status;
  cudaGraph_t graph;
  const cudaGraphNode_t *dependencies;
  size_t count;

  explicit Capture(int64_t handle) {
    check(cudaStreamGetCaptureInfo(stream(handle), &status, nullptr, &graph,
                                   &dependencies, nullptr, &count));
    TVM_FFI_CHECK(status == cudaStreamCaptureStatusActive, RuntimeError)
        << "Conditional nodes require an active capture";
  }
};
} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace ffi = tvm::ffi;
  ffi::reflection::GlobalDef()
      .def("vertex.tensor_view",
           [](ffi::Tensor tensor, ffi::Shape shape, ffi::Shape strides,
              int64_t offset) {
             TVM_FFI_CHECK(shape.size() == strides.size(), ValueError);
             int64_t last = offset;
             for (size_t i = 0; i < shape.size(); ++i) {
               TVM_FFI_CHECK(shape[i] >= 0 && strides[i] >= 0, ValueError);
               if (shape[i])
                 last += (shape[i] - 1) * strides[i];
             }
             int64_t extent = 0;
             if (tensor.numel()) {
               extent = 1;
               for (int i = 0; i < tensor.ndim(); ++i)
                 extent += (tensor.shape()[i] - 1) * tensor.strides()[i];
             }
             bool empty = false;
             for (int64_t dim : shape)
               empty |= dim == 0;
             TVM_FFI_CHECK(offset >= 0 && (empty || last < extent), ValueError);
             return tensor.as_strided(shape, strides, offset);
           })
      .def("vertex.tensor_copy",
           [](ffi::Tensor source, ffi::Tensor destination, int64_t stream) {
             tvm::runtime::Tensor::CopyFromTo(
                 source.GetDLTensorPtr(),
                 const_cast<DLTensor *>(destination.GetDLTensorPtr()),
                 reinterpret_cast<void *>(stream));
           })
      .def("vertex.tensor_pointer",
           [](ffi::Tensor tensor) {
             return reinterpret_cast<int64_t>(pointer(tensor));
           })
      .def("vertex.device_residency",
           [](int index) {
             // TVM DeviceAttrKind does not expose these residency limits.
             int threads, shared, optin;
             check(cudaDeviceGetAttribute(
                 &threads, cudaDevAttrMaxThreadsPerMultiProcessor, index));
             check(cudaDeviceGetAttribute(
                 &shared, cudaDevAttrMaxSharedMemoryPerMultiprocessor, index));
             check(cudaDeviceGetAttribute(
                 &optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, index));
             return ffi::Shape({threads, shared, optin});
           })
      .def("vertex.device_synchronize", [] { check(cudaDeviceSynchronize()); })
      .def("vertex.profiler",
           [](bool start) {
             check(start ? cudaProfilerStart() : cudaProfilerStop());
           })
      .def("vertex.stream_capturing",
           [](int64_t handle) {
             cudaStreamCaptureStatus status;
             check(cudaStreamIsCapturing(stream(handle), &status));
             return status != cudaStreamCaptureStatusNone;
           })
      .def("vertex.graph",
           [] {
             auto graph = std::make_shared<Graph>();
             // The TVM function owns the native graph, including exception
             // cleanup.
             return ffi::Function::FromTyped(
                 [graph](ffi::String operation, int64_t handle) {
                   graph->call(operation, handle);
                 });
           })
      .def("vertex.conditional_handle",
           [](int64_t parent) {
             Capture capture(parent);
             cudaGraphConditionalHandle handle;
             check(cudaGraphConditionalHandleCreate(
                 &handle, capture.graph, 1, cudaGraphCondAssignDefault));
             return int64_t(handle);
           })
      .def("vertex.conditional_begin",
           [](ffi::String kind, int64_t parent, int64_t child, int64_t handle) {
             TVM_FFI_CHECK(kind == "While" || kind == "If", ValueError);
             Capture capture(parent);
             cudaGraphNodeParams params{};
             params.type = cudaGraphNodeTypeConditional;
             params.conditional.handle = handle;
             params.conditional.type =
                 kind == "While" ? cudaGraphCondTypeWhile : cudaGraphCondTypeIf;
             params.conditional.size = 1;
             cudaGraphNode_t node;
             check(cudaGraphAddNode(&node, capture.graph, capture.dependencies,
                                    nullptr, capture.count, &params));
             check(cudaStreamBeginCaptureToGraph(
                 stream(child), params.conditional.phGraph_out[0], nullptr,
                 nullptr, 0, cudaStreamCaptureModeRelaxed));
             return reinterpret_cast<int64_t>(node);
           })
      .def("vertex.conditional_end", [](int64_t parent, int64_t child,
                                        int64_t node, bool success) {
        cudaGraph_t borrowed;
        auto error = cudaStreamEndCapture(stream(child), &borrowed);
        if (!success)
          return; // Parent capture handles rollback; preserve the exception.
        check(error);
        auto dependency = reinterpret_cast<cudaGraphNode_t>(node);
        check(cudaStreamUpdateCaptureDependencies(
            stream(parent), &dependency, nullptr, 1,
            cudaStreamSetCaptureDependencies));
      });
}
