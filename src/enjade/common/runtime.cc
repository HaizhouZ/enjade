// CUDA graph support, exported directly through the C ABI.
#include "capture.h"
#include <cstdint>
#include <new>

namespace {
struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaStream_t capture_stream = nullptr;
  cudaEvent_t fence = nullptr;
  bool capturing = false;
};
cudaStream_t stream(int64_t value) { return reinterpret_cast<cudaStream_t>(value); }
}

extern "C" {
void *vertex_graph_create() { return new (std::nothrow) Graph; }
void vertex_graph_destroy(void *opaque) {
  auto *g = static_cast<Graph *>(opaque);
  if (!g) return;
  if (g->capturing) cudaStreamEndCapture(g->capture_stream, &g->graph);
  if (g->fence) cudaEventDestroy(g->fence);
  if (g->executable) cudaGraphExecDestroy(g->executable);
  if (g->graph) cudaGraphDestroy(g->graph);
  delete g;
}
int vertex_graph_begin(void *opaque, int64_t handle) {
  auto *g = static_cast<Graph *>(opaque);
  if (!g || g->capturing || g->graph || g->executable) return int(cudaErrorInvalidValue);
  g->capture_stream = stream(handle);
  auto error = cudaStreamBeginCapture(g->capture_stream, cudaStreamCaptureModeThreadLocal);
  if (error == cudaSuccess) g->capturing = true;
  return int(error);
}
int vertex_graph_end(void *opaque, int success) {
  auto *g = static_cast<Graph *>(opaque);
  if (!g || !g->capturing) return int(cudaErrorInvalidValue);
  auto error = cudaStreamEndCapture(g->capture_stream, &g->graph);
  g->capturing = false;
  if (!success) {
    if (g->graph) cudaGraphDestroy(g->graph);
    g->graph = nullptr;
    return int(cudaSuccess);
  }
  if (error != cudaSuccess) return int(error);
  return int(cudaGraphInstantiateWithFlags(&g->executable, g->graph, 0));
}
int vertex_graph_launch(void *opaque, int64_t handle) {
  auto *g = static_cast<Graph *>(opaque);
  return int(g && g->executable ? cudaGraphLaunch(g->executable, stream(handle)) : cudaErrorInvalidValue);
}
// Keep conditional nodes in the executable that owns their handles.
// A launch on the legacy default stream would serialize against all
// earlier workers. Fork every world, then join them on the caller.
int vertex_graph_launch_batch(void *const *frames, int count, int concurrent, int64_t handle) {
  auto caller = stream(handle);
  auto frame = [&](int i) { return static_cast<Graph *>(frames[i]); };
  if (!frames || count < 1) return int(cudaErrorInvalidValue);
  for (int i = 0; i < count; ++i) {
    auto *g = frame(i);
    if (!g || !g->executable) return int(cudaErrorInvalidValue);
    if (concurrent && !g->fence) {
      auto error = cudaEventCreateWithFlags(&g->fence, cudaEventDisableTiming);
      if (error != cudaSuccess) return int(error);
    }
  }
  // Reuse the last fence after all waits on its initial record are queued.
  auto ready = frame(count - 1)->fence;
  auto error = concurrent ? cudaEventRecord(ready, caller) : cudaSuccess;
  int pending = 0;
  for (int i = 0; i < count && error == cudaSuccess; ++i) {
    auto *g = frame(i);
    auto target = concurrent ? g->capture_stream : caller;
    if (concurrent) error = cudaStreamWaitEvent(target, ready);
    if (error == cudaSuccess) error = cudaGraphLaunch(g->executable, target);
    if (error == cudaSuccess && concurrent) {
      error = cudaEventRecord(g->fence, target);
      if (error == cudaSuccess) ++pending;
    }
  }
  for (int i = 0; i < pending; ++i) {
    auto joined = cudaStreamWaitEvent(caller, frame(i)->fence);
    if (error == cudaSuccess) error = joined;
  }
  return int(error);
}
int vertex_capture_tail(int64_t handle, cudaGraphNode_t *tail) {
  return enjade::capture_tail(stream(handle), tail);
}
int vertex_capture_depend(int64_t handle, cudaGraphNode_t dependency, int join) {
  return enjade::capture_depend(stream(handle), dependency, join);
}

int vertex_conditional_handle(int64_t parent, uint64_t *out) {
  cudaStreamCaptureStatus status; cudaGraph_t graph;
  auto error = cudaStreamGetCaptureInfo(stream(parent), &status, nullptr, &graph, nullptr, nullptr, nullptr);
  if (error != cudaSuccess) return int(error);
  if (status != cudaStreamCaptureStatusActive) return int(cudaErrorInvalidValue);
  cudaGraphConditionalHandle handle;
  error = cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault);
  if (error == cudaSuccess) *out = uint64_t(handle);
  return int(error);
}
int vertex_conditional_begin(int kind, int64_t parent, int64_t child, uint64_t handle, int64_t *out) {
  if (kind < 0 || kind > 10) return int(cudaErrorInvalidValue);
  cudaStreamCaptureStatus status; cudaGraph_t graph; const cudaGraphNode_t *dependencies; size_t count;
  auto error = cudaStreamGetCaptureInfo(stream(parent), &status, nullptr, &graph, &dependencies, nullptr, &count);
  if (error != cudaSuccess) return int(error);
  if (status != cudaStreamCaptureStatusActive) return int(cudaErrorInvalidValue);
  cudaGraphNodeParams params{};
  params.type = cudaGraphNodeTypeConditional;
  params.conditional.handle = cudaGraphConditionalHandle(handle);
  params.conditional.type = kind >= 2 ? cudaGraphCondTypeSwitch :
      (kind == 1 ? cudaGraphCondTypeWhile : cudaGraphCondTypeIf);
  params.conditional.size = kind >= 2 ? kind : 1;
  cudaGraphNode_t node;
  error = cudaGraphAddNode(&node, graph, dependencies, nullptr, count, &params);
  if (error != cudaSuccess) return int(error);
  for (int i = 1; i < kind; ++i) out[i] = reinterpret_cast<int64_t>(params.conditional.phGraph_out[i]);
  error = cudaStreamBeginCaptureToGraph(stream(child), params.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
  if (error == cudaSuccess) *out = reinterpret_cast<int64_t>(node);
  return int(error);
}
int vertex_conditional_next(int64_t child, int64_t graph) {
  cudaGraph_t borrowed;
  auto error = cudaStreamEndCapture(stream(child), &borrowed);
  if (error != cudaSuccess) return int(error);
  return int(cudaStreamBeginCaptureToGraph(stream(child), reinterpret_cast<cudaGraph_t>(graph),
      nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
}
int vertex_conditional_end(int64_t parent, int64_t child, int64_t node, int success) {
  cudaGraph_t borrowed;
  auto error = cudaStreamEndCapture(stream(child), &borrowed);
  if (!success) return int(cudaSuccess);
  if (error != cudaSuccess) return int(error);
  auto dependency = reinterpret_cast<cudaGraphNode_t>(node);
  return int(cudaStreamUpdateCaptureDependencies(stream(parent), &dependency, nullptr, 1, cudaStreamSetCaptureDependencies));
}
}
