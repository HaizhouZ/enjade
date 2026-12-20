// CUDA graph support, exported directly through the C ABI.
#include <cuda_runtime_api.h>
#include <cstdint>
#include <new>

namespace {
struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;
  cudaStream_t capture_stream = nullptr;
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
// A second fork immediately following a join must inherit every dependency.
// An empty node records that join without scheduling a device kernel.
int vertex_capture_tail(int64_t handle, cudaGraphNode_t *tail) {
  cudaStreamCaptureStatus status;
  cudaGraph_t graph;
  const cudaGraphNode_t *deps = nullptr;
  size_t count = 0;
  auto error = cudaStreamGetCaptureInfo(stream(handle), &status, nullptr, &graph,
                                        &deps, nullptr, &count);
  if (error != cudaSuccess) return int(error);
  *tail = nullptr;
  if (status != cudaStreamCaptureStatusActive || !count) return 0;
  if (count == 1) {
    *tail = deps[0];
    return 0;
  }
  error = cudaGraphAddEmptyNode(tail, graph, deps, count);
  if (error != cudaSuccess) return int(error);
  return int(cudaStreamUpdateCaptureDependencies(stream(handle), tail, nullptr, 1,
                                                 cudaStreamSetCaptureDependencies));
}

int vertex_capture_depend(int64_t handle, cudaGraphNode_t dependency, int join) {
  unsigned flags = join ? cudaStreamAddCaptureDependencies : cudaStreamSetCaptureDependencies;
  return int(cudaStreamUpdateCaptureDependencies(stream(handle), &dependency, nullptr, 1, flags));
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
