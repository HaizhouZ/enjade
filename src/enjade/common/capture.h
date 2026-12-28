#pragma once
#include <cuda_runtime_api.h>

namespace enjade {
// A second fork immediately following a join must inherit every dependency.
// An empty node records that join without scheduling a device kernel.
inline int capture_tail(cudaStream_t stream, cudaGraphNode_t *tail) {
  cudaStreamCaptureStatus status;
  cudaGraph_t graph;
  const cudaGraphNode_t *deps = nullptr;
  size_t count = 0;
  auto error = cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph,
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
  return int(cudaStreamUpdateCaptureDependencies(stream, tail, nullptr, 1,
                                                 cudaStreamSetCaptureDependencies));
}

inline int capture_depend(cudaStream_t stream, cudaGraphNode_t dependency, int join) {
  unsigned flags = join ? cudaStreamAddCaptureDependencies : cudaStreamSetCaptureDependencies;
  return int(cudaStreamUpdateCaptureDependencies(stream, &dependency, nullptr, 1, flags));
}
} // namespace enjade
