// Standalone CUDA graph lifetime check. No Python, EnJade, or AOT kernels.
// Compile with nvcc -arch=sm_120 -O2 and run in an isolated GPU process.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do {                                                     \
    const auto result = (expr);                                              \
    if (result != cudaSuccess) {                                             \
      std::fprintf(stderr, "%s failed at %d (%d) %s\n", #expr, __LINE__,      \
                   int(result), cudaGetErrorString(result));                  \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

__global__ void increment(int *active, const int *status) {
  if (threadIdx.x < 5) active[threadIdx.x] += status[2];
}

int main(int argc, char **argv) {
  const int cycles = argc > 1 ? std::atoi(argv[1]) : 128;
  const int nodes = argc > 2 ? std::atoi(argv[2]) : 1024;
  const int group = argc > 3 ? std::atoi(argv[3]) : 0;
  const bool fork = argc > 4 && std::atoi(argv[4]);
  if (cycles < 1 || nodes < 1 || group < 0) return 2;
  std::printf("cycles %d nodes %d group %d fork %d\n", cycles, nodes, group, int(fork));
  for (int i = 0; i < cycles; ++i) {
    int *active = nullptr, *status = nullptr;
    int seed[3] = {0, 0, 1}, out[10] = {};
    CHECK(cudaMalloc(&status, sizeof(seed)));
    CHECK(cudaMalloc(&active, sizeof(out)));
    CHECK(cudaMemcpy(status, seed, sizeof(seed), cudaMemcpyHostToDevice));
    cudaStream_t stream, child;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaStreamCreate(&child));
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK(cudaMemsetAsync(active, 0, sizeof(out), stream));
    cudaGraphNode_t start = nullptr, left = nullptr;
    auto tail = [&]() {
      const cudaGraphNode_t *deps;
      size_t count;
      cudaStreamCaptureStatus state;
      CHECK(cudaStreamGetCaptureInfo(stream, &state, nullptr, &graph,
                                     &deps, nullptr, &count));
      if (count != 1) std::exit(4);
      return deps[0];
    };
    if (fork) start = tail();
    for (int j = 0; j < nodes;) {
      const int end = !group || j + group > nodes ? nodes : j + group;
      cudaGraphNode_t branch;
      if (group) {
        const cudaGraphNode_t *dependencies;
        size_t count;
        cudaStreamCaptureStatus state;
        CHECK(cudaStreamGetCaptureInfo(stream, &state, nullptr, &graph,
                                       &dependencies, nullptr, &count));
        cudaGraphNodeParams params{};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.type = cudaGraphCondTypeIf;
        params.conditional.size = 1;
        CHECK(cudaGraphConditionalHandleCreate(&params.conditional.handle,
              graph, 1, cudaGraphCondAssignDefault));
        CHECK(cudaGraphAddNode(&branch, graph, dependencies, nullptr, count, &params));
        CHECK(cudaStreamBeginCaptureToGraph(child, params.conditional.phGraph_out[0],
              nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
      }
      for (; j < end; ++j) {
        increment<<<1, 1024, 0, group ? child : stream>>>(active, status);
        CHECK(cudaGetLastError());
      }
      if (group) {
        cudaGraph_t borrowed;
        CHECK(cudaStreamEndCapture(child, &borrowed));
        CHECK(cudaStreamUpdateCaptureDependencies(stream, &branch, nullptr, 1,
              cudaStreamSetCaptureDependencies));
      }
    }
    if (fork) {
      left = tail();
      CHECK(cudaStreamUpdateCaptureDependencies(stream, &start, nullptr, 1,
            cudaStreamSetCaptureDependencies));
      for (int j = 0; j < nodes; ++j) {
        increment<<<1, 1024, 0, stream>>>(active + 5, status);
        CHECK(cudaGetLastError());
      }
      CHECK(cudaStreamUpdateCaptureDependencies(stream, &left, nullptr, 1,
            cudaStreamAddCaptureDependencies));
      increment<<<1, 1024, 0, stream>>>(active, status);
      CHECK(cudaGetLastError());
    }
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    std::printf("launch %d\n", i);
    std::fflush(stdout);
    CHECK(cudaGraphLaunch(exec, nullptr));
    CHECK(cudaMemcpy(out, active, sizeof(out), cudaMemcpyDeviceToHost));
    for (int j = 0; j < 5; ++j) {
      if (out[j] != nodes + int(fork) || out[j + 5] != (fork ? nodes : 0))
        return 3;
    }
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaStreamDestroy(child));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(active));
    CHECK(cudaFree(status));
  }
  std::puts("passed");
}
