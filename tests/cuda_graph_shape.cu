// Standalone control for CUDA graph and sanitizer failures. CUDA 13.2+.
// Capture only topology, never kernel arguments, executable addresses or data.
// See graph_shape_probe.py for the optional pytest exporter.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

#define CHECK(expr) do {                                                       \
  auto err = (expr);                                                           \
  if (err != cudaSuccess) {                                                    \
    std::fprintf(stderr, "%s at line %d: %s\n", #expr, __LINE__,                \
                 cudaGetErrorString(err));                                     \
    std::exit(1);                                                              \
  }                                                                            \
} while (0)

using Nodes = std::vector<cudaGraphNode_t>;

static void save(cudaGraph_t graph, std::ostream &out) {
  size_t n = 0;
  CHECK(cudaGraphGetNodes(graph, nullptr, &n));
  Nodes nodes(n);
  CHECK(cudaGraphGetNodes(graph, nodes.data(), &n));
  std::map<cudaGraphNode_t, int> id;
  out << n << '\n';
  while (id.size() < n) {
    const size_t before = id.size();
    for (auto node : nodes) {
      if (id.count(node)) continue;
      size_t count = 0;
      CHECK(cudaGraphNodeGetDependencies(node, nullptr, nullptr, &count));
      Nodes deps(count);
      CHECK(cudaGraphNodeGetDependencies(node, deps.data(), nullptr, &count));
      if (!std::all_of(deps.begin(), deps.end(), [&](auto d){return id.count(d);}))
        continue;
      id.emplace(node, int(id.size()));
      cudaGraphNodeType kind;
      CHECK(cudaGraphNodeGetType(node, &kind));
      out << int(kind) << ' ' << count;
      for (auto d : deps) out << ' ' << id.at(d);
      if (kind == cudaGraphNodeTypeConditional) {
        cudaGraphNodeParams p{};
        CHECK(cudaGraphNodeGetParams(node, &p));
        auto c = p.conditional;
        if (!c.phGraph_out || !c.size) throw std::runtime_error("No child graphs");
        out << ' ' << int(c.type) << ' ' << c.size << '\n';
        for (unsigned i = 0; i < c.size; ++i) save(c.phGraph_out[i], out);
      } else {
        if (kind != cudaGraphNodeTypeKernel && kind != cudaGraphNodeTypeEmpty &&
            kind != cudaGraphNodeTypeMemcpy && kind != cudaGraphNodeTypeMemset)
          throw std::runtime_error("Unsupported graph node");
        out << '\n';
      }
    }
    if (id.size() == before) throw std::runtime_error("Missing dependency");
  }
}

extern "C" int save_shape(cudaGraph_t graph, const char *file) {
  try {
    std::ofstream out(file);
    save(graph, out);
    out.close();
    return !out;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}


// Every ordinary node gets a private word. Set the WHILE control to zero
// after its first pass. Branch selection changes across graph lifetimes.
__global__ void visit(unsigned *slot) {
  if (threadIdx.x == 0) ++*slot;
}
__global__ void stop_loop(cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, 0);
}

struct Control {
  unsigned *words;
  size_t capacity;
  unsigned selector;
  std::vector<unsigned> expected;
  unsigned branches = 0;
  unsigned depth = 0;
  unsigned forks = 0;

  void populate(cudaGraph_t graph, std::istream &source, unsigned level = 0,
                bool live = true, cudaGraphConditionalHandle loop = 0) {
    depth = std::max(depth, level);
    size_t n;
    source >> n;
    if (!n || n > capacity) throw std::runtime_error("Invalid node count");
    Nodes nodes(n);
    std::vector<unsigned> uses(n,0);
    for (size_t i = 0; i < n; ++i) {
      int type;
      size_t count;
      source >> type >> count;
      if (count > i) throw std::runtime_error("Invalid predecessor count");
      Nodes deps(count);
      for (auto &d : deps) {
        size_t parent;
        source >> parent;
        if (parent >= i) throw std::runtime_error("Invalid predecessor");
        d = nodes[parent];
        if (++uses[parent] == 2) ++forks;
      }
      if (type == cudaGraphNodeTypeConditional) {
        int condition;
        unsigned size;
        source >> condition >> size;
        if (!size || size > 64 || condition < 0 || condition > 2)
          throw std::runtime_error("Invalid conditional");
        ++branches;
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        auto &c = p.conditional;
        c.type = cudaGraphConditionalNodeType(condition);
        c.size = size;
        unsigned value = c.type == cudaGraphCondTypeSwitch ? selector % size :
                         c.type == cudaGraphCondTypeWhile ? 1 : (selector & 1);
        CHECK(cudaGraphConditionalHandleCreate(&c.handle, graph, value,
                                               cudaGraphCondAssignDefault));
        CHECK(cudaGraphAddNode(&nodes[i], graph, deps.data(), nullptr, count, &p));
        unsigned chosen = c.type == cudaGraphCondTypeSwitch ? value : 1-value;
        for (unsigned j = 0; j < size; ++j)
          populate(c.phGraph_out[j], source, level + 1, live && j == chosen,
                   c.type == cudaGraphCondTypeWhile ? c.handle : 0);
      } else if (type == cudaGraphNodeTypeEmpty) {
        CHECK(cudaGraphAddEmptyNode(&nodes[i],graph,deps.data(),count));
      } else {
        if (expected.size() >= capacity) throw std::runtime_error("No slots");
        auto slot = words + expected.size();
        expected.push_back(live);
        if (type == cudaGraphNodeTypeMemcpy) {
          CHECK(cudaGraphAddMemcpyNode1D(&nodes[i],graph,deps.data(),count,slot,
                words + capacity,sizeof(unsigned),cudaMemcpyDeviceToDevice));
        } else if (type == cudaGraphNodeTypeMemset) {
          cudaMemsetParams p{};
          p.dst = slot;
          p.elementSize = sizeof(unsigned);
          p.width = p.height = p.value = 1;
          CHECK(cudaGraphAddMemsetNode(&nodes[i],graph,deps.data(),count,&p));
        } else if (type == cudaGraphNodeTypeKernel) {
          cudaKernelNodeParams p{};
          void *args[] = {&slot};
          p.func = reinterpret_cast<void *>(visit);
          p.gridDim = dim3(1);
          p.blockDim = dim3(128);
          p.kernelParams = args;
          CHECK(cudaGraphAddKernelNode(&nodes[i],graph,deps.data(),count,&p));
        } else {
          throw std::runtime_error("Unknown node");
        }
      }
    }
    if (loop) {
      Nodes leaves;
      for (size_t i = 0; i < n; ++i)
        if (!uses[i]) leaves.push_back(nodes[i]);
      cudaKernelNodeParams p{};
      void *args[] = {&loop};
      p.func = reinterpret_cast<void *>(stop_loop);
      p.gridDim = p.blockDim = dim3(1);
      p.kernelParams = args;
      cudaGraphNode_t node;
      CHECK(cudaGraphAddKernelNode(&node,graph,leaves.data(),leaves.size(),&p));
    }
  }
};

int main(int argc,char **argv) {
  if (argc != 3 || std::atoi(argv[2]) < 1) return 2;
  const int runs = std::atoi(argv[2]);
  for (int i=0;i<runs;++i) {
    std::ifstream input(argv[1]);
    input.exceptions(std::ios::failbit | std::ios::badbit);
    constexpr size_t capacity = 65536;
    unsigned *words;
    CHECK(cudaMalloc(&words,sizeof(unsigned)*(capacity+1)));
    unsigned one = 1;
    CHECK(cudaMemset(words,0,capacity*sizeof(unsigned)));
    CHECK(cudaMemcpy(words+capacity,&one,sizeof(one),cudaMemcpyHostToDevice));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaGraphCreate(&graph,0));
    Control control{words,capacity,unsigned(i),{}};
    control.populate(graph,input);
    CHECK(cudaGraphInstantiateWithFlags(&exec,graph,0));
    if (i%32==0) {
      std::printf("round=%d slots=%zu conditionals=%u depth=%u forks=%u\n",
                  i,control.expected.size(),control.branches,control.depth,control.forks);
      std::fflush(stdout);
    }
    CHECK(cudaGraphLaunch(exec,nullptr));
    std::vector<unsigned> result(control.expected.size());
    CHECK(cudaMemcpy(result.data(),words,result.size()*sizeof(unsigned),cudaMemcpyDeviceToHost));
    for (size_t j=0;j<result.size();++j) {
      if (result[j]!=control.expected[j]) {
        std::fprintf(stderr,"round=%d slot=%zu expected=%u actual=%u\n",
                     i,j,control.expected[j],result[j]);
        return 3;
      }
    }
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaFree(words));
  }
  std::printf("%d checked launches\n",runs);
}
