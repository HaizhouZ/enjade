// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <array>
#include <vector>
struct Scene {
  const float *box, *dop, *x, *step, *settings;
  const int* control;
  int* size;
  int2* rows;
  int* status;
};
struct Node {
  int node, prim, end, skip;
};
struct Item {
  int a, b, c, flags;
};
__host__ __device__ inline bool eligible_flags(int x, int y) {
  const int group = x >> 2;
  return (x & y & 1) && !(x & y & 2) && (!group || group != (y >> 2));
}
struct Query {
  int id, own;
};
template <bool Box>
__device__ __forceinline__ float2 support(float start, float end, float da, float db, float bend) {
  if (Box) {
    float eps = 2e-6f * (fabsf(start) + fabsf(end) + bend) + 1e-6f;
    return make_float2(fminf(end, start + fminf(0.f, da) + fminf(0.f, db)) - eps,
                       fmaxf(end, start + fmaxf(0.f, da) + fmaxf(0.f, db)) + eps);
  }
  return make_float2(fminf(start, end) - bend, fmaxf(start, end) + bend);
}
using Box6 = std::array<float, 6>;
struct Pair {
  int left, own, right, node;
};
// Build one sparse envelope for the entire batch, without reading future states.
extern "C" int vertex_schedule_prepare(const Node* nodes, const Item* items, const Query* query, const float* limits, int nq,
                       int nl, int nf, int ee, float pad, Pair* pairs, int capacity) {
  std::vector<Box6> tree(2 * nl - 1);
  for (int i = nf - 1; i >= 0; --i) {
    Node b = nodes[i];
    if (b.prim < 0) continue;
    Item v = items[b.prim];
    auto& z = tree[b.node];
    int vs[3] = {v.a, v.b, v.c};
    for (int k = 0; k < 3; k++) {
      z[k] = 1.e30f;
      z[k + 3] = -1.e30f;
      for (int j = 0; j < (ee ? 2 : 3); j++) {
        z[k] = std::min(z[k], limits[6 * vs[j] + k]);
        z[k + 3] = std::max(z[k + 3], limits[6 * vs[j] + 3 + k]);
      }
    }
  }
  for (int i = nf - 1; i >= 0; --i) {
    Node b = nodes[i];
    if (b.prim >= 0) continue;
    auto& z = tree[b.node];
    z = tree[nodes[i + 1].node];
    for (int j = nodes[i + 1].skip; j < b.skip; j = nodes[j].skip)
      for (int k = 0; k < 3; k++) {
        auto& h = tree[nodes[j].node];
        z[k] = std::min(z[k], h[k]);
        z[k + 3] = std::max(z[k + 3], h[k + 3]);
      }
  }
  int np = 0;
  for (int q = 0; q < nq; q++) {
    auto a = query[q];
    auto x = items[ee ? a.id : nl + a.id];
    if (!(x.flags & 1)) continue;
    const float* z = ee ? tree[a.own].data() : limits + a.id * 6;
    for (int i = 0; i < nf;) {
      auto b = nodes[i];
      auto& h = tree[b.node];
      bool hit = !ee || b.end > a.own + 1;
      for (int k = 0; k < 3; k++) {
        double mag = std::max({1.f, fabsf(z[k]), fabsf(z[k + 3]), fabsf(h[k]), fabsf(h[k + 3])});
        double margin = double(pad) + 4e-6 * mag;
        hit &= z[k] <= double(h[k + 3]) + margin && h[k] <= double(z[k + 3]) + margin;
      }
      i = hit ? i + 1 : b.skip;
      if (!hit || b.prim < 0) continue;
      auto y = items[b.prim];
      if (!eligible_flags(x.flags, y.flags) || x.a == y.a || x.a == y.b) continue;
      if (ee ? (x.b == y.a || x.b == y.b) : (x.a == y.c)) continue;
      if (np >= capacity) return -1;
      pairs[np++] = {a.id, a.own, b.prim, b.node};
    }
  }
  return np;
}
template <bool Box>
__global__ void guard(const Scene* env, const float* limits, int nv, int* outcomes, float pad, float slack,
                      cudaGraphConditionalHandle branch) {
  const Scene& s = *env;
  // A single failed tile proves non-coverage. Start at the last failing
  // tile, but always certify every vertex before allowing table reuse.
  // Read state once per CTA before lane zero can publish the next cursor.
  __shared__ int cursor;
  if (!threadIdx.x) cursor = outcomes[2];
  __syncthreads();
  int tile = cursor;
  bool failed = !(s.settings[1] + 2 * slack <= pad) || !s.control[5];
  int visited = 0;
  while (!failed && visited < nv) {
    int i = tile + threadIdx.x;
    bool outside = false;
    if (i < nv) {
      float4 motion = reinterpret_cast<const float4*>(s.step)[i];
      float delta[3] = {motion.x, motion.y, motion.z};
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        float x = s.x[3*i+k], d = delta[k];
        float2 b = support<Box>(x, x+d, d, 0, motion.w);
        outside |= !(isfinite(x) && isfinite(d) && isfinite(motion.w) &&
                     b.x >= limits[6*i+k] && b.y <= limits[6*i+3+k]);
      }
    }
    failed = __syncthreads_or(outside);
    visited += blockDim.x;
    if (!failed) {
      tile += blockDim.x;
      if (tile >= nv) tile = 0;
    }
  }
  if (!threadIdx.x) {
    outcomes[failed]++;
    outcomes[2] = tile;
    if (failed && visited == blockDim.x && nv > blockDim.x) outcomes[3]++;
    cudaGraphSetConditional(branch, failed);
  }
}
template <bool EE, bool Box>
__device__ __forceinline__ void inspect_pair(const Scene& s, Pair a, int cap, float slack,
                                             const float* leaf = nullptr, const float* source = nullptr) {
  if (!leaf) leaf = s.box + 6 * a.node;
  if (EE && !source) source = s.box + 6 * a.own;
  float pad = s.settings[1] + 2 * slack;
  float pos[3], d[3], bend = 0;
  if (!EE) bend = s.step[4 * a.left + 3];
  bool hit = true;
#pragma unroll
  for (int k = 0; k < 3; k++) {
    float lo, hi;
    if (EE) {
      lo = source[k];
      hi = source[3 + k];
    } else {
      pos[k] = s.x[3 * a.left + k];
      d[k] = s.step[4 * a.left + k];
      float2 p = support<Box>(pos[k], pos[k] + d[k], d[k], 0, bend);
      lo = p.x;
      hi = p.y;
    }
    float l = leaf[k], h = leaf[k + 3];
    float scale = fmaxf(1.f, fmaxf(fabsf(lo), fabsf(hi)));
    if (EE) scale = fmaxf(scale, fmaxf(fabsf(l), fabsf(h)));
    float p = pad + 1e-6f * scale;
    hit &= !(lo > h + p || hi < l - p);
  }
  if (!hit) return;
#pragma unroll
  for (int j = 0; j < 6; j++) {
    float u, v;
    if (EE) {
      float2 left = reinterpret_cast<const float2*>(s.dop)[6 * a.left + j];
      u = left.x;
      v = left.y;
    } else {
      int r = j < 4 ? 0 : 1, t = j < 2 ? 1 : 2;
      float sign = j % 2 ? -1.f : 1.f;
      float start = pos[r] + sign * pos[t], x = pos[r] + d[r], y = pos[t] + d[t];
      float end = Box ? start + d[r] + sign * d[t] : x + sign * y;
      float2 p = support<Box>(start, end, d[r], sign * d[t], Box ? bend : 2.f * bend);
      float f = Box ? 0.f : 8e-6f * fmaxf(1.f, fabsf(pos[r]) + fabsf(pos[t]) + fabsf(x) + fabsf(y));
      u = p.x - f;
      v = p.y + f;
    }
    float2 right = reinterpret_cast<const float2*>(s.dop)[6 * a.right + j];
    hit &= !(u - 2 * pad > right.y || v + 2 * pad < right.x);
  }
  unsigned live = __activemask(), bits = __ballot_sync(live, hit);
  if (hit) {
    int lane = threadIdx.x % 32, leader = __ffs(bits) - 1, r = 0;
    if (lane == leader) r = atomicAdd(s.size, __popc(bits));
    r = __shfl_sync(bits, r, leader) + __popc(bits & ((1u << lane) - 1));
    if (r < cap)
      s.rows[r] = make_int2(EE ? a.own : a.left, EE ? a.node : a.right);
    else
      atomicOr(s.status + 2, 5);
  }
}
template <bool EE, bool Box>
__global__ void inspect_pairs(const Scene* env, const Pair* pairs, int n, int cap, float slack) {
  int i = blockIdx.x * 128 + threadIdx.x;
  if (i >= n) return;
  const Scene& s = *env;
  if (!s.control[0]) return;
  Pair a = pairs[i];
  inspect_pair<EE, Box>(s, a, cap, slack);
}
#include "local_bvh.cuh"
extern "C" int vertex_schedule_guard_tiles(const Scene* env, const float* limits, int nv, int* outcomes, float pad, float slack,
                        int spatial, cudaGraphConditionalHandle branch, cudaStream_t st) {
  if (spatial)
    guard<true><<<1, 256, 0, st>>>(env, limits, nv, outcomes, pad, slack, branch);
  else
    guard<false><<<1, 256, 0, st>>>(env, limits, nv, outcomes, pad, slack, branch);
  return cudaGetLastError();
}
extern "C" int vertex_schedule_query(const Scene* env, const Pair* pairs, int n, int cap, float slack, int ee, int box,
                     cudaStream_t st) {
  if (n) {
    if (ee)
      inspect_pairs<true, false><<<(n + 127) / 128, 128, 0, st>>>(env, pairs, n, cap, slack);
    else if (box)
      inspect_pairs<false, true><<<(n + 127) / 128, 128, 0, st>>>(env, pairs, n, cap, slack);
    else
      inspect_pairs<false, false><<<(n + 127) / 128, 128, 0, st>>>(env, pairs, n, cap, slack);
  }
  return cudaGetLastError();
}
#include "pages.cuh"
// Check the raw Newton direction before the terminal line search. For affine
// maps, entries 3..11 turn into lengths using a conservative L1 rest radius.
// Both stages use the same absolute component bound. Only the final
// block updates the graph handles and per-world iteration counters.
__device__ __forceinline__ float block_max(float value) {
  int lane = threadIdx.x;
  __shared__ float s[8];
  for (int j = 16; j; j /= 2) value = fmaxf(value, __shfl_down_sync(~0u, value, j));
  if (lane % 32 == 0) s[lane / 32] = value;
  __syncthreads();
  if (lane < 32) {
    value = lane < 8 ? s[lane] : 0;
    for (int j = 16; j; j /= 2) value = fmaxf(value, __shfl_down_sync(~0u, value, j));
  }
  return value;
}

__global__ void soft_maxima(const float* v, int n, float* maxima) {
  float value = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float x = fabsf(v[i]);
    value = isfinite(x) ? fmaxf(value, x) : INFINITY;
  }
  value = block_max(value);
  if (!threadIdx.x) maxima[blockIdx.x] = value;
}

__global__ void decide(const float* v, int n, const float* body, int nb, float radius, int* counter,
                       int* stats, int budget, float eps, cudaGraphConditionalHandle repeat,
                       cudaGraphConditionalHandle middle) {
  int lane = threadIdx.x;
  float value = 0;
  for (int i = lane; i < n; i += blockDim.x) {
    float x = fabsf(v[i]);
    value = isfinite(x) ? fmaxf(value, x) : INFINITY;
  }
  for (int i = lane; i < 12 * nb; i += blockDim.x) {
    float x = fabsf(body[i]) * (i % 12 < 3 ? 1.f : radius);
    value = isfinite(x) ? fmaxf(value, 2 * x) : INFINITY;
  }
  value = block_max(value);
  if (!lane) {
    int k = budget - counter[0] + 1;
    bool go = k < budget && !(value < eps);
    if (!go) {
      ++stats[0];
      stats[1] += k;
      stats[2] += (k < budget);
    }
    --counter[0];
    cudaGraphSetConditional(repeat, go);
    cudaGraphSetConditional(middle, go);
  }
}

extern "C" int vertex_schedule_exit_test(const float* v, int n, const float* body, int nb, float radius, float* maxima, int* counter,
                         int* stats, int budget, float eps, cudaGraphConditionalHandle repeat,
                         cudaGraphConditionalHandle middle, cudaStream_t st) {
  if (n > 1024) {
    int blocks = std::min(256, (n + 255) / 256);
    soft_maxima<<<blocks, 256, 0, st>>>(v, n, maxima);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    v = maxima;
    n = blocks;
  }
  decide<<<1, 256, 0, st>>>(v, n, body, nb, radius, counter, stats, budget, eps, repeat, middle);
  return cudaGetLastError();
}

#include "audit.cuh"
#include "grid.cuh"
