// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <math_constants.h>
// Per-world broad-phase rows. The native filter still decides
// eligibility, proximity and motion bounds for every emitted pair.
namespace local_bvh {
struct Bounds {
  float lo[3], hi[3];
};
struct Row {
  Bounds box;
  float pad;
  int count;
};
struct Cache {
  const Scene* scene;
  const int* wide;
  const int* leaves;
  const Query* plan;
  const Item* items;
  Bounds *previous, *changes;
  Row* rows;
  int2* candidates;
  unsigned long long* stats;
  const int *owners, *excluded;
  int nl, nq, cap, width, groups, bodies;
  float slack;
};
constexpr int tile = 128;
__device__ __forceinline__ Bounds load_box(const Scene& s, int node) {
  Bounds x;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    x.lo[k] = s.box[node * 6 + k];
    x.hi[k] = s.box[node * 6 + 3 + k];
  }
  return x;
}
__device__ __forceinline__ bool inside(Bounds x, Bounds ref, float r) {
  bool ok = true;
#pragma unroll
  for (int k = 0; k < 3; ++k) ok &= fabsf(x.lo[k] - ref.lo[k]) <= r && fabsf(x.hi[k] - ref.hi[k]) <= r;
  return ok;
}
__device__ __forceinline__ bool overlaps(Bounds x, Bounds y, float pad) {
  bool ok = true;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float mag =
        fmaxf(1.f, fmaxf(fmaxf(fabsf(x.lo[k]), fabsf(x.hi[k])), fmaxf(fabsf(y.lo[k]), fabsf(y.hi[k]))));
    float p = pad + 4.e-6f * mag;
    ok &= x.lo[k] <= y.hi[k] + p && y.lo[k] <= x.hi[k] + p;
  }
  return ok;
}
// Group changed leaves in Morton order. Only the new location can introduce
// missing pairs. Old pairs are harmless because every use checks live bounds.
__global__ void changed_targets(Cache c) {
  int first = (static_cast<long long>(blockIdx.x) * c.nl) / c.groups;
  int end = (static_cast<long long>(blockIdx.x + 1) * c.nl) / c.groups;
  bool moved = false;
  Bounds box{};
  for (int i = first + threadIdx.x; i < end; i += tile) {
    Bounds live = load_box(*c.scene, c.leaves[i]);
    if (!inside(live, c.previous[i], c.slack)) {
      c.previous[i] = live;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        box.lo[k] = moved ? fminf(box.lo[k], live.lo[k]) : live.lo[k];
        box.hi[k] = moved ? fmaxf(box.hi[k], live.hi[k]) : live.hi[k];
      }
      moved = true;
    }
  }
  __shared__ float partial[6][tile / 32];
  bool any = __syncthreads_or(moved);
  if (!any) {
    if (!threadIdx.x) c.changes[blockIdx.x].lo[0] = CUDART_INF_F;
    return;
  }
#pragma unroll
  for (int j = 0; j < 6; j++) {
    float v = moved ? (j < 3 ? box.lo[j] : -box.hi[j - 3]) : CUDART_INF_F;
#pragma unroll
    for (int d = 16; d; d >>= 1) v = fminf(v, __shfl_down_sync(~0u, v, d));
    if (!(threadIdx.x % 32)) partial[j][threadIdx.x / 32] = v;
  }
  __syncthreads();
  int j = threadIdx.x;
  if (j < 6) {
    float v = partial[j][0];
#pragma unroll
    for (int k = 1; k < tile / 32; k++) v = fminf(v, partial[j][k]);
    if (j < 3)
      c.changes[blockIdx.x].lo[j] = v;
    else
      c.changes[blockIdx.x].hi[j - 3] = -v;
  }
}
template <bool EE>
__device__ __forceinline__ bool eligible(const Cache& c, Item x, Item y) {
  if (!(x.flags & y.flags & 1) || (x.flags & y.flags & 2)) return false;
  if (c.bodies) {
    int owner = c.owners[x.a], other = c.owners[EE ? y.b : y.c];
    if (owner >= 0 && other >= 0) {
      if (owner == other && c.owners[y.a] == owner && c.owners[EE ? x.b : y.b] == owner) return false;
      if (c.excluded && c.excluded[owner * c.bodies + other]) return false;
    }
  }
  if (x.a == y.a || x.a == y.b) return false;
  return EE ? (x.b != y.a && x.b != y.b) : x.a != y.c;
}
template <bool EE, bool Box, bool Incremental = false>
__global__ void query(Cache c, const int* dirty_vertex, const int* dirty_node) {
  int tid = threadIdx.x, lane = tid % 8, q = (blockIdx.x * tile + tid) / 8;
  if (q >= c.nq) return;
  const Scene& s = *c.scene;
  if (!s.control[0]) return;
  Query a = c.plan[q];
  bool dirty = true;
  if (Incremental) {
    if (EE) {
      Item edge = c.items[a.id];
      dirty = dirty_vertex[edge.a] || dirty_vertex[edge.b] || dirty_node[a.own];
    } else {
      dirty = dirty_vertex[a.id];
    }
  }
  const unsigned mask = 255u << (tid % 32 & ~7);
  const unsigned lower = (1u << (tid % 32)) - 1;
  float pad = s.settings[1] + 2 * c.slack;
  Bounds x;
  if (EE)
    x = load_box(s, a.own);
  else {
#pragma unroll
    for (int k = 0; k < 3; k++) {
      float pos = s.x[3 * a.id + k], d = s.step[4 * a.id + k];
      float2 p = support<Box>(pos, pos + d, d, 0, s.step[4 * a.id + 3]);
      x.lo[k] = p.x;
      x.hi[k] = p.y;
    }
  }
  Row& row = c.rows[q];
  int count = row.count - 1;  // zero-initialized and overflowed rows have no certificate
  bool valid = count >= 0 && pad <= row.pad && inside(x, row.box, c.slack);
  int2* list = c.candidates + size_t(q) * c.width;
  if (valid) {
    bool stale = false;
    for (int i = lane; i < c.groups; i += 8) {
      if (c.changes[i].lo[0] != CUDART_INF_F) stale |= overlaps(row.box, c.changes[i], row.pad + 2 * c.slack);
    }
    valid = !__any_sync(mask, stale);
  }
  // Aggregate instrumentation across query groups in a warp.
  unsigned live = __activemask();
  unsigned hits = __ballot_sync(live, valid && !lane);
  unsigned misses = __ballot_sync(live, !valid && !lane);
  if ((tid % 32) == __ffs(live) - 1) {
    if (hits) atomicAdd(c.stats, static_cast<unsigned long long>(__popc(hits)));
    if (misses) atomicAdd(c.stats + 1, static_cast<unsigned long long>(__popc(misses)));
  }
  if (valid) {
    for (int i = lane; i < count; i += 8) {
      int2 b = list[i];
      if (dirty || dirty_node[b.y])
        inspect_pair<EE, Box>(s, {a.id, a.own, b.x, b.y}, c.cap, c.slack);
    }
    return;
  }
  // Since the last row build the query may move by slack, and a target
  // may move between opposite ends of its reference interval (2*slack).
  // On target recentering changed_targets invalidates intersecting rows.
  __shared__ int stack[tile / 8][80];
  int node = 0, top = 0, n = 0;
  Item left = c.items[EE ? a.id : c.nl + a.id];
  while (node >= 0) {
    int child = c.wide[16 * node + lane], prim = c.wide[16 * node + 8 + lane];
    bool hit = child >= 0;
    if (EE && (prim >= 0 ? child + 1 : -prim - 1) <= a.own + 1) hit = false;
    if (hit) hit = overlaps(x, load_box(s, child), pad + 3 * c.slack);
    bool candidate = hit && prim >= 0 && eligible<EE>(c, left, c.items[prim]);
    unsigned bits = __ballot_sync(mask, candidate);
    if (candidate) {
      int index = n + __popc(bits & lower);
      if (index < c.width) list[index] = make_int2(prim, child);
      // Overflow only disables caching, never emission of a live pair.
      // The certificate covers the entire row. Dirty flags restrict only
      // emission for this pass, never the candidates retained for later use.
      if (dirty || dirty_node[child])
        inspect_pair<EE, Box>(s, {a.id, a.own, prim, child}, c.cap, c.slack);
    }
    n += __popc(bits);
    unsigned sub = __ballot_sync(mask, hit && prim < 0);
    if (sub) {
      int last = (31 - __clz(sub)) % 8, pending = __popc(sub) - 1;
      if (top + pending >= 80) {
        if (!lane) {
          atomicOr(s.status + 2, 5);
          row.count = 0;
        }
        return;
      }
      if (hit && prim < 0 && lane != last) stack[tid / 8][top + __popc(sub & lower)] = child;
      top += pending;
      node = __shfl_sync(mask, child, last, 8);
    } else if (top) {
      __syncwarp(mask);
      node = stack[tid / 8][--top];
      __syncwarp(mask);
    } else
      node = -1;
  }
  if (!lane) {
    row.box = x;
    row.pad = pad;
    row.count = n <= c.width ? n + 1 : 0;
    if (n > c.width) atomicAdd(c.stats + 2, 1ull);
  }
}
}  // namespace local_bvh
extern "C" int vertex_schedule_local(const local_bvh::Cache* c, int ee, int box, cudaStream_t st) {
  using namespace local_bvh;
  if (!c->nq) return 0;
  changed_targets<<<c->groups, tile, 0, st>>>(*c);
  int blocks = (c->nq + tile / 8 - 1) / (tile / 8);
  if (ee)
    query<true, false><<<blocks, tile, 0, st>>>(*c, nullptr, nullptr);
  else if (box)
    query<false, true><<<blocks, tile, 0, st>>>(*c, nullptr, nullptr);
  else
    query<false, false><<<blocks, tile, 0, st>>>(*c, nullptr, nullptr);
  return cudaGetLastError();
}

extern "C" int vertex_schedule_incremental(const local_bvh::Cache* c, int ee, const int* dirty_vertex,
                                           const int* dirty_node, cudaStream_t st) {
  using namespace local_bvh;
  if (!c->nq) return 0;
  changed_targets<<<c->groups, tile, 0, st>>>(*c);
  int blocks = (c->nq + tile / 8 - 1) / (tile / 8);
  if (ee)
    query<true, false, true><<<blocks, tile, 0, st>>>(*c, dirty_vertex, dirty_node);
  else
    query<false, false, true><<<blocks, tile, 0, st>>>(*c, dirty_vertex, dirty_node);
  return cudaGetLastError();
}
