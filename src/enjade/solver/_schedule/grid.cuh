// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Per-pass spatial hash with a second level of Morton-ordered bounding volumes.
// A primitive lives either in one center bin or in one overflow group, never both.
namespace grid {
using local_bvh::Cache;
using local_bvh::Bounds;
constexpr int block = 128, width = 64;
// Zero-based leaf indices fit through 65,536 leaves. Keep all counters
// and BVH node indices full width, including in the overflow path.
constexpr int compact_limit = 1 << 16;
struct alignas(16) Record {
  float x, y, z;
  unsigned bits;
  float a, b, c;
  int base;
};
// One warp can scan the list without walking the full spatial hash.
constexpr int sparse_groups = 32;
struct Map {
  int *counts, *slots;
  int2* changed;
  Record *leaves, *all, *spill;
  const int2* order;
  int bins;
  float cell;
};

__host__ __device__ int key(int x, int y, int z, int mask) {
  // No aliasing inside any 4x4x4 query window. More distant collisions
  // merely add candidates, which must pass the original geometric tests.
  unsigned h = unsigned(x >> 2) * 73856093u ^ unsigned(y >> 2) * 19349663u ^
               unsigned(z >> 2) * 83492791u;
  return (((h ^ (h >> 16)) << 6) & mask) | ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
}

// Capture-time estimate in Record loads per query. Use the same hash,
// slot limit and Morton order as the live grid. Overflow costs one record
// per nonempty spill group. Estimate occupancy as seen by a random binned
// primitive (size-biased mean), over the minimum 2x2x2 neighborhood.
extern "C" float vertex_schedule_cell(const float4* boxes, int n, int bins,
                                      const float* choices, int count) {
  float best = choices[0];
  double cost = INFINITY;
  std::vector<int> loads(bins);
  for (int i = 0; i < count; ++i) {
    std::fill(loads.begin(), loads.end(), 0);
    int spill = 0, last = -1, stored = 0;
    double visits = 0;
    float cell = choices[i], r = .5f / cell;
    for (int j = 0; j < n; ++j) {
      float4 b = boxes[j];
      float x = b.x*r, y = b.y*r, z = b.z*r;
      if (b.w <= cell && fabsf(x) < 0x1p30f && fabsf(y) < 0x1p30f && fabsf(z) < 0x1p30f) {
        int h = key(int(floorf(x)), int(floorf(y)), int(floorf(z)), bins-1);
        if (loads[h] < width) {
          visits += 2*loads[h] + 1;  // (k+1)^2 - k^2
          ++loads[h];
          ++stored;
          continue;
        }
      }
      if (last != j/32) ++spill;
      last = j/32;
    }
    double score = spill + (stored ? 8*visits/stored : 0);
    if (score < cost) {
      cost = score;
      best = cell;
    }
  }
  return best;
}

__device__ void group(Bounds b, unsigned bits, int base, Record* dst, int* count) {
  float v[6] = {b.lo[0], b.lo[1], b.lo[2], -b.hi[0], -b.hi[1], -b.hi[2]};
#pragma unroll
  for (int j = 0; j < 6; j++) {
    if (!(bits & (1u << (threadIdx.x % 32)))) v[j] = CUDART_INF_F;
#pragma unroll
    for (int d = 16; d; d >>= 1) v[j] = fminf(v[j], __shfl_down_sync(~0u, v[j], d));
  }
  if (threadIdx.x % 32 == 0)
    dst[count ? atomicAdd(count, 1) : base / 32] = {v[0], v[1], v[2], bits, -v[3], -v[4], -v[5], base};
}

template<bool GroupOnly>
__global__ void build(Cache c, Map m, const int* changed) {
  int i = blockIdx.x * block + threadIdx.x, base = i & ~31;
  if (base >= c.nl || !c.scene->control[0]) return;
  Bounds b{};
  bool spill = false, moved = false;
  if (i < c.nl) {
    int2 e = m.order[i];
    moved = changed && changed[e.y];
    b = local_bvh::load_box(*c.scene, e.y);
    m.leaves[i] = {b.lo[0], b.lo[1], b.lo[2], unsigned(e.x), b.hi[0], b.hi[1], b.hi[2], e.y};
    float w = fmaxf(b.hi[0] - b.lo[0], fmaxf(b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]));
    spill = GroupOnly || w > m.cell;
    if (!spill) {
      float r = .5f / m.cell;
      int bin = key(__float2int_rd((b.lo[0] + b.hi[0]) * r),
                    __float2int_rd((b.lo[1] + b.hi[1]) * r),
                    __float2int_rd((b.lo[2] + b.hi[2]) * r), m.bins - 1);
      int n = atomicAdd(m.counts + bin, 1);
      if (n < width) {
        int offset = bin * width + n;
        if (c.nl <= compact_limit) reinterpret_cast<uint16_t*>(m.slots)[offset] = uint16_t(i);
        else m.slots[offset] = i;
      } else spill = true;
    }
  }
  group(b, __ballot_sync(~0u, i < c.nl), base, m.all, nullptr);
  if (changed) {
    unsigned mask = __ballot_sync(~0u, moved);
    if (mask && threadIdx.x % 32 == 0) {
      int pos = atomicAdd(m.counts + m.bins + 1, 1);
      if (pos < sparse_groups) m.changed[pos] = make_int2(base / 32, int(mask));
    }
  }
  if constexpr (GroupOnly) return;
  unsigned live = __ballot_sync(~0u, spill);
  if (live) group(b, live, base, m.spill, m.counts + m.bins);
}

__device__ bool overlaps(Record a, Record b) {
  return a.x <= b.a && a.a >= b.x && a.y <= b.b && a.b >= b.y && a.z <= b.c && a.c >= b.z;
}

template<bool EE, bool Box>
__device__ __forceinline__ void visit(const Cache& c, Map m, Query a, Item item, int id,
                                      Record window, bool dirty, const int* nodes, const Bounds& box) {
  Record b = m.leaves[id];
  if (!overlaps(window, b)) return;
  const float leaf[6] = {b.x, b.y, b.z, b.a, b.b, b.c};
  if constexpr (EE) {
    // Both exact boxes have already been loaded. Keep the directed
    // rounding tests in the same order for incremental reverse ownership.
    const float query[6] = {box.lo[0], box.lo[1], box.lo[2], box.hi[0], box.hi[1], box.hi[2]};
    if (b.base <= a.own) {
      if (nodes && !nodes[b.base] && local_bvh::eligible<true>(c, c.items[b.bits], item))
        inspect_pair<true, false>(*c.scene, {int(b.bits), b.base, a.id, a.own}, c.cap, c.slack, query, leaf);
    } else if (local_bvh::eligible<true>(c, item, c.items[b.bits])) {
      inspect_pair<true, false>(*c.scene, {a.id, a.own, int(b.bits), b.base}, c.cap, c.slack, leaf, query);
    }
  } else if ((dirty || nodes[b.base]) && local_bvh::eligible<false>(c, item, c.items[b.bits])) {
    inspect_pair<false, Box>(*c.scene, {a.id, a.own, int(b.bits), b.base}, c.cap, c.slack, leaf);
  }
}

template<bool EE, bool Box, int Warps, bool GroupOnly>
__global__ void search(Cache c, Map m, const int* vertices, const int* nodes) {
  int warp = (blockIdx.x * block + threadIdx.x) / 32, lane = threadIdx.x % 32;
  int q = warp / Warps, part = warp % Warps;
  if (q >= c.nq || !c.scene->control[0]) return;
  const Scene& s = *c.scene;
  Query a = c.plan[q];
  Item item = c.items[EE ? a.id : c.nl + a.id];
  // Growth marks every incident leaf before the incremental search.
  // A changed edge owns its clean neighbors in both directions. Two
  // changed edges retain the usual lower-node ownership.
  if (EE && nodes && !nodes[a.own]) return;
  bool dirty = EE || !vertices || vertices[a.id];
  Bounds b;
  if (EE) b = local_bvh::load_box(s, a.own);
  else {
#pragma unroll
    for (int j = 0; j < 3; j++) {
      float p = s.x[3*a.id+j], v = s.step[4*a.id+j];
      float2 e = support<Box>(p, p+v, v, 0, s.step[4*a.id+3]);
      b.lo[j] = e.x;
      b.hi[j] = e.y;
    }
  }
  float scale = 1.f;
#pragma unroll
  for (int j = 0; j < 3; j++) scale = fmaxf(scale, fmaxf(fabsf(b.lo[j]), fabsf(b.hi[j])));
  float pad = s.settings[1] + 2*c.slack + 8.e-6f*scale + 1.e-6f;
  Record win = {b.lo[0]-pad, b.lo[1]-pad, b.lo[2]-pad, 0,
                b.hi[0]+pad, b.hi[1]+pad, b.hi[2]+pad, 0};
  // Extending by half a cell covers every target whose center was binned.
  // A larger window walks the complete groups, including unbinned leaves.
  // A clean vertex can only gain pairs with changed triangles. When
  // the list overflows, use the ordinary complete query with dirty tests.
  int changed = !dirty ? m.counts[m.bins + 1] : sparse_groups + 1;
  bool sparse = changed <= sparse_groups;
  bool wide = GroupOnly || sparse;
  if (!GroupOnly && !sparse) {
    int lo[3], dim[3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      float r = 1.f / m.cell;
      float l = (b.lo[j]-pad)*r-.50001f, h = (b.hi[j]+pad)*r+.50001f;
      if (fabsf(l) > 1048576.f || fabsf(h) > 1048576.f) wide = true;
      lo[j] = __float2int_rd(l);
      dim[j] = int(unsigned(__float2int_rd(h)) - unsigned(lo[j]) + 1u);
      wide |= unsigned(dim[j])-1u >= 4u;
    }
    if (!wide) {
      float rx = __frcp_rn(float(dim[0])), ry = __frcp_rn(float(dim[1]));
      // Probe a stripe of cells in parallel. Only occupied bins need a
      // warp traversal. Their leaf indices are contiguous within a bin.
      int cells = dim[0]*dim[1]*dim[2];
      for (int base = part; base < cells; base += 32*Warps) {
        int i = base + lane*Warps;
        int bin = 0, count = 0;
        if (i < cells) {
          int yz = int((i+.25f)*rx), z = int((yz+.25f)*ry);
          bin = key(lo[0]+i-yz*dim[0], lo[1]+yz-z*dim[1], lo[2]+z, m.bins-1);
          count = min(width, m.counts[bin]);
        }
        unsigned occupied = __ballot_sync(~0u, count != 0);
        while (occupied) {
          int owner = __ffs(occupied)-1;
          occupied &= occupied-1;
          int start = __shfl_sync(~0u, bin, owner) * width;
          int size = __shfl_sync(~0u, count, owner);
          for (int k = lane; k < size; k += 32) {
            int index = start + k;
            int id = c.nl <= compact_limit ? int(reinterpret_cast<const uint16_t*>(m.slots)[index]) : m.slots[index];
            visit<EE,Box>(c, m, a, item, id, win, dirty, nodes, b);
          }
        }
      }
    }
  }
  int n = wide ? (c.nl+31)/32 : m.counts[m.bins];
  if (sparse) n = changed;
  const Record* groups = wide ? m.all : m.spill;
  // For EE the full list has an immutable prefix of ineligible nodes.
  // Spill groups are appended in arbitrary order and have no such prefix.
  int first = EE && !nodes && wide ? item.c : 0;
  // Stripe groups across the query's warps before loading their bounds.
  for (int offset = first + part; offset < n; offset += 32 * Warps) {
    int i = offset + lane * Warps;
    Record g{};
    if (i < n) {
      if (sparse) {
        int2 entry = m.changed[i];
        g = m.all[entry.x];
        g.bits = unsigned(entry.y);
      } else g = groups[i];
    }
    unsigned bits = __ballot_sync(~0u, i < n && overlaps(win, g));
    while (bits) {
      int j = __ffs(bits)-1;
      bits &= bits-1;
      int base = __shfl_sync(~0u, g.base, j);
      unsigned live = __shfl_sync(~0u, g.bits, j);
      if (live & (1u << lane)) visit<EE,Box>(c, m, a, item, base+lane, win, dirty, nodes, b);
    }
  }
}

template<int Warps, bool GroupOnly = false>
int launch(const Cache& c, Map m, bool ee, bool box, const int* v, const int* d, cudaStream_t st) {
  const int* changed = ee ? nullptr : d;
  if (!GroupOnly || changed) {
    auto code = cudaMemsetAsync(m.counts, 0, 4*(m.bins+2), st);
    if (code) return code;
  }
  build<GroupOnly><<<(c.nl+block-1)/block,block,0,st>>>(c,m,changed);
  int n = (c.nq*Warps*32+block-1)/block;
  if (ee) search<true,false,Warps,GroupOnly><<<n,block,0,st>>>(c,m,v,d);
  else if (box) search<false,true,Warps,GroupOnly><<<n,block,0,st>>>(c,m,v,d);
  else search<false,false,Warps,GroupOnly><<<n,block,0,st>>>(c,m,v,d);
  return cudaGetLastError();
}

extern "C" int vertex_schedule_grid(const Cache *c, const int2* order, int* work,
    int bins, float cell, int warps, int ee, int box, const int* v, const int* d, cudaStream_t st) {
  if (!c->nq) return 0;
  int* slots = work + bins + 4;
  Record* all = reinterpret_cast<Record*>(slots + bins*(c->nl <= compact_limit ? width/2 : width));
  int groups = (c->nl+31)/32;
  auto* changed = reinterpret_cast<int2*>(all + 2*groups + c->nl);
  Map m{work,slots,changed,all+2*groups,all,all+groups,order,bins,cell};
  switch (warps) {
    case 1: return bins ? launch<1>(*c,m,ee,box,v,d,st) : launch<1,true>(*c,m,ee,box,v,d,st);
    case 2: return bins ? launch<2>(*c,m,ee,box,v,d,st) : launch<2,true>(*c,m,ee,box,v,d,st);
    case 4: return bins ? launch<4>(*c,m,ee,box,v,d,st) : launch<4,true>(*c,m,ee,box,v,d,st);
    case 8: return bins ? launch<8>(*c,m,ee,box,v,d,st) : launch<8,true>(*c,m,ee,box,v,d,st);
    default: return cudaErrorInvalidValue;
  }
}
} // namespace grid
