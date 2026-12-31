// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

struct Node {
  int node, prim, end, skip;
};
struct Item {
  int a, b, c, flags;
};
struct Query {
  int id, own;
};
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
      const int group = x.flags >> 2;
      if ((x.flags & y.flags & 3) != 1 || (group && group == (y.flags >> 2)) ||
          x.a == y.a || x.a == y.b) continue;
      if (ee ? (x.b == y.a || x.b == y.b) : (x.a == y.c)) continue;
      if (np >= capacity) return -1;
      pairs[np++] = {a.id, a.own, b.prim, b.node};
    }
  }
  return np;
}

namespace grid {
constexpr int width = 64;
int key(int x, int y, int z, int mask) {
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
extern "C" float vertex_schedule_cell(const float* boxes, int n, int bins,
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
      const float* b = boxes + 4*j;
      float x = b[0]*r, y = b[1]*r, z = b[2]*r;
      if (b[3] <= cell && fabsf(x) < 0x1p30f && fabsf(y) < 0x1p30f && fabsf(z) < 0x1p30f) {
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

}  // namespace grid
