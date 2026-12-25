#pragma once

// Mesh Hybrid DAT, unit coordinates. Expand the actual VT and EE
// endpoints before screening: a short sample chord may hide cancellation
// between long nodal chords. Never cap a sample independently afterwards.
namespace {
// In a mixed solve one dimensionless variable represents each independent
// nodal chord, FEM point, or complete 6-DOF rigid path. The original
// component-wise terminal FEM layout remains available on mesh-only solves.
struct MixedMotion {
  int soft, vertices, groups;
  const int *owners;
  const float *caps;
  float *body_factor, *packed;
  const int *group_of, *offsets, *members, *ranges;
  float *group_cap;
  const Vec *positions;
  const float *anchor, *motion;
};
struct Local {
  int first, last, n, capacity, stride;
  float gamma;
  int *mapped;
  float *weights, *coverage;
  Vec *delta;
  int *pairs, *live;
  float *normal, *coeff;
  int *cloth, *status, *ids, *count, *cols;
  double *values, *bounds;
  float *unit, *next, *factor;
  MixedMotion mix;
  cudaGraphConditionalHandle branch;
  float *radius;
  float slack;
  int workers, patch;
};
D int compact_id(Local a, int i) {
  if (i >= a.mix.soft)
    i = a.mix.soft + a.mix.group_of[a.mix.owners[i]];
  return i - (a.last - a.first);
}
D float independent_cap(Local a, int col) {
  if (col < a.first)
    return 1;
  int i = col + (a.last - a.first);
  return i < a.mix.soft ? a.mix.caps[i] : a.mix.group_cap[i - a.mix.soft];
}
// A single path fraction keeps the moving bodies connected by joints
// synchronized. Reuse native rotation bounds and intersect all plane caps.
// Parallelize over vertices in each body's contiguous surface range.
__global__ void mixed_groups(Local a, bool terminal) {
  int lane = threadIdx.x % 32, group = tid() / 32;
  auto m = a.mix;
  if (group >= m.groups)
    return;
  float bound = 1, cost = 0;
  for (int k = m.offsets[group]; k < m.offsets[group + 1]; ++k) {
    int b = m.members[k];
    bound = fminf(bound, m.caps[m.vertices + b]);
    if (terminal) {
      int begin = m.ranges[b], end = m.ranges[b + 1];
      float length = 0;
      for (int v = begin + lane; v < end; v += 32)
        length += a.coverage[5 * (m.soft + v) + 4];
      if (end > begin)
        cost += length / (end - begin);
    }
  }
  if (terminal) {
    LOOP(int d = 16; d > 0; d >>= 1)
    cost += __shfl_down_sync(0xffffffff, cost, d);
  }
  if (!lane) {
    m.group_cap[group] = bound;
    if (terminal) {
      int i = a.n - m.groups + group;
      m.packed[i] = 1;
      m.packed[a.n + 9 + i] = 1000.f * cost * bound;
    }
  }
}
__global__ void mixed_cost(Local a) {
  int i = tid();
  if (i >= a.n - a.mix.groups)
    return;
  int v = i < a.first ? i : i + a.last - a.first;
  Vec d = a.delta[v];
  float cost = fabsf(d[0]) + fabsf(d[1]) + fabsf(d[2]);
  a.mix.packed[i] = 1;
  a.mix.packed[a.n + 9 + i] = 1000.f * cost * independent_cap(a, i);
}
D void publish_column(Local a, int i, float x) {
  if (!a.mix.packed) {
    a.factor[i] = 1;
    if (i < a.first || i >= a.last)
      a.delta[i] = scaled(a.delta[i], x);
    return;
  }
  int v = i < a.first ? i : i + a.last - a.first;
  float fraction = x * independent_cap(a, i);
  if (v < a.mix.soft) {
    a.delta[v] = scaled(a.delta[v], fraction);
    a.factor[v] = 1;
  } else {
    int group = v - a.mix.soft;
    for (int k = a.mix.offsets[group]; k < a.mix.offsets[group + 1]; ++k)
      a.mix.body_factor[a.mix.members[k]] = fraction;
  }
}

__global__ void cover(Local a) {
  int i = tid();
  // The swept BVH reads D for every vertex. Body curve evaluation writes
  // the tangent into coverage only, so publish it before the mesh query.
  for (int v = a.mix.soft + i; v < a.mix.vertices; v += gridDim.x * blockDim.x)
    LOOP(int k = 0; k < 3; k++)
  a.delta[v][k] = a.coverage[5 * v + k];
  if (i >= a.last - a.first)
    return;
  Vec pos = {}, neg = {}, above = {}, below = {};
  Vec chord = a.delta[a.first + i];
  float total = 0;
  LOOP(int k = 0; k < 4; k++) {
    int node = a.mapped[4 * i + k];
    if (node >= 0) {
      float w = a.weights[4 * i + k];
      Vec d = scaled(a.delta[node], w);
      total += w;
      LOOP(int j = 0; j < 3; j++) {
        pos[j] += fmaxf(0, d[j]);
        neg[j] += fmaxf(0, -d[j]);
        // Any partial chord is the sum of (sum w_i alpha_i)*chord
        // and a box of residuals. Using a single segment parameter
        // for all axes also covers the six diagonal BVH projections.
        float r = d[j] - w * chord[j];
        above[j] += fmaxf(0, r);
        below[j] += fmaxf(0, -r);
      }
    }
  }
  float extra = 0;
  Vec extent;
  LOOP(int j = 0; j < 3; j++) {
    float overshoot = fmaxf(0, total - 1) * fabsf(chord[j]);
    extra = fmaxf(extra, fmaxf(above[j], below[j]) + overshoot);
    extent[j] = fmaxf(pos[j], neg[j]);
  }
  float radius = sqrtf(dot(extent, extent));
  a.radius[i] = radius * (1 + 2e-6f);
  // A nonzero floor avoids invalidating every cached page for tiny
  // fluctuations in the residual. Inflate cached radial support too.
  // The LP still uses the unpadded radius of this exact sweep.
  float bend = fmaxf(extra + 2e-6f * radius, a.slack / 8);
  a.coverage[5 * (a.first + i) + 3] = 8 * bend;
  a.coverage[5 * (a.first + i) + 4] =
      fmaxf(a.radius[i], sqrtf(dot(chord, chord)) + 1.732051f * bend);
}
struct Row {
  int id[8], size;
  double v[8];
  D void insert(int col, double x) {
    if (x == 0)
      return;
    int p = 0;
    while (p < size && id[p] < col)
      ++p;
    if (p < size && id[p] == col) {
      v[p] += x;
      return;
    }
    for (int j = size; j > p; --j) {
      id[j] = id[j - 1];
      v[j] = v[j - 1];
    }
    id[p] = col;
    v[p] = x;
    ++size;
  }
  D void endpoint(Local a, int i, const float *normal, double sign,
                  bool terminal, float direction) {
    if (i >= a.first && i < a.last) {
      LOOP(int j = 0; j < 4; j++) {
        int at = 4 * (i - a.first) + j, node = a.mapped[at];
        if (node >= 0) {
          double d = 0;
          LOOP(int k = 0; k < 3; k++) d += double(normal[k]) * a.delta[node][k];
          insert(a.mix.packed ? node : 3 * node, sign * a.weights[at] * d);
        }
      }
    } else if (a.mix.packed) {
      // Native DAT already projects the signed endpoint velocity and
      // subtracts the rotational curvature bound for rigid vertices.
      int j = compact_id(a, i);
      if (j < a.first || j >= a.n) {
        atomicOr(a.status + 2, 32);
        return;
      }
      insert(j, -double(direction) * independent_cap(a, j));
    } else {
      bool scalar = !terminal || a.cloth[i];
      LOOP(int k = 0; k < 3; k++)
      insert(3 * i + (scalar ? 0 : k), sign * normal[k] * a.delta[i][k]);
    }
  }
};
// For a point against a rigid triangle we can transport the separating
// normal with the face. In the body frame the relative path is
// exp(-s W)(p - c + d - s t), where d is any partial nodal chord.
// Projecting the second-order remainder on n costs at most
// s |W n| (|W (p-c)| / 2 + |d| + |t|). This avoids charging a point
// near the rotation axis for the sweep of a distant triangle corner.
// Use ONE frame for all three inequalities of the same triangle.
D bool rotating_vt(Local a, const int *pair, const float *normal,
                   const float *dir, float &relative) {
  auto m = a.mix;
  int point = pair[1];
  if (!m.motion || point < a.first || point >= a.last || pair[2] < m.soft ||
      pair[3] < m.soft || pair[4] < m.soft || pair[2] >= m.vertices ||
      pair[3] >= m.vertices || pair[4] >= m.vertices)
    return false;
  int b = m.owners[pair[2]];
  if (b < 0 || m.owners[pair[3]] != b || m.owners[pair[4]] != b)
    return false;
  const float *t = m.motion + 6 * b, *w = t + 3;
  if (w[0] == 0 && w[1] == 0 && w[2] == 0)
    return false;
  double H[3], K[3], theta2 = 0, ht = 0, kr = 0;
  double arm[3], n2 = 0, u2 = 0, t2 = 0, closing = 0;
  Vec q = m.positions[point];
  LOOP(int j = 0; j < 3; j++) arm[j] = double(q[j]) - m.anchor[7 * b + j];
  LOOP(int j = 0; j < 3; j++) {
    int k = (j + 1) % 3, l = (j + 2) % 3;
    double r = double(w[k]) * arm[l] - double(w[l]) * arm[k];
    double h = double(w[k]) * normal[l] - double(w[l]) * normal[k];
    H[j] = h;
    theta2 += double(w[j]) * w[j];
    ht += h * t[j];
    kr -= h * r;
    n2 += h * h;
    u2 += r * r;
    t2 += double(t[j]) * t[j];
    closing += double(normal[j]) * (double(t[j]) + r);
  }
  double error =
      sqrt(n2) * (.5 * sqrt(u2) + sqrt(t2) + a.radius[point - a.first]);
  // Rotate the normal instead of bounding the entire relative velocity.
  // For s in [0,1], n(s) = n + s H + s^2 K/2 + R, H = W n, K = W H.
  // The signed translation and arm curvature share the same s^2.
  // Each partial grid displacement is independently in [0, w_i d_i].
  if (theta2 < 1.) {
    LOOP(int j = 0; j < 3; j++) {
      int k = (j + 1) % 3, l = (j + 2) % 3;
      K[j] = w[k] * H[l] - w[l] * H[k];
    }
    double loss = fmax(0., ht - .5 * kr);
    LOOP(int i = 0; i < 4; i++) {
      int at = 4 * (point - a.first) + i, node = a.mapped[at];
      if (node >= 0) {
        double hv = 0, kv = 0;
        LOOP(int j = 0; j < 3; j++) {
          hv += H[j] * a.delta[node][j];
          kv += K[j] * a.delta[node][j];
        }
        loss += a.weights[at] * fmax(0., fmax(-hv, -hv - .5 * kv));
      }
    }
    // |R . arm| <= s^3 |Wn| |W| |W arm|/6. Use second order
    // remainder for translation and third order for the nodal box.
    double theta = sqrt(theta2);
    loss +=
        sqrt(n2) * theta *
        ((sqrt(u2) + theta * a.radius[point - a.first]) / 6 + .5 * sqrt(t2));
    error = fmin(error, loss);
  }
  relative = __double2float_rd(-closing - error);
  return isfinite(relative) && relative > fminf(dir[1], fminf(dir[2], dir[3]));
}
// Count all potentially binding rows, then write the original 14-plane
// value layout with an indirect column table. A row has at most 8 terms.
template <bool pack> D void expand_rows(Local a, bool terminal) {
  int live = *a.live;
  if (live < 0 || live > a.capacity) {
    if (!tid())
      atomicOr(a.status + 2, 32);
    return;
  }
  int n = pack ? *a.count : 4 * live;
  for (int i = tid(); i < n; i += blockDim.x * gridDim.x) {
    int code = pack ? a.ids[i] : i, p = code / 4, h = code % 4;
    const int *pair = a.pairs + 5 * p;
    bool edge = pair[0] != 0;
    if (!edge && h == 3)
      continue;
    int l = pair[1 + (edge ? h / 2 : 0)],
        r = pair[1 + (edge ? 2 + h % 2 : 1 + h)];
    int nv = a.mix.packed ? a.mix.vertices : a.n;
    if (l < 0 || l >= nv || r < 0 || r >= nv) {
      atomicOr(a.status + 2, 32);
      continue;
    }
    const float *normal = a.normal + a.stride * p;
    double limit = double(a.gamma) * a.coeff[p * 8 + h];
    const float *direction = a.coeff + 8 * p + 4;
    float right = direction[edge ? 2 + h % 2 : 1 + h];
    if (!isfinite(limit) || !isfinite(right) ||
        !isfinite(direction[edge ? h / 2 : 0])) {
      atomicOr(a.status + 2, 32);
      continue;
    }
    float relative;
    if (!edge && a.mix.groups &&
        rotating_vt(a, pair, normal, direction, relative)) {
      // All three right endpoints now have the same projected motion.
      if (h != 0)
        continue;
      right = relative;
      const float *g = a.coeff + p * 8;
      limit = double(a.gamma) * fminf(g[0], fminf(g[1], g[2]));
    }
    if (!pack && a.mix.packed && limit > 0) {
      // The box of all partial grid chords fits in the coverage sphere.
      // A rigid or FEM endpoint can close by at most its signed native
      // projection (caps never exceed one). Reject only strict slack.
      double norm2 = 0;
      LOOP(int k = 0; k < 3; k++) norm2 += double(normal[k]) * normal[k];
      double norm = sqrt(norm2), bound = 0;
      LOOP(int k = 0; k < 2; k++) {
        int v = k ? r : l;
        float proj = k ? right : direction[edge ? h / 2 : 0];
        bound += (v >= a.first && v < a.last) ? norm * a.radius[v - a.first]
                                              : (proj < 0 ? -double(proj) : 0.);
      }
      if (bound < limit - 1e-14 && isfinite(bound) && isfinite(limit))
        continue;
    }
    Row row = {};
    row.endpoint(a, l, normal, -1, terminal, direction[edge ? h / 2 : 0]);
    row.endpoint(a, r, normal, 1, terminal, right);
    double top = 0, scale = fabs(limit);
    for (int j = 0; j < row.size; j++) {
      top += fmax(0., row.v[j]);
      scale = fmax(scale, fabs(row.v[j]));
      if (!isfinite(row.v[j]))
        atomicOr(a.status + 2, 32);
    }
    if (!isfinite(limit)) {
      atomicOr(a.status + 2, 32);
      continue;
    }
    if (!pack) {
      if (top >= limit - 1e-14 && (top > 0 || limit < 0))
        a.ids[atomicAdd(a.count, 1)] = code;
    } else {
      int at = 2 * n + 14 * i;
      a.cols[2 * i] = ~at;
      a.cols[2 * i + 1] = ~(at + 7);
      double inv = scale > 0 ? 1 / scale : 1;
      LOOP(int j = 0; j < 14; j++) {
        a.cols[at + j] = j < row.size ? row.id[j] : 1;
        a.values[j * n + i] = j < row.size ? row.v[j] * inv : 0.;
      }
      a.bounds[i] = limit * inv;
    }
  }
}
template <bool pack> __global__ void local_rows(Local a, bool terminal) {
  expand_rows<pack>(a, terminal);
}
// Intermediate sweeps: start at zero. Each pass grants closing nodes
// the separation already earned by opening nodes in the preceding pass.
// The simultaneous bounds increase monotonically for nonnegative gaps.
D void relax_rows(Local a, const float *x, float *next) {
  int count = *a.count;
  for (int i = tid(); i < count; i += blockDim.x * gridDim.x) {
    double pos = 0, b = a.bounds[i];
    for (int k = 0; k < 8; k++) {
      double c = a.values[k * count + i];
      if (c > 0)
        pos += c;
      else if (c < 0)
        b -= c * x[a.cols[2 * count + 14 * i + k] / (a.mix.packed ? 1 : 3)];
    }
    if (pos > b && pos > 0) {
      float cap = __double2float_rd(fmax(0., b) / pos);
      for (int k = 0; k < 8; k++)
        if (a.values[k * count + i] > 0)
          atomicMin(reinterpret_cast<unsigned *>(
                        next + a.cols[2 * count + 14 * i + k] /
                                   (a.mix.packed ? 1 : 3)),
                    __float_as_uint(cap));
    }
  }
}
__global__ void relax_global(Local a, const float *x, float *next) {
  relax_rows(a, x, next);
}
// Small contact patches fit both acceptance vectors in one CTA.
// All rounds use the same packed rows and the same refinement budget.
__global__ void relax_patch(Local a, int passes, bool pack) {
  if (pack) {
    if (!threadIdx.x)
      *a.count = 0;
    __syncthreads();
    expand_rows<false>(a, false);
    __syncthreads();
    if (*a.count)
      expand_rows<true>(a, false);
    __syncthreads();
  }
  extern __shared__ float workspace[];
  float *x = workspace, *next = x + a.n;
  int t = threadIdx.x;
  if (!*a.count) {
    for (int i = t; i < a.n; i += blockDim.x)
      publish_column(a, i, 1);
    return;
  }
  for (int i = t; i < a.n; i += blockDim.x)
    x[i] = 0;
  for (int it = 0; it < passes; it++) {
    for (int i = t; i < a.n; i += blockDim.x)
      next[i] = 1;
    __syncthreads();
    relax_rows(a, x, next);
    __syncthreads();
    float *tmp = x;
    x = next;
    next = tmp;
  }
  for (int i = t; i < a.n; i += blockDim.x) {
    publish_column(a, i, x[i]);
  }
}
// A single block owns selection and packing for very small meshes.
// Loop over the full live count even when it exceeds the block size.
__global__ void select_patch(Local a, bool terminal) {
  if (!threadIdx.x)
    *a.count = 0;
  __syncthreads();
  expand_rows<false>(a, terminal);
  __syncthreads();
  if (*a.count)
    expand_rows<true>(a, terminal);
}
__global__ void reset_bounds(float *x, int n, float value) {
  if (tid() < n)
    x[tid()] = value;
}
__global__ void has_local_rows(const int *count,
                               cudaGraphConditionalHandle branch) {
  cudaGraphSetConditional(branch, *count != 0);
}
__global__ void accept_local(Local a, float *x, bool gated = false) {
  int i = tid();
  if (i >= a.n)
    return;
  publish_column(a, i, gated && !*a.count ? 1.f : x[i]);
}
__global__ void lift_local(Local a) {
  int i = tid();
  if (i >= a.last - a.first)
    return;
  Vec out = {};
  LOOP(int k = 0; k < 4; k++) {
    int at = 4 * i + k, node = a.mapped[at];
    if (node >= 0) {
      Vec d = a.delta[node];
      LOOP(int j = 0; j < 3; j++) out[j] += a.weights[at] * d[j];
    }
  }
  a.delta[a.first + i] = out;
  if (a.mix.packed)
    a.factor[a.first + i] = 1;
}
} // namespace
extern "C" int mpm_local_size() { return sizeof(Local); }
extern "C" int mpm_local(const void *args, int stage, int passes,
                         cudaStream_t stream) {
  Local a = *static_cast<const Local *>(args);
  int blocks = (a.last - a.first + 127) / 128;
  if (stage == 0)
    cover<<<blocks, 128, 0, stream>>>(a);
  // For large patches captured graphs run 4 (select), conditionally 5
  // (pack and relax), then 6 (publish). Eager mode uses stage 1.
  bool gated = stage == 4;
  if (gated)
    stage = 1;
  if ((stage == 1 || stage == 2) && a.mix.groups)
    mixed_groups<<<(a.mix.groups + 3) / 4, 128, 0, stream>>>(a, stage == 2);
  if (stage == 2 && a.mix.packed)
    mixed_cost<<<(a.n + 127) / 128, 128, 0, stream>>>(a);
  bool small = a.workers == 1;
  bool fused = stage == 1 && !gated && small && a.patch;
  if ((stage == 1 || stage == 2) && small) {
    if (!fused)
      select_patch<<<1, 256, 0, stream>>>(a, stage == 2);
  } else if (stage == 1 || stage == 2) {
    auto err = cudaMemsetAsync(a.count, 0, sizeof(int), stream);
    if (err != cudaSuccess)
      return err;
    local_rows<false><<<a.workers, 128, 0, stream>>>(a, stage == 2);
    if (!gated)
      local_rows<true><<<a.workers, 128, 0, stream>>>(a, stage == 2);
  }
  if (gated) {
    has_local_rows<<<1, 1, 0, stream>>>(a.count, a.branch);
    return cudaGetLastError();
  }
  if (stage == 5 && !small)
    local_rows<true><<<a.workers, 128, 0, stream>>>(a, false);
  if (stage == 1 && a.patch) {
    relax_patch<<<1, 256, 2 * a.n * sizeof(float), stream>>>(a, passes, fused);
  } else if (stage == 1 || stage == 5) {
    int n = a.n, b = (n + 127) / 128;
    float *x = a.unit, *next = a.next;
    reset_bounds<<<b, 128, 0, stream>>>(x, n, 0);
    for (int it = 0; it < passes; it++) {
      reset_bounds<<<b, 128, 0, stream>>>(next, n, 1);
      relax_global<<<a.workers, 128, 0, stream>>>(a, x, next);
      float *tmp = x;
      x = next;
      next = tmp;
    }
    if (stage == 1)
      accept_local<<<b, 128, 0, stream>>>(a, x);
  }
  if (stage == 6)
    accept_local<<<(a.n + 127) / 128, 128, 0, stream>>>(
        a, passes % 2 ? a.next : a.unit, true);
  if (stage == 3 && a.mix.packed)
    accept_local<<<(a.n + 127) / 128, 128, 0, stream>>>(a, a.unit);
  if (stage == 1 || stage == 3 || stage == 6)
    lift_local<<<blocks, 128, 0, stream>>>(a);
  return cudaGetLastError();
}

#include "mpm_transfer.cuh"

#include "mpm_limits.cuh"
