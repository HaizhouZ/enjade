// Finite strain MPM Lite. One factored tangent per occupied hexahedron.
// All kernels use the caller's stream and device-resident counts (graph safe).
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cuda_runtime.h>
#include <math_constants.h>
#include "pcg.cuh"
namespace {
using pcg::reduce;
constexpr int threads = 128;
#define D __device__ __forceinline__
#define LOOP _Pragma("unroll") for
struct Vec {
  float x[3];
  D float &operator[](int i) { return x[i]; }
};
struct Mat {
  Vec x[3];
  D Vec &operator[](int i) { return x[i]; }
};
struct Cell {
  int id, v[8];
};
struct StableFactors {
  Mat shear, volume;
};
struct Args {
  int n, cap, total, flags, mass, inertia, grid_only, sparse;
  float h, dt;
  int *ids, *map, *layout, *ints, *status, *diagnostic, *rows;
  int2 *meta;
  float *coeff, *scalars, *param, *centers;
  Vec *pos, *grid_v;
  float *loaded, *inv;
  Vec *rhs, *bulk, *solution;
  Cell *cells;
  StableFactors *tangent;
  Vec *r, *p, *ap, *z;
  float *sum;
  int *control, *slots, *mapped;
  float *inputs, *weights;
  int surface, contact_cap, stride, embedded;
  int owners, planes, plane_pitch, words;
  unsigned *bits;
  int *active, *fem_rows, *fem_cols, *degrees;
  int packed, entries;
  int *scan;
  int bonds;
  int2 *ends;
  float2 *law;
  float4 *axis;
  int *live_bonds;
  int support_grid, product_grid, contact_grid, response_grid;

  using Block = Mat;
  using Vector = Vec;
  D bool free_soft(int i);
  void multiply(int iter, int blocks, cudaStream_t stream);
};

D Vec mul(Mat m, Vec x) {
  Vec y = {};
  LOOP(int i = 0; i < 3; i++)
  LOOP(int j = 0; j < 3; j++) y[i] += m[i][j] * x[j];
  return y;
}
D Mat mul(Mat a, Mat b) {
  Mat m = {};
  LOOP(int i = 0; i < 3; i++)
  LOOP(int j = 0; j < 3; j++)
  LOOP(int k = 0; k < 3; k++) m[i][j] += a[i][k] * b[k][j];
  return m;
}
D Mat transpose(Mat a) {
  Mat m;
  LOOP(int i = 0; i < 3; i++) LOOP(int j = 0; j < 3; j++) m[i][j] = a[j][i];
  return m;
}
D Mat cof(Mat a) {
  Mat m;
  LOOP(int i = 0; i < 3; i++)
  LOOP(int j = 0; j < 3; j++)
  m[i][j] = a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3] -
            a[(i + 2) % 3][(j + 1) % 3] * a[(i + 1) % 3][(j + 2) % 3];
  return m;
}
D float dot(Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
D Vec sign(int k) {
  return {{k & 4 ? 1.f : -1.f, k & 2 ? 1.f : -1.f, k & 1 ? 1.f : -1.f}};
}
// Subtract opposite corners before scaling. Constant translations
// cancel exactly and only four vector differences enter the gradient.
D Mat paired_gradient(Cell cell, Vec *x, float scale) {
  Mat m = {};
  LOOP(int k = 0; k < 4; k++) {
    Vec v = x[cell.v[k]], opposite = x[cell.v[7 - k]], g = sign(k);
    LOOP(int i = 0; i < 3; i++)
    LOOP(int j = 0; j < 3; j++) m[i][j] += (v[i] - opposite[i]) * g[j];
  }
  LOOP(int i = 0; i < 3; i++) LOOP(int j = 0; j < 3; j++) m[i][j] *= scale;
  return m;
}
D void rotate(Mat &m, int p, int q, float c, float s) {
  LOOP(int k = 0; k < 3; k++) {
    float a = m[k][p], b = m[k][q];
    m[k][p] = a * c - b * s;
    m[k][q] = a * s + b * c;
  }
}
// One-sided Jacobi SVD for particle history repair and plasticity.
D Mat jacobi(Mat &m) {
  Mat V = {};
  LOOP(int k = 0; k < 3; k++) V[k][k] = 1;
#pragma unroll 1
  for (int sweep = 0; sweep < 8; sweep++) {
    bool changed = false;
    LOOP(int p = 0; p < 2; p++) LOOP(int q = p + 1; q < 3; q++) {
      float a = 0, b = 0, g = 0;
      LOOP(int k = 0; k < 3; k++) {
        a += m[k][p] * m[k][p];
        b += m[k][q] * m[k][q];
        g += m[k][p] * m[k][q];
      }
      if (fabsf(g) > 1e-7f * sqrtf(fabsf(a * b))) {
        float u = (b - a) / (2 * g),
              t = copysignf(1.f / (fabsf(u) + sqrtf(1 + u * u)), u);
        float c = rsqrtf(1 + t * t), s = t * c;
        rotate(m, p, q, c, s);
        rotate(V, p, q, c, s);
        changed = true;
      }
    }
    if (!changed)
      break;
  }
  return V;
}
D int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
// Build the same symmetric BSR support as the general assembly, using
// forward stencils instead of discovering contacts through every possible
// neighbouring cell. In a factored solve, bulk grid blocks live in cells.
// For particle contact there are no MPM faces/edges. A VT sample
// contributes a single four-node grid stencil. Two grid indices in
// one row differ by at most one cell along each axis. Reserve 27 bits
// for that neighbourhood, followed by the FEM and rigid columns.
D unsigned *support_row(Args a, int i) {
  if (!a.packed)
    return a.bits + size_t(i) * a.words;
  int g = a.layout[0];
  return i < g ? a.bits + size_t(i) * a.packed
               : a.bits + size_t(a.cap) * a.packed + size_t(i - g) * a.words;
}
D int word_count(Args a, int row) {
  return (a.packed && row < a.layout[0]) ? a.packed : (a.layout[2] + 31) / 32;
}
D int local_offset(int k, int n) {
  return ((k / 9 - 1) * n + (k / 3 % 3 - 1)) * n + (k % 3 - 1);
}
D int local_code(int diff, int n) {
  // For a one-cell stencil the yz remainder has magnitude <= n+1
  // and the z remainder <= 1. The bands are disjoint for n >= 8.
  int x = (diff > n + 1) - (diff < -n - 1);
  diff -= x * n * n;
  int y = (diff > 1) - (diff < -1);
  int z = diff - y * n;
  if (abs(z) > 1)
    return -1;
  return 13 + 9 * x + 3 * y + z;
}
D void mark_column(Args a, int row, int col) {
  if (row < 0 || col < 0)
    return;
  if (row >= a.layout[2] || col >= a.layout[2]) {
    atomicOr(a.status, 2048);
    return;
  }
  if (a.packed && row < a.layout[0]) {
    col = col < a.layout[0] ? local_code(a.ids[col] - a.ids[row], a.n)
                            : 27 + col - a.layout[0];
    if (col < 0) {
      atomicOr(a.status, 2048);
      return;
    }
  }
  atomicOr(support_row(a, row) + (col >> 5), 1u << (col & 31));
}
__global__ void reset_support(Args a) {
  int n = a.layout[2], i = tid();
  // count_support overwrites [1,n]. Keep the prefix scan independent
  // of inactive rows when the active grid shrinks between frames.
  if (!i)
    a.degrees[0] = 0;
  for (int k = n + 1 + i; k <= a.total; k += gridDim.x * blockDim.x)
    a.degrees[k] = 0;
  for (int row = i / 32; row < n; row += blockDim.x * gridDim.x / 32) {
    unsigned *bits = support_row(a, row);
    int words = word_count(a, row);
    for (int j = threadIdx.x % 32; j < words; j += 32)
      bits[j] = 0;
  }
}
__global__ void mark_support(Args a) {
  int lane = threadIdx.x % 32;
  int step = gridDim.x * blockDim.x;
  int g = a.layout[0], soft = a.layout[1], end = a.layout[2];
  int first = a.cap + a.embedded, rigid = first + soft - g;
  // Only active planes generate off-diagonal embedded rows. FEM plane
  // responses are diagonal and rigid ones are in the rigid partials.
  if (a.planes)
    for (int p = tid(); p < a.embedded; p += step) {
      bool live = false;
      for (int j = 0; j < a.planes; j++)
        live |= a.active[j * a.plane_pitch + a.cap + p] != 0;
      if (live) {
        int *v = a.mapped + 4 * p;
        LOOP(int k = 0; k < 4; k++)
        LOOP(int m = 0; m < 4; m++) if (k != m) mark_column(a, v[k], v[m]);
      }
    }
  // Material connectivity uses geometry ids. Compact only the grid
  // prefix; the original element, vertex and rigid orders stay intact.
  for (int row = g + tid() / 32; row < end; row += step / 32) {
    if (row < soft) {
      int v = first + (row - g);
      for (int k = a.fem_rows[v] + lane; k < a.fem_rows[v + 1]; k += 32)
        mark_column(a, row, g + a.fem_cols[k] - first);
    } else {
      for (int c = soft + lane; c < end; c += 32)
        mark_column(a, row, c);
    }
  }
  // Exactly the same slots and corner mapping as contact assembly.
  // Include repeated and zero-weight endpoints before merging as J^T H J.
  int count = min(a.control[1], a.contact_cap);
  for (int j = tid() / 32; j < count; j += step / 32) {
    int slot = a.slots[j];
    if (slot < 0)
      continue;
    int v = __float_as_int(a.inputs[slot * a.stride + (lane % 16) / 4]);
    int part = lane % 4, id = -1;
    if (v >= rigid) {
      if (part < 2)
        id = soft + 2 * a.ints[a.ints[a.owners] + v] + part;
    } else if (v >= first) {
      if (!part)
        id = g + (v - first);
    } else if (v >= a.cap) {
      id = a.mapped[4 * (v - a.cap) + part];
    }
    LOOP(int k = 0; k < 8; k++) {
      int col = __shfl_sync(0xffffffff, id, 8 * (lane / 16) + k);
      if (id != col && (id < soft || col < soft))
        mark_column(a, id, col);
    }
  }
}
__global__ void count_support(Args a) {
  int n = a.layout[2], lane = threadIdx.x % 32;
  for (int row = tid() / 32; row < n; row += gridDim.x * blockDim.x / 32) {
    unsigned *bits = support_row(a, row);
    int words = word_count(a, row);
    int diag = (a.packed && row < a.layout[0]) ? 13 : row;
    int total = 0;
    for (int j = lane; j < words; j += 32) {
      unsigned mask = bits[j];
      if ((diag >> 5) == j) {
        mask |= 1u << (diag & 31);
        bits[j] = mask;
      }
      total += __popc(mask);
    }
    LOOP(int d = 16; d > 0; d >>= 1)
    total += __shfl_down_sync(0xffffffff, total, d);
    if (!lane)
      a.degrees[row + 1] = total;
  }
}
// Expand only the set bits in sorted physical order. Both the
// transpose mapper and the AOT force kernels use binary search.
__global__ void compact_columns(Args a) {
  int n = a.layout[2], grid = a.layout[0], lane = threadIdx.x % 32;
  if (a.scan[n] > a.entries) {
    if (!tid()) {
      atomicOr(a.diagnostic, 1);
      atomicOr(a.status, 1024);
    }
    return;
  }
  for (int row = tid() / 32; row < n; row += gridDim.x * blockDim.x / 32) {
    int start = a.scan[row], end = a.scan[row + 1];
    if (!lane) {
      a.rows[4 * row] = start;
      a.rows[4 * row + 1] = end;
      a.rows[4 * row + 2] = end - start;
      a.rows[4 * row + 3] = 0;
    }
    unsigned *bits = support_row(a, row);
    int at = start;
    if (a.packed && row < grid) {
      for (int j = 0; j < a.packed; j++) {
        unsigned mask = bits[j];
        if (mask & (1u << lane)) {
          int k = 32 * j + lane;
          int col =
              k < 27 ? a.map[a.ids[row] + local_offset(k, a.n)] : grid + k - 27;
          int id = at + __popc(mask & ((1u << lane) - 1));
          if (col < 0 || col >= n)
            atomicOr(a.status, 2048);
          else
            a.meta[id] = make_int2(col, 36 * id);
        }
        at += __popc(mask);
      }
    } else {
      int words = (n + 31) / 32;
      for (int j = 0; j < words; j += 32) {
        unsigned mask = j + lane < words ? bits[j + lane] : 0;
        int count = __popc(mask), sum = count;
        LOOP(int k = 1; k < 32; k *= 2) {
          int u = __shfl_up_sync(0xffffffff, sum, k);
          if (lane >= k)
            sum += u;
        }
        int id = at + sum - count;
        at += __shfl_sync(0xffffffff, sum, 31);
        while (mask) {
          int col = (j + lane) * 32 + __ffs(mask) - 1;
          a.meta[id] = make_int2(col, 36 * id);
          mask &= mask - 1;
          id++;
        }
      }
    }
  }
}
D bool free_row(Args a, int i) { return a.ints[a.ints[a.flags] + i] & 1; }
D float mass(Args a, int i) {
  return a.scalars[a.ints[a.mass] + i] / (a.dt * a.dt);
}
__global__ void topology(Args a) {
  int i = tid();
  if (i >= a.layout[0])
    return;
  int id = a.ids[i], n = a.n, m = n - 1, x = id / (n * n) % n, y = id / n % n,
      z = id % n;
  int field = id / (n * n * n);
  Cell cell = {-1};
  if (x < m && y < m && z < m) {
    int c = ((field * m + x) * m + y) * m + z;
    if (a.centers[c * 23 + 1] > 0) {
      cell.id = c;
      LOOP(int k = 0; k < 8; k++) {
        cell.v[k] = a.map[id + (k / 4 * n + (k / 2 % 2)) * n + k % 2];
        if (cell.v[k] < 0) {
          cell.id = -1;
          atomicOr(a.status, 512);
        }
      }
    }
  }
  a.cells[i] = cell;
  // Plane embeddings only couple neighbours. Store the sorted upper
  // triangle directly for the existing contact assembler.
  if (a.grid_only && a.sparse) {
    int start = 14 * i, end = start;
    for (int k = 13; k < 27; k++) {
      int u = x + k / 9 - 1, v = y + k / 3 % 3 - 1, w = z + k % 3 - 1;
      if (u < n && v >= 0 && v < n && w >= 0 && w < n) {
        int col = a.map[((field * n + u) * n + v) * n + w];
        if (col >= 0) {
          a.meta[end] = make_int2(col, 36 * end);
          end++;
        }
      }
    }
    a.rows[4 * i] = start;
    a.rows[4 * i + 1] = end;
  }
}
__global__ void inertia(Args a) {
  int i = tid();
  if (i >= a.layout[0])
    return;
  float m = mass(a, i);
  LOOP(int j = 0; j < 3; j++) {
    a.rhs[i][j] = m * (a.scalars[a.ints[a.inertia] + 3 * i + j] - a.pos[i][j]);
    LOOP(int k = 0; k < 3; k++) a.inv[18 * i + 6 * j + 3 + k] = j == k ? m : 0;
  }
}

// With the particle history held fixed during a solve, F_new = L * F_p.
// The weighted SNH energy needs only sum(V B), sum(V J) and sum(V J^2).
// Store the FEM-style PSD Gauss-Newton tangent as two 3x3 factors.
D StableFactors stable_response(Mat L, const float *center, float mu,
                                float lambda, Mat &P) {
  Mat B = {}, C = cof(L);
  float J = dot(L[0], C[0]), bulk = mu + lambda;
  LOOP(int i = 0; i < 3; i++)
  LOOP(int j = 0; j < 3; j++)
  B[i][j] = mu * center[14 + 3 * min(i, j) + max(i, j)];
  float k = bulk * center[20];
  float pressure = k * J - (bulk + mu) * center[17];
  P = mul(L, B);
  LOOP(int i = 0; i < 3; i++) LOOP(int j = 0; j < 3; j++) {
    P[i][j] += pressure * C[i][j];
    C[i][j] *= sqrtf(k);
  }
  return {B, C};
}
D float inner(Mat x, Mat y) {
  return dot(x[0], y[0]) + dot(x[1], y[1]) + dot(x[2], y[2]);
}
D Mat stable_product(StableFactors t, Mat d) {
  Mat out = mul(d, t.shear);
  float dv = inner(t.volume, d);
  LOOP(int i = 0; i < 3; i++)
  LOOP(int j = 0; j < 3; j++) out[i][j] += dv * t.volume[i][j];
  return out;
}
__global__ void stable_tangent(Args a) {
  int i = tid();
  if (i >= a.layout[0])
    return;
  Cell cell = a.cells[i];
  if (cell.id < 0)
    return;
  float scale = .25f / a.h;
  Mat P;
  StableFactors t =
      stable_response(paired_gradient(cell, a.pos, scale),
                      a.centers + 23 * cell.id, a.param[0], a.param[1], P);
  if (!isfinite(inner(P, P))) {
    atomicOr(a.status, 64);
    return;
  }
  LOOP(int j = 0; j < 3; j++) LOOP(int k = 0; k < 3; k++) {
    t.shear[j][k] *= scale * scale;
    t.volume[j][k] *= scale;
  }
  a.tangent[i] = t;
  // Opposite corners share a diagonal and have opposite internal forces.
  LOOP(int h = 0; h < 4; h++) {
    Vec w = sign(h), f = mul(P, w), u = mul(t.volume, w);
    float b = dot(w, mul(t.shear, w));
    int left = cell.v[h], right = cell.v[7 - h];
    LOOP(int j = 0; j < 3; j++) {
      atomicAdd(&a.rhs[left][j], -scale * f[j]);
      atomicAdd(&a.rhs[right][j], scale * f[j]);
      LOOP(int k = 0; k < 3; k++) {
        float v = u[j] * u[k] + (j == k ? b : 0);
        atomicAdd(a.inv + 18 * left + 6 * j + 3 + k, v);
        atomicAdd(a.inv + 18 * right + 6 * j + 3 + k, v);
      }
    }
  }
}
D Vec cross3(Vec a, Vec b) {
  return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
           a[0] * b[1] - a[1] * b[0]}};
}
D Vec scaled(Vec a, float f) {
  LOOP(int k = 0; k < 3; k++) a[k] *= f;
  return a;
}
// At commit a negative F_p would remain reflected under subsequent
// small multiplicative increments. Restore the least stretched axis in
// a proper SVD frame. Preserve the two other stretches and the old Jp.
__device__ __noinline__ Mat recover(Mat F, float mu, float K) {
  Mat V = jacobi(F), u = transpose(F);
  Vec s = {
      {sqrtf(dot(u[0], u[0])), sqrtf(dot(u[1], u[1])), sqrtf(dot(u[2], u[2]))}};
  int i = s[1] > s[0] ? 1 : 0;
  if (s[2] > s[i])
    i = 2;
  int j = (i + 1) % 3, k = (i + 2) % 3;
  if (s[i] < 1e-4f) {
    Mat out = {};
    LOOP(int d = 0; d < 3; d++) out[d][d] = 1.f;
    return out;
  }
  u[i] = scaled(u[i], 1 / s[i]);
  if (s[j] < s[k]) {
    int tmp = j;
    j = k;
    k = tmp;
  }
  float parity = j == (i + 1) % 3 ? 1.f : -1.f;
  Vec normal = cross3(u[i], u[j]);
  if (dot(normal, normal) < 1e-14f) {
    s[j] = 1.f; // Rank one has no unique missing frame.
    Vec axis = {{1, 0, 0}};
    if (fabsf(u[i][0]) > .8f)
      axis = {{0, 1, 0}};
    normal = cross3(u[i], axis);
  }
  u[k] = scaled(normal, parity * rsqrtf(dot(normal, normal)));
  u[j] = scaled(cross3(u[k], u[i]), parity);
  // Minimize psi along the missing signed stretch. Its second
  // derivative is mu + K * area^2, even at zero determinant.
  // Avoid re-entering the repair branch when only one axis survived.
  if (s[i] * s[j] < 1e-4f)
    s[j] = 1.f;
  float area = s[i] * s[j];
  s[k] = (K + mu) * area / (mu + K * area * area);
  LOOP(int d = 0; d < 3; d++) u[d] = scaled(u[d], s[d]);
  return mul(transpose(u), transpose(V));
}
D float yield_function(Vec squared, float pressure, float mu, float alpha) {
  float avg = (squared[0] + squared[1] + squared[2]) / 3;
  LOOP(int j = 0; j < 3; j++) squared[j] -= avg;
  return mu * sqrtf(dot(squared, squared)) + 3 * alpha * (mu * avg + pressure);
}
D Vec exponent(Vec d, float m, float a) {
  Vec r;
  LOOP(int i = 0; i < 3; i++) r[i] = expf(2 * (m + a * d[i]));
  return r;
}
template <bool prepare>
__global__ void stable_return(int n, Mat *history, float *param, float *plastic,
                              int *status, int *skip, float limit,
                              float tension, float *accum, float slope, float H,
                              float tensile, float dilation, float cap) {
  int p = tid();
  if (p >= n)
    return;
  if constexpr (prepare)
    skip[p] = 0;
  Mat F = history[p];
  float J = dot(F[0], cof(F)[0]);
  if (!isfinite(inner(F, F)) || !(fabsf(J) < 1e10f)) {
    atomicOr(status, 4);
    return;
  }
  if (J <= 1e-8f) {
    if constexpr (prepare)
      skip[p] = 1;
    Mat repaired = recover(F, param[0], param[0] + param[1]);
    if (!(dot(repaired[0], cof(repaired)[0]) > 1e-8f &&
          isfinite(inner(repaired, repaired))))
      atomicOr(status, 4);
    else
      history[p] = repaired;
    return;
  }
  if (prepare || !plastic || skip[p])
    return;
  if (limit != 0) {
    // Right Jacobi rotations leave the scaled left singular vectors in F.
    Mat V = jacobi(F), u = transpose(F);
    Vec stretch, dev;
    float mean = logf(J) / 3, volume = 1.f;
    LOOP(int i = 0; i < 3; i++) {
      stretch[i] = sqrtf(dot(u[i], u[i]));
      dev[i] = logf(stretch[i]) - mean;
    }
    float drift = (dev[0] + dev[1] + dev[2]) / 3;
    LOOP(int i = 0; i < 3; i++) dev[i] -= drift;
    float norm = sqrtf(dot(dev, dev));
    float increment = 0.f;
    if (limit < 0) {
      // Radial return in Hencky strain space. The confinement term
      // uses the compressive volumetric log strain, positive in compression.
      float yield = -limit + slope * fmaxf(0, -3 * mean) + H * accum[p];
      increment = fmaxf(0, (norm - yield) / (1 + H));
      if (!increment && !tensile)
        return;
    }
    bool changed = false;
    LOOP(int i = 0; i < 3; i++) {
      float s = limit > 0 ? fminf(1 + tension, fmaxf(1 - limit, stretch[i]))
                          : (increment > 0
                                 ? expf(mean + dev[i] * (1 - increment / norm))
                                 : stretch[i]);
      if (limit < 0 && tensile)
        s = fminf(s, expf(tensile));
      changed |= s != stretch[i];
      u[i] = scaled(u[i], s / stretch[i]);
      volume *= s;
    }
    if (!changed)
      return;
    Mat out = mul(transpose(u), transpose(V));
    float jp = (limit > 0 || tensile) ? plastic[p] * J / volume : plastic[p];
    if (!(jp > 0 && isfinite(jp) && dot(out[0], cof(out)[0]) > 0 &&
          isfinite(inner(out, out)))) {
      atomicOr(status, 4);
      return;
    }
    history[p] = out;
    accum[p] += increment;
    plastic[p] = jp;
    return;
  }
  float mu = param[0], K = param[1] + mu, pressure = J * (K * (J - 1) - mu),
        alpha = param[2];
  Mat B = mul(F, transpose(F));
  float avg = (B[0][0] + B[1][1] + B[2][2]) / 3;
  LOOP(int i = 0; i < 3; i++) B[i][i] -= avg;
  // Skip the SVD and the entire bisection for elastic compression.
  if (J < 1 && (!cap || J >= 1 - cap) &&
      mu * sqrtf(inner(B, B)) + 3 * alpha * (mu * avg + pressure) <= 0)
    return;
  Mat V = jacobi(F), u = transpose(F);
  Vec s, d;
  float m = logf(J) / 3;
  LOOP(int i = 0; i < 3; i++) {
    s[i] = sqrtf(dot(u[i], u[i]));
    d[i] = logf(s[i]) - m;
  }
  // At extreme compression stable NH can have tensile hydrostatic
  // stress even for an isotropic state. Use the stress-free apex there.
  float trial_m = m;
  if (cap && J < 1 - cap) {
    m = logf(1 - cap) / 3;
    pressure = (1 - cap) * (-K * cap - mu);
  }
  bool apex = J >= 1 || mu * expf(2 * m) + pressure >= 0;
  float lo = 0, hi = 1;
  if (!apex) {
    float drift = (d[0] + d[1] + d[2]) / 3;
    LOOP(int i = 0; i < 3; i++) d[i] -= drift;
#pragma unroll 1
    for (int iter = 0; iter < 24; iter++) {
      float a = .5f * (lo + hi);
      float cm = m - dilation * (1 - a) * sqrtf(dot(d, d)) / 3;
      float cj = expf(3 * cm);
      if (cap && cj < 1 - cap) {
        cj = 1 - cap;
        cm = logf(cj) / 3;
      }
      float cp = dilation ? cj * (K * (cj - 1) - mu) : pressure;
      if (yield_function(exponent(d, cm, a), cp, mu, alpha) <= 0)
        lo = a;
      else
        hi = a;
    }
  }
  float shear = (apex ? 1.f : 1 - lo) * sqrtf(dot(d, d));
  if (!apex && dilation > 0)
    m -= dilation * shear / 3;
  if (cap)
    m = fmaxf(m, logf(1 - cap) / 3);
  LOOP(int i = 0; i < 3; i++)
  u[i] = scaled(u[i], (apex ? 1.f : expf(m + lo * d[i])) / s[i]);
  Mat out = mul(transpose(u), transpose(V));
  float jp = apex ? plastic[p] * J : plastic[p] * expf(3 * (trial_m - m));
  if (!(jp > 0 && isfinite(jp) && dot(out[0], cof(out)[0]) > 0 &&
        isfinite(inner(out, out)))) {
    atomicOr(status, 4);
    return;
  }
  history[p] = out;
  plastic[p] = jp;
  accum[p] += shear;
}

__global__ void publish(Args a) {
  int i = tid();
  if (i >= a.layout[0])
    return;
  bool free = free_row(a, i);
  LOOP(int j = 0; j < 3; j++) {
    float h = a.inv[18 * i + 7 * j + 3];
    if (free && (!(h > 0) || !isfinite(h)))
      atomicOr(a.diagnostic, 1);
    a.bulk[i][j] = free ? h : 0;
    if (!free)
      a.rhs[i][j] = 0;
  }
}
__global__ void clear_contacts(Args a) {
  if (*a.diagnostic || *a.status)
    return;
  for (int row = tid() / 32; row < a.layout[0];
       row += gridDim.x * blockDim.x / 32)
    for (int k = 9 * a.rows[4 * row] + (threadIdx.x % 32);
         k < 9 * a.rows[4 * row + 1]; k += 32)
      a.coeff[k] = 0;
}

D bool Args::free_soft(int i) {
  int vertex = i < layout[0] ? i : cap + embedded + i - layout[0];
  return free_row(*this, vertex);
}

D void add(Vec *out, Vec v) {
  LOOP(int k = 0; k < 3; k++) atomicAdd(&out->x[k], v[k]);
}
D float apply_cell(Args a, int i) {
  Cell cell = a.cells[i];
  if (cell.id < 0)
    return 0;
  Mat d = paired_gradient(cell, a.p, 1.f);
  Mat out = stable_product(a.tangent[i], d);
  LOOP(int k = 0; k < 4; k++) {
    Vec f = mul(out, sign(k));
    add(a.ap + cell.v[k], f);
    add(a.ap + cell.v[7 - k], scaled(f, -1.f));
  }
  return inner(d, out);
}
D float plane_row(Args a, int i, Vec p, Vec &y) {
  int start = a.rows[4 * i], end = a.rows[4 * i + 1];
  float extra = 0;
  // Plane stiffness is PSD. A zero diagonal implies an empty contact row.
  float *v = a.coeff + 9 * start;
  if (v[0] == 0 && v[4] == 0 && v[8] == 0)
    return 0;
  for (int k = start; k < end; k++) {
    int2 m = a.meta[k];
    Mat b = *reinterpret_cast<const Mat *>(a.coeff + (m.y >> 2));
    if (m.y & 1)
      b = transpose(b);
    Vec q = mul(b, a.p[m.x]);
    LOOP(int j = 0; j < 3; j++) y[j] += q[j];
    if (i != m.x) {
      add(a.ap + m.x, mul(transpose(b), p));
      extra += dot(p, q);
    }
  }
  return extra;
}

// One warp per VT/EE response. Four vertices each lift to four grid
// weights. Merge duplicates before squaring for the block preconditioner.
template <bool assemble> D float surface_contacts(Args a) {
  int lane = threadIdx.x % 32;
  float energy = 0;
  int end = min(a.control[1], a.contact_cap);
  for (int item = tid() / 32; item < end; item += gridDim.x * blockDim.x / 32) {
    int slot = a.slots[item];
    if (slot < 0)
      continue;
    const float *in = a.inputs + slot * a.stride;
    int v = __float_as_int(in[lane / 4 % 4]) - a.cap;
    int row = -1;
    float w = 0;
    if (lane < 16 && v >= 0 && v < a.surface) {
      row = a.mapped[4 * v + lane % 4];
      w = in[4 + lane / 4] * a.weights[4 * v + lane % 4];
    }
    Mat H;
    LOOP(int j = 0; j < 3; j++) LOOP(int k = 0; k < 3; k++) {
      int l = min(j, k);
      H[j][k] = in[11 + 2 * l - l * (l - 1) / 2 + max(j, k)];
    }
    if (assemble) {
      float sum = 0;
      bool first = row >= 0;
      LOOP(int j = 0; j < 16; j++) {
        int peer = __shfl_sync(0xffffffff, row, j);
        float other = __shfl_sync(0xffffffff, w, j);
        if (row == peer) {
          sum += other;
          if (j < lane)
            first = false;
        }
      }
      if (first) {
        LOOP(int j = 0; j < 3; j++) {
          atomicAdd(&a.rhs[row][j], sum * in[8 + j]);
          LOOP(int k = 0; k < 3; k++)
          atomicAdd(a.inv + 18 * row + 6 * j + 3 + k, sum * sum * H[j][k]);
        }
      }
    } else {
      Vec v = {};
      LOOP(int j = 0; j < 3; j++) {
        float value = row >= 0 ? w * a.p[row][j] : 0;
        LOOP(int dist = 8; dist > 0; dist /= 2)
        value += __shfl_xor_sync(0xffffffff, value, dist);
        v[j] = value;
      }
      Vec y = mul(H, v);
      if (lane == 0)
        energy += dot(v, y);
      if (row >= 0)
        LOOP(int j = 0; j < 3; j++) atomicAdd(&a.ap[row][j], w * y[j]);
    }
  }
  return energy;
}
__global__ void assemble_surface(Args a) { surface_contacts<true>(a); }
// Accumulate p^T A p in the same pass as Ap. No global material BSR.
// The two endpoints use different velocity fields. Their four-node
// stencils are disjoint, so J^T H J has diagonal blocks w^2 H.
// Only the geometric eigenvalues in compression need PSD projection.
template <bool assemble> __global__ void ligament(Args a, int iter) {
  int e = tid();
  float energy = 0;
  if (e < *a.live_bonds && !*a.status && !*a.diagnostic) {
    int2 ends = a.ends[e];
    float2 law = a.law[e];
    Vec n = {}, value = {};
    float transverse = 0;
    if (assemble) {
      Vec d;
      LOOP(int b = 0; b < 3; b++)
      d[b] = a.pos[a.cap + ends.x][b] - a.pos[a.cap + ends.y][b];
      float len = sqrtf(dot(d, d));
      if (!(len > 0) || !isfinite(len)) {
        atomicOr(a.status, 1024);
        return;
      }
      n = scaled(d, 1.f / len);
      transverse = law.y * fmaxf(0, 1.f - law.x / len);
      value = scaled(n, law.y * (law.x - len));
      a.axis[e] = make_float4(n[0], n[1], n[2], transverse);
    } else {
      float4 t = a.axis[e];
      n = {{t.x, t.y, t.z}};
      transverse = t.w;
      Vec u = {};
      LOOP(int j = 0; j < 8; j++) {
        int at = 4 * (j < 4 ? ends.x : ends.y) + (j % 4), row = a.mapped[at];
        if (row < 0)
          continue;
        float w = (j < 4 ? 1.f : -1.f) * a.weights[at];
        LOOP(int b = 0; b < 3; b++) u[b] += w * a.p[row][b];
      }
      float axial = (law.y - transverse) * dot(n, u);
      LOOP(int b = 0; b < 3; b++) value[b] = transverse * u[b] + axial * n[b];
      energy = dot(u, value);
    }
    LOOP(int j = 0; j < 8; j++) {
      int at = 4 * (j < 4 ? ends.x : ends.y) + (j % 4), row = a.mapped[at];
      if (row < 0)
        continue;
      float w = (j < 4 ? 1.f : -1.f) * a.weights[at];
      add((assemble ? a.rhs : a.ap) + row, scaled(value, w));
      if (assemble) {
        LOOP(int b = 0; b < 3; b++) LOOP(int c = 0; c < 3; c++) {
          float h =
              (law.y - transverse) * n[b] * n[c] + (b == c ? transverse : 0.f);
          atomicAdd(a.inv + 18 * row + 6 * b + 3 + c, w * w * h);
        }
      }
    }
  }
  if (!assemble)
    reduce(energy, a.sum + 2 * iter + 1);
}

__global__ void product(Args a, int iter) {
  int i = tid();
  // Allocated grid capacity can be much larger than the active rows.
  // Keep complete warps for the surface-contact strided loop.
  if ((i & ~31) >= a.layout[2] && (!a.surface || i / 32 >= a.control[1]))
    return;
  float energy = 0;
  if (i < a.layout[2] && !*a.diagnostic && !*a.status) {
    Vec p = a.p[i], y = {};
    if (i < a.layout[0]) {
      energy = apply_cell(a, i);
      float m = mass(a, i);
      LOOP(int k = 0; k < 3; k++) y[k] = m * p[k];
    }
    if (a.sparse)
      energy += plane_row(a, i, p, y);
    add(a.ap + i, y);
    energy += dot(p, y);
  }
  if (a.surface)
    energy += surface_contacts<false>(a);
  reduce(energy, a.sum + 2 * iter + 1);
}
// The mixed operator stores both halves of each contact/FEM row. Rigid
// rows can couple to hundreds of grid nodes. Give each row its own warp
// so their length does not serialize an entire warp of grid cells.
__global__ void mixed_product(Args a, int iter) {
  int lane = threadIdx.x % 32, warp = tid() / 32;
  int grid = a.layout[0], rows = a.layout[2];
  int material = (grid + 31) / 32;
  if (warp >= material + rows || *a.diagnostic || *a.status)
    return;
  int stride = gridDim.x * (blockDim.x / 32);
  float energy = 0;
  for (int work = warp; work < material + rows; work += stride) {
    if (work < material) {
      int i = 32 * work + lane;
      if (i < grid) {
        energy += apply_cell(a, i);
        Vec p = a.p[i], y = scaled(p, mass(a, i));
        add(a.ap + i, y);
        energy += dot(p, y);
      }
    } else {
      int i = work - material;
      Vec y = pcg::bsr_row(a, i, lane);
      if (!lane) {
        if (i < grid)
          add(a.ap + i, y);
        else
          a.ap[i] = y;
        energy += dot(a.p[i], y);
      }
    }
  }
  reduce(energy, a.sum + 2 * iter + 1);
}
void Args::multiply(int iter, int blocks, cudaStream_t stream) {
  if (!grid_only) {
    mixed_product<<<product_grid, threads, 0, stream>>>(*this, iter);
  } else {
    product<<<blocks, threads, 0, stream>>>(*this, iter);
  }
  if (bonds)
    ligament<false>
        <<<(bonds + threads - 1) / threads, threads, 0, stream>>>(*this, iter);
}

__global__ void load(Args a) {
  int i = tid();
  if (i >= a.layout[0])
    return;
  Cell cell = a.cells[i];
  if (cell.id < 0)
    return;
  Vec mean = {};
  Mat grad = {};
  LOOP(int k = 0; k < 8; k++) {
    Vec v = a.grid_v[a.ids[cell.v[k]]], g = sign(k);
    LOOP(int j = 0; j < 3; j++) {
      mean[j] += v[j] * .125f;
      LOOP(int b = 0; b < 3; b++) grad[j][b] += v[j] * g[b] * (.25f / a.h);
    }
  }
  float *out = a.loaded + cell.id * 14;
  LOOP(int j = 0; j < 3; j++) {
    out[j] = mean[j];
    LOOP(int k = 0; k < 3; k++) out[3 + 3 * j + k] = grad[j][k];
  }
}
} // namespace
static_assert(sizeof(Cell) == 9 * sizeof(int));
static_assert(sizeof(StableFactors) == 18 * sizeof(float));
extern "C" int mpm_grid_args_size() { return sizeof(Args); }
extern "C" int mpm_grid(const void *args, int stage, int inner,
                        cudaStream_t stream) {
  Args a = *static_cast<const Args *>(args);
  int blocks = (a.cap + threads - 1) / threads;
  switch (stage) {
  case 0:
    topology<<<blocks, threads, 0, stream>>>(a);
    break;
  case 1:
    inertia<<<blocks, threads, 0, stream>>>(a);
    stable_tangent<<<blocks, threads, 0, stream>>>(a);
    if (a.bonds)
      ligament<true>
          <<<(a.bonds + threads - 1) / threads, threads, 0, stream>>>(a, 0);
    publish<<<blocks, threads, 0, stream>>>(a);
    break;
  case 2:
    if (a.surface)
      assemble_surface<<<a.response_grid, threads, 0, stream>>>(a);
    if (a.sparse)
      clear_contacts<<<a.support_grid, threads, 0, stream>>>(a);
    break;
  case 3:
    return pcg::solve<threads>(a, inner, stream);
  case 5:
    load<<<blocks, threads, 0, stream>>>(a);
    break;
  case 8:
    compact_columns<<<a.support_grid, threads, 0, stream>>>(a);
    break;
  case 6: {
    int groups = a.support_grid;
    reset_support<<<groups, threads, 0, stream>>>(a);
    mark_support<<<a.contact_grid, threads, 0, stream>>>(a);
    count_support<<<groups, threads, 0, stream>>>(a);
    break;
  }
  default:
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" int mpm_stable_return_v3(int n, void *F, float *params,
                                    float *plastic, int *status, int *skip,
                                    float limit, float tension, float *accum,
                                    float slope, float H, float tensile,
                                    float dilation, float cap, int prepare,
                                    cudaStream_t stream) {
  if (prepare)
    stable_return<true><<<(n + 127) / 128, 128, 0, stream>>>(
        n, static_cast<Mat *>(F), params, plastic, status, skip, limit, tension,
        accum, slope, H, tensile, dilation, cap);
  else
    stable_return<false><<<(n + 127) / 128, 128, 0, stream>>>(
        n, static_cast<Mat *>(F), params, plastic, status, skip, limit, tension,
        accum, slope, H, tensile, dilation, cap);
  return cudaGetLastError();
}

#include "mpm_dat.cuh"
