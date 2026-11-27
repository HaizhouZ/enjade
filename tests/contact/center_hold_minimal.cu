#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

// Fixed-base Franka research fixture. Matrix and RHS come from live assembly.
constexpr int nb = 10, nj = 9, rb = 12 * nb;
struct Data {
  int ns, iw;
  const int *tree, *kinds, *rows, *meta;
  const float *axis, *pivot, *pose, *basis, *a, *inv, *rhs;
  float *solution, *residual, *soft, *direction;
  double *J, *phys, *AJ, *K, *vec, *full, *small, *abd_mass;
  int *diag;
};
enum Vec { B, H, AH, X, R, Z, P, AP };
__device__ double *v(Data d, int slot) { return d.vec + slot * (d.ns + nj); }
__device__ double *full(Data d, int slot) {
  return d.full + slot * (d.ns + rb);
}
__device__ void failure(Data d) { atomicAdd(d.diag, 1); }
__device__ double coeff(Data d, int ref, int i, int j) {
  int low = min(i, j), high = max(i, j);
  int k = ref & 2 ? low * 3 - low * (low + 1) / 2 + high
                  : (ref & 1 ? j * 3 + i : i * 3 + j);
  return d.a[(ref >> 2) + k];
}
// Gauss-Jordan with partial pivoting, shared coefficient matrix plus many RHS.
__device__ bool eliminate(double *mat, int n, int nr) {
  int stride = n + nr;
  for (int k = 0; k < n; k++) {
    int best = k;
    for (int i = k + 1; i < n; i++)
      if (fabs(mat[i * stride + k]) > fabs(mat[best * stride + k]))
        best = i;
    if (!(fabs(mat[best * stride + k]) > 1.e-22))
      return false;
    for (int j = 0; j < stride; j++) {
      double a = mat[k * stride + j];
      mat[k * stride + j] = mat[best * stride + j];
      mat[best * stride + j] = a;
    }
    double pivot = mat[k * stride + k];
    for (int j = k; j < stride; j++)
      mat[k * stride + j] /= pivot;
    for (int i = 0; i < n; i++)
      if (i != k) {
        double a = mat[i * stride + k];
        for (int j = k; j < stride; j++)
          mat[i * stride + j] -= a * mat[k * stride + j];
      }
  }
  return true;
}
// Parallel columns and rows of one small elimination. Snapshot the column
// before overwriting it; pivot selection and each entry update stay ordered.
template <int n, int rhs>
__device__ void eliminate_block(double (&mat)[n * (n + rhs)], Data d) {
  constexpr int stride = n + rhs;
  __shared__ double factors[n], pivot;
  __shared__ int best;
  int lane = threadIdx.x;
  for (int k = 0; k < n; ++k) {
    if (lane == 0) {
      best = k;
      for (int i = k + 1; i < n; ++i)
        if (fabs(mat[i * stride + k]) > fabs(mat[best * stride + k]))
          best = i;
      pivot = mat[best * stride + k];
      if (!(fabs(pivot) > 1.e-22))
        failure(d);
    }
    __syncthreads();
    if (!(fabs(pivot) > 1.e-22))
      return;
    if (lane < stride) {
      double x = mat[k * stride + lane];
      mat[k * stride + lane] = mat[best * stride + lane];
      mat[best * stride + lane] = x;
    }
    __syncthreads();
    if (lane < n && lane != k)
      factors[lane] = mat[lane * stride + k];
    if (lane >= k && lane < stride)
      mat[k * stride + lane] /= pivot;
    __syncthreads();
    for (int idx = lane; idx < n * stride; idx += blockDim.x) {
      int i = idx / stride, col = idx % stride;
      if (i != k && col >= k)
        mat[idx] -= factors[i] * mat[k * stride + col];
    }
    __syncthreads();
  }
}
template<bool direct> __global__ void jacobian(Data d) {
  int b = blockIdx.x, tid = threadIdx.x;
  __shared__ double mat[12 * (12 + nj)];
  for (int idx = tid; idx < 12 * (12 + nj); idx += blockDim.x) {
    int row = idx / (12 + nj), col = idx % (12 + nj);
    if (col < 12) {
      if (!direct) mat[idx] = d.basis[(12 * b + row) * 12 + col];
      continue;
    }
    int joint = col - 12, e = joint + 1, anc = b;
    while (anc > 0 && anc != e)
      anc = d.tree[3 * anc];
    double val = 0, angular = 0;
    if (anc == e) {
      int parent = d.tree[3 * e];
      double u[3], q[3], norm = 0;
      for (int i = 0; i < 3; ++i) {
        u[i] = 0;
        q[i] = d.pose[parent * 12 + i];
        for (int j = 0; j < 3; ++j) {
          double a = d.pose[parent * 12 + 3 + 3 * j + i];
          u[i] += a * d.axis[joint * 3 + j];
          q[i] += a * d.pivot[joint * 3 + j];
        }
        norm += u[i] * u[i];
      }
      int i = row % 3, j = (i + 1) % 3, k = (i + 2) % 3, g = row / 3;
      if (direct && g == 1 && d.kinds[e] != 2) angular = u[i] / sqrt(norm);
      val = d.kinds[e] == 2
                ? (g == 0 ? u[i] / sqrt(norm) : 0)
                : (u[j] * (d.pose[b * 12 + 3 * g + k] - (g == 0 ? q[k] : 0)) -
                   u[k] * (d.pose[b * 12 + 3 * g + j] - (g == 0 ? q[j] : 0))) /
                      sqrt(norm);
    }
    d.phys[(12 * b + row) * nj + joint] = val;
    // The affine basis contains all three translations and rotations.
    // A joint twist has zero components in its six strain columns.
    if (direct)
      d.J[(12 * b + row) * nj + joint] = row < 3 ? val : angular;
    else
      mat[idx] = val;
  }
  __syncthreads();
  if (direct) return;
  if (b > 0)
    eliminate_block<12, nj>(mat, d);
  __syncthreads();
  if (tid < 12)
    for (int k = 0; k < nj; k++)
      d.J[(12 * b + tid) * nj + k] = mat[tid * (12 + nj) + 12 + k];
}
__global__ void robot_action(Data d) {
  int i = blockIdx.x, e = threadIdx.x;
  int row = d.ns + i, node = row / 3;
  double sum = 0;
  for (int t = d.rows[4 * node]; t < d.rows[4 * node + 1]; t++) {
    int col = d.meta[2 * t] * 3 - d.ns, ref = d.meta[2 * t + 1];
    if (col >= 0)
      for (int j = 0; j < 3; j++)
        sum += coeff(d, ref, row % 3, j) * d.J[(col + j) * nj + e];
  }
  d.AJ[i * nj + e] = sum;
}
__global__ void precompute(Data d) {
  __shared__ double mat[nj * (2 * nj)];
  int entry = threadIdx.x;
  int i = entry / nj, j = entry % nj;
  if (i < nj) {
    double x = 0;
    for (int k = 0; k < rb; ++k)
      x += d.J[k * nj + i] * d.AJ[k * nj + j];
    mat[2 * nj * i + j] = x;
    mat[2 * nj * i + nj + j] = double(i == j);
  }
  __syncthreads();
  eliminate_block<nj, nj>(mat, d);
  if (i < nj)
    d.K[entry] = mat[2 * nj * i + nj + j];
}
__global__ void lift(Data d, int slot) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.ns + rb)
    return;
  double x = 0;
  if (i < d.ns)
    x = v(d, slot)[i];
  else
    for (int j = 0; j < nj; j++)
      x += d.J[(i - d.ns) * nj + j] * v(d, slot)[d.ns + j];
  full(d, 0)[i] = x;
}
__global__ void action(Data d, const double *applied, int slot) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.ns + rb)
    return;
  int n = i / 3;
  double x = 0;
  for (int t = d.rows[4 * n]; t < d.rows[4 * n + 1]; t++)
    for (int j = 0; j < 3; j++)
      x += coeff(d, d.meta[2 * t + 1], i % 3, j) *
           full(d, 0)[3 * d.meta[2 * t] + j];
  if (i < d.ns)
    for (int j = 0; j < 3; j++)
      x += d.inv[i * d.iw + 3 + j] * full(d, 0)[3 * n + j];
  if (i >= d.ns) {
    double correction = 0;
    for (int k = 0; k < nj; ++k)
      correction += applied[(i - d.ns) * nj + k] * v(d, slot)[d.ns + k];
    x += correction;
  }
  full(d, 1)[i] = x;
}
__global__ void restrict_to_joints(Data d, int slot, bool rhs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.ns + nj)
    return;
  if (i < d.ns) {
    v(d, slot)[i] = rhs ? d.rhs[i] : full(d, 1)[i];
    return;
  }
  double x = 0;
  for (int k = 0; k < rb; k++)
    x +=
        d.J[k * nj + i - d.ns] * (rhs ? d.rhs[d.ns + k] : full(d, 1)[d.ns + k]);
  v(d, slot)[i] = x;
}
__global__ void condition(Data d, int from) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.ns + nj)
    return;
  double z = 0;
  if (i < d.ns)
    for (int j = 0; j < 3; j++)
      z += d.inv[i * d.iw + j] * v(d, from)[(i / 3) * 3 + j];
  else
    for (int j = 0; j < nj; j++)
      z += d.K[(i - d.ns) * nj + j] * v(d, from)[d.ns + j];
  v(d, Z)[i] = z;
}
// Each CTA owns one independent RF dot product. The 128 lane sums and
// the binary reduction tree match the scalar launch sequence.
template <int first> __global__ void dots(Data d) {
  constexpr int lhs[] = {H, H, B, R, AH, P, AH};
  constexpr int rhs[] = {AH, B, Z, Z, Z, AP, P};
  // Recurring three-dot group uses output slots 3,4,6 (5 is p.Ap).
  int out = first + blockIdx.x;
  if (first == 3 && blockIdx.x == 2)
    out = 6;
  __shared__ double sums[128];
  int t = threadIdx.x;
  double x = 0;
  for (int i = t; i < d.ns + nj; i += 128)
    x += v(d, lhs[out])[i] * v(d, rhs[out])[i];
  sums[t] = x;
  __syncthreads();
  if (t < 64)
    sums[t] += sums[t + 64];
  __syncthreads();
  if (t < 32) {
    x = sums[t] + sums[t + 32];
    for (int k = 16; k; k /= 2)
      x += __shfl_down_sync(0xffffffff, x, k);
    if (!t)
      d.small[out] = x;
  }
}
// small: h, e.b, b.Mb, rho_new, Ah.z, p.Ap, Ah.p, rho_old, beta, gamma.
__global__ void step(Data d, int phase) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.ns + nj)
    return;
  double *a = d.small;
  if (phase == 0) {
    double seed = a[0] > 0 ? a[1] / a[0] : 0;
    v(d, X)[i] = seed * v(d, H)[i];
    v(d, R)[i] = v(d, B)[i] - seed * v(d, AH)[i];
  } else if (phase == 1) {
    v(d, P)[i] =
        a[7] > 0 ? v(d, Z)[i] + a[8] * v(d, P)[i] - a[9] * v(d, H)[i] : 0;
  } else if (phase == 2) {
    double k = a[5] > 0 ? a[7] / a[5] : 0;
    v(d, X)[i] += k * v(d, P)[i];
    v(d, R)[i] -= k * v(d, AP)[i];
  } else
    v(d, H)[i] = a[7] > 0 ? v(d, P)[i] / sqrt(a[7]) : 0;
}
__global__ void scalar(Data d, bool initial) {
  double *a = d.small, n = a[3] > a[2] * 0x1p-40 ? a[3] : 0;
  if (!isfinite(n) || !isfinite(a[3]) || a[3] < -1.e-16 ||
      (!initial && a[7] > 0 && !(a[5] > 0)))
    failure(d);
  a[8] = (!initial && a[7] > 0 && a[5] > 0) ? n / a[7] : 0;
  a[9] = a[0] > 0 && n > 0 ? (a[4] + (initial ? 0 : a[8] * a[6])) / a[0] : 0;
  a[7] = n;
}
__global__ void publish(Data d) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.ns + rb)
    return;
  double x = full(d, 0)[i], r = d.rhs[i] - full(d, 1)[i];
  d.solution[i] = x;
  d.residual[i] = r;
  if (i < d.ns)
    d.soft[i] = x;
  else {
    int b = (i - d.ns) / 12, k = (i - d.ns) % 12;
    double val = 0;
    for (int j = 0; j < 12; j++)
      val += d.basis[(b * 12 + k) * 12 + j] * full(d, 0)[d.ns + b * 12 + j];
    d.direction[i - d.ns] = val;
  }
}
#include "center_hold_inertia.cuh"
static void prepare_reduced(Data d, GData inertia, cudaStream_t s) {
  jacobian<false><<<nb, 128, 0, s>>>(d);
  robot_action<<<rb, nj, 0, s>>>(d);
  gram_inverse<<<1, 128, 0, s>>>(d);
  project_inertia<<<nj, 128, 0, s>>>(d, inertia);
  left_inverse<<<(rb * nj + 127) / 128, 128, 0, s>>>(d, inertia);
  adjust_robot<<<rb, nj, 0, s>>>(d, inertia);
  precompute<<<1, 128, 0, s>>>(d);
}
extern "C" void generalized_solve(Data d, GData inertia, cudaStream_t s) {
  int g = (d.ns + rb + 127) / 128;
  prepare_reduced(d, inertia, s);
  auto full_action = [&](int from) {
    lift<<<g, 128, 0, s>>>(d, from);
    action<<<g, 128, 0, s>>>(d, inertia.applied, from);
  };
  auto matvec = [&](int from, int to) {
    full_action(from);
    restrict_to_joints<<<g, 128, 0, s>>>(d, to, false);
  };
  restrict_to_joints<<<g, 128, 0, s>>>(d, B, true);
  matvec(H, AH);
  condition<<<g, 128, 0, s>>>(d, B);
  dots<0><<<3, 128, 0, s>>>(d);
  step<<<g, 128, 0, s>>>(d, 0);
  condition<<<g, 128, 0, s>>>(d, R);
  dots<3><<<2, 128, 0, s>>>(d);
  scalar<<<1, 1, 0, s>>>(d, true);
  step<<<g, 128, 0, s>>>(d, 1);
  for (int it = 0; it < 9; it++) {
    matvec(P, AP);
    dots<5><<<1, 128, 0, s>>>(d);
    step<<<g, 128, 0, s>>>(d, 2);
    condition<<<g, 128, 0, s>>>(d, R);
    dots<3><<<3, 128, 0, s>>>(d);
    scalar<<<1, 1, 0, s>>>(d, false);
    step<<<g, 128, 0, s>>>(d, 1);
  }
  step<<<g, 128, 0, s>>>(d, 3);
  full_action(X);
  publish<<<g, 128, 0, s>>>(d);
}

// Soft blocks keep their packed assembly references. Reduced joint blocks
// use a disjoint FP64 tail and a dense nine-coordinate preconditioner.
struct Reduced {
  int *rows, *meta, *offsets;
  double *a, *rhs, *inverse, *solution, *history;
};
__global__ void row_offsets(Data d, Reduced r) {
  __shared__ unsigned long long warp_totals[8];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, soft = d.ns / 3;
  unsigned long long carry = 0;
  for (int base = 0; base < soft; base += 256) {
    int i = base + threadIdx.x;
    unsigned long long value = 0;
    bool mixed = false;
    if (i < soft) {
      int first = d.rows[4 * i], last = d.rows[4 * i + 1];
      mixed = last > first && d.meta[2 * (last - 1)] >= soft;
      value = (static_cast<unsigned long long>(last - first + 3) << 32) + mixed;
    }
    auto prefix = value;
    for (int step = 1; step < 32; step *= 2) {
      auto other = __shfl_up_sync(0xffffffff, prefix, step);
      if (lane >= step)
        prefix += other;
    }
    if (lane == 31)
      warp_totals[warp] = prefix;
    __syncthreads();
    auto before = carry + prefix - value;
    for (int w = 0; w < 8; ++w) {
      auto total = warp_totals[w];
      if (w < warp)
        before += total;
      carry += total;
    }
    if (i < soft) {
      r.rows[4 * i] = before >> 32;
      r.offsets[i] = mixed ? int(before) : -1;
    }
    __syncthreads();
  }
  if (threadIdx.x < 4) {
    int start = int(carry >> 32) + threadIdx.x * (soft + 3);
    r.rows[4 * (soft + threadIdx.x)] = start;
    r.rows[4 * (soft + threadIdx.x) + 1] =
        start + (threadIdx.x < 3 ? int(carry) + 3 : 0);
  }
}
// One warp per cloth vertex. Contact columns are reduced in original BSR order.
__global__ void soft_rows(Data d, Reduced r) {
  int node = blockIdx.x, lane = threadIdx.x, soft = d.ns / 3;
  int start = r.rows[4 * node], next = start;
  double mixed = 0.0;
  bool contact = false;
  for (int k = d.rows[4 * node]; k < d.rows[4 * node + 1]; ++k) {
    int col = d.meta[2 * k], ref = d.meta[2 * k + 1];
    if (col < soft) {
      if (lane == 0) {
        r.meta[2 * next] = col;
        r.meta[2 * next + 1] = ref;
      }
      ++next;
    } else {
      contact = true;
      if (lane < 27)
        for (int j = 0; j < 3; ++j)
          mixed += coeff(d, ref, lane / 9, j) *
                   d.J[((col - soft) * 3 + j) * nj + lane % 9];
    }
  }
  if (contact && lane < 27) {
    int row = lane / 9, joint = lane % 9;
    int relative = 27 * node + 9 * (joint / 3);
    r.a[relative + 3 * row + joint % 3] = mixed;
    if (lane < 3) {
      int ref = ((int(r.a - reinterpret_cast<const double *>(d.a)) + 27 * node +
                  9 * lane)
                 << 2) |
                int(0x80000000u);
      r.meta[2 * (next + lane)] = soft + lane;
      r.meta[2 * (next + lane) + 1] = ref;
      int transposed = r.rows[4 * (soft + lane)] + r.offsets[node];
      r.meta[2 * transposed] = node;
      r.meta[2 * transposed + 1] = ref | 1;
    }
  }
  if (lane == 0) {
    r.rows[4 * node + 1] = next + (contact ? 3 : 0);
  }
  if (lane < 3) {
    int i = 3 * node + lane;
    r.rhs[i] = d.rhs[i];
    r.history[i] = v(d, H)[i];
  }
  if (lane < 18) {
    int i = 3 * node + lane / 6, j = lane % 6;
    r.inverse[nj * i + j] = d.inv[d.iw * i + j];
  }
}
__global__ void joint_rows(Data d, Reduced r) {
  int soft = d.ns / 3, group = blockIdx.x, lane = threadIdx.x;
  int next = r.rows[4 * (soft + group) + 1] - 3;
  int relative = 27 * soft + group * 27;
  if (lane < 27) {
    int i = group * 3 + lane / 9, j = lane % 9;
    r.inverse[nj * (d.ns + i) + j] = d.K[i * nj + j];
  }
  if (lane < 3) {
    int i = 3 * group + lane;
    double b = 0;
    for (int k = 0; k < rb; ++k)
      b += d.J[k * nj + i] * d.rhs[d.ns + k];
    r.rhs[d.ns + i] = b;
    r.history[d.ns + i] = v(d, H)[d.ns + i];
    r.meta[2 * (next + lane)] = soft + lane;
    r.meta[2 * (next + lane) + 1] =
        ((int(r.a - reinterpret_cast<const double *>(d.a)) + relative +
          9 * lane)
         << 2) |
        int(0x80000000u);
  }
}
// Each warp forms one entry of JᵀJ or JᵀAJ. The inverse is computed after
// all entries are available. The joint matrix is also used by the resident BSR.
__device__ double warp_sum(double x) {
  for (int step = 16; step; step /= 2)
    x += __shfl_down_sync(0xffffffff, x, step);
  return x;
}
__global__ void gram_entries(Data d, const double *right, double *joint) {
  int entry = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (entry >= nj * nj)
    return;
  int i = entry / nj, j = entry % nj;
  double sum = 0;
  for (int k = lane; k < rb; k += 32)
    sum += d.J[k * nj + i] * right[k * nj + j];
  sum = warp_sum(sum);
  if (lane == 0) {
    d.K[entry] = sum;
    if (joint)
      joint[27 * (i / 3) + 9 * (j / 3) + 3 * (i % 3) + j % 3] = sum;
  }
}
__global__ void invert_joint(Data d) {
  __shared__ double aug[nj * 2 * nj];
  int t = threadIdx.x;
  if (t < nj * nj) {
    int i = t / nj, j = t % nj;
    aug[2 * nj * i + j] = d.K[t];
    aug[2 * nj * i + nj + j] = double(i == j);
  }
  __syncthreads();
  eliminate_block<nj, nj>(aug, d);
  if (t < nj * nj)
    d.K[t] = aug[2 * nj * (t / nj) + nj + t % nj];
}
__global__ void inertia_entries(Data d, GData g) {
  int j = blockIdx.x / (nj + 1), col = blockIdx.x % (nj + 1),
      lane = threadIdx.x;
  double sum = 0;
  for (int k = lane; k < (rb - 12) * 4; k += 32) {
    int i = 12 + k / 4, a = k % 4, row = 12 * (i / 12) + i % 3 + 3 * a;
    double weighted =
        d.phys[i * nj + j] * d.abd_mass[16 * (i / 12) + 4 * ((i % 12) / 3) + a];
    double x = col == nj ? double(g.inertia[row]) - d.pose[row]
                         : d.phys[row * nj + col];
    sum += weighted * x;
  }
  sum = warp_sum(sum);
  if (col < nj) {
    if (!lane)
      g.delta[j * nj + col] = (g.mass[j * nj + col] - sum) / (g.h * g.h);
  } else {
    double term = 0;
    if (lane < nj) {
      double diff = g.target[lane] - coordinate(d, g, lane);
      double dq = d.kinds[lane + 1] == 2 ? diff : atan2(sin(diff), cos(diff));
      term = g.mass[j * nj + lane] * dq;
    }
    double target = warp_sum(term);
    if (!lane)
      g.force_delta[j] = (target - sum) / (g.h * g.h);
  }
}
extern "C" void pack_resident(Data d, GData inertia, Reduced r,
                              cudaStream_t s) {
  jacobian<true><<<nb, 128, 0, s>>>(d);
  robot_action<<<rb, nj, 0, s>>>(d);
  gram_entries<<<(nj * nj + 3) / 4, 128, 0, s>>>(d, d.J, nullptr);
  invert_joint<<<1, 128, 0, s>>>(d);
  inertia_entries<<<nj *(nj + 1), 32, 0, s>>>(d, inertia);
  left_inverse<<<(rb * nj + 127) / 128, 128, 0, s>>>(d, inertia);
  adjust_robot<<<rb, nj, 0, s>>>(d, inertia);
  gram_entries<<<(nj * nj + 3) / 4, 128, 0, s>>>(d, d.AJ, r.a + 9 * d.ns);
  invert_joint<<<1, 128, 0, s>>>(d);
  row_offsets<<<1, 256, 0, s>>>(d, r);
  soft_rows<<<d.ns / 3, 32, 0, s>>>(d, r);
  joint_rows<<<3, 32, 0, s>>>(d, r);
}
__global__ void unpack_solution(Data d, Reduced r) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < d.ns + nj) {
    v(d, H)[i] = r.history[i];
    v(d, X)[i] = r.solution[i];
  }
  if (i < d.ns)
    full(d, 0)[i] = r.solution[i];
  else if (i < d.ns + rb) {
    double x = 0;
    for (int j = 0; j < nj; ++j)
      x += d.J[(i - d.ns) * nj + j] * r.solution[d.ns + j];
    full(d, 0)[i] = x;
  }
}
extern "C" void recover_resident(Data d, GData inertia, Reduced r,
                                 cudaStream_t s) {
  int grid = (d.ns + rb + 127) / 128;
  unpack_solution<<<grid, 128, 0, s>>>(d, r);
  action<<<grid, 128, 0, s>>>(d, inertia.applied, X);
  publish<<<grid, 128, 0, s>>>(d);
}
