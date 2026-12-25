#pragma once
#include <cuda_runtime.h>

// Multi-launch block Jacobi PCG for operators whose rows need not fit
// in one cooperative wave. The operator supplies the active soft and
// total row counts in layout[1:3], identifies free soft rows,
// and accumulates Ap and p^T Ap in multiply(). All vectors are triples.
namespace pcg {
__device__ __forceinline__ void reduce(float value, float *out) {
#pragma unroll
  for (int k = 16; k > 0; k /= 2)
    value += __shfl_down_sync(0xffffffff, value, k);
  if (threadIdx.x % 32 == 0 && value != 0)
    atomicAdd(out, value);
}

// One warp per full BSR row. The low bit selects a transposed block.
template <class Operator>
__device__ __forceinline__ auto bsr_row(const Operator &a, int i, int lane) {
  using Block = typename Operator::Block;
  int start = a.rows[4 * i], end = a.rows[4 * i + 1];
  typename Operator::Vector y = {};
  for (int k = start + lane; k < end; k += 32) {
    int2 m = a.meta[k];
    Block b = *reinterpret_cast<const Block *>(a.coeff + (m.y >> 2));
    auto v = mul((m.y & 1) ? transpose(b) : b, a.p[m.x]);
#pragma unroll
    for (int j = 0; j < 3; j++)
      y[j] += v[j];
  }
#pragma unroll
  for (int k = 16; k > 0; k /= 2)
#pragma unroll
    for (int j = 0; j < 3; j++)
      y[j] += __shfl_down_sync(0xffffffff, y[j], k);
  return y;
}

// Soft rows accumulate their block in the right half of the inverse
// buffer. Rigid rows already hold a complete 6x6 inverse.
template <class Operator>
__device__ __forceinline__ void prepare_soft(Operator &a, int i, bool clear) {
  typename Operator::Block h;
  float *block = a.inv + 18 * i;
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int k = 0; k < 3; k++)
      h[j][k] = block[6 * j + 3 + k];
  auto adj = transpose(cof(h));
  float det = dot(h[0], transpose(adj)[0]);
  bool free = a.free_soft(i);
#pragma unroll
  for (int j = 0; j < 3; j++) {
    if (!free)
      a.rhs[i][j] = 0;
#pragma unroll
    for (int k = 0; k < 3; k++) {
      float v = free && det > 0 ? adj[j][k] / det : 0;
      block[6 * j + k] = v;
      if (clear)
        block[6 * j + 3 + k] = 0;
      if (!isfinite(v))
        atomicOr(a.diagnostic, 1);
    }
  }
}

// One thread owns an entire 6x6 rigid preconditioner, so neither half
// can observe a residual from the previous iteration.
template <bool init, class Operator>
__global__ void update(Operator a, int iter) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, soft = a.layout[1], end = a.layout[2];
  if ((i & ~31) >= end)
    return;
  float rho = 0;
  if (i < end && (i < soft || (i - soft) % 2 == 0)) {
    bool rigid = i >= soft;
    int width = rigid ? 6 : 3;
    if (init && !rigid)
      prepare_soft(a, i, !a.grid_only);
    float alpha = 0;
    if (!init) {
      float denom = a.sum[2 * iter + 1];
      if (denom > 0)
        alpha = a.sum[2 * iter] / denom;
    }
    float r[6] = {};
#pragma unroll
    for (int j = 0; j < 6; j++) if (j < width) {
      int row = i + j / 3, k = j % 3;
      r[j] = init ? a.rhs[row][k] : a.r[row][k] - alpha * a.ap[row][k];
      a.r[row][k] = r[j];
      a.solution[row][k] = init ? 0 : a.solution[row][k] + alpha * a.p[row][k];
      a.ap[row][k] = 0;
    }
#pragma unroll
    for (int j = 0; j < 6; j++) if (j < width) {
      float z = 0;
#pragma unroll
      for (int k = 0; k < 6; k++)
        if (k < width)
          z += a.inv[18 * i + 6 * j + k] * r[k];
      if (!isfinite(z) || !isfinite(a.solution[i + j / 3][j % 3]))
        atomicOr(a.diagnostic, 1);
      if (init)
        a.p[i + j / 3][j % 3] = z;
      else
        a.z[i + j / 3][j % 3] = z;
      rho += z * r[j];
    }
  }
  reduce(rho, a.sum + (init ? 0 : 2 * iter + 2));
}
// The final direction will never be consumed. Commit x without writing
// the next residual, applying the inverse blocks or reducing another rho.
template <class Operator>
__global__ void finish_solution(Operator a, int iter) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.layout[2])
    return;
  float denom = a.sum[2 * iter + 1];
  float alpha = denom > 0 ? a.sum[2 * iter] / denom : 0;
#pragma unroll
  for (int k = 0; k < 3; k++) {
    float v = a.solution[i][k] + alpha * a.p[i][k];
    if (!isfinite(v) || !isfinite(a.ap[i][k]))
      atomicOr(a.diagnostic, 1);
    a.solution[i][k] = v;
  }
}
template <class Operator>
__global__ void direction(Operator a, int iter) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= a.layout[2])
    return;
  float prev = a.sum[2 * iter],
        beta = prev > 0 ? a.sum[2 * iter + 2] / prev : 0;
#pragma unroll
  for (int k = 0; k < 3; k++) a.p[i][k] = a.z[i][k] + beta * a.p[i][k];
}

template <int threads, class Operator>
cudaError_t solve(Operator a, int inner, cudaStream_t stream) {
  int total = (a.total + threads - 1) / threads;
  auto err =
      cudaMemsetAsync(a.sum, 0, (2 * inner + 1) * sizeof(float), stream);
  if (err != cudaSuccess)
    return err;
  update<true><<<total, threads, 0, stream>>>(a, 0);
  for (int iter = 0; iter < inner; iter++) {
    a.multiply(iter, total, stream);
    if (iter + 1 == inner)
      finish_solution<<<total, threads, 0, stream>>>(a, iter);
    else {
      update<false><<<total, threads, 0, stream>>>(a, iter);
      direction<<<total, threads, 0, stream>>>(a, iter);
    }
  }
  return cudaGetLastError();
}
} // namespace pcg
