// Paired FEM shell traces. One thread per integration triangle, then a
// fixed-order gather per material vertex (no floating-point atomics).
#include <cmath>
#include <cuda_runtime.h>
#include "vector3.cuh"
namespace cohesion {
using V = Vector3<double>;
struct Args {
  int count, n;
  double stiffness, start, end;
  const int *pairs, *rows, *order;
  const double *shape, *geometry;
  double *peak;
  V *values;
  int *error;
};

__global__ void evaluate(Args a, const float3 *q, bool history_only) {
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= a.count)
    return;
  auto *peak = a.peak + 3 * p;
  auto *out = a.values + 6 * p;
  if (peak[0] >= a.end && peak[1] >= a.end && peak[2] >= a.end) {
    if (!history_only)
      for (int j = 0; j < 6; j++)
        out[j] = {};
    return;
  }
  V x[6] = {};
  const auto *S = a.shape ? a.shape + 18 * p : nullptr;
  for (int j = 0; j < 6; j++) {
    float3 b = q[a.pairs[6 * p + j]];
    V v = {b.x, b.y, b.z};
    if (S) {
      for (int k = 0; k < 3; k++)
        x[(j / 3) * 3 + k] =
            x[(j / 3) * 3 + k] + v * S[(j / 3) * 9 + k * 3 + j % 3];
    } else
      x[j] = v;
  }
  V e0 = ((x[1] + x[4]) - (x[0] + x[3])) * .5,
    e1 = ((x[2] + x[5]) - (x[0] + x[3])) * .5;
  V c = cross(e0, e1);
  double length = sqrt(dot(c, c));
  if (!(length > 1e-14) || !isfinite(length)) {
    atomicOr(a.error, 1);
    if (!history_only)
      for (int j = 0; j < 6; j++)
        out[j] = {};
    return;
  }
  V normal = c * (1. / length);
  const auto *g = a.geometry + 10 * p;
  V t[3], grad = {}, u = {}, v = {};
  for (int k = 0; k < 3; k++) {
    double h = g[1 + k], l = g[4 + 2 * k], r = g[5 + 2 * k];
    V d = x[k + 3] - x[k] - (e0 * l + e1 * r) - normal * h;
    V effective = d - normal * fmin(dot(normal, d), 0.);
    double s = sqrt(dot(effective, effective));
    if (!isfinite(s))
      atomicOr(a.error, 1);
    s = peak[k] = fmax(peak[k], s);
    if (history_only)
      continue;
    double damage =
        s >= a.end ? 1.
        : s <= a.start
            ? 0.
            : fmin(1., a.end / (a.end - a.start) * (1. - a.start / s));
    t[k] = d * ((a.stiffness * g[0] / 3.) * (1. - damage));
    grad = grad - t[k] * h;
    u = u - t[k] * l;
    v = v - t[k] * r;
  }
  if (history_only)
    return;
  V z = (grad - normal * dot(normal, grad)) * (1. / length);
  u = u + cross(e1, z);
  v = v + cross(z, e0);
  V bend[3] = {(u + v) * .5, u * (-.5), v * (-.5)};
  for (int j = 0; j < 6; j++) {
    V f = {};
    for (int k = 0; k < 3; k++) {
      double weight = S ? S[(j / 3) * 9 + 3 * k + j % 3] : double(j % 3 == k);
      f = f + (j < 3 ? bend[k] + t[k] : bend[k] - t[k]) * weight;
    }
    out[j] = f;
  }
}

__global__ void gather(Args a, float3 *load, const V *extra) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= a.n)
    return;
  V f = {};
  for (int j = a.rows[i]; j < a.rows[i + 1]; j++)
    f = f + a.values[a.order[j]];
  auto b = load[i];
  f = V{b.x, b.y, b.z} + f;
  if (extra)
    f = f + extra[i];
  float3 result = {float(f.x), float(f.y), float(f.z)};
  if (!isfinite(result.x) || !isfinite(result.y) || !isfinite(result.z))
    atomicOr(a.error, 2);
  load[i] = result;
}
} // namespace cohesion
using namespace cohesion;
extern "C" int cohesive_launch(const Args *a, int bytes, const float3 *q,
                               float3 *load, const V *extra,
                               cudaStream_t stream) {
  if (bytes != sizeof(Args))
    return cudaErrorInvalidValue;
  evaluate<<<(a->count + 127) / 128, 128, 0, stream>>>(*a, q, !load);
  auto rc = cudaGetLastError();
  if (rc != cudaSuccess || !load)
    return rc;
  gather<<<(a->n + 127) / 128, 128, 0, stream>>>(*a, load, extra);
  return cudaGetLastError();
}
