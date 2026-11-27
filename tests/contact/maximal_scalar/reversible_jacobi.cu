#include <cmath>
#include <cuda_runtime.h>
struct LP {
  int m, n;
  const int *owners;
  const double *a, *b, *u, *c;
};
struct Work {
  int *blocked, *locked, *pick, *L, *basic, *state, *ids;
  double *x, *dx, *slack, *red, *price, *direction, *vals;
};
constexpr int T = 128, G = 128;
__global__ void initialize(LP p, Work w) {
  int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j < p.n) {
    w.x[j] = 0.;
    w.red[j] = 1.;
  }
  if (j == 0) {
    w.vals[0] = 1.;
    w.state[0] = 0;
    w.state[1] = 0;
    w.basic[0] = 0;
    w.basic[1] = 0;
    w.basic[2] = 0;
  }
}
// The two packed row endpoints have contiguous, disjoint owner coordinate
// ranges, or the same base. Zero slots are padding. A coordinate is updated by
// the same scale everywhere it appears.
__global__ void restrict_rows(LP p, Work w) {
  for (int r = blockDim.x * blockIdx.x + threadIdx.x; r < p.m;
       r += blockDim.x * gridDim.x) {
    int base[2] = {p.owners[2 * r], p.owners[2 * r + 1]};
    double slack = p.b[r], load = 0.;
    unsigned positive = 0;
    for (int k = 0; k < 14; k++) {
      double a = p.a[k * p.m + r];
      if (!a)
        continue;
      int half = k / 7, j = base[half] + k % 7;
      double x = w.x[j], delta = w.dx[j];
      slack = __dsub_rd(slack, __dmul_ru(a, x));
      double z = __dmul_ru(a, delta);
      if (z > 0.) {
        load = __dadd_ru(load, z);
        positive |= 1u << k;
      }
    }
    if (load <= 0. || load <= slack)
      continue;
    double t = fmax(0., __ddiv_rd(slack, load));
    auto limit = [&](int j) {
      atomicMin((unsigned long long *)(w.red + j), __double_as_longlong(t));
    };
    while (positive) {
      int k = __ffs(positive) - 1;
      limit(base[k / 7] + k % 7);
      positive &= positive - 1;
    }
  }
}
// All row proposals read the same sweep iterate. Units in dx are physical.
__global__ void propose(LP p, Work w, bool first) {
  int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j >= p.n)
    return;
  double target =
      first ? p.u[j] : fmin(p.u[j], fmax(0., w.x[j] + 0.5 * p.u[j] * p.c[j]));
  w.dx[j] = target - w.x[j];
  w.red[j] = 1.;
  w.blocked[j] = 0;
  w.slack[j] = 0.;
}
__global__ void project_rows(LP p, Work w) {
  for (int r = blockDim.x * blockIdx.x + threadIdx.x; r < p.m;
       r += blockDim.x * gridDim.x) {
    int jx[14], size = 0;
    double a[14] = {}, excess = -p.b[r], norm2 = 0.;
    for (int k = 0; k < 14; k++) {
      double v = p.a[k * p.m + r];
      if (!v)
        continue;
      int j = p.owners[2 * r + k / 7] + k % 7, h = 0;
      while (h < size && jx[h] != j)
        ++h;
      if (h == size)
        jx[size++] = j;
      a[h] += v;
    }
    for (int h = 0; h < size; h++) {
      int j = jx[h];
      double u = a[h] * p.u[j];
      norm2 += u * u;
      excess += a[h] * (w.x[j] + w.dx[j]);
    }
    if (excess <= 0. || norm2 == 0.)
      continue;
    for (int h = 0; h < size; h++) {
      int j = jx[h];
      if (!a[h] || !p.u[j])
        continue;
      atomicAdd(w.slack + j, -excess * a[h] * p.u[j] * p.u[j] / norm2);
      atomicAdd(w.blocked + j, 1);
    }
  }
}
__global__ void signed_direction(LP p, Work w) {
  int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j >= p.n || !w.blocked[j])
    return;
  double target = w.x[j] + w.dx[j] + w.slack[j] / w.blocked[j];
  w.dx[j] = fmin(p.u[j], fmax(0., target)) - w.x[j];
}
__global__ void advance(LP p, Work w) {
  int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j >= p.n)
    return;
  double old = w.x[j];
  double next = fmin(p.u[j], fmax(0., fma(w.red[j], w.dx[j], old)));
  if (w.dx[j] < 0.)
    atomicAdd(w.basic, 1);
  if (w.dx[j] < -1.e-6)
    atomicAdd(w.basic + 1, 1);
  if (next < old)
    atomicAdd(w.basic + 2, 1);
  if (old - next > 1.e-6)
    atomicAdd(w.state, 1);
  w.x[j] = next;
}
__global__ void publish(LP p, Work w) {
  int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j < p.n) {
    double v = float(w.x[j]);
    w.x[j] = v;
    if (!(v >= 0. && v <= p.u[j]))
      atomicOr(w.state + 1, 2);
  }
}
__global__ void certify(LP p, Work w, double tol) {
  for (int r = blockDim.x * blockIdx.x + threadIdx.x; r < p.m;
       r += blockDim.x * gridDim.x) {
    double excess = -p.b[r];
    for (int k = 0; k < 14; k++) {
      double a = p.a[k * p.m + r];
      if (a)
        excess = __dadd_ru(excess,
                           __dmul_ru(a, w.x[p.owners[2 * r + k / 7] + k % 7]));
    }
    if (!(excess <= tol))
      atomicOr(w.state + 1, 2);
  }
}
extern "C" int feasible(LP p, Work w, int ns, int rounds, int grouped,
                        cudaStream_t st) {
  int grid = (p.n + T - 1) / T;
  initialize<<<grid, T, 0, st>>>(p, w);
  if (grouped)
    return cudaErrorInvalidValue;
  for (int i = 0; i < rounds; i++) {
    propose<<<grid, T, 0, st>>>(p, w, i == 0);
    if (i) {
      project_rows<<<G, T, 0, st>>>(p, w);
      signed_direction<<<grid, T, 0, st>>>(p, w);
    }
    restrict_rows<<<G, T, 0, st>>>(p, w);
    advance<<<grid, T, 0, st>>>(p, w);
  }
  publish<<<grid, T, 0, st>>>(p, w);
  certify<<<G, T, 0, st>>>(p, w, 8e-7);
  return cudaGetLastError();
}
