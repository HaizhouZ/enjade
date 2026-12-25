// Implicit Cosserat rods. Independent world rotations, linearized in so(3).
// The block tridiagonal normal equations are solved by parallel cyclic
// reduction.
#include <cmath>
#include <cuda_runtime.h>
#define D __device__ inline
#define IDX int i = blockIdx.x * blockDim.x + threadIdx.x
#include "vector3.cuh"
using V = Vector3<double>;
struct M {
  V v[3];
  D V &operator[](int i) { return v[i]; }
};
D double mag(V a) { return sqrt(dot(a, a)); }
D V unit(V a) { return a * (1 / fmax(1.e-30, mag(a))); }
D M diag(V a) { return M{{{a.x, 0, 0}, {0, a.y, 0}, {0, 0, a.z}}}; }
D M eye() { return diag({1, 1, 1}); }
D M T(M a) {
  return M{{{a[0].x, a[1].x, a[2].x},
            {a[0].y, a[1].y, a[2].y},
            {a[0].z, a[1].z, a[2].z}}};
}
D M hat(V a) { return M{{{0, -a.z, a.y}, {a.z, 0, -a.x}, {-a.y, a.x, 0}}}; }
D V operator*(M a, V b) { return {dot(a[0], b), dot(a[1], b), dot(a[2], b)}; }
D M operator*(M a, M b) {
  M t = T(b);
  return T(M{{a * t[0], a * t[1], a * t[2]}});
}
D M operator*(M a, double b) { return M{{a[0] * b, a[1] * b, a[2] * b}}; }
D M operator+(M a, M b) { return M{{a[0] + b[0], a[1] + b[1], a[2] + b[2]}}; }
D M expmap(V w) {
  double t = mag(w);
  M W = hat(w);
  return eye() + W * (t < 1e-7 ? 1 : sin(t) / t) +
         (W * W) * (t < 1e-7 ? .5 : (1 - cos(t)) / (t * t));
}
D V logmap(M R, int *status) {
  V v = {(R[2].y - R[1].z) * .5, (R[0].z - R[2].x) * .5,
         (R[1].x - R[0].y) * .5};
  double s = mag(v), t = atan2(s, .5 * (R[0].x + R[1].y + R[2].z - 1));
  if (t > 3.14159 || !isfinite(t))
    atomicOr(status, 1);
  return v * (s < 1.e-12 ? 1 : t / s);
}
D M jinv(V w) {
  double t = mag(w);
  M W = hat(w);
  return eye() + W * (-.5) +
         (W * W) * (t < .001 ? 1. / 12. + t * t / 720
                             : (1 - .5 * t / tan(.5 * t)) / (t * t));
}
struct Node {
  V x;
  M R;
  V v, w;
};
struct Strain {
  V shear, bend;
};
struct Prop {
  double mass;
  V inertia;
  double length, pin;
};
template <class T> struct BlockRow {
  T a[6][13];
}; // normalized lower and upper blocks, RHS
using Row = BlockRow<double>;
struct Args {
  int n, k, steps, longest;
  double dt;
  Strain K;
  V limits;
  Prop *prop;
  Node *old, *trial;
  Strain *rest, *load;
  Row *even, *odd;
  int *status;
  V *ring;
  float3 *q, *vel;
  int *contact, *offsets;
  int strands, mixed;
  const float3 *mesh_gravity;
};
D Strain measure(Node a, Node b, double l, int *err) {
  V phi = logmap(T(a.R) * b.R, err);
  M mid = a.R * expmap(phi * .5);
  return {T(mid) * (b.x - a.x) * (1 / l), phi * (1 / l)};
}
// Each warp owns a 6-by-19 augmented block. Lane j holds column j
// in registers. Pivot once per elimination row and broadcast to the warp.
#define UNROLL _Pragma("unroll") for
#define SHARE(v, lane) __shfl_sync(0xffffffff, (v), (lane))
template <class T> D void normalize(T (&v)[6], BlockRow<T> *out, int *status) {
  int lane = threadIdx.x % 32;
  UNROLL(int k = 0; k < 6; k++) {
    T largest = fabs(v[k]);
    int winner = k;
    UNROLL(int j = k + 1; j < 6; j++) {
      if (fabs(v[j]) > largest) {
        largest = fabs(v[j]);
        winner = j;
      }
    }
    int p = SHARE(winner, k);
    T r = v[k];
    UNROLL(int j = k + 1; j < 6; j++) if (j == p) {
      v[k] = v[j];
      v[j] = r;
    }
    T pivot = SHARE(v[k], k);
    if (pivot == 0 || !isfinite(pivot)) {
      if (!lane)
        atomicOr(status, 2);
      return;
    }
    v[k] /= pivot;
    UNROLL(int j = 0; j < 6; j++) if (j != k) v[j] -= SHARE(v[j], k) * v[k];
  }
  if (lane >= 6 && lane < 19)
    UNROLL(int a = 0; a < 6; a++) out->a[a][lane - 6] = v[a];
}
__global__ void assemble(Args g, int iter) {
  if (iter && !g.status[iter])
    return;
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (i >= g.n)
    return;
  Prop p = g.prop[i];
  Node a = g.old[i], y = g.trial[i];
  double col[6] = {};
  int mode = lane % 6;
  if (p.pin) {
    if (lane < 6)
      UNROLL(int j = 0; j < 6; j++) col[j] = double(lane == j);
  } else {
    double h = g.dt, m = p.mass / (h * h);
    M W = a.R * diag(p.inertia) * T(a.R);
    V tor = g.load[i].bend - cross(a.w, W * a.w);
    V al = T(a.R) * tor;
    UNROLL(int j = 0; j < 3; j++) al[j] /= p.inertia[j];
    V phi = logmap(y.R * T(a.R), g.status);
    V dx = (a.x - y.x + a.v * h) * m + g.load[i].shear;
    V dw = (a.w + a.R * al * h) * h - phi;
    M J = jinv(phi), A = T(J) * W * (1 / (h * h)), Drot = A * J;
    V rhs = A * dw;
    UNROLL(int j = 0; j < 3; j++) {
      col[j] = lane == 18 ? dx[j] : lane == j ? m : 0.;
      col[3 + j] =
          lane == 18
              ? rhs[j]
              : (lane >= 3 && lane < 6 ? Drot[j][mode - 3] : 0.);
    }
    for (int side = 0; side < 2; side++) {
      int e = i + side - 1;
      if (e < 0 || e + 1 >= g.n)
        continue;
      double l = g.prop[e].length;
      if (l <= 0)
        continue;
      Node left = g.trial[e], right = g.trial[e + 1];
      V v = right.x - left.x, u = logmap(T(left.R) * right.R, g.status);
      M mid = T(left.R * expmap(u * .5)), S = mid * hat(v),
        G = jinv(u) * T(left.R);
      double t = mag(u);
      M H = eye() * .5 +
            hat(left.R * u) * (t < 1.e-7 ? -.125 : -.5 * tan(.25 * t) / t);
      M sh = S * H, other = S * (eye() + H * (-1));
      Strain r = {mid * v - g.rest[e].shear * l, u - g.rest[e].bend * l};
      bool active =
          lane < 6 || (lane / 6 == side + 1 && !g.prop[2 * e + 1 - i].pin);
      bool rightEnd = lane < 6 ? !side : side;
      double sign = rightEnd ? 1. : -1.;
      UNROLL(int k = 0; k < 3; k++) {
        double js = mode < 3 ? sign * mid[k][mode]
                             : (rightEnd ? sh[k] : other[k])[mode - 3];
        double jb = mode < 3 ? 0. : sign * G[k][mode - 3];
        double s = (lane == 18 ? -r.shear[k]
                    : active   ? js
                               : 0.) *
                   g.K.shear[k] / l;
        double b = (lane == 18 ? -r.bend[k]
                    : active   ? jb
                               : 0.) *
                   g.K.bend[k] / l;
        UNROLL(int j = 0; j < 6; j++) {
          col[j] += SHARE(js, j) * s;
          if (j >= 3)
            col[j] += SHARE(jb, j) * b;
        }
      }
    }
  }
  normalize(col, g.even + i, g.status);
}
template <class T>
D void reduce_row(Args g, int i, BlockRow<T> *in, BlockRow<T> *out,
                  int stride) {
  int lane = threadIdx.x % 32;
  T v[6];
  UNROLL(int a = 0; a < 6; a++)
  v[a] = lane == 18 ? in[i].a[a][12] : T(lane == a);
  UNROLL(int s = 0; s < 2; s++) {
    int j = i + (s ? stride : -stride);
    if (j < 0 || j >= g.n)
      continue;
    int q = lane < 6            ? 6 * (1 - s) + lane
            : lane / 6 == 1 + s ? lane - 6
            : lane == 18        ? 12
                                : -1;
    UNROLL(int k = 0; k < 6; k++) {
      T b = q >= 0 ? in[j].a[k][q] : 0;
      UNROLL(int a = 0; a < 6; a++) v[a] -= in[i].a[a][6 * s + k] * b;
    }
  }
  normalize(v, out + i, g.status);
}
__global__ void eliminate(Args g, Row *in, Row *out, int stride, int iter) {
  if (iter && !g.status[iter])
    return;
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i < g.n)
    reduce_row(g, i, in, out, stride);
}
template <int N, class T> __global__ void short_rod(Args g, int iter) {
  if (iter && !g.status[iter])
    return;
  // One block owns one strand, even in a heterogeneous bundle.
  // Independent rods never read a neighbour across a cut.
  __shared__ BlockRow<T> data[2][N];
  int base = g.offsets[blockIdx.x];
  g.n = g.offsets[blockIdx.x + 1] - base;
  g.even += base;
  int i = threadIdx.x / 32;
  int k = threadIdx.x % 32;
  if (i < g.n)
    for (int j = k; j < 78; j += 32)
      data[0][i].a[j / 13][j % 13] = g.even[i].a[j / 13][j % 13];
  int p = 0;
  for (int s = 1; s < g.n; s *= 2) {
    __syncthreads();
    if (i < g.n)
      reduce_row(g, i, data[p], data[1 - p], s);
    p = 1 - p;
  }
  __syncthreads();
  if (i < g.n && k < 6)
    g.even[i].a[k][12] = data[p][i].a[k][12];
}
__global__ void retract(Args g, Row *in, int iter) {
  if (iter && !g.status[iter])
    return;
  IDX;
  if (i >= g.n || g.prop[i].pin)
    return;
  V dx, dw;
  for (int j = 0; j < 3; j++) {
    dx[j] = in[i].a[j][12];
    dw[j] = in[i].a[3 + j][12];
  }
  // Same absolute increment tolerance as the CPU reference. A later
  // kernel sees this reduction after the entire launch completes.
  if (fmax(fmax(fabs(dx.x), fabs(dx.y)),
           fmax(fabs(dx.z), fmax(fabs(dw.x), fmax(fabs(dw.y), fabs(dw.z))))) >=
      1.e-11)
    atomicExch(g.status + iter + 1, 1);
  double scale = .5 / fmax(.5, mag(dw));
  Node &y = g.trial[i];
  y.x = y.x + dx * scale;
  y.R = expmap(dw * scale) * y.R;
  if (!isfinite(dot(y.x, y.x) + dot(dw, dw)))
    atomicOr(g.status, 4);
}
D V d3(float3 x) { return {x.x, x.y, x.z}; }
D float3 f3(V x) { return {float(x.x), float(x.y), float(x.z)}; }
__global__ void predict_skin(Args g) {
  IDX;
  if (i >= g.n * g.k)
    return;
  Node y = g.trial[i / g.k];
  // The section solve has already included its body acceleration. The
  // shared vertex predictor adds dt^2 * gravity to all dynamic vertices,
  // including the tube. Supply the velocity before that increment.
  V velocity = (y.x + y.R * g.ring[i % g.k] - d3(g.q[i])) * (1 / g.dt);
  g.vel[i] = f3(velocity - d3(*g.mesh_gravity) * g.dt);
}
D void frame(int i, int k, V *ring, float3 *x, float3 *d, Node &y,
             int *status) {
  V a = {}, b = {}, center = {};
  for (int t = 0; t < k; t++) {
    int j = k * i + t;
    V v = d3(x[j]);
    if (d)
      v = v + d3(d[j]);
    center = center + v;
    a = a + v * ring[t].x;
    b = b + v * ring[t].y;
  }
  y.x = center * (1. / k);
  V c = unit(cross(a, b));
  V u = unit(a + cross(b, c)), v = cross(c, u);
  if (mag(v) < .99)
    atomicOr(status, 32);
  y.R = T(M{{u, v, c}});
}
__global__ void fit(Args g) {
  IDX;
  if (i < g.n && !g.prop[i].pin)
    frame(i, g.k, g.ring, g.q, nullptr, g.trial[i], g.status);
}
__global__ void commit(Args g) {
  IDX;
  if (i >= g.n)
    return;
  if (g.contact && g.contact[2]) {
    if (!i)
      atomicOr(g.status, 8);
    return;
  }
  auto &a = g.old[i];
  Node y = g.trial[i];
  y.v = (y.x - a.x) * (1 / g.dt);
  y.w = logmap(y.R * T(a.R), g.status) * (1 / g.dt);
  a = y;
  double l = g.prop[i].length;
  if (l > 0) {
    Strain s = measure(y, g.trial[i + 1], l, g.status);
    auto &r = g.rest[i];
    V limit = g.limits;
    double z = s.shear.z - r.shear.z;
    if (limit.x > 0)
      r.shear.z += z - fmin(limit.x, fmax(-limit.x, z));
    V b = s.bend - r.bend;
    double v = hypot(b.x, b.y);
    if (limit.y > 0 && v > limit.y) {
      r.bend.x += b.x * (1 - limit.y / v);
      r.bend.y += b.y * (1 - limit.y / v);
    }
    if (limit.z > 0)
      r.bend.z += b.z - fmin(limit.z, fmax(-limit.z, b.z));
  }
}
extern "C" int rod_solve(Args *args, int bytes, int stage, cudaStream_t s) {
  if (bytes != sizeof(Args))
    return cudaErrorInvalidValue;
  Args g = *args;
  int n = (g.n + 63) / 64;
  if (!stage) {
    cudaMemsetAsync(g.status + 1, 0, g.steps * sizeof(int), s);
    cudaMemcpyAsync(g.trial, g.old, sizeof(Node) * g.n,
                    cudaMemcpyDeviceToDevice, s);
    for (int k = 0; k < g.steps; k++) {
      assemble<<<(g.n + 1) / 2, 64, 0, s>>>(g, k);
      Row *a = g.even, *b = g.odd;
      if (g.mixed && g.longest <= 16)
        short_rod<16, float><<<g.strands, g.longest * 32, 0, s>>>(g, k);
      else if (g.mixed && g.longest <= 32)
        short_rod<32, float><<<g.strands, g.longest * 32, 0, s>>>(g, k);
      else if (g.n <= 16 && g.strands == 1)
        short_rod<16, double><<<1, g.n * 32, 0, s>>>(g, k);
      else
        for (int j = 1; j < g.longest; j *= 2) {
          eliminate<<<(g.n + 1) / 2, 64, 0, s>>>(g, a, b, j, k);
          auto *tmp = a;
          a = b;
          b = tmp;
        }
      retract<<<n, 64, 0, s>>>(g, a, k);
    }
    if (g.k)
      predict_skin<<<(g.n * g.k + 127) / 128, 128, 0, s>>>(g);
  } else {
    if (g.k)
      fit<<<n, 64, 0, s>>>(g);
    commit<<<n, 64, 0, s>>>(g);
  }
  return cudaGetLastError();
}

// Convert the unconstrained surface trial to a center and an SO(3) frame
// BEFORE search. Each endpoint then has a translation plus a rotation chord.
// Each ring shares one LP fraction for this entire 6-DOF motion.
__global__ void section_motion(int n, int k, V *ring, float3 *anchor,
                               float3 *delta, int *status) {
  IDX;
  if (i >= n)
    return;
  Node y;
  frame(i, k, ring, anchor, delta, y, status + 2);
  for (int j = 0; j < k; j++) {
    int v = i * k + j;
    delta[v] = f3(y.x + y.R * ring[j] - d3(anchor[v]));
  }
}
__global__ void section_caps(int n, int k, float *cap) {
  IDX;
  if (i >= n)
    return;
  float m = 1;
  for (int j = 0; j < k; j++)
    m = fminf(m, cap[i * k + j]);
  for (int j = 0; j < k; j++)
    cap[i * k + j] = m;
}
__global__ void section_rows(int n, int k, int cols, int offset, int *count,
                             int *id, double *value, float *packed) {
  IDX;
  if (i < n) {
    float sum = 0;
    for (int j = 0; j < k; j++) {
      float &c = packed[cols + 9 + 3 * (offset + i * k + j)];
      sum += c;
      c = 0;
    }
    packed[cols + 9 + 3 * (offset + i * k)] = sum;
  }
  int rows = *count;
  for (int r = i; r < rows; r += blockDim.x * gridDim.x) {
    int &a = id[2 * r], &b = id[2 * r + 1];
    if (a < 0 && b == a - 7) {
      // Indirect grid rows can contain multiple section endpoints. Collapse
      // each section in place before the spatial LP sees repeated columns.
      int *columns = id + ~a;
      for (int j = 0; j < 14; ++j) {
        int &c = columns[j];
        if (c < 3 * offset || c >= 3 * (offset + n * k) ||
            value[j * rows + r] == 0.)
          continue;
        c -= (c - 3 * offset) % (3 * k);
        for (int l = 0; l < j; l++)
          if (columns[l] == c) {
            value[l * rows + r] += value[j * rows + r];
            value[j * rows + r] = 0;
            break;
          }
      }
      continue;
    }
    if (a >= 3 * offset && a < 3 * (offset + n * k))
      a -= (a - 3 * offset) % (3 * k);
    if (b >= 3 * offset && b < 3 * (offset + n * k))
      b -= (b - 3 * offset) % (3 * k);
    if (a == b && a >= 3 * offset && a < 3 * (offset + n * k)) {
      value[r] += value[7 * rows + r];
      value[7 * rows + r] = 0;
    }
  }
}
__global__ void section_accept(int n, int k, float *unit) {
  IDX;
  if (i >= n)
    return;
  for (int j = 1; j < k; j++)
    unit[3 * (i * k + j)] = unit[3 * i * k];
}
extern "C" int rod_map(int op, int n, int k, int cols, int offset, V *ring,
                       float3 *a, float3 *d, int *status, float *cap,
                       int *count, int *id, double *val, float *packed,
                       float *unit, cudaStream_t s) {
  int blocks = (n + 63) / 64;
  if (op == 0)
    section_motion<<<blocks, 64, 0, s>>>(n, k, ring, a + offset, d + offset,
                                         status);
  if (op == 1)
    section_caps<<<blocks, 64, 0, s>>>(n, k, cap + offset);
  if (op == 2)
    section_rows<<<blocks, 64, 0, s>>>(n, k, cols, offset, count, id, val,
                                       packed);
  if (op == 3)
    section_accept<<<blocks, 64, 0, s>>>(n, k, unit + 3 * offset);
  return cudaGetLastError();
}

// Resultant and moment of water loads about each accepted section centroid.
__global__ void rod_impulses(Args g, float3 *force) {
  IDX;
  if (i >= g.n || g.prop[i].pin)
    return;
  Node &node = g.old[i];
  V j = {}, torque = {};
  for (int a = i * g.k; a < (i + 1) * g.k; a++) {
    V f = d3(force[a]);
    j = j + f;
    torque = torque + cross(d3(g.q[a]) - node.x, f);
  }
  node.v = node.v + j * (1 / g.prop[i].mass);
  V l = T(node.R) * torque, inertia = g.prop[i].inertia;
  node.w =
      node.w + node.R * V{l.x / inertia.x, l.y / inertia.y, l.z / inertia.z};
}
extern "C" int rod_feedback(Args *g, float3 *force, cudaStream_t s) {
  rod_impulses<<<(g->n + 127) / 128, 128, 0, s>>>(*g, force);
  return cudaGetLastError();
}
