// Fixed-base 7R+2P experiment. Body frames are at their centers of mass.
struct V {
  double x[3];
  __device__ double &operator[](int i) { return x[i]; }
};
__device__ V plus(V a, V b) {
  for (int i = 0; i < 3; i++)
    a[i] += b[i];
  return a;
}
__device__ V times(V a, double k) {
  for (int i = 0; i < 3; i++)
    a[i] *= k;
  return a;
}
__device__ V minusv(V a, V b) { return plus(a, times(b, -1)); }
__device__ V crossv(V a, V b) {
  return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
           a[0] * b[1] - a[1] * b[0]}};
}
__device__ double dotv(V a, V b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
struct Mat3 {
  V col[3];
};
__device__ V apply(Mat3 A, V v) {
  V x = {};
  for (int j = 0; j < 3; j++)
    x = plus(x, times(A.col[j], v[j]));
  return x;
}
__device__ Mat3 mul(Mat3 A, Mat3 B) {
  Mat3 c;
  for (int i = 0; i < 3; i++)
    c.col[i] = apply(A, B.col[i]);
  return c;
}
__device__ Mat3 tr(Mat3 A) {
  Mat3 B;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      B.col[j][i] = A.col[i][j];
  return B;
}
template <class T> __device__ V vec(const T *s) {
  return {{double(s[0]), double(s[1]), double(s[2])}};
}
template <class T> __device__ Mat3 cols(const T *s) {
  return {{vec(s), vec(s + 3), vec(s + 6)}};
}
struct GData {
  double h;
  const double *frames; // each edge: parent offset, axes, child offset, axes
                        // (column-major)
  const float *params, *state, *gravity, *force, *base;
  float *inertia, *trial;
  double *mass, *target, *bias, *external, *input, *left, *delta, *force_delta,
      *applied;
};
struct Geometry {
  V origin[nb], axis[nj], pivot[nj];
  Mat3 rot[nb];
};
__device__ void fk(Data d, GData g, const double *q, Geometry &x) {
  x.origin[0] = vec(g.base);
  x.rot[0] = cols(g.base + 3);
  for (int j = 0; j < nj; j++) {
    int b = j + 1, p = d.tree[b * 3];
    const double *f = g.frames + 24 * j;
    Mat3 U = mul(x.rot[p], cols(f + 3));
    x.axis[j] = U.col[2];
    x.pivot[j] = plus(x.origin[p], apply(x.rot[p], vec(f)));
    bool slide = d.kinds[b] == 2;
    double a = slide ? 0 : q[j], c = cos(a), s = sin(a);
    Mat3 z = {{{{c, s, 0}}, {{-s, c, 0}}, {{0, 0, 1}}}};
    x.rot[b] = mul(mul(U, z), tr(cols(f + 15)));
    x.origin[b] = minusv(plus(x.pivot[j], times(x.axis[j], slide ? q[j] : 0)),
                         apply(x.rot[b], vec(f + 12)));
  }
}
__global__ void frame_target(Data d, GData g) {
  if (threadIdx.x)
    return;
  double q[nj], v[nj];
  for (int j = 0; j < nj; j++) {
    q[j] = g.input[j] = g.state[3 * j];
    v[j] = g.input[nj + j] = g.state[3 * j + 2];
    g.bias[j] = g.external[j] = 0;
  }
  Geometry x;
  fk(d, g, q, x);
  V vel[nb] = {}, ang[nb] = {};
  double mat[nj * (nj + 1)] = {};
  for (int b = 1; b < nb; b++) {
    V Jv[nj] = {}, Jw[nj] = {}, lin = {}, alpha = {};
    for (int c = b; c > 0; c = d.tree[3 * c]) {
      int j = c - 1;
      V u = x.axis[j];
      bool slide = d.kinds[c] == 2;
      if (!slide)
        Jw[j] = u;
      Jv[j] = slide ? u : crossv(u, minusv(x.origin[b], x.pivot[j]));
      vel[b] = plus(vel[b], times(Jv[j], v[j]));
      ang[b] = plus(ang[b], times(Jw[j], v[j]));
    }
    for (int c = b; c > 0; c = d.tree[3 * c]) {
      int j = c - 1, p = d.tree[3 * c];
      V u = x.axis[j], udot = crossv(ang[p], u);
      V pivotvel =
          plus(vel[p], crossv(ang[p], minusv(x.pivot[j], x.origin[p])));
      if (d.kinds[c] == 2)
        lin = plus(lin, times(udot, v[j]));
      else {
        lin =
            plus(lin, times(plus(crossv(udot, minusv(x.origin[b], x.pivot[j])),
                                 crossv(u, minusv(vel[b], pivotvel))),
                            v[j]));
        alpha = plus(alpha, times(udot, v[j]));
      }
    }
    const float *par = g.params + 11 * b;
    Mat3 I = mul(mul(x.rot[b], cols(par + 1)), tr(x.rot[b]));
    V torque = plus(apply(I, alpha), crossv(ang[b], apply(I, ang[b])));
    V force = plus(times(vec(g.gravity), par[0]), vec(g.force + b * 3));
    for (int j = 0; j < nj; j++) {
      g.bias[j] += par[0] * dotv(Jv[j], lin) + dotv(Jw[j], torque);
      g.external[j] += dotv(Jv[j], force);
      for (int k = 0; k < nj; k++)
        mat[j * (nj + 1) + k] +=
            par[0] * dotv(Jv[j], Jv[k]) + dotv(Jw[j], apply(I, Jw[k]));
    }
  }
  for (int j = 0; j < nj; j++) {
    for (int k = 0; k < nj; k++)
      g.mass[j * nj + k] = mat[j * (nj + 1) + k];
    mat[j * (nj + 1) + nj] = g.external[j] - g.bias[j];
  }
  if (!eliminate(mat, nj, 1)) {
    failure(d);
    return;
  }
  for (int j = 0; j < nj; j++)
    g.target[j] = q[j] + g.h * v[j] + g.h * g.h * mat[j * (nj + 1) + nj];
  fk(d, g, g.target, x);
  for (int b = 1; b < nb; b++)
    for (int i = 0; i < 12; i++) {
      float t = i < 3 ? x.origin[b][i] : x.rot[b].col[i / 3 - 1][i % 3];
      g.trial[b * 12 + i] = g.inertia[b * 12 + i] = t;
    }
  for (int i = 0; i < 12; i++)
    g.trial[i] = g.inertia[i] = g.base[i];
}
extern "C" void predict(Data d, GData g, cudaStream_t s) {
  frame_target<<<1, 1, 0, s>>>(d, g);
}

__device__ double coordinate(Data d, GData g, int j) {
  const double *f = g.frames + 24 * j;
  int b = j + 1, p = d.tree[3 * b];
  Mat3 P = cols(d.pose + p * 12 + 3), C = cols(d.pose + b * 12 + 3),
       U = mul(P, cols(f + 3));
  bool slide = d.kinds[b] == 2;
  V y = slide ? minusv(plus(vec(d.pose + b * 12), apply(C, vec(f + 12))),
                       plus(vec(d.pose + p * 12), apply(P, vec(f))))
              : apply(C, vec(f + 15));
  V c0 = crossv(U.col[1], U.col[2]), c1 = crossv(U.col[2], U.col[0]),
    c2 = crossv(U.col[0], U.col[1]);
  return slide ? dotv(c2, y) / dotv(c2, U.col[2])
               : atan2(dotv(c1, y), dotv(c0, y));
}
// In affine coordinates the body mass is a constant 4x4 block times I3.
__global__ void build_mass(Data d, GData g) {
  int body = blockIdx.x, entry = threadIdx.x, a = entry / 4, k = entry % 4;
  const float *p = g.params + 11 * body;
  double value = 0;
  if (a == 0 || k == 0)
    value = a == k ? p[0] : 0;
  else
    value = (a == k ? .5 * (double(p[1]) + p[5] + p[9]) : 0) -
            p[1 + (a - 1) * 3 + k - 1];
  d.abd_mass[16 * body + entry] = value;
}
extern "C" void prepare_abd(Data d, GData g, cudaStream_t stream) {
  build_mass<<<nb, 16, 0, stream>>>(d, g);
}

// K is scratch until the actual preconditioner is assembled later this outer.
__global__ void gram_inverse(Data d) {
  __shared__ double aug[nj * 2 * nj];
  int entry = threadIdx.x, i = entry / nj, j = entry % nj;
  if (i < nj) {
    double x = 0;
    for (int r = 0; r < rb; ++r)
      x += d.J[r * nj + i] * d.J[r * nj + j];
    aug[i * 2 * nj + j] = x;
    aug[i * 2 * nj + nj + j] = double(i == j);
  }
  __syncthreads();
  eliminate_block<nj, nj>(aug, d);
  if (i < nj)
    d.K[entry] = aug[i * 2 * nj + nj + j];
}
__global__ void left_inverse(Data d, GData g) {
  int entry = blockIdx.x * blockDim.x + threadIdx.x;
  if (entry >= rb * nj)
    return;
  int row = entry / nj, j = entry % nj;
  double x = 0;
  for (int k = 0; k < nj; ++k)
    x += d.J[row * nj + k] * d.K[k * nj + j];
  g.left[entry] = x;
}

__global__ void project_inertia(Data d, GData g) {
  // A block owns a joint row. Reuse each mass-weighted term across all
  // nine columns while retaining the same FP64 accumulation order.
  __shared__ double weighted[(rb - 12) * 4], physical[rb * nj], disp[rb],
      dq[nj];
  int j = blockIdx.x, lane = threadIdx.x;
  for (int t = lane; t < (rb - 12) * 4; t += blockDim.x) {
    int i = 12 + t / 4, a = t % 4;
    weighted[t] =
        d.phys[i * nj + j] * d.abd_mass[16 * (i / 12) + 4 * ((i % 12) / 3) + a];
  }
  for (int t = lane; t < rb * nj; t += blockDim.x)
    physical[t] = d.phys[t];
  if (lane < rb)
    disp[lane] = double(g.inertia[lane]) - d.pose[lane];
  if (lane < nj) {
    double diff = g.target[lane] - coordinate(d, g, lane);
    dq[lane] = d.kinds[lane + 1] == 2 ? diff : atan2(sin(diff), cos(diff));
  }
  __syncthreads();
  // A separate lane computes the RHS, using the same weighted coefficients.
  if (lane <= nj) {
    double sum = 0;
    for (int i = 12; i < rb; ++i)
      for (int a = 0; a < 4; ++a) {
        int r = (i / 12) * 12 + i % 3 + 3 * a;
        sum += weighted[4 * (i - 12) + a] *
               (lane == nj ? disp[r] : physical[r * nj + lane]);
      }
    if (lane < nj)
      g.delta[j * nj + lane] = (g.mass[j * nj + lane] - sum) / (g.h * g.h);
    else {
      double rhs = 0;
      for (int k = 0; k < nj; ++k)
        rhs += g.mass[j * nj + k] * dq[k];
      g.force_delta[j] = (rhs - sum) / (g.h * g.h);
    }
  }
}
__global__ void adjust_robot(Data d, GData g) {
  int i = blockIdx.x, k = threadIdx.x;
  double delta = 0;
  for (int j = 0; j < nj; j++)
    delta += g.left[i * nj + j] * g.delta[j * nj + k];
  g.applied[i * nj + k] = delta;
  d.AJ[i * nj + k] += delta;
  if (k == 0) {
    double rhs = 0;
    for (int j = 0; j < nj; j++)
      rhs += g.left[i * nj + j] * g.force_delta[j];
    const_cast<float *>(d.rhs)[d.ns + i] += float(rhs);
  }
}
