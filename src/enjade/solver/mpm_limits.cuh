// Local unilateral rows for analytic planes and inter-fragment contacts.
// For mixed geometry a second ordinary DAT search verifies the new chord
// and accepts rigid and joint motion together with its remaining grid motion.
namespace {
struct Limits {
  int cap, surface, planes, stride, n, fields, capacity, normal_stride, live,
      pairs, thick;
  float h, gamma;
  int *mapped, *labels, *ints, *head, *owner, *next;
  unsigned *reach;
  float *extent;
  float *w, *alpha, *plane, *scalars, *normal, *coeff;
  Vec *q, *delta;
  int *status;
  int *map, *material;
  Vec *particles;
  int count;
  int *ids, *layout, *parent, *state;
  int flags;
  float *mass, *residual;
  Vec *velocity;
  float dt;
  Vec gravity;
  int *adjacent, *roots, *control;
  int workers;
};
D float radius(Limits a, int i) {
  return a.scalars[a.ints[a.thick] + a.cap + i];
}
D float support(Limits a, int i, Vec n, float direction, float bound = 1) {
  float closing = 0;
  LOOP(int j = 0; j < 4; j++) {
    int k = 4 * i + j, id = a.mapped[k];
    if (id < 0)
      continue;
    float c = direction * a.w[k] * dot(n, a.delta[id]);
    if (c > 0) {
      closing += c;
      if (bound < 1)
        atomicMin((unsigned *)(a.alpha + id), __float_as_uint(bound));
    }
  }
  return closing;
}
D float limit_step(float gap, float closing, float gamma) {
  if (!(closing > 0 && gap < closing))
    return 1;
  float f = __fdiv_rd(fmaxf(gap, 0), closing);
  return fmaxf(0, fminf(f * gamma, f - 1e-3f));
}
__global__ void plane_limits(Limits a) {
  int i = tid();
  if (i >= a.surface)
    return;
  Vec q = a.q[a.cap + i];
  for (int j = 0; j < a.planes; j++) {
    float *row = a.plane + j * a.stride;
    Vec n = {{row[0], row[1], row[2]}};
    float gap = -row[7] - radius(a, i);
    LOOP(int k = 0; k < 3; k++) gap = __fmaf_rd(n[k], q[k], gap);
    if (gap < 0) {
      // Preserve the native infeasible-anchor rule on its full stencil,
      // including opening directions, for a negative initial clearance.
      LOOP(int k = 0; k < 4; k++) {
        int node = a.mapped[4 * i + k];
        if (node >= 0)
          atomicMin((unsigned *)(a.alpha + node), 0u);
      }
      continue;
    }
    // Reject only closing contributors, never the opening support.
    float closing = support(a, i, n, -1);
    float b = limit_step(gap, closing, a.gamma);
    if (b < 1)
      support(a, i, n, -1, b);
  }
}
// Interior material points follow the trilinear grid map. Limit this
// same chord, including increments already accepted by previous sweeps.
__global__ void interior_planes(Limits a) {
  int p = tid();
  if (p >= a.count)
    return;
  Vec r, x = a.particles[p];
  int base;
  if (!lattice(x, a.n, a.h, 0, base, r)) {
    atomicOr(a.status + 2, 64);
    return;
  }
  if (a.material)
    base += a.material[p] * cube(a.n);
  for (int j = 0; j < a.planes; j++) {
    float *row = a.plane + j * a.stride;
    Vec n = {{row[0], row[1], row[2]}};
    float gap = dot(n, x) - row[7], closing = 0;
    int nodes[8];
    float weights[8];
    LOOP(int k = 0; k < 8; k++) {
      int id = base + offset3(k, a.n), i = a.map[id];
      nodes[k] = i;
      weights[k] = 0;
      if (i < 0)
        continue;
      float w = shape(r, k);
      Vec start = lattice_pos(id, a.n, a.h);
      LOOP(int b = 0; b < 3; b++) gap += w * n[b] * (a.q[i][b] - start[b]);
      weights[k] = -w * dot(n, a.delta[i]);
      closing += fmaxf(0, weights[k]);
    }
    float f = limit_step(gap, closing, a.gamma);
    if (f < 1)
      LOOP(int k = 0; k < 8; k++)
    if (weights[k] > 0)
      atomicMin((unsigned *)(a.alpha + nodes[k]), __float_as_uint(f));
  }
}
__global__ void mesh_limits(Limits a) {
  int count = a.ints[a.live];
  if (count < 0 || count > a.capacity) {
    if (!tid())
      atomicOr(a.status + 2, 32);
    return;
  }
  for (int idx = tid(); idx < count; idx += gridDim.x * blockDim.x) {
    int *pair = a.ints + a.ints[a.pairs] + 5 * idx;
    float *row = a.coeff + 8 * idx, *g = a.normal + a.normal_stride * idx;
    Vec n = {{g[0], g[1], g[2]}};
    for (int h = 0; h < (*pair ? 4 : 3); h++) {
      int l = *pair ? h / 2 : 0, r = *pair ? 2 + h % 2 : 1 + h;
      int p = pair[1 + l] - a.cap, q = pair[1 + r] - a.cap;
      bool left = (unsigned)p < a.surface, right = (unsigned)q < a.surface;
      if (!left && !right)
        continue;
      float cl = left ? support(a, p, n, -1) : fmaxf(0, -row[4 + l]);
      float cr = right ? support(a, q, n, 1) : fmaxf(0, -row[4 + r]);
      float b = limit_step(row[h], cl + cr, a.gamma);
      if (b < 1) {
        if (left)
          support(a, p, n, -1, b);
        if (right)
          support(a, q, n, 1, b);
      }
    }
  }
}
__global__ void index_fields(Limits a) {
  int i = tid();
  if (i >= a.surface)
    return;
  Vec q = a.q[a.cap + i], extent = {};
  int key = 0;
  LOOP(int k = 0; k < 3; k++)
  key = key * a.n + max(0, min(a.n - 1, int(q[k] / a.h)));
  // Each unordered contact writes both endpoints. Query from the
  // lower field only, and skip cells with no strictly higher field.
  // Field zero is never a candidate, but still publishes its own extent.
  int field = a.labels[i];
  if (field > 0) {
    atomicMax(a.owner + key, field);
    a.next[i] = atomicExch(a.head + key, i);
  }
  LOOP(int j = 0; j < 4; j++) {
    int at = 4 * i + j, b = a.mapped[at];
    if (b >= 0)
      LOOP(int k = 0; k < 3; k++) extent[k] += fabsf(a.w[at] * a.delta[b][k]);
  }
  publish_extent(a, i, radius(a, i) + sqrtf(dot(extent, extent)));
}
__global__ void pair_limits(Limits a) {
  int p = tid();
  if (p >= a.surface || a.labels[p] == a.fields - 1)
    return;
  int n = a.n;
  Vec x = a.q[a.cap + p];
  int lo[3], hi[3];
  field_box(a, x, p, lo, hi);
  for (int i = lo[0]; i <= hi[0]; i++)
    for (int j = lo[1]; j <= hi[1]; j++)
      for (int k = lo[2]; k <= hi[2]; k++) {
        int cell = (i * n + j) * n + k;
        if (a.owner[cell] <= a.labels[p])
          continue;
        for (int q = a.head[cell]; q >= 0; q = a.next[q]) {
          if (a.labels[q] <= a.labels[p])
            continue;
          Vec d;
          LOOP(int b = 0; b < 3; b++) d[b] = x[b] - a.q[a.cap + q][b];
          float d2 = dot(d, d), reach = __fadd_ru(a.extent[p], a.extent[q]);
          if (d2 > reach * reach || bonded(a.adjacent, p, q))
            continue;
          if (!(d2 > 0)) {
            atomicOr(a.status + 2, 32);
            continue;
          }
          float dist = sqrtf(d2);
          Vec axis = scaled(d, 1 / dist);
          // Preserve subtraction order for unequal radii after relabeling.
          float gap = dist - radius(a, min(p, q)) - radius(a, max(p, q));
          float closing = support(a, p, axis, -1) + support(a, q, axis, 1);
          float b = limit_step(gap, closing, a.gamma);
          if (b < 1) {
            support(a, p, axis, -1, b);
            support(a, q, axis, 1, b);
          }
        }
      }
}
// In free flight the translation nullspace of the elastic energy
// has a known solution from total momentum. Four-node G2P and the
// center-based inertia map have different lumping. Constrain their
// translation mode before DAT accepts the new grid chord.
D bool has_external_rows(Limits a) {
  return (a.control && a.control[1]) || (a.capacity && a.ints[a.live]);
}
// A full warp often contains only one field. Combine its contributions
// before touching the ten shared words. Mixed and tail warps use atomics.
D float moment_sum(float v, bool coherent) {
  if (coherent)
    LOOP(int j = 16; j > 0; j /= 2) v += __shfl_down_sync(0xffffffff, v, j);
  return v;
}
template <bool moments> __global__ void relift(Limits a) {
  int i = tid();
  if (moments && i < a.layout[0] && !a.state[a.state[a.flags] + i])
    atomicExch(a.parent + a.fields, 1);
  if (i >= a.surface)
    return;
  Vec d = {};
  LOOP(int j = 0; j < 4; j++) {
    int at = 4 * i + j, k = a.mapped[at];
    if (k >= 0)
      LOOP(int b = 0; b < 3; b++) d[b] += a.w[at] * a.delta[k][b];
  }
  a.delta[a.cap + i] = d;
  if (!moments || has_external_rows(a))
    return;
  float m = a.mass[i], r = radius(a, i);
  int field = a.labels[i];
  float *row = a.residual + 10 * field;
  bool coherent = false;
  if ((i | 31) < a.surface) {
    int first = __shfl_sync(0xffffffff, field, 0);
    coherent = __all_sync(0xffffffff, first == field);
  }
  bool emit = !coherent || !(i % 32);
  float ms = moment_sum(m, coherent);
  if (emit)
    atomicAdd(row, ms);
  LOOP(int b = 0; b < 3; b++) {
    float x = a.particles[i][b], now = a.q[a.cap + i][b];
    float pred = a.dt * (a.velocity[i][b] + a.dt * a.gravity[b]);
    float value = moment_sum(m * (pred - ((now - x) + d[b])), coherent);
    if (emit)
      atomicAdd(row + 1 + b, value);
    // Sweep bounds include the incoming ballistic impulse path.
    float lo = fminf(fminf(x, x + pred), fminf(now, now + d[b])) - r;
    float hi = fmaxf(fmaxf(x, x + pred), fmaxf(now, now + d[b])) + r;
    unsigned lower = __float_as_uint(fmaxf(lo, 0)),
             upper = __float_as_uint(fmaxf(hi, 0));
#if __CUDA_ARCH__ >= 800
    if (coherent) {
      lower = __reduce_min_sync(0xffffffff, lower);
      upper = __reduce_max_sync(0xffffffff, upper);
    }
#else
    if (!emit) {
      atomicMin((unsigned *)(row + 4 + b), lower);
      atomicMax((unsigned *)(row + 7 + b), upper);
    }
#endif
    if (emit) {
      atomicMin((unsigned *)(row + 4 + b), lower);
      atomicMax((unsigned *)(row + 7 + b), upper);
    }
  }
}
__global__ void apply_limits(Limits a) {
  int i = tid();
  if (i < a.cap)
    a.delta[i] = scaled(a.delta[i], a.alpha[i]);
  if (!a.parent || i >= a.fields)
    return;
  if (!i)
    a.parent[a.fields] = has_external_rows(a);
  a.parent[i] = a.roots ? a.roots[i] : i;
  LOOP(int j = 0; j < 10; j++)
  a.residual[10 * i + j] = j >= 4 && j <= 6 ? INFINITY : 0.f;
}
// Fields occupy distinct grids. Their number is small compared with
// the node count. A mass-weighted common translation leaves all relative
// chords unchanged within each interacting set.
__global__ void field_islands(Limits a) {
  if (tid() || a.parent[a.fields])
    return;
  float limit = 0;
  for (int i = 0; i < a.fields; i++) {
    float *r = a.residual + 10 * i;
    if (r[0] > 0)
      LOOP(int j = 1; j <= 3; j++) limit = fmaxf(limit, fabsf(r[j] / r[0]));
  }
  // Every merged correction is a convex combination of the initial
  // corrections. Using the maximum gives a conservative swept bound.
  for (int i = 0; i < a.fields; i++) {
    float *r = a.residual + 10 * i;
    if (!r[0])
      continue;
    for (int j = 0; j < i; j++) {
      float *s = a.residual + 10 * j;
      bool overlap = s[0] > 0;
      LOOP(int b = 0; b < 3; b++)
      overlap &=
          fmaxf(r[4 + b], s[4 + b]) <= fminf(r[7 + b], s[7 + b]) + 2 * limit;
      if (!overlap)
        continue;
      int u = i, v = j;
      while (a.parent[u] != u)
        u = a.parent[u];
      while (a.parent[v] != v)
        v = a.parent[v];
      a.parent[max(u, v)] = min(u, v);
    }
  }
  for (int i = 0; i < a.fields; i++) {
    int k = a.parent[i];
    if (k != i) {
      k = a.parent[k];
      a.parent[i] = k;
      LOOP(int j = 0; j < 4; j++)
      a.residual[10 * k + j] += a.residual[10 * i + j];
    }
  }
}
// All mapped nodes of a sample belong to the same field. The
// interpolation weights sum to one, so translating the lifted chord
// requires the same offset. Never translate when a node is fixed.
__global__ void field_translate(Limits a) {
  int i = tid();
  if (a.parent[a.fields])
    return;
  if (i < a.layout[0]) {
    float *r = a.residual + 10 * a.parent[a.ids[i] / cube(a.n)];
    if (r[0] > 0)
      LOOP(int j = 0; j < 3; j++) a.delta[i][j] += r[1 + j] / r[0];
  }
  if (i < a.surface) {
    float *r = a.residual + 10 * a.parent[a.labels[i]];
    if (r[0] > 0)
      LOOP(int j = 0; j < 3; j++) a.delta[a.cap + i][j] += r[1 + j] / r[0];
  }
}
} // namespace
extern "C" int mpm_limits(const void *ptr, int size, cudaStream_t s) {
  if (size != sizeof(Limits))
    return cudaErrorInvalidValue;
  Limits a = *static_cast<const Limits *>(ptr);
  int b = (a.cap + 127) / 128, p = (a.surface + 127) / 128;
  reset_bounds<<<b, 128, 0, s>>>(a.alpha, a.cap, 1);
  if (a.planes)
    plane_limits<<<p, 128, 0, s>>>(a);
  if (a.planes && a.count)
    interior_planes<<<(a.count + 127) / 128, 128, 0, s>>>(a);
  if (a.capacity)
    mesh_limits<<<a.workers, 128, 0, s>>>(a);
  if (a.labels) {
    auto e = cudaMemsetAsync(a.head, 0xff, 4 * a.n * a.n * a.n, s);
    if (e)
      return e;
    e = cudaMemsetAsync(a.owner, 0xff, 4 * a.n * a.n * a.n, s);
    if (e)
      return e;
    e = cudaMemsetAsync(a.reach, 0, 4, s);
    if (e)
      return e;
    index_fields<<<p, 128, 0, s>>>(a);
    pair_limits<<<p, 128, 0, s>>>(a);
  }
  apply_limits<<<max(b, (a.fields + 127) / 128), 128, 0, s>>>(a);
  if (a.parent) {
    relift<true><<<max(p, b), 128, 0, s>>>(a);
    field_islands<<<1, 1, 0, s>>>(a);
    field_translate<<<max(p, b), 128, 0, s>>>(a);
  } else
    relift<false><<<p, 128, 0, s>>>(a);
  return cudaGetLastError();
}
