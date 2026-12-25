// Sparse stable-solid transfer. Grid ids are ordered (field,x,y,z) so
// the plane assembler can still binary-search the upper triangle.
// Include from mpm_grid.cu after all algebra helpers.
namespace {
struct Transfer {
  int n, count, surface, cap, fields, boundary, flags, mass, particle, fem,
      bodies;
  float h, dt, hardening;
  Vec gravity;
  Vec *x, *v;
  Mat *F, *G;
  float *m, *vol, *jp, *centers, *grid_mass;
  Vec *target, *grid_v, *pos, *world_target, *velocity, *initial;
  int *ids, *map, *layout, *ints, *status, *solver_status, *embedding, *mapped,
      *labels, *skin;
  float *scalars, *weights, *loaded;
  unsigned *mask;
  int *prefix, *scan;
  int *head, *owner, *next, *degree;
  unsigned *reach;
  float *extent;
  Vec *impact;
  float radius;
  int *bins, *starts, *order, *slot;
  float contact_young;
  Vec *delta;
  int *penetrations, *valence;
  Vec *correction;
  int *adjacent;
};
// Packed CSR. Uncut material neighbours carry elastic traction instead
// of unilateral fracture-face contact. A severed link is removed here too.
D bool bonded(const int *adjacent, int p, int q) {
  if (!adjacent)
    return false;
  for (int i = adjacent[p]; i < adjacent[p + 1]; i++)
    if (adjacent[i] == q)
      return true;
  return false;
}
D int cube(int n) { return n * n * n; }
D int offset3(int c, int n) {
  return ((c >> 2) * n + ((c >> 1) & 1)) * n + (c & 1);
}
D float shape(Vec r, int c) {
  return (c & 4 ? r[0] : 1 - r[0]) * (c & 2 ? r[1] : 1 - r[1]) *
         (c & 1 ? r[2] : 1 - r[2]);
}
D bool lattice(Vec x, int n, float h, float shift, int &base, Vec &r) {
  base = 0;
  LOOP(int j = 0; j < 3; ++j) {
    float u = x[j] / h - shift;
    if (!(u >= 0 && u < n - 1))
      return false;
    int b = int(u);
    base = base * n + b;
    r[j] = u - b;
  }
  return true;
}
D Vec lattice_pos(int i, int n, float h) {
  return {{h * ((i / (n * n)) % n), h * ((i / n) % n), h * (i % n)}};
}
__global__ void clear_previous(Transfer a) {
  int i = tid();
  if (i >= a.cap)
    return;
  int id = a.ids[i];
  a.ids[i] = -1;
  if (id < 0)
    return;
  int n = a.n, m = n - 1, f = id / cube(n), x = id / (n * n) % n,
      y = id / n % n, z = id % n;
  a.map[id] = -1;
  a.grid_mass[id] = 0;
  if (x < m && y < m && z < m) {
    int c = ((f * m + x) * m + y) * m + z;
    LOOP(int j = 0; j < 23; j++) a.centers[23 * c + j] = 0;
  }
}
// Cross-field particle contact. Build one spatial hash over all fragments.
// Each undirected pair contributes equal and opposite impulses. Degree
// weighting is symmetric, so a high-valence contact cannot amplify energy.
// Cell ownership changes monotonically from empty (-1) to one field
// and then to mixed (-2). A mixed cell must always walk the list, even
// when its most recent entry belongs to the querying particle's field.
template <class A> D void insert_particle(A a, int key, int p) {
  int label = a.labels[p];
  int old = atomicCAS(a.owner + key, -1, label);
  if (old >= 0 && old != label)
    atomicExch(a.owner + key, -2);
  a.next[p] = atomicExch(a.head + key, p);
}
template <class A> D int other_fields(A a, int key, int label) {
  int field = a.owner[key];
  return field == -1 || field == label ? -1 : a.head[key];
}
// Project an expanded sphere onto the hash axes. A contact needs
// distance <= r_p+r_q plus the sum of their maximum closing motions.
// Pad for FP32 norm/projection roundoff and round cell bounds outwards.
template <class A> D void publish_extent(A a, int p, float r) {
  float bound = __fmul_ru(r, 1.0f + 16 * FLT_EPSILON);
  a.extent[p] = bound;
  atomicMax(a.reach, __float_as_uint(bound));
}
template <class A> D void field_box(A a, Vec x, int p, int *lo, int *hi) {
  float r = __fadd_ru(a.extent[p], __uint_as_float(*a.reach));
  LOOP(int b = 0; b < 3; b++) {
    float left = __fdiv_rd(__fsub_rd(x[b], r), a.h);
    float right = __fdiv_ru(__fadd_ru(x[b], r), a.h);
    lo[b] = int(fminf(a.n - 1, fmaxf(0, left)));
    hi[b] = int(fminf(a.n - 1, fmaxf(0, right)));
  }
}
__global__ void index_contacts(Transfer a) {
  int p = tid();
  if (p >= a.count)
    return;
  Vec x = a.x[p];
  Vec r;
  int key;
  if (!lattice(x, a.n, a.h, 0, key, r)) {
    atomicOr(a.status, 1);
    return;
  }
  insert_particle(a, key, p);
  float reach = a.radius * cbrtf(a.vol[p]) + a.dt * sqrtf(dot(a.v[p], a.v[p]));
  publish_extent(a, p, reach);
}
// Backward Euler for a critically damped normal spring, from rest after
// inelastic arrest. Target the same net displacement in all outer sweeps.
D float separation(Transfer a, int p, int q, float radius, float other,
                   float gap) {
  float r = fminf(radius, other);
  float k = a.contact_young * CUDART_PI_F * r * r / (radius + other);
  float reduced = 1.f / (1.f / a.m[p] + 1.f / a.m[q]);
  float time = a.dt + sqrtf(reduced / k);
  return (-gap / time) * (a.dt / time);
}

template <bool project> __global__ void field_contacts(Transfer a) {
  int p = tid();
  if (p >= a.count || *a.status)
    return;
  Vec x = a.x[p], v = a.v[p], dv = {};
  int n = a.n;
  int lo[3], hi[3];
  field_box(a, x, p, lo, hi);
  int count = 0, overlaps = 0;
  float radius = a.radius * cbrtf(a.vol[p]);
  for (int i = lo[0]; i <= hi[0]; i++)
    for (int j = lo[1]; j <= hi[1]; j++)
      for (int k = lo[2]; k <= hi[2]; k++)
        for (int q = other_fields(a, (i * n + j) * n + k, a.labels[p]); q >= 0;
             q = a.next[q]) {
          if (a.labels[p] == a.labels[q] || bonded(a.adjacent, p, q))
            continue;
          Vec d, rel;
          LOOP(int b = 0; b < 3; b++) {
            d[b] = x[b] - a.x[q][b];
            rel[b] = v[b] - a.v[q][b];
          }
          float dist = sqrtf(dot(d, d));
          if (dist <= 0) {
            atomicOr(a.status, 1024);
            return;
          }
          float other = a.radius * cbrtf(a.vol[q]);
          float span = radius + other;
          float gap = a.contact_young ? dist - span : dist - radius - other;
          float target = -fmaxf(0, gap) / a.dt;
          if (gap < 0 && a.contact_young) {
            overlaps++;
            target = separation(a, p, q, radius, other, gap);
          }
          float closing = target - dot(d, rel) / dist;
          if (closing <= 0)
            continue;
          count++;
          if (project) {
            float gain = a.m[q] / (a.m[p] + a.m[q]) * closing /
                         (dist * max(a.degree[p], a.degree[q]));
            LOOP(int b = 0; b < 3; b++) dv[b] += d[b] * gain;
          }
        }
  if (project) {
    LOOP(int b = 0; b < 3; b++) a.impact[p][b] = v[b] + dv[b];
  } else {
    a.degree[p] = count;
    if (a.penetrations)
      a.penetrations[p] = overlaps;
  }
}

// Count-sort indices by the low corner of their center stencil. Leave
// particle storage, contact IDs and every history array in material order.
__global__ void bin_particles(Transfer a) {
  int p = tid();
  if (p >= a.count)
    return;
  int n = a.n, m = n - 1, base, f = a.labels ? a.labels[p] : 0;
  Vec r;
  if (!lattice(a.x[p], m, a.h, .5f, base, r)) {
    atomicOr(a.status, 1);
    a.slot[p] = -1;
    return;
  }
  int b = base + f * cube(m);
  a.slot[p] = atomicAdd(a.bins + b + 1, 1);
  LOOP(int corner = 0; corner < 8; corner++) {
    float w = shape(r, corner);
    if (w == 0)
      continue;
    int c = base + offset3(corner, m);
    if (atomicAdd(a.centers + 23 * (f * cube(m) + c), w * a.m[p]) == 0) {
      int node = f * cube(n) + (c / (m * m) * n + c / m % m) * n + c % m;
      LOOP(int j = 0; j < 8; j++) {
        int id = node + offset3(j, n);
        atomicOr(a.mask + id / 32, 1u << (id % 32));
      }
    }
  }
}
__global__ void order_particles(Transfer a) {
  int p = tid();
  if (p >= a.count || a.slot[p] < 0)
    return;
  int m = a.n - 1, b;
  Vec r;
  if (!lattice(a.x[p], m, a.h, .5f, b, r))
    return;
  if (a.labels)
    b += a.labels[p] * cube(m);
  a.order[a.starts[b] + a.slot[p]] = p;
}
__global__ void gather_centers(Transfer a) {
  int i = tid() / 32, lane = threadIdx.x % 32;
  if (i >= a.layout[0])
    return;
  int id = a.ids[i], n = a.n, m = n - 1, f = id / cube(n);
  int x = id / (n * n) % n, y = id / n % n, z = id % n;
  if (x >= m || y >= m || z >= m)
    return;
  int c = (x * m + y) * m + z, cell = f * cube(m) + c;
  float *q = a.centers + 23 * cell;
  if (!q[0])
    return;
  Vec center = lattice_pos(c, m, a.h);
  LOOP(int j = 0; j < 3; j++) center[j] += .5f * a.h;
  float sum[23] = {};
#pragma unroll 1
  for (int k = 0; k < 8; k++) {
    if (x < (k >> 2) || y < ((k >> 1) & 1) || z < (k & 1))
      continue;
    int b = cell - offset3(k, m);
    int end = a.starts[b + 1];
    for (int at = a.starts[b] + lane; at < end; at += 32) {
      int p = a.order[at];
      Vec pos = a.x[p], d, r;
      LOOP(int j = 0; j < 3; j++) {
        float u = pos[j] / a.h - .5f;
        r[j] = u - int(u);
        d[j] = center[j] - pos[j];
      }
      float w = shape(r, k), wm = w * a.m[p], wv = w * a.vol[p];
      Mat F = a.F[p], G = a.G[p], B = mul(F, transpose(F));
      float J = dot(F[0], cof(F)[0]);
      float E = a.hardening ? expf(a.hardening * (1.f - a.jp[p])) : 1.f;
      if (!isfinite(J) || fabsf(J) >= 1e10f || !isfinite(E)) {
        atomicOr(a.status, 4);
        continue;
      }
      Vec v = a.impact ? a.impact[p] : a.v[p];
      sum[1] += wv;
      LOOP(int j = 0; j < 3; j++) {
        sum[2 + j] += wm * (v[j] + dot(G[j], d));
        LOOP(int t = 0; t < 3; t++) {
          sum[5 + 3 * j + t] += wm * G[j][t];
          if (t >= j)
            sum[14 + 3 * j + t] += wv * E * B[j][t];
        }
      }
      sum[17] += wv * E * J;
      sum[20] += wv * E * J * J;
    }
  }
  LOOP(int k = 16; k > 0; k /= 2)
  LOOP(int j = 1; j < 23; j++)
  sum[j] += __shfl_down_sync(0xffffffff, sum[j], k);
  if (!lane)
    LOOP(int j = 1; j < 23; j++) q[j] = sum[j];
}

__global__ void scatter_particles(Transfer a) {
  int p = tid();
  if (p >= a.count)
    return;
  int n = a.n, m = n - 1, f = a.labels ? a.labels[p] : 0, base;
  Vec r, x = a.x[p];
  if (!lattice(x, m, a.h, .5f, base, r)) {
    atomicOr(a.status, 1);
    return;
  }
  Mat F = a.F[p], G = a.G[p], B = mul(F, transpose(F));
  float J = dot(F[0], cof(F)[0]);
  if (!isfinite(J) || fabsf(J) >= 1e10f) {
    atomicOr(a.status, 4);
    return;
  }
  // Weight the energy and both derivatives by the same hardening
  // multiplier. Plastic volume and nodal inertia use unmodified volumes.
  float E = a.hardening ? expf(a.hardening * (1.f - a.jp[p])) : 1.f;
  if (!isfinite(E)) {
    atomicOr(a.status, 4);
    return;
  }
  Vec v = a.impact ? a.impact[p] : a.v[p];
  LOOP(int corner = 0; corner < 8; corner++) {
    float w = shape(r, corner);
    if (w == 0)
      continue;
    int c = base + offset3(corner, m);
    float *q = a.centers + 23 * (f * cube(m) + c);
    float wm = w * a.m[p], wv = w * a.vol[p];
    if (atomicAdd(q, wm) == 0) {
      int node = f * cube(n) + (c / (m * m) * n + c / m % m) * n + c % m;
      LOOP(int j = 0; j < 8; j++) {
        int id = node + offset3(j, n);
        atomicOr(a.mask + id / 32, 1u << (id % 32));
      }
    }
    atomicAdd(q + 1, wv);
    Vec d = lattice_pos(c, m, a.h);
    LOOP(int j = 0; j < 3; j++) d[j] = d[j] + .5f * a.h - x[j];
    LOOP(int j = 0; j < 3; j++) {
      atomicAdd(q + 2 + j, wm * (v[j] + dot(G[j], d)));
      LOOP(int k = 0; k < 3; k++) {
        atomicAdd(q + 5 + 3 * j + k, wm * G[j][k]);
        if (k >= j)
          atomicAdd(q + 14 + 3 * j + k, wv * E * B[j][k]);
      }
    }
    atomicAdd(q + 17, wv * E * J);
    atomicAdd(q + 20, wv * E * J * J);
  }
}
__global__ void words(Transfer a, int count) {
  int i = tid();
  if (i < count)
    a.prefix[i + 1] = __popc(a.mask[i]);
}
__global__ void compact_nodes(Transfer a, int count) {
  int i = tid();
  if (i == 0) {
    int live = a.scan[count];
    if (live > a.cap) {
      atomicOr(a.status, 512);
      atomicOr(a.solver_status + 2, 64);
    }
    a.layout[0] = min(live, a.cap);
    a.layout[1] = a.layout[0] + a.fem;
    a.layout[2] = a.layout[1] + 2 * a.bodies;
  }
  if (i >= count)
    return;
  unsigned word = a.mask[i];
  int rank = a.scan[i];
  while (word && rank < a.cap) {
    int id = 32 * i + __ffs(word) - 1;
    a.ids[rank] = id;
    a.map[id] = rank++;
    word &= word - 1;
  }
}
__global__ void grid_nodes(Transfer a) {
  int i = tid();
  if (i >= a.cap)
    return;
  int id = a.ids[i], n = a.n, m = n - 1;
  Vec vel = {}, q = {};
  float mass = 0;
  bool free = false;
  if (id >= 0) {
    int x = id / (n * n) % n, y = id / n % n, z = id % n, f = id / cube(n);
    q = lattice_pos(id, n, a.h);
    free =
        min(min(x, y), z) >= a.boundary && max(max(x, y), z) < n - a.boundary;
    LOOP(int j = 0; j < 8; j++) {
      int u = x - (j >> 2), v = y - ((j >> 1) & 1), w = z - (j & 1);
      if ((unsigned)u >= m || (unsigned)v >= m || (unsigned)w >= m)
        continue;
      float *row = a.centers + 23 * (((f * m + u) * m + v) * m + w);
      mass += row[0] * .125f;
      Vec d = scaled(sign(j), .5f * a.h);
      LOOP(int k = 0; k < 3; k++) {
        float s = row[2 + k];
        LOOP(int b = 0; b < 3; b++) s += row[5 + 3 * k + b] * d[b];
        vel[k] += .125f * s;
      }
    }
    if (!(mass > 0))
      atomicOr(a.status, 512);
    a.grid_mass[id] = mass;
    LOOP(int k = 0; k < 3; k++)
    vel[k] = vel[k] / fmaxf(mass, 1e-30f) + a.dt * a.gravity[k];
    a.target[id] = vel;
  }
  a.ints[a.ints[a.flags] + i] = free;
  a.scalars[a.ints[a.mass] + i] = mass;
  a.pos[i] = a.world_target[i] = q;
  LOOP(int k = 0; k < 3; k++)
  a.velocity[i][k] = free ? vel[k] - a.dt * a.gravity[k] : 0;
}
template <bool finish> __global__ void surface_nodes(Transfer a) {
  int p = tid();
  if (finish && p < a.layout[0]) {
    int id = a.ids[p];
    Vec q = lattice_pos(id, a.n, a.h);
    LOOP(int k = 0; k < 3; k++) a.grid_v[id][k] = (a.pos[p][k] - q[k]) / a.dt;
  }
  if (finish && !p && a.solver_status[2])
    atomicOr(a.status, 256);
  if (p >= a.surface)
    return;
  int vertex = p + a.cap;
  Vec v = {};
  bool live = false;
  LOOP(int j = 0; j < 4; j++) {
    int at = 4 * p + j, id = a.embedding[at];
    if (!finish && a.skin) {
      id += a.skin[p] * cube(a.n);
      a.embedding[at] = id;
    }
    float w = a.weights[at];
    int i = w ? a.map[id] : -1;
    if (!finish)
      a.mapped[at] = i;
    if (i < 0)
      continue;
    if (finish) {
      Vec q = lattice_pos(id, a.n, a.h);
      LOOP(int k = 0; k < 3; k++) v[k] += w * (a.pos[i][k] - q[k]);
    } else if (a.ints[a.ints[a.flags] + i]) {
      if (a.penetrations && a.penetrations[p])
        atomicAdd(a.valence + i, a.penetrations[p]);
      live = true;
      LOOP(int k = 0; k < 3; k++) v[k] += w * a.target[id][k];
    }
  }
  if (finish) {
    Vec q = a.initial[p];
    LOOP(int k = 0; k < 3; k++)
    if (fabsf(a.pos[vertex][k] - q[k] - v[k]) >
        fmaxf(2e-5f * a.h, 16 * 1.1920928955078125e-7f * (fabsf(q[k]) + a.h)))
      atomicOr(a.status, 128);
  } else {
    a.initial[p] = a.pos[vertex];
    a.ints[a.ints[a.flags] + vertex] = live;
    LOOP(int k = 0; k < 3; k++)
    a.velocity[vertex][k] = v[k] - a.dt * a.gravity[k];
  }
}
// Inverse-mass contact projection on the independent DOFs. Bound the
// Jacobi row sum by the number of incident rows per free node. Read
// proposed motion from delta and accumulate into disjoint scratch.
template <bool apply>
D float normal_row(Transfer a, int p, Vec n, float sign, float &relative,
                   float impulse = 0) {
  float denom = 0;
  LOOP(int j = 0; j < 4; j++) {
    int at = 4 * p + j, i = a.mapped[at];
    if (i < 0 || !a.ints[a.ints[a.flags] + i])
      continue;
    float w = sign * a.weights[at], scale = w / a.grid_mass[a.ids[i]];
    if (apply) {
      LOOP(int b = 0; b < 3; b++)
      atomicAdd(&a.correction[i][b], impulse * scale * n[b]);
    } else {
      relative += w * dot(n, a.delta[i]);
      denom += w * scale * a.valence[i];
    }
  }
  return denom;
}
__global__ void recover_fields(Transfer a) {
  int p = tid();
  if (p >= a.count || *a.status || !a.penetrations[p])
    return;
  Vec x = a.x[p];
  int n = a.n, lo[3], hi[3];
  field_box(a, x, p, lo, hi);
  float radius = a.radius * cbrtf(a.vol[p]);
  for (int i = lo[0]; i <= hi[0]; i++)
    for (int j = lo[1]; j <= hi[1]; j++)
      for (int k = lo[2]; k <= hi[2]; k++)
        for (int q = other_fields(a, (i * n + j) * n + k, a.labels[p]); q >= 0;
             q = a.next[q]) {
          if (q <= p || a.labels[p] == a.labels[q] || bonded(a.adjacent, p, q))
            continue;
          Vec d, now;
          LOOP(int b = 0; b < 3; b++) {
            d[b] = x[b] - a.x[q][b];
            now[b] = a.pos[a.cap + p][b] - a.pos[a.cap + q][b];
          }
          float other = a.radius * cbrtf(a.vol[q]), span = radius + other;
          float dist = sqrtf(dot(d, d)), gap = dist - span;
          if (gap >= 0)
            continue;
          float current = sqrtf(dot(now, now));
          if (!(current > 0))
            continue;
          Vec axis = scaled(now, 1.f / current);
          float relative = current - dist;
          float denom = normal_row<false>(a, p, axis, 1, relative);
          denom += normal_row<false>(a, q, axis, -1, relative);
          float deficit =
              a.dt * separation(a, p, q, radius, other, gap) - relative;
          if (deficit > 0 && denom > 0) {
            float impulse = deficit / denom;
            normal_row<true>(a, p, axis, 1, relative, impulse);
            normal_row<true>(a, q, axis, -1, relative, impulse);
          }
        }
}
__global__ void apply_recovery(Transfer a) {
  int i = tid();
  if (i < a.cap && a.valence[i])
    LOOP(int b = 0; b < 3; b++) a.delta[i][b] += a.correction[i][b];
}
__global__ void gather_particles(Transfer a) {
  int p = tid();
  if (p >= a.count || *a.status)
    return;
  int n = a.n, m = n - 1, base, f = a.labels ? a.labels[p] : 0;
  Vec r, x = a.x[p], q = {};
  if (!lattice(x, m, a.h, .5f, base, r)) {
    atomicOr(a.status, 1);
    return;
  }
  Mat G = {};
  LOOP(int c = 0; c < 8; c++) {
    float w = shape(r, c);
    if (w) {
      float *l = a.loaded + 14 * (f * cube(m) + base + offset3(c, m));
      LOOP(int j = 0; j < 3; j++)
      LOOP(int k = 0; k < 3; k++) G[j][k] += w * l[3 + 3 * j + k];
    }
  }
  if (a.particle)
    q = a.pos[a.cap + p];
  else {
    if (!lattice(x, n, a.h, 0, base, r)) {
      atomicOr(a.status, 2);
      return;
    }
    LOOP(int c = 0; c < 8; c++) {
      int id = f * cube(n) + base + offset3(c, n);
      if (a.map[id] >= 0) {
        Vec u = a.grid_v[id];
        float w = shape(r, c);
        LOOP(int k = 0; k < 3; k++) q[k] += w * u[k];
      }
    }
    LOOP(int k = 0; k < 3; k++) q[k] = x[k] + a.dt * q[k];
  }
  Mat F = a.F[p], next = F;
  LOOP(int j = 0; j < 3; j++)
  LOOP(int k = 0; k < 3; k++)
  LOOP(int b = 0; b < 3; b++) next[j][k] += a.dt * G[j][b] * F[b][k];
  LOOP(int k = 0; k < 3; k++) {
    if (!(q[k] >= .5f * a.h && q[k] < (m - .5f) * a.h))
      atomicOr(a.status, 2);
    a.v[p][k] = (q[k] - x[k]) / a.dt;
  }
  a.F[p] = next;
  a.G[p] = G;
  a.x[p] = q;
}
} // namespace
extern "C" int mpm_transfer(const void *args, int stage, int size,
                            cudaStream_t stream) {
  if (size != sizeof(Transfer))
    return cudaErrorInvalidValue;
  Transfer a = *static_cast<const Transfer *>(args);
  int words_n = (a.fields * a.n * a.n * a.n + 31) / 32;
  int b = (a.cap + 127) / 128, p = (a.count + 127) / 128,
      s = (max(a.cap, a.surface) + 127) / 128;
  if (stage == 0) {
    clear_previous<<<b, 128, 0, stream>>>(a);
    auto e = cudaMemsetAsync(a.mask, 0, 4 * words_n, stream);
    if (e)
      return e;
    if (a.impact) {
      e = cudaMemsetAsync(a.head, 0xff, 4 * a.n * a.n * a.n, stream);
      if (e)
        return e;
      e = cudaMemsetAsync(a.owner, 0xff, 4 * a.n * a.n * a.n, stream);
      if (e)
        return e;
      e = cudaMemsetAsync(a.reach, 0, 4, stream);
      if (e)
        return e;
      index_contacts<<<p, 128, 0, stream>>>(a);
      field_contacts<false><<<p, 128, 0, stream>>>(a);
      field_contacts<true><<<p, 128, 0, stream>>>(a);
    }
    if (a.bins) {
      e = cudaMemsetAsync(
          a.bins, 0, 4 * (1 + a.fields * (a.n - 1) * (a.n - 1) * (a.n - 1)),
          stream);
      if (e)
        return e;
      bin_particles<<<p, 128, 0, stream>>>(a);
    } else
      scatter_particles<<<p, 128, 0, stream>>>(a);
    words<<<(words_n + 127) / 128, 128, 0, stream>>>(a, words_n);
  } else if (stage == 1) {
    compact_nodes<<<(words_n + 127) / 128, 128, 0, stream>>>(a, words_n);
    if (a.bins) {
      order_particles<<<p, 128, 0, stream>>>(a);
      gather_centers<<<(a.cap + 3) / 4, 128, 0, stream>>>(a);
    }
    grid_nodes<<<b, 128, 0, stream>>>(a);
    if (a.valence) {
      auto e = cudaMemsetAsync(a.valence, 0, sizeof(int) * a.cap, stream);
      if (e)
        return e;
    }
    surface_nodes<false><<<s, 128, 0, stream>>>(a);
  } else if (stage == 2)
    surface_nodes<true><<<s, 128, 0, stream>>>(a);
  else if (stage == 3)
    gather_particles<<<p, 128, 0, stream>>>(a);
  else if (stage == 4 && a.correction) {
    auto e = cudaMemsetAsync(a.correction, 0, sizeof(Vec) * a.cap, stream);
    if (e)
      return e;
    recover_fields<<<p, 128, 0, stream>>>(a);
    apply_recovery<<<b, 128, 0, stream>>>(a);
  } else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

// Event-time plane cut. Compact (previous field, side) keys on-device.
// No label is changed on a miss or capacity failure.
namespace {
struct Blade {
  int count, fields;
  double plane[6];
  Vec *x;
  int *labels, *side, *lookup, *report;
};
__global__ void classify_fields(Blade a) {
  int i = tid();
  if (i >= a.count)
    return;
  double d = 0;
  LOOP(int k = 0; k < 3; k++)
  d += (double(a.x[i][k]) - a.plane[k]) * a.plane[k + 3];
  int h = d >= 0;
  a.side[i] = 2 * h - 1;
  atomicExch(a.lookup + 2 * a.labels[i] + h, 1);
}
__global__ void split_lookup(Blade a) {
  if (tid())
    return;
  int old = 0, count = 0;
  for (int k = 0; k < 2 * a.fields; k += 2) {
    old += a.lookup[k] || a.lookup[k + 1];
    if (a.lookup[k])
      a.lookup[k] = count++;
    if (a.lookup[k + 1])
      a.lookup[k + 1] = count++;
  }
  *a.report = (count == old ? 0 : count);
}
__global__ void assign_fields(Blade a) {
  int i = tid();
  if (i < a.count && *a.report > 0 && *a.report <= a.fields)
    a.labels[i] = a.lookup[2 * a.labels[i] + (a.side[i] > 0)];
}
} // namespace
extern "C" int mpm_cut(const void *ptr, int size, cudaStream_t stream) {
  if (size != sizeof(Blade))
    return cudaErrorInvalidValue;
  Blade a = *static_cast<const Blade *>(ptr);
  auto e = cudaMemsetAsync(a.lookup, 0, 8 * a.fields, stream);
  if (e)
    return e;
  int blocks = (a.count + 127) / 128;
  classify_fields<<<blocks, 128, 0, stream>>>(a);
  split_lookup<<<1, 1, 0, stream>>>(a);
  assign_fields<<<blocks, 128, 0, stream>>>(a);
  return cudaGetLastError();
}
