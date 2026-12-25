// Free-surface ST-FLIP. See Braun et al. (2026), equations 9-19.
// Dense staggered face fields, compact liquid cell list for Jacobi-PCG.
#include <cmath>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <new>

#include "vector3.cuh"
using V = Vector3<float>;
using I = int3;
#define D __device__ __forceinline__
#define IDX int i = blockIdx.x * blockDim.x + threadIdx.x
D float norm(V a) { return sqrtf(dot(a, a)); }
D float sat(float x) { return fminf(1, fmaxf(0, x)); }
D V unit(int a) { return {float(a == 0), float(a == 1), float(a == 2)}; }
D float poly(float x) {
  float p = fmaxf(1 - x * x, 0);
  return p * p * p;
}
D float weight(V x) { return 1.30844116f * poly(x.x) * poly(x.y) * poly(x.z); }
D float jitter(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  x ^= x >> 16;
  return (x >> 8) * 0x1p-24f - .5f;
}
struct Face {
  float mass, mom, old, u, beta;
  int tri;
  V bary;
};
struct Cell {
  float mass, p, r, d, ap, inv;
};
struct Stats {
  int active, links, error, step;
  float rz, dAd, next, initial, final;
};
struct Args {
  int n, nx, ny, nz, nt, nv, cap, iters, seed, shifts;
  float dt, h, dp, radius, flip, gamma, eta;
  V box, gravity;
  V *x, *v, *render, *prev, *now, *impulse;
  float *lag;
  I *tri;
  Face *f;
  Cell *c;
  Stats *s;
  int *list, *head;
  int2 *links;
  int visc_iters;
  float nu, sigma, theta, hysteresis, wet_speed, air_density;
  V *air, *tmp, *normal;
  float *color, *curvature;
  V *guess, *residual;
  float relaxation;
  int *tiles;
  float *ledger;
  float *moments;
  float4 *head_field;
  float slip;
  int balanced;
  float *warm;
  V *cached;
  int *dirty, *order;
  float tolerance;
  int poly_pcg;
  float *lambda;
  int fused;
  D int tile_x() const { return (nx + 7) / 8; }
  D int tile_y() const { return (ny + 3) / 4; }
  D int tile_count() const { return tile_x() * tile_y() * ((nz + 3) / 4); }
  D int count() const { return nx * ny * nz; }
  D int stride(int a) const { return a == 0 ? 1 : a == 1 ? nx : nx * ny; }
  D int index(int x, int y, int z) const { return x + nx * (y + ny * z); }
  D int at(V x) const {
    return index(min(nx - 1, max(0, __float2int_rd(x.x / h) + 1)),
                 min(ny - 1, max(0, __float2int_rd(x.y / h) + 1)),
                 min(nz - 1, max(0, __float2int_rd(x.z / h) + 1)));
  }
  D V center(int i) const {
    return {(i % nx - .5f) * h, (i / nx % ny - .5f) * h,
            (i / (nx * ny) - .5f) * h};
  }
  D Face &face(int i, int a) const { return f[3 * i + a]; }
  D bool inside(int i) const {
    return i % nx > 0 && i % nx < nx - 1 && i / nx % ny > 0 &&
           i / nx % ny < ny - 1 && i / (nx * ny) > 0 && i / (nx * ny) < nz - 1;
  }
};
D void add(V *u, V dv) {
  atomicAdd(&u->x, dv.x);
  atomicAdd(&u->y, dv.y);
  atomicAdd(&u->z, dv.z);
}
D V interp(V *x, I t, V b) {
  return x[t.x] * b.x + x[t.y] * b.y + x[t.z] * b.z;
}
D void react(Args g, I t, V b, V j) {
  add(g.impulse + t.x, j * b.x);
  add(g.impulse + t.y, j * b.y);
  add(g.impulse + t.z, j * b.z);
}
D bool hit(V start, V end, V a, V b, V c, float &time, V &bary) {
  V e = b - a, f = c - a, n = cross(e, f), d = end - start;
  float den = dot(d, n);
  if (fabsf(den) < 1e-18f)
    return false;
  float u = dot(a - start, n) / den;
  if (u < -1e-5f || u > 1.00001f)
    return false;
  V r = start - a + d * u;
  float inv = 1.f / dot(n, n);
  float y = dot(cross(r, f), n) * inv, z = dot(cross(e, r), n) * inv;
  if (y < -1.e-5f || z < -1.e-5f || y + z > 1.00001f)
    return false;
  bary = {1 - y - z, y, z};
  time = sat(u);
  return true;
}
// Keep conservative candidate lists. Exact tests always use both fresh poses.
__global__ void changed(Args g) {
  IDX;
  if (i < g.nv) {
    V a = g.cached[i] - g.prev[i], b = g.cached[i] - g.now[i];
    if (fmaxf(dot(a, a), dot(b, b)) > .04f * g.h * g.h)
      atomicExch(g.dirty, 1);
  }
}
__global__ void invalidate(Args g) {
  IDX;
  if (!*g.dirty)
    return;
  if (i < g.nv)
    g.cached[i] = g.prev[i];
  for (int j = i; j < g.count(); j += gridDim.x * blockDim.x)
    g.head[j] = -1;
}
__global__ void remember(Args g) {
  if (*g.dirty) {
    g.dirty[1] = g.s->links;
    *g.dirty = 0;
  } else
    g.s->links = g.dirty[1];
}
__global__ void bin_mesh(Args g) {
  if (g.dirty && !*g.dirty)
    return;
  int i = blockIdx.x;
  I t = g.tri[i];
  V lo = g.prev[t.x], hi = lo;
  for (int k = 0; k < 6; k++) {
    int v = (&t.x)[k % 3];
    V p = k < 3 ? g.prev[v] : g.now[v];
    for (int a = 0; a < 3; a++) {
      (&lo.x)[a] = fminf((&lo.x)[a], (&p.x)[a]);
      (&hi.x)[a] = fmaxf((&hi.x)[a], (&p.x)[a]);
    }
  }
  V e = V{1, 1, 1} * (g.h * (g.dirty ? .751f : .55f) + g.radius);
  int l = g.at(lo - e), u = g.at(hi + e);
  int dx = u % g.nx - l % g.nx + 1, dy = u / g.nx % g.ny - l / g.nx % g.ny + 1,
      dz = (u / (g.nx * g.ny) - l / (g.nx * g.ny)) + 1;
  for (int j = threadIdx.x; j < dx * dy * dz; j += blockDim.x) {
    int id = l + g.index(j % dx, j / dx % dy, j / (dx * dy));
    int k = atomicAdd(&g.s->links, 1);
    if (k >= g.cap) {
      atomicOr(&g.s->error, 1);
      return;
    }
    g.links[k] = {i, atomicExch(g.head + id, k)};
  }
}
// A packed queue of 8 x 4 x 4 bricks. The halo includes the transfer
// support, smoothed normals and the second difference in the capillary force.
D void mark(Args g, int id) {
  int pad = g.sigma > 0 ? 4 : 2;
  int x = id % g.nx, y = id / g.nx % g.ny, z = id / (g.nx * g.ny);
  for (int c = max(z - pad, 0) / 4; c <= min(z + pad, g.nz - 1) / 4; c++)
    for (int b = max(y - pad, 0) / 4; b <= min(y + pad, g.ny - 1) / 4; b++)
      for (int a = max(x - pad, 0) / 8; a <= min(x + pad, g.nx - 1) / 8; a++) {
        int k = a + g.tile_x() * (b + g.tile_y() * c);
        if (atomicExch(g.tiles + 1 + k, 1) == 0)
          g.tiles[1 + g.tile_count() + atomicAdd(g.tiles, 1)] =
              g.index(a * 8, b * 4, c * 4);
      }
}
__global__ void mark_tiles(Args g) {
  IDX;
  if (i < g.n)
    mark(g, g.at(g.x[i]));
}
template <auto op, class... A> __global__ void grid(Args g, A... args) {
  int end = g.tiles ? *g.tiles : (g.count() + 127) / 128;
  for (int k = blockIdx.x; k < end; k += gridDim.x) {
    int i = k * 128 + threadIdx.x;
    if (g.tiles) {
      int base = g.tiles[1 + g.tile_count() + k];
      int x = threadIdx.x % 8, y = threadIdx.x / 8 % 4, z = threadIdx.x / 32;
      if (base % g.nx + x >= g.nx || base / g.nx % g.ny + y >= g.ny)
        continue;
      i = base + g.index(x, y, z);
    }
    if (i < g.count())
      op(g, i, args...);
  }
}
D void clear_old(Args g, int i) {
  g.c[i] = {};
  for (int a = 0; a < 3; a++)
    g.face(i, a) = {};
  if (g.moments) {
    g.moments[i] = 0;
    g.head_field[i] = {};
  }
  if (g.sigma) {
    g.color[i] = g.curvature[i] = 0;
    g.normal[i] = {};
  }
}
// Stable public IDs (including jitter and inlet indexing). Permute only
// the launch order using coarse 3D counting buckets.
D int bucket(Args g, int i) {
  V p = g.x[i];
  return min(15, int(16 * p.x / g.box.x)) +
         16 * (min(7, int(8 * p.y / g.box.y)) +
               8 * min(7, int(8 * p.z / g.box.z)));
}
__global__ void histogram(Args g) {
  IDX;
  if (i < g.n)
    atomicAdd(g.order + bucket(g, i), 1);
}
__global__ void prefix(Args g) {
  __shared__ int sums[1024];
  int i = threadIdx.x;
  sums[i] = g.order[i];
  __syncthreads();
  for (int d = 1; d < 1024; d *= 2) {
    int inc = i >= d ? sums[i - d] : 0;
    __syncthreads();
    sums[i] += inc;
    __syncthreads();
  }
  g.order[i] = i ? sums[i - 1] : 0;
}
__global__ void permute(Args g) {
  IDX;
  if (i < g.n)
    g.order[1024 + atomicAdd(g.order + bucket(g, i), 1)] = i;
}
D void log_state(Args g, int k, V x, V v, float m, bool particle) {
  float *b = g.ledger + 8 * k;
  V j = v * m, t = cross(x, v) * m;
  float val[] = {k == 8 ? 0 : .5f * m * dot(v, v),
                 particle ? -m * dot(x, g.gravity) : 0,
                 j.x,
                 j.y,
                 j.z,
                 t.x,
                 t.y,
                 t.z};
  unsigned mask = __activemask();
  for (int a = 0; a < 8; a++) {
    float s = val[a];
    if (mask == 0xffffffff) {
      for (int d = 16; d; d /= 2)
        s += __shfl_down_sync(0xffffffff, s, d);
      if ((threadIdx.x & 31) == 0)
        atomicAdd(b + a, s);
    } else
      atomicAdd(b + a, s);
  }
}
__global__ void particles_state(Args g, int k) {
  IDX;
  if (k == 8) {
    if (i < g.nv)
      log_state(g, k, g.now[i], g.impulse[i], 1, false);
  } else if (i < g.n)
    log_state(g, k, g.x[i], g.v[i], 1000 * g.dp * g.dp * g.dp, true);
}
D void grid_state(Args g, int i, int k) {
  for (int a = 0; a < 3; a++) {
    Face &f = g.face(i, a);
    if (f.mass > 0)
      log_state(g, k, g.center(i) - unit(a) * (.5f * g.h),
                unit(a) * (k == 1 ? f.old : f.u),
                1000 * g.h * g.h * g.h * f.mass, false);
  }
}
// A pressure unknown on the other side of a thin shell must not
// receive water mass. Trace the cell-centred stencil against the actual
// surface at the start of the step, including oblique cut cells.
D bool occluded(Args g, V p, V q) {
  if (!g.nt)
    return false;
  for (int k = g.head[g.at((p + q) * .5f)]; k >= 0; k = g.links[k].y) {
    I t = g.tri[g.links[k].x];
    V b;
    float u;
    if (hit(p, q, g.prev[t.x], g.prev[t.y], g.prev[t.z], u, b))
      return true;
  }
  return false;
}
// One warp covers the four staggered stencils of one particle. All
// lanes traverse one candidate list, and each octet reduces its weights.
__global__ void deposit(Args g) {
  IDX;
  int a = (i / 8) % 4, k = i % 8;
  i /= 32;
  if (i >= g.n)
    return;
  if (g.order)
    i = g.order[1024 + i];
  V x = g.x[i], v = g.v[i];

  V p = x * (1 / g.h) + V{.5f, .5f, .5f} + unit(a) * .5f;
  int u = int(p.x) + (k & 1), b = int(p.y) + ((k >> 1) & 1),
      c = int(p.z) + (k >> 2);
  int j = g.index(u, b, c);
  float full = 0;
  if (u < g.nx && b < g.ny && c < g.nz)
    full = weight(p - V{float(u), float(b), float(c)});
  float w = full;
  if (g.nt && g.balanced) {
    if (full && occluded(g, x, g.center(j) - unit(a) * (.5f * g.h)))
      w = 0;
    // Preserve the ST quadrature on the remaining visible stencil.
    float sum = w;
    for (int d = 4; d; d /= 2) {
      full += __shfl_xor_sync(0xffffffff, full, d, 8);
      sum += __shfl_xor_sync(0xffffffff, sum, d, 8);
    }
    if (sum > 0)
      w *= full / sum;
  }
  if (!w)
    return;
  float vol = g.dp / g.h;
  w *= (35.f / 16) * poly(-g.lag[i] / g.dt - .5f) * vol * vol * vol;
  if (a == 3) {
    atomicAdd(&g.c[j].mass, w);
    if (g.moments)
      atomicAdd(g.moments + j, (x.z - g.center(j).z) * w);
  } else {
    Face &f = g.face(j, a);
    atomicAdd(&f.mass, w);
    atomicAdd(&f.mom, w * (&v.x)[a]);
  }
}
// Semi-Lagrangian advection of the gas on the staggered grid.
// Each component lives half a cell below the cell center on its axis.
D float gas_sample(Args g, V pos, int axis) {
  V p = pos * (1 / g.h) + V{.5f, .5f, .5f} + unit(axis) * .5f;
  int l = floorf(p.x), m = floorf(p.y), n = floorf(p.z);
  float u = 0;
  for (int k = 0; k < 8; k++) {
    int x = l + (k & 1), y = m + ((k >> 1) & 1), z = n + (k >> 2);
    float w =
        (1 - fabsf(p.x - x)) * (1 - fabsf(p.y - y)) * (1 - fabsf(p.z - z));
    int j = g.index(max(1, min(x, g.nx - 2 + (axis == 0))),
                    max(1, min(y, g.ny - 2 + (axis == 1))),
                    max(1, min(z, g.nz - 2 + (axis == 2))));
    u += w * (&g.air[j].x)[axis];
  }
  return u;
}
D void normalize(Args g, int i) {
  if (i >= g.count())
    return;
  for (int a = 0; a < 3; a++) {
    Face &f = g.face(i, a);
    int j = i - g.stride(a);
    f.old = f.mass > 1e-9f ? f.mom / f.mass : 0;
    f.tri = -1;
    if (!g.inside(i) || j < 0 || !g.inside(j)) {
      f.u = 0;
      continue;
    }
    if (g.air_density > 0) {
      float water = sat(f.mass / g.eta);
      float rho = water + (1 - water) * g.air_density;
      if (water < 1) {
        V p = g.center(i) - unit(a) * (.5f * g.h);
        V v = {gas_sample(g, p, 0), gas_sample(g, p, 1), gas_sample(g, p, 2)};
        V mid = p - v * (.5f * g.dt);
        V vm = {gas_sample(g, mid, 0), gas_sample(g, mid, 1),
                gas_sample(g, mid, 2)};
        float gas = gas_sample(g, p - vm * g.dt, a);
        f.old = (water * f.old + (1 - water) * g.air_density * gas) / rho;
      }
      f.beta = 1 / rho;
    }
    f.u = f.old + g.dt * (&g.gravity.x)[a];
    if (!g.air_density)
      f.beta = 1 / fmaxf(.05f, sat(f.mass / g.eta));
    if (!g.nt ||
        (!g.air_density && g.c[i].mass == 0 && g.c[j].mass == 0 && f.mass == 0))
      continue;
    V x = g.center(i), y = g.center(j);
    float nearest = 2;
    for (int k = g.head[i]; k >= 0; k = g.links[k].y) {
      int id = g.links[k].x;
      I t = g.tri[id];
      V bary;
      float u;
      if (hit(x, y, g.prev[t.x], g.prev[t.y], g.prev[t.z], u, bary) &&
          fabsf(u - .5f) < nearest) {
        nearest = fabsf(u - .5f);
        f.tri = id;
        f.bary = bary;
        f.beta = 0;
        V vel = (interp(g.now, t, bary) - interp(g.prev, t, bary)) * (1 / g.dt);
        f.u = (&vel.x)[a];
      }
    }
  }
}
// Split off the gravitational potential of each bottom-connected water
// column. H is the free-surface elevation, not the number of pressure rows.
// Remaining grid pressure is the non-hydrostatic correction. A level surface
// has zero driving gradient even when the bed cuts through a MAC cell.
D void columns(Args g, int i) {
  if (!g.inside(i))
    return;
  int dz = g.stride(2);
  // One worker per supported column. The next solid, if any, starts
  // a different segment, so the writes below have disjoint ranges.
  if (g.c[i].mass <= 0)
    return;
  int base = i;
  Face &bottom = g.face(base, 2);
  if (bottom.beta > 0)
    return;
  float bed = 0;
  if (bottom.tri >= 0 && g.nt && dot(bottom.bary, bottom.bary) > 0) {
    I t = g.tri[bottom.tri];
    V a = g.prev[t.x], b = g.prev[t.y], c = g.prev[t.z];
    V n = cross(b - a, c - a);
    if (n.z * n.z < .999f * dot(n, n))
      return;
    bed = interp(g.prev, t, bottom.bary).z;
  } else if (base >= 2 * dz)
    return;
  int k = base;
  float top = 0, weight = 0;
  bool projected = false;
  for (; k + dz < g.count(); k += dz) {
    if (g.c[k].mass == 0 && k > base)
      break;
    projected |= g.c[k].mass >= .5f * g.eta;
    top += g.moments[k] + (g.center(k).z - bed) * g.c[k].mass;
    weight += g.c[k].mass;

    if (!g.face(k + dz, 2).beta)
      return;
  }
  top = bed + 2 * top / fmaxf(weight, 1.e-8f);
  if (top <= bed)
    return;
  // A height function requires a continuous, wetted path down to
  // the bed. A disconnected droplet uses the ordinary free boundary.
  for (int j = base; j <= k; j += dz)
    g.head_field[j] = {top, bed, projected ? weight : 0.f, 0.f};
}
D float4 column(Args g, int i, int a, int sign) {
  int b = sign == 1 ? i + g.stride(a) : i;
  if (g.face(b, a).beta == 0)
    return g.head_field[i];
  return g.head_field[i + sign * g.stride(a)];
}
D void surface_height(Args g, int i) {
  if (!g.inside(i))
    return;
  float4 center = g.head_field[i];
  if (!center.x)
    return;
  float total = 0, w = 0;
  // A normalized height stencil preserves a constant head at a cut wall.
  for (int a = -2; a <= 2; a++)
    for (int b = -2; b <= 2; b++) {
      int j = i + g.index(a, b, 0);
      if (j < 0 || j >= g.count() || !g.inside(j))
        continue;
      if (abs(j % g.nx - i % g.nx) > 2 ||
          abs(j / g.nx % g.ny - i / g.nx % g.ny) > 2)
        continue;
      float4 u = g.head_field[j];
      if (u.x > 0 && fabsf(u.y - center.y) < .5f * g.h) {
        float wt = (3 - abs(a)) * (3 - abs(b)) * u.z;
        total += (u.x - center.x) * wt;
        w += wt;
      }
    }
  g.head_field[i].w = w > 0 ? center.x + total / w : 0;
}
D float blend(Args g, int i, int j) {
  return (g.head_field[i].w > 0 || g.head_field[j].w > 0) ? 1.f : 0.f;
}
// Ghost-fluid boundary data: measure pressure in units of velocity.
// On a vertical free face, distance to the zero pressure surface is
// (H - z_cell) / h. In a static column p = -dt*g*(H-z)/h therefore
// cancels gravity on every open face, right up to the free surface.
D void hydrostatic(Args g, int i) {
  if (!g.inside(i))
    return;
  float4 b = g.head_field[i];
  for (int a = 0; a < 3; a++) {
    Face &f = g.face(i, a);
    if (!f.beta)
      continue;
    int j = i - g.stride(a);
    float4 l = g.head_field[j];
    float w = blend(g, i, j);
    if (!w)
      continue;
    bool lower = g.c[j].mass >= .5f * g.eta, upper = g.c[i].mass >= .5f * g.eta;
    float dist = 1, correction = 0;
    if (a == 2) {
      if (lower && !upper) {
        float level = l.w ? l.w : b.w;
        float dz = (level - g.center(j).z) / g.h;
        dist = fminf(1.5f, fmaxf(.5f, dz));
        correction = fminf(.5f, fmaxf(-1.f, dz / dist - 1));
      } else if (!lower) {
        // Extend through one complete G2P stencil. Partial gravity
        // on a face of a resting surface injects energy on every step.
        float z = g.center(i).z - .5f * g.h;
        if (z <= fmaxf(b.w, l.w) + g.h)
          correction = -1;
      }
    } else if (lower != upper) {
      float4 air = lower ? b : l;
      if (air.w) {
        float height = (air.w - g.center(i).z) / g.h;
        correction = (lower ? 1.f : -1.f) * fmaxf(-.5f, fminf(1.5f, height));
      }
    }
    f.u += w * g.dt * g.gravity.z * correction;
    f.beta += w * (1 / dist - f.beta);
  }
}
// Backward Euler diffusion with free slip or a Navier wall ghost value.
// Never connect two parallel face samples across a blocked pressure link.
D bool viscous(Args g, int i, int a) {
  Face &f = g.face(i, a);
  return f.beta > 0 && f.mass > 1.e-9f;
}
D void diffuse(Args g, int i, int k) {
  if (i >= g.count() || !g.inside(i))
    return;
  float r = g.nu * g.dt / (g.h * g.h);
  for (int a = 0; a < 3; a++) {
    if (!viscous(g, i, a))
      continue;
    float n = 0;
    float u = g.face(i, a).u;
    for (int b = 0; b < 3; b++)
      for (int sign = -1; sign <= 1; sign += 2) {
        int j = i + sign * g.stride(b);
        int edge = sign > 0 ? j : i;
        Face &l = g.face(edge, b), &h = g.face(edge - g.stride(a), b);
        if (a != b && (!l.beta || !h.beta)) {
          if (g.slip >= 0) {
            Face &wall = !l.beta ? l : h;
            float coeff = g.h / (g.slip + .5f * g.h);
            float speed = 0;
            if (g.nt && wall.tri >= 0 && dot(wall.bary, wall.bary) > 0) {
              I t = g.tri[wall.tri];
              V v =
                  (interp(g.now, t, wall.bary) - interp(g.prev, t, wall.bary)) *
                  (1 / g.dt);
              speed = (&v.x)[a];
            }
            u += r * coeff * speed;
            n += coeff;
          }
          continue;
        }
        if (!viscous(g, j, a))
          continue;
        float v =
            k == 0 ? g.face(j, a).u : (&(k % 2 ? g.tmp : g.normal)[j].x)[a];
        u += r * v;
        ++n;
      }
    (&(k % 2 ? g.normal : g.tmp)[i].x)[a] = u / (1 + n * r);
  }
}
D void apply_velocity(Args g, int i) {
  if (i >= g.count())
    return;
  for (int a = 0; a < 3; a++)
    if (viscous(g, i, a)) {
      float u = (&(g.visc_iters % 2 ? g.tmp : g.normal)[i].x)[a];
      g.face(i, a).u = u;
      if (g.slip < 0 || !g.nt)
        continue;
      for (int b = 0; b < 3; b++)
        if (a != b)
          for (int sign = 0; sign <= 1; sign++) {
            int edge = i + sign * g.stride(b);
            Face &l = g.face(edge, b), &h = g.face(edge - g.stride(a), b);
            Face &wall = !l.beta ? l : h;
            if (wall.beta || wall.tri < 0 || !dot(wall.bary, wall.bary))
              continue;
            I t = g.tri[wall.tri];
            V v = (interp(g.now, t, wall.bary) - interp(g.prev, t, wall.bary)) *
                  (1 / g.dt);
            float scale = 1000 * g.h * g.h * g.nu * g.dt / (g.slip + .5f * g.h);
            react(g, t, wall.bary, unit(a) * (scale * (u - (&v.x)[a])));
          }
    }
}
D int neighbor(Args g, int i, int axis, int sign) {
  int j = i + sign * g.stride(axis);
  return g.face(sign > 0 ? j : i, axis).beta > 0 ? j : i;
}
D float alpha(Args g, int i) { return sat(g.c[i].mass / g.eta); }
D void smooth_phase(Args g, int i) {
  if (i >= g.count() || !g.inside(i))
    return;
  float sum = 6 * alpha(g, i);
  for (int b = 0; b < 3; b++)
    sum += alpha(g, neighbor(g, i, b, 1)) + alpha(g, neighbor(g, i, b, -1));
  g.color[i] = sum / 12;
}
// Outward interface normal. Reconstruct the wall normal from actual blocked
// triangles. Choose advancing/receding angle from relative contact-line speed.
D void normals(Args g, int i) {
  if (i >= g.count() || !g.inside(i))
    return;
  V n = {}, wall = {}, vel = {}, vw = {};
  int walls = 0;
  for (int b = 0; b < 3; b++) {
    int hi = neighbor(g, i, b, 1), lo = neighbor(g, i, b, -1);
    (&n.x)[b] = (g.color[lo] - g.color[hi]) / (1 + (hi != i && lo != i));
    (&vel.x)[b] = .5f * (g.face(i, b).u + g.face(i + g.stride(b), b).u);
    for (int sign = -1; sign <= 1; sign += 2) {
      Face &f = g.face(sign > 0 ? i + g.stride(b) : i, b);
      if (f.beta > 0)
        continue;
      V inward = unit(b) * (-sign);
      if (f.tri >= 0 && g.nt && dot(f.bary, f.bary) > 0) {
        I t = g.tri[f.tri];
        V m = cross(g.prev[t.y] - g.prev[t.x], g.prev[t.z] - g.prev[t.x]);
        inward =
            m * ((dot(m, inward) < 0 ? -1.f : 1.f) / fmaxf(norm(m), 1e-12f));
        vw = vw + (interp(g.now, t, f.bary) - interp(g.prev, t, f.bary)) *
                      (1 / g.dt);
      }
      wall = wall + inward;
      walls++;
    }
  }
  n = n * (1 / fmaxf(norm(n), 1.e-5f));
  if (g.theta > 0 && norm(wall) > 1e-5f) {
    wall = wall * (1 / norm(wall));
    V tangent = n - wall * dot(n, wall);
    if (norm(tangent) > 1e-4f) {
      tangent = tangent * (1 / norm(tangent));
      float speed = dot(tangent, vel - vw * (1.f / walls));
      float angle = g.theta;
      if (g.hysteresis > 0) {
        float apparent = acosf(fminf(1.f, fmaxf(-1.f, dot(n, wall))));
        float pinned = fminf(g.theta + g.hysteresis,
                             fmaxf(g.theta - g.hysteresis, apparent));
        float t = sat(fabsf(speed) / g.wet_speed);
        angle =
            pinned + t * (g.theta + copysignf(g.hysteresis, speed) - pinned);
      }
      n = wall * cosf(angle) + tangent * sinf(angle);
    }
  }
  g.normal[i] = n;
}
D void curvature(Args g, int i) {
  if (i >= g.count() || !g.inside(i))
    return;
  float div = 0;
  for (int b = 0; b < 3; b++) {
    int hi = neighbor(g, i, b, 1), lo = neighbor(g, i, b, -1);
    div += ((&g.normal[hi].x)[b] - (&g.normal[lo].x)[b]) /
           (1 + (hi != i && lo != i));
  }
  g.curvature[i] = div / g.h;
}
D void tension(Args g, int i) {
  if (i >= g.count() || !g.inside(i))
    return;
  for (int a = 0; a < 3; a++) {
    Face &f = g.face(i, a);
    if (f.beta == 0)
      continue;
    int j = i - g.stride(a);
    if (g.c[i].mass == 0 && g.c[j].mass == 0)
      continue;
    float k = .5f * (g.curvature[i] + g.curvature[j]);
    if (g.head_field && (g.head_field[i].z || g.head_field[j].z)) {
      float old = k;
      // For a supported graph surface, curvature is -div(grad H /
      // sqrt(1+|grad H|^2)). It vanishes for any horizontal cut height.
      int q = g.head_field[j].z ? j : i;
      k = 0;
      for (int b = 0; b < 2; b++)
        for (int sign = -1; sign <= 1; sign += 2) {
          float4 u = column(g, q, b, sign);
          float slope = u.z ? (g.head_field[q].w - u.w) / g.h : 0;
          k += slope * rsqrtf(1 + slope * slope) / g.h;
        }
      float mix = blend(g, i, j);
      if (g.theta > 0) {
        // A liquid front on a horizontal substrate has a contact line,
        // unlike a fully wetted column enclosed by vertical walls.

        for (int b = 0; b < 2; b++)
          for (int sign = -1; sign <= 1; sign += 2) {
            if (!column(g, q, b, sign).x && g.face(q, 2).beta == 0)
              mix = 0;
          }
      }
      k = old + (k - old) * mix;
    }
    // Use the same face gradient and reciprocal density as pressure.
    f.u +=
        g.dt * g.sigma * .001f * k * f.beta * (alpha(g, i) - alpha(g, j)) / g.h;
  }
}

#include "stflip_pressure.cuh"

D void project(Args g, int i) {
  if (g.warm)
    g.warm[i] = g.c[i].inv ? g.c[i].p : 0;
  if (i >= g.count())
    return;
  for (int a = 0; a < 3; a++) {
    int j = i - g.stride(a);
    if (j < 0)
      continue;
    Face &f = g.face(i, a);
    float dp = (g.c[j].inv ? g.c[j].p : 0) - (g.c[i].inv ? g.c[i].p : 0);
    f.u += f.beta * dp;
    if (g.air_density)
      (&g.air[i].x)[a] = f.u;
    if (f.tri >= 0 && g.nt && dot(f.bary, f.bary) > 0) {
      I t = g.tri[f.tri];
      if (dp != 0)
        react(g, t, f.bary, unit(a) * (1000 * g.h * g.h * g.h * dp));
      // For interpolation use only the normal fraction of the blocked
      // Cartesian component. Full stair-step clamping traps slanted films.
      V n = cross(g.prev[t.y] - g.prev[t.x], g.prev[t.z] - g.prev[t.x]);
      float z = (&n.x)[a], normal = z * z / fmaxf(dot(n, n), 1e-24f);
      float free_v = f.old + g.dt * (&g.gravity.x)[a];
      if (normal < .995f)
        f.u = free_v;
    }
  }
}

// Renormalized interpolation extends into air over the stencil support.
// Beyond that band keep the particle's velocity (free flight).
D V sample(Args g, V pos, V fallback, V *delta = nullptr) {
  V x = pos * (1 / g.h) + V{.5f, .5f, .5f}, out = fallback;
  for (int a = 0; a < 3; a++) {
    V p = x + unit(a) * .5f;
    int l = floorf(p.x), m = floorf(p.y), n = floorf(p.z);
    float w = 0, sum = 0, d = 0;
    for (int k = 0; k < 8; k++) {
      int u = l + (k & 1), b = m + ((k >> 1) & 1), c = n + (k >> 2);
      if (u < 0 || b < 0 || c < 0 || u >= g.nx || b >= g.ny || c >= g.nz)
        continue;
      int j = g.index(u, b, c);
      Face f = g.face(j, a);
      if (f.mass <= 1e-9f &&
          (f.beta != 0 || (g.tiles && !f.tri && !dot(f.bary, f.bary))))
        continue;
      float t = weight(p - V{float(u), float(b), float(c)});
      sum += t * f.u;
      w += t;
      d += t * (f.u - f.old);
    }
    if (w > 1e-6f) {
      (&out.x)[a] = sum / w;
      if (delta) {
        (&delta->x)[a] = d / w;
        // Include the normal velocity replacement on blocked faces. These
        // samples participate in G2P but do not receive a pressure gradient.
        if (g.nt)
          for (int k = 0; k < 8; k++) {
            int u = l + (k & 1), b = m + ((k >> 1) & 1), c = n + (k >> 2);
            if (u < 0 || b < 0 || c < 0 || u >= g.nx || b >= g.ny || c >= g.nz)
              continue;
            Face &f = g.face(g.index(u, b, c), a);
            if (f.tri < 0 || dot(f.bary, f.bary) == 0)
              continue;
            float t = weight(p - V{float(u), float(b), float(c)}) / w;
            float diff = f.old + g.dt * (&g.gravity.x)[a] - f.u;
            react(g, g.tri[f.tri], f.bary,
                  unit(a) * (diff * t * 1000 * g.dp * g.dp * g.dp));
          }
      }
    }
  }
  return out;
}

#include "stflip_collision.cuh"

__global__ void advect(Args g) {
  IDX;
  if (i >= g.n)
    return;
  if (g.order)
    i = g.order[1024 + i];
  V x = g.x[i], v = g.v[i], dv = g.gravity * g.dt;
  V pic = sample(g, x, v + dv, &dv);
  v = pic * (1 - g.flip) + (v + dv) * g.flip;
  float cfl = sat(norm(v) * g.dt / g.h);
  float gamma = g.gamma * cfl * cfl * (3 - 2 * cfl);
  // Synchronized sampling in the swept boundary band.
  if (g.nt && near_mesh(g, x))
    gamma = 0;
  float dt = fminf(
      2 * g.dt,
      fmaxf(0, g.dt + g.lag[i] +
                   g.dt * gamma *
                       jitter(i + unsigned(g.s->step) * 0x9e3779b9u + g.seed)));
  float lag = g.dt + g.lag[i] - dt;
  float time = 0;
  int sub = 0;
  do {
    V u = sub == 0 ? pic : sample(g, x, v);
    float step = fminf(dt - time, .42f * g.h / fmaxf(norm(u), 1.e-8f));
    V mid = sample(g, x + u * (.5f * step), v);
    step = fminf(step, .45f * g.h / fmaxf(norm(mid), 1.e-8f));
    V end = x + mid * step;
    constrain(g, x, end, v, dt > 0 ? time / dt : 0,
              dt > 0 ? (time + step) / dt : 1);
    x = end;
    time += step;
    if (++sub > 128) {
      atomicOr(&g.s->error, 2);
      return;
    }
  } while (time < dt - 1e-9f);
  if (!isfinite(dot(x, x) + dot(v, v))) {
    atomicOr(&g.s->error, 4);
    return;
  }
  g.x[i] = x;
  g.v[i] = v;
  g.lag[i] = lag;
}
// Particle shifting after advection, independent of momentum. Use a Jacobi
// read of all positions before writing a bounded separation correction.
// The PCG list storage is idle after the pressure solve.
D V synced(Args g, int i) {
  return g.lambda ? g.x[i] + g.v[i] * g.lag[i] : g.x[i];
}
__global__ void bin_water(Args g) {
  IDX;
  if (i >= g.n)
    return;
  int *next = g.list + g.count();
  next[i] = atomicExch(g.list + g.at(synced(g, i)), i);
}
// Unilateral density projection. Normalize the poly6 kernel at support
// 2 dp by summing its values over the reference cubic particle lattice.
// Free surfaces can expand, no minimum neighbour count is enforced.
template <bool solve> __global__ void shift(Args g) {
  IDX;
  if (i >= g.n)
    return;
  if (g.order)
    i = g.order[1024 + i];
  constexpr float self =
      1.f / (1 + 6 * .75f * .75f * .75f + 12 * .125f + 8 * .015625f);
  V x = synced(g, i), delta = {};
  int id = g.at(x), *next = g.list + g.count();
  int range = g.lambda && 2 * g.dp > g.h ? 2 : 1;
  float density = self, den = 0, inv = 1 / (4 * g.dp * g.dp);
  for (int z = -range; z <= range; z++)
    for (int y = -range; y <= range; y++)
      for (int a = -range; a <= range; a++) {
        int cell = id + g.index(a, y, z);
        if (cell < 0 || cell >= g.count() ||
            abs(cell % g.nx - id % g.nx) > range ||
            abs(cell / g.nx % g.ny - id / g.nx % g.ny) > range)
          continue;
        for (int j = g.list[cell]; j >= 0; j = next[j]) {
          if (j == i)
            continue;
          V d = x - synced(g, j);
          float l = dot(d, d);
          if (!g.lambda) {
            if (l < g.dp * g.dp && l > 1.e-18f &&
                fabsf(g.lag[i] - g.lag[j]) <= 1.e-6f * g.dt)
              delta = delta + d * (.3f * (g.dp * rsqrtf(l) - 1));
            continue;
          }
          float w = 1 - l * inv;
          if (w <= 0)
            continue;
          V grad = d * (-6 * self * w * w * inv);
          if (solve) {
            density += self * w * w * w;
            den += dot(grad, grad);
            delta = delta + grad;
          } else
            delta = delta + grad * (g.lambda[i] + g.lambda[j]);
        }
      }
  if (solve) {
    g.lambda[i] =
        -fmaxf(0, density - 1) / fmaxf(den + dot(delta, delta), 1.e-6f * inv);
  } else
    g.render[i] = delta * fminf(1.f, .22f * g.dp / fmaxf(norm(delta), 1.e-10f));
}
__global__ void move_samples(Args g) {
  IDX;
  if (i >= g.n)
    return;
  if (g.order)
    i = g.order[1024 + i];
  V x = g.x[i], v = g.v[i], end = x + g.render[i];
  constrain(g, x, end, v, 1, 1, false);
  g.x[i] = end;
}
__global__ void export_samples(Args g) {
  IDX;
  if (i >= g.n)
    return;
  if (g.order)
    i = g.order[1024 + i];
  V x = g.x[i], v = g.v[i];
  float lag = g.lag[i];
  // Undo sampling jitter only for export. Trace within the same walls
  // at the accepted solid pose, without imparting a second impulse.
  float left = fabsf(lag), sign = lag < 0 ? -1.f : 1.f;
  for (int k = 0; k < 128 && left > 1e-9f; k++) {
    V u = sample(g, x, v) * sign;
    float step = fminf(left, .45f * g.h / fmaxf(norm(u), 1.e-8f));
    V end = x + u * step;
    constrain(g, x, end, v, 1, 1, false);
    x = end;
    left -= step;
  }
  g.render[i] = x;
}
__global__ void begin(Args g) {
  int step = g.s->step + 1, error = g.s->error;
  *g.s = {};
  g.s->error = error;
  g.s->step = step;
}
__global__ void feedback(Args g, V *vel, float *inv) {
  IDX;
  if (i < g.nv && inv[i] > 0)
    vel[i] = vel[i] + g.impulse[i] * inv[i];
}
__global__ void relax(Args g) {
  IDX;
  if (i < g.nv) {
    g.residual[i] = g.impulse[i] - g.guess[i];
    g.guess[i] = g.guess[i] + g.residual[i] * g.relaxation;
  }
}
struct Run {
  cudaGraphExec_t exec = nullptr;
};
#define TRY(expr)                                                              \
  do {                                                                         \
    auto err = (expr);                                                         \
    if (err != cudaSuccess)                                                    \
      return err;                                                              \
  } while (0)
extern "C" int st_create(Args *args, size_t bytes, Run **dst) {
  if (bytes != sizeof(Args))
    return cudaErrorInvalidValue;
  Args g = *args;
  int size = g.nx * g.ny * g.nz, ng = (size + 127) / 128,
      np = (g.n + 127) / 128;
  int blocks = min(ng, g.air_density ? 256 : min(256, (g.n + 127) / 128));
  int device = 0, cooperative = 0, sm = 0;
  if (g.fused && !g.poly_pcg) {
    TRY(cudaGetDevice(&device));
    TRY(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch,
                               device));
    TRY(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
  }
  cudaStream_t s;
  cudaGraph_t graph;
  TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  TRY(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  int work = min(ng, 1024);
  begin<<<1, 1, 0, s>>>(g);
  if (g.tiles)
    grid<clear_old><<<work, 128, 0, s>>>(g);
  if (g.tiles)
    cudaMemsetAsync(g.tiles, 0,
                    sizeof(int) * (1 + ((g.nx + 7) / 8) * ((g.ny + 3) / 4) *
                                           ((g.nz + 3) / 4)),
                    s);
  if (g.ledger) {
    cudaMemsetAsync(g.ledger, 0, 9 * 8 * sizeof(float), s);
    particles_state<<<np, 128, 0, s>>>(g, 0);
  }
  if (!g.tiles) {
    if (g.moments) {
      cudaMemsetAsync(g.moments, 0, size * sizeof(float), s);
      cudaMemsetAsync(g.head_field, 0, size * sizeof(float4), s);
    }
    cudaMemsetAsync(g.f, 0, 3 * size * sizeof(Face), s);
    cudaMemsetAsync(g.c, 0, size * sizeof(Cell), s);
  }
  if (g.order) {
    cudaMemsetAsync(g.order, 0, sizeof(int) * 1024, s);
    histogram<<<np, 128, 0, s>>>(g);
    prefix<<<1, 1024, 0, s>>>(g);
    permute<<<np, 128, 0, s>>>(g);
  }
  if (g.nt) {
    if (g.dirty) {
      changed<<<(g.nv + 127) / 128, 128, 0, s>>>(g);
      invalidate<<<max(work, (g.nv + 127) / 128), 128, 0, s>>>(g);
    } else
      cudaMemsetAsync(g.head, 255, size * sizeof(int), s);
    cudaMemsetAsync(g.impulse, 0, g.nv * sizeof(V), s);
    bin_mesh<<<g.nt, 128, 0, s>>>(g);
    if (g.dirty)
      remember<<<1, 1, 0, s>>>(g);
  }
  if (g.tiles)
    mark_tiles<<<np, 128, 0, s>>>(g);
  deposit<<<(g.n + 3) / 4, 128, 0, s>>>(g);
  grid<normalize><<<work, 128, 0, s>>>(g);
  if (g.moments) {
    grid<columns><<<work, 128, 0, s>>>(g);
    grid<surface_height><<<work, 128, 0, s>>>(g);
    grid<hydrostatic><<<work, 128, 0, s>>>(g);
  }
  if (g.ledger)
    grid<grid_state><<<work, 128, 0, s>>>(g, 1);
  if (g.ledger)
    grid<grid_state><<<work, 128, 0, s>>>(g, 2);
  if (g.nu > 0) {
    for (int k = 0; k < g.visc_iters; k++)
      grid<diffuse><<<work, 128, 0, s>>>(g, k);
    grid<apply_velocity><<<work, 128, 0, s>>>(g);
  }
  if (g.ledger)
    grid<grid_state><<<work, 128, 0, s>>>(g, 3);
  if (g.sigma > 0) {
    grid<smooth_phase><<<work, 128, 0, s>>>(g);
    grid<normals><<<work, 128, 0, s>>>(g);
    grid<curvature><<<work, 128, 0, s>>>(g);
    grid<tension><<<work, 128, 0, s>>>(g);
  }
  if (g.ledger)
    grid<grid_state><<<work, 128, 0, s>>>(g, 4);
  grid<system_rhs><<<work, 128, 0, s>>>(g);
  components<<<blocks, 128, 0, s>>>(g);
  sum_sealed<<<blocks, 128, 0, s>>>(g);
  gauge<<<blocks, 128, 0, s>>>(g);
  if (g.warm)
    trial<<<blocks, 128, 0, s>>>(g);
  if (g.warm || g.poly_pcg) {
    initialize<<<blocks, 128, 0, s>>>(g);
    start_pcg<<<1, 1, 0, s>>>(g);
  }
  if (g.poly_pcg)
    polynomial<<<blocks, 128, 0, s>>>(g, true);
  if (cooperative) {
    void *parameters[] = {&g};
    TRY(cudaLaunchCooperativeKernel((void *)fused_pcg, min(blocks, sm), 128,
                                    parameters, 0, s));
  } else
    for (int k = 0; k < g.iters; k++) {
      matvec<<<blocks, 128, 0, s>>>(g);
      update<<<blocks, 128, 0, s>>>(g);
      if (g.poly_pcg)
        polynomial<<<blocks, 128, 0, s>>>(g, false);
      if (k + 1 < g.iters)
        direction<<<blocks, 128, 0, s>>>(g);
      finish<<<1, 1, 0, s>>>(g, k);
    }
  grid<project><<<work, 128, 0, s>>>(g);
  if (g.ledger)
    grid<grid_state><<<work, 128, 0, s>>>(g, 5);
  advect<<<np, 128, 0, s>>>(g);
  if (g.ledger)
    particles_state<<<np, 128, 0, s>>>(g, 6);
  if (g.guess)
    relax<<<(g.nv + 127) / 128, 128, 0, s>>>(g);
  for (int k = 0; k < g.shifts; k++) {
    cudaMemsetAsync(g.list, 255, size * sizeof(int), s);
    bin_water<<<np, 128, 0, s>>>(g);
    if (g.lambda)
      shift<true><<<np, 128, 0, s>>>(g);
    shift<false><<<np, 128, 0, s>>>(g);
    move_samples<<<np, 128, 0, s>>>(g);
  }
  if (g.ledger) {
    particles_state<<<np, 128, 0, s>>>(g, 7);
    if (g.nt)
      particles_state<<<(g.nv + 127) / 128, 128, 0, s>>>(g, 8);
  }
  export_samples<<<np, 128, 0, s>>>(g);
  TRY(cudaStreamEndCapture(s, &graph));
  TRY(cudaStreamDestroy(s));
  Run *run = new Run;
  auto status = cudaGraphInstantiate(&run->exec, graph, 0);
  cudaGraphDestroy(graph);
  if (status != cudaSuccess) {
    delete run;
    return status;
  }
  *dst = run;
  return cudaSuccess;
}
extern "C" int st_step(Run *run, cudaStream_t stream) {
  return cudaGraphLaunch(run->exec, stream);
}
extern "C" int st_feedback(Args *args, V *vel, float *inv,
                           cudaStream_t stream) {
  feedback<<<(args->nv + 127) / 128, 128, 0, stream>>>(*args, vel, inv);
  return cudaGetLastError();
}
extern "C" void st_free(Run *run) {
  cudaGraphExecDestroy(run->exec);
  delete run;
}
static_assert(sizeof(Face) == 36 && sizeof(Cell) == 24 && sizeof(Stats) == 36);

// Generalized impulse J^T j for the translation and three affine columns.
// weights contain the four coefficients after the inverse body mass matrix.
__global__ void affine_response(Args g, V *velocity, int *owner,
                                float *weights) {
  IDX;
  if (i >= g.nv || owner[i] < 0)
    return;
  for (int k = 0; k < 4; k++) {
    float w = weights[4 * i + k];
    if (w != 0)
      add(velocity + 4 * owner[i] + k, g.impulse[i] * w);
  }
}
extern "C" int st_affine(Args *args, V *v, int *owner, float *weights,
                         cudaStream_t stream) {
  affine_response<<<(args->nv + 127) / 128, 128, 0, stream>>>(*args, v, owner,
                                                              weights);
  return cudaGetLastError();
}

// Transfer an embedded solid-surface load to its material neighbours.
// The compact radial weights reproduce translations. A zero-sum couple
// transfers the moment about their weighted centroid.
__global__ void material_impulses(Args g, int start, int n, int width, int *ids,
                                  V *x, V *v, float *mass, float h) {
  IDX;
  if (i >= n)
    return;
  V j = g.impulse[start + i];
  if (!dot(j, j))
    return;
  V p = g.now[start + i], center = {};
  float total = 0;
  for (int t = 0; t < width; t++) {
    int q = ids[width * i + t];
    V d = x[q] - p;
    float w = mass[q] / (.25f * h * h + dot(d, d));
    center = center + x[q] * w;
    total += w;
  }
  center = center * (1 / total);
  V a = {}, b = {}, c = {};
  for (int t = 0; t < width; t++) {
    int q = ids[width * i + t];
    V d = x[q] - p, r = x[q] - center;
    float w = mass[q] / ((.25f * h * h + dot(d, d)) * total);
    a = a + (unit(0) * dot(r, r) - r * r.x) * w;
    b = b + (unit(1) * dot(r, r) - r * r.y) * w;
    c = c + (unit(2) * dot(r, r) - r * r.z) * w;
  }
  V m = cross(p - center, j), u = {};
  float det = dot(a, cross(b, c));
  if (det > 1.e-7f * powf(a.x + b.y + c.z, 3.f))
    u = (cross(b, c) * m.x + cross(c, a) * m.y + cross(a, b) * m.z) * (1 / det);
  for (int t = 0; t < width; t++) {
    int q = ids[width * i + t];
    V d = x[q] - p;
    float w = 1 / ((.25f * h * h + dot(d, d)) * total);
    add(v + q, (j + cross(u, x[q] - center)) * w);
  }
}
extern "C" int st_material(Args *args, int offset, int n, int width, int *ids,
                           V *x, V *v, float *mass, float h, cudaStream_t s) {
  material_impulses<<<(n + 127) / 128, 128, 0, s>>>(*args, offset, n, width,
                                                    ids, x, v, mass, h);
  return cudaGetLastError();
}
