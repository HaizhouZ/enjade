#pragma once

D void reduce(float x, float *out) {
  for (int s = 16; s; s /= 2)
    x += __shfl_down_sync(0xffffffff, x, s);
  if ((threadIdx.x & 31) == 0)
    atomicAdd(out, x);
}
D void system_rhs(Args g, int i) {
  if (i < g.count() && g.inside(i) &&
      (g.air_density || g.c[i].mass >= .5f * g.eta)) {
    float diag = 0, r = 0;
    for (int a = 0; a < 3; a++) {
      Face &l = g.face(i, a), &u = g.face(i + g.stride(a), a);
      diag += l.beta + u.beta;
      r += l.u - u.u;
    }
    if (diag > 0) {
      Cell &c = g.c[i];
      c.inv = 1 / diag;
      c.r = r;
      c.d = r * c.inv;
      g.list[g.count() + i] = i;
      g.list[atomicAdd(&g.s->active, 1)] = i;
    }
  }
}
// Flood the pressure graph through open links. Index 0 denotes air.
// A component disconnected from air has a constant pressure nullspace.
D int root(int *par, int i) {
  while (i) {
    int j = atomicAdd(par + i, 0);
    if (j == i)
      break;
    i = j;
  }
  return i;
}
D void unite(int *par, int i, int j) {
  for (;;) {
    i = root(par, i);
    j = root(par, j);
    if (i == j)
      return;
    int hi = max(i, j), lo = min(i, j);
    if (atomicCAS(par + hi, hi, lo) == hi)
      return;
  }
}
__global__ void components(Args g) {
  IDX;
  int *par = g.list + g.count();
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    int j = g.list[k];
    for (int a = 0; a < 3; a++) {
      int s = g.stride(a);
      if (g.face(j, a).beta > 0)
        unite(par, j, g.c[j - s].inv > 0 ? j - s : 0);
      if (g.face(j + s, a).beta > 0 && g.c[j + s].inv == 0)
        unite(par, j, 0);
    }
  }
}
__global__ void sum_sealed(Args g) {
  IDX;
  int *par = g.list + g.count();
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    int j = g.list[k], r = root(par, j);
    if (r) {
      atomicAdd(&g.c[r].ap, g.c[j].r);
      atomicAdd(&g.c[r].p, 1.f);
    }
  }
}
__global__ void gauge(Args g) {
  IDX;
  float sum = 0;
  int *par = g.list + g.count();
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    int j = g.list[k], r = root(par, j);
    Cell &c = g.c[j];
    if (r) {
      c.r -= g.c[r].ap / g.c[r].p;
      if (j == r)
        c.inv = c.r = 0;
      c.d = c.inv * c.r;
    }
    sum += c.d * c.r;
  }
  reduce(sum, &g.s->rz);
}
// Try the previous pressure. Reject a warm guess if its preconditioned
// residual exceeds the zero-pressure one, e.g. at a newly wetted wall.
__global__ void trial(Args g) {
  IDX;
  float sum = 0;
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    int j = g.list[k];
    Cell &c = g.c[j];
    float p = c.inv ? g.warm[j] : 0;
    float r = c.r;
    for (int a = 0; a < 3; a++) {
      int d = g.stride(a);
      r -= g.face(j, a).beta * (p - (g.c[j - d].inv ? g.warm[j - d] : 0)) +
           g.face(j + d, a).beta * (p - (g.c[j + d].inv ? g.warm[j + d] : 0));
    }
    c.ap = r;
    sum += c.inv * r * r;
  }
  reduce(sum, &g.s->next);
}
__global__ void initialize(Args g) {
  IDX;
  bool accept = g.warm && g.s->next < g.s->rz;
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    int j = g.list[k];
    Cell &c = g.c[j];
    c.p = accept && c.inv ? g.warm[j] : 0;
    if (accept)
      c.r = c.inv ? c.ap : 0;
    c.d = c.inv * c.r;
  }
}
__global__ void start_pcg(Args g) {
  if (g.warm && g.s->next < g.s->rz)
    g.s->rz = g.s->next;
  g.s->next = 0;
  if (g.poly_pcg)
    g.s->rz = 0;
}
// Symmetric first-order Neumann expansion. Normalized adjacency has
// spectrum in [-1,1]; omega below one keeps the polynomial SPD.
__global__ void polynomial(Args g, bool first) {
  IDX;
  if (!first && g.s->rz <= g.tolerance * g.tolerance * g.s->initial)
    return;
  float sum = 0;
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    int j = g.list[k];
    Cell &c = g.c[j];
    float r = 0;
    for (int a = 0; a < 3; a++) {
      int d = g.stride(a);
      Cell &l = g.c[j - d], &h = g.c[j + d];
      r +=
          g.face(j, a).beta * l.inv * l.r + g.face(j + d, a).beta * h.inv * h.r;
    }
    c.ap = c.inv * (c.r + .90f * r);
    if (first)
      c.d = c.ap;
    sum += c.r * c.ap;
  }
  reduce(sum, first ? &g.s->rz : &g.s->next);
}
D bool converged(Args g) {
  return g.s->rz <= g.tolerance * g.tolerance * g.s->initial;
}
D void pcg_matvec(Args g) {
  if (converged(g) || blockIdx.x * blockDim.x >= g.s->active)
    return;
  IDX;
  float sum = 0;
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    int j = g.list[k];
    Cell &c = g.c[j];
    float y = 0;
    for (int a = 0; a < 3; a++) {
      int s = g.stride(a);
      y += g.face(j, a).beta * (c.d - g.c[j - s].d) +
           g.face(j + s, a).beta * (c.d - g.c[j + s].d);
    }
    if (!c.inv)
      c.p = y = 0;
    c.ap = y;
    sum += c.d * y;
  }
  reduce(sum, &g.s->dAd);
}
D void pcg_update(Args g) {
  if (converged(g) || blockIdx.x * blockDim.x >= g.s->active)
    return;
  IDX;
  float sum = 0, alpha = g.s->dAd > 1e-25f ? g.s->rz / g.s->dAd : 0;
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    Cell &c = g.c[g.list[k]];
    c.p += alpha * c.d;
    c.r -= alpha * c.ap;
    sum += c.r * c.r * c.inv;
  }
  if (!g.poly_pcg)
    reduce(sum, &g.s->next);
}
D void pcg_direction(Args g) {
  if (converged(g) || blockIdx.x * blockDim.x >= g.s->active)
    return;
  IDX;
  float beta = g.s->rz > 1e-25f ? g.s->next / g.s->rz : 0;
  for (int k = i; k < g.s->active; k += blockDim.x * gridDim.x) {
    Cell &c = g.c[g.list[k]];
    c.d = (g.poly_pcg ? c.ap : c.r * c.inv) + beta * c.d;
  }
}
D void pcg_finish(Args g, int iter) {
  if (converged(g))
    return;
  if (!iter)
    g.s->initial = g.s->rz;
  g.s->rz = g.s->next;
  g.s->final = g.s->next;
  g.s->next = 0;
  g.s->dAd = 0;
}
__global__ void matvec(Args g) { pcg_matvec(g); }
__global__ void update(Args g) { pcg_update(g); }
__global__ void direction(Args g) { pcg_direction(g); }
__global__ void finish(Args g, int iter) { pcg_finish(g, iter); }
// Fully resident cooperative PCG. Finishing a converged solve leaves
// no empty iterations to dispatch. The graph fallback uses identical
// algebra and the same stopping criterion.
__global__ void fused_pcg(Args g) {
  auto all = cooperative_groups::this_grid();
  for (int k = 0; k < g.iters; k++) {
    if (converged(g))
      break;
    pcg_matvec(g);
    all.sync();
    pcg_update(g);
    all.sync();
    if (k + 1 < g.iters)
      pcg_direction(g);
    all.sync();
    if (!blockIdx.x && !threadIdx.x)
      pcg_finish(g, k);
    all.sync();
  }
}
