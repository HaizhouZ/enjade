// SPDX-License-Identifier: Apache-2.0
// Material, contact and DAT expressions adapted from the local Newton
// experiment. Original Newton helpers: Copyright (c) 2025-2026 The Newton
// Developers. Edge closest points adapted from NVIDIA Warp; see THIRD_PARTY.md.
// These are inline device functions; TileLang owns all kernel scheduling.
#pragma once
#include <cuda_runtime.h>
namespace vl {
#define D __device__ __forceinline__
struct V {
  float x, y, z;
  D V(float a = 0) : x(a), y(a), z(a) {}
  D V(float a, float b, float c) : x(a), y(b), z(c) {}
  D float &operator[](int i) { return (&x)[i]; }
  D float operator[](int i) const { return (&x)[i]; }
};
D V operator+(V a, V b) { return V(a.x + b.x, a.y + b.y, a.z + b.z); }
D V operator-(V a, V b) { return V(a.x - b.x, a.y - b.y, a.z - b.z); }
D V operator-(V a) { return V(-a.x, -a.y, -a.z); }
D V operator*(V a, float t) { return V(a.x * t, a.y * t, a.z * t); }
D V operator*(float t, V a) { return a * t; }
D V operator/(V a, float t) { return a * (1.f / t); }
D V &operator+=(V &a, V b) {
  a = a + b;
  return a;
}
D float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D V cross(V a, V b) {
  return V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
D float norm(V a) { return sqrtf(dot(a, a)); }
D V unit(V a) {
  float l = norm(a);
  return l > 0 ? a / l : V();
}
D V load(const float *p, int i) {
  return V(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
}
D void store(float *p, int i, V a) {
  p[3 * i] = a.x;
  p[3 * i + 1] = a.y;
  p[3 * i + 2] = a.z;
}
D float clamp(float v, float a, float b) { return fminf(fmaxf(v, a), b); }
struct M {
  float v[9];
  D M(float diag = 0) {
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++)
        v[3 * a + b] = a == b ? diag : 0;
  }
  D float &at(int a, int b) { return v[3 * a + b]; }
  D float at(int a, int b) const { return v[3 * a + b]; }
};
D void outer_add(M &h, V a, V b, float t) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      h.at(i, j) += t * a[i] * b[j];
}
D V mv(M h, V a) {
  return V(h.at(0, 0) * a.x + h.at(0, 1) * a.y + h.at(0, 2) * a.z,
           h.at(1, 0) * a.x + h.at(1, 1) * a.y + h.at(1, 2) * a.z,
           h.at(2, 0) * a.x + h.at(2, 1) * a.y + h.at(2, 2) * a.z);
}
D V mtv(M h, V a) {
  return V(h.at(0, 0) * a.x + h.at(1, 0) * a.y + h.at(2, 0) * a.z,
           h.at(0, 1) * a.x + h.at(1, 1) * a.y + h.at(2, 1) * a.z,
           h.at(0, 2) * a.x + h.at(1, 2) * a.y + h.at(2, 2) * a.z);
}
D M skew(V v) {
  M m;
  m.at(0, 1) = -v.z;
  m.at(0, 2) = v.y;
  m.at(1, 0) = v.z;
  m.at(1, 2) = -v.x;
  m.at(2, 0) = -v.y;
  m.at(2, 1) = v.x;
  return m;
}
D M normalized_derivative(float l, V n, M a) {
  M b;
  for (int j = 0; j < 3; j++) {
    V col(a.at(0, j), a.at(1, j), a.at(2, j));
    col = (col - n * dot(n, col)) / l;
    for (int i = 0; i < 3; i++)
      b.at(i, j) = col[i];
  }
  return b;
}
D V angle_derivative(V n1, V n2, V e, M a, M b, float sn, float cs) {
  return (mtv(b, cross(e, n1)) - mtv(a, cross(e, n2))) * cs -
         (mtv(a, n2) + mtv(b, n1)) * sn;
}
D float det(M a) {
  return a.at(0, 0) * (a.at(1, 1) * a.at(2, 2) - a.at(1, 2) * a.at(2, 1)) -
         a.at(0, 1) * (a.at(1, 0) * a.at(2, 2) - a.at(1, 2) * a.at(2, 0)) +
         a.at(0, 2) * (a.at(1, 0) * a.at(2, 1) - a.at(1, 1) * a.at(2, 0));
}
D V solve(M h, V f) {
  V a(h.at(0, 0), h.at(1, 0), h.at(2, 0)),
      b(h.at(0, 1), h.at(1, 1), h.at(2, 1)),
      c(h.at(0, 2), h.at(1, 2), h.at(2, 2));
  float determinant = det(h);
  if (fabsf(determinant) <= 1.e-8f)
    return V();
  return V(dot(cross(b, c), f), dot(cross(c, a), f), dot(cross(a, b), f)) /
         determinant;
}
D void membrane(int id, int order, const int *ids, const float *pose,
                const float *mat, const float *area, const float *q,
                const float *old, float dt, V &force, M &h) {
  const float mu = mat[5 * id], lam = mat[5 * id + 1], damp = mat[5 * id + 2];
  if (mu <= 0 && lam <= 0)
    return;
  int a = ids[3 * id], b = ids[3 * id + 1], c = ids[3 * id + 2];
  const float *p = pose + 4 * id;
  V e0 = load(q, b) - load(q, a), e1 = load(q, c) - load(q, a);
  V f0 = e0 * p[0] + e1 * p[2], f1 = e0 * p[1] + e1 * p[3];
  float aa = dot(f0, f0), bb = dot(f1, f1), ab = dot(f0, f1),
        J = sqrtf(fmaxf(aa * bb - ab * ab, 1.e-20f));
  float ln = lam + mu;
  float safe = copysignf(fmaxf(fabsf(ln), 1.e-6f), ln);
  float alpha = 1.f + mu / safe, s = ln * (J - alpha);
  V g0 = (f0 * bb - f1 * ab) / J, g1 = (f1 * aa - f0 * ab) / J;
  float m0 = p[0] * float(order == 1) - p[0] * float(order == 0) +
             p[2] * float(order == 2) - p[2] * float(order == 0);
  float m1 = p[1] * float(order == 1) - p[1] * float(order == 0) +
             p[3] * float(order == 2) - p[3] * float(order == 0);
  V f = -((mu * f0 + s * g0) * m0 + (mu * f1 + s * g1) * m1);
  float r = fmaxf(0.f, s) / J;
  V dj = g0 * m0 + g1 * m1, w = f1 * m0 - f0 * m1;
  M hh(mu * (m0 * m0 + m1 * m1) +
       r * (m0 * m0 * bb + m1 * m1 * aa - 2.f * m0 * m1 * ab));
  outer_add(hh, dj, dj, ln - r);
  outer_add(hh, w, w, -r);
  if (damp > 0) {
    V e0p = load(old, b) - load(old, a), e1p = load(old, c) - load(old, a),
      p0 = e0p * p[0] + e1p * p[2], p1 = e0p * p[1] + e1p * p[3];
    float r0 = (aa - dot(p0, p0)) / dt, r1 = (ab - dot(p0, p1)) / dt,
          r2 = (bb - dot(p1, p1)) / dt;
    V v0 = 2.f * m0 * f0, v1 = m0 * f1 + m1 * f0, v2 = 2.f * m1 * f1;
    f += -damp * (v0 * r0 + v1 * (2.f * r1) + v2 * r2);
    outer_add(hh, v0, v0, damp / dt);
    outer_add(hh, v1, v1, 2.f * damp / dt);
    outer_add(hh, v2, v2, damp / dt);
  }
  force += f * area[id];
  for (int j = 0; j < 9; j++)
    h.v[j] += hh.v[j] * area[id];
}
D void tet(int id, int order, const int *ids, const float *pose,
           const float *mat, const float *q, const float *old, float dt,
           V &force, M &h) {
  float mu = mat[3 * id], ln = mat[3 * id + 1] + mu, damp = mat[3 * id + 2];
  if (mu <= 0 && mat[3 * id + 1] <= 0)
    return;
  const float *p = pose + 9 * id;
  M P;
  for (int j = 0; j < 9; j++)
    P.v[j] = p[j];
  float vol = 1.f / (det(P) * 6.f);
  int a = ids[4 * id];
  V e[3];
  for (int j = 0; j < 3; j++)
    e[j] = load(q, ids[4 * id + j + 1]) - load(q, a);
  V f[3];
  for (int j = 0; j < 3; j++)
    f[j] = e[0] * p[j] + e[1] * p[3 + j] + e[2] * p[6 + j];
  V cof[3] = {cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])};
  float J = dot(f[0], cof[0]);
  float alpha = 1.f + mu / copysignf(fmaxf(fabsf(ln), 1.e-6f), ln);
  float s = ln * (J - alpha);
  V m;
  for (int j = 0; j < 3; j++)
    m[j] = order == 0 ? -(p[j] + p[3 + j] + p[6 + j]) : p[3 * (order - 1) + j];
  V cm = cof[0] * m.x + cof[1] * m.y + cof[2] * m.z;
  force += -vol * (mu * (f[0] * m.x + f[1] * m.y + f[2] * m.z) + s * cm);
  for (int j = 0; j < 3; j++)
    h.at(j, j) += vol * mu * dot(m, m);
  outer_add(h, cm, cm, vol * ln);
  if (damp > 0) {
    V ep[3], fp[3];
    for (int j = 0; j < 3; j++)
      ep[j] = load(old, ids[4 * id + j + 1]) - load(old, a);
    for (int j = 0; j < 3; j++)
      fp[j] = ep[0] * p[j] + ep[1] * p[3 + j] + ep[2] * p[6 + j];
    for (int j = 0; j < 3; j++)
      for (int k = j; k < 3; k++) {
        V grad = f[k] * m[j] + f[j] * m[k];
        float rate = (dot(f[j], f[k]) - dot(fp[j], fp[k])) / dt,
              weight = j == k ? 1.f : 2.f;
        force += -vol * damp * weight * rate * grad;
        outer_add(h, grad, grad, vol * damp * weight / dt);
      }
  }
}
D bool bend_geometry(const float *q, const int *ids, V *grads, float &theta) {
  V x0 = load(q, ids[0]), x1 = load(q, ids[1]), x2 = load(q, ids[2]),
    x3 = load(q, ids[3]);
  V a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1, e = x3 - x2;
  V n1 = cross(a, b), n2 = cross(c, d);
  float l1 = norm(n1), l2 = norm(n2), le = norm(e);
  if (l1 < 1.e-6f || l2 < 1.e-6f || le < 1.e-6f)
    return false;
  n1 = n1 / l1;
  n2 = n2 / l2;
  V eh = e / le;
  float sn = dot(cross(n1, n2), eh), cs = dot(n1, n2);
  theta = atan2f(sn, cs);
  M a0 = normalized_derivative(l1, n1, skew(e)),
    b1 = normalized_derivative(l2, n2, skew(-e)),
    a2 = normalized_derivative(l1, n1, skew(-b)),
    b2 = normalized_derivative(l2, n2, skew(c)),
    a3 = normalized_derivative(l1, n1, skew(a)),
    b3 = normalized_derivative(l2, n2, skew(-d));
  grads[0] = angle_derivative(n1, n2, eh, a0, M(), sn, cs);
  grads[1] = angle_derivative(n1, n2, eh, M(), b1, sn, cs);
  grads[2] = angle_derivative(n1, n2, eh, a2, b2, sn, cs);
  grads[3] = angle_derivative(n1, n2, eh, a3, b3, sn, cs);
  return true;
}
D void bending(int id, int order, const int *ids, const float *mat,
               const float *angles, const float *lengths, const float *q,
               const float *old, float dt, V &force, M &h) {
  float stiff = mat[2 * id], damp = mat[2 * id + 1];
  if (stiff <= 0 || ids[4 * id] < 0 || ids[4 * id + 1] < 0)
    return;
  V g[4];
  float theta;
  if (!bend_geometry(q, ids + 4 * id, g, theta))
    return;
  V grad = g[order];
  float k = stiff * lengths[id];
  force += -k * (theta - angles[id]) * grad;
  outer_add(h, grad, grad, k);
  if (damp > 0) {
    V gp[4];
    float prev;
    if (bend_geometry(old, ids + 4 * id, gp, prev)) {
      float dtheta = theta - prev;
      if (dtheta > 3.141592653589793f)
        dtheta -= 6.283185307179586f;
      else if (dtheta < -3.141592653589793f)
        dtheta += 6.283185307179586f;
      force += -damp * lengths[id] * (dtheta / dt) * grad;
      outer_add(h, grad, grad, damp * lengths[id] / dt);
    }
  }
}
D V projected(float depth, V slip, V normal, float k, float mu, V lam, float c0,
              float alpha) {
  float eff = depth < 0 ? depth : depth - alpha * c0, oldn = dot(lam, normal),
        fn = fmaxf(0.f, oldn + k * eff);
  V tangent = lam - normal * oldn - k * (slip - normal * dot(normal, slip));
  float l = norm(tangent), lim = mu * fn;
  if (l > lim && l > 0)
    tangent = tangent * (lim / l);
  return normal * fn + tangent;
}
D void contact_geometry(int id, const int *I, const float *F, const float *q,
                        V &slip, float &depth) {
  const int *ids = I + I[17];
  const float *w = F + I[44];
  V x, old;
  for (int j = 0; j < 4; j++) {
    int v = ids[4 * id + j];
    if (v >= 0) {
      x += load(q, v) * w[4 * id + j];
      old += load(F + I[33], v) * w[4 * id + j];
    }
  }
  slip = x - old - load(F + I[47], id);
  depth = F[I[46] + 7 * id + 5] - dot(load(F + I[45], id), x);
}
D void contact(int id, int slot, const int *I, const float *F, const float *q,
               const float *lam, const float *ks, float dt, V &force, M &h) {
  V slip;
  float depth;
  contact_geometry(id, I, F, q, slip, depth);
  const float *p = F + I[46] + 7 * id;
  V n = load(F + I[45], id);
  float k = ks[id], mu = p[1], kd = p[2], weight = F[I[44] + 4 * id + slot];
  V fc = projected(depth, slip, n, k, mu, load(lam, id), p[3], p[4]);
  M hc;
  if (dot(fc, n) > 0) {
    outer_add(hc, n, n, k);
    if (mu > 0) {
      for (int j = 0; j < 3; j++)
        hc.at(j, j) += k;
      outer_add(hc, n, n, -k);
    }
    float approach = dot(n, slip);
    if (approach < 0) {
      fc += -(kd / dt) * approach * n;
      outer_add(hc, n, n, kd / dt);
    }
  }
  force += weight * fc;
  for (int j = 0; j < 9; j++)
    h.v[j] += weight * weight * hc.v[j];
}
D void local_solve(int v, const int *I, const float *F, const float *q,
                   float *d, const float *lam, const float *ks, int lanes) {
  int lane = threadIdx.x % lanes;
  if (!(I[I[4] + v] & 1) || F[I[32] + v] == 0) {
    if (lane == 0)
      store(d, v, V());
    return;
  }
  unsigned mask = lanes == 32 ? 0xffffffffu
                              : (((1u << lanes) - 1u)
                                 << ((threadIdx.x & 31) / lanes * lanes));
  float dt = F[I[48]], mass = F[I[32] + v];
  V force;
  M h;
  for (int j = I[I[11] + v] + lane; j < I[I[11] + v + 1]; j += lanes) {
    int e = I[I[12] + j];
    membrane(e / 3, e % 3, I + I[8], F + I[36], F + I[37], F + I[38], q,
             F + I[33], dt, force, h);
  }
  for (int j = I[I[15] + v] + lane; j < I[I[15] + v + 1]; j += lanes) {
    int e = I[I[16] + j];
    bending(e / 4, e % 4, I + I[10], F + I[41], F + I[42], F + I[43], q,
            F + I[33], dt, force, h);
  }
  for (int j = I[I[13] + v] + lane; j < I[I[13] + v + 1]; j += lanes) {
    int e = I[I[14] + j];
    tet(e / 4, e % 4, I + I[9], F + I[39], F + I[40], q, F + I[33], dt, force,
        h);
  }
  V cf;
  M ch;
  for (int j = I[I[18] + v] + lane; j < I[I[18] + v + 1]; j += lanes) {
    int e = I[I[19] + j];
    contact(e / 4, e % 4, I, F, q, lam, ks, dt, cf, ch);
  }
  for (int offset = lanes / 2; offset > 0; offset /= 2) {
    for (int j = 0; j < 3; j++) {
      force[j] += __shfl_down_sync(mask, force[j], offset, lanes);
      cf[j] += __shfl_down_sync(mask, cf[j], offset, lanes);
    }
    for (int j = 0; j < 9; j++) {
      h.v[j] += __shfl_down_sync(mask, h.v[j], offset, lanes);
      ch.v[j] += __shfl_down_sync(mask, ch.v[j], offset, lanes);
    }
  }
  if (lane != 0)
    return;
  float invdt2 = 1.f / (dt * dt);
  for (int j = 0; j < 3; j++)
    h.at(j, j) += mass * invdt2;
  for (int j = 0; j < 9; j++)
    h.v[j] += ch.v[j];
  force += (load(F + I[34], v) - load(q, v)) * (mass * invdt2) + cf;
  store(d, v, load(d, v) + solve(h, force));
}
D V closest_triangle(V a, V b, V c, V p) {
  V ab = b - a, ac = c - a, ap = p - a;
  float d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0)
    return a;
  V bp = p - b;
  float d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3)
    return b;
  V cp = p - c;
  float d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6)
    return c;
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0)
    return a + ab * (d1 / (d1 - d3));
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0)
    return a + ac * (d2 / (d2 - d6));
  float va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
    return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  float inv = 1.f / (va + vb + vc);
  return a + ab * (vb * inv) + ac * (vc * inv);
}
D float diff_product(float a, float b, float c, float d) {
  float cd = c * d;
  float err = fmaf(-c, d, cd);
  return fmaf(a, b, -cd) + err;
}
D V edge_st(V p1, V q1, V p2, V q2) {
  V d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  float a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r), s = 0, t = 0;
  bool dg1 = a <= 1.e-6f, dg2 = e <= 1.e-6f;
  if (dg1 && dg2) {
  } else if (dg1)
    t = clamp(f / e, 0, 1);
  else if (dg2)
    s = clamp(-dot(d1, r) / a, 0, 1);
  else {
    float c = dot(d1, r), b = dot(d1, d2), den = diff_product(a, e, b, b);
    float si = den > 0 ? clamp(diff_product(b, f, c, e) / den, 0, 1) : 0;
    float ti = (b * si + f) / e;
    if (ti < 0)
      s = clamp(-c / a, 0, 1);
    else if (ti > 1) {
      s = clamp((b - c) / a, 0, 1);
      t = 1;
    } else {
      s = si;
      t = ti;
    }
  }
  return V(s, t, 0);
}
D V robust_normal(V a, V b, V c, V d) {
  V v = b - a, w = d - c;
  v = norm(v) > 1.e-6f ? unit(v) : V();
  w = norm(w) > 1.e-6f ? unit(w) : V();
  V n = cross(v, w);
  if (norm(n) > 1.e-6f)
    return unit(n);
  V ref = norm(v) > 1.e-6f ? v : w;
  if (norm(ref) <= 1.e-6f)
    return V(1, 0, 0);
  V bridge = .5f * ((c + d) - (a + b));
  if (norm(bridge) > 1.e-6f) {
    n = cross(ref, unit(bridge));
    if (norm(n) > 1.e-6f)
      return unit(n);
  }
  V axis = fabsf(ref.x) > .9f ? V(0, 1, 0) : V(1, 0, 0);
  n = cross(ref, axis);
  if (norm(n) > 1.e-6f)
    return unit(n);
  n = cross(ref, V(0, 0, 1));
  return norm(n) > 1.e-6f ? unit(n) : V(1, 0, 0);
}
D bool hit(V v, V delta, V n, V plane, float far) {
  float nv = dot(n, delta);
  if (fabsf(nv) < 1.e-6f)
    return false;
  float t = -dot(n, v - plane) / nv;
  return t >= -1.e-8f && t <= 1.f + far;
}
D float factor(V v, V delta, V n, V plane, float eps, float gamma) {
  float den = dot(n, delta);
  if (fabsf(den) < eps)
    return 1.f;
  float t = dot(n, plane - v) / den;
  if (t < 0)
    return 1.f;
  return clamp(fminf(t * gamma, t - 1.e-3f), 0, 1);
}
D void candidate(int id, const int *I, const float *F, const float *d,
                 float *factors) {
  const int *item = I + I[20] + 5 * id;
  V r[4], v[4];
  for (int j = 0; j < 4; j++) {
    r[j] = load(F + I[35], item[j + 1]);
    v[j] = load(d, item[j + 1]);
  }
  V n, plane, sep;
  bool dummy[4] = {false, false, false, false};
  if (item[0] == 0) {
    V close = closest_triangle(r[1], r[2], r[3], r[0]);
    sep = r[0] - close;
    if (norm(sep) < 1.e-12f) {
      n = V();
      plane = r[0];
    } else {
      n = unit(sep);
      float a = fmaxf(-dot(n, v[0]), 0.f),
            b = fmaxf(fmaxf(dot(n, v[1]), dot(n, v[2])),
                      fmaxf(dot(n, v[3]), 0.f));
      plane =
          close + sep * ((a + b) == 0 ? .5f : clamp(b / (a + b), .05f, .95f));
      dummy[0] = a == 0 || !hit(r[0], v[0], n, plane, 1.e-8f);
      for (int j = 1; j < 4; j++)
        dummy[j] = b == 0 || !hit(r[j], v[j], n, plane, 1.e-8f);
    }
  } else {
    V st = edge_st(r[0], r[1], r[2], r[3]), c1 = r[0] + (r[1] - r[0]) * st.x,
      c2 = r[2] + (r[3] - r[2]) * st.y;
    sep = c1 - c2;
    if (norm(sep) < 1.e-12f) {
      n = robust_normal(r[0], r[1], r[2], r[3]);
      plane = c1 * .5f + c2 * .5f;
    } else {
      n = unit(sep);
      float a = fmaxf(fmaxf(-dot(n, v[0]), -dot(n, v[1])), 0.f),
            b = fmaxf(fmaxf(dot(n, v[2]), dot(n, v[3])), 0.f);
      plane = c2 + sep * ((a + b) == 0 ? .5f : clamp(b / (a + b), .05f, .95f));
      for (int j = 0; j < 4; j++)
        dummy[j] = (j < 2 ? a : b) == 0 || !hit(r[j], v[j], n, plane, 1.e-6f);
    }
  }
  for (int j = 0; j < 4; j++)
    if (!dummy[j]) {
      float t = factor(r[j], v[j], n, plane, F[I[49]], F[I[50]]);
      atomicMin(reinterpret_cast<int *>(factors + item[j + 1]),
                __float_as_int(t));
    }
}
D void dual(int id, const int *I, const float *F, const float *q, float *lam,
            float *ks) {
  V slip;
  float depth;
  contact_geometry(id, I, F, q, slip, depth);
  const float *p = F + I[46] + 7 * id;
  V n = load(F + I[45], id),
    f = projected(depth, slip, n, ks[id], p[1], load(lam, id), p[3], p[4]);
  store(lam, id, f);
  if (dot(f, n) > 0)
    ks[id] += p[6] * fmaxf(depth, 0.f);
}
// Index lists are rebuilt whenever collision candidates change. They contain
// the current color and all candidate endpoints; other state is unchanged.
D void apply_sparse(int index, int color, const int *I, const float *F,
                    float *q, float *d, const float *ts) {
  int begin = I[I[21] + color], end = I[I[21] + color + 1];
  if (index >= end - begin) return;
  int v = I[I[22] + begin + index];
  V delta = load(d, v) * ts[v];
  store(d, v, delta);
  store(q, v, load(F + I[35], v) + delta);
}
D void apply_dat_vertex(int index, const int *I, const float *F,
                        float *q, float *d, const float *ts) {
  if (index >= I[24]) return;
  int v = I[I[23] + index];
  V delta = load(d, v) * ts[v];
  store(d, v, delta);
  store(q, v, load(F + I[35], v) + delta);
}
D void apply_non_candidate(int v, int color, const int *I, const float *F,
                          float *q, float *d) {
  if (v >= I[0] || I[I[25] + v] || I[I[5] + v] != color) return;
  store(q, v, load(F + I[35], v) + load(d, v));
}
D void mark_candidate(int id, const int *I, int *mask) {
  if (id >= I[2]) return;
  for (int j = 0; j < 4; ++j) atomicExch(mask + I[I[20] + 5*id + 1+j], 1);
}
D void emit_member(int v, int n, const int *mask, int *I) {
  if (v >= n) return;
  I[I[25] + v] = mask[v];
  if (mask[v]) I[I[23] + atomicAdd(I+24, 1)] = v;
}
#undef D
} // namespace vl
