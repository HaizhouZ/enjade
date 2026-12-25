#pragma once

D V closest(V p, V a, V b, V c) {
  V ab = b - a, ac = c - a, ap = p - a;
  float d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0)
    return {1, 0, 0};
  V bp = p - b;
  float d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3)
    return {0, 1, 0};
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    float s = d1 / (d1 - d3);
    return {1 - s, s, 0};
  }
  V cp = p - c;
  float d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6)
    return {0, 0, 1};
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    float s = d2 / (d2 - d6);
    return {1 - s, 0, s};
  }
  float va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 >= d3 && d5 >= d6) {
    float s = (d4 - d3) / (d4 - d3 + d5 - d6);
    return {0, 1 - s, s};
  }
  float s = 1 / (va + vb + vc);
  return {va * s, vb * s, vc * s};
}
D V vertex(Args g, int k, float t) {
  return g.prev[k] + (g.now[k] - g.prev[k]) * t;
}
// Coplanarity of a linearly swept triangle and a linearly swept point
// is a cubic. Split at extrema to catch even two crossings in one interval.
D float cubic(V c, float d, float t) {
  return ((c.x * t + c.y) * t + c.z) * t + d;
}
D bool swept(Args g, I tri, V p, V end, V a, V b, V c, float t0, float t1, V &w,
             V &n) {
  V a0 = vertex(g, tri.x, t0), e = vertex(g, tri.y, t0) - a0,
    f = vertex(g, tri.z, t0) - a0;
  V de = b - a - e, df = c - a - f, r = p - a0, dr = end - a - r;
  V N = cross(e, f), M = cross(de, f) + cross(e, df), L = cross(de, df);
  V coef = {dot(dr, L), dot(r, L) + dot(dr, M), dot(r, M) + dot(dr, N)};
  float d = dot(r, N), A = 3 * coef.x, B = coef.y, C = coef.z;
  float disc = B * B - A * C;
  float l = 1, h = 1;
  if (disc > 0) {
    float q = -B - copysignf(sqrtf(disc), B);
    float x = A != 0 ? q / A : 1, y = q != 0 ? C / q : 1;
    l = sat(fminf(x, y));
    h = sat(fmaxf(x, y));
  }
  float left = 0;
  for (int k = 0; k < 3; k++) {
    float right = k == 0 ? l : k == 1 ? h : 1;
    float lo = left, hi = right;
    left = right;
    if (hi <= lo)
      continue;
    float s = cubic(coef, d, lo), t = cubic(coef, d, hi);
    if ((s > 0 && t > 0) || (s < 0 && t < 0) || (s == 0 && t == 0))
      continue;
    for (int it = 0; it < 19; it++) {
      float mid = .5f * (lo + hi);
      if (cubic(coef, d, mid) * s > 0)
        lo = mid;
      else
        hi = mid;
    }
    V u = e + de * hi, v = f + df * hi, z = r + dr * hi, m = cross(u, v);
    float area = dot(m, m);
    if (area < 1.e-24f)
      continue;
    float y = dot(cross(z, v), m) / area, zeta = dot(cross(u, z), m) / area;
    if (y < -.00002f || zeta < -.00002f || y + zeta > 1.00002f)
      continue;
    w = {1 - y - zeta, y, zeta};
    n = cross(b - a, c - a);
    n = n * ((s > 0 ? 1.f : -1.f) / fmaxf(norm(n), 1.e-15f));
    return true;
  }
  return false;
}
// Swept point vs linearly moving triangle. Solve crossings in relative
// coordinates using barycentric surface velocity and retain the incoming side.
D void constrain(Args g, V start, V &end, V &v, float t0, float t1,
                 bool feedback = true) {
  if (g.nt) {
    for (int pass = 0; pass < 4; pass++) {
      int best = -1;
      float depth = 0;
      V normal = {}, bary = {}, vw = {};
      for (int link = g.head[g.at(start)]; link >= 0; link = g.links[link].y) {
        int id = g.links[link].x;
        I tri = g.tri[id];
        V a = vertex(g, tri.x, t1), b = vertex(g, tri.y, t1),
          c = vertex(g, tri.z, t1);
        V w = closest(end, a, b, c);
        V vel = (interp(g.now, tri, w) - interp(g.prev, tri, w)) * (1 / g.dt);
        V r = start + vel * ((t1 - t0) * g.dt),
          q = end - (a * w.x + b * w.y + c * w.z);
        float dist = norm(q), u;
        V n;
        V da = g.now[tri.x] - g.prev[tri.x], db = g.now[tri.y] - g.prev[tri.y],
          dc = g.now[tri.z] - g.prev[tri.z];
        bool rotating =
            t1 > t0 && (dot(db - da, db - da) + dot(dc - da, dc - da) > 1e-15f);
        if (rotating && swept(g, tri, start, end, a, b, c, t0, t1, w, n)) {
          dist = dot(n, end - a);
          vel = (interp(g.now, tri, w) - interp(g.prev, tri, w)) * (1 / g.dt);
        } else if (!rotating && hit(r, end, a, b, c, u, w)) {
          n = cross(b - a, c - a);
          n = n * ((dot(n, r - a) >= 0 ? 1.f : -1.f) / norm(n));
          dist = dot(n, end - a);
          vel = (interp(g.now, tri, w) - interp(g.prev, tri, w)) * (1 / g.dt);
        } else if (dist < g.radius && dist > 1.e-10f)
          n = q * (1 / dist);
        else
          continue;
        if (g.radius - dist > depth) {
          best = id;
          depth = g.radius - dist;
          normal = n;
          bary = w;
          vw = vel;
        }
      }
      if (best < 0)
        break;
      end = end + normal * (depth + 1.e-7f);
      V dv = normal * fminf(0, dot(v - vw, normal));
      if (feedback)
        react(g, g.tri[best], bary, dv * (1000 * g.dp * g.dp * g.dp));
      v = v - dv;
    }
  }
  for (int a = 0; a < 3; a++) {
    float &p = (&end.x)[a], &s = (&v.x)[a], hi = (&g.box.x)[a] - g.radius;
    if (p < g.radius) {
      p = g.radius;
      s = fmaxf(s, 0);
    }
    if (p > hi) {
      p = hi;
      s = fminf(s, 0);
    }
  }
}
D bool near_mesh(Args g, V p) {
  int id = g.at(p);
  for (int k = g.head[id]; k >= 0; k = g.links[k].y) {
    if (!g.dirty)
      return true;
    I t = g.tri[g.links[k].x];
    V center = g.center(id);
    bool ok = true;
    for (int a = 0; a < 3; a++) {
      float lo = 1.e30f, hi = -1.e30f;
      for (int b = 0; b < 3; b++) {
        int v = (&t.x)[b];
        float l = (&g.prev[v].x)[a], r = (&g.now[v].x)[a];
        lo = fminf(lo, fminf(l, r));
        hi = fmaxf(hi, fmaxf(l, r));
      }
      float d = g.radius + 1.05f * g.h;
      if ((&center.x)[a] < lo - d || (&center.x)[a] > hi + d) {
        ok = false;
        break;
      }
    }
    if (ok)
      return true;
  }
  return false;
}
