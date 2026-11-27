// Read-only observation of current FB rows in the 314/kp4 affine fixture.
#include <cuda_runtime.h>
struct Probe {
  int cap, state_width, input_width, data_width, soft, vertices, limit;
  int *count;
  float *out;
  const int *status, *rows, *owner, *ids;
  const float *state, *weights, *data, *input, *compliance, *trial, *pose, *dx,
      *basis, *material, *anchor, *anchorpose;
};
constexpr int width = 48;
__device__ float history_n(const float *s) {
  return s[0] * s[4] + s[1] * s[5] + s[2] * s[6];
}
__global__ void next_outer(int *count) { count[5]++; }
__global__ void observe(Probe p, int phase) {
  int outer = p.count[5] - 1;
  if (outer < 0 || outer >= 5)
    return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (phase == 0 && i >= p.status[1])
    return;
  if (phase && (i >= p.count[outer] || i >= p.limit))
    return;
  float *row = p.out + (outer * p.limit + i) * width;
  int h;
  if (phase == 0) {
    h = p.rows[i];
    if (h < 0 || h >= p.cap)
      return;
    int finger = -1;
    bool cloth = false;
    for (int j = 0; j < 4; j++) {
      int v = p.ids[j * p.cap + h];
      if (v >= 0 && v < p.vertices) {
        int b = p.owner[v];
        if (b == 8 || b == 9)
          finger = b;
        cloth |= b < 0;
      }
    }
    if (cloth && finger < 0) {
      // The 41-by-41 cloth folds at material row 20 in this fixture.
      bool low = false, high = false, central = true;
      for (int j = 0; j < 4; j++) {
        int v = p.ids[j * p.cap + h];
        if (v < 0)
          continue;
        central &=
            p.owner[v] < 0 && v % 41 >= 19 && v % 41 <= 21 &&
            (v / 41 == 18 || v / 41 == 19 || v / 41 == 21 || v / 41 == 22);
        low |= v / 41 < 20;
        high |= v / 41 > 20;
      }
      if (central && low && high)
        finger = 10;
    }
    if (!cloth || finger < 0)
      return;
    int k = atomicAdd(p.count + outer, 1);
    if (k >= p.limit)
      return;
    row = p.out + (outer * p.limit + k) * width;
    row[0] = h;
    row[1] = finger;
    for (int j = 0; j < 4; j++) {
      row[2 + j] = p.ids[j * p.cap + h];
      row[6 + j] = p.weights[j * p.cap + h];
    }
  } else
    h = int(row[0]);
  const float *s = p.state + h * p.state_width,
              *in = p.input + h * p.input_width;
  if (phase == 2) {
    row[23] = history_n(s);
  }
  if (phase == 0) {
    row[10] = history_n(s);
    row[11] = p.compliance[h];
    row[12] = p.data[14 * p.cap + h];
    row[13] = p.data[15 * p.cap + h];
    row[14] = 0;
    row[15] = 0;
    for (int k = 0; k < 3; k++) {
      row[24 + k] = s[4 + k];
      row[14] += s[4 + k] * in[8 + k];
    }
    constexpr int idx[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    for (int k = 0; k < 3; k++)
      for (int l = 0; l < 3; l++)
        row[15] += s[4 + k] * in[11 + idx[k][l]] * s[4 + l];
  }
  if (phase == 1) {
    row[22] = in[17] * s[4] + in[18] * s[5] + in[19] * s[6];
  }
  double rel[3] = {}, delta[3] = {};
  for (int j = 0; j < 4; j++) {
    int v = int(row[2 + j]);
    if (v < 0)
      continue;
    double w = row[6 + j];
    if (!w)
      continue;
    int b = p.owner[v];
    int marker = p.data_width > 16 ? int(p.data[(16 + j) * p.cap + h]) - 1 : -1;
    double local[3] = {};
    for (int k = 0; k < 3 && b >= 0; k++)
      local[k] = marker >= 0 ? p.data[(20 + 3 * j + k) * p.cap + h]
                             : p.material[(v - p.soft) * 3 + k];
    auto q = phase == 2 ? p.anchor : p.trial;
    auto pose = phase == 2 ? p.anchorpose : p.pose;
    for (int k = 0; k < 3; k++) {
      double x = q[3 * v + k];
      if (marker >= 0) {
        x = pose[marker * 12 + k];
        for (int a = 0; a < 3; a++)
          x += pose[marker * 12 + 3 + 3 * a + k] * local[a];
      }
      rel[k] += w * x;
      if (phase == 1) {
        double step = 0;
        if (b < 0)
          step = p.dx[3 * v + k];
        else
          for (int c = 0; c < 12; c++) {
            double coeff = p.basis[(b * 12 + k) * 12 + c];
            for (int a = 0; a < 3; a++)
              coeff += p.basis[(b * 12 + 3 + 3 * a + k) * 12 + c] * local[a];
            step += coeff * p.dx[p.soft * 3 + b * 12 + c];
          }
        delta[k] += w * step;
      }
    }
  }
  double gap = -row[13], dn = 0;
  for (int k = 0; k < 3; k++) {
    gap += row[24 + k] * rel[k];
    dn += row[24 + k] * delta[k];
  }
  if (phase == 0)
    row[16] = gap;
  if (phase == 1) {
    row[17] = dn;
    row[18] = gap + dn;
    for (int k = 0; k < 3; k++)
      row[27 + k] = in[17 + k];
  }
  if (phase == 2) {
    row[19] = gap;
    for (int k = 0; k < 3; k++)
      row[30 + k] = s[k];
  }
}
extern "C" void probe_rows(Probe p, int phase, cudaStream_t stream) {
  if (!phase)
    next_outer<<<1, 1, 0, stream>>>(p.count);
  int n = phase ? p.limit : p.cap;
  observe<<<(n + 127) / 128, 128, 0, stream>>>(p, phase);
}
