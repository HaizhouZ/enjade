// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Transfer accepted contact state between bindings. Scratch and hash
// tables belong to the new solver, including its new BSR incidence ranks.
#include <cuda_runtime.h>

namespace {
constexpr int threads = 128;
__device__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }

struct ContactSlots {
  int *keys, *ids;
  float *weights, *data, *state;
  int *previous, *control, *masks;
  float *area;
};
struct ContactRemap {
  ContactSlots src, dst;
  int *rows, *free_count;
  const int *moved, *features;
  int *prefix;
  int cap, capacity, width, start, stop, shift, shape;
  // Particle cuts change only the masked grid prefix. FEM cuts instead
  // supply an explicit map up to the analytic feature range. Body order
  // is unchanged in both cases.
  __device__ int map(int v) const {
    if (v < 0)
      return v;
    return !features || v >= shape ? v + shift : features[v];
  }
};

__global__ void mark_survivors(ContactRemap a) {
  for (int r = tid(); r < a.src.control[1]; r += blockDim.x * gridDim.x) {
    int slot = a.src.previous[r];
    int keep = 1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int v = a.src.ids[j * a.cap + slot];
      if (v >= 0 && (a.map(v) < 0 || (a.moved && a.start <= v && v < a.stop &&
                                      a.moved[v - a.start])))
        keep = 0;
    }
    if (a.features) {
      int left = a.src.keys[slot], right = a.src.keys[slot + a.cap];
      int x = a.map(left), y = a.map(right);
      // The canonical ordering also fixes weight and normal orientation.
      if (x < 0 || y < 0 || ((left < right) != (x < y)))
        keep = 0;
      int u = __float_as_int(a.src.data[3 * a.cap + slot]);
      int v = __float_as_int(a.src.data[4 * a.cap + slot]);
      if (a.map(u) < 0 || a.map(v) < 0 || ((u < v) != (a.map(u) < a.map(v))))
        keep = 0;
    }
    a.prefix[r] = keep;
  }
}

__global__ void restore_contacts(ContactRemap a) {
  int n = a.src.control[1];
  if (!tid()) {
    int kept = a.prefix && n ? a.prefix[n - 1] : n;
    a.dst.control[1] = kept;
    // Fresh free list is [cap-1, ..., 0]. Occupy the first kept slots.
    *a.free_count = a.capacity - kept;
  }
  for (int r = tid(); r < n; r += blockDim.x * gridDim.x) {
    int out = r;
    if (a.prefix) {
      out = r ? a.prefix[r - 1] : 0;
      if (a.prefix[r] == out)
        continue;
    }
    int slot = a.src.previous[r];
    a.rows[out] = a.dst.previous[out] = out;
    a.dst.masks[out] = a.src.masks[slot];
    if (a.dst.area)
      a.dst.area[out] = a.src.area[slot];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      a.dst.keys[j * a.capacity + out] = a.map(a.src.keys[j * a.cap + slot]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int v = a.src.ids[j * a.cap + slot];
      a.dst.ids[j * a.capacity + out] = a.map(v);
      a.dst.weights[j * a.capacity + out] = a.src.weights[j * a.cap + slot];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      a.dst.state[8 * out + j] = a.src.state[8 * slot + j];
    for (int j = 0; j < a.width; ++j) {
      float value = a.src.data[j * a.cap + slot];
      // The two original carrier features are packed as integer bits.
      if (j == 3 || j == 4)
        value = __int_as_float(a.map(__float_as_int(value)));
      a.dst.data[j * a.capacity + out] = value;
    }
  }
}
} // namespace

extern "C" int vertex_remap_contacts(const void *ptr, int size, int grid,
                                     int mark, cudaStream_t stream) {
  const auto *a = static_cast<const ContactRemap *>(ptr);
  if (size != sizeof(ContactRemap) || grid < 1)
    return cudaErrorInvalidValue;
  if (mark)
    mark_survivors<<<grid, threads, 0, stream>>>(*a);
  else
    restore_contacts<<<grid, threads, 0, stream>>>(*a);
  return cudaGetLastError();
}
