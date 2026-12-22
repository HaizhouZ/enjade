// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#include <cuda_runtime.h>
#include <stdint.h>
using U64 = unsigned long long;
// Verify each key once, independently for VT and EE, including queue order reversal.
__global__ void visit(int2* queue, int* sizes, int cap, U64* tab, int* cnt, int pass) {
  int k = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
  int n = sizes[k], slots = 1 << (32 - __clz(2 * cap - 1)), mask = slots - 1;
  cnt += 3 * k;
  if (!i) {
    atomicAdd(cnt + pass, n);
    if (n < 0 || n > cap || sizes[0] + sizes[1] > cap) atomicAdd(cnt + 2, 1);
  }
  tab += k * slots;
  for (; i < min(n, cap); i += blockDim.x * gridDim.x) {
    int2 pair = queue[k ? cap - 1 - i : i];
    U64 key = (U64(pair.x + 1) << 32) | uint32_t(pair.y);
    int p = uint32_t(uint32_t(pair.x) * 2246822519u + uint32_t(pair.y) * 2654435761u) & mask;
    for (int t = 0; t <= mask; t++, p = (p + 1) & mask) {
      if (!pass) {
        auto old = atomicCAS(tab + p, 0ull, key);
        if (!old) break;
        if (old == key || t == mask) {
          atomicAdd(cnt + 2, 1);
          break;
        }
      } else {
        auto old = atomicCAS(tab + p, key, ~0ull);
        if (old == key) break;
        if (!old || t == mask) {
          atomicAdd(cnt + 2, 1);
          break;
        }
      }
    }
  }
}
extern "C" int vertex_schedule_visit_pairs(int2* queue, int* sizes, int cap, U64* tab, int* cnt, int pass, cudaStream_t st) {
  if (!pass) cudaMemsetAsync(tab, 0, 16ull * (1ull << (32 - __builtin_clz(2 * cap - 1))), st);
  visit<<<dim3(64, 2), 128, 0, st>>>(queue, sizes, cap, tab, cnt, pass);
  return cudaGetLastError();
}
