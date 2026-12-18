// Both forced passes start a fresh page generation. Coalesce the group metadata
// writes and eliminate freeing/retaining pages that have just been invalidated.
struct Pages {
  int *control, *dirty, *free_stack, *page, *state, *heads, *lengths, *changed, *mask, *counts, *status;
  const int3* tri;
  const int* edge;
  int np, ng, nt, nd, nv, cap;
};
__global__ void clear_pages(Pages p) {
  if (!p.control[0]) return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!p.control[5]) {
    if (!i) atomicOr(p.status + 2, 5);
    return;
  }
  for (int j = i; j < p.nd; j += gridDim.x * blockDim.x) p.dirty[j] = 0;
  for (int j = i; j < p.np; j += gridDim.x * blockDim.x) {
    p.free_stack[j] = p.np - 1 - j;
    reinterpret_cast<int3*>(p.page)[j] = make_int3(-1, -1, 0);
  }
  for (int j = i; j < 8 * p.ng; j += gridDim.x * blockDim.x)
    reinterpret_cast<int4*>(p.mask)[j] = make_int4(0, 0, 0, 0);
  if (!i) {
    p.state[0] = p.np;
    p.state[1] = 0;
    p.state[2] = 0;
  }
}
__global__ void allocate_pages(Pages p) {
  if (!p.control[0] || !p.control[5]) return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!i) p.state[2] = min(p.control[1], p.cap);
  int n = i < p.ng ? p.counts[i] : 0, k = (n + 15) / 16;
  int lane = threadIdx.x % 32, scan = k;
#pragma unroll
  for (int j = 1; j <= 16; j *= 2) {
    int tmp = __shfl_up_sync(~0u, scan, j);
    if (lane >= j) scan += tmp;
  }
  int total = __shfl_sync(~0u, scan, 31), start = 0;
  if (!lane && total) {
    start = p.np - atomicSub(p.state, total);
    atomicMax(p.state + 1, start + total);
  }
  int first = __shfl_sync(~0u, start, 0) + scan - k;
  if (i >= p.ng) return;
  p.changed[i] = 1;
  p.lengths[i] = n;
  p.heads[i] = n ? first : -1;
  if (!n) return;
  if (first + k > p.np) {
    atomicOr(p.status + 2, 5);
    return;
  }
  for (int j = 0; j < k; j++)
    reinterpret_cast<int3*>(p.page)[first + j] =
        make_int3(j + 1 < k ? first + j + 1 : -1, i, min(16, n - 16 * j));
  int v[3];
  if (i < p.nt) {
    int3 a = p.tri[i];
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
  } else {
    int o = 4 * (i - p.nt);
    v[0] = p.edge[o + 2];
    v[1] = p.edge[o + 3];
  }
#pragma unroll
  for (int j = 0; j < 3; j++)
    if (j < 2 || i < p.nt) {
      int bucket = v[j] * 1024 / p.nv;
      p.mask[i * 32 + bucket / 32] |= 1u << (bucket % 32);
    }
}
extern "C" int vertex_schedule_pages(Pages* host, int phase, cudaStream_t st) {
  if (phase)
    allocate_pages<<<(host->ng + 127) / 128, 128, 0, st>>>(*host);
  else
    clear_pages<<<std::min(256, (host->ng * 8 + 127) / 128), 128, 0, st>>>(*host);
  return cudaGetLastError();
}
