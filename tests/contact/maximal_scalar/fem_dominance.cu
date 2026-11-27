#include <cmath>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

namespace {
constexpr int threads = 128, blocks = 128, buckets = 8192;
struct Rows {
    int *bases, *count, *ids, *selected;
    double *values, *bounds;
    int capacity, first, soft;
};
// All buffers are in the unused tail of the coefficient allocation.
// Offsets depend only on the current row count, fixed until commit.
struct Scratch {
    int *head, *next, *rank, *sums, *bases;
    double *bounds, *values, *priority;
    __device__ bool bind(Rows r, int n) {
        if (n <= r.first || n > r.capacity)
            return false;
        const size_t bytes =
            16ull * n * sizeof(double) + (4ull * n + buckets + blocks + 1) * sizeof(int);
        if (14ull * (r.capacity - n) * sizeof(double) < bytes)
            return false;
        bounds = r.values + 14LL * n;
        values = bounds + n;
        priority = values + 14LL * n;
        bases = reinterpret_cast<int *>(priority + n);
        head = bases + 2 * n;
        next = head + buckets;
        rank = next + n;
        sums = rank + n;
        return true;
    }
};
__device__ unsigned bucket(int a, int b) {
    unsigned h = unsigned(a) * 0x9e3779b1u ^ unsigned(b) * 0x85ebca77u;
    return (h ^ (h >> 16)) & (buckets - 1);
}
__global__ void initialize(Rows r) {
    Scratch s;
    if (!s.bind(r, *r.count))
        return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < buckets; i += gridDim.x * blockDim.x)
        s.head[i] = -1;
}
__global__ void group_rows(Rows r) {
    int n = *r.count;
    Scratch s;
    if (!s.bind(r, n))
        return;
    for (int i = r.first + blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x) {
        int a = r.bases[2 * i], b = r.bases[2 * i + 1];
        s.next[i] = -2;
        if (a == b || b >= 3 * r.soft)
            continue;
        double total = 0.;
        for (int k = 0; k < 6; ++k)
            total += r.values[(k < 3 ? k : k + 4) * n + i];
        if (!isfinite(total) || !(r.bounds[i] >= 0.) || !(total > r.bounds[i]))
            continue;
        // Smaller ratios cut the ray from zero to the trial earlier. This
        // total order (with row index as tie breaker) forbids witness cycles.
        s.priority[i] = r.bounds[i] / total;
        s.next[i] = atomicExch(s.head + bucket(a, b), i);
    }
}
// Upper bound on row i over the unit box intersected with row j.
__device__ bool implied(const double *a, const double *c, double bi, double bj, double t) {
    if (!(t >= 0.) || !isfinite(t))
        return false;
    double upper = __dmul_ru(t, bj);
    for (int k = 0; k < 6; ++k) {
        double d = __fma_ru(-t, c[k], a[k]);
        upper = __dadd_ru(upper, fmax(0., d));
    }
    return upper <= bi;
}
__device__ bool redundant(Rows r, Scratch s, int i, int n) {
    if (i < r.first || s.next[i] == -2)
        return false;
    int u = r.bases[2 * i], v = r.bases[2 * i + 1];
    double a[6], bi = r.bounds[i], pi = s.priority[i];
    for (int k = 0; k < 6; ++k)
        a[k] = r.values[(k < 3 ? k : k + 4) * n + i];
    for (int j = s.head[bucket(u, v)]; j >= 0; j = s.next[j]) {
        if (r.bases[2 * j] != u || r.bases[2 * j + 1] != v)
            continue;
        double pj = s.priority[j];
        if (!(pj < pi || (pj == pi && j < i)))
            continue;
        double c[6], bj = r.bounds[j];
        for (int k = 0; k < 6; ++k)
            c[k] = r.values[(k < 3 ? k : k + 4) * n + j];
        if (implied(a, c, bi, bj, 1.))
            return true;
        for (int k = 0; k < 6; ++k) {
            if (a[k] * c[k] <= 0. || a[k] == c[k])
                continue;
            if (implied(a, c, bi, bj, a[k] / c[k]))
                return true;
        }
    }
    return false;
}
__global__ void classify(Rows r) {
    int n = *r.count;
    Scratch s;
    if (!s.bind(r, n))
        return;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage temp;
    int tile = (n + blocks - 1) / blocks;
    int begin = tile * blockIdx.x, end = min(n, begin + tile);
    int sum = 0;
    for (int base = begin; base < end; base += threads) {
        int i = base + threadIdx.x;
        int keep = i < end && !redundant(r, s, i, n);
        int prefix, total;
        Scan(temp).ExclusiveSum(keep, prefix, total);
        if (i < end)
            s.rank[i] = keep ? sum + prefix : -1;
        sum += total;
        __syncthreads();
    }
    if (!threadIdx.x)
        s.sums[blockIdx.x] = sum;
}
__global__ void offsets(Rows r) {
    Scratch s;
    if (!s.bind(r, *r.count))
        return;
    using Scan = cub::BlockScan<int, blocks>;
    __shared__ typename Scan::TempStorage temp;
    int prefix, total;
    Scan(temp).ExclusiveSum(s.sums[threadIdx.x], prefix, total);
    s.sums[threadIdx.x] = prefix;
    if (!threadIdx.x)
        s.sums[blocks] = total;
}
__global__ void gather(Rows r) {
    int n = *r.count;
    Scratch s;
    if (!s.bind(r, n))
        return;
    int m = s.sums[blocks];
    if (m == n)
        return;
    int tile = (n + blocks - 1) / blocks, begin = blockIdx.x * tile, end = min(n, begin + tile);
    for (int i = begin + threadIdx.x; i < end; i += threads) {
        if (s.rank[i] < 0)
            continue;
        int j = s.sums[blockIdx.x] + s.rank[i];
        if (i >= r.first && r.ids)
            s.next[j] = r.ids[i - r.first];
        s.bases[2 * j] = r.bases[2 * i];
        s.bases[2 * j + 1] = r.bases[2 * i + 1];
        s.bounds[j] = r.bounds[i];
        for (int k = 0; k < 14; ++k)
            s.values[k * m + j] = r.values[k * n + i];
    }
}
__global__ void publish(Rows r) {
    int n = *r.count;
    Scratch s;
    if (!s.bind(r, n))
        return;
    int m = s.sums[blocks];
    if (m == n)
        return;
    for (int i = blockIdx.x * threads + threadIdx.x; i < m; i += gridDim.x * threads) {
        if (i >= r.first && r.ids)
            r.ids[i - r.first] = s.next[i];
        r.bases[2 * i] = s.bases[2 * i];
        r.bases[2 * i + 1] = s.bases[2 * i + 1];
        r.bounds[i] = s.bounds[i];
        for (int k = 0; k < 14; ++k)
            r.values[k * m + i] = s.values[k * m + i];
    }
}
__global__ void commit(Rows r) {
    Scratch s;
    if (s.bind(r, *r.count)) {
        *r.count = s.sums[blocks];
        if (r.selected)
            *r.selected = *r.count - r.first;
    }
}
} // namespace
extern "C" int spatial_fem_dominance(int *bases, double *values, double *bounds, int *count,
                                     int *ids, int *selected, int capacity, int first, int soft,
                                     cudaStream_t stream) {
    Rows r{bases, count, ids, selected, values, bounds, capacity, first, soft};
    initialize<<<32, threads, 0, stream>>>(r);
    group_rows<<<blocks, threads, 0, stream>>>(r);
    classify<<<blocks, threads, 0, stream>>>(r);
    offsets<<<1, blocks, 0, stream>>>(r);
    gather<<<blocks, threads, 0, stream>>>(r);
    publish<<<blocks, threads, 0, stream>>>(r);
    commit<<<1, 1, 0, stream>>>(r);
    return cudaGetLastError();
}
