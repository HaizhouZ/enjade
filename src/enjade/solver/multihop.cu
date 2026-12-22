// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Sparse factored approximate inverse on the assembled mesh graph.
// Setup only. The cooperative PCG kernel consumes the factors directly.
#include <cmath>
#include <cuda_runtime.h>

namespace {
// Use a single 32-bit slot for the column and the edge priority.
// Scores are nonnegative. Reserve the sign bit for the empty sentinel,
// 15 low bits for the column, 8 exponent and 8 fraction bits for ranking.
// The local system, inverse factors and PCG stay in full float precision.
constexpr int column_mask = 0x7fff;
constexpr int row_capacity = 128;
constexpr int warp_size = 32;
constexpr int common_words = 2 * row_capacity + 9 + 2;

bool compact_layout(int n, int radius, int neighbors) {
    return neighbors == 6 && radius == 3 && n <= column_mask + 1;
}

__device__ __forceinline__ int pack(int j, float x) {
    unsigned bits = min(__float_as_uint(x), 0x7f7f8000u);
    return ((bits + 0x4000u) & ~column_mask) | j;
}

__device__ __forceinline__ float scale(float d) {
    return d > 0.f ? rsqrtf(sqrtf(d)) : 1.f;
}

// The cooperative PCG kernel consumes one flag followed by Row[n].
// Nonzero status selects block Jacobi for the entire solve. Bits report
// input capacity (1), factorization (2), reverse capacity (4), invalid DOFs (8).
constexpr int reverse_cap = 64;
template <int width> struct Row {
    int count, reverse_count, col[width], reverse[reverse_cap];
};

struct Mat {
    float a[3][3];
};
static_assert(sizeof(Mat) == 9 * sizeof(float));

template <bool packed>
__device__ __forceinline__ int find(const int *cols, int key, int cap) {
    int pos = (unsigned(key) * 2654435761u) & (cap - 1);
    for (int t = 0; t < cap; t++) {
        int x = cols[pos];
        if (packed && x >= 0)
            x &= column_mask;
        if (x == key)
            return pos;
        if (x < 0)
            break;
        pos = (pos + 1) & (cap - 1);
    }
    return -1;
}

template <bool packed>
__device__ __forceinline__ int insert(int *cols, int key, int cap, int *failed, float score = 0.f) {
    int pos = (unsigned(key) * 2654435761u) & (cap - 1);
    for (int t = 0; t < cap; t++) {
        int x = atomicCAS(cols + pos, -1, packed ? pack(key, score) : key);
        if (x < 0 || (packed ? x & column_mask : x) == key)
            return pos;
        pos = (pos + 1) & (cap - 1);
    }
    atomicOr(failed, 1);
    return -1;
}

__device__ __forceinline__ float strength(Mat a) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < 3; i++)
#pragma unroll
        for (int j = 0; j < 3; j++)
            sum += a.a[i][j] * a.a[i][j];
    return sum;
}

// Reference the original off-diagonal coefficients. Only soft diagonals
// need the additional inverse-buffer contribution before factorization.
template <bool packed> struct Matrix {
    int cap;
    int *col;
    Mat *diag;
    int *ref;
    const float *coeff;
    __device__ float load(int p, int i, int j, int r, int t) const {
        if (p < 0)
            return 0.f;
        if (i == j)
            return diag[i].a[r][t];
        int desc = ref[p];
        int l = min(r, t), h = max(r, t);
        int u = (desc & 2) ? (3 * l - l * (l + 1) / 2 + h) : ((desc & 1) ? 3 * t + r : 3 * r + t);
        return coeff[(desc >> 2) + u];
    }
    // Ranking reads end[j] only. When a winner becomes an intermediate
    // node, divide by through[k], including the old endpoint discount.
    float *end, *through;
    // Packed rows have a dense 32-slot scan next to the hash table.
    // Wide vertex IDs instead use separate full-width priority storage.
    int *extra;

    __device__ void set_diag(int i, float d, bool ranked) const {
        float w = ranked ? scale(d) : 1.f;
        end[i] = w;
        through[i] = d * w;
    }
    __device__ int at(int i, int j) const {
        int p = find<packed>(col + i * cap, j, cap);
        return p < 0 ? -1 : i * cap + p;
    }
};

__device__ bool free_node(int i, int soft, int stride, const float *inv) {
    int off = i < soft ? 0 : 3 * (i - soft) % stride;
    return inv[3 * i * stride + off] > 0;
}

template <int width, bool Packed, bool ranked>
__global__ void unpack(int soft, int stride, const int *rows, const int2 *meta, const float *co,
                       const float *inv, Matrix<Packed> a, int *failed, const int *diagnostic, Row<width> *factor_rows, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, t = threadIdx.x % 32;
    if (i >= n)
        return;
    if (t == 0) {
        factor_rows[i].count = 0;
        factor_rows[i].reverse_count = 0;
    }
    static_assert(row_capacity == 4 * warp_size);
    int *keys = a.col + i * a.cap;
    int packed_edge = -1;
    reinterpret_cast<int4*>(keys)[t] = make_int4(-1, -1, -1, -1);
    if (Packed)
        a.extra[i * 32 + t] = -1;
    if (diagnostic[0])
        return;
    if (!t)
        a.set_diag(i, 0.f, ranked);

    __syncwarp();
    bool free = free_node(i, soft, stride, inv);
    for (int k = 1; k < 3; k++) {
        int off = i < soft ? 0 : 3 * (i - soft) % stride;
        if ((inv[(3 * i + k) * stride + off + k] > 0) != free) {
            if (!t)
                atomicOr(failed, 8);
            return;
        }
    }
    if (!free)
        return;
    int first = rows[4 * i], last = rows[4 * i + 1];
    // The soft diagonal is an additive term, possibly the only diagonal.
    for (int k = first + t; k < last; k += 32) {
        int2 m = meta[k];
        if (!free_node(m.x, soft, stride, inv))
            continue;
        Mat b;
        float norm = 0;
#pragma unroll
        for (int r = 0; r < 3; r++)
#pragma unroll
            for (int c = 0; c < 3; c++) {
                int l = min(r, c), h = max(r, c);
                int u = (m.y & 2) ? (3 * l - l * (l + 1) / 2 + h) : ((m.y & 1) ? 3 * c + r : 3 * r + c);
                float x = co[(m.y >> 2) + u];
                b.a[r][c] = x;
                norm += fabsf(x);
            }
        float score = strength(b);
        if (!isfinite(norm) || !isfinite(score))
            atomicOr(failed, 2);
        if (norm > 0 || m.x == i) {
            if (ranked && m.x != i) {
                // Emphasize opposite-sign isotropic coupling. For -c I
                // the bonus restores the full Frobenius score.
                float tr = b.a[0][0] + b.a[1][1] + b.a[2][2];
                float neg = fmaxf(0.f, -tr);
                score += .5f * (neg * neg / 3.f - score);
            } else if (m.x == i && i >= soft) {
                a.set_diag(i, score, ranked);
            }
            if (Packed && m.x != i)
                packed_edge = pack(m.x, score);
            int slot = insert<Packed>(keys, m.x, a.cap, failed, score);
            if (slot >= 0) {
                if (m.x == i) {
                    a.diag[i] = b;
                } else {
                    a.ref[i * a.cap + slot] = m.y;
                    if (!Packed)
                        a.extra[i * a.cap + slot] = ranked ? pack(0, score) : __float_as_int(score);
                }
            }
        }
    }
    // The compact traversal is optional. Any longer source in the
    // expansion restarts selection with the complete hash tables.
    if (Packed)
        a.extra[i * 32 + t] = last - first > 32 ? -2 : packed_edge;
    __syncwarp();
    if (t != 0)
        return;
    int p = find<Packed>(keys, i, a.cap);
    if (i < soft) {
        Mat b = {};
        if (p >= 0)
            b = a.diag[i];
        else
            p = insert<Packed>(keys, i, a.cap, failed);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                b.a[r][c] += inv[(3 * i + r) * stride + 3 + c];
        if (p >= 0) {
            a.diag[i] = b;
            a.set_diag(i, strength(b), ranked);
        }
    }
    if (p < 0)
        atomicOr(failed, 8);
}

constexpr unsigned all = 0xffffffffu;
__device__ __forceinline__ float send(float x, int k) { return __shfl_sync(all, x, k); }
__device__ __forceinline__ int send(int x, int k) { return __shfl_sync(all, x, k); }

template <bool compact, bool Three, int neighbors, bool Packed>
__device__ __forceinline__ bool select_columns(Matrix<Packed> c, int radius, int n, int i, int lane, int &pick, int &used) {
    constexpr int stride = compact ? 1 : 4;
    constexpr bool ranked = Three && neighbors == 6;
    pick = -1;
    used = 0;
    // Rank paths by edge scores divided by the
    // squared norms of internal diagonals. Ranked mode applies 2x priority
    // to indirect paths and discounts the terminal diagonal by its
    // square root. Undo that endpoint discount when extending a path.
    constexpr int slots = (Three ? 5 : 4) * stride;
    float score[slots] = {};
    int ids[slots] = {};
    float path_score = 0;
    for (int p = 0; p < neighbors; p++) {
        if (p == 0 || (p == 3 && radius >= 2) || (Three && p == 4)) {
#pragma unroll
            for (int link = 0; link < (Three ? 5 : 4); link++) {
                if (p != (link == 0 ? 0 : (link == 4 ? 4 : 3)))
                    continue;
                int source = link == 4 ? used - 1 : link - 1;
                int k = link == 0 ? i : send(pick, source);
                if (k < 0)
                    continue;
                float weight = 1;
                if (link) {
                    float d = c.through[k];
                    if (!(d > 0.f))
                        continue;
                    weight = (send(path_score, source) / d) * (!ranked || link == 4 ? 1.f : 2.f);
                }
#pragma unroll
                for (int q = 0; q < stride; q++) {
                    int pos = k * row_capacity + q * warp_size + lane, idx = link * stride + q;
                    int word = compact ? c.extra[k * 32 + lane] : c.col[pos];
                    if (compact && __any_sync(all, word == -2))
                        return false;
                    int j = Packed && word >= 0 ? (word & column_mask) : word;
                    ids[idx] = j;
                    if (link) {
#pragma unroll
                        for (int a = 0; a < (link == 4 ? 4 : 3); a++) {
                            int prev = send(pick, a);
                            if (j == prev)
                                j = -1;
                        }
                    }
                    if (j >= 0 && j < i) {
                        float edge = Packed ? __uint_as_float(word & ~column_mask) : __int_as_float(c.extra[pos]);
                        score[idx] = edge * weight;
                        if (ranked)
                            score[idx] *= c.end[j];
                    }
                }
            }
        }
        float best = 0;
#pragma unroll
        for (int k = 0; k < slots; k++)
            best = fmaxf(best, score[k]);
        // All scores are nonnegative. Compare float bits with a warp integer reduction.
#if __CUDA_ARCH__ >= 800
        best = __uint_as_float(__reduce_max_sync(all, __float_as_uint(best)));
#else
        for (int k = 16; k; k >>= 1)
            best = fmaxf(best, __shfl_xor_sync(all, best, k));
#endif
        int id = n;
#pragma unroll
        for (int k = 0; k < slots; k++)
            id = min(id, score[k] == best ? ids[k] : n);
#if __CUDA_ARCH__ >= 800
        id = __reduce_min_sync(all, id);
#else
        for (int k = 16; k; k >>= 1)
            id = min(id, __shfl_xor_sync(all, id, k));
#endif
        if (best == 0) {
            if (p < 3 && used && radius >= 2)
                continue;
            break;
        }
        if (lane == used) {
            pick = id;
            path_score = best;
        }
        used++;
#pragma unroll
        for (int k = 0; k < slots; k++)
            if (ids[k] == id)
                score[k] = 0;
    }
    return true;
}

// One warp per row. Pad a small patch with identity rows and solve for
// the last three columns of its inverse. All calls use complete warps.
template <bool Three, int width, bool Packed>
__global__ void factor(Matrix<Packed> c, int radius, int n, Row<width> *rows, Mat *weights, int *failed) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (i >= n)
        return;
    constexpr int neighbors = width - 1;
    constexpr int dim = 3 * width;
    constexpr int pivot = 3 * neighbors;
    static_assert(dim <= 32, "The local system must fit in one warp");
    Row<width> *out = rows + i;
    if (c.at(i, i) < 0)
        return;
    int pick = -1, used = 0;
    if (!Packed || !select_columns<true, Three, neighbors>(c, radius, n, i, lane, pick, used))
        select_columns<false, Three, neighbors>(c, radius, n, i, lane, pick, used);
    if (lane == neighbors)
        pick = i;
    int vtx = send(pick, lane / 3);
    if (lane >= dim)
        vtx = -1;
    float a[dim], rhs[3];
    // Share each patch with its transpose to avoid a second sparse lookup.
    __shared__ float block[4][dim][dim];
    float (*sub)[dim] = block[threadIdx.x / 32];
#pragma unroll
    for (int t = 0; t < width; t++) {
        int j = send(pick, t);
        int p = (vtx >= 0 && j >= 0) ? c.at(vtx, j) : -1;
#pragma unroll
        for (int k = 0; k < 3; k++) {
            float x = c.load(p, vtx, j, lane % 3, k);
            a[3 * t + k] = x;
            if (lane < dim)
                sub[lane][3 * t + k] = x;
        }
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < dim; j++) {
        a[j] = vtx < 0 ? float(lane == j) : .5f * (a[j] + sub[j][lane]);
    }
#pragma unroll
    for (int j = 0; j < 3; j++)
        rhs[j] = float(lane == pivot + j);
#pragma unroll
    for (int k = 0; k < dim; k++) {
        float d = send(a[k], k);
        if (!(d > 0) || !isfinite(d)) {
            if (!lane)
                atomicOr(failed, 2);
            return;
        }
        // E has support only on the last three rows. Earlier pivot rows
        // have identically zero right-hand side throughout elimination.
        float scale = lane == k ? 1.f / d : -a[k] / d;
#pragma unroll
        for (int j = k + 1; j < dim; j++)
            a[j] = scale * send(a[j], k) + (lane == k ? 0.f : a[j]);
#pragma unroll
        for (int j = 0; j < (k >= pivot ? 3 : 0); j++)
            rhs[j] = scale * send(rhs[j], k) + (lane == k ? 0.f : rhs[j]);
    }
// F_i = chol(E^T C_patch^-1 E)^-1 E^T C_patch^-1.
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float d = send(rhs[k], pivot + k);
        if (!(d > 0) || !isfinite(d)) {
            if (!lane)
                atomicOr(failed, 2);
            return;
        }
        float r = rsqrtf(d);
        float x = rhs[k] * r;
#pragma unroll
        for (int j = k + 1; j < 3; j++)
            rhs[j] -= x * (send(rhs[j], pivot + k) * r);
        rhs[k] = x;
    }
    bool finite = isfinite(rhs[0]) && isfinite(rhs[1]) && isfinite(rhs[2]);
    if (!__all_sync(all, finite)) {
        if (!lane)
            atomicOr(failed, 2);
        return;
    }
    if (!lane)
        out->count = used + 1;
    if (lane < dim && vtx >= 0) {
        int k = lane / 3 == neighbors ? used : lane / 3, ref = i * width + k;
        for (int j = 0; j < 3; j++)
            weights[ref].a[j][lane % 3] = rhs[j];
        if (lane % 3 == 0) {
            out->col[k] = vtx;
            Row<width> *rev = rows + vtx;
            int u = atomicAdd(&rev->reverse_count, 1);
            if (u < reverse_cap)
                rev->reverse[u] = ref;
            else
                atomicOr(failed, 4);
        }
    }
}

// Sort reverse references once so graph replays have a stable summation order.
template <int width> __global__ void sort_reverse(Row<width> *rows, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n)
        return;
    Row<width> &r = rows[i];
    int count = min(r.reverse_count, reverse_cap);
    if (count <= 1)
        return;
    // A source row selects each column at most once, so ranks are unique.
    // Load the entire row before overwriting any references.
    int lane = threadIdx.x % 32;
    int a = lane < count ? r.reverse[lane] : -1;
    int b = lane + 32 < count ? r.reverse[lane + 32] : -1;
    int ra = 0, rb = 0;
    for (int k = 0; k < min(count, 32); k++) {
        int x = send(a, k);
        ra += x < a;
        rb += x < b;
    }
    for (int k = 0; k < count - 32; k++) {
        int x = send(b, k);
        ra += x < a;
        rb += x < b;
    }
    __syncwarp();
    if (lane < count)
        r.reverse[ra] = a;
    if (lane + 32 < count)
        r.reverse[rb] = b;
}

template <int width, bool Packed, bool Three>
int build(int n, int soft, int stride, int radius, const int *rows, const int2 *meta, const float *co,
          const float *inv, const int *diagnostic, int *index, float *data, int *workspace,
          cudaStream_t stream) {
    if (radius < 1 || radius > 3 || n < 1 || (stride != 6 && stride != 12))
        return cudaErrorInvalidValue;
    static_assert(sizeof(Row<width>) == (width + 2 + reverse_cap) * sizeof(int));
    auto weights = reinterpret_cast<Mat *>(data);
    auto f = reinterpret_cast<Row<width> *>(index + 1);
    // Allocate two 128-slot index arrays, one diagonal,
    // two scalar scales and 32 compact slots or 128 full priorities per row.
    int *refs = workspace + row_capacity * n;
    auto diag = reinterpret_cast<Mat *>(refs + row_capacity * n);
    auto end = reinterpret_cast<float *>(diag + n);
    auto through = end + n;
    Matrix<Packed> a{row_capacity, workspace, diag, refs, co, end, through,
                     reinterpret_cast<int *>(through + n)};
    cudaError_t err = cudaMemsetAsync(index, 0, sizeof(int), stream);
    if (err != cudaSuccess)
        return err;
    unpack<width, Packed, Three && width == 7><<<(n + 3) / 4, 128, 0, stream>>>(
        soft, stride, rows, meta, co, inv, a, index, diagnostic, f, n);
    factor<Three, width><<<(n + 3) / 4, 128, 0, stream>>>(a, radius, n, f, weights, index);
    sort_reverse<<<(n + 3) / 4, 128, 0, stream>>>(f, n);
    return cudaGetLastError();
}

} // namespace

// Query the same native layout used for capture. An out-of-date runtime
// without this entry point cannot accidentally receive a smaller buffer.
extern "C" size_t vertex_multihop_workspace_words(int n, int radius, int neighbors) {
    int slots = compact_layout(n, radius, neighbors) ? warp_size : row_capacity;
    return static_cast<size_t>(n) * (common_words + slots);
}

extern "C" int vertex_multihop_build(int n, int soft, int stride, int radius, int neighbors,
                                     const int *rows, const int2 *meta, const float *co,
                                     const float *inv, const int *diagnostic, int *index, float *data,
                                     int *workspace, cudaStream_t stream) {
    // The trace-weighted three-hop stencil uses the same rounded scores
    // for wide IDs. Storage width must never change the selected graph.
    if (compact_layout(n, radius, neighbors))
        return build<7, true, true>(n, soft, stride, radius, rows, meta, co, inv, diagnostic,
                                    index, data, workspace, stream);
    if (neighbors != 6 && neighbors != 9)
        return cudaErrorInvalidValue;
    auto launch = neighbors == 6 ? (radius == 3 ? build<7, false, true> : build<7, false, false>)
                                 : (radius == 3 ? build<10, false, true> : build<10, false, false>);
    return launch(n, soft, stride, radius, rows, meta, co, inv, diagnostic, index, data, workspace, stream);
}
