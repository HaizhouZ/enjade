// Experimental bounded admission for the native two-direction spatial LP.
#pragma once
#include "upper_corner.cuh"
namespace dat_admission {
enum Decision { working_set, full_batch, certified, measure_groups, native_direct, screen_rows };
// Read the packed final row in place; its layout differs from the intermediate scalar rows.
struct PackedCornerRows {
    Input q;
    float *output;
    const float *upper;

    struct Coefficients {
        const double *values;
        int stride;
        __device__ double operator[](int slot) const { return values[slot * stride]; }
    };
    struct Columns {
        Input q;
        int i;
        __device__ int operator[](int slot) const { return q.spatial_column(i, slot); }
    };
    struct PackedRow {
        double bound;
        int size;
        Coefficients val;
        Columns col;
    };
    __device__ int count() const { return *q.mixed_count; }
    __device__ int columns() const { return q.points; }
    __device__ float cap(int j) const { return upper[j]; }
    __device__ float cost(int j) const { return upper[q.points + 9 + j]; }
    __device__ PackedRow read(int i) const {
        return {q.bound[i], 14, {q.soft + i, count()}, {q, i}};
    }
    __device__ void publish(int j, float value) const { output[j] = value; }
};

__device__ bool certified_corner(Input q, float *output, const float *cap, double tolerance, int capacity,
                                 int &passes) {
    bool eliminated = false;
    return eliminate_upper_corner(PackedCornerRows{q,output,cap}, tolerance, capacity, passes, eliminated);
}

// Each row may tighten several coordinates at once, with outward rounding.
__global__ void propagate(const int *rows, int n, const int *base, const double *a, const double *b,
                          const float *previous, float *next, unsigned long long *leaders) {
    int m = *rows;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < m; i += blockDim.x * gridDim.x) {
        double budget = b[i];
        unsigned pos = 0;
        int negatives = 0;
        for (int k = 0; k < 14; k++) {
            double z = a[k * m + i];
            if (z > 0)
                pos |= 1u << k;
            if (z < 0) {
                ++negatives;
                int j = base[2 * i + k / 7] + (k % 7);
                budget = __dadd_ru(budget, __dmul_ru(-z, previous[j]));
            }
        }
        if (leaders && __popc(pos) == 1) {
            int slot = __ffs(pos) - 1, j = base[2 * i + slot / 7] + slot % 7;
            if (negatives <= 1 && b[i] >= 0. && isfinite(budget)) {
                float implied = __double2float_ru(__ddiv_ru(budget, a[slot * m + i]));
                unsigned long long key =
                    (static_cast<unsigned long long>(__float_as_uint(implied)) << 32) | unsigned(i);
                atomicMin(leaders + j, key);
            }
        }
        if (!(budget >= 0.))
            continue;
        for (; pos; pos &= pos - 1) {
            int k = __ffs(pos) - 1, j = base[2 * i + k / 7] + k % 7;
            double z = a[k * m + i];
            if (__dmul_rd(z, previous[j]) > budget) {
                float cap = __double2float_ru(__ddiv_ru(budget, z));
                if (cap >= 0 && cap < previous[j])
                    atomicMin(reinterpret_cast<unsigned *>(next + j), __float_as_uint(fmaxf(0.f, cap)));
            }
        }
    }
}

// The selected inequalities alone give upper bounds. Only the all-row check may certify them.
constexpr int bound_columns = 1024;
__global__ void compose_selected(Input q, const float *cap, const unsigned long long *leaders, float *corner,
                                 int *state) {
    __shared__ int parent[bound_columns];
    __shared__ double gain[bound_columns], bias[bound_columns], upper[bound_columns];
    int j = threadIdx.x, n = q.points, m = *q.mixed_count, p = -1;
    double g = 0., d = 0., hi = j < n ? cap[j] : 0.;
    bool bad = false;
    if (j < n) {
        bad = !(hi >= 0. && isfinite(hi) && cap[n + 9 + j] >= 0.f && isfinite(cap[n + 9 + j]));
        if (leaders[j] != ~0ull) {
            int i = int(leaders[j]), predecessor = -1;
            double a = 0., b = 0.;
            for (int h = 0; h < 14; ++h) {
                double v = q.soft[h * m + i];
                if (v > 0.)
                    a = v;
                if (v < 0.) {
                    b = -v;
                    predecessor = q.spatial_column(i, h);
                }
            }
            p = predecessor;
            g = __ddiv_ru(b, a);
            d = __ddiv_ru(q.bound[i], a);
            hi = fmin(hi, __fma_ru(g, p < 0 ? 0. : double(cap[p]), d));
        }
        parent[j] = p;
        gain[j] = g;
        bias[j] = d;
        upper[j] = hi;
    }
    int passes = 0;
    for (int span = 1; span < n; span *= 2) {
        if (!__syncthreads_or(p >= 0))
            break;
        if (p >= 0) {
            hi = fmin(hi, __fma_ru(g, upper[p], d));
            d = __fma_ru(g, bias[p], d);
            g = __dmul_ru(g, gain[p]);
            p = parent[p];
        }
        __syncthreads();
        if (j < n) {
            upper[j] = hi;
            parent[j] = p;
            gain[j] = g;
            bias[j] = d;
        }
        ++passes;
    }
    if (j < n) {
        corner[j] = __double2float_ru(hi);
        bad |= !(corner[j] >= 0.f && corner[j] <= cap[j] && isfinite(d) && isfinite(g));
    }
    bool invalid = __syncthreads_or(bad);
    if (!j) {
        state[0] = invalid ? working_set : certified;
        state[3] = passes;
    }
}

// Positive columns of an already violated row must be marked by the native
// movable-column closure. Their connected components lower-bound final width.
__global__ void reset(int n, int *p, int *count, unsigned long long *leaders) {
    for (int j = threadIdx.x + blockIdx.x * blockDim.x; j < n; j += blockDim.x * gridDim.x) {
        if (leaders)
            leaders[j] = ~0ull;
        p[j] = j;
        count[j] = 0;
    }
}
__global__ void positive_edges(int n, const int *live, const int *bases, const double *matrix,
                               const double *rhs, const float *cap, int *p, const float *corner, double tol,
                               int *state) {
    int m = *live;
    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < m; i += blockDim.x * gridDim.x) {
        double lower = -rhs[i], excess = lower;
        unsigned bits = 0;
        for (int k = 0; k < 14; k++) {
            double a = matrix[k * m + i];
            if (!a)
                continue;
            int j = bases[2 * i + k / 7] + k % 7;
            if(corner) excess=__dadd_ru(excess,__dmul_ru(a,double(corner[j])));
            lower = __dadd_rd(lower, __dmul_rd(a, double(cap[j])));
            if (a > 0. && cap[j] > 0.f)
                bits |= 1u << k;
        }
        if(corner && !(excess<=tol)) atomicExch(state,working_set);
        if (lower <= 0. || !bits)
            continue;
        int k = __ffs(bits) - 1, first = bases[2 * i + k / 7] + k % 7;
        for (bits &= bits - 1; bits; bits &= bits - 1) {
            int k = __ffs(bits) - 1, a = first, b = bases[2 * i + k / 7] + k % 7;
            while (a != b) {
                int hi = max(a, b), lo = min(a, b), previous = atomicMin(p + hi, lo);
                if (previous == hi)
                    break;
                a = previous;
                b = lo;
            }
        }
    }
}
__global__ void count_roots(int n, const int *p, int *count) {
    for (int j = threadIdx.x + blockIdx.x * blockDim.x; j < n; j += gridDim.x * blockDim.x) {
        int root = j;
        while (p[root] != root)
            root = p[root];
        atomicAdd(count + root, 1);
    }
}
__global__ void check_width(int n, const int *count, int threshold, int *state, Input q, const float *corner,
                            float *x, float *joint) {
    if (corner && state[0] == certified) {
        for (int j = threadIdx.x; j < n; j += blockDim.x) {
            x[j] = corner[j];
            if (q.precise)
                q.precise[9 + j] = x[j];
        }
        if (threadIdx.x < 9) {
            joint[threadIdx.x] = 1.f;
            if (q.precise)
                q.precise[threadIdx.x] = 1.;
        }
        return;
    }
    int w = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        w = max(w, count[j]);
    __shared__ int largest;
    if (!threadIdx.x)
        largest = 0;
    __syncthreads();
    atomicMax(&largest, w);
    __syncthreads();
    if (!threadIdx.x) {
        state[4] = largest;
        state[0] = largest > threshold ? working_set : measure_groups;
    }
}

__global__ void initialize_batch(Work *w, int *map, int n) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x)
        map[j] = 0;
    if (!threadIdx.x && !blockIdx.x) {
        w->n = w->steps = w->stop = w->status = w->tight = 0;
    }
}
__global__ void classify_batch(Work *w, Compact c, double *backing, int maximum, int *decision) {
    // Record the width that would be sent to the pivot kernel, including
    // its ordinary single-component path when component tables are absent.
    auto header = reinterpret_cast<SpatialGroups *>(backing);
    int peak = 0;
    bool wide_rows = false;
    if (!w->stop && w->n && *c.kept) {
        if (header->enabled) {
            SpatialRows r(backing, w->n, *c.kept);
            for (int g = threadIdx.x; g < header->groups; g += blockDim.x) {
                peak = max(peak, r.widths[g]);
                wide_rows |= r.widths[g] > maximum && r.counts[g] > CacheSlots * Groups * Width;
            }
        } else
            peak = w->n;
    }
    __shared__ int all;
    if (!threadIdx.x)
        all = 0;
    __syncthreads();
    atomicMax(&all, peak);
    bool any_wide_rows = __syncthreads_or(wide_rows);
    if (!threadIdx.x) {
        bool row_overflow = !header->enabled && all > PricingWorkspace::columns
                         && *c.kept > CacheSlots * Groups * Width;
        // Mode 1 reserves every group's complete inverse during partition.
        // Mode 2 allocates inverse columns on demand and has no such guarantee.
        bool reserved = all > maximum && header->enabled == 1 && !any_wide_rows;
        decision[0] = !w->status && (all <= maximum || reserved) && !row_overflow ? full_batch : working_set;
        decision[1] = all;
        decision[2] = *c.kept;
    }
}
extern "C" int dat_prepare_batch(Input q, Work *w, int *map, float *x, int *offset, int *kept,
                                 unsigned *masks, double *backing, int maximum, int *decision,
                                 cudaStream_t stream) {
    Compact c = {offset, kept};
    initialize_batch<<<32, 128, 0, stream>>>(w, map, q.points + 9);
    void *args[] = {&q, &w, &map, &x, &c, &masks, &backing};
    auto e = cudaLaunchCooperativeKernel((const void *)full_prepare, Groups, Width, args, 24576, stream);
    if (e != cudaSuccess)
        return e;
    classify_batch<<<1, 128, 0, stream>>>(w, c, backing, maximum, decision);
    return cudaPeekAtLastError();
}

__global__ void enter(Input q, float *x, float *joint, const int *status, const float *source, int capacity, double tol, int *state, bool has_native,
                      cudaGraphConditionalHandle h) {
    int rows = *q.mixed_count, passes = 0;
    bool packed = !status[2] && q.owner_bases && !*q.active_count && q.stride == 14 && rows >= 0 && rows <= capacity;
    bool corner =
        packed && q.points <= 4096 && rows <= 1024 && certified_corner(q, x, source, tol, capacity, passes);
    if (corner && threadIdx.x < 9) {
        joint[threadIdx.x] = 1.f;
        if (q.precise)
            q.precise[threadIdx.x] = 1.;
    }
    if (corner && q.precise)
        for (int j = threadIdx.x; j < q.points; j += blockDim.x)
            q.precise[9 + j] = x[j];
    if (!threadIdx.x) {
        bool native = has_native && rows < 4096 && !(rows > 0 && rows <= 1024 && q.points <= 4096);
        state[0] = corner ? certified : native ? native_direct : packed && rows >= 4096 ? screen_rows : working_set;
        state[1] = state[2] = state[4] = 0;
        state[3] = passes;
        cudaGraphSetConditional(h, !corner && !native);
    }
}
extern "C" int dat_dispatch_entry(Input q, float *output, float *joint, const int *status, const float *source, int capacity, double tolerance,
                               int *state, int has_native, cudaGraphConditionalHandle h, cudaStream_t stream) {
    enter<<<1, q.points <= 4096 ? 256 : 1, 0, stream>>>(q, output, joint, status, source, capacity, tolerance, state, has_native, h);
    return cudaPeekAtLastError();
}
extern "C" int dat_screen_and_certify_batch(Input q, const float *source, float *working, int *parents, int *counts,
                                int limit, int *state, unsigned long long *leaders, float *corner,
                                float *x, float *joint, double tol, cudaStream_t stream) {
    int n = q.points;
    if (n <= 0 || n > bound_columns) {
        leaders = nullptr;
        corner = nullptr;
    }
    reset<<<32, 128, 0, stream>>>(n, parents, counts, leaders);
    propagate<<<128, 128, 0, stream>>>(q.mixed_count, n, q.owner_bases, q.soft, q.bound, source, working,
                                       leaders);
    if (leaders)
        compose_selected<<<1, n, 0, stream>>>(q, source, leaders, corner, state);
    positive_edges<<<128, 128, 0, stream>>>(n, q.mixed_count, q.owner_bases, q.soft, q.bound, working, parents,
                                            corner, tol, state);
    count_roots<<<32, 128, 0, stream>>>(n, parents, counts);
    check_width<<<1, 128, 0, stream>>>(n, counts, limit, state, q, corner, x, joint);
    return cudaPeekAtLastError();
}
__global__ void state_gate(const int *state, int expected, cudaGraphConditionalHandle h) {
    if (!threadIdx.x)
        cudaGraphSetConditional(h, state[0] == expected);
}
extern "C" int dat_batch_gate(const int *state, int expected, cudaGraphConditionalHandle h,
                              cudaStream_t stream) {
    state_gate<<<1, 1, 0, stream>>>(state, expected, h);
    return cudaPeekAtLastError();
}

} // namespace dat_admission
